"""Turn the raw Human Brain Cell Atlas counts into 50 PCA features per nucleus.

Steps (everything that is "fit" uses training nuclei only):
  1. split 10x samples 70/15/15 into train/validation/test within each brain region;
  2. normalize each nucleus to 10,000 counts and take log(1 + x);
  3. keep the 2,000 most variable genes;
  4. standardize each gene;
  5. PCA to 50 components.

Usage: python -I preprocess.py [raw_dir] [out_dir]
Outputs: out_dir/features.npz (PCA features + labels for every nucleus),
         out_dir/preprocessing.npz (selected genes, scaling, PCA loadings),
         out_dir/hvg/<dataset_id>.npz (sparse log-normalized values of the selected genes).
"""

import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import scipy.sparse as sp

SEED = 0
SPLIT_NAMES = np.array(["train", "val", "test"])
TRAIN, VAL, TEST = 0, 1, 2
TARGET_SUM = 1e4
N_TOP_GENES = 2000
N_PCS = 50
ROWS_PER_CHUNK = 10_000
N_WORKERS = 8
OBS_COLUMNS = ["sample_id", "donor_id", "Region", "dissection", "supercluster_term", "cluster_id"]


# ----------------------------------------------------------------------------- reading


def read_categorical(group):
    """Read an AnnData categorical (or plain) obs/var column as a numpy array."""
    if isinstance(group, h5py.Dataset):
        values = group[:]
    else:
        values = group["categories"][:][group["codes"][:]]
    if values.dtype.kind in "OS":
        values = np.array([v.decode() if isinstance(v, bytes) else v for v in values])
    return values


def read_obs(path):
    with h5py.File(path, "r") as f:
        return {column: read_categorical(f["obs"][column]) for column in OBS_COLUMNS}


def read_genes(path):
    """Gene ids and names of one file, sorted by Ensembl id.

    The files contain the same genes but in different column orders, so every file is mapped
    onto this one shared order (see iter_count_chunks).
    """
    with h5py.File(path, "r") as f:
        gene_ids = read_categorical(f["var"]["_index"])
        gene_names = read_categorical(f["var"]["feature_name"])
    order = np.argsort(gene_ids)
    return gene_ids[order], gene_names[order]


def iter_count_chunks(path):
    """Yield (row_start, row_stop, csr matrix of raw counts) for one file, a block of rows at a time.

    Columns are reordered to the shared gene order (genes sorted by Ensembl id).
    """
    with h5py.File(path, "r") as f:
        file_gene_ids = f["var"]["_index"][:]
        shared_column = np.argsort(np.argsort(file_gene_ids))  # rank of each of this file's genes
        X = f["X"]
        assert X.attrs["encoding-type"] == "csr_matrix", path
        n_rows, n_genes = X.attrs["shape"]
        indptr = X["indptr"][:]
        for start in range(0, n_rows, ROWS_PER_CHUNK):
            stop = min(start + ROWS_PER_CHUNK, n_rows)
            lo, hi = indptr[start], indptr[stop]
            counts = sp.csr_matrix(
                (X["data"][lo:hi], shared_column[X["indices"][lo:hi]], indptr[start : stop + 1] - lo),
                shape=(stop - start, n_genes),
            )
            yield start, stop, counts


def log_normalize(counts):
    """Scale every nucleus to TARGET_SUM total counts, then log(1 + x). Returns the new nonzero values."""
    totals = np.asarray(counts.sum(axis=1)).ravel()
    per_entry_scale = np.repeat(TARGET_SUM / totals, np.diff(counts.indptr))
    normalized = counts.data * per_entry_scale
    return normalized, np.log1p(normalized)


# ----------------------------------------------------------------------------- split


def split_samples(sample_ids, regions, seed=SEED, fractions=(0.70, 0.15)):
    """Assign whole 10x samples to train/val/test, stratified by brain region.

    Splitting by sample (not by nucleus) keeps every sequencing batch in exactly one split.
    Returns a dict sample_id -> split code.
    """
    rng = np.random.default_rng(seed)
    sample_region = dict(zip(sample_ids, regions))  # every sample comes from one region
    assignment = {}
    for region in sorted(set(regions)):
        samples = sorted(s for s, r in sample_region.items() if r == region)
        samples = rng.permutation(samples)
        n_train = round(fractions[0] * len(samples))
        n_val = round((fractions[0] + fractions[1]) * len(samples))
        for position, sample in enumerate(samples):
            assignment[sample] = TRAIN if position < n_train else VAL if position < n_val else TEST
    return assignment


# ----------------------------------------------------------------------------- pass 1: gene statistics


def gene_sums_one_file(job):
    """Per-gene sums over the training nuclei of one file (normalized counts and their logs)."""
    path, is_train = job
    sums = None
    n_train = 0
    for start, stop, counts in iter_count_chunks(path):
        counts = counts[is_train[start:stop]]
        if counts.shape[0] == 0:
            continue
        normalized, logged = log_normalize(counts)
        n_genes = counts.shape[1]
        chunk = np.stack(
            [
                np.bincount(counts.indices, weights=values, minlength=n_genes)
                for values in (normalized, normalized**2, logged, logged**2)
            ]
        )
        sums = chunk if sums is None else sums + chunk
        n_train += counts.shape[0]
    return sums, n_train


def select_variable_genes(mean, variance, n_top=N_TOP_GENES, n_bins=20):
    """Pick the genes whose variance is highest for their expression level.

    Dispersion method of Satija et al. (2015), as used by Seurat and by scanpy's
    highly_variable_genes(flavor="seurat"): dispersion = variance / mean of the normalized counts,
    genes are binned by mean, and dispersion is z-scored within each bin so that highly and
    lowly expressed genes are compared with their peers.
    """
    mean = np.where(mean == 0, 1e-12, mean)
    dispersion = variance / mean
    dispersion[dispersion == 0] = np.nan
    log_dispersion = np.log(dispersion)
    log_mean = np.log1p(mean)

    edges = np.linspace(log_mean.min(), log_mean.max(), n_bins + 1)
    bin_of_gene = np.clip(np.digitize(log_mean, edges[1:-1]), 0, n_bins - 1)
    normalized_dispersion = np.full(mean.shape, np.nan)
    for b in range(n_bins):
        in_bin = (bin_of_gene == b) & np.isfinite(log_dispersion)
        if in_bin.sum() == 0:
            continue
        if in_bin.sum() == 1:  # a gene alone in its bin gets a normalized dispersion of 1
            normalized_dispersion[in_bin] = 1.0
            continue
        values = log_dispersion[in_bin]
        normalized_dispersion[in_bin] = (values - values.mean()) / values.std(ddof=1)

    order = np.argsort(-np.nan_to_num(normalized_dispersion, nan=-np.inf))
    return np.sort(order[:n_top])


# ----------------------------------------------------------------------------- pass 2: selected genes


def extract_selected_genes(path, gene_position, n_selected, out_dir):
    """Write the log-normalized values of the selected genes for every nucleus of one file."""
    blocks = []
    for _, _, counts in iter_count_chunks(path):
        _, logged = log_normalize(counts)
        new_column = gene_position[counts.indices]
        keep = new_column >= 0
        kept_before = np.concatenate([[0], np.cumsum(keep)])
        blocks.append(
            sp.csr_matrix(
                (logged[keep].astype(np.float32), new_column[keep], kept_before[counts.indptr]),
                shape=(counts.shape[0], n_selected),
            )
        )
    out_path = out_dir / f"{path.stem}.npz"
    sp.save_npz(out_path, sp.vstack(blocks, format="csr"), compressed=False)
    return out_path


# ----------------------------------------------------------------------------- PCA


def fit_pca(hvg_paths, train_masks, n_components=N_PCS):
    """PCA of the standardized training data via the gene-gene correlation matrix (exact, not randomized)."""
    n_genes = sp.load_npz(hvg_paths[0]).shape[1]
    gram = np.zeros((n_genes, n_genes))
    column_sum = np.zeros(n_genes)
    n = 0
    for path, is_train in zip(hvg_paths, train_masks):
        values = sp.load_npz(path)[is_train]
        for start in range(0, values.shape[0], 2 * ROWS_PER_CHUNK):
            dense = values[start : start + 2 * ROWS_PER_CHUNK].toarray().astype(np.float64)
            gram += dense.T @ dense
            column_sum += dense.sum(axis=0)
            n += dense.shape[0]
    mean = column_sum / n
    covariance = (gram - n * np.outer(mean, mean)) / (n - 1)
    std = np.sqrt(np.diag(covariance))
    correlation = covariance / np.outer(std, std)
    eigenvalues, eigenvectors = np.linalg.eigh(correlation)
    top = np.argsort(eigenvalues)[::-1][:n_components]
    return mean, std, eigenvectors[:, top], eigenvalues[top] / eigenvalues.sum()


def project(hvg_paths, mean, std, components):
    """Standardize and project every nucleus: ((x - mean) / std) @ components, kept sparse."""
    scaled_components = components / std[:, None]
    offset = mean @ scaled_components
    return np.concatenate(
        [(sp.load_npz(path) @ scaled_components - offset).astype(np.float32) for path in hvg_paths]
    )


# ----------------------------------------------------------------------------- main


def encode(values):
    """Strings -> (integer codes, sorted unique names)."""
    names, codes = np.unique(values, return_inverse=True)
    return codes.astype(np.int16), names


def main():
    here = Path(__file__).parent
    raw_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else here / "data" / "hbca"
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else here / "data" / "processed"
    hvg_dir = out_dir / "hvg"
    hvg_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(raw_dir.glob("*.h5ad"))
    print(f"{len(paths)} files", flush=True)

    # Metadata and split
    per_file_obs = [read_obs(path) for path in paths]
    obs = {column: np.concatenate([o[column] for o in per_file_obs]) for column in OBS_COLUMNS}
    file_sizes = [len(o["sample_id"]) for o in per_file_obs]
    assignment = split_samples(obs["sample_id"], obs["Region"])
    split = np.array([assignment[s] for s in obs["sample_id"]], dtype=np.uint8)
    train_masks = np.split(split == TRAIN, np.cumsum(file_sizes)[:-1])
    print("nuclei per split:", dict(zip(SPLIT_NAMES, np.bincount(split))), flush=True)

    gene_ids, gene_names = read_genes(paths[0])
    for path in paths[1:]:
        assert np.array_equal(read_genes(path)[0], gene_ids), f"{path} has a different gene set"

    with Pool(N_WORKERS) as pool:
        # Pass 1: per-gene statistics on training nuclei
        sums, n_train = None, 0
        for file_sums, file_n in pool.imap_unordered(gene_sums_one_file, zip(paths, train_masks)):
            if file_sums is not None:
                sums = file_sums if sums is None else sums + file_sums
                n_train += file_n
        mean = sums[0] / n_train
        variance = (sums[1] / n_train - mean**2) * n_train / (n_train - 1)
        selected = select_variable_genes(mean, variance)
        print(f"pass 1 done: {n_train} training nuclei, {len(selected)} genes selected", flush=True)

        # Pass 2: keep only the selected genes, for every nucleus
        gene_position = np.full(len(gene_ids), -1, dtype=np.int32)
        gene_position[selected] = np.arange(len(selected))
        worker = partial(
            extract_selected_genes, gene_position=gene_position, n_selected=len(selected), out_dir=hvg_dir
        )
        hvg_paths = pool.map(worker, paths)
        print("pass 2 done", flush=True)

    gene_mean, gene_std, components, explained = fit_pca(hvg_paths, train_masks)
    features = project(hvg_paths, gene_mean, gene_std, components)
    print(f"PCA done: {features.shape}, variance explained by {N_PCS} PCs: {explained.sum():.3f}", flush=True)

    encoded = {}
    for column in ["sample_id", "donor_id", "Region", "dissection", "supercluster_term"]:
        encoded[column], encoded[column + "_names"] = encode(obs[column])
    np.savez(
        out_dir / "features.npz",
        features=features,
        split=split,
        split_names=SPLIT_NAMES,
        cluster_id=obs["cluster_id"].astype(np.int16),
        **encoded,
    )
    np.savez(
        out_dir / "preprocessing.npz",
        selected_gene_index=selected,
        selected_gene_ids=gene_ids[selected],
        selected_gene_names=gene_names[selected],
        gene_mean=gene_mean,
        gene_std=gene_std,
        components=components,
        explained_variance_ratio=explained,
    )
    print("wrote", out_dir / "features.npz", flush=True)


if __name__ == "__main__":
    main()
