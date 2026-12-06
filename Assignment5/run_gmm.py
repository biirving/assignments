"""Fit the from-scratch GMM on the training PCA features and report how it did.

Supercluster labels are only used after fitting, to describe the components.

Usage: python run_gmm.py [n_components] [seed]
Output: data/processed/gmm_k{K}_seed{seed}.npz (parameters and log-likelihood history)
"""

import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from Assignment5_starter import GaussianMixtureEM

PROCESSED_DIR = Path(__file__).parent / "data" / "processed"
TRAIN, VAL = 0, 1


def load_split(data, split_code):
    """PCA features and supercluster labels of one split."""
    rows = data["split"] == split_code
    return data["features"][rows], data["supercluster_term"][rows]


def describe_components(responsibilities, labels, label_names):
    """Print, for every supercluster, which component takes most of its nuclei."""
    hard = responsibilities.argmax(axis=1)
    n_components = responsibilities.shape[1]
    table = np.zeros((len(label_names), n_components), dtype=np.int64)
    np.add.at(table, (labels, hard), 1)
    print(f"\n{'supercluster':38s} {'nuclei':>8s}  top component (share of the supercluster)")
    for row in np.argsort(-table.sum(axis=1)):
        counts = table[row]
        order = np.argsort(-counts)[:3]
        top = ", ".join(f"{k}: {counts[k] / counts.sum():.0%}" for k in order if counts[k] > 0)
        print(f"{label_names[row]:38s} {counts.sum():8d}  {top}")
    return table


def main():
    n_components = int(sys.argv[1]) if len(sys.argv) > 1 else 31
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0

    data = np.load(PROCESSED_DIR / "features.npz")
    X_train, _ = load_split(data, TRAIN)
    X_val, y_val = load_split(data, VAL)
    label_names = data["supercluster_term_names"]
    print(f"train {X_train.shape}, val {X_val.shape}, K = {n_components}, seed = {seed}", flush=True)

    start = time.time()
    gmm = GaussianMixtureEM(n_components, max_iter=300, tol=1e-5, random_state=seed).fit(X_train)
    seconds = time.time() - start
    history = np.array(gmm.log_likelihood_history_)
    print(f"{gmm.n_iter_} iterations in {seconds:.0f} s, converged = {gmm.converged_}")
    print(f"log-likelihood never decreased: {bool(np.all(np.diff(history) > -1e-8))}")
    print(f"train mean log-likelihood: first {history[0]:.3f}, last {history[-1]:.3f}")

    val_responsibilities = gmm.predict_proba(X_val)
    val_log_likelihood = gmm.log_likelihood_  # set by the E-step that predict_proba just ran
    hard = val_responsibilities.argmax(axis=1)
    print(f"validation mean log-likelihood: {val_log_likelihood:.3f}")
    print(f"component weights: min {float(gmm.weights.min()):.4f}, max {float(gmm.weights.max()):.4f}")
    print(f"validation nuclei with max responsibility < 0.9: {np.mean(val_responsibilities.max(axis=1) < 0.9):.1%}")
    print(f"vs superclusters (validation, after fitting): ARI {adjusted_rand_score(y_val, hard):.3f}, "
          f"NMI {normalized_mutual_info_score(y_val, hard):.3f}")
    describe_components(val_responsibilities, y_val, label_names)

    np.savez(
        PROCESSED_DIR / f"gmm_k{n_components}_seed{seed}.npz",
        weights=gmm.weights.cpu().numpy(),
        means=gmm.means.cpu().numpy(),
        cov=gmm.cov.cpu().numpy(),
        log_likelihood_history=history,
        val_log_likelihood=val_log_likelihood,
    )


if __name__ == "__main__":
    main()
