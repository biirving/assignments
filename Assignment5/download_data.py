"""Download the Human Brain Cell Atlas v1.0 (Siletti et al., Science 2023) from CZ CELLxGENE.

The collection is published in three overlapping partitions (by dissection, by supercluster,
neurons / non-neurons). We take the 105 per-dissection files, which together contain every
nucleus exactly once (3,369,219 nuclei, about 38 GB).

Usage: python download_data.py [output_dir]
"""

import json
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

COLLECTION_ID = "283d65eb-dd53-496d-adb7-7570c7caa443"
COLLECTION_URL = f"https://api.cellxgene.cziscience.com/curation/v1/collections/{COLLECTION_ID}"
N_PARALLEL = 4


def dissection_files(collection):
    """Yield (dataset_id, title, url, size_in_bytes) for every per-dissection h5ad file."""
    for dataset in collection["datasets"]:
        if not dataset["title"].startswith("Dissection:"):
            continue
        asset = next(a for a in dataset["assets"] if a["filetype"] == "H5AD")
        yield dataset["dataset_id"], dataset["title"], asset["url"], asset["filesize"]


def download_one(out_dir, dataset_id, title, url, size):
    path = out_dir / f"{dataset_id}.h5ad"
    if path.exists() and path.stat().st_size == size:
        return f"have  {title}"
    # -C - resumes a partial file, so the script can be rerun after an interruption.
    result = subprocess.run(
        ["curl", "-sS", "-L", "--fail", "--retry", "5", "-C", "-", "-o", str(path), url]
    )
    ok = result.returncode == 0 and path.stat().st_size == size
    return f"{'done ' if ok else 'FAILED'} {title}"


def main():
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "data" / "hbca"
    out_dir.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(COLLECTION_URL) as response:
        collection = json.load(response)
    # Keep the metadata we downloaded against (dataset version ids, cell counts).
    (out_dir.parent / "collection.json").write_text(json.dumps(collection))

    files = list(dissection_files(collection))
    print(f"{len(files)} files, {sum(f[3] for f in files) / 1e9:.1f} GB", flush=True)
    with ThreadPoolExecutor(N_PARALLEL) as pool:
        for message in pool.map(lambda f: download_one(out_dir, *f), files):
            print(message, flush=True)


if __name__ == "__main__":
    main()
