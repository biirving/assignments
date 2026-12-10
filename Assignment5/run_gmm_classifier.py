"""Score the from-scratch GMM as a classifier, to put it on the same scale as the network (Part 4).

Each component is named after the supercluster most of its training nuclei belong to, and every
validation nucleus gets the name of its highest-responsibility component. Labels are used only to
name the components, after fitting. The test split is not touched.

Usage: python run_gmm_classifier.py
Output: data/processed/gmm_classifier.npz
"""

import numpy as np
from sklearn.metrics import f1_score

from Assignment5_starter import GaussianMixtureEM
from run_gmm import PROCESSED_DIR, TRAIN, VAL, load_split

COMPONENT_COUNTS = [31, 50, 100]
SEEDS = [0, 1, 2]


def main():
    data = np.load(PROCESSED_DIR / "features.npz")
    X_train, y_train = load_split(data, TRAIN)
    X_val, y_val = load_split(data, VAL)
    n_classes = len(data["supercluster_term_names"])

    rows = []
    print(f"{'K':>4s} {'seed':>4s} {'accuracy':>8s} {'macro-F1':>8s} {'classes predicted':>17s}", flush=True)
    for n_components in COMPONENT_COUNTS:
        for seed in SEEDS:
            gmm = GaussianMixtureEM(n_components, max_iter=300, tol=1e-5, random_state=seed).fit(X_train)
            train_component = gmm.predict_proba(X_train).argmax(axis=1)
            val_component = gmm.predict_proba(X_val).argmax(axis=1)
            # rows: components, columns: superclusters, counted on the training split
            counts = np.zeros((n_components, n_classes), dtype=np.int64)
            np.add.at(counts, (train_component, y_train), 1)
            component_label = counts.argmax(axis=1)
            pred = component_label[val_component]
            accuracy = np.mean(pred == y_val)
            macro_f1 = f1_score(y_val, pred, average="macro", labels=np.arange(n_classes), zero_division=0)
            rows.append((n_components, seed, accuracy, macro_f1, len(np.unique(component_label))))
            print(f"{n_components:4d} {seed:4d} {accuracy:8.4f} {macro_f1:8.4f} {rows[-1][4]:17d}", flush=True)

    table = np.array(rows, dtype=np.float64)
    for n_components in COMPONENT_COUNTS:
        part = table[table[:, 0] == n_components]
        print(f"K = {n_components}: accuracy {part[:, 2].mean():.4f} +- {part[:, 2].std():.4f}, "
              f"macro-F1 {part[:, 3].mean():.4f} +- {part[:, 3].std():.4f}")
    np.savez(PROCESSED_DIR / "gmm_classifier.npz", table=table,
             columns=["n_components", "seed", "accuracy", "macro_f1", "classes_predicted"])


if __name__ == "__main__":
    main()
