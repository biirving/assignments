"""Fit the from-scratch GMM for several numbers of components and seeds (Part 2.2).

For every (K, seed): mean log-likelihood on train and validation, BIC on train, and, after fitting
only, agreement with the supercluster labels on validation. Labels are never used to fit or select.

Usage: python run_gmm_sweep.py
Output: data/processed/gmm_sweep.npz and fig_gmm_sweep.png
"""

import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from Assignment5_starter import GaussianMixtureEM
from run_gmm import PROCESSED_DIR, TRAIN, VAL, load_split

COMPONENT_COUNTS = [5, 10, 20, 31, 50, 75, 100]
SEEDS = [0, 1, 2]


def n_parameters(n_components, dim):
    """Free parameters of a diagonal GMM: means, variances, and mixing weights that sum to 1."""
    return n_components * dim + n_components * dim + (n_components - 1)


def main():
    data = np.load(PROCESSED_DIR / "features.npz")
    X_train, _ = load_split(data, TRAIN)
    X_val, y_val = load_split(data, VAL)
    n, dim = X_train.shape

    rows = []
    print(f"{'K':>4s} {'seed':>4s} {'iters':>5s} {'conv':>5s} {'train LL':>10s} {'val LL':>10s} "
          f"{'BIC':>14s} {'unsure':>7s} {'ARI':>6s} {'NMI':>6s} {'sec':>4s}", flush=True)
    for n_components in COMPONENT_COUNTS:
        for seed in SEEDS:
            start = time.time()
            gmm = GaussianMixtureEM(n_components, max_iter=300, tol=1e-5, random_state=seed).fit(X_train)
            train_ll = gmm.log_likelihood_history_[-1]
            responsibilities = gmm.predict_proba(X_val)
            val_ll = gmm.log_likelihood_  # set by the E-step that predict_proba just ran
            bic = -2 * train_ll * n + n_parameters(n_components, dim) * math.log(n)
            hard = responsibilities.argmax(axis=1)
            unsure = float(np.mean(responsibilities.max(axis=1) < 0.9))
            ari = adjusted_rand_score(y_val, hard)
            nmi = normalized_mutual_info_score(y_val, hard)
            rows.append((n_components, seed, gmm.n_iter_, gmm.converged_, train_ll, val_ll, bic, unsure, ari, nmi))
            print(f"{n_components:4d} {seed:4d} {gmm.n_iter_:5d} {str(gmm.converged_):>5s} {train_ll:10.3f} "
                  f"{val_ll:10.3f} {bic:14.0f} {unsure:7.3f} {ari:6.3f} {nmi:6.3f} {time.time() - start:4.0f}",
                  flush=True)

    table = np.array(rows, dtype=np.float64)
    columns = ["n_components", "seed", "n_iter", "converged", "train_ll", "val_ll", "bic", "unsure", "ari", "nmi"]
    np.savez(PROCESSED_DIR / "gmm_sweep.npz", table=table, columns=columns)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for axis, column, label in zip(axes, [5, 6, 8], ["validation mean log-likelihood", "BIC (train)",
                                                    "ARI vs superclusters (validation, after fitting)"]):
        for seed in SEEDS:
            part = table[table[:, 1] == seed]
            axis.plot(part[:, 0], part[:, column], marker="o", label=f"seed {seed}")
        axis.set_xlabel("number of components K")
        axis.set_ylabel(label)
        axis.legend()
    fig.tight_layout()
    fig.savefig(Path(__file__).parent / "fig_gmm_sweep.png", dpi=150)


if __name__ == "__main__":
    main()
