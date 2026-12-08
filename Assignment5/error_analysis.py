"""Where does the network go wrong, and does the GMM know? (Part 4: link to Part 2, subgroups)

Uses the base network (run_nn.py) and the K = 31 GMM (run_gmm.py), both for the same seed,
on the validation split. The test split is not touched here.

Usage: python error_analysis.py [seed]
Output: data/processed/error_analysis_seed{seed}.npz and fig_error_analysis_seed{seed}.png
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

from run_baselines import PROCESSED_DIR, VAL, network_probabilities
from run_nn import gmm_responsibilities


def entropy(p):
    """Entropy of each row of probabilities, in nats."""
    return -np.sum(p * np.log(p + 1e-300), axis=1)


def by_component(component, y, wrong, label_names):
    """One row per GMM component: size, the supercluster it mostly holds, and the network error rate."""
    rows = []
    for k in np.unique(component):
        inside = component == k
        counts = np.bincount(y[inside], minlength=len(label_names))
        rows.append((k, inside.sum(), counts.argmax(), counts.max() / inside.sum(), wrong[inside].mean()))
    rows.sort(key=lambda r: -r[4])
    print(f"\n{'comp':>4s} {'nuclei':>7s} {'purity':>7s} {'net error':>9s}  main supercluster")
    for k, n, top, purity, error in rows:
        print(f"{k:4d} {n:7d} {purity:7.3f} {error:9.4f}  {label_names[top]}")
    table = np.array(rows, dtype=np.float64)
    rho, p_value = spearmanr(table[:, 3], table[:, 4])
    print(f"Spearman correlation of component purity with network error rate: {rho:.3f} (p = {p_value:.1e})")
    return table


def by_gmm_certainty(max_responsibility, wrong):
    """Network error rate for nuclei the GMM is more or less sure about."""
    edges = [0.0, 0.5, 0.9, 0.99, 1.0 + 1e-9]
    rows = []
    print(f"\n{'max responsibility':>20s} {'nuclei':>8s} {'share':>7s} {'net error':>9s} {'share of errors':>15s}")
    for low, high in zip(edges[:-1], edges[1:]):
        inside = (max_responsibility >= low) & (max_responsibility < high)
        rows.append((low, min(high, 1.0), inside.sum(), wrong[inside].mean(), wrong[inside].sum() / wrong.sum()))
        print(f"{f'[{low:.2f}, {min(high, 1.0):.2f})':>20s} {inside.sum():8d} {inside.mean():7.1%} "
              f"{wrong[inside].mean():9.4f} {wrong[inside].sum() / wrong.sum():15.1%}")
    return np.array(rows)


def error_prediction(wrong, network_uncertainty, gmm_entropy, component, seed):
    """Can each signal tell the network's errors from its correct predictions? (AUROC, 0.5 = no information)

    The combined models are fit on a random half of the validation nuclei and scored on the other half.
    """
    rng = np.random.default_rng(seed)
    half = rng.random(len(wrong)) < 0.5
    one_hot_component = np.eye(component.max() + 1)[component]

    def combined(features):
        model = LogisticRegression(max_iter=500).fit(features[half], wrong[half])
        return roc_auc_score(wrong[~half], model.predict_proba(features[~half])[:, 1])

    network_only = np.log(network_uncertainty + 1e-12)[:, None]
    results = {
        "network uncertainty (1 - max prob)": roc_auc_score(wrong[~half], network_uncertainty[~half]),
        "GMM responsibility entropy": roc_auc_score(wrong[~half], gmm_entropy[~half]),
        "GMM component (one-hot)": combined(one_hot_component),
        "network uncertainty, refit": combined(network_only),
        "network + GMM entropy": combined(np.hstack([network_only, gmm_entropy[:, None]])),
        "network + GMM entropy + component": combined(np.hstack([network_only, gmm_entropy[:, None], one_hot_component])),
    }
    print("\nAUROC for predicting a network error (held-out half of validation)")
    for name, value in results.items():
        print(f"  {name:36s} {value:.4f}")
    return results


def by_group(name, codes, names, y, pred):
    """Accuracy and macro-F1 inside each donor or brain region."""
    print(f"\n{name:28s} {'nuclei':>8s} {'accuracy':>9s} {'macro-F1':>9s}")
    rows = []
    for code in np.unique(codes):
        inside = codes == code
        accuracy = np.mean(y[inside] == pred[inside])
        # macro-F1 over the superclusters that are present in this group
        macro_f1 = f1_score(y[inside], pred[inside], average="macro", labels=np.unique(y[inside]), zero_division=0)
        rows.append((code, inside.sum(), accuracy, macro_f1))
        print(f"{str(names[code]):28s} {inside.sum():8d} {accuracy:9.4f} {macro_f1:9.4f}")
    return np.array(rows)


def top_confusions(y, pred, label_names, n=10):
    wrong = y != pred
    pairs, counts = np.unique(np.stack([y[wrong], pred[wrong]]), axis=1, return_counts=True)
    print(f"\ntop confusions (true -> predicted), {wrong.sum()} errors in total")
    for index in np.argsort(-counts)[:n]:
        true, predicted = pairs[:, index]
        print(f"  {counts[index]:6d} ({counts[index] / wrong.sum():5.1%})  {label_names[true]} -> {label_names[predicted]}")


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    data = np.load(PROCESSED_DIR / "features.npz")
    rows = data["split"] == VAL
    X, y = data["features"][rows], data["supercluster_term"][rows]
    label_names = data["supercluster_term_names"]

    probabilities = network_probabilities(X, seed)
    pred = probabilities.argmax(axis=1)
    wrong = pred != y
    network_uncertainty = 1.0 - probabilities.max(axis=1)

    responsibilities = gmm_responsibilities(X)
    component = responsibilities.argmax(axis=1)
    max_responsibility = responsibilities.max(axis=1)
    gmm_entropy = entropy(responsibilities)

    print(f"validation nuclei {len(y)}, network errors {wrong.sum()} ({wrong.mean():.2%})")
    component_table = by_component(component, y, wrong, label_names)
    certainty_table = by_gmm_certainty(max_responsibility, wrong)
    auroc = error_prediction(wrong, network_uncertainty, gmm_entropy, component, seed)
    donor_table = by_group("donor", data["donor_id"][rows], data["donor_id_names"], y, pred)
    region_table = by_group("region", data["Region"][rows], data["Region_names"], y, pred)
    top_confusions(y, pred, label_names)

    np.savez(
        PROCESSED_DIR / f"error_analysis_seed{seed}.npz",
        component_table=component_table, certainty_table=certainty_table,
        donor_table=donor_table, region_table=region_table,
        auroc_names=list(auroc), auroc_values=list(auroc.values()),
    )

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4))
    left.scatter(component_table[:, 3], component_table[:, 4], s=20 + component_table[:, 1] / 500)
    for k, _, _, purity, error in component_table[:5]:
        left.annotate(f"{int(k)}", (purity, error), textcoords="offset points", xytext=(5, 3))
    left.set_xlabel("component purity (share of its main supercluster)")
    left.set_ylabel("network error rate in the component")
    left.set_yscale("log")
    labels = [f"[{low:.2f}, {high:.2f})" for low, high in certainty_table[:, :2]]
    right.bar(labels, certainty_table[:, 3])
    right.set_xlabel("GMM max responsibility")
    right.set_ylabel("network error rate")
    fig.tight_layout()
    fig.savefig(Path(__file__).parent / f"fig_error_analysis_seed{seed}.png", dpi=150)


if __name__ == "__main__":
    main()
