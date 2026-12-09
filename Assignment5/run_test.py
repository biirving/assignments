"""The one test-set evaluation (Part 4.1): majority class, logistic regression and the base network.

Nothing is selected here. The models and their settings were fixed on the validation split.

Usage: python run_test.py
Output: data/processed/test_results.npz
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from run_baselines import PROCESSED_DIR, TRAIN, load_split, network_predictions

TEST = 2
SEEDS = [0, 1, 2]


def scores(y_true, y_pred, n_classes):
    """(accuracy, macro-F1)"""
    macro_f1 = f1_score(y_true, y_pred, average="macro", labels=np.arange(n_classes), zero_division=0)
    return float(np.mean(y_true == y_pred)), float(macro_f1)


def main():
    data = np.load(PROCESSED_DIR / "features.npz")
    X_train, y_train = load_split(data, TRAIN)
    X_test, y_test = load_split(data, TEST)
    n_classes = len(data["supercluster_term_names"])
    print(f"train {X_train.shape}, test {X_test.shape}", flush=True)

    majority = np.bincount(y_train, minlength=n_classes).argmax()
    majority_scores = scores(y_test, np.full(len(y_test), majority), n_classes)

    # same settings as run_baselines.py
    scaler = StandardScaler().fit(X_train)
    logistic = LogisticRegression(max_iter=300, random_state=0).fit(scaler.transform(X_train), y_train)
    logistic_scores = scores(y_test, logistic.predict(scaler.transform(X_test)), n_classes)

    network_scores = np.array([scores(y_test, network_predictions(X_test, seed), n_classes) for seed in SEEDS])

    print(f"{'majority class':22s} accuracy {majority_scores[0]:.4f}  macro-F1 {majority_scores[1]:.4f}")
    print(f"{'logistic regression':22s} accuracy {logistic_scores[0]:.4f}  macro-F1 {logistic_scores[1]:.4f}")
    for seed, (accuracy, macro_f1) in zip(SEEDS, network_scores):
        print(f"{f'base network, seed {seed}':22s} accuracy {accuracy:.4f}  macro-F1 {macro_f1:.4f}")
    mean, std = network_scores.mean(axis=0), network_scores.std(axis=0)
    print(f"{'base network':22s} accuracy {mean[0]:.4f} +- {std[0]:.4f}  macro-F1 {mean[1]:.4f} +- {std[1]:.4f}")

    np.savez(PROCESSED_DIR / "test_results.npz", majority=majority_scores, logistic=logistic_scores,
             network=network_scores, seeds=SEEDS)


if __name__ == "__main__":
    main()
