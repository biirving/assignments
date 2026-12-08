"""Baselines for Part 4 on the same 50 PCA features: majority class and multinomial logistic regression.

Compared on the validation split against the from-scratch network saved by run_nn.py.
The test split is not touched here.

Usage: python run_baselines.py [seed]
Output: data/processed/baselines_seed{seed}.npz (validation predictions and per-class recall)
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.preprocessing import StandardScaler

from Assignment5_starter import SimpleNeuralNetwork

PROCESSED_DIR = Path(__file__).parent / "data" / "processed"
TRAIN, VAL = 0, 1


def load_split(data, split_code):
    """PCA features and supercluster labels of one split."""
    rows = data["split"] == split_code
    return data["features"][rows], data["supercluster_term"][rows]


def network_probabilities(X, seed, batch_size=65536):
    """Class probabilities from the network weights that run_nn.py saved for this seed."""
    saved = np.load(PROCESSED_DIR / f"nn_seed{seed}.npz")
    keys = sorted(saved.files, key=lambda k: int(k.split("_")[1]))
    layer_sizes = [saved[keys[0]].shape[0]] + [saved[k].shape[1] for k in keys]
    model = SimpleNeuralNetwork(layer_sizes)
    for k in keys:
        model.layers[k] = model._to_tensor(saved[k])
    probabilities = [
        model.forward(X[start:start + batch_size]).cpu().numpy()
        for start in range(0, len(X), batch_size)
    ]
    return np.concatenate(probabilities)


def network_predictions(X, seed):
    """Predicted classes from the network weights that run_nn.py saved for this seed."""
    return network_probabilities(X, seed).argmax(axis=1)


def report(name, y_true, y_pred, n_classes):
    accuracy = np.mean(y_true == y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", labels=np.arange(n_classes), zero_division=0)
    print(f"{name:22s} accuracy {accuracy:.4f}  macro-F1 {macro_f1:.4f}")
    return recall_score(y_true, y_pred, average=None, labels=np.arange(n_classes), zero_division=0)


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    data = np.load(PROCESSED_DIR / "features.npz")
    X_train, y_train = load_split(data, TRAIN)
    X_val, y_val = load_split(data, VAL)
    label_names = data["supercluster_term_names"]
    n_classes = len(label_names)
    print(f"train {X_train.shape}, val {X_val.shape}", flush=True)

    majority = np.bincount(y_train, minlength=n_classes).argmax()
    majority_pred = np.full(len(y_val), majority)

    # scaling is fit on the training split only; it just helps the solver converge
    scaler = StandardScaler().fit(X_train)
    start = time.time()
    logistic = LogisticRegression(max_iter=300, random_state=seed)
    logistic.fit(scaler.transform(X_train), y_train)
    print(f"logistic regression: {int(logistic.n_iter_[0])} iterations in {time.time() - start:.0f} s", flush=True)
    logistic_pred = logistic.predict(scaler.transform(X_val))

    network_pred = network_predictions(X_val, seed)

    print("\nvalidation split")
    recalls = {
        "majority": report(f"majority ({label_names[majority]})", y_val, majority_pred, n_classes),
        "logistic": report("logistic regression", y_val, logistic_pred, n_classes),
        "network": report("from-scratch network", y_val, network_pred, n_classes),
    }

    counts = np.bincount(y_val, minlength=n_classes)
    print(f"\n{'supercluster':38s} {'val nuclei':>10s} {'logistic':>9s} {'network':>9s}   (recall)")
    for c in np.argsort(recalls["network"]):
        print(f"{label_names[c]:38s} {counts[c]:10d} {recalls['logistic'][c]:9.3f} {recalls['network'][c]:9.3f}")

    np.savez(
        PROCESSED_DIR / f"baselines_seed{seed}.npz",
        y_val=y_val, majority_pred=majority_pred, logistic_pred=logistic_pred, network_pred=network_pred,
        recall_logistic=recalls["logistic"], recall_network=recalls["network"],
    )


if __name__ == "__main__":
    main()
