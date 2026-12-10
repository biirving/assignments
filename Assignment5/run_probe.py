"""Linear probes on the hidden layers of the from-scratch network (Part 4).

For the input and for each hidden layer of the base network, fit a linear (softmax) classifier on
the activations and score it on the validation split. Targets: the supercluster the network was
trained on, and four things it was never told about: the finer atlas cluster, the K = 31 GMM
component, the brain region and the donor. The network weights are frozen. The probe itself is a
library model (torch autograd + L-BFGS); the test split is not touched.

Usage: python run_probe.py [seed]
Output: data/processed/probe_seed{seed}.npz and fig_probe_seed{seed}.png
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import f1_score

from Assignment5_starter import SimpleNeuralNetwork
from run_baselines import PROCESSED_DIR, TRAIN, VAL
from run_nn import gmm_responsibilities

N_PROBE_TRAIN = 500_000  # training nuclei used to fit each probe


def load_network(seed):
    """The base network with the weights run_nn.py saved for this seed."""
    saved = np.load(PROCESSED_DIR / f"nn_seed{seed}.npz")
    keys = sorted(saved.files, key=lambda k: int(k.split("_")[1]))
    model = SimpleNeuralNetwork([saved[keys[0]].shape[0]] + [saved[k].shape[1] for k in keys])
    for k in keys:
        model.layers[k] = model._to_tensor(saved[k])
    return model


def layer_activations(model, X, batch_size=65536):
    """What goes into each layer: [input, hidden 1, hidden 2, ...], each of shape (n, units), on the GPU."""
    parts = [[] for _ in range(model.n_layers)]
    for start in range(0, len(X), batch_size):
        model.forward(X[start:start + batch_size])
        for i in range(model.n_layers):
            parts[i].append(model.forward_cache[f"layer_{i}"])
    return [torch.cat(p) for p in parts]


def fit_probe(A_train, y_train, A_val, n_classes, max_iter=300):
    """Softmax regression on standardized activations. Returns the predicted class of each validation row."""
    mean, std = A_train.mean(dim=0), A_train.std(dim=0) + 1e-6
    A_train, A_val = (A_train - mean) / std, (A_val - mean) / std
    probe = torch.nn.Linear(A_train.shape[1], n_classes, device=A_train.device)
    torch.nn.init.zeros_(probe.weight)
    torch.nn.init.zeros_(probe.bias)
    optimizer = torch.optim.LBFGS(probe.parameters(), max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(probe(A_train), y_train)
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        return probe(A_val).argmax(dim=1).cpu().numpy()


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    data = np.load(PROCESSED_DIR / "features.npz")
    train_rows = np.flatnonzero(data["split"] == TRAIN)
    train_rows = np.sort(np.random.default_rng(seed).choice(train_rows, N_PROBE_TRAIN, replace=False))
    val_rows = np.flatnonzero(data["split"] == VAL)
    X_train, X_val = data["features"][train_rows], data["features"][val_rows]

    targets = {
        "supercluster (31)": data["supercluster_term"],
        "atlas cluster (461)": data["cluster_id"],
        "brain region (10)": data["Region"],
        "donor (4)": data["donor_id"],
    }
    targets = {name: (values[train_rows], values[val_rows]) for name, values in targets.items()}
    targets["GMM component (31)"] = (gmm_responsibilities(X_train).argmax(axis=1),
                                     gmm_responsibilities(X_val).argmax(axis=1))

    model = load_network(seed)
    A_train, A_val = layer_activations(model, X_train), layer_activations(model, X_val)
    layer_names = ["input"] + [f"hidden {i}" for i in range(1, model.n_layers)]
    print("layers:", ", ".join(f"{name} ({a.shape[1]})" for name, a in zip(layer_names, A_train)))

    results = {}
    print(f"\n{'target':22s} {'metric':9s} {'majority':>8s} " + " ".join(f"{name:>9s}" for name in layer_names))
    for target, (y_train, y_val) in targets.items():
        # relabel to 0..n-1 (cluster ids are not contiguous)
        classes, y_all = np.unique(np.concatenate([y_train, y_val]), return_inverse=True)
        y_train, y_val = y_all[:len(y_train)], y_all[len(y_train):]
        majority = np.bincount(y_train, minlength=len(classes)).argmax()
        accuracy, macro_f1 = [float(np.mean(y_val == majority))], [np.nan]
        y_train_gpu = torch.as_tensor(y_train, device=model.device)
        for a_train, a_val in zip(A_train, A_val):
            pred = fit_probe(a_train, y_train_gpu, a_val, len(classes))
            accuracy.append(float(np.mean(pred == y_val)))
            macro_f1.append(f1_score(y_val, pred, average="macro", zero_division=0))
        results[target] = (accuracy, macro_f1)
        print(f"{target:22s} {'accuracy':9s} " + " ".join(f"{v:9.4f}" for v in accuracy))
        print(f"{'':22s} {'macro-F1':9s} {'':>8s} " + " ".join(f"{v:9.4f}" for v in macro_f1[1:]), flush=True)

    np.savez(PROCESSED_DIR / f"probe_seed{seed}.npz", targets=list(results), layers=layer_names,
             accuracy=np.array([r[0] for r in results.values()]), macro_f1=np.array([r[1] for r in results.values()]))

    fig, axis = plt.subplots(figsize=(6, 4))
    for target, (accuracy, _) in results.items():
        axis.plot(layer_names, accuracy[1:], marker="o", label=target)
    axis.set_ylabel("linear probe accuracy (validation)")
    axis.legend()
    fig.tight_layout()
    fig.savefig(Path(__file__).parent / f"fig_probe_seed{seed}.png", dpi=150)


if __name__ == "__main__":
    main()
