"""Sanity checks for the from-scratch network (Part 3.4).

1. Numerical gradient check: backward() against centered finite differences.
2. Library comparison: backward() against torch autograd on the same weights and batch.
3. Overfit a tiny training set: 64 nuclei should be memorized.

Usage: python sanity_checks.py [seed]
"""

import sys
from pathlib import Path

import numpy as np
import torch

from Assignment5_starter import SimpleNeuralNetwork, Adam

PROCESSED_DIR = Path(__file__).parent / "data" / "processed"
TRAIN = 0
N_CLASSES = 31
# small architecture, same shape of problem as the real one (50 PCs in, 31 superclusters out)
LAYERS = [50, 16, 16, N_CLASSES]


def load_small_batch(n, seed):
    """n random training nuclei: features (n, 50) and one-hot labels (n, 31)."""
    data = np.load(PROCESSED_DIR / "features.npz")
    rows = np.flatnonzero(data["split"] == TRAIN)
    chosen = np.sort(np.random.default_rng(seed).choice(rows, n, replace=False))
    X = data["features"][chosen].astype(np.float64)
    labels = data["supercluster_term"][chosen]
    return X, np.eye(N_CLASSES)[labels], labels


def exact_loss(model, X, y):
    """Cross-entropy without the 1e-12 guard that cross_entropy_loss adds inside the log.

    backward() is the gradient of this exact loss. At initialization some true-class probabilities
    on real data are tiny (below 1e-9), where the guard changes the loss enough to show up in a
    finite-difference check, so the check uses the exact loss.
    """
    pred = model.forward(X)
    return float(-torch.sum(model._to_tensor(y) * torch.log(pred)) / pred.shape[0])


def numerical_gradient_check(X, y, seed, n_per_layer=50, eps=1e-5):
    """Nudge single weights up and down and compare the change in loss with backward()."""
    model = SimpleNeuralNetwork(LAYERS, random_state=seed, dtype=torch.float64)
    model.forward(X)
    model.backward(X, y)
    rng = np.random.default_rng(seed)
    worst = 0.0
    for key, weights in model.layers.items():
        for _ in range(n_per_layer):
            i, j = rng.integers(weights.shape[0]), rng.integers(weights.shape[1])
            original = weights[i, j].item()
            weights[i, j] = original + eps
            loss_up = exact_loss(model, X, y)
            weights[i, j] = original - eps
            loss_down = exact_loss(model, X, y)
            weights[i, j] = original
            numerical = (loss_up - loss_down) / (2 * eps)
            analytic = model.gradients[key][i, j].item()
            relative = abs(numerical - analytic) / max(abs(numerical) + abs(analytic), 1e-12)
            worst = max(worst, relative)
    print(f"1. numerical gradient check: worst relative error over "
          f"{n_per_layer * model.n_layers} weights = {worst:.2e}")
    return worst


def autograd_comparison(X, y, seed):
    """Same weights, same batch: my backward() against torch autograd."""
    model = SimpleNeuralNetwork(LAYERS, random_state=seed, dtype=torch.float64)
    model.forward(X)
    model.backward(X, y)

    weights = [model.layers[f"layer_{i}"].clone().requires_grad_(True) for i in range(model.n_layers)]
    latent = model._to_tensor(X)
    for i, w in enumerate(weights):
        latent = latent @ w
        if i < len(weights) - 1:
            latent = torch.relu(latent)
    targets = torch.as_tensor(y.argmax(axis=1), device=latent.device)
    loss = torch.nn.functional.cross_entropy(latent, targets)
    loss.backward()

    worst = max(
        float(torch.max(torch.abs(model.gradients[f"layer_{i}"] - w.grad))) for i, w in enumerate(weights)
    )
    my_loss = exact_loss(model, X, y)
    print(f"2. torch autograd comparison: worst absolute gradient difference = {worst:.2e}, "
          f"loss mine {my_loss:.6f} vs torch {float(loss):.6f}")
    return worst


def overfit_tiny_set(X, y, labels, seed, steps=2000):
    """Full-batch Adam on 64 nuclei. A working network drives the loss to ~0 and gets all 64 right."""
    model = SimpleNeuralNetwork([50, 100, 100, 50, N_CLASSES], random_state=seed, dtype=torch.float64)
    optimizer = Adam(model)
    first = None
    for _ in range(steps):
        pred = model.forward(X)
        if first is None:
            first = model.cross_entropy_loss(pred, y)
        model.backward(X, y)
        optimizer.step()
    pred = model.forward(X)
    last = model.cross_entropy_loss(pred, y)
    accuracy = float(np.mean(pred.argmax(dim=1).cpu().numpy() == labels))
    print(f"3. overfit {len(X)} nuclei ({len(np.unique(labels))} classes): "
          f"loss {first:.4f} -> {last:.2e} after {steps} steps, training accuracy {accuracy:.3f}")
    return last, accuracy


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    X, y, labels = load_small_batch(64, seed)
    gradient_error = numerical_gradient_check(X, y, seed)
    autograd_error = autograd_comparison(X, y, seed)
    final_loss, accuracy = overfit_tiny_set(X, y, labels, seed)
    passed = gradient_error < 1e-6 and autograd_error < 1e-10 and final_loss < 1e-2 and accuracy == 1.0
    print("all checks passed" if passed else "A CHECK FAILED")


if __name__ == "__main__":
    main()
