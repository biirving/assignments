"""Leave-one-donor-out evaluation of the from-scratch network (Part 4).

For each donor: train the base network on the training-split nuclei of the other three donors,
early-stop on their validation-split nuclei, then score on the held-out donor's validation-split
nuclei. The network of run_nn.py (which saw all four donors in training) is scored on the same
nuclei for comparison. The test split is not touched.

Caveat: the preprocessing (gene selection, scaling, PCA) was fit once on the full training split,
so the held-out donor's training-split nuclei did influence the features, though never the labels.

Usage: python run_donor_holdout.py [seed]
Output: data/processed/donor_holdout_seed{seed}.npz
"""

import sys

import numpy as np
import torch
from sklearn.metrics import f1_score

from Assignment5_starter import SimpleNeuralNetwork, Adam
from run_baselines import PROCESSED_DIR, TRAIN, VAL, network_predictions
from run_nn import VARIANTS, dataLoader

N_CLASSES = 31


def predict(model, X, batch_size=65536):
    return torch.cat([model.forward(X[i:i + batch_size]).argmax(dim=1) for i in range(0, len(X), batch_size)]).cpu().numpy()


def macro_f1(y_true, y_pred):
    """Macro-F1 over the classes the held-out donor actually has."""
    return f1_score(y_true, y_pred, average="macro", labels=np.unique(y_true), zero_division=0)


def train(X_train, y_train, X_val, y_val, seed, max_epochs=50, patience=5, batch_size=1024):
    """Same recipe as run_nn.py: Adam, batch 1024, early stopping on validation macro-F1."""
    model = SimpleNeuralNetwork([X_train.shape[1]] + VARIANTS["base"] + [N_CLASSES], random_state=seed)
    optimizer = Adam(model)
    X_train, X_val = model._to_tensor(X_train), model._to_tensor(X_val)
    y_train = torch.as_tensor(y_train, dtype=torch.long, device=model.device)
    loader = dataLoader(X_train, y_train, batch_size=batch_size, n_classes=N_CLASSES, random_state=seed)
    best_score, best_epoch, best_layers = -1.0, 0, None
    for epoch in range(1, max_epochs + 1):
        for batch in loader:
            model.forward(batch["x"])
            model.backward(batch["x"], batch["y"])
            optimizer.step()
        score = macro_f1(y_val, predict(model, X_val))
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_layers = {k: v.clone() for k, v in model.layers.items()}
        elif epoch - best_epoch >= patience:
            break
    model.layers = best_layers
    return model, best_epoch, best_score


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    data = np.load(PROCESSED_DIR / "features.npz")
    X, y, split, donor = data["features"], data["supercluster_term"], data["split"], data["donor_id"]
    donor_names = data["donor_id_names"]

    rows = []
    print(f"{'held-out donor':15s} {'train n':>8s} {'eval n':>7s} {'classes':>7s} {'epoch':>5s} "
          f"{'acc held-out':>12s} {'acc seen':>9s} {'F1 held-out':>11s} {'F1 seen':>8s}", flush=True)
    for d, name in enumerate(donor_names):
        train_rows = (split == TRAIN) & (donor != d)
        stop_rows = (split == VAL) & (donor != d)
        eval_rows = (split == VAL) & (donor == d)
        model, best_epoch, _ = train(X[train_rows], y[train_rows], X[stop_rows], y[stop_rows], seed)
        held_out_pred = predict(model, model._to_tensor(X[eval_rows]))
        seen_pred = network_predictions(X[eval_rows], seed)  # run_nn.py network, trained with this donor
        y_eval = y[eval_rows]
        row = (d, train_rows.sum(), eval_rows.sum(), len(np.unique(y_eval)), best_epoch,
               np.mean(held_out_pred == y_eval), np.mean(seen_pred == y_eval),
               macro_f1(y_eval, held_out_pred), macro_f1(y_eval, seen_pred))
        rows.append(row)
        print(f"{name:15s} {row[1]:8d} {row[2]:7d} {row[3]:7d} {row[4]:5d} "
              f"{row[5]:12.4f} {row[6]:9.4f} {row[7]:11.4f} {row[8]:8.4f}", flush=True)

    np.savez(PROCESSED_DIR / f"donor_holdout_seed{seed}.npz", table=np.array(rows, dtype=np.float64),
             columns=["donor", "n_train", "n_eval", "n_classes", "best_epoch", "accuracy_held_out",
                      "accuracy_seen", "macro_f1_held_out", "macro_f1_seen"], donor_names=donor_names)


if __name__ == "__main__":
    main()
