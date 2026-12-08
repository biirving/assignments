
import sys
import time
from pathlib import Path
import matplotlib.pyplot as plt
from tqdm import tqdm

import numpy as np
import torch
from sklearn.metrics import adjusted_rand_score, f1_score, normalized_mutual_info_score

from Assignment5_starter import GaussianMixtureEM, SimpleNeuralNetwork, Adam

PROCESSED_DIR = Path(__file__).parent / "data" / "processed"
TRAIN, VAL = 0, 1

# hidden layer sizes of each network variant (Part 4)
VARIANTS = {
    'base': [100, 100, 50],
    'one_hidden': [100],
    # same hidden layers as base, but the input is the 50 PCs plus the GMM responsibilities
    'gmm_features': [100, 100, 50],
    # same network as base, trained with a class-weighted loss (weights inversely proportional to class size)
    'class_weighted': [100, 100, 50],
}
GMM_FILE = "gmm_k31_seed0.npz"



def load_split(data, split_code):
    """PCA features and supercluster labels of one split."""
    rows = data["split"] == split_code
    return data["features"][rows], data["supercluster_term"][rows]

def gmm_responsibilities(X):
    """Responsibilities of the GMM saved by run_gmm.py (fit on the training split, without labels)."""
    saved = np.load(PROCESSED_DIR / GMM_FILE)
    gmm = GaussianMixtureEM(len(saved["weights"]))
    gmm.weights = gmm._to_tensor(saved["weights"])
    gmm.means = gmm._to_tensor(saved["means"])
    gmm.cov = gmm._to_tensor(saved["cov"])
    return gmm.predict_proba(X)


class dataLoader:
    def __init__(self, X, y, batch_size, n_classes, shuffle=True, random_state=None):
        """One loader per split. `for batch in loader` goes through the split once."""
        self.size=len(X)
        self.batch_size=batch_size
        self.n_classes=n_classes
        if shuffle:
            # First: shuffle them
            # Then: we can grab our indices
            rng = np.random.default_rng(random_state)
            indices = torch.as_tensor(rng.permutation(self.size), device=X.device)
            X, y = X[indices], y[indices]
        self.X=X
        self.y=y

    def __iter__(self):
        for index in range(0, self.size, self.batch_size):
            return_dict = {}
            return_dict['x'] = self.X[index:index+self.batch_size]
            # class numbers -> one-hot rows, shape (batch, n_classes)
            labels = self.y[index:index+self.batch_size]
            return_dict['y'] = torch.eye(self.n_classes, device=labels.device)[labels]
            yield return_dict


def plot(X, y):
    plt.plot(X, y)
    plt.xlabel('time')
    plt.ylabel('loss')
    plt.savefig('loss_fig.png')
    plt.show()



def plot_training(times, loss_array, history, train_size, path):
    """Training curves for the report: loss on the left, validation metrics on the right."""
    epoch_ends = np.arange(1, len(history['val_loss']) + 1) * train_size
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    left.plot(times, loss_array, color='lightgray', label='train, per batch')
    left.plot(epoch_ends, history['train_loss'], marker='o', label='train, epoch mean')
    left.plot(epoch_ends, history['val_loss'], marker='o', label='validation')
    left.set_yscale('log')
    left.set_xlabel('training nuclei seen')
    left.set_ylabel('cross-entropy loss')
    left.legend()
    right.plot(epoch_ends, history['val_accuracy'], marker='o', label='validation accuracy')
    right.plot(epoch_ends, history['val_macro_f1'], marker='o', label='validation macro-F1')
    right.set_xlabel('training nuclei seen')
    right.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    n_components = int(sys.argv[1]) if len(sys.argv) > 1 else 31
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    variant = sys.argv[3] if len(sys.argv) > 3 else 'base'
    # the base network keeps its original file names; variants get their name in the file name
    tag = '' if variant == 'base' else f'_{variant}'

    data = np.load(PROCESSED_DIR / "features.npz")
    X_train, y_train = load_split(data, TRAIN)
    X_val, y_val = load_split(data, VAL)
    label_names = data["supercluster_term_names"]
    if variant == 'gmm_features':
        X_train = np.hstack([X_train, gmm_responsibilities(X_train).astype(np.float32)])
        X_val = np.hstack([X_val, gmm_responsibilities(X_val).astype(np.float32)])
    print(f"train {X_train.shape}, val {X_val.shape}, K = {n_components}, seed = {seed}, variant = {variant}", flush=True)

    layers = [X_train.shape[1]] + VARIANTS[variant] + [n_components]
    model = SimpleNeuralNetwork(layers, random_state=seed)
    optimizer = Adam(model)
    # the whole split lives on the model's device, so batches are just slices of it
    X_train, X_val = model._to_tensor(X_train), model._to_tensor(X_val)
    y_train = torch.as_tensor(y_train, dtype=torch.long, device=model.device)
    y_val = torch.as_tensor(y_val, dtype=torch.long, device=model.device)
    class_weights = None
    if variant == 'class_weighted':
        # "balanced" weights n / (n_classes * n_c) from the training split: mean weight over training nuclei is 1
        counts = torch.bincount(y_train, minlength=n_components).to(model.dtype)
        class_weights = len(y_train) / (n_components * counts)
    train_batch_size=1024
    val_batch_size=4096
    train_loader = dataLoader(X_train, y_train, batch_size=train_batch_size, n_classes=n_components, random_state=seed)
    val_loader = dataLoader(X_val, y_val, batch_size=val_batch_size, n_classes=n_components, shuffle=False)

    # upper limit; training stops earlier once validation macro-F1 has not improved for `patience` epochs
    epochs = 50
    patience = 5

    loss_array = []
    time_step = 0
    times = []
    best_macro_f1 = -1.0
    best_layers = None
    best_epoch = 0
    history = {'train_loss': [], 'val_loss': [], 'val_accuracy': [], 'val_macro_f1': []}
    pbar = tqdm(total=len(X_train), desc='Training prog')

    for epoch in range(epochs):
        for batch in train_loader:
            x, y = batch['x'], batch['y']
            pred = model.forward(x)
            # only the gradient is weighted; the logged loss stays the plain cross-entropy so variants are comparable
            sample_weight = None if class_weights is None else class_weights[y.argmax(dim=1)]
            model.backward(x, y, sample_weight)
            optimizer.step()
            loss = model.cross_entropy_loss(pred, y)
            loss_array.append(loss)
            times.append(time_step)
            time_step += train_batch_size
            pbar.update(train_batch_size)
        plot(times, loss_array)

        val_loss = 0.0
        val_pred, val_true = [], []
        for batch in val_loader:
            x, y = batch['x'], batch['y']
            pred = model.forward(x)
            # the loss is a mean over the batch: weight by batch size so the last short batch counts right
            val_loss += model.cross_entropy_loss(pred, y) * len(x)
            val_pred.append(pred.argmax(axis=1))
            val_true.append(y.argmax(axis=1))
        val_pred = torch.cat(val_pred).cpu().numpy()
        val_true = torch.cat(val_true).cpu().numpy()
        val_loss /= len(val_true)
        train_loss = np.mean(loss_array[-len(times) // (epoch + 1):])
        accuracy = np.mean(val_pred == val_true)
        macro_f1 = f1_score(val_true, val_pred, average='macro')
        tqdm.write(f"epoch {epoch + 1}: train loss {train_loss:.4f}, val loss {val_loss:.4f}, "
                   f"val accuracy {accuracy:.4f}, val macro-F1 {macro_f1:.4f}")
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_accuracy'].append(accuracy)
        history['val_macro_f1'].append(macro_f1)
        # keep the weights of the best epoch so far, judged on validation macro-F1
        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            best_epoch = epoch + 1
            best_layers = {k: v.clone() for k, v in model.layers.items()}
        elif epoch + 1 - best_epoch >= patience:
            tqdm.write(f"no improvement in {patience} epochs, stopping")
            break

    model.layers = best_layers
    np.savez(PROCESSED_DIR / f"nn{tag}_seed{seed}.npz", **{k: v.cpu().numpy() for k, v in best_layers.items()})
    np.savez(PROCESSED_DIR / f"nn_history{tag}_seed{seed}.npz", best_epoch=best_epoch, **history)
    plot_training(times, loss_array, history, len(X_train), Path(__file__).parent / f"fig_nn_training{tag}_seed{seed}.png")
    print(f"best validation macro-F1 {best_macro_f1:.4f} at epoch {best_epoch}, weights saved")




if __name__ == "__main__":
    main()
