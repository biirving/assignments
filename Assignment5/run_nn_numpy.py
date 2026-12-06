
import sys
import time
from pathlib import Path
import matplotlib.pyplot as plt
from tqdm import tqdm

import numpy as np
from sklearn.metrics import adjusted_rand_score, f1_score, normalized_mutual_info_score

from Assignment5_starter_numpy import SimpleNeuralNetwork, Adam

PROCESSED_DIR = Path(__file__).parent / "data" / "processed"
TRAIN, VAL = 0, 1



def load_split(data, split_code):
    """PCA features and supercluster labels of one split."""
    rows = data["split"] == split_code
    return data["features"][rows], data["supercluster_term"][rows]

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
            indices = rng.permutation(self.size)
            X, y = X[indices], y[indices]
        self.X=X
        self.y=y

    def __iter__(self):
        for index in range(0, self.size, self.batch_size):
            return_dict = {}
            return_dict['x'] = self.X[index:index+self.batch_size]
            # class numbers -> one-hot rows, shape (batch, n_classes)
            labels = self.y[index:index+self.batch_size]
            return_dict['y'] = np.eye(self.n_classes)[labels]
            yield return_dict


def plot(X, y):
    plt.plot(X, y)
    plt.xlabel('time')
    plt.ylabel('loss')
    plt.savefig('loss_fig.png')
    plt.show()



def main():
    n_components = int(sys.argv[1]) if len(sys.argv) > 1 else 31
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0

    data = np.load(PROCESSED_DIR / "features.npz")
    X_train, y_train = load_split(data, TRAIN)
    X_val, y_val = load_split(data, VAL)
    label_names = data["supercluster_term_names"]
    print(f"train {X_train.shape}, val {X_val.shape}, K = {n_components}, seed = {seed}", flush=True)

    layers = [50, 100, 100, 50, n_components]
    model = SimpleNeuralNetwork(layers, random_state=seed)
    optimizer = Adam(model)
    train_batch_size=1024
    val_batch_size=4096
    train_loader = dataLoader(X_train, y_train, batch_size=train_batch_size, n_classes=n_components, random_state=seed)
    val_loader = dataLoader(X_val, y_val, batch_size=val_batch_size, n_classes=n_components, shuffle=False)

    epochs = 5

    loss_array = []
    time_step = 0
    times = []
    best_macro_f1 = -1.0
    best_layers = None
    pbar = tqdm(total=len(X_train), desc='Training prog')

    for epoch in range(epochs):
        for batch in train_loader:
            x, y = batch['x'], batch['y']
            pred = model.forward(x)
            model.backward(x,y)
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
        val_pred = np.concatenate(val_pred)
        val_true = np.concatenate(val_true)
        val_loss /= len(val_true)
        train_loss = np.mean(loss_array[-len(times) // (epoch + 1):])
        accuracy = np.mean(val_pred == val_true)
        macro_f1 = f1_score(val_true, val_pred, average='macro')
        tqdm.write(f"epoch {epoch + 1}: train loss {train_loss:.4f}, val loss {val_loss:.4f}, "
                   f"val accuracy {accuracy:.4f}, val macro-F1 {macro_f1:.4f}")
        # keep the weights of the best epoch so far, judged on validation macro-F1
        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            best_layers = {k: v.copy() for k, v in model.layers.items()}

    model.layers = best_layers
    np.savez(PROCESSED_DIR / f"nn_seed{seed}.npz", **best_layers)
    print(f"best validation macro-F1 {best_macro_f1:.4f}, weights saved")




if __name__ == "__main__":
    main()
