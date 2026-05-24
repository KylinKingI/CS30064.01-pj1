import numpy as np
import os
import pickle
from tqdm import tqdm


class RunnerV2:
    """
    Improved runner: evaluates once per epoch, tracks epoch-level metrics.
    """
    def __init__(self, model, optimizer, metric, loss_fn, batch_size=32, scheduler=None):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.metric = metric
        self.scheduler = scheduler
        self.batch_size = batch_size

        self.train_loss_history = []
        self.train_acc_history = []
        self.val_loss_history = []
        self.val_acc_history = []
        self.best_val_acc = 0
        self.best_model_path = None

    def evaluate(self, X, y):
        logits = self.model(X)
        loss = self.loss_fn(logits, y)
        acc = self.metric(logits, y)
        return acc, loss

    def train(self, train_X, train_y, val_X, val_y, num_epochs=10, save_dir='./best_models', log_iters=None):
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        n_samples = train_X.shape[0]
        n_batches = n_samples // self.batch_size

        for epoch in range(num_epochs):
            idx = np.random.permutation(n_samples)
            X_shuffled = train_X[idx]
            y_shuffled = train_y[idx]

            epoch_loss = 0
            epoch_acc = 0

            for batch_idx in range(n_batches):
                start = batch_idx * self.batch_size
                end = start + self.batch_size
                batch_X = X_shuffled[start:end]
                batch_y = y_shuffled[start:end]

                logits = self.model(batch_X)
                loss = self.loss_fn(logits, batch_y)
                self.loss_fn.backward()
                self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()

                epoch_loss += loss
                epoch_acc += self.metric(logits, batch_y)

                if log_iters and (batch_idx % log_iters == 0):
                    val_acc, val_loss = self.evaluate(val_X, val_y)
                    print(f'  Batch {batch_idx}/{n_batches}: Train loss={loss:.4f}, Train acc={self.metric(logits, batch_y):.4f}, Val acc={val_acc:.4f}')

            epoch_loss /= max(n_batches, 1)
            epoch_acc /= max(n_batches, 1)

            val_acc, val_loss = self.evaluate(val_X, val_y)

            self.train_loss_history.append(epoch_loss)
            self.train_acc_history.append(epoch_acc)
            self.val_loss_history.append(val_loss)
            self.val_acc_history.append(val_acc)

            print(f'Epoch {epoch + 1}/{num_epochs}: Train loss={epoch_loss:.4f}, Train acc={epoch_acc:.4f}, Val loss={val_loss:.4f}, Val acc={val_acc:.4f}')

            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                save_path = os.path.join(save_dir, f'best_model.pickle')
                self.model.save_model(save_path)
                self.best_model_path = save_path
                print(f'  -> Best model saved (val_acc={val_acc:.4f})')

        print(f'Training complete. Best val acc: {self.best_val_acc:.4f}')
        return self.best_val_acc


def load_mnist_data(data_dir='./dataset/MNIST', val_size=10000):
    """Load MNIST data, normalize, and split."""
    import gzip
    from struct import unpack

    train_images_path = os.path.join(data_dir, 'train-images-idx3-ubyte.gz')
    train_labels_path = os.path.join(data_dir, 'train-labels-idx1-ubyte.gz')
    test_images_path = os.path.join(data_dir, 't10k-images-idx3-ubyte.gz')
    test_labels_path = os.path.join(data_dir, 't10k-labels-idx1-ubyte.gz')

    with gzip.open(train_images_path, 'rb') as f:
        magic, num, rows, cols = unpack('>4I', f.read(16))
        train_imgs = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, 28 * 28)

    with gzip.open(train_labels_path, 'rb') as f:
        magic, num = unpack('>2I', f.read(8))
        train_labs = np.frombuffer(f.read(), dtype=np.uint8)

    with gzip.open(test_images_path, 'rb') as f:
        magic, num, rows, cols = unpack('>4I', f.read(16))
        test_imgs = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, 28 * 28)

    with gzip.open(test_labels_path, 'rb') as f:
        magic, num = unpack('>2I', f.read(8))
        test_labs = np.frombuffer(f.read(), dtype=np.uint8)

    # Shuffle train set
    idx = np.random.permutation(np.arange(len(train_imgs)))
    train_imgs = train_imgs[idx]
    train_labs = train_labs[idx]

    # Split
    val_imgs = train_imgs[:val_size]
    val_labs = train_labs[:val_size]
    train_imgs = train_imgs[val_size:]
    train_labs = train_labs[val_size:]

    # Normalize
    train_imgs = train_imgs.astype(np.float32) / 255.0
    val_imgs = val_imgs.astype(np.float32) / 255.0
    test_imgs = test_imgs.astype(np.float32) / 255.0

    return (train_imgs, train_labs), (val_imgs, val_labs), (test_imgs, test_labs)
