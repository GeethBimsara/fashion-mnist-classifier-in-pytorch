"""
Fashion-MNIST Classifier in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - load_fashion_mnist
import gzip
import os
import tempfile

import numpy as np
import requests
import torch


def load_fashion_mnist(n_train: int = 10000, n_test: int = 2000) :
    base_url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/"
    files = {
        "train_images": "train-images-idx3-ubyte.gz",
        "train_labels": "train-labels-idx1-ubyte.gz",
        "test_images": "t10k-images-idx3-ubyte.gz",
        "test_labels": "t10k-labels-idx1-ubyte.gz",
    }

    temp_dir = tempfile.gettempdir()
    local_paths= {}

    for key, filename in files.items():
        path = os.path.join(temp_dir, filename)
        local_paths[key] = path

        if not os.path.exists(path):
            url = base_url + filename
            with requests.get(url, stream=True, timeout=60) as response:
                response.raise_for_status()
                with open(path, "wb") as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)

    def _read_idx(path , offset):
        with gzip.open(path, "rb") as f:
            data = f.read()
        return np.frombuffer(data, dtype=np.uint8, offset=offset)

    x_train_np = _read_idx(local_paths["train_images"], offset=16).reshape(-1, 28, 28)[:n_train]
    y_train_np = _read_idx(local_paths["train_labels"], offset=8)[:n_train]
    x_test_np = _read_idx(local_paths["test_images"], offset=16).reshape(-1, 28, 28)[:n_test]
    y_test_np = _read_idx(local_paths["test_labels"], offset=8)[:n_test]

    return {
        "X_train": torch.from_numpy(x_train_np.copy()).to(dtype=torch.float32) / 255.0,
        "y_train": torch.from_numpy(y_train_np.copy()).to(dtype=torch.int64),
        "X_test": torch.from_numpy(x_test_np.copy()).to(dtype=torch.float32) / 255.0,
        "y_test": torch.from_numpy(y_test_np.copy()).to(dtype=torch.int64),
    }

# Step 2 - FashionDataset
class FashionDataset(Dataset):
    def __init__(self, X, y, mean=0.2860, std=0.3530):
        self.X = X
        self.y = y
        self.mean = mean
        self.std = std

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return ((self.X[i] - self.mean) / self.std, self.y[i])

# Step 3 - make_loaders (not yet solved)
# TODO: implement

# Step 4 - MLP (not yet solved)
# TODO: implement

# Step 5 - train_one_epoch (not yet solved)
# TODO: implement

# Step 6 - evaluate (not yet solved)
# TODO: implement

# Step 7 - fit (not yet solved)
# TODO: implement

# Step 8 - lr_range_test (not yet solved)
# TODO: implement

# Step 9 - random_search (not yet solved)
# TODO: implement

# Step 10 - test_accuracy (not yet solved)
# TODO: implement

# Step 11 - save_model (not yet solved)
# TODO: implement

# Step 12 - predict_classes (not yet solved)
# TODO: implement

