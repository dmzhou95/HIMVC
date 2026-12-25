import os

import numpy as np
from scipy.io import loadmat

DATASETS = {
    "ORL": dict(n=400, c=40, dims=(4096, 3304, 6750)),
    "WebKB": dict(n=1051, c=4, dims=(3204, 584)),
    "ALOI": dict(n=1079, c=10, dims=(64, 64, 77, 13)),
    "Caltech-5V": dict(n=1400, c=7, dims=(40, 254, 1984, 512, 928)),
    "100Leaves": dict(n=1600, c=100, dims=(64, 64, 64)),
    "UCI-Digit": dict(n=2000, c=10, dims=(240, 76, 6)),
    "Mfeat": dict(n=2000, c=10, dims=(216, 76, 64, 6, 240, 47)),
    "CIFAR-10": dict(n=60000, c=10, dims=(512, 1024, 2048)),
    "BDGP": dict(n=2500, c=5, dims=(1750, 79, 256, 120)),
    "MNIST": dict(n=60000, c=10, dims=(342, 1024, 64)),
}
VIEW_KEYS = ("X", "x", "data", "fea", "views", "feature", "features")
LABEL_KEYS = ("Y", "y", "gt", "gnd", "label", "labels", "truth", "truelabel")


def _dense(x):
    return np.asarray(x.toarray() if hasattr(x, "toarray") else x, dtype=np.float64)


def _first_label(value):
    while isinstance(value, np.ndarray) and value.dtype == object:
        value = value.ravel()[0]
    return np.asarray(value)


def _split(content, path):
    label_key = next((key for key in LABEL_KEYS if key in content), None)
    if label_key is None:
        raise KeyError(f"{path}: no label array, expected one of {LABEL_KEYS}")
    labels = _first_label(content[label_key])
    if labels.ndim == 2 and min(labels.shape) > 1:
        labels = labels.argmax(axis=1)
    labels = labels.ravel()
    numbered = sorted((key for key in content if key[:4] == "view" and key[4:].isdigit()), key=lambda key: int(key[4:]))
    if numbered:
        return [content[key] for key in numbered], labels
    view_key = next((key for key in VIEW_KEYS if key in content and content[key].dtype == object), None)
    if view_key is None:
        raise KeyError(f"{path}: no views, expected view1, view2, ... or a cell array named one of {VIEW_KEYS}")
    return list(content[view_key].ravel()), labels


def load_dataset(name, folder):
    for extension in (".npz", ".mat"):
        path = os.path.join(folder, name + extension)
        if not os.path.exists(path):
            continue
        if extension == ".npz":
            with np.load(path, allow_pickle=False) as archive:
                content = {key: archive[key] for key in archive.files}
        else:
            content = {key: value for key, value in loadmat(path).items() if key[:2] != "__"}
        raw, labels = _split(content, path)
        n = len(labels)
        views = []
        for x in raw:
            x = _dense(x)
            if x.shape[0] == n:
                x = x.T
            elif x.shape[1] != n:
                raise ValueError(f"{path}: a view of shape {x.shape} does not match {n} labels")
            views.append(x)
        labels = np.unique(labels, return_inverse=True)[1]
        _check(name, views, labels)
        order = np.argsort(labels, kind="stable")
        return [x[:, order] for x in views], labels[order]
    raise FileNotFoundError(f"{name}.npz or {name}.mat not found in {folder}")


def _check(name, views, labels):
    if name not in DATASETS:
        return
    expected = DATASETS[name]
    found = dict(n=len(labels), c=int(labels.max()) + 1, dims=tuple(x.shape[0] for x in views))
    same = found["n"] == expected["n"] and found["c"] == expected["c"] and sorted(found["dims"]) == sorted(expected["dims"])
    if not same:
        raise ValueError(f"{name}: found {found}, but the paper lists {expected}")


def standardize(views, masks):
    out = []
    for X, M in zip(views, masks):
        count = np.maximum(M.sum(axis=1, keepdims=True), 1)
        mean = np.where(M, X, 0).sum(axis=1, keepdims=True) / count
        centered = np.where(M, X - mean, 0)
        deviation = np.sqrt((centered ** 2).sum(axis=1, keepdims=True) / count)
        out.append(np.where(deviation > 1e-12, centered / np.maximum(deviation, 1e-12), 0))
    return out


def corrupt_first_view(views, masks, noise, seed):
    if noise == 0:
        return views
    rng = np.random.default_rng([seed, 104729])
    first = views[0] + noise * rng.normal(size=views[0].shape)
    return [np.where(masks[0], first, 0)] + list(views[1:])


def simulate(n=200, c=5, dims=(40, 60, 30), separation=1.8, noise=(1.0, 1.4, 1.0), seed=0):
    rng = np.random.default_rng(seed)
    labels = np.sort(np.arange(n) % c)
    views = []
    for d, level in zip(dims, noise):
        q = min(d, 2 * c)
        basis = rng.normal(size=(d, q))
        centers = separation * rng.normal(size=(q, c)) / np.sqrt(2)
        latent = centers[:, labels] + rng.normal(size=(q, n))
        views.append(basis @ latent + 0.5 * level * np.sqrt(q) * rng.normal(size=(d, n)))
    return views, labels
