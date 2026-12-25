import numpy as np


def _expand(hidden, dims):
    return [np.broadcast_to(~hidden[v], (d, hidden.shape[1])).copy() for v, d in enumerate(dims)]


def _random_views(rng, probability, m):
    n = len(probability)
    hidden = np.zeros((m, n), dtype=bool)
    for j in np.flatnonzero(rng.random(n) < probability):
        hidden[rng.permutation(m)[:rng.integers(1, m)], j] = True
    return hidden


def random_view_missing(rng, dims, labels, rate):
    return _expand(_random_views(rng, np.full(len(labels), rate), len(dims)), dims)


def random_entry_missing(rng, dims, labels, rate):
    n = len(labels)
    masks = [rng.random((d, n)) >= rate / 2 for d in dims]
    for j in np.flatnonzero(~np.any([M.any(axis=0) for M in masks], axis=0)):
        v = rng.integers(len(dims))
        masks[v][rng.integers(dims[v]), j] = True
    return masks


def block_missing(rng, dims, labels, rate):
    n, m = len(labels), len(dims)
    masks = [np.ones((d, n), dtype=bool) for d in dims]
    width = max(1, n // 20)
    heights = [max(1, d // 2) for d in dims]
    hidden = np.zeros(m)
    while hidden.mean() < rate / 2:
        v = rng.integers(m)
        top = rng.integers(dims[v] - heights[v] + 1)
        left = rng.integers(n - width + 1)
        columns = slice(left, left + width)
        rows = slice(top, top + heights[v])
        saved = masks[v][rows, columns].copy()
        masks[v][rows, columns] = False
        if not np.any([M[:, columns].any(axis=0) for M in masks], axis=0).all():
            masks[v][rows, columns] = saved
        hidden[v] = 1 - masks[v].mean()
    return masks


def view_imbalanced_missing(rng, dims, labels, rate):
    n, m = len(labels), len(dims)
    q = m * rate / (2 * m + 4)
    probability = np.r_[3 * q, np.full(m - 1, q)]
    hidden = rng.random((n, m)) < probability
    while hidden.all(axis=1).any():
        again = hidden.all(axis=1)
        hidden[again] = rng.random((int(again.sum()), m)) < probability
    return _expand(hidden.T, dims)


def class_correlated_missing(rng, dims, labels, rate, delta=0.5):
    c = int(labels.max()) + 1
    offsets = np.linspace(-1, 1, c)
    probability = np.clip(rate * (1 + delta * offsets[labels]), 0, 1)
    return _expand(_random_views(rng, probability, len(dims)), dims)


PATTERNS = {
    "RVM": random_view_missing,
    "REM": random_entry_missing,
    "BLK": block_missing,
    "VIM": view_imbalanced_missing,
    "CCM": class_correlated_missing,
}


def make_masks(pattern, dims, labels, rate, seed, delta=0.5):
    if pattern == "CCM":
        rng = np.random.default_rng([seed, int(round(rate * 1000)), 0])
        return class_correlated_missing(rng, dims, labels, rate, delta)
    code = ["RVM", "REM", "BLK", "VIM"].index(pattern)
    rng = np.random.default_rng([seed, int(round(rate * 1000)), code])
    return PATTERNS[pattern](rng, dims, labels, rate)
