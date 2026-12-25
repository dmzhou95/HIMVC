import numpy as np


def _sq_distances(X, C):
    return np.maximum((X ** 2).sum(1)[:, None] + (C ** 2).sum(1)[None] - 2 * X @ C.T, 0)


def _plus_plus(X, c, rng):
    centers = [X[rng.integers(len(X))]]
    closest = _sq_distances(X, centers[0][None])[:, 0]
    for _ in range(c - 1):
        total = closest.sum()
        index = rng.choice(len(X), p=closest / total) if total > 0 else rng.integers(len(X))
        centers.append(X[index])
        closest = np.minimum(closest, _sq_distances(X, X[index][None])[:, 0])
    return np.array(centers)


def kmeans(X, c, restarts=20, max_iter=300, seed=0):
    X = np.asarray(X, dtype=np.float64)
    rng = np.random.default_rng(seed)
    best_labels, best_inertia = None, np.inf
    for _ in range(restarts):
        centers = _plus_plus(X, c, rng)
        labels = None
        for _ in range(max_iter):
            distances = _sq_distances(X, centers)
            new_labels = distances.argmin(1)
            if labels is not None and np.array_equal(labels, new_labels):
                break
            labels = new_labels
            counts = np.bincount(labels, minlength=c)
            sums = np.zeros_like(centers)
            np.add.at(sums, labels, X)
            filled = counts > 0
            centers[filled] = sums[filled] / counts[filled, None]
            if not filled.all():
                farthest = np.argsort(-distances[np.arange(len(X)), labels])
                centers[~filled] = X[farthest[:(~filled).sum()]]
        inertia = _sq_distances(X, centers)[np.arange(len(X)), labels].sum()
        if inertia < best_inertia:
            best_labels, best_inertia = labels, inertia
    return best_labels
