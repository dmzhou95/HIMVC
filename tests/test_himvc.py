import os
import sys
import tempfile

import numpy as np
from scipy.io import savemat

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from himvc import HIMVC, VARIANTS, Config, evaluate
from himvc.backend import make_backend
from himvc.data import load_dataset, simulate, standardize
from himvc.graph import GraphOperator
from himvc.kmeans import kmeans
from himvc.masks import PATTERNS, make_masks
from himvc.spectral import block_lanczos
from himvc.tensor import schatten_power, schatten_prox, shrink

XP = make_backend("numpy")


def fitted(n=60, iterations=3, pattern="RVM", rate=0.5, seed=1, **changes):
    views, labels = simulate(n=n, c=3, dims=(12, 15, 6), separation=2.5, seed=seed)
    masks = make_masks(pattern, [X.shape[0] for X in views], labels, rate, seed)
    settings = dict(max_iter=iterations, inner_steps=8, tol=1e-12)
    settings.update(changes)
    model = HIMVC(3, Config(**settings), seed=seed)
    return model, model.fit(standardize(views, masks), masks), labels


def test_half_quadratic_identity():
    for error in (0.0, 0.3, 1.0):
        root = np.sqrt(error + 1e-2)
        weight = 1 / (2 * root)
        assert abs(weight * (error + 1e-2) + 1 / (4 * weight) - root) < 1e-14
        for other in (0.5 * weight, 2 * weight):
            assert other * (error + 1e-2) + 1 / (4 * other) > root


def test_representation_gradient():
    model, _, _ = fitted()
    rng = np.random.default_rng(0)
    model._weight_step()
    for v in range(model.m):
        Z = model.Z[v] + 1e-3 * rng.normal(size=model.Z[v].shape)
        direction = rng.normal(size=Z.shape)
        _, parts = model._evaluate(v, Z)
        gradient = model._gradient(v, Z, parts)
        step = 1e-6
        numeric = (model._evaluate(v, Z + step * direction)[0] - model._evaluate(v, Z - step * direction)[0]) / (2 * step)
        exact = (gradient * direction).sum()
        assert abs(numeric - exact) < 1e-5 * abs(exact)


def test_harmonization_identity():
    model, _, _ = fitted()
    F = model.F
    for v in range(model.m):
        W = np.exp(-model.graph.distances(model.Z[v], 0, model.n) / (2 * model.h2[v]))
        np.fill_diagonal(W, 0)
        scale = 1 / np.sqrt(W.sum(1))
        laplacian = np.eye(model.n) - scale[:, None] * W * scale[None]
        U = scale[:, None] * F
        pairs = 0.5 * (W * ((U[:, None] - U[None]) ** 2).sum(-1)).sum()
        assert abs(np.trace(F.T @ laplacian @ F) - pairs) < 1e-10
        assert abs(model.graph.evaluate(model.Z[v], model.h2[v], F).omega - pairs) < 1e-10
        spectrum = np.linalg.eigvalsh(laplacian)
        assert spectrum.min() > -1e-10 and spectrum.max() < 2 + 1e-10


def test_scalar_shrinkage():
    sigma = np.linspace(0, 3, 61)
    grid = np.linspace(0, 3.2, 320001)
    for p in (0.3, 0.5, 0.8, 1.0):
        for tau in (0.05, 0.4, 1.0):
            s = shrink(XP, sigma, tau, p)
            value = tau * np.where(s > 0, s, 0) ** p + 0.5 * (s - sigma) ** 2
            best = np.array([(tau * grid ** p + 0.5 * (grid - x) ** 2).min() for x in sigma])
            assert (value <= best + 1e-8).all()
            assert (np.diff(s) >= -1e-10).all()


def test_tensor_prox():
    rng = np.random.default_rng(0)
    for m in (2, 3, 4):
        C = rng.normal(size=(m, 5, 9))
        weight, rho = 0.3, 1.7
        G, power = schatten_prox(XP, C, m * weight / rho, 0.5)
        assert abs(power - schatten_power(XP, G, 0.5)) < 1e-4 * max(power, 1)
        value = weight * power + rho / 2 * ((G - C) ** 2).sum()
        for scale in (1e-3, 1e-2, 1e-1, 1):
            for _ in range(10):
                other = G + scale * rng.normal(size=G.shape)
                assert weight * schatten_power(XP, other, 0.5) + rho / 2 * ((other - C) ** 2).sum() >= value - 1e-9
        full = np.fft.fft(C, axis=0)
        reference = sum((np.linalg.svd(full[i], compute_uv=False) ** 0.5).sum() for i in range(m))
        assert abs(reference - schatten_power(XP, C, 0.5)) < 1e-9
        assert reference >= (np.sqrt(m) * np.linalg.norm(C)) ** 0.5


def test_tensor_weight_scale():
    rng = np.random.default_rng(0)
    m, c, p, gamma = 3, 5, 0.5, 0.2
    Q = np.linalg.qr(rng.normal(size=(40, c)))[0].T / np.sqrt(c)
    consensus = np.stack([np.vstack([Q, np.zeros((c, 40))])] * m)
    weight = gamma * m ** (1 - p) * c ** (p / 2 - 1)
    assert abs(weight * schatten_power(XP, consensus, p) - gamma * m) < 1e-6


def test_descent_of_every_block():
    for changes in ({}, {"p": 1.0}, {"gamma": 0.0}, {"lambda2": 0.0}):
        model, _, _ = fitted(iterations=1, **changes)
        for _ in range(4):
            values = [model.lagrangian()]
            model._weight_step()
            values.append(model.lagrangian())
            model._dictionary_step()
            model.errors = [model._residual(v, model.A[v], model.Z[v])[1] for v in range(model.m)]
            values.append(model.lagrangian())
            for v in range(model.m):
                model._representation_step(v)
                if model.cfg.lambda2 > 0:
                    model.states[v] = model.graph.evaluate(model.Z[v], model.h2[v], model.F)
                values.append(model.lagrangian())
            model._tensor_step()
            values.append(model.lagrangian())
            if model.cfg.lambda2 > 0:
                model._embedding_step()
                values.append(model.lagrangian())
            assert (np.diff(values) <= 1e-9).all()
            gap = ((model.Z - model.G) ** 2).sum()
            model._multiplier_step()
            assert abs(model.lagrangian() - values[-1] - model.cfg.rho * gap) < 1e-9


def test_block_evaluation_equals_dense():
    _, dense, _ = fitted(iterations=3)
    _, blocked, _ = fitted(iterations=3, block_size=17, block_threshold=10)
    assert np.allclose(dense.history["objective"], blocked.history["objective"], rtol=1e-7)
    assert np.allclose(dense.representations, blocked.representations, atol=1e-6)


def test_block_lanczos():
    rng = np.random.default_rng(0)
    Q = np.linalg.qr(rng.normal(size=(300, 300)))[0]
    values = np.sort(np.r_[rng.uniform(-1, 1.5, 292), np.linspace(2, 3, 8)])
    A = (Q * values) @ Q.T
    X = block_lanczos(XP, lambda Y: A @ Y, rng.normal(size=(300, 10)), 8)[:, -8:]
    assert np.allclose(X.T @ X, np.eye(8), atol=1e-10)
    assert abs(np.trace(X.T @ A @ X) - values[-8:].sum()) < 1e-8


def test_lanczos_solver_equals_dense_solver():
    _, dense, _ = fitted(iterations=2)
    _, lanczos, _ = fitted(iterations=2, dense_eig_limit=0)
    assert np.allclose(dense.history["objective"], lanczos.history["objective"], rtol=1e-6)


def test_median_distance():
    Z = np.random.default_rng(0).normal(size=(4, 51))
    D = ((Z[:, :, None] - Z[:, None]) ** 2).sum(0)[np.triu_indices(51, 1)]
    for size in (51, 13):
        graph = GraphOperator(XP, 51, size, 51 if size == 51 else 10)
        assert abs(graph.median_distance(Z) - np.sort(D)[(len(D) + 1) // 2 - 1]) < 1e-6


def test_missing_patterns():
    labels = np.sort(np.arange(3000) % 10)
    for dims in ((20, 12), (20, 12, 7, 30, 9)):
        for pattern in PATTERNS:
            masks = make_masks(pattern, dims, labels, 0.5, 3)
            observed = np.array([M.any(axis=0) for M in masks])
            assert observed.any(axis=0).all()
            hidden = np.mean([1 - M.mean() for M in masks])
            assert 0.2 < hidden < 0.29, (pattern, hidden)
        rates = [1 - M.mean() for M in make_masks("VIM", dims, labels, 0.5, 3)]
        assert rates[0] > 2 * np.mean(rates[1:])
        first, second = (make_masks(*x) for x in (("RVM", dims, labels, 0.5, 4), ("CCM", dims, labels, 0.5, 4, 0.0)))
        assert all((a == b).all() for a, b in zip(first, second))
    strong = make_masks("CCM", (20, 12), labels, 0.5, 3, 1.0)
    complete = strong[0].all(axis=0) & strong[1].all(axis=0)
    assert complete[labels == 0].all() and not complete[labels == 9].any()


def test_hidden_entries_are_never_used():
    views, labels = simulate(n=60, c=3, dims=(12, 15, 6), seed=2)
    for pattern in ("RVM", "REM"):
        masks = make_masks(pattern, [X.shape[0] for X in views], labels, 0.5, 2)
        damaged = [np.where(M, X, 1e6) for X, M in zip(views, masks)]
        runs = [HIMVC(3, Config(max_iter=2, inner_steps=4), seed=0).fit(standardize(V, masks), masks) for V in (views, damaged)]
        assert np.allclose(runs[0].representations, runs[1].representations)


def test_metrics():
    y = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    perfect = evaluate(y, (y + 1) % 3)
    assert all(abs(value - 100) < 1e-9 for value in perfect.values())
    scores = evaluate(np.array([0, 0, 1, 1]), np.array([0, 0, 1, 2]))
    assert abs(scores["ACC"] - 75) < 1e-9
    assert abs(scores["ARI"] - 100 * 4 / 7) < 1e-9
    assert abs(scores["NMI"] - 80) < 1e-9
    assert abs(scores["F-score"] - 100 * (1 + 2 / 3) / 2) < 1e-9
    assert evaluate(y, np.zeros(9, int))["ARI"] == 0


def test_kmeans():
    rng = np.random.default_rng(0)
    y = np.arange(200) % 4
    X = 8 * np.eye(4)[y] + rng.normal(size=(200, 4))
    assert evaluate(y, kmeans(X, 4))["ACC"] == 100


def test_dataset_files():
    views, labels = simulate(n=40, c=4, dims=(6, 9))
    with tempfile.TemporaryDirectory() as folder:
        np.savez(os.path.join(folder, "a.npz"), view1=views[0].T, view2=views[1].T, labels=labels + 1)
        cell = np.empty((1, 2), dtype=object)
        cell[0, 0], cell[0, 1] = views[0], views[1].T
        savemat(os.path.join(folder, "b.mat"), {"X": cell, "Y": (labels + 1)[:, None]})
        for name in ("a", "b"):
            loaded, y = load_dataset(name, folder)
            assert (y == labels).all() and all(np.allclose(p, q) for p, q in zip(loaded, views))


def test_variants_and_weights():
    views, labels = simulate(n=60, c=3, dims=(12, 15, 6), separation=2.5, seed=1)
    masks = make_masks("RVM", [X.shape[0] for X in views], labels, 0.3, 1)
    data = standardize(views, masks)
    for changes in [*VARIANTS.values(), dict(weighting="ratios", weight_ratios=(1.0, 0.1, 10.0))]:
        result = HIMVC(3, Config(max_iter=3, inner_steps=4, **changes), seed=1).fit(data, masks)
        assert np.isfinite(result.history["objective"]).all() and len(set(result.labels)) == 3
        if changes.get("weighting") == "uniform":
            assert np.ptp(result.weights) == 0
        if changes.get("weighting") == "ratios":
            assert np.allclose(result.weights / result.weights[0], (1, 0.1, 10))


def test_clustering_and_convergence():
    _, result, labels = fitted(n=90, iterations=200, rate=0.3, tol=1e-3)
    assert result.converged
    assert evaluate(labels, result.labels)["ACC"] > 90


if __name__ == "__main__":
    wanted = sys.argv[1:]
    tests = [(name, function) for name, function in list(globals().items()) if name.startswith("test_")]
    for name, function in tests:
        if not wanted or any(word in name for word in wanted):
            function()
            print("passed", name, flush=True)
