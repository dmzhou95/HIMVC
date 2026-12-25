import math
import time
from dataclasses import dataclass, field

import numpy as np

from .backend import make_backend
from .config import Config
from .graph import GraphOperator
from .kmeans import kmeans
from .spectral import block_lanczos
from .tensor import schatten_power, schatten_prox


@dataclass
class Result:
    labels: np.ndarray
    embedding: np.ndarray
    representations: np.ndarray
    dictionaries: list
    weights: np.ndarray
    errors: np.ndarray
    bandwidths: np.ndarray
    iterations: int
    converged: bool
    history: dict
    seconds: float
    timing: dict = field(default_factory=dict)


class HIMVC:
    def __init__(self, n_clusters, config=None, backend="numpy", device=None, dtype="float64", seed=0):
        self.c = n_clusters
        self.cfg = config or Config()
        self.xp = make_backend(backend, device, dtype)
        self.seed = seed

    def fit(self, views, masks, callback=None):
        self.timing = dict(graph=0.0, fit=0.0, tensor=0.0, spectral=0.0)
        self.xp.sync()
        started = time.perf_counter()
        self._prepare(views, masks)
        self._initialize()
        history = dict(objective=[self.objective()], rel_change=[math.nan], primal_residual=[0.0])
        if callback:
            callback(0, self)
        converged, iteration = False, 0
        for iteration in range(1, self.cfg.max_iter + 1):
            residual = self.step()
            value = self.objective()
            change = abs(value - history["objective"][-1]) / abs(history["objective"][-1])
            history["objective"].append(value)
            history["rel_change"].append(change)
            history["primal_residual"].append(residual)
            if callback:
                callback(iteration, self)
            if change < self.cfg.tol and residual < self.cfg.tol:
                converged = True
                break
        if self.cfg.lambda2 == 0:
            self._embedding_step()
        labels = self.predict()
        self.xp.sync()
        return Result(
            labels=labels, embedding=self.xp.to_numpy(self.F),
            representations=self.xp.to_numpy(self.Z),
            dictionaries=[self.xp.to_numpy(A) for A in self.A],
            weights=np.array(self.w), errors=np.array(self.errors), bandwidths=np.array(self.h2),
            iterations=iteration, converged=converged, history=history,
            seconds=time.perf_counter() - started, timing=dict(self.timing))

    def predict(self):
        if self.F is None:
            self._embedding_step()
        F = self.xp.to_numpy(self.F).astype(np.float64)
        F = F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)
        return kmeans(F, self.c, self.cfg.kmeans_restarts, seed=self.seed)

    def step(self):
        self._weight_step()
        self._dictionary_step()
        for v in range(self.m):
            self._representation_step(v)
        self._tensor_step()
        if self.cfg.lambda2 > 0:
            self._embedding_step()
        return self._multiplier_step()

    def objective(self):
        value = sum(w * (e + self.cfg.epsilon) + 1 / (4 * w) for w, e in zip(self.w, self.errors))
        value += self.lambda1 * self.penalty
        if self.cfg.lambda2 > 0:
            value += self.cfg.lambda2 * sum(state.omega for state in self.states)
        return value

    def lagrangian(self):
        gap = self.Z - self.G
        return (self.objective() + float(self.xp.sum(self.Y * gap))
                + 0.5 * self.cfg.rho * float(self.xp.sum(gap * gap)))

    def _clock(self, part, started):
        self.xp.sync()
        self.timing[part] += time.perf_counter() - started

    def _prepare(self, views, masks):
        xp, cfg = self.xp, self.cfg
        self.m = len(views)
        self.n = views[0].shape[1]
        self.k = max(1, int(round(cfg.k_ratio * self.c)))
        self.lambda1 = cfg.gamma * self.m ** (1 - cfg.p) * self.c ** (cfg.p / 2 - 1)
        self.masks = [np.asarray(M, dtype=bool) for M in masks]
        self.X, self.M = [], []
        for X, M in zip(views, self.masks):
            scaled = np.where(M, X, 0.0)
            scaled = scaled / max(np.linalg.norm(scaled), 1e-300)
            self.X.append(xp.asarray(scaled))
            self.M.append(None if M.all() else xp.asarray(M))
        self.graph = GraphOperator(xp, self.n, cfg.block_size, cfg.block_threshold)

    def _initialize(self):
        xp, cfg = self.xp, self.cfg
        rng = np.random.default_rng(self.seed)
        observed = np.array([M.any(axis=0) for M in self.masks])
        order = np.lexsort((rng.random(self.n), -observed.sum(axis=0)))
        anchors = np.resize(order, self.k)
        self.A, columns = [], []
        for v in range(self.m):
            A = xp.to_numpy(self.X[v])[:, anchors].astype(np.float64)
            norms = np.linalg.norm(A, axis=0)
            absent = (~observed[v][anchors]) | (norms < 1e-12)
            A[:, absent] = rng.normal(size=(A.shape[0], int(absent.sum())))
            A = A / np.linalg.norm(A, axis=0)
            self.A.append(xp.asarray(A))
            columns.append(self._ridge(v, A, observed[v]))
        columns = np.stack(columns)
        counts = np.maximum(observed.sum(axis=0), 1)
        mean = (columns * observed[:, None, :]).sum(axis=0) / counts
        columns = np.where(observed[:, None, :], columns, mean[None])
        self.Z = xp.asarray(columns)
        self.h2 = []
        for v in range(self.m):
            median = self.graph.median_distance(self.Z[v])
            self.h2.append(cfg.theta * median if median > 0 else 1.0)
        self.G = xp.asarray(columns)
        self.Y = xp.zeros_like(self.Z)
        self.penalty = schatten_power(xp, self.G, cfg.p) if cfg.gamma > 0 else 0.0
        self.errors = [self._residual(v, self.A[v], self.Z[v])[1] for v in range(self.m)]
        self.steps = [1.0] * self.m
        self.F, self.basis, self.states = None, None, [None] * self.m
        self._weight_step()
        if cfg.lambda2 > 0:
            self._embedding_step()

    def _ridge(self, v, A, observed, batch=256):
        X, M = self.xp.to_numpy(self.X[v]).astype(np.float64), self.masks[v]
        ridge = self.cfg.ridge * np.eye(self.k)
        Z = np.zeros((self.k, self.n))
        full = M.all(axis=0)
        if full.any():
            Z[:, full] = np.linalg.solve(A.T @ A + ridge, A.T @ X[:, full])
        partial = np.flatnonzero(observed & ~full)
        for start in range(0, len(partial), batch):
            for j in partial[start:start + batch]:
                rows = M[:, j]
                Z[:, j] = np.linalg.solve(A[rows].T @ A[rows] + ridge, A[rows].T @ X[rows, j])
        return Z

    def _residual(self, v, A, Z):
        R = A @ Z - self.X[v]
        if self.M[v] is not None:
            R = R * self.M[v]
        return R, float(self.xp.sum(R * R))

    def _weight_step(self):
        eps = self.cfg.epsilon
        errors = np.array(self.errors)
        analytical = 1 / (2 * np.sqrt(errors + eps))
        if self.cfg.weighting == "analytical":
            self.w = analytical.tolist()
        elif self.cfg.weighting == "uniform":
            self.w = [1 / (2 * math.sqrt(errors.mean() + eps))] * self.m
        elif self.cfg.weighting == "ratios":
            ratios = np.asarray(self.cfg.weight_ratios, dtype=float)
            self.w = (ratios * analytical.mean() / ratios.mean()).tolist()
        else:
            raise ValueError(f"unknown weighting: {self.cfg.weighting}")

    def _dictionary_step(self):
        xp = self.xp
        started = time.perf_counter()
        for v in range(self.m):
            Z = self.Z[v]
            spectral = float(xp.eigh(Z @ Z.T)[0][-1])
            if spectral <= 0:
                continue
            R, _ = self._residual(v, self.A[v], Z)
            A = self.A[v] - (R @ Z.T) / spectral
            self.A[v] = A / xp.clip_min(xp.sqrt(xp.sum(A * A, axis=0)), 1.0)
        self._clock("fit", started)

    def _smooth_part(self, v, Z):
        started = time.perf_counter()
        R, error = self._residual(v, self.A[v], Z)
        gap = Z - self.G[v]
        value = (self.w[v] * error + float(self.xp.sum(self.Y[v] * gap))
                 + 0.5 * self.cfg.rho * float(self.xp.sum(gap * gap)))
        self._clock("fit", started)
        return value, R, error, gap

    def _evaluate(self, v, Z, bound=math.inf):
        value, R, error, gap = self._smooth_part(v, Z)
        state = None
        if self.cfg.lambda2 > 0 and value <= bound:
            started = time.perf_counter()
            state = self.graph.evaluate(Z, self.h2[v], self.F)
            value += self.cfg.lambda2 * state.omega
            self._clock("graph", started)
        return value, (R, error, gap, state)

    def _gradient(self, v, Z, parts):
        R, _, gap, state = parts
        started = time.perf_counter()
        g = 2 * self.w[v] * (self.A[v].T @ R) + self.Y[v] + self.cfg.rho * gap
        self._clock("fit", started)
        if state is not None:
            started = time.perf_counter()
            g = g + self.cfg.lambda2 * self.graph.gradient(Z, self.h2[v], state)
            self._clock("graph", started)
        return g

    def _representation_step(self, v):
        cfg = self.cfg
        Z = self.Z[v]
        value, parts = self._evaluate(v, Z)
        for inner in range(cfg.inner_steps):
            g = self._gradient(v, Z, parts)
            squared = float(self.xp.sum(g * g))
            if math.sqrt(squared) < cfg.grad_tol:
                break

            def attempt(t):
                bound = value - cfg.armijo * t * squared
                candidate = Z - t * g
                new_value, new_parts = self._evaluate(v, candidate, bound)
                return (candidate, new_value, new_parts) if new_value <= bound else None

            t = self.steps[v]
            accepted = attempt(t)
            if accepted is not None:
                while inner == 0 and t < 1:
                    larger = attempt(2 * t)
                    if larger is None:
                        break
                    accepted, t = larger, 2 * t
            else:
                while accepted is None and t > 1e-12:
                    t *= 0.5
                    accepted = attempt(t)
                if accepted is None:
                    break
            self.steps[v] = t
            Z, value, parts = accepted
        self.Z[v] = Z
        self.errors[v] = parts[1]
        self.states[v] = parts[3]

    def _tensor_step(self):
        started = time.perf_counter()
        cfg = self.cfg
        target = self.Z + self.Y / cfg.rho
        if cfg.gamma > 0:
            self.G, self.penalty = schatten_prox(self.xp, target, self.m * self.lambda1 / cfg.rho, cfg.p)
        else:
            self.G, self.penalty = target, 0.0
        self._clock("tensor", started)

    def _embedding_step(self):
        xp = self.xp
        started = time.perf_counter()
        views = [self.Z[v] for v in range(self.m)]
        dense, apply = self.graph.similarity(views, self.h2)
        if dense is not None and self.n <= max(self.cfg.dense_eig_limit, 10 * self.c):
            self.F = xp.smallest_eigenvectors(self.m * xp.eye(self.n) - 0.5 * (dense + dense.T), self.c)
        else:
            if self.basis is None:
                width = self.c + max(2, self.c // 5)
                noise = np.random.default_rng(self.seed + 1).normal(size=(self.n, width))
                self.basis = xp.asarray(noise)
            self.basis = block_lanczos(xp, apply, self.basis, self.c)
            self.F = self.basis[:, -self.c:]
        self._clock("spectral", started)
        started = time.perf_counter()
        if self.cfg.lambda2 > 0:
            self.states = [self.graph.evaluate(Z, h2, self.F) for Z, h2 in zip(views, self.h2)]
        self._clock("graph", started)

    def _multiplier_step(self):
        gap = self.Z - self.G
        self.Y = self.Y + self.cfg.rho * gap
        norm = math.sqrt(float(self.xp.sum(self.Z * self.Z)))
        return math.sqrt(float(self.xp.sum(gap * gap))) / max(norm, 1e-300)
