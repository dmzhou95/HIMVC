import itertools
import os

import numpy as np
import pandas as pd

from .config import VARIANTS
from .masks import make_masks
from .runner import summarize

METRICS = ("ACC", "NMI", "ARI", "F-score")
RATES = tuple(round(0.1 * i, 1) for i in range(1, 10))
ABLATION_RATES = (0.1, 0.3, 0.5, 0.7, 0.9)
SENSITIVITY_DATASETS = ("ORL", "UCI-Digit", "Mfeat", "BDGP")
GAMMAS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)
LAMBDA2S = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1)
PARAMETERS = {
    "p": [(round(0.1 * i, 1), {"p": round(0.1 * i, 1)}) for i in range(1, 11)],
    "k": [(value, {"k_ratio": float(value)}) for value in (0.5, 1, 2, 3, 4, 5)],
    "rho": [(value, {"rho": float(value)}) for value in (1, 2, 5, 10, 20, 50, 100)],
    "eps": [(value, {"epsilon": 10.0 ** value}) for value in range(-6, 1)],
}
PATTERN_NAMES = ("RVM", "REM", "BLK", "VIM", "CCM")
DELTAS = (0.0, 0.25, 0.5, 0.75, 1.0)
NOISES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
RATIOS = (0.1, 1.0, 10.0)
SUBSETS = (1000, 2000, 5000, 10000, 20000, 40000, 60000)


def write(runner, name, rows, columns):
    path = os.path.join(runner.out_dir, name)
    pd.DataFrame(rows, columns=columns.split()).to_csv(path, index=False)
    print("wrote", path, flush=True)


def selected(datasets, preferred):
    chosen = [name for name in datasets if name in preferred]
    return chosen or list(datasets)


def rq1(runner, datasets, repeats, rates=RATES, **_):
    main, sweep = [], []
    for name in datasets:
        for rate in rates:
            results = runner.repeated(name, repeats, rate=rate)
            if rate == 0.1:
                main += [(name, "HIMVC", metric, *summarize(results, metric)) for metric in METRICS]
            sweep += [(name, "HIMVC", metric, rate, *summarize(results, metric)) for metric in ("ACC", "NMI")]
    write(runner, "main_table.csv", main, "dataset method metric mean std")
    write(runner, "sweep.csv", sweep, "dataset method metric rate mean std")


def rq2(runner, datasets, repeats, rates=ABLATION_RATES, **_):
    rows = []
    for name, (variant, changes), rate in itertools.product(datasets, VARIANTS.items(), rates):
        results = runner.repeated(name, repeats, rate=rate, **changes)
        rows += [(name, variant, metric, rate, *summarize(results, metric)) for metric in ("ACC", "NMI")]
    write(runner, "ablation.csv", rows, "dataset variant metric rate mean std")


def rq3(runner, datasets, repeats, **_):
    grid, single = [], []
    for name in selected(datasets, SENSITIVITY_DATASETS):
        for gamma, lambda2 in itertools.product(GAMMAS, LAMBDA2S):
            results = runner.repeated(name, repeats, gamma=gamma, lambda2=lambda2)
            grid.append((name, gamma, lambda2, summarize(results, "ACC")[0]))
        for parameter, settings in PARAMETERS.items():
            for value, changes in settings:
                results = runner.repeated(name, repeats, **changes)
                single.append((name, parameter, value, summarize(results, "ACC")[0]))
    write(runner, "sens_lambda.csv", grid, "dataset gamma lambda2 acc")
    write(runner, "sens_params.csv", single, "dataset parameter value acc")


def rq4(runner, datasets, repeats, **_):
    curves, iterations = [], []
    for name in datasets:
        result = runner.run(name, trace=True)
        history = result["history"]
        first = history["objective"][0]
        for t, value in enumerate(history["objective"]):
            change = history["rel_change"][t]
            curves.append((name, t, round(value / first, 6), None if t == 0 else change,
                           history["primal_residual"][t], round(result["curve"][t], 2)))
        views, labels = runner.dataset(name)
        iterations.append((name, len(labels), len(views), int(labels.max()) + 1, result["iterations"]))
    write(runner, "convergence.csv", curves, "dataset iteration objective rel_change primal_residual acc")
    write(runner, "iterations.csv", iterations, "dataset n m c iterations")


def rq5(runner, datasets, repeats, **_):
    patterns, strengths = [], []
    for name in datasets:
        for pattern in PATTERN_NAMES:
            results = runner.repeated(name, repeats, rate=0.5, pattern=pattern)
            patterns.append((name, "HIMVC", pattern, *summarize(results, "ACC")))
        for delta in DELTAS:
            results = runner.repeated(name, repeats, rate=0.5, pattern="CCM", delta=delta)
            strengths.append((name, "HIMVC", delta, summarize(results, "ACC")[0]))
    write(runner, "patterns.csv", patterns, "dataset method pattern mean std")
    write(runner, "class_correlated.csv", strengths, "dataset method delta acc")


def grid_search(runner, name, repeats):
    m = len(runner.dataset(name)[0])
    best, seconds = None, 0.0
    combinations = [(1.0, *rest) for rest in itertools.product(RATIOS, repeat=m - 1)]
    for ratios in combinations:
        results = runner.repeated(name, repeats, weighting="ratios", weight_ratios=ratios)
        seconds += float(np.mean([result["seconds"] for result in results]))
        score = summarize(results, "ACC")
        if best is None or score[0] > best[0]:
            best = score
    return best, len(combinations), seconds


def rq6_weights(runner, datasets, repeats, **_):
    weights, corrupted = [], []
    for name in selected(datasets, SENSITIVITY_DATASETS):
        for noise in NOISES:
            results = runner.repeated(name, repeats, noise=noise)
            uniform = runner.repeated(name, repeats, noise=noise, weighting="uniform")
            errors = np.mean([result["errors"] for result in results], axis=0)
            shares = np.mean([np.array(result["weights"]) / sum(result["weights"]) for result in results], axis=0)
            weights += [(name, noise, v + 1, round(errors[v], 4), round(shares[v], 4)) for v in range(len(errors))]
            corrupted.append((name, noise, "analytical", summarize(results, "ACC")[0]))
            corrupted.append((name, noise, "uniform", summarize(uniform, "ACC")[0]))
    write(runner, "weights.csv", weights, "dataset noise view rel_error weight")
    write(runner, "corruption_acc.csv", corrupted, "dataset noise weighting acc")


def rq6_strategies(runner, datasets, repeats, **_):
    rows = []
    for name in datasets:
        for strategy in ("uniform", "grid", "analytical"):
            if strategy == "grid":
                score, runs, seconds = grid_search(runner, name, repeats)
            else:
                results = runner.repeated(name, repeats, weighting=strategy)
                score, runs = summarize(results, "ACC"), 1
                seconds = float(np.mean([result["seconds"] for result in results]))
            rows.append((name, strategy, *score, runs, round(seconds, 1)))
    write(runner, "strategies.csv", rows, "dataset strategy mean std runs seconds")


def rq6_cost(runner, datasets, repeats, subsets=SUBSETS, **_):
    runtime = []
    for name in datasets:
        results = runner.repeated(name, repeats)
        runtime.append((name, "HIMVC", round(float(np.mean([result["seconds"] for result in results])), 1)))
    write(runner, "runtime.csv", runtime, "dataset method seconds")
    name = "MNIST" if "MNIST" in datasets else datasets[-1]
    views, labels = runner.dataset(name)
    m, features, c = len(views), sum(X.shape[0] for X in views), int(labels.max()) + 1
    k, block = int(round(runner.base.k_ratio * c)), runner.base.block_size
    size = 4 if runner.engine["dtype"] == "float32" else 8
    rows = []
    for n in sorted({min(n, len(labels)) for n in subsets}):
        result = runner.run(name, subset=n if n < len(labels) else None)
        total = sum(result["timing"].values())
        shares = [round(100 * result["timing"][part] / total, 1) for part in ("graph", "fit", "tensor", "spectral")]
        dense = m * n ** 2 * size / 2 ** 30
        blocked = (2 * min(block, n) * n + 2 * n * features + 4 * n * m * k) * size / 2 ** 30
        rows.append((n, round(result["seconds"], 1), *shares, round(dense, 3), round(blocked, 3)))
    write(runner, "scaling.csv", rows, "n HIMVC graph fit tensor spectral mem_dense mem_block")


def rq6(runner, datasets, repeats, **settings):
    rq6_weights(runner, datasets, repeats, **settings)
    rq6_strategies(runner, datasets, repeats, **settings)
    rq6_cost(runner, datasets, repeats, **settings)


def export_masks(runner, datasets, repeats, rates=RATES, **_):
    folder = os.path.join(runner.out_dir, "masks")
    os.makedirs(folder, exist_ok=True)
    for name in datasets:
        views, labels = runner.dataset(name)
        dims = [X.shape[0] for X in views]
        settings = [("RVM", rate, None) for rate in rates]
        settings += [(pattern, 0.5, None) for pattern in ("REM", "BLK", "VIM")]
        settings += [("CCM", 0.5, delta) for delta in DELTAS]
        for (pattern, rate, delta), repeat in itertools.product(settings, range(repeats)):
            masks = make_masks(pattern, dims, labels, rate, repeat, delta or 0.0)
            suffix = "" if delta is None else f"_delta{delta:g}"
            packed = {f"view{v + 1}": np.packbits(M, axis=1) for v, M in enumerate(masks)}
            path = os.path.join(folder, f"{name}_{pattern}_rate{rate:g}{suffix}_repeat{repeat}.npz")
            np.savez_compressed(path, labels=labels, samples=len(labels), **packed)
    print("wrote", folder, flush=True)


EXPERIMENTS = {
    "rq1": rq1, "rq2": rq2, "rq3": rq3, "rq4": rq4, "rq5": rq5, "rq6": rq6,
    "rq6-weights": rq6_weights, "rq6-strategies": rq6_strategies, "rq6-cost": rq6_cost,
    "masks": export_masks,
}
