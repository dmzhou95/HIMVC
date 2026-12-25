import hashlib
import json
import os
from dataclasses import asdict, replace

import numpy as np

from .config import VARIANTS, Config
from .data import corrupt_first_view, load_dataset, simulate, standardize
from .masks import make_masks
from .metrics import evaluate
from .model import HIMVC


class Runner:
    def __init__(self, data_dir, out_dir, backend="numpy", device=None, dtype="float64", overrides=None):
        self.data_dir = data_dir
        self.out_dir = out_dir
        self.raw_dir = os.path.join(out_dir, "raw")
        self.engine = dict(backend=backend, device=device, dtype=dtype)
        self.base = Config(**(overrides or {}))
        self._loaded = {}
        os.makedirs(self.raw_dir, exist_ok=True)

    def dataset(self, name):
        if name not in self._loaded:
            self._loaded = {name: simulate() if name == "demo" else load_dataset(name, self.data_dir)}
        return self._loaded[name]

    def problem(self, name, rate, repeat, pattern="RVM", delta=0.5, noise=0.0, subset=None):
        views, labels = self.dataset(name)
        if subset is not None and subset < len(labels):
            chosen = np.sort(np.random.default_rng([repeat, 7]).permutation(len(labels))[:subset])
            views = [X[:, chosen] for X in views]
            labels = np.unique(labels[chosen], return_inverse=True)[1]
        masks = make_masks(pattern, [X.shape[0] for X in views], labels, rate, repeat, delta)
        data = corrupt_first_view(standardize(views, masks), masks, noise, repeat)
        return data, masks, labels

    def run(self, name, rate=0.1, repeat=0, pattern="RVM", delta=0.5, noise=0.0, subset=None, trace=False, **changes):
        config = replace(self.base, **changes)
        key = dict(name=name, rate=rate, repeat=repeat, pattern=pattern, noise=noise, subset=subset, trace=trace,
                   delta=delta if pattern == "CCM" else None, config=asdict(config), engine=self.engine)
        digest = hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:20]
        path = os.path.join(self.raw_dir, f"{name}_{digest}.json")
        if os.path.exists(path):
            with open(path) as handle:
                return json.load(handle)["result"]
        data, masks, labels = self.problem(name, rate, repeat, pattern, delta, noise, subset)
        curve = []

        def record(iteration, model):
            curve.append(evaluate(labels, model.predict())["ACC"])

        model = HIMVC(int(labels.max()) + 1, config, seed=repeat, **self.engine)
        fitted = model.fit(data, masks, record if trace else None)
        result = dict(evaluate(labels, fitted.labels), iterations=fitted.iterations, converged=fitted.converged,
                      seconds=fitted.seconds, timing=fitted.timing, weights=fitted.weights.tolist(),
                      errors=fitted.errors.tolist())
        if trace:
            result.update(history=fitted.history, curve=curve)
        temporary = f"{path}.{os.getpid()}.tmp"
        with open(temporary, "w") as handle:
            json.dump(dict(key=key, result=result), handle)
        os.replace(temporary, path)
        return result

    def repeated(self, name, repeats, **settings):
        return [self.run(name, repeat=repeat, **settings) for repeat in range(repeats)]


def summarize(results, metric):
    values = np.array([result[metric] for result in results])
    return round(float(values.mean()), 2), round(float(values.std(ddof=1)) if len(values) > 1 else 0.0, 2)


__all__ = ["Runner", "summarize", "VARIANTS"]
