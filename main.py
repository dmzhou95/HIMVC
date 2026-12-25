import argparse
import os

from himvc.data import DATASETS
from himvc.experiments import EXPERIMENTS
from himvc.runner import Runner

HERE = os.path.dirname(os.path.abspath(__file__))


def parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["demo", "all", *EXPERIMENTS])
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=[*DATASETS, "demo"])
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--rates", type=float, nargs="+")
    parser.add_argument("--subsets", type=int, nargs="+")
    parser.add_argument("--backend", choices=["numpy", "torch"], default="numpy")
    parser.add_argument("--device")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    parser.add_argument("--data-dir", default=os.path.join(HERE, "datasets"))
    parser.add_argument("--out-dir", default=os.path.join(HERE, "results"))
    for name, kind in (("gamma", float), ("lambda2", float), ("p", float), ("k-ratio", float), ("rho", float),
                       ("epsilon", float), ("theta", float), ("tol", float), ("max-iter", int), ("inner-steps", int),
                       ("block-size", int), ("block-threshold", int)):
        parser.add_argument(f"--{name}", type=kind)
    return parser.parse_args()


def main():
    args = parse()
    names = ("gamma", "lambda2", "p", "k_ratio", "rho", "epsilon", "theta", "tol", "max_iter", "inner_steps",
             "block_size", "block_threshold")
    overrides = {name: getattr(args, name) for name in names if getattr(args, name) is not None}
    runner = Runner(args.data_dir, args.out_dir, args.backend, args.device, args.dtype, overrides)
    if args.task == "demo":
        for rate in args.rates or (0.1, 0.5):
            result = runner.run("demo", rate=rate)
            scores = "  ".join(f"{metric} {result[metric]:.1f}" for metric in ("ACC", "NMI", "ARI", "F-score"))
            print(f"missing rate {rate:g}: {scores}  iterations {result['iterations']}  {result['seconds']:.1f} s")
        return
    settings = {}
    if args.rates:
        settings["rates"] = tuple(args.rates)
    if args.subsets:
        settings["subsets"] = tuple(args.subsets)
    tasks = ("rq1", "rq2", "rq3", "rq4", "rq5", "rq6") if args.task == "all" else (args.task,)
    for task in tasks:
        EXPERIMENTS[task](runner, args.datasets, args.repeats, **settings)


if __name__ == "__main__":
    main()
