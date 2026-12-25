from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class Config:
    gamma: float = 0.2
    lambda2: float = 0.01
    p: float = 0.5
    k_ratio: float = 2.0
    rho: float = 10.0
    epsilon: float = 1e-2
    theta: float = 0.3
    weighting: str = "analytical"
    weight_ratios: Optional[Tuple[float, ...]] = None
    tol: float = 1e-3
    max_iter: int = 200
    inner_steps: int = 100
    grad_tol: float = 1e-6
    armijo: float = 1e-4
    ridge: float = 1e-2
    kmeans_restarts: int = 20
    block_size: int = 1024
    block_threshold: int = 5000
    dense_eig_limit: int = 1000


VARIANTS = {
    "HIMVC": {},
    "HIMVC-T": {"gamma": 0.0},
    "HIMVC-M": {"lambda2": 0.0},
    "HIMVC-W": {"weighting": "uniform"},
    "HIMVC-N": {"p": 1.0},
}
