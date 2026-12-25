import numpy as np
from scipy.linalg import eigh as scipy_eigh


class NumpyBackend:
    name = "numpy"

    def __init__(self, device="cpu", dtype="float64"):
        self.dtype = np.dtype(dtype)

    def asarray(self, x):
        return np.array(x, dtype=self.dtype)

    def to_numpy(self, x):
        return np.asarray(x)

    def eye(self, n):
        return np.eye(n, dtype=self.dtype)

    def arange(self, start, stop):
        return np.arange(start, stop)

    def stack(self, xs, axis=0):
        return np.stack(xs, axis=axis)

    def concat(self, xs, axis=0):
        return np.concatenate(xs, axis=axis)

    def sum(self, x, axis=None, keepdims=False):
        return np.sum(x, axis=axis, keepdims=keepdims)

    def sqrt(self, x):
        return np.sqrt(x)

    def exp(self, x):
        return np.exp(x)

    def clip_min(self, x, value):
        return np.maximum(x, value)

    def where(self, condition, a, b):
        return np.where(condition, a, b)

    def zeros_like(self, x):
        return np.zeros_like(x)

    def rfft(self, x):
        return np.fft.rfft(x, axis=0)

    def irfft(self, x, n):
        return np.fft.irfft(x, n=n, axis=0).astype(self.dtype)

    def svd(self, x):
        return np.linalg.svd(x, full_matrices=False)

    def svdvals(self, x):
        return np.linalg.svd(x, compute_uv=False)

    def solve(self, a, b):
        return np.linalg.solve(a, b)

    def qr(self, x):
        return np.linalg.qr(x)[0]

    def eigh(self, x):
        return np.linalg.eigh(x)

    def smallest_eigenvectors(self, x, c):
        return scipy_eigh(x, subset_by_index=[0, c - 1])[1]

    def sync(self):
        return None


class TorchBackend:
    name = "torch"

    def __init__(self, device="cuda", dtype="float64"):
        import torch
        torch.set_grad_enabled(False)
        self.torch = torch
        self.device = torch.device(device)
        self.dtype = getattr(torch, dtype)

    def asarray(self, x):
        return self.torch.tensor(np.asarray(x), dtype=self.dtype, device=self.device)

    def to_numpy(self, x):
        return x.detach().cpu().numpy()

    def eye(self, n):
        return self.torch.eye(n, dtype=self.dtype, device=self.device)

    def arange(self, start, stop):
        return self.torch.arange(start, stop, device=self.device)

    def stack(self, xs, axis=0):
        return self.torch.stack(list(xs), dim=axis)

    def concat(self, xs, axis=0):
        return self.torch.cat(list(xs), dim=axis)

    def sum(self, x, axis=None, keepdims=False):
        if axis is None:
            return self.torch.sum(x)
        return self.torch.sum(x, dim=axis, keepdim=keepdims)

    def sqrt(self, x):
        return self.torch.sqrt(x)

    def exp(self, x):
        return self.torch.exp(x)

    def clip_min(self, x, value):
        return self.torch.clamp(x, min=value)

    def where(self, condition, a, b):
        return self.torch.where(condition, a, b)

    def zeros_like(self, x):
        return self.torch.zeros_like(x)

    def rfft(self, x):
        return self.torch.fft.rfft(x, dim=0)

    def irfft(self, x, n):
        return self.torch.fft.irfft(x, n=n, dim=0)

    def svd(self, x):
        return self.torch.linalg.svd(x, full_matrices=False)

    def svdvals(self, x):
        return self.torch.linalg.svdvals(x)

    def solve(self, a, b):
        return self.torch.linalg.solve(a, b)

    def qr(self, x):
        return self.torch.linalg.qr(x)[0]

    def eigh(self, x):
        return self.torch.linalg.eigh(x)

    def smallest_eigenvectors(self, x, c):
        return self.torch.linalg.eigh(x)[1][:, :c]

    def sync(self):
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)


def make_backend(name="numpy", device=None, dtype="float64"):
    if name == "numpy":
        return NumpyBackend("cpu", dtype)
    if name == "torch":
        return TorchBackend(device or "cuda", dtype)
    raise ValueError(f"unknown backend: {name}")
