"""Sparse matrix products on a CUDA GPU, called from CPU code.

ARPACK's shift-invert loop alternates a solve with the factor of ``K`` (on
the CPU, PARDISO) and a product with ``M``. The product is memory-bound, and
the GPU has far more memory bandwidth than the CPU, so doing only the
product there pays even with the vector copied across each time. Measured,
float64, GTX 1650 Ti, round trip included: 0.21 -> 0.11 ms on the quick mesh
and 1.39 -> 0.27 ms on the paper mesh. Triangular solves are slower on the
GPU (sequential dependencies), so they stay on the CPU.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator


def gpu_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


class GPUProductOperator(LinearOperator):
    """``A @ x`` on the GPU for one sparse matrix, as a SciPy LinearOperator.

    The matrix is uploaded once (``update``); each product copies the vector
    in and the result out through pinned host buffers. float64 throughout.
    """

    def __init__(self, a: sp.spmatrix) -> None:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("GPUProductOperator needs a CUDA GPU visible to PyTorch")
        self._torch = torch
        self._dev = torch.device("cuda")
        n = a.shape[0]
        super().__init__(dtype=np.float64, shape=a.shape)
        self._in = torch.empty(n, dtype=torch.float64).pin_memory()
        self._out = torch.empty(n, dtype=torch.float64).pin_memory()
        self._x = torch.empty(n, dtype=torch.float64, device=self._dev)
        self.update(a)

    def update(self, a: sp.spmatrix) -> None:
        a = sp.csr_matrix(a)
        if not a.has_sorted_indices:
            a = a.sorted_indices()
        t = self._torch
        self._a = t.sparse_csr_tensor(
            t.from_numpy(a.indptr.astype(np.int64)),
            t.from_numpy(a.indices.astype(np.int64)),
            t.from_numpy(np.ascontiguousarray(a.data, dtype=np.float64)),
            size=a.shape, dtype=t.float64, device=self._dev,
        )

    def _matvec(self, x: np.ndarray) -> np.ndarray:
        self._in.numpy()[:] = np.asarray(x, dtype=np.float64).ravel()
        self._x.copy_(self._in, non_blocking=True)
        self._out.copy_(self._a @ self._x)
        return self._out.numpy().copy()

    def _matmat(self, x: np.ndarray) -> np.ndarray:
        t = self._torch
        xx = t.from_numpy(np.ascontiguousarray(x, dtype=np.float64)).to(self._dev)
        return (self._a @ xx).cpu().numpy()
