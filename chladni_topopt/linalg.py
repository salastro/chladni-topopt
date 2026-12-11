"""Sparse direct factorizations, behind a swappable interface.

Almost all of an iteration's time goes into two factorizations: ``K`` for the
shift-invert eigensolve and the bordered adjoint matrix for the sensitivities.
This module lets the backend change without touching either caller.

Two backends ship:

* :class:`SuperLUFactorizer` -- SciPy's ``splu``.  Always available,
  single-threaded, general LU.  The fallback.
* :class:`PardisoFactorizer` -- Intel MKL PARDISO through ``pypardiso``
  (``pip install pypardiso``).  Supernodal and multithreaded, and it exploits
  symmetry, which ``splu`` does not.

Callers say whether a matrix is ``definite``.  ``K`` is symmetric positive
definite; the bordered adjoint matrix ``[[K - lam M, M phi], [phi^T M, 0]]``
is symmetric *indefinite* and must never be factorized as if it were SPD.
On this problem PARDISO's SPD path happens to fail loudly on it (error -4,
zero pivot), but nothing guarantees that in general.  The flag is per call
precisely so one setting can never cover both.
"""

from __future__ import annotations

import contextlib
import importlib.util
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu


@runtime_checkable
class Factorization(Protocol):
    """A factorized matrix that can solve for one or several right-hand sides."""

    def solve(self, b: np.ndarray) -> np.ndarray:
        """Solve ``A x = b`` for ``b`` of shape ``(n,)`` or ``(n, k)``."""
        ...


@runtime_checkable
class Factorizer(Protocol):
    """Produces factorizations of symmetric sparse matrices."""

    #: Short backend name, for logs and benchmark tables.
    name: str

    def factorize(self, a: sp.spmatrix, *, definite: bool) -> Factorization:
        """Factorize a symmetric matrix.

        ``definite=True`` promises the matrix is positive definite; pass
        ``False`` for anything else, including every bordered/saddle-point
        system.
        """
        ...


# -- SuperLU ------------------------------------------------------------------


@dataclass
class _SuperLUFactorization:
    lu: object

    def solve(self, b: np.ndarray) -> np.ndarray:
        return self.lu.solve(np.asarray(b, dtype=float))


@dataclass(frozen=True)
class SuperLUFactorizer:
    """SciPy's SuperLU.  Ignores ``definite``: it is a general LU either way."""

    name: str = "superlu"

    def factorize(self, a: sp.spmatrix, *, definite: bool) -> Factorization:
        return _SuperLUFactorization(splu(sp.csc_matrix(a)))


# -- PARDISO ------------------------------------------------------------------

#: PARDISO matrix types.
_REAL_SPD = 2
_REAL_SYMMETRIC_INDEFINITE = -2


def _upper_with_full_diagonal(a: sp.spmatrix) -> sp.csr_matrix:
    """Upper triangle in CSR with every diagonal entry *stored*.

    PARDISO's symmetric matrix types read only the upper triangle and require
    each diagonal position to be present in the sparsity pattern, even when
    its value is zero.  The bordered adjoint matrix has exactly such a zero,
    in the corner, which SciPy does not store.  Adding a stored zero diagonal
    in COO form keeps the entries: COO -> CSR conversion sums duplicates but
    does not prune explicit zeros.
    """
    upper = sp.triu(sp.coo_matrix(a), format="coo")
    n = a.shape[0]
    rows = np.concatenate([upper.row, np.arange(n)])
    cols = np.concatenate([upper.col, np.arange(n)])
    data = np.concatenate([upper.data, np.zeros(n)])
    out = sp.coo_matrix((data, (rows, cols)), shape=a.shape).tocsr()
    out.sort_indices()
    return out


class _PardisoHandle:
    """One PARDISO handle: a symbolic analysis and the current numeric factor.

    The symbolic phase (fill-reducing ordering) costs about six times the
    numeric factorization on the paper mesh (135 ms against 22 ms), and the
    sparsity pattern of ``K`` -- and of the bordered matrix -- is the same
    every iteration.  So the analysis is done once per pattern and only the
    numeric phase is repeated.

    The MKL memory behind a handle is outside Python's control, so it is
    released explicitly when the handle goes away.
    """

    def __init__(self, a_upper: sp.csr_matrix, mtype: int) -> None:
        from pypardiso import PyPardisoSolver

        self.indptr = a_upper.indptr.copy()
        self.indices = a_upper.indices.copy()
        # PARDISO's arrays are 1-based int32; converted once per pattern.
        self._ia = (self.indptr + 1).astype(np.int32)
        self._ja = (self.indices + 1).astype(np.int32)
        self.generation = 0
        self._solver = PyPardisoSolver(mtype=mtype)
        _pin_mkl_threads(self._solver.libmkl)
        self._solver.set_statistical_info_off()
        self._solver.set_iparm(12, 0)  # CSR input, no transpose
        self._data = None
        self._call(11, np.zeros((len(self.indptr) - 1, 1)), a_upper.data)

    def same_pattern(self, a_upper: sp.csr_matrix) -> bool:
        return np.array_equal(a_upper.indptr, self.indptr) and np.array_equal(
            a_upper.indices, self.indices
        )

    def refactor(self, data: np.ndarray) -> None:
        self._data = np.ascontiguousarray(data, dtype=np.float64)
        self._call(22, np.zeros((len(self.indptr) - 1, 1)), self._data)
        self.generation += 1

    def solve(self, b: np.ndarray) -> np.ndarray:
        # PARDISO reads raw doubles: anything else would be read past its end.
        b = np.asfortranarray(np.asarray(b, dtype=np.float64).reshape(b.shape[0], -1))
        return self._call(33, b, self._data)

    def _call(self, phase: int, b: np.ndarray, data: np.ndarray) -> np.ndarray:
        import ctypes

        from pypardiso.pardiso_wrapper import PyPardisoError

        s = self._solver
        x = np.zeros_like(b)
        err = ctypes.c_int32(0)
        i32 = ctypes.POINTER(ctypes.c_int32)
        f64 = ctypes.POINTER(ctypes.c_double)
        s._mkl_pardiso(
            s.pt.ctypes.data_as(ctypes.POINTER(s._pt_type[0])),
            ctypes.byref(ctypes.c_int32(1)),
            ctypes.byref(ctypes.c_int32(1)),
            ctypes.byref(ctypes.c_int32(s.mtype)),
            ctypes.byref(ctypes.c_int32(phase)),
            ctypes.byref(ctypes.c_int32(len(self.indptr) - 1)),
            data.ctypes.data_as(f64),
            self._ia.ctypes.data_as(i32),
            self._ja.ctypes.data_as(i32),
            s.perm.ctypes.data_as(i32),
            ctypes.byref(ctypes.c_int32(b.shape[1])),
            s.iparm.ctypes.data_as(i32),
            ctypes.byref(ctypes.c_int32(0)),
            b.ctypes.data_as(f64),
            x.ctypes.data_as(f64),
            ctypes.byref(err),
        )
        if err.value != 0:
            raise PyPardisoError(err.value)
        return x

    def free(self) -> None:
        solver = getattr(self, "_solver", None)
        if solver is not None:
            try:
                solver.free_memory(everything=True)
            except ImportError:
                pass  # interpreter shutting down: the process frees everything
            finally:
                self._solver = None

    def __del__(self) -> None:
        self.free()


class _PardisoFactorization:
    """The numeric factor a handle held when this object was made.

    A later ``factorize`` with the same pattern overwrites the handle's
    factor in place, so an older factorization would silently solve with
    the new matrix.  It refuses instead.
    """

    def __init__(self, handle: _PardisoHandle) -> None:
        self._handle = handle
        self._generation = handle.generation

    def solve(self, b: np.ndarray) -> np.ndarray:
        if self._handle.generation != self._generation:
            raise RuntimeError(
                "this PARDISO factorization was replaced by a newer one of the "
                "same sparsity pattern; factorize again to solve with it"
            )
        b = np.asarray(b)
        return self._handle.solve(b).reshape(b.shape)


@dataclass(frozen=True)
class PardisoFactorizer:
    """Intel MKL PARDISO via ``pypardiso``: multithreaded and symmetry-aware.

    SPD matrices use a Cholesky-type factorization (matrix type 2), and
    indefinite ones use Bunch-Kaufman pivoting (type -2).  The thread count
    follows MKL's usual controls, e.g. ``MKL_NUM_THREADS``.

    One handle is kept per matrix type, and its symbolic analysis is reused
    while the sparsity pattern stays the same, which in the optimizer is
    always.  The price: a new factorization of the same type and pattern
    invalidates the previous one (it raises if used).  Every caller here
    factorizes, solves and discards within one iteration.
    """

    name: str = "pardiso"
    _handles: dict = field(default_factory=dict, compare=False, repr=False)

    def __post_init__(self) -> None:
        if not pardiso_available():
            raise ImportError(
                "PardisoFactorizer needs pypardiso: `pip install pypardiso` "
                "(it brings Intel MKL). SuperLUFactorizer works without it."
            )

    def factorize(self, a: sp.spmatrix, *, definite: bool) -> Factorization:
        mtype = _REAL_SPD if definite else _REAL_SYMMETRIC_INDEFINITE
        upper = upper_triangle(a)
        handle = self._handles.get(mtype)
        if handle is None or not handle.same_pattern(upper):
            if handle is not None:
                handle.free()
            handle = self._handles[mtype] = _PardisoHandle(upper, mtype)
        handle.refactor(upper.data)
        return _PardisoFactorization(handle)


#: Index maps from a symmetric CSC/CSR matrix's stored entries to its upper
#: triangle, keyed by pattern.  Recomputing one costs ~20 ms on the paper
#: mesh; applying it ~1 ms.
_UPPER_CACHE: dict = {}


def upper_triangle(a: sp.spmatrix) -> sp.csr_matrix:
    """:func:`_upper_with_full_diagonal`, cached on the sparsity pattern.

    For a symmetric matrix held in CSC (or CSR) with sorted indices, the
    upper triangle in CSR is a fixed subset of the stored entries, plus any
    missing diagonal entries as stored zeros.  The subset is found once per
    pattern; afterwards only the values are gathered.
    """
    if not (sp.issparse(a) and a.format in ("csc", "csr")):
        return _upper_with_full_diagonal(a)
    if not a.has_sorted_indices:
        a = a.copy()
        a.sort_indices()
    key = (a.format, a.shape, a.nnz)
    hit = _UPPER_CACHE.get(key)
    if hit is not None and np.array_equal(hit[0], a.indptr) and np.array_equal(hit[1], a.indices):
        _, _, take, extra, indptr, indices = hit
    else:
        # Mark each stored entry with its position, then take the upper
        # triangle the slow way once.
        marker = a.copy()
        marker.data = np.arange(1, a.nnz + 1, dtype=float)
        upper = _upper_with_full_diagonal(marker)
        pos = upper.data.astype(np.int64) - 1  # -1: an added zero diagonal
        take = pos
        extra = pos < 0
        indptr, indices = upper.indptr.copy(), upper.indices.copy()
        if len(_UPPER_CACHE) >= 4:  # a run needs two: K and the bordered matrix
            _UPPER_CACHE.clear()
        _UPPER_CACHE[key] = (a.indptr.copy(), a.indices.copy(), take, extra, indptr, indices)
    data = a.data[np.where(extra, 0, take)]
    data[extra] = 0.0
    return sp.csr_matrix((data, indices, indptr), shape=a.shape)


# -- threading ---------------------------------------------------------------


def openblas_single_threaded():
    """Context manager holding OpenBLAS to one thread, leaving MKL alone.

    The eigensolve alternates, every Lanczos step, between a triangular solve
    in the factorization backend and a small orthogonalization in numpy's
    OpenBLAS.  Both use OpenMP-style thread pools, and a pool that has just
    finished keeps its threads spinning -- so the two libraries spend the
    iteration stealing cores from each other.  Measured on the paper mesh:
    the PARDISO eigensolve takes 3.05 s with default threading and 0.53 s with
    OpenBLAS held to one thread.  Even SuperLU gains (2.72 s -> 2.08 s).  The
    OpenBLAS work here is memory-bound vector work that gains nothing from
    threads.

    Scoped rather than global, so importing this package never changes a host
    program's thread settings.  Only OpenBLAS is limited, because MKL also
    registers as a BLAS library and limiting it would make PARDISO
    single-threaded.  Without ``threadpoolctl`` this is a no-op; setting
    ``OPENBLAS_NUM_THREADS=1`` in the environment has the same effect.
    """
    try:
        from threadpoolctl import ThreadpoolController
    except ImportError:
        return contextlib.nullcontext()
    # Select by internal API: a ``limits`` dict would be keyed by library
    # *prefix* (libopenblas, libscipy_openblas, ...), and an unknown key is
    # silently ignored -- which is how a first version of this did nothing.
    controller = ThreadpoolController()
    openblas = controller.select(internal_api="openblas")
    if openblas.lib_controllers:
        return openblas.limit(limits=1)
    # Some builds (Nix's ``libblas.so.3``) hide an OpenMP-threaded OpenBLAS
    # under a generic name that threadpoolctl does not recognise; only its
    # OpenMP runtime shows.  Limiting that runtime reaches the BLAS, and
    # leaves PARDISO alone once MKL's own thread count is pinned, which
    # :class:`_PardisoHandle` does.  Measured on the paper mesh: ARPACK's
    # bookkeeping fell from 5.6 s to 0.8 s over 20 iterations.
    if _MKL_PINNED:
        return controller.select(user_api="openmp").limit(limits=1)
    return contextlib.nullcontext()


#: Set once MKL's thread count has been fixed explicitly, so that limiting the
#: shared OpenMP runtime no longer makes PARDISO single-threaded.
_MKL_PINNED: list = []


def _pin_mkl_threads(libmkl) -> None:
    if _MKL_PINNED:
        return
    try:
        n = libmkl.MKL_Get_Max_Threads()
        libmkl.MKL_Set_Num_Threads(n)
    except AttributeError:
        return
    _MKL_PINNED.append(n)


# -- selection ---------------------------------------------------------------


def pardiso_available() -> bool:
    return importlib.util.find_spec("pypardiso") is not None


def default_factorizer() -> Factorizer:
    """PARDISO if ``pypardiso`` is installed, otherwise SuperLU."""
    return PardisoFactorizer() if pardiso_available() else SuperLUFactorizer()


def make_factorizer(name: str) -> Factorizer:
    """Resolve ``"auto"``, ``"superlu"`` or ``"pardiso"`` to a backend."""
    if name == "auto":
        return default_factorizer()
    if name == "superlu":
        return SuperLUFactorizer()
    if name == "pardiso":
        return PardisoFactorizer()
    raise ValueError(f"unknown solver {name!r}; expected auto, superlu or pardiso")
