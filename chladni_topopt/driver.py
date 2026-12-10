"""The optimization loop of Fig. 3.

    initialise -> analyse -> track modes -> responses -> adjoint sensitivities
    -> filter/project -> design update -> converged? -> stop

The driver holds no numerics of its own: every stage is an injected component,
and it only sequences them, records history and decides when to stop.
"""

from __future__ import annotations

import dataclasses
import hashlib
import os
import pickle
import time
from collections import deque
from pathlib import Path
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from .analysis import ChladniAnalysis, ModalState
from .filters import Continuation
from .optimizers.base import Optimizer
from .state import Responses


def settings_digest(*objects) -> str:
    digest = hashlib.sha256()
    seen = set()

    def feed(obj) -> None:
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            if id(obj) in seen:
                digest.update(b"<seen>")
                return
            seen.add(id(obj))
            digest.update(type(obj).__qualname__.encode())
            for f in dataclasses.fields(obj):
                if f.init:
                    digest.update(f.name.encode())
                    feed(getattr(obj, f.name, None))
        elif isinstance(obj, np.ndarray):
            if obj.dtype == object:
                feed(list(obj.ravel()))
                return
            arr = np.ascontiguousarray(obj)
            digest.update(f"{arr.dtype}{arr.shape}".encode())
            digest.update(arr.tobytes())
        elif isinstance(obj, (list, tuple)):
            digest.update(f"[{len(obj)}".encode())
            for item in obj:
                feed(item)
        elif isinstance(obj, dict):
            digest.update(f"{{{len(obj)}".encode())
            for key in sorted(obj, key=repr):
                feed(key)
                feed(obj[key])
        else:
            text = repr(obj)
            digest.update(type(obj).__qualname__.encode())
            if " at 0x" not in text:
                digest.update(text.encode())

    for obj in objects:
        feed(obj)
    return digest.hexdigest()


@dataclass
class WindowedConvergence:
    """Eq. (20): compare the last ``window`` objectives with the ``window`` before.

    ::

        error = |sum_{n=0..4} (Obj_{it-n} - Obj_{it-n-5})| / sum_{n=0..4} Obj_{it-n}

    (The paper prints the second index as ``it-(n-5)``, which would reference
    future iterations; this is the standard backward-looking form.)

    ``min_since_reset`` keeps the test from firing on the flat stretch that
    immediately follows a beta update, when the history still describes the
    previous projection sharpness.

    The paper's criterion looks at the objective alone.  That is not enough
    here: the objective plateaus early while the eigenvector constraints are
    still far from satisfied, and acting on it would escalate beta -- and
    eventually stop the run -- at an infeasible design.  Convergence therefore
    also requires the constraints to be met to within ``feasibility_tol``.
    """

    window: int = 5
    tol: float = 0.002
    feasibility_tol: float = 1e-3
    min_since_reset: int = 0
    patience: int = 1
    _history: deque[float] = field(default_factory=deque, init=False)
    _errors: deque[float] = field(default_factory=deque, init=False)
    _since_reset: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.min_since_reset == 0:
            self.min_since_reset = 2 * self.window
        self._history = deque(maxlen=2 * self.window)
        self._errors = deque(maxlen=max(self.patience, 1))

    def reset(self) -> None:
        self._since_reset = 0
        self._errors.clear()

    def push(self, objective: float, constraints: np.ndarray | None = None) -> float:
        """Record an objective value and return the current error measure.

        Returns ``inf`` while the design is infeasible or the window is not yet
        full, so the caller can treat "error <= tol" as "settled".
        """
        self._history.append(float(objective))
        if constraints is not None and len(constraints):
            if float(np.max(constraints)) > self.feasibility_tol:
                self._since_reset += 1
                self._errors.clear()
                return np.inf
        self._since_reset += 1
        if len(self._history) < 2 * self.window or self._since_reset < self.min_since_reset:
            return np.inf
        recent = np.array(self._history)[-self.window :]
        previous = np.array(self._history)[: self.window]
        denom = recent.sum()
        if denom == 0.0:
            return np.inf
        error = float(abs((recent - previous).sum()) / abs(denom))
        self._errors.append(error)
        if len(self._errors) < self.patience:
            return np.inf
        return max(self._errors)


@dataclass
class IterationRecord:
    """One row of the optimization history."""

    iteration: int
    objective: float
    constraints: np.ndarray
    frequencies: np.ndarray
    target_indices: tuple[int, ...]
    target_frequencies: tuple[float, ...]
    macs: tuple[float, ...]
    switched: bool
    beta: float
    error: float
    diagnostics: dict[str, float]
    elapsed: float

    def to_dict(self) -> dict:
        return {
            "iteration": self.iteration,
            "objective": self.objective,
            "constraints": self.constraints.tolist(),
            "frequencies": self.frequencies.tolist(),
            "target_indices": list(self.target_indices),
            "target_frequencies": list(self.target_frequencies),
            "macs": list(self.macs),
            "switched": self.switched,
            "beta": self.beta if np.isfinite(self.beta) else None,
            "error": None if not np.isfinite(self.error) else self.error,
            "diagnostics": dict(self.diagnostics),
            "elapsed": self.elapsed,
        }


@dataclass
class History:
    """Accumulated per-iteration records, with convenience accessors."""

    records: list[IterationRecord] = field(default_factory=list)

    def append(self, record: IterationRecord) -> None:
        self.records.append(record)

    def __len__(self) -> int:
        return len(self.records)

    @property
    def objective(self) -> np.ndarray:
        return np.array([r.objective for r in self.records])

    @property
    def beta(self) -> np.ndarray:
        return np.array([r.beta for r in self.records])

    @property
    def frequencies(self) -> np.ndarray:
        """``(n_iter, n_modes_computed)`` frequency history of the whole spectrum."""
        return np.array([r.frequencies for r in self.records])

    @property
    def target_frequencies(self) -> np.ndarray:
        return np.array([r.target_frequencies for r in self.records])

    def diagnostic(self, key: str) -> np.ndarray:
        return np.array([r.diagnostics[key] for r in self.records])

    def to_dict(self) -> dict:
        return {"records": [r.to_dict() for r in self.records]}


@dataclass
class OptimizationResult:
    """Final design plus everything needed to plot and re-analyse it."""

    x: np.ndarray
    state: ModalState
    responses: Responses
    history: History
    converged: bool
    iterations: int


Callback = Callable[[int, ModalState, Responses, "History"], None]


@dataclass
class TopologyOptimizer:
    """Sequences analysis, sensitivity, continuation and the design update."""

    analysis: ChladniAnalysis
    optimizer: Optimizer
    continuation: Continuation
    convergence: WindowedConvergence = field(default_factory=WindowedConvergence)
    max_iterations: int = 600
    callbacks: Sequence[Callback] = ()
    verbose: bool = True
    state_path: Path | None = None
    save_every: int = 10
    _settings: str | None = field(default=None, init=False, repr=False)

    def _snapshot(self, x, history, next_it, converged=False) -> dict:
        return {
            "x": x, "history": history, "next_it": next_it,
            "optimizer": self.optimizer, "convergence": self.convergence,
            "continuation": self.continuation,
            "trackers": list(self.analysis.trackers),
            "references": self.analysis.references,
            "formulation": self.analysis.formulation,
            "settings": self._settings,
            "max_iterations": self.max_iterations,
            "converged": converged,
        }

    def _save_state(self, x, history, next_it, converged=False) -> None:
        path = Path(self.state_path)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as fh:
            pickle.dump(self._snapshot(x, history, next_it, converged), fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)

    def _load_state(self, snap: dict) -> None:
        continuation = snap["continuation"]
        if hasattr(continuation, "projection"):
            self.analysis.projection.beta = continuation.projection.beta
            continuation.projection = self.analysis.projection
        self.optimizer = snap["optimizer"]
        self.convergence = snap["convergence"]
        self.continuation = continuation
        self.analysis.trackers = snap["trackers"]
        self.analysis.references = snap["references"]
        self.analysis.formulation = snap["formulation"]

    def _resume_point(self) -> dict | None:
        path = Path(self.state_path)
        self._settings = settings_digest(
            self.analysis, self.optimizer, self.continuation, self.convergence
        )
        if not path.exists():
            return None
        with open(path, "rb") as fh:
            snap = pickle.load(fh)
        if snap.get("settings") != self._settings:
            raise ValueError(
                f"{path} was saved by a run with different settings; "
                "rerun with the same settings or delete the file"
            )
        finished = snap["converged"] or snap["next_it"] > snap["max_iterations"]
        if finished and (snap["converged"] or self.max_iterations <= snap["max_iterations"]):
            path.unlink()
            if self.verbose:
                print(f"{path} was a finished run; starting over", flush=True)
            return None
        if snap["next_it"] > self.max_iterations:
            raise ValueError(
                f"{path} holds an unfinished run at iteration {snap['next_it']}, "
                f"past max_iterations={self.max_iterations}; raise the limit or delete the file"
            )
        return snap

    def run(self, x0: np.ndarray) -> OptimizationResult:
        x = np.array(x0, dtype=float)
        history = History()
        state = responses = None
        converged = False
        start = 1
        snap = self._resume_point() if self.state_path is not None else None
        if snap is not None:
            self._load_state(snap)
            x, history, start = snap["x"], snap["history"], snap["next_it"]
            if self.verbose:
                print(f"resumed from {self.state_path} at iteration {start}", flush=True)

        last = start - 1
        for it in range(start, self.max_iterations + 1):
            last = it
            tic = time.perf_counter()
            state, responses, gradients = self.analysis.evaluate(x)
            error = self.convergence.push(
                responses.objective, responses.constraints
            )

            # The run may only stop once the projection has reached its final
            # sharpness; before that, convergence just advances the schedule.
            settled = error <= self.convergence.tol
            at_max = self.continuation.at_max
            if self.continuation.step(settled):
                self.convergence.reset()

            record = IterationRecord(
                iteration=it,
                objective=responses.objective,
                constraints=responses.constraints.copy(),
                frequencies=state.solution.frequencies.copy(),
                target_indices=tuple(m.index for m in state.modes),
                target_frequencies=tuple(m.frequency for m in state.modes),
                macs=tuple(t.mac for t in state.tracking),
                switched=any(t.switched for t in state.tracking),
                beta=self.continuation.beta,
                error=error,
                diagnostics=dict(responses.diagnostics),
                elapsed=time.perf_counter() - tic,
            )
            history.append(record)
            if self.verbose:
                self._log(record)
            for callback in self.callbacks:
                callback(it, state, responses, history)

            if settled and at_max:
                converged = True
                break

            x = self.optimizer.update(
                x,
                responses.objective,
                gradients[0],
                responses.constraints,
                gradients[1:],
            )
            if self.state_path is not None and it % self.save_every == 0:
                self._save_state(x, history, it + 1)

        if self.state_path is not None and last >= start:
            self._save_state(x, history, last + 1, converged)

        return OptimizationResult(
            x=x,
            state=state,
            responses=responses,
            history=history,
            converged=converged,
            iterations=len(history),
        )

    @staticmethod
    def _log(record: IterationRecord) -> None:
        cons = " ".join(f"{c:+.3e}" for c in record.constraints)
        freqs = " ".join(f"{f:7.2f}" for f in record.target_frequencies)
        err = "   --  " if not np.isfinite(record.error) else f"{record.error:.1e}"
        switched = " *switch*" if record.switched else ""
        print(
            f"it {record.iteration:4d} | obj {record.objective:10.5f} | "
            f"g [{cons}] | vol {record.diagnostics['volume_fraction']:.4f} | "
            f"f {freqs} Hz | mode {list(record.target_indices)} | "
            f"beta {record.beta:5.1f} | err {err}{switched}",
            flush=True,
        )
