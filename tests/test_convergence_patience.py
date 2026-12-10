from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from chladni_topopt.driver import WindowedConvergence

HISTORY = Path(__file__).resolve().parents[1] / "docs" / "baseline" / "full_d.history.json"


def _first_settled(patience: int) -> int | None:
    records = json.loads(HISTORY.read_text())["records"]
    conv = WindowedConvergence(window=5, tol=0.002, patience=patience)
    for rec in records:
        error = conv.push(rec["objective"], np.asarray(rec["constraints"]))
        if error <= conv.tol:
            return rec["iteration"]
    return None


def test_paper_test_stops_on_the_spike():
    assert _first_settled(patience=1) == 61


def test_patience_does_not_stop_a_falling_objective():
    assert _first_settled(patience=5) is None


def test_patience_still_settles_on_a_flat_objective():
    conv = WindowedConvergence(window=5, tol=0.002, patience=5)
    errors = [conv.push(1.0, np.array([-0.1])) for _ in range(30)]
    assert errors[-1] <= conv.tol
    first = next(i for i, e in enumerate(errors) if e <= conv.tol)
    assert first == 13
