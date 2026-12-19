"""The stator's performance loss: invariance, the soft support minimum, gradients."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from chladni_topopt.levelset import build_levelset_problem
from chladni_topopt.usm import StatorPerformanceFormulation
from examples.usm_stator import build, penalise
from tests.test_usm import _args


def _perf_args(**kw):
    # A frequency target away from the start keeps the band constraint off
    # d = 0, where central differences cannot resolve its curvature.
    return _args(coarsen=4, loss="perf", support_max=0.0025, split_target=0.0,
                 freq_hz=150.0, freq_tol=0.02, **kw)


@pytest.fixture(scope="module")
def stator():
    _, config, levelset = build(_perf_args())
    return penalise(build_levelset_problem(config, levelset, verbose=False), 3.0)


def _inner(problem):
    f = problem.analysis.formulation
    return getattr(f, "inner", f)


def test_builds_the_performance_loss(stator):
    assert isinstance(_inner(stator), StatorPerformanceFormulation)


def test_unchanged_by_flipping_the_modes(stator):
    analysis = stator.analysis
    state = analysis.solve(stator.x0)
    base = analysis.responses(state).values
    for signs in ((-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)):
        modes = [replace(m, phi_full=s * m.phi_full) for m, s in zip(state.modes, signs)]
        again = analysis.formulation.responses(modes, state.design).values
        np.testing.assert_allclose(again, base, rtol=1e-9, atol=1e-12)


def test_soft_minimum_is_close_to_the_hard_one(stator):
    f = _inner(stator)
    state = stator.analysis.solve(stator.x0)
    S, _, worst, _ = f._support([m.phi_full for m in state.modes], state.design.xbar)
    # The soft minimum lies below the hard minimum of the sum, which lies
    # between worst^2 and 2 worst^2; ln(n) / beta bounds the gap.
    n = int(f._quadrant.sum())
    assert S <= 2.0 * worst**2 + 1e-12
    assert S >= worst**2 - np.log(n) / f.support_beta


def test_gradients_match_finite_differences(stator):
    """E ~ xbar^3, full chain Phi -> modes -> responses against central differences."""
    analysis = stator.analysis
    phi0 = stator.x0
    analysis.evaluate(phi0)  # records the references
    _, responses, gradients = analysis.evaluate(phi0)
    frozen = set(stator.driver.optimizer.frozen.tolist())
    band = [n for n in np.flatnonzero(np.abs(phi0) < 1.2 * stator.mesh.dx) if n not in frozen]
    step = 1e-4  # free plate: see test_anchors
    scale = np.maximum(np.abs(gradients).max(axis=1), 1e-3)
    for n in np.random.default_rng(7).choice(band, 6, replace=False):
        pp, pm = phi0.copy(), phi0.copy()
        pp[n] += step
        pm[n] -= step
        fd = (analysis.responses(analysis.solve(pp)).values
              - analysis.responses(analysis.solve(pm)).values) / (2 * step)
        err = np.abs(fd - gradients[:, n]) / scale
        assert np.all(err <= 1e-4), dict(zip(responses.names, err))
