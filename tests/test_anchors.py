"""MEMS anchor placement: invariances, the rotation term, and gradients."""

from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np
import pytest

from chladni_topopt.levelset import build_levelset_problem
from examples.mems_anchor import build


def _args(**kw):
    base = dict(anchors="midsides", quick=True, iterations=3, tol=1e-4, mode=6, holes=(5, 5),
                lever=0.2, electrode_min=0.5, freq_tol=0.02, perimeter_weight=0.2,
                live_edge=False, solver="auto", coarsen=4)
    base.update(kw)
    return argparse.Namespace(**base)


@pytest.fixture(scope="module", params=["midsides", "corners"])
def resonator(request):
    _, config, levelset = build(_args(anchors=request.param))
    return build_levelset_problem(config, levelset, verbose=False)


def _inner(problem):
    f = problem.analysis.formulation
    return getattr(f, "inner", f)


def test_unchanged_by_scaling_or_flipping_the_mode(resonator):
    analysis = resonator.analysis
    state = analysis.solve(resonator.x0)
    base = analysis.responses(state).values
    for factor in (3.0, -1.0, -0.2):
        modes = [replace(state.modes[0], phi_full=factor * state.modes[0].phi_full)]
        again = analysis.formulation.responses(modes, state.design).values
        np.testing.assert_allclose(again, base, rtol=1e-9, atol=1e-12)


def test_rotation_at_an_anchor_counts(resonator):
    """A mode that is still at the anchors in w but tilts there is penalised."""
    f = _inner(resonator)
    phi = np.zeros(resonator.mesh.n_dof)
    phi[0::3] = 1.0  # uniform w, so the plate RMS is 1
    a0, _, parts0 = f.anchor_motion(phi)
    phi[f._anchor_nodes * 3] = 0.0
    a_still, _, _ = f.anchor_motion(phi)
    phi[f._anchor_nodes * 3 + 1] = 0.5
    a_tilt, _, parts = f.anchor_motion(phi)
    assert a_still < 1e-3 * a0
    assert parts["anchor_rotation"] > 0 and a_tilt > a_still


def test_gradients_match_finite_differences(resonator):
    analysis = resonator.analysis
    phi0 = resonator.x0
    analysis.evaluate(phi0)  # records the references
    # At the reference frequency d = 0, where the log constraint's curvature is
    # 1/floor^2 and central differences cannot resolve it; move off it.
    _inner(resonator).lam_ref *= 0.97
    _, responses, gradients = analysis.evaluate(phi0)
    frozen = set(resonator.driver.optimizer.frozen.tolist())
    band = [n for n in np.flatnonzero(np.abs(phi0) < 1.2 * resonator.mesh.dx) if n not in frozen]
    # Free-plate eigensolves are noisy at the 1e-10 level: a 1e-5 step turns
    # that into 1e-3 gradient error; 1e-4 keeps both truncation and noise small.
    step = 1e-4
    scale = np.maximum(np.abs(gradients).max(axis=1), 1e-3)
    for n in np.random.default_rng(4).choice(band, 6, replace=False):
        pp, pm = phi0.copy(), phi0.copy()
        pp[n] += step
        pm[n] -= step
        fd = (analysis.responses(analysis.solve(pp)).values
              - analysis.responses(analysis.solve(pm)).values) / (2 * step)
        err = np.abs(fd - gradients[:, n]) / scale
        assert np.all(err <= 1e-4), dict(zip(responses.names, err))
