"""The stator's support term: invariances and gradients."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from chladni_topopt.levelset import build_levelset_problem
from examples.usm_stator import build, penalise
from tests.test_usm import _args


@pytest.fixture(scope="module")
def stator():
    _, config, levelset = build(_args(coarsen=4, support_weight=1.0, no_protect=True))
    return build_levelset_problem(config, levelset, verbose=False)


def _inner(problem):
    f = problem.analysis.formulation
    return getattr(f, "inner", f)


def test_support_term_is_in_the_objective(stator):
    state = stator.analysis.solve(stator.x0)
    r = stator.analysis.responses(state)
    assert r.diagnostics["support_motion_A"] == pytest.approx(1.0)
    assert r.diagnostics["support_motion_B"] == pytest.approx(1.0)
    f = _inner(stator)
    a, _ = f._support(state.modes[0].phi_full)
    assert a > 0.0


def test_unchanged_by_scaling_or_flipping_the_modes(stator):
    analysis = stator.analysis
    state = analysis.solve(stator.x0)
    base = analysis.responses(state).values
    for fa, fb in ((3.0, 1.0), (-1.0, 0.5), (1.0, -2.0)):
        modes = (replace(state.modes[0], phi_full=fa * state.modes[0].phi_full),
                 replace(state.modes[1], phi_full=fb * state.modes[1].phi_full))
        again = analysis.formulation.responses(modes, state.design).values
        np.testing.assert_allclose(again, base, rtol=1e-9, atol=1e-12)


def test_support_gradient_in_phi(stator):
    """d a_s / d phi against central differences on the mode itself."""
    f = _inner(stator)
    state = stator.analysis.solve(stator.x0)
    rng = np.random.default_rng(2)
    for mode in state.modes:
        phi = mode.phi_full
        a, g = f._support(phi)
        step = 1e-6 * np.abs(phi).max()
        dofs = np.concatenate([
            rng.choice(len(phi), 10, replace=False),
            f._support_nodes[:3] * 3, f._support_nodes[:3] * 3 + 1, f._support_nodes[:3] * 3 + 2,
        ])
        for dof in dofs:
            e = np.zeros_like(phi)
            e[dof] = step
            fd = (f._support(phi + e)[0] - f._support(phi - e)[0]) / (2 * step)
            assert abs(fd - g[dof]) <= 1e-5 * np.abs(g).max(), dof


def test_gradients_match_finite_differences(stator):
    """Full chain with the support term on, Phi -> modes -> responses."""
    analysis = stator.analysis
    phi0 = stator.x0
    analysis.evaluate(phi0)  # records the references
    _, responses, gradients = analysis.evaluate(phi0)
    frozen = set(stator.driver.optimizer.frozen.tolist())
    band = [n for n in np.flatnonzero(np.abs(phi0) < 1.2 * stator.mesh.dx) if n not in frozen]
    # Free-plate eigensolves are noisy near 1e-10; a 1e-4 step keeps both
    # that noise and the truncation error small (see test_anchors).
    step = 1e-4
    scale = np.maximum(np.abs(gradients).max(axis=1), 1e-3)
    for n in np.random.default_rng(5).choice(band, 6, replace=False):
        pp, pm = phi0.copy(), phi0.copy()
        pp[n] += step
        pm[n] -= step
        fd = (analysis.responses(analysis.solve(pp)).values
              - analysis.responses(analysis.solve(pm)).values) / (2 * step)
        err = np.abs(fd - gradients[:, n]) / scale
        assert np.all(err <= 1e-4), dict(zip(responses.names, err))


def test_penalised_material_gradients_match_finite_differences():
    """E ~ xbar^3 with linear mass: the full chain against central differences."""
    _, config, levelset = build(_args(coarsen=4, support_weight=1.0, no_protect=True))
    problem = penalise(build_levelset_problem(config, levelset, verbose=False), 3.0)
    assert problem.analysis.sensitivity.material is problem.analysis.material
    analysis = problem.analysis
    phi0 = problem.x0
    analysis.evaluate(phi0)
    _, responses, gradients = analysis.evaluate(phi0)
    frozen = set(problem.driver.optimizer.frozen.tolist())
    band = [n for n in np.flatnonzero(np.abs(phi0) < 1.2 * problem.mesh.dx) if n not in frozen]
    step = 1e-4
    scale = np.maximum(np.abs(gradients).max(axis=1), 1e-3)
    for n in np.random.default_rng(6).choice(band, 6, replace=False):
        pp, pm = phi0.copy(), phi0.copy()
        pp[n] += step
        pm[n] -= step
        fd = (analysis.responses(analysis.solve(pp)).values
              - analysis.responses(analysis.solve(pm)).values) / (2 * step)
        err = np.abs(fd - gradients[:, n]) / scale
        assert np.all(err <= 1e-4), dict(zip(responses.names, err))
