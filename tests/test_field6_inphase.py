"""In-phase formulation (projector, haptics): partials, invariances, full gradients."""

from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np
import pytest

from chladni_topopt.field6 import InPhaseFormulation, SolidMeasures
from chladni_topopt.levelset import build_levelset_problem
from examples.field6_apps import build


def _args(app, **kw):
    base = dict(app=app, quick=True, iterations=3, tol=1e-4, mode=None, holes=None,
                freq_tol=0.02, freq_hz=None, retune=None, guard_min=0.5, lever=0.2,
                ipr_min=0.7, perimeter_weight=0.2, live_edge=False, solver="auto", coarsen=4)
    base.update(kw)
    return argparse.Namespace(**base)


def _inner(problem):
    f = problem.analysis.formulation
    return getattr(f, "inner", f)


@pytest.fixture(scope="module", params=["projector", "haptics"])
def problem(request):
    _, config, levelset = build(_args(request.param))
    return build_levelset_problem(config, levelset, verbose=False)


def test_partials_in_phi_and_xbar():
    """``in_phase`` and ``ipr`` partials against central differences, no eigensolve."""
    _, config, _ = build(_args("projector"))
    f = config.formulation
    mesh = f.mesh
    rng = np.random.default_rng(0)
    phi = rng.standard_normal(mesh.n_dof) + 1.0
    xbar = rng.uniform(0.05, 1.0, mesh.n_elem)
    solid = SolidMeasures(mesh)
    for fun in (lambda p, x: f.in_phase(p, x), lambda p, x: solid.ipr(p, x),
                lambda p, x: solid.msq(p, x)):
        val, gp, gx = fun(phi, xbar)
        h = 1e-6
        for i in rng.choice(mesh.n_dof, 5, replace=False):
            pp, pm = phi.copy(), phi.copy()
            pp[i] += h
            pm[i] -= h
            fd = (fun(pp, xbar)[0] - fun(pm, xbar)[0]) / (2 * h)
            assert abs(fd - gp[i]) <= 1e-6 * max(1.0, abs(gp).max())
        for e in rng.choice(mesh.n_elem, 5, replace=False):
            xp, xm = xbar.copy(), xbar.copy()
            xp[e] += h
            xm[e] -= h
            fd = (fun(phi, xp)[0] - fun(phi, xm)[0]) / (2 * h)
            assert abs(fd - gx[e]) <= 1e-6 * max(1.0, abs(gx).max())


def test_piston_is_one_and_cancelling_is_zero():
    _, config, _ = build(_args("projector"))
    f = config.formulation
    mesh = f.mesh
    xbar = np.ones(mesh.n_elem)
    phi = np.zeros(mesh.n_dof)
    phi[0::3] = 2.5
    assert f.in_phase(phi, xbar)[0] == pytest.approx(1.0)
    x = mesh.node_coords()[:, 0]
    phi[0::3] = np.where(x < 0.5 * mesh.lx, 1.0, -1.0)
    assert f.in_phase(phi, xbar)[0] < 1e-2


def test_unchanged_by_scaling_or_flipping_the_mode(problem):
    analysis = problem.analysis
    state = analysis.solve(problem.x0)
    base = analysis.responses(state).values
    for factor in (3.0, -1.0, -0.2):
        modes = [replace(state.modes[0], phi_full=factor * state.modes[0].phi_full)]
        again = analysis.formulation.responses(modes, state.design).values
        np.testing.assert_allclose(again, base, rtol=1e-9, atol=1e-12)


def test_gradients_match_finite_differences(problem):
    """Adjoint (phi, lambda) and direct (xbar) terms together, through the level set."""
    analysis = problem.analysis
    phi0 = problem.x0
    analysis.evaluate(phi0)  # records the references
    inner = _inner(problem)
    inner.lam_ref *= 0.97  # off d = 0, where the log band is not resolvable
    if isinstance(inner, InPhaseFormulation) and inner.ipr_min == 0.0:
        inner.ipr_min = 0.7
    _, responses, gradients = analysis.evaluate(phi0)
    frozen = set(problem.driver.optimizer.frozen.tolist())
    band = [n for n in np.flatnonzero(np.abs(phi0) < 1.2 * problem.mesh.dx) if n not in frozen]
    step = 1e-4
    scale = np.maximum(np.abs(gradients).max(axis=1), 1e-3)
    for n in np.random.default_rng(4).choice(band, 6, replace=False):
        pp, pm = phi0.copy(), phi0.copy()
        pp[n] += step
        pm[n] -= step
        fd = (analysis.responses(analysis.solve(pp)).values
              - analysis.responses(analysis.solve(pm)).values) / (2 * step)
        err = np.abs(fd - gradients[:, n]) / scale
        assert np.all(err <= 2e-4), dict(zip(responses.names, err))
