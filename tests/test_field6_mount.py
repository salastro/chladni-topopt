"""Nodal equipment mount: invariances and gradients, including the plate-only measures."""

from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np
import pytest

from chladni_topopt.field6 import SolidMeasures
from chladni_topopt.levelset import build_levelset_problem
from examples.field6_apps import build


def _args(**kw):
    base = dict(app="mount", quick=True, iterations=3, tol=1e-4, mode=None, holes=None,
                freq_tol=0.02, freq_hz=None, retune=None, guard_min=0.5, lever=0.2,
                ipr_min=0.7, perimeter_weight=0.2, live_edge=False, solver="auto", coarsen=4)
    base.update(kw)
    return argparse.Namespace(**base)


@pytest.fixture(scope="module")
def mount():
    _, config, levelset = build(_args())
    return build_levelset_problem(config, levelset, verbose=False)


def _inner(problem):
    f = problem.analysis.formulation
    return getattr(f, "inner", f)


def test_unchanged_by_scaling_or_flipping_the_mode(mount):
    analysis = mount.analysis
    state = analysis.solve(mount.x0)
    base = analysis.responses(state).values
    for factor in (3.0, -1.0, -0.2):
        modes = [replace(state.modes[0], phi_full=factor * state.modes[0].phi_full)]
        again = analysis.formulation.responses(modes, state.design).values
        np.testing.assert_allclose(again, base, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("which", ["msq", "ipr"])
def test_solid_measures_partials(mount, which):
    """Direct partials of msq and ipr in phi and xbar against central differences."""
    rng = np.random.default_rng(1)
    sm = SolidMeasures(mount.mesh)
    phi = rng.standard_normal(mount.mesh.n_dof)
    xbar = rng.uniform(0.1, 1.0, mount.mesh.n_elem)
    f = getattr(sm, which)
    _, gphi, gx = f(phi, xbar)
    h = 1e-6
    for i in rng.choice(len(phi), 5, replace=False):
        p, m = phi.copy(), phi.copy()
        p[i] += h
        m[i] -= h
        fd = (f(p, xbar)[0] - f(m, xbar)[0]) / (2 * h)
        assert abs(fd - gphi[i]) <= 1e-6 * max(1.0, abs(gphi).max())
    for e in rng.choice(len(xbar), 5, replace=False):
        p, m = xbar.copy(), xbar.copy()
        p[e] += h
        m[e] -= h
        fd = (f(phi, p)[0] - f(phi, m)[0]) / (2 * h)
        assert abs(fd - gx[e]) <= 1e-6 * max(1.0, abs(gx).max())


def test_participation_low_for_a_local_mode(mount):
    sm = SolidMeasures(mount.mesh)
    xbar = np.ones(mount.mesh.n_elem)
    phi = np.zeros(mount.mesh.n_dof)
    phi[0::3] = 1.0
    assert sm.ipr(phi, xbar)[0] == pytest.approx(1.0)
    phi[0::3] = 0.0
    phi[0:30:3] = 1.0
    assert sm.ipr(phi, xbar)[0] < 0.05


def test_gradients_match_finite_differences(mount):
    analysis = mount.analysis
    phi0 = mount.x0
    analysis.evaluate(phi0)  # records the references
    _inner(mount).lam_ref *= 0.97  # move off d = 0, see test_anchors
    _, responses, gradients = analysis.evaluate(phi0)
    frozen = set(mount.driver.optimizer.frozen.tolist())
    band = [n for n in np.flatnonzero(np.abs(phi0) < 1.2 * mount.mesh.dx) if n not in frozen]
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
