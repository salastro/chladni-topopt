"""SIMP stator baseline: filter adjoint, symmetry, frozen regions, gradients."""

from __future__ import annotations

import argparse

import numpy as np
import pytest

from examples.usm_stator_simp import SolidVoidSIMP, build


def _args(**kw):
    base = dict(quick=True, iterations=2, tol=1e-4, x0=0.72, rmin_elements=3.0, move=0.05,
                beta_max=64.0, beta_interval=60, freq_hz=150.0, n_modes=24, solver="auto")
    base.update(kw)
    return argparse.Namespace(**base)


@pytest.fixture(scope="module")
def problem():
    return build(_args())


def test_filter_is_adjoint_and_keeps_frozen_solid(problem):
    _, mesh, analysis, _, x0, _ = problem
    f = analysis.filter
    rng = np.random.default_rng(1)
    z = rng.random(len(x0))
    g = rng.random(mesh.n_elem)
    xt = f.forward(z)
    assert np.all(xt[f.frozen] == 1.0)
    # <F z, g> = <z, F^T g> for the linear part (frozen entries are constant)
    lin = f.forward(z) - f.forward(np.zeros_like(z))
    np.testing.assert_allclose(lin @ g, z @ f.backward(g), rtol=1e-10)


def test_design_is_mirror_symmetric(problem):
    _, mesh, analysis, _, x0, _ = problem
    xt = analysis.filter.forward(np.random.default_rng(2).random(len(x0))).reshape(mesh.nx, mesh.ny)
    np.testing.assert_allclose(xt, xt[::-1, :])
    np.testing.assert_allclose(xt, xt[:, ::-1])


def test_material_is_continuous_at_the_switch():
    m = SolidVoidSIMP(e=1.0, rho=1.0)
    lo, hi = m.density(np.array([0.1 - 1e-9])), m.density(np.array([0.1 + 1e-9]))
    np.testing.assert_allclose(lo, hi, rtol=1e-6)


def test_gradients_match_finite_differences(problem):
    _, mesh, analysis, _, x0, _ = problem
    z = x0 + 0.1 * np.random.default_rng(3).standard_normal(len(x0))
    z = np.clip(z, 0.05, 0.95)
    analysis.evaluate(z)  # records the references
    _, responses, grads = analysis.evaluate(z)
    step = 1e-5
    scale = np.maximum(np.abs(grads).max(axis=1), 1e-3)
    for n in np.random.default_rng(4).choice(len(z), 5, replace=False):
        zp, zm = z.copy(), z.copy()
        zp[n] += step
        zm[n] -= step
        fd = (analysis.responses(analysis.solve(zp)).values
              - analysis.responses(analysis.solve(zm)).values) / (2 * step)
        err = np.abs(fd - grads[:, n]) / scale
        assert np.all(err <= 1e-3), dict(zip(responses.names, err))
