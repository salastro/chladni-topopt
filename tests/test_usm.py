"""The two-mode USM stator: curvature operator, symmetry, invariances, gradients."""

from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np
import pytest

from chladni_topopt.levelset import build_levelset_problem
from chladni_topopt.levelset.initial import mirror_nodes
from chladni_topopt.mesh import StructuredQuadMesh
from chladni_topopt.usm import trace_curvature_operator
from examples.usm_stator import build


def _args(**kw):
    base = dict(quick=True, iterations=3, tol=1e-4, push_mode=6, drag_mode=7, holes=(5, 4),
                split=0.005, kappa_patch=0.05, perimeter_weight=0.2, live_edge=False,
                no_protect=False, solver="auto")
    base.update(kw)
    return argparse.Namespace(**base)


@pytest.fixture(scope="module")
def stator():
    _, config, levelset = build(_args(coarsen=4))  # 30 x 25: small enough for finite differences
    problem = build_levelset_problem(config, levelset, verbose=False)
    return problem


def test_trace_curvature_of_a_pure_bending_field():
    """theta_x = a y, theta_y = -b x gives kappa_xx = b, kappa_yy = a everywhere."""
    mesh = StructuredQuadMesh(lx=1.2, ly=1.0, nx=12, ny=10)
    xy = mesh.node_coords()
    a, b = 0.7, -1.3
    phi = np.zeros(mesh.n_dof)
    phi[1::3] = a * xy[:, 1]
    phi[2::3] = -b * xy[:, 0]
    np.testing.assert_allclose(trace_curvature_operator(mesh) @ phi, a + b, atol=1e-12)


def test_y_mirror_is_an_involution_that_flips_y():
    mesh = StructuredQuadMesh(lx=2.4, ly=2.0, nx=24, ny=20)
    m = mirror_nodes(mesh, axis="y")
    xy = mesh.node_coords()
    assert (m[m] == np.arange(len(m))).all()
    np.testing.assert_allclose(xy[m, 1], 2.0 - xy[:, 1], atol=1e-9)
    np.testing.assert_allclose(xy[m, 0], xy[:, 0], atol=1e-9)


def test_initial_design_is_symmetric_about_both_axes(stator):
    phi = stator.x0
    for axis in ("x", "y"):
        np.testing.assert_allclose(phi, phi[mirror_nodes(stator.mesh, axis)], atol=1e-12)


def test_modes_fall_in_their_symmetry_classes(stator):
    state = stator.analysis.solve(stator.x0)
    mesh = stator.mesh
    my = mirror_nodes(mesh, "y")
    wa, wb = (m.phi_full[0::3] for m in state.modes)
    assert np.allclose(wa[my], wa, atol=1e-6 * np.abs(wa).max())   # push: even in y
    assert np.allclose(wb[my], -wb, atol=1e-6 * np.abs(wb).max())  # drag: odd in y


def test_unchanged_by_scaling_or_flipping_the_modes(stator):
    analysis = stator.analysis
    state = analysis.solve(stator.x0)
    base = analysis.responses(state).values
    for fa, fb in ((3.0, 1.0), (-1.0, 0.5), (1.0, -2.0)):
        modes = (replace(state.modes[0], phi_full=fa * state.modes[0].phi_full),
                 replace(state.modes[1], phi_full=fb * state.modes[1].phi_full))
        again = analysis.formulation.responses(modes, state.design).values
        np.testing.assert_allclose(again, base, rtol=1e-9, atol=1e-12)


def test_gradients_match_finite_differences(stator):
    """Full chain, Phi -> modes -> responses, against central differences.

    The sign and patch terms are exactly flat here (every surround node and
    every patch element already has its expected sign, so c = u = 1 and the
    gradient is 0); they are checked away from that point by the next test.
    """
    analysis = stator.analysis
    phi0 = stator.x0
    _, responses, gradients = analysis.evaluate(phi0)
    frozen = set(stator.driver.optimizer.frozen.tolist())
    h = stator.mesh.dx
    band = [n for n in np.flatnonzero(np.abs(phi0) < 1.2 * h) if n not in frozen]
    step = 1e-5
    scale = np.maximum(np.abs(gradients).max(axis=1), 1e-3)
    for n in np.random.default_rng(3).choice(band, 6, replace=False):
        pp, pm = phi0.copy(), phi0.copy()
        pp[n] += step
        pm[n] -= step
        fd = (analysis.responses(analysis.solve(pp)).values
              - analysis.responses(analysis.solve(pm)).values) / (2 * step)
        err = np.abs(fd - gradients[:, n]) / scale
        assert np.all(err <= 1e-4), dict(zip(responses.names, err))


def test_sign_and_patch_gradients_in_phi(stator):
    """dC/dphi of every term, on mode shapes perturbed so c, u < 1."""
    analysis = stator.analysis
    state = analysis.solve(stator.x0)
    formulation = analysis.formulation
    rng = np.random.default_rng(1)
    modes = []
    for m in state.modes:
        noise = rng.standard_normal(m.phi_full.shape) * 0.3 * np.abs(m.phi_full).max()
        modes.append(replace(m, phi_full=m.phi_full + noise))
    base = formulation.responses(modes, state.design)
    names = base.names
    assert base.values[names.index("sign_A")] > -formulation.inner.kappa
    assert base.values[names.index("patch_B")] > -formulation.inner.kappa_patch
    step = 1e-6 * np.abs(modes[0].phi_full).max()
    for s in (0, 1):
        for dof in rng.choice(len(modes[s].phi_full), 25, replace=False):
            plus, minus = list(modes), list(modes)
            e = np.zeros_like(modes[s].phi_full)
            e[dof] = step
            plus[s] = replace(modes[s], phi_full=modes[s].phi_full + e)
            minus[s] = replace(modes[s], phi_full=modes[s].phi_full - e)
            fd = (formulation.responses(plus, state.design).values
                  - formulation.responses(minus, state.design).values) / (2 * step)
            scale = np.maximum(np.abs(base.dphi[:, s]).max(axis=1), 1e-12)
            err = np.abs(fd - base.dphi[:, s, dof]) / scale
            assert np.all(err <= 1e-5), (s, dof, dict(zip(names, err)))
