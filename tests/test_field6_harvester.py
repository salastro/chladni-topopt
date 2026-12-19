"""Piezo energy harvester: invariances and gradients of HarvesterFormulation."""

from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np
import pytest

from chladni_topopt.field6 import HarvesterFormulation
from chladni_topopt.levelset import build_levelset_problem
from examples.field6_apps import build


def _args(**kw):
    base = dict(app="harvester", quick=True, iterations=3, tol=1e-4, mode=None, holes=None,
                freq_tol=0.01, freq_hz=None, retune=None, guard_min=0.5, lever=0.2, ipr_min=0.7,
                perimeter_weight=0.2, live_edge=False, solver="auto", coarsen=4)
    base.update(kw)
    return argparse.Namespace(**base)


@pytest.fixture(scope="module")
def harvester():
    _, config, levelset = build(_args())  # 30 x 25
    return build_levelset_problem(config, levelset, verbose=False)


def _inner(problem):
    f = problem.analysis.formulation
    return getattr(f, "inner", f)


def test_unchanged_by_flipping_the_mode(harvester):
    analysis = harvester.analysis
    state = analysis.solve(harvester.x0)
    base = analysis.responses(state).values
    modes = [replace(state.modes[0], phi_full=-state.modes[0].phi_full)]
    again = analysis.formulation.responses(modes, state.design).values
    np.testing.assert_allclose(again, base, rtol=1e-9, atol=1e-12)


def test_coupling_scales_with_the_square_of_the_mode(harvester):
    """c = Q^2 / lambda uses the mass-normalised mode, so it is not scale-free;
    the adjoint's normalisation row is what makes its gradient right."""
    f = _inner(harvester)
    state = harvester.analysis.solve(harvester.x0)
    phi = state.modes[0].phi_full
    q1 = f.charge(phi)[0]
    q3 = f.charge(3.0 * phi)[0]
    assert q3 == pytest.approx(3.0 * q1, rel=1e-12)


def test_fundamental_strains_a_centre_patch_with_one_sign(harvester):
    """The clamped fundamental is a dome: its curvature has one sign at the centre."""
    f = _inner(harvester)
    state = harvester.analysis.solve(harvester.x0)
    assert f.charge(state.modes[0].phi_full)[2] == pytest.approx(1.0, abs=1e-6)


def test_coupling_does_not_depend_on_the_mesh():
    """Q is an integral over the patch, so a solid panel's coupling converges
    with the mesh (a perforated plate on a coarse mesh would not resolve its holes)."""
    import scipy.sparse.linalg as sla

    from chladni_topopt.assembly import Assembler
    from chladni_topopt.bc import ClampedEdges, DofSet
    from chladni_topopt.elements import MindlinQ4
    from chladni_topopt.mesh import StructuredQuadMesh
    from chladni_topopt.usm import PatchGroup

    values = []
    # Centroids must not sit on the patch edges, or the patch area changes.
    for nx, ny in ((48, 40), (96, 80)):
        mesh = StructuredQuadMesh(lx=2.4, ly=2.0, nx=nx, ny=ny)
        dofs = DofSet.from_mesh(mesh, ClampedEdges())
        asm = Assembler(mesh, MindlinQ4(thickness=0.2, poisson=0.33), dofs)
        ones = np.ones(mesh.n_elem)
        vals, vecs = sla.eigsh(asm.stiffness(70e9 * ones), 1, asm.mass(2700.0 * ones), sigma=0.0)
        phi = np.zeros(mesh.n_dof)
        phi[dofs.free] = vecs[:, 0]
        f = HarvesterFormulation(mesh=mesh, patch=PatchGroup("H", ((0.9, 0.75, 1.5, 1.25),), (1.0,)))
        values.append(f.charge(phi)[0] ** 2 / vals[0])
    assert values[0] == pytest.approx(values[1], rel=0.05)


def test_patch_gradient_in_phi_off_the_flat_point(harvester):
    """``du/dphi`` and ``dQ/dphi`` on a perturbed mode, where u < 1."""
    f = _inner(harvester)
    state = harvester.analysis.solve(harvester.x0)
    rng = np.random.default_rng(2)
    phi = state.modes[0].phi_full + 0.3 * np.abs(state.modes[0].phi_full).max() * rng.standard_normal(
        harvester.mesh.n_dof)
    Q, dQ, u, du = f.charge(phi)
    assert u < 0.999
    v = rng.standard_normal(len(phi))
    eps = 1e-6
    Qp, _, up, _ = f.charge(phi + eps * v)
    Qm, _, um, _ = f.charge(phi - eps * v)
    assert (Qp - Qm) / (2 * eps) == pytest.approx(dQ @ v, rel=1e-6)
    assert (up - um) / (2 * eps) == pytest.approx(du @ v, rel=1e-5, abs=1e-9)


@pytest.mark.parametrize("retune", [None, 0.9])
def test_gradients_match_finite_differences(retune):
    """Full chain, Phi -> mass-normalised mode -> c0/c, frequency band, patch sign."""
    _, config, levelset = build(_args())
    problem = build_levelset_problem(config, levelset, verbose=False)
    analysis = problem.analysis
    phi0 = problem.x0
    analysis.evaluate(phi0)  # records the references
    inner = _inner(problem)
    # Move off d = 0, where the log band's curvature is 1/floor^2.
    inner.lam_ref *= 0.97 if retune is None else retune**2
    _, responses, gradients = analysis.evaluate(phi0)
    frozen = set(problem.driver.optimizer.frozen.tolist())
    band = [n for n in np.flatnonzero(np.abs(phi0) < 1.2 * problem.mesh.dx) if n not in frozen]
    step = 1e-4
    scale = np.maximum(np.abs(gradients).max(axis=1), 1e-3)
    for n in np.random.default_rng(5).choice(band, 6, replace=False):
        pp, pm = phi0.copy(), phi0.copy()
        pp[n] += step
        pm[n] -= step
        fd = (analysis.responses(analysis.solve(pp)).values
              - analysis.responses(analysis.solve(pm)).values) / (2 * step)
        err = np.abs(fd - gradients[:, n]) / scale
        assert np.all(err <= 2e-4), dict(zip(responses.names, err))


def test_the_objective_gradient_is_not_trivial(harvester):
    """The coupling term must actually depend on the design."""
    _, responses, gradients = harvester.analysis.evaluate(harvester.x0)
    assert np.abs(gradients[0]).max() > 1e-6
    assert isinstance(_inner(harvester), HarvesterFormulation)
