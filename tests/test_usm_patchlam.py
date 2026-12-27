"""Piezo patches as laminated plate elements: section, assembly, gradients."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from chladni_topopt.assembly import Assembler
from chladni_topopt.bc import DofSet, FreeEdges
from chladni_topopt.elements import MindlinQ4
from chladni_topopt.levelset import build_levelset_problem
from chladni_topopt.mesh import StructuredQuadMesh
from chladni_topopt.usm import (
    LaminatedAssembler,
    PatchLaminate,
    StatorGeometry,
    laminated_assembler,
    patch_elements,
)
from examples.usm_stator import build, laminate, penalise
from tests.test_usm import _args

E, RHO, NU, H = 110e9, 8800.0, 0.3, 0.2
SQUARE = np.array([[0.0, 0.0], [0.02, 0.0], [0.02, 0.02], [0.0, 0.02]])


def test_a_layer_of_plate_material_is_a_thicker_plate():
    """Same material, bent about its neutral surface: the plate h + t thick."""
    element = MindlinQ4(thickness=H, poisson=NU)
    k, m = PatchLaminate(e=E, poisson=NU, rho=RHO, thickness=0.05).element_matrices(
        element, E, RHO, SQUARE)
    k1, m1 = MindlinQ4(thickness=H + 0.05, poisson=NU).unit_matrices(SQUARE)
    np.testing.assert_allclose(k, E * k1, rtol=1e-12, atol=1e-12 * np.abs(E * k1).max())
    np.testing.assert_allclose(m, RHO * m1, rtol=1e-12, atol=1e-12 * np.abs(RHO * m1).max())


@pytest.mark.parametrize("reference", ["neutral", "plate"])
def test_a_layer_of_zero_thickness_changes_nothing(reference):
    element = MindlinQ4(thickness=H, poisson=NU)
    k0, m0 = element.unit_matrices(SQUARE)
    k, m = PatchLaminate(thickness=0.0, reference=reference).element_matrices(
        element, E, RHO, SQUARE)
    np.testing.assert_allclose(k, E * k0, atol=1e-12 * np.abs(E * k0).max())
    np.testing.assert_allclose(m, RHO * m0, atol=1e-12 * np.abs(RHO * m0).max())


def test_the_neutral_surface_carries_no_net_stretch():
    """About z_r: sum_i Q_i int (z - z_r) dz = 0, and D there is the smaller."""
    lam = PatchLaminate()
    layers, z_ref = lam.layers(E, NU, RHO, H)
    q = [e / (1.0 - nu**2) for e, nu, *_ in layers]
    first = sum(qi * 0.5 * ((z1 - z_ref) ** 2 - (z0 - z_ref) ** 2)
                for qi, (*_, z0, z1) in zip(q, layers))
    assert abs(first) < 1e-9 * q[0] * H**2
    assert -0.5 * H < z_ref < 0.0  # pulled towards the piezo layer

    def bending(reference):
        ls, zr = PatchLaminate(reference=reference).layers(E, NU, RHO, H)
        return sum(e / (1.0 - nu**2) * ((z1 - zr) ** 3 - (z0 - zr) ** 3) / 3.0
                   for e, nu, _, z0, z1 in ls)

    d_plate = E / (1.0 - NU**2) * H**3 / 12.0
    # the two limits for PZT-5A a quarter of the plate thick: D x1.60 and x1.68
    assert 1.55 < bending("neutral") / d_plate < bending("plate") / d_plate < 1.75


def test_assembly_adds_the_laminate_on_the_patches_only():
    mesh = StructuredQuadMesh(lx=2.4, ly=2.0, nx=30, ny=25)
    dofs = DofSet.from_mesh(mesh, FreeEdges())
    element = MindlinQ4(thickness=H, poisson=NU)
    base = Assembler(mesh, element, dofs)
    patches = patch_elements(mesh, StatorGeometry())
    lam = laminated_assembler(base, patches, PatchLaminate(), E, RHO)
    assert isinstance(lam, LaminatedAssembler)
    x = np.random.default_rng(0).uniform(0.2, 1.0, mesh.n_elem)
    x[patches] = 1.0
    k0, k1 = base.stiffness(E * x), lam.stiffness(E * x)
    m0, m1 = base.mass(RHO * x), lam.mass(RHO * x)
    # one pattern for K and M, as the adjoint needs
    for a, b in ((k0, k1), (m0, m1), (k1, m1)):
        np.testing.assert_array_equal(a.indices, b.indices)
        np.testing.assert_array_equal(a.indptr, b.indptr)
    ed = mesh.element_dofs()[patches]
    rows, cols = np.repeat(ed, 12, axis=1).ravel(), np.tile(ed, (1, 12)).ravel()
    for add, a, b in ((lam.k_terms[0][0], k0, k1), (lam.m_terms[0][0], m0, m1)):
        direct = sp.csc_matrix((np.tile(add.ravel(), len(patches)), (rows, cols)), shape=a.shape)
        assert abs(b - a - direct).max() <= 1e-12 * abs(direct).max()


def test_a_fully_laminated_plate_of_plate_material_is_a_thicker_plate():
    mesh = StructuredQuadMesh(lx=2.4, ly=2.0, nx=12, ny=10)
    dofs = DofSet.from_mesh(mesh, FreeEdges())
    element = MindlinQ4(thickness=H, poisson=NU)
    every = np.arange(mesh.n_elem)
    lam = laminated_assembler(Assembler(mesh, element, dofs), every,
                              PatchLaminate(e=E, poisson=NU, rho=RHO, thickness=0.05), E, RHO)
    thick = Assembler(mesh, MindlinQ4(thickness=H + 0.05, poisson=NU), dofs)
    ones = np.ones(mesh.n_elem)
    for a, b in ((lam.stiffness(E * ones), thick.stiffness(E * ones)),
                 (lam.mass(RHO * ones), thick.mass(RHO * ones))):
        assert abs(a - b).max() <= 1e-12 * abs(b).max()


def _problem(loss, shear_lag=None):
    kw = dict(coarsen=4, patch_laminate="neutral", patch_t=0.05, shear_lag=shear_lag)
    if loss == "perf":
        # A frequency target away from the start keeps the band constraint off
        # d = 0, where central differences cannot resolve its curvature.
        kw.update(loss="perf", support_max=0.0025, split_target=0.0, freq_hz=150.0, freq_tol=0.02)
    _, config, levelset = build(_args(**kw))
    problem = penalise(build_levelset_problem(config, levelset, verbose=False), 3.0)
    return laminate(problem, "neutral", shear_lag=shear_lag)


@pytest.fixture(scope="module", params=[("perf", None), ("pattern", None),
                                        ("perf", 0.054), ("pattern", 0.054)])
def stator(request):
    return _problem(*request.param)


def test_patches_stay_solid_with_a_flat_projection(stator):
    """The laminate is a constant only if the patch elements never leave xbar = 1."""
    an = stator.analysis
    design = an.design_state(stator.x0)
    patches = an.assembler.elements
    np.testing.assert_array_equal(design.xbar[patches], 1.0)
    assert np.all(an.projection.gradient(design.xtilde[patches]) == 0.0)


def test_the_laminate_reaches_the_analysis_and_the_adjoint(stator):
    an = stator.analysis
    assert isinstance(an.assembler, LaminatedAssembler)
    assert an.sensitivity.assembler is an.assembler
    plain = Assembler(stator.mesh, an.assembler.element, stator.dofs)
    x = an.design_state(stator.x0).xbar
    k_plain = plain.stiffness(an.material.youngs(x))
    assert abs(an.assembler.stiffness(an.material.youngs(x)) - k_plain).max() > 0.1 * abs(k_plain).max()


def test_gradients_match_finite_differences(stator):
    """E ~ xbar^3 and the laminate: Phi -> modes -> responses against central differences."""
    analysis = stator.analysis
    phi0 = stator.x0
    analysis.evaluate(phi0)  # records the references
    _, responses, gradients = analysis.evaluate(phi0)
    frozen = set(stator.driver.optimizer.frozen.tolist())
    band = [n for n in np.flatnonzero(np.abs(phi0) < 1.2 * stator.mesh.dx) if n not in frozen]
    step = 1e-4
    scale = np.maximum(np.abs(gradients).max(axis=1), 1e-3)
    for n in np.random.default_rng(11).choice(band, 6, replace=False):
        pp, pm = phi0.copy(), phi0.copy()
        pp[n] += step
        pm[n] -= step
        fd = (analysis.responses(analysis.solve(pp)).values
              - analysis.responses(analysis.solve(pm)).values) / (2 * step)
        err = np.abs(fd - gradients[:, n]) / scale
        assert np.all(err <= 1e-4), dict(zip(responses.names, err))


def test_efficiency_scales_the_stiffness_not_the_mass():
    element = MindlinQ4(thickness=H, poisson=NU)
    k1, m1 = PatchLaminate().element_matrices(element, E, RHO, SQUARE)
    kh, mh = PatchLaminate(efficiency=0.5).element_matrices(element, E, RHO, SQUARE)
    k0, m0 = PatchLaminate(efficiency=0.0).element_matrices(element, E, RHO, SQUARE)
    # the translational mass is the layer's whatever its stiffness; the rotary
    # inertia, taken about the neutral surface, moves with that surface
    w = np.zeros(12, bool)
    w[0::3] = True
    ww = np.outer(w, w)
    np.testing.assert_allclose(mh[ww], m1[ww], rtol=1e-12, atol=1e-12 * np.abs(m1).max())
    # no stiffness from the layer: the plate's own, the layer's mass still there
    np.testing.assert_allclose(k0, E * element.unit_matrices(SQUARE)[0],
                               atol=1e-12 * np.abs(k1).max())
    assert np.trace(k0) < np.trace(kh) < np.trace(k1)


@pytest.mark.parametrize("reference", ["neutral", "plate"])
def test_full_efficiency_is_the_uniform_laminate(reference):
    """eta = 1: the directional terms rebuild the laminate (neutral: D - B A^-1 B)."""
    element = MindlinQ4(thickness=H, poisson=NU)
    lam = PatchLaminate(reference=reference)
    k, _ = lam.element_matrices(element, E, RHO, SQUARE)
    terms = lam.directional_terms(element, SQUARE)
    d11, d22, d12, d66, g_s = lam.increments(1.0, 1.0, E, NU, H)
    total = (d11 * terms["11"] + d22 * terms["22"] + d12 * terms["12"] + d66 * terms["66"]
             + g_s * terms["shear"])
    # the uniform model bends both directions about one neutral surface, the
    # directional one each about its own: equal for "plate", within 1e-3 else
    tol = 1e-10 if reference == "plate" else 1e-3
    np.testing.assert_allclose(total, k - E * element.unit_matrices(SQUARE)[0],
                               atol=tol * np.abs(k).max())


def test_reduced_stiffness_matches_the_neutral_surface_in_one_direction():
    """With nu equal in both layers, D_11 - B_11^2 / A_11 is the D about the neutral surface."""
    lam = PatchLaminate(poisson=NU, reference="neutral")
    d11, *_ = lam.increments(1.0, 1.0, E, NU, H)
    layers, z_ref = lam.layers(E, NU, RHO, H)
    d = sum(e / (1.0 - NU**2) * ((z1 - z_ref) ** 3 - (z0 - z_ref) ** 3) / 3.0
            for e, _, _, z0, z1 in layers)
    assert abs((E / (1.0 - NU**2) * H**3 / 12.0 + d11) / d - 1.0) < 1e-12


def test_shear_lag_efficiencies_average_to_the_closed_form():
    mesh = StructuredQuadMesh(lx=2.4, ly=2.0, nx=120, ny=100)
    geom = StatorGeometry()
    lag = 0.054
    ex, ey = PatchLaminate(shear_lag=lag).efficiencies(mesh, geom)
    on = StatorGeometry().patch_groups()[0].weights(mesh) != 0  # patch A, 0.6 x 0.2
    for eta, length in ((ex, 0.6), (ey, 0.2)):
        u = length / (2.0 * lag)
        assert abs(eta[on].mean() - (1.0 - np.tanh(u) / u)) < 1e-9
    assert np.all((ex[on] > 0) & (ex[on] < 1) & (ey[on] > 0) & (ey[on] < 1))
    off = patch_elements(mesh, geom)
    assert np.count_nonzero(ex) == len(off)


def test_full_charge_efficiency_is_the_trace():
    mesh = StructuredQuadMesh(lx=2.4, ly=2.0, nx=30, ny=25)
    from chladni_topopt.usm import StatorFormulation
    plain = StatorFormulation(mesh=mesh, geometry=StatorGeometry())
    ones = np.ones(mesh.n_elem)
    weighted = StatorFormulation(mesh=mesh, geometry=StatorGeometry(), charge_efficiency=(ones, ones))
    phi = np.random.default_rng(2).normal(size=mesh.n_dof)
    np.testing.assert_allclose(weighted._trace @ phi, plain._trace @ phi, rtol=1e-12, atol=1e-12)
