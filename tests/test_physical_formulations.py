"""The physical pattern losses: energy bookkeeping, invariances, ideal cases, gradients."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from chladni_topopt.physical_formulations import (
    CorrelationFormulation,
    EnergyKLFormulation,
    TiltDistanceFormulation,
    correlation,
    tilt_distance,
)
from chladni_topopt.plate_measures import PlateMeasures
from tests.conftest import make_analysis
from tests.test_levelset import _levelset_analysis, phi_design  # noqa: F401  (fixture)
from tests.test_sensitivity import _fd_vs_adjoint, _probe_elements

#: The test mesh has 0.1 m elements; reach as far as the surround does.
RADIUS = 0.6

FORMULATIONS = {
    "correlation": lambda: CorrelationFormulation(radius=RADIUS),
    "tilt": lambda: TiltDistanceFormulation(radius=RADIUS),
    "tilt_theta": lambda: TiltDistanceFormulation(radius=RADIUS, source="theta"),
    "kl": lambda: EnergyKLFormulation(radius=RADIUS),
    "correlation_vol": lambda: CorrelationFormulation(radius=RADIUS, vstar=0.55),
}


def _solved(mesh, element, dofs, assembler, selection, design, formulation):
    analysis = make_analysis(mesh, element, dofs, assembler, selection, formulation=formulation)
    return analysis, analysis.solve(design)


def test_kinetic_energy_shares_sum_to_one(mesh, element, dofs, assembler, selection, design):
    analysis, state = _solved(
        mesh, element, dofs, assembler, selection, design, CorrelationFormulation()
    )
    meas = PlateMeasures(assembler, analysis.material)
    rho = meas.density(state.design.xbar)
    for k in range(state.solution.full.shape[1]):
        phi = state.solution.full[:, k]
        assert (rho * meas.unit_energy(phi)).sum() == pytest.approx(1.0, abs=1e-10)


@pytest.mark.parametrize("name", sorted(FORMULATIONS))
def test_unchanged_by_scaling_or_flipping_the_mode(
    mesh, element, dofs, assembler, selection, design, name
):
    formulation = FORMULATIONS[name]()
    _, state = _solved(mesh, element, dofs, assembler, selection, design, formulation)
    base = formulation.responses(state.modes, state.design).values
    for factor in (3.0, -1.0, -0.25):
        modes = [replace(m, phi_full=factor * m.phi_full) for m in state.modes]
        assert np.allclose(formulation.responses(modes, state.design).values, base, rtol=1e-7)


def _field(mesh, w):
    phi = np.zeros(mesh.n_dof)
    phi[mesh.node_dofs(0)] = w
    return phi


def test_a_line_on_the_target_is_fully_explained(mesh, element, dofs, assembler, selection, design):
    analysis, state = _solved(
        mesh, element, dofs, assembler, selection, design, CorrelationFormulation()
    )
    meas = PlateMeasures(assembler, analysis.material)
    zone = meas.zone(selection, RADIUS)
    m = meas.nodal_mass(state.design.xbar)
    d = selection.signed_distance
    assert correlation(d, m, d, zone.nodes)[0] == pytest.approx(1.0)
    # Both sides moving the same way: a valley, not a nodal line.
    assert correlation(np.abs(d), m, d, zone.nodes)[0] < 0.2


def test_tilt_distance_recovers_the_offset_of_the_line(
    mesh, element, dofs, assembler, selection, design
):
    """``w = d - delta`` has its nodal line ``delta`` off the target."""
    analysis, state = _solved(
        mesh, element, dofs, assembler, selection, design, TiltDistanceFormulation()
    )
    meas = PlateMeasures(assembler, analysis.material)
    zone = meas.zone(selection, RADIUS)
    rho = meas.density(state.design.xbar)
    d = selection.signed_distance
    for offset in (0.03, 0.08):
        delta, _, _ = tilt_distance(meas, _field(mesh, d - offset), rho, zone)
        assert delta == pytest.approx(offset, rel=0.15)
    # An antinode on the target (no slope across it) is far from any line.
    delta, _, _ = tilt_distance(meas, _field(mesh, 1.0 + 0.0 * d), rho, zone)
    assert delta > 1e3


@pytest.mark.parametrize("name", sorted(FORMULATIONS))
def test_gradients_match_finite_differences(
    mesh, element, dofs, assembler, selection, design, name
):
    analysis = make_analysis(
        mesh, element, dofs, assembler, selection, formulation=FORMULATIONS[name]()
    )
    probes = _probe_elements(mesh.n_elem, dofs, assembler)
    fd, adjoint, names = _fd_vs_adjoint(analysis, design, probes)
    for row, rname in enumerate(names):
        scale = max(np.abs(adjoint[row]).max(), np.abs(fd[row]).max())
        assert np.abs(fd[row] - adjoint[row]).max() / scale < 1e-4, rname


@pytest.mark.parametrize("name", ["correlation", "tilt", "kl"])
def test_level_set_gradients_match_finite_differences(
    mesh, element, dofs, assembler, selection, phi_design, name
):
    analysis = _levelset_analysis(
        mesh, element, dofs, assembler, selection, formulation=FORMULATIONS[name]()
    )
    _, responses, gradients = analysis.evaluate(phi_design)
    clamped = set(np.unique(dofs.fixed // mesh.ndof_per_node))
    band = [n for n in np.flatnonzero(np.abs(phi_design) < 1.2 * mesh.dx) if n not in clamped]
    step = 1e-7
    for n in np.random.default_rng(5).choice(band, 8, replace=False):
        pp, pm = phi_design.copy(), phi_design.copy()
        pp[n] += step
        pm[n] -= step
        fd = (
            analysis.responses(analysis.solve(pp)).values
            - analysis.responses(analysis.solve(pm)).values
        ) / (2 * step)
        scale = np.abs(gradients).max(axis=1)
        assert np.all(np.abs(fd - gradients[:, n]) <= 1e-4 * scale), (n, fd, gradients[:, n])
