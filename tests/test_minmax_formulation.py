"""The unconstrained min-max loss: starting value and gradients."""

from __future__ import annotations

import numpy as np
import pytest

from chladni_topopt.formulations import MinMaxFormulation
from tests.conftest import make_analysis
from tests.test_levelset import _levelset_analysis, phi_design  # noqa: F401  (fixture)
from tests.test_sensitivity import _fd_vs_adjoint, _probe_elements


@pytest.mark.parametrize("combine", ["max", "product", "inverse"])
def test_starts_at_one_without_constraints(
    mesh, element, dofs, assembler, selection, design, combine
):
    formulation = MinMaxFormulation(combine=combine)
    analysis = make_analysis(mesh, element, dofs, assembler, selection, formulation=formulation)
    _, responses, _ = analysis.evaluate(design)
    assert responses.objective == pytest.approx(-1.0 if combine == "inverse" else 1.0)
    assert len(responses.constraints) == 0


@pytest.mark.parametrize("combine", ["max", "product", "inverse"])
def test_gradients_match_finite_differences(
    mesh, element, dofs, assembler, selection, design, combine
):
    analysis = make_analysis(
        mesh, element, dofs, assembler, selection, formulation=MinMaxFormulation(combine=combine)
    )
    analysis.evaluate(design)  # records the reference, then move off it
    moved = np.clip(design * 0.9 + 0.03, 0.0, 1.0)
    fd, adjoint, _ = _fd_vs_adjoint(analysis, moved, _probe_elements(mesh.n_elem, dofs, assembler))
    scale = max(np.abs(adjoint).max(), np.abs(fd).max())
    assert np.abs(fd - adjoint).max() / scale < 1e-4
