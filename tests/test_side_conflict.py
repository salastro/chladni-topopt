from __future__ import annotations

import numpy as np

from chladni_topopt.selection import side_conflict
from examples.shapes import letter_d, liang_t_stroke, liang_u_stroke


def _grid():
    x, y = np.meshgrid(np.linspace(0, 2.4, 121), np.linspace(0, 2.0, 101))
    return np.column_stack([x.ravel(), y.ravel()])


def test_reach_zero_flags_nothing():
    assert not side_conflict(_grid(), open_curves=liang_t_stroke(), reach=0.0).any()


def test_t_has_conflicts_near_the_junction_only():
    pts = _grid()
    flag = side_conflict(pts, open_curves=liang_t_stroke(), reach=0.2)
    assert flag.any()
    junction = np.array([1.1, 1.45])
    assert np.linalg.norm(pts[flag] - junction, axis=1).max() <= 0.4 + 1e-9


def test_single_curve_and_single_loop_never_conflict():
    pts = _grid()
    assert not side_conflict(pts, open_curves=liang_u_stroke(), reach=0.5).any()
    assert not side_conflict(pts, loops=letter_d(cx=1.0, cy=1.2, width=1.0, height=1.2), reach=0.5).any()


def _plate():
    from chladni_topopt.bc import CornerClamps, DofSet
    from chladni_topopt.mesh import StructuredQuadMesh

    mesh = StructuredQuadMesh(lx=2.4, ly=2.0, nx=60, ny=50)
    return mesh, DofSet.from_mesh(mesh, CornerClamps(0.1))


def test_side_reach_with_parity_signs_is_refused():
    import pytest

    from chladni_topopt.selection import build_selection_vectors

    mesh, dofs = _plate()
    with pytest.raises(ValueError, match="nearest"):
        build_selection_vectors(
            mesh, dofs, (), 0.04, 0.04, 0.16,
            open_curves=liang_t_stroke(), side_mode="parity", side_reach=0.1,
        )


def test_side_reach_that_empties_the_surround_is_refused():
    import pytest

    from chladni_topopt.selection import build_selection_vectors

    mesh, dofs = _plate()
    line = np.array([[0.0, 1.0], [2.4, 1.0]])
    with pytest.raises(ValueError, match="every surround node"):
        build_selection_vectors(
            mesh, dofs, (), 0.04, 0.04, 0.16,
            open_curves=[line, line[::-1]], side_reach=10.0,
        )
