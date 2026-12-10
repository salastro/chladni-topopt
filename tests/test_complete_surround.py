from __future__ import annotations

from chladni_topopt.bc import CornerClamps, DofSet
from chladni_topopt.mesh import StructuredQuadMesh
from chladni_topopt.selection import build_selection_vectors
from examples.shapes import liang_t_stroke


def test_complete_surround_is_a_superset_and_leaves_the_shape_zone_alone():
    mesh = StructuredQuadMesh(lx=2.4, ly=2.0, nx=60, ny=50)
    dofs = DofSet.from_mesh(mesh, CornerClamps(0.1))
    t = liang_t_stroke()
    args = (mesh, dofs, (), 0.04, 0.04, 0.16)
    a = build_selection_vectors(*args, open_curves=t, side_mode="parity")
    b = build_selection_vectors(*args, open_curves=t, side_mode="parity", complete_surround=True)
    assert (b.shape == a.shape).all()
    assert b.surround.sum() > a.surround.sum()
    assert (b.surround[a.surround > 0] > 0).mean() > 0.8


def test_closed_target_is_unaffected():
    from examples.shapes import letter_d

    mesh = StructuredQuadMesh(lx=2.0, ly=2.4, nx=50, ny=60)
    dofs = DofSet.from_mesh(mesh, CornerClamps(0.1))
    d = letter_d(cx=1.0, cy=1.2, width=1.0, height=1.2)
    a = build_selection_vectors(mesh, dofs, d, 0.04, 0.04, 0.16)
    b = build_selection_vectors(mesh, dofs, d, 0.04, 0.04, 0.16, complete_surround=True)
    assert (a.surround == b.surround).all()


def test_continuations_stop_at_the_plate_edge_not_the_void_margin():
    import numpy as np

    margin, zone = 0.3, 0.04 + 0.04 + 0.16
    mesh = StructuredQuadMesh(lx=2.4 + 2 * margin, ly=2.0 + 2 * margin, nx=75, ny=65)
    dofs = DofSet.from_mesh(mesh, CornerClamps(0.1))
    t = [c + margin for c in liang_t_stroke()]
    lo, hi = np.array([margin, margin]), np.array([2.4 + margin, 2.0 + margin])
    args = (mesh, dofs, (), 0.04, 0.04, 0.16)

    def outside_plate(selection):
        nodes = selection.surround[mesh.node_dofs(0)] > 0
        pts = mesh.node_coords()[nodes]
        return np.linalg.norm(np.maximum(np.maximum(lo - pts, pts - hi), 0.0), axis=1)

    box = build_selection_vectors(*args, open_curves=t, side_mode="parity", complete_surround=True)
    plate = build_selection_vectors(
        *args, open_curves=t, side_mode="parity", complete_surround=True, bounds=(lo, hi)
    )
    assert outside_plate(box).max() > zone + 0.01
    assert outside_plate(plate).max() <= zone + 0.01
