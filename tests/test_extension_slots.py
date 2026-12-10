from __future__ import annotations

import numpy as np

from chladni_topopt.bc import CornerClamps, DofSet
from chladni_topopt.levelset.initial import extension_slots
from chladni_topopt.mesh import StructuredQuadMesh
from chladni_topopt.selection import build_selection_vectors
from examples.shapes import liang_t_stroke


def _slots(start, half_width):
    mesh = StructuredQuadMesh(lx=2.4, ly=2.0, nx=120, ny=100)
    dofs = DofSet.from_mesh(mesh, CornerClamps(0.1))
    sel = build_selection_vectors(mesh, dofs, (), 0.02, 0.04, 0.16, open_curves=liang_t_stroke(), side_mode="parity")
    return mesh.node_coords()[extension_slots(mesh, sel, start, half_width)]


def test_slots_lie_on_the_four_continuations_only():
    pts = _slots(0.0, 0.03)
    assert len(pts)
    h = 0.03 + 1e-9
    on_bar_ext = (np.abs(pts[:, 1] - 1.45) <= h) & ((pts[:, 0] < 0.45 + h) | (pts[:, 0] > 1.95 - h))
    on_stem_ext = (np.abs(pts[:, 0] - 1.1) <= h) & ((pts[:, 1] < 0.35 + h) | (pts[:, 1] > 1.45 - h))
    assert (on_bar_ext | on_stem_ext).all()
    assert on_bar_ext.any() and on_stem_ext.any()


def test_start_moves_the_slot_away_from_the_curve_end():
    near = _slots(0.0, 0.03)
    far = _slots(0.2, 0.03)
    assert len(far) < len(near)
    d = np.linalg.norm(far - np.array([1.1, 0.35]), axis=1)
    assert d.min() >= 0.2 - 0.03 - 1e-9
