from __future__ import annotations

import numpy as np

from chladni_topopt.selection import region_parity_sign
from examples.shapes import letter_d, liang_t_stroke, liang_u_stroke

LO, HI = np.array([0.0, 0.0]), np.array([2.4, 2.0])


def _sign(x, y, curves):
    return region_parity_sign(np.array([[x, y]]), (), curves, LO, HI)[0]


def test_t_regions_alternate_across_every_line_and_around_the_crossing():
    t = liang_t_stroke()
    ul, ur = _sign(0.8, 1.6, t), _sign(1.4, 1.6, t)
    ll, lr = _sign(0.8, 1.2, t), _sign(1.4, 1.2, t)
    assert ul == -ll and ur == -lr
    assert ll == -lr
    assert ul == -ur
    assert ul == lr and ur == ll


def test_signs_are_plus_or_minus_one():
    pts = np.random.default_rng(0).uniform([0, 0], [2.4, 2.0], (200, 2))
    s = region_parity_sign(pts, (), liang_t_stroke(), LO, HI)
    assert set(np.unique(s)) <= {-1.0, 1.0}


def test_u_inside_and_outside_differ_along_the_whole_arm():
    u = liang_u_stroke()
    for y in (0.9, 1.5, 1.9):
        assert _sign(1.0, y, u) == -_sign(0.45, y, u)


def test_closed_loop_keeps_inside_outside():
    d = letter_d(cx=1.0, cy=1.2, width=1.0, height=1.2)
    inside = region_parity_sign(np.array([[1.0, 1.2]]), d, (), LO, HI)[0]
    outside = region_parity_sign(np.array([[0.2, 0.2]]), d, (), LO, HI)[0]
    assert inside == -1.0 and outside == 1.0
