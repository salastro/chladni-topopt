"""Stator reviewer metrics without solves: feature width, drive and damping factors."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools" / "field6"))
um = pytest.importorskip("usm_metrics")


def _plate(cut=()):
    m = np.ones((120, 100), bool)
    for sl in cut:
        m[sl] = False
    return m


def _bar(width):
    """Two holes leaving a horizontal bar ``width`` elements wide along y = 1."""
    lo = 50 - (width + 1) // 2
    return _plate([(slice(30, 90), slice(20, lo)), (slice(30, 90), slice(lo + width, 80))])


@pytest.mark.parametrize("width", [1, 2, 3, 5])
def test_bar_width_is_exact(width):
    fw = um.feature_width(_bar(width).ravel())
    assert fw["min_width_elements"] == pytest.approx(width)
    assert fw["at_xy_m"][1] == pytest.approx(1.0, abs=0.04)


def test_plain_plate_measures_its_width_not_its_corners():
    assert um.feature_width(_plate().ravel())["min_width_elements"] == pytest.approx(100.0)


def test_corner_contact_is_a_hinge():
    m = _plate([(slice(30, 60), slice(20, 50)), (slice(60, 90), slice(50, 80))])
    assert um.feature_width(m.ravel())["min_width_elements"] <= 0.5


def test_drag_line_run():
    r = um.drag_line_run(_bar(2).ravel())
    assert r["min_run_elements"] == 2
    assert r["min_run_x_ranges_m"] == [[0.6, 1.8]]
    assert um.drag_line_run(_plate().ravel())["bounded_columns"] == 0


def test_one_frequency():
    assert um.one_frequency(160.0, 160.0, 1000)["product"] == pytest.approx(1.0)
    # split small against the bandwidth: drive in the middle, each mode loses a little
    zeta, d = 0.005, 0.0005
    r = um.one_frequency(160.0 * (1 - d), 160.0 * (1 + d), 100)
    assert r["product"] == pytest.approx(zeta ** 2 / (zeta ** 2 + d ** 2), rel=1e-3)
    # split large against the bandwidth: drive next to one resonance
    r = um.one_frequency(160.0, 161.0, 1000)
    assert max(r["F_A"], r["F_B"]) == pytest.approx(1.0, abs=0.01)


def _res(PA, PB, sA, sB, fA=160.0, fB=160.0):
    return {"A": {"P": PA, "pzt_share": sA, "freq_hz": fA},
            "B": {"P": PB, "pzt_share": sB, "freq_hz": fB}, "score": PA * PB}


def test_advantage():
    a, b = _res(2.0, 3.0, 0.1, 0.1), _res(1.0, 1.0, 0.0, 0.0)
    adv = um.advantage(a, b, 160.0)
    assert adv["damping"]["1"] == pytest.approx(6.0)
    assert adv["damping"]["10"] == pytest.approx(6.0 / 1.9 ** 2)
    assert adv["one_frequency"]["1000"] == pytest.approx(6.0)
    # P_s ~ f_s^-2: a design twice the frequency of the reference gains 16 in area
    assert um.at_fref(_res(1.0, 1.0, 0, 0, 320.0, 320.0), 160.0) == pytest.approx(16.0)


def test_slit_counts():
    p = [0.2420, 0.3276, 0.2078, 0.0343, 0.2919, 0.0563, 0.0134, 0.4320, 0.004, 0.02]
    assert um.slit_counts(p).tolist() == [12, 16, 10, 2, 15, 3, 1, 22, 0, 1]


@pytest.fixture(scope="module")
def frozen():
    um.t.base._init()
    return um.t.base._ctx["keep"].reshape(120, 100)


def _skin():
    """Holes clear of the pads and patches, leaving a 1-element skin along the long
    edges and a 2-element bar along y = 1 near the short edges; mirror symmetric."""
    return _plate([(slice(10, 30), slice(1, 10)), (slice(90, 110), slice(1, 10)),
                   (slice(10, 30), slice(90, 99)), (slice(90, 110), slice(90, 99)),
                   (slice(2, 20), slice(30, 49)), (slice(2, 20), slice(51, 70)),
                   (slice(100, 118), slice(30, 49)), (slice(100, 118), slice(51, 70))])


def test_cleanup_open_removes_thin_features(frozen):
    m0 = _skin()
    m, _ = um.clean_open(m0.ravel())
    assert um.feature_width(m.ravel())["min_width_elements"] >= 3.0
    assert np.array_equal(m, m[::-1]) and np.array_equal(m, m[:, ::-1])
    assert not (m & ~(m0 | frozen)).any()          # removes, never adds (beyond the frozen regions)
    assert m[frozen].all()


def test_cleanup_thicken_grows_thin_features(frozen):
    m0 = _skin()
    m, pieces = um.clean_thicken(m0.ravel())
    assert pieces == 1
    assert um.feature_width(m.ravel())["min_width_elements"] >= 3.0
    assert np.array_equal(m, m[::-1]) and np.array_equal(m, m[:, ::-1])
    assert m[m0].all()                              # adds, never removes
    assert um.drag_line_run(m.ravel())["min_run_elements"] == 4   # the 2-element bar, symmetric about y = 1
