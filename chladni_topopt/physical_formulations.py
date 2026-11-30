"""Pattern losses built from physical and statistical measures, without a sign constraint.

Sand collects where the plate does not move, and a nodal line is where the
plate's two sides move in opposite directions.  Each formulation below asks
for that with one objective, and shares a single constraint that keeps the
mode near the target:

* **Energy density near the target** (the only constraint)::

      g = gamma - (E_Z / M_Z) / (E / M) <= 0

  ``E_Z / E`` is the share of the mode's kinetic energy in the elements
  within ``radius`` of the target, ``M_Z / M`` their share of the plate's
  mass.  The ratio is the kinetic energy per unit mass there, relative to
  the plate's average.  A mode that escapes to another part of the plate
  drives it to zero.  Holes carry neither mass nor energy, so they drop out.

The three objectives (``w`` the transverse displacement, ``d`` the signed
distance to the target, ``m`` the lumped nodal mass):

1. :class:`CorrelationFormulation` -- ``1 - rho^2`` with
   ``rho = sum c d w / sqrt(sum c d^2 sum c w^2)`` over the nodes within
   ``radius``, ``c`` the nodal mass scaled so both sides of the target weigh
   the same.  Near a nodal line a mode is linear in the distance to it,
   ``w ~ beta d``, so ``rho^2`` is the share of the zone's translational
   kinetic energy explained by a nodal line lying on the target.  The sign
   lives in the statistic: both sides moving the same way gives ``rho ~ 0``.
2. :class:`TiltDistanceFormulation` -- the rms distance from the target to
   the nodal line, ``delta = sqrt(sum m_e (w_e - s_e d_e)^2 / sum m_e s_e^2)``
   over the band elements, with ``s_e`` the slope across the target.  For a
   line at distance ``delta`` from the target, ``w ~ s (d - delta)``.  An antinode or a
   valley has no slope and scores badly; no sign is needed.
3. :class:`EnergyKLFormulation` -- ``KL(p || q)`` between the zone's
   kinetic-energy distribution ``p_i ~ m_i w_i^2`` and that of an ideal line
   on the target, ``q_i ~ m_i (d_i^2 + delta0^2)``.  KL ignores sign; it
   relies on a still curve without a sign change being non-generic.

All objectives and the constraint are unchanged if the mode is scaled or its
sign flipped.  The formulations need the element masses, so they must be
bound to an assembler and material (``ChladniAnalysis`` does this).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .formulations import _volume_response
from .plate_measures import PlateMeasures, Zone
from .state import DesignState, Responses, TargetMode


# -- measures with their partials -------------------------------------------


def energy_density_ratio(meas: PlateMeasures, phi, rho, zone: Zone):
    """``(E_Z/M_Z)/(E/M)``, its ``dphi`` and its explicit ``drho``."""
    q = meas.unit_energy(phi)
    e = rho * q
    in_z = np.zeros(len(rho))
    in_z[zone.elements] = 1.0
    E, EZ = e.sum(), e @ in_z
    M, MZ = rho.sum(), rho @ in_z
    value = EZ / E * M / MZ
    d_e = M / MZ * (in_z / E - EZ / E**2)
    dphi = meas.energy_backward_phi(phi, rho, d_e)
    d_rho = d_e * q + EZ / E * (1.0 / MZ - M / MZ**2 * in_z)
    return value, dphi, d_rho


def correlation(w, m, d, nodes):
    """Side-balanced ``rho^2``, ``d rho^2 / dw`` and ``d rho^2 / dm`` (node arrays).

    The weights are the nodal masses, rescaled so that each side of the
    target carries the same ``sum m d^2``.  Without that, the outside of a
    curved target outweighs its inside and a valley (``w = |d|``, both sides
    moving together) still correlates with ``d``; balanced, it scores 0,
    and the ideal line ``w = beta d`` scores 1.
    """
    r2 = 0.0
    sides = []
    for mask in (d[nodes] >= 0.0, d[nodes] < 0.0):
        idx = nodes[mask]
        wz, mz, dz = w[idx], m[idx], d[idx]
        D = mz @ dz**2
        sides.append((idx, wz, mz, dz, 0.5 / D, mz @ (dz * wz), mz @ wz**2))
    S = sum(a * Ss for *_, a, Ss, _ in sides)
    W = sum(a * Ws for *_, a, _, Ws in sides)
    r2 = S**2 / W
    d_w, d_m = np.zeros_like(w), np.zeros_like(m)
    for idx, wz, mz, dz, a, Ss, Ws in sides:
        d_w[idx] = 2.0 * S * a * mz * dz / W - r2 * 2.0 * a * mz * wz / W
        dS = a * dz * wz - 2.0 * a**2 * Ss * dz**2
        dW = a * wz**2 - 2.0 * a**2 * Ws * dz**2
        d_m[idx] = 2.0 * S / W * dS - r2 / W * dW
    return r2, d_w, d_m


def tilt_distance(meas: PlateMeasures, phi, rho, zone: Zone, source: str = "w"):
    """rms distance from the target to the nodal line (m), ``dphi`` and ``drho``.

    In each band element the mode is ``w ~ s (d - delta)``: slope ``s``
    across the target, line ``delta`` off it.  So ``w - s d = -s delta``,
    and ``delta_rms^2 = sum m (w - s d)^2 / sum m s^2``.
    """
    els = zone.band_elements
    wc, sc, cw, cs = meas.centre_values(phi, els, zone.normals, source)
    dc = zone.distance[meas.conn[els]] @ meas.at_centre
    wc = wc - sc * dc
    cw = cw - dc[:, None] * cs
    me = rho[els]
    N, Dn = me @ wc**2, me @ sc**2
    delta = np.sqrt(N / Dn)
    half = 0.5 / delta
    contrib = half * (
        (2.0 * me * wc / Dn)[:, None] * cw - (2.0 * N * me * sc / Dn**2)[:, None] * cs
    )
    dphi = meas.scatter(els, contrib, len(phi))
    d_rho = np.zeros(len(rho))
    d_rho[els] = half * (wc**2 / Dn - N * sc**2 / Dn**2)
    return delta, dphi, d_rho


def kl_divergence(w, m, d, nodes, delta0: float, eps: float = 1e-12):
    """``KL(p || q)``, ``dKL/dw`` and ``dKL/dm`` (node arrays)."""
    wz, mz, dz = w[nodes], m[nodes], d[nodes]
    u = wz**2 + eps**2
    t = dz**2 + delta0**2
    W, Q = mz @ u, mz @ t
    f = np.log(u) - np.log(t)
    A = mz @ (u * f)
    kl = A / W - np.log(W) + np.log(Q)
    d_w, d_m = np.zeros_like(w), np.zeros_like(m)
    d_w[nodes] = mz * (f - A / W) / W * 2.0 * wz
    d_m[nodes] = u * (f - A / W - 1.0) / W + t / Q
    return kl, d_w, d_m


# -- formulations ----------------------------------------------------------


@dataclass
class _PhysicalPattern:
    #: Least kinetic energy per unit mass near the target, relative to the
    #: plate's average.
    gamma: float = 0.2
    #: Half-width of the zone round the target, metres.
    radius: float = 0.22
    vstar: float | None = None
    measures: PlateMeasures | None = field(default=None, init=False, repr=False)

    def bind(self, assembler, material):
        self.measures = PlateMeasures(assembler, material)
        return self

    @property
    def constraint_names(self) -> tuple[str, ...]:
        names = ("energy_density",)
        return names if self.vstar is None else names + ("volume",)

    def _objective(self, phi, w, m, rho, zone):
        """``(value, dphi, d_mass, d_rho)``; either of the last two may be None."""
        raise NotImplementedError

    def responses(self, modes: Sequence[TargetMode], design: DesignState) -> Responses:
        meas = self.measures
        if meas is None:
            raise RuntimeError(f"{type(self).__name__} needs bind(assembler, material) first")
        n_dof = len(modes[0].phi_full)
        n_resp = 1 + len(self.constraint_names)
        values = np.zeros(n_resp)
        dphi = np.zeros((n_resp, len(modes), n_dof))
        dlam = np.zeros((n_resp, len(modes)))
        dxbar = np.zeros((n_resp, len(design.xbar)))
        xbar = design.xbar
        rho = meas.density(xbar)
        drho_dx = meas.material.d_density(xbar)
        m = meas.nodal_mass(xbar)
        diag_sum: dict[str, float] = {}

        for s, mode in enumerate(modes):
            sel, weight, phi = mode.selection, mode.weight, mode.phi_full
            zone = meas.zone(sel, self.radius)
            w = phi[meas.w_dofs]

            value, g_phi, g_m, g_rho = self._objective(phi, w, m, rho, zone)
            values[0] += weight * value
            dphi[0, s] = weight * g_phi
            if g_m is not None:
                dxbar[0] += weight * meas.nodal_mass_backward(xbar, g_m)
            if g_rho is not None:
                dxbar[0] += weight * drho_dx * g_rho

            ratio, r_phi, r_rho = energy_density_ratio(meas, phi, rho, zone)
            values[1] += weight * (self.gamma - ratio)
            dphi[1, s] = -weight * r_phi
            dxbar[1] -= weight * drho_dx * r_rho

            for key, val in diagnose(meas, sel, zone, phi, w, m, rho).items():
                diag_sum[key] = diag_sum.get(key, 0.0) + weight * val

        if self.vstar is not None:
            values[-1], dxbar[-1] = _volume_response(design, self.vstar)
        diag_sum["obj"] = float(values[0])
        diag_sum["volume_fraction"] = design.volume_fraction
        return Responses(
            names=("objective",) + self.constraint_names,
            values=values,
            dphi=dphi,
            dlam=dlam,
            dxbar=dxbar,
            diagnostics=diag_sum,
        )


@dataclass
class CorrelationFormulation(_PhysicalPattern):
    """Route 1: ``min 1 - rho^2``, the zone's kinetic energy a line on the
    target leaves unexplained."""

    def _objective(self, phi, w, m, rho, zone):
        r2, d_w, d_m = correlation(w, m, zone.distance, zone.nodes)
        g = np.zeros_like(phi)
        g[self.measures.w_dofs] = -d_w
        return 1.0 - r2, g, -d_m, None


@dataclass
class TiltDistanceFormulation(_PhysicalPattern):
    """Route 2: ``min delta / b``, the rms distance from the target to the
    nodal line in band half-widths (below 1: the line lies in the band)."""

    source: str = "w"

    def _objective(self, phi, w, m, rho, zone):
        delta, g_phi, g_rho = tilt_distance(self.measures, phi, rho, zone, self.source)
        b = zone.band_width
        return delta / b, g_phi / b, None, g_rho / b


@dataclass
class EnergyKLFormulation(_PhysicalPattern):
    """Route 3: ``min KL(p || q)`` between the zone's energy distribution and
    that of an ideal line on the target."""

    #: Floor on the ideal distribution's distance, metres; ``None`` means
    #: half an element.
    delta0: float | None = None

    def _objective(self, phi, w, m, rho, zone):
        delta0 = self.delta0 if self.delta0 is not None else 0.5 * self.measures.mesh.dx
        kl, d_w, d_m = kl_divergence(w, m, zone.distance, zone.nodes, delta0)
        g = np.zeros_like(phi)
        g[self.measures.w_dofs] = d_w
        return kl, g, d_m, None


# -- shared diagnostics ----------------------------------------------------


def diagnose(meas: PlateMeasures, sel, zone: Zone, phi, w, m, rho) -> dict[str, float]:
    """Every measure, whichever one is optimised, so runs can be compared."""
    d = zone.distance
    r2, _, _ = correlation(w, m, d, zone.nodes)
    delta, _, _ = tilt_distance(meas, phi, rho, zone)
    kl, _, _ = kl_divergence(w, m, d, zone.nodes, 0.5 * meas.mesh.dx)
    ratio, _, _ = energy_density_ratio(meas, phi, rho, zone)
    band = np.flatnonzero(sel.shape[meas.w_dofs])
    sur = np.flatnonzero(sel.surround[meas.w_dofs])
    side = np.sign(d[sur])
    level_drop = 10.0 * np.log10(np.mean(w[sur] ** 2) / np.mean(w[band] ** 2))
    momentum = abs((m[sur] * side) @ w[sur]) / (m[sur] @ np.abs(w[sur]))
    phase = 0.5 * (1.0 + abs(side @ w[sur]) / np.abs(w[sur]).sum())
    return {
        "correlation_r2": float(r2),
        "tilt_distance_mm": 1000.0 * float(delta),
        "kl": float(kl),
        "energy_density_ratio": float(ratio),
        "level_drop_db": float(level_drop),
        "momentum_balance": float(momentum),
        "phase_share": float(phase),
    }
