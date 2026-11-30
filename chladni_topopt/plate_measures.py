"""Physical measures of a plate mode: mass, kinetic energy, slope.

The pattern losses in :mod:`chladni_topopt.physical_formulations` are built
from these.  Every quantity has a direct physical reading:

* **Lumped nodal mass** ``m_i = sum_{e ni i} rho_e A_e h / 4``.  It falls to
  almost nothing in a hole (the ersatz void has ``rho_void = 1e-5``), so
  motion inside holes, where there is no plate, carries no weight.
* **Element kinetic energy** ``e_e = rho_e phi_e^T m0_e phi_e``, with the
  consistent mass and rotary inertia.  For an M-normalised mode the ``e_e``
  sum to 1, so they are the share of the mode's kinetic energy in each
  element (the time-averaged energy is ``omega^2 / 4`` times this).
* **Slope across the target** at an element centre, from the bilinear
  interpolation of ``w``, or from the Mindlin rotations.

Each measure comes with the partial derivatives a formulation needs: with
respect to the full mode vector ``phi`` (resolved by the adjoint), and with
respect to the physical density ``xbar`` directly (``Responses.dxbar``),
because mass and energy depend on ``rho(xbar)`` explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .assembly import Assembler
from .material import MaterialInterpolation
from .selection import SelectionVectors


@dataclass
class Zone:
    """The parts of the plate near one target, fixed for the whole run."""

    #: Nodes within ``radius`` of the target.
    nodes: np.ndarray
    #: Elements whose centre lies within ``radius`` of the target.
    elements: np.ndarray
    #: Elements whose centre lies within the band ``L``.
    band_elements: np.ndarray
    #: Unit normal to the target at each band element's centre, ``grad d``.
    normals: np.ndarray
    #: Signed distance at every node.
    distance: np.ndarray
    #: Half-width of the band, metres.
    band_width: float


@dataclass
class PlateMeasures:
    assembler: Assembler
    material: MaterialInterpolation
    _zones: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        mesh = self.assembler.mesh
        self.mesh = mesh
        self.conn = mesh.connectivity()
        self.edofs = self.assembler.element_dofs
        self.me0 = self.assembler.me0
        self.ndof = mesh.ndof_per_node
        self.w_dofs = mesh.node_dofs(0)
        thickness = getattr(self.assembler.element, "thickness", 1.0)
        #: Mass per unit density that one element gives each of its nodes.
        self.node_share = mesh.elem_area * thickness / 4.0
        # Bilinear interpolation at the element centre, nodes ordered
        # (-1,-1), (1,-1), (1,1), (-1,1).
        self.at_centre = np.full(4, 0.25)
        self.ddx = np.array([-1.0, 1.0, 1.0, -1.0]) / (2.0 * mesh.dx)
        self.ddy = np.array([-1.0, -1.0, 1.0, 1.0]) / (2.0 * mesh.dy)

    # -- mass -----------------------------------------------------------

    def density(self, xbar: np.ndarray) -> np.ndarray:
        return self.material.density(xbar)

    def nodal_mass(self, xbar: np.ndarray) -> np.ndarray:
        """Lumped translational mass of every node, kg."""
        m = np.zeros(self.mesh.n_node)
        np.add.at(m, self.conn.ravel(), np.repeat(self.density(xbar) * self.node_share, 4))
        return m

    def nodal_mass_backward(self, xbar: np.ndarray, d_mass: np.ndarray) -> np.ndarray:
        """``dF/dxbar`` from ``dF/dm_i`` (explicit part only)."""
        return self.material.d_density(xbar) * self.node_share * d_mass[self.conn].sum(axis=1)

    # -- kinetic energy -------------------------------------------------

    def unit_energy(self, phi: np.ndarray) -> np.ndarray:
        """``phi_e^T m0_e phi_e`` per element: kinetic energy per unit density."""
        return self.assembler.element_quadratic(phi, phi, "m")

    def energy_backward_phi(
        self, phi: np.ndarray, rho: np.ndarray, d_energy: np.ndarray
    ) -> np.ndarray:
        """``dF/dphi`` from ``dF/de_e``, where ``e_e = rho_e phi_e^T m0 phi_e``."""
        phi_e = phi[self.edofs]
        contrib = 2.0 * (d_energy * rho)[:, None] * (phi_e @ self.me0)
        out = np.zeros_like(phi)
        np.add.at(out, self.edofs, contrib)
        return out

    # -- geometry ---------------------------------------------------------

    def zone(self, selection: SelectionVectors, radius: float) -> Zone:
        key = (id(selection), radius)
        if key not in self._zones:
            d = selection.signed_distance
            d_centre = d[self.conn] @ self.at_centre
            band_nodes = np.flatnonzero(selection.shape[self.w_dofs])
            band_width = float(np.abs(d[band_nodes]).max())
            band_elements = np.flatnonzero(np.abs(d_centre) <= band_width)
            gx = d[self.conn[band_elements]] @ self.ddx
            gy = d[self.conn[band_elements]] @ self.ddy
            norm = np.hypot(gx, gy)
            norm[norm == 0.0] = 1.0
            self._zones[key] = Zone(
                nodes=np.flatnonzero(np.abs(d) <= radius),
                elements=np.flatnonzero(np.abs(d_centre) <= radius),
                band_elements=band_elements,
                normals=np.column_stack([gx / norm, gy / norm]),
                distance=d,
                band_width=band_width,
            )
        return self._zones[key]

    def centre_values(
        self, phi: np.ndarray, elements: np.ndarray, normals: np.ndarray, source: str = "w"
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """``w`` and the slope across the target at element centres.

        Both are linear in ``phi``; the returned ``(n, 12)`` coefficient
        arrays act on each element's DOF vector, for the gradients.
        """
        n = len(elements)
        cw = np.zeros((n, 4 * self.ndof))
        cs = np.zeros((n, 4 * self.ndof))
        cw[:, 0 :: self.ndof] = self.at_centre
        if source == "w":
            cs[:, 0 :: self.ndof] = normals[:, :1] * self.ddx + normals[:, 1:] * self.ddy
        elif source == "theta":
            # Mindlin: w_x ~ theta_y and w_y ~ -theta_x (zero shear strain).
            cs[:, 2 :: self.ndof] = normals[:, :1] * self.at_centre
            cs[:, 1 :: self.ndof] = -normals[:, 1:] * self.at_centre
        else:
            raise ValueError(f"unknown slope source {source!r}")
        phi_e = phi[self.edofs[elements]]
        return (cw * phi_e).sum(1), (cs * phi_e).sum(1), cw, cs

    def scatter(self, elements: np.ndarray, contrib: np.ndarray, n_dof: int) -> np.ndarray:
        out = np.zeros(n_dof)
        np.add.at(out, self.edofs[elements], contrib)
        return out
