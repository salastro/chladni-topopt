"""Largest node-free touch area at a given frequency.

In a uniform solid region the bending wavenumber is fixed by the frequency:
k^4 = rho h omega^2 / D (Kirchhoff; Mindlin shear and rotary inertia lower
the wave speed slightly, raising k by a few per cent here).  Holes cut
outside the region change the boundary conditions it sees, not k.  A mode
that is one-signed over a region is, near its centre, a J0(k r) dome, whose
first zero is at r0 = 2.405 / k; the region must fit inside that disk
(half-diagonal <= r0) to hold no nodal line, whatever the holes outside.

    python tools/field6/inphase_haptics_bound.py 1121.2 0.55 0.45
"""
import sys

import numpy as np

E, rho, nu, h = 72e9, 2500.0, 0.22, 0.2  # the haptics glass plate
f = float(sys.argv[1]) if len(sys.argv) > 1 else 1121.2
D = E * h**3 / (12 * (1 - nu**2))
k = (rho * h * (2 * np.pi * f) ** 2 / D) ** 0.25
r0 = 2.405 / k
print(f"f = {f:.1f} Hz: k = {k:.3f} 1/m, bending wavelength {2 * np.pi / k:.3f} m, r0 = 2.405/k = {r0:.3f} m")
if len(sys.argv) > 3:
    hx, hy = float(sys.argv[2]), float(sys.argv[3])
    print(f"touch area {2*hx:.2f} x {2*hy:.2f} m: half-diagonal {np.hypot(hx, hy):.3f} m "
          f"({'fits' if np.hypot(hx, hy) <= r0 else 'does NOT fit'}); largest square that fits: "
          f"{2 * r0 / np.sqrt(2):.3f} m side")
