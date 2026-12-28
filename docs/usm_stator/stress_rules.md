# Stress study: rules fixed before any result (2026-12-28)

Geometry: smooth edges. Level set as cut: zero contour of the level-set function.
Thickened designs (level set, SIMP): one shared smoothing of the voxel mask.
Notches, slits and trims: exact rectangles. Every void is then rounded with one
cutter radius, 0.095 mm (just under half the 0.2 mm slit width). Patches as in the paper.
Model: 3D solid, quadratic wedges with curved edges, refined at the cut edges.

Measure: peak von Mises stress in the metal for the same tip motion, per mode,
relative to the best notch design; MPa per micrometre of push motion at paper size.
Within 0.2 mm of a patch edge on the bonded face the stress is singular in every
design (bond corner), so that zone is left out of all of them.

Worth adding to the paper only if all hold:
1. peak stress of the level-set and notch designs changes by under 5 % at the last refinement;
2. the smooth model reproduces the voxel model's frequencies within 2 % and output within 10 %
   (otherwise it is not the stator in Table I);
3. the ranking does not flip with the cutter radius (0.095 mm against 0.07 mm).
If they hold, the result goes in whichever way it points.

Added after a coarse first look (2026-12-28): the notch design's peak sits in the
square corners of its slots, so the assumed cutter radius sets it. A designer can
round those ends fully; `notch_round` does so and is the baseline that counts.
