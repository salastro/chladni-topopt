# Measurements

Everything here was produced by the code in this repository; each number
traces to a file under `docs/baseline/` or `tools/tune_results/`. Where a
number is not measured it is not given.

Metric: `traced` is the percentage of the target curve covered by the nodal
line, holes masked (`metrics.nodal_line_fit`). The loss never sees it. Runs use
the signed loss, the repository defaults and `examples/levelset_letters.py`
unless stated.

## 1. Baseline: unmodified code at commit 3a192b0

| Letter | Mesh | Converged | Iterations | Traced | Holes | File |
|---|---|---|---|---|---|---|
| D, mode 5 | quick (50x60) | yes | 126 | 90.9 % | 1 | `baseline/quick_d.*` |
| T, mode 9 | quick | no | 600 | 40.7 % | 8 | `baseline/quick_t.*` |
| U, mode 7 | quick | yes | 188 | 53.3 % | 7 | `baseline/quick_u.*` |
| D, mode 5 | full (100x120) | yes (premature) | 61 | 62.4 % | 13 | `baseline/full_d.*` |
| U, mode 7 | full (120x100) | yes | 183 | 60.7 % | 12 | `baseline/full_u.*` |
| T, mode 9 | full (120x100) | no | 600 | 40.4 % | 13 | `baseline/full_t.*` |

Quick D and quick T/U agree with the README's own statement of its newest
commit only for D (README: 91 % on D). T and U were not reported in the README
for the signed loss.

## 2. Defects found

### 2.1 Premature stop (fixed)
Full-resolution D stopped at iteration 61 with the objective still falling.
The windowed test takes the absolute value of a *signed* sum, so one upward
spike (+0.066 at iteration 61) cancelled the decline: the test error was
0.017-0.032 for iterations 55-60 and 0.0012 at 61 (tolerance 0.002). Fix:
`WindowedConvergence(patience=...)` requires the test to hold on several
consecutive iterations; level-set and spline problems use `patience = window`
(5). `tests/test_convergence_patience.py` replays the recorded history.
Quick D with the fix: 94.6 % (`tune_results/d.json`, first row).

### 2.2 Sign map of multi-part targets (diagnosed, option added)
The signed loss assigns each surround node the side sign of the nearest part
of the target. For the T (bar and stem) this flips along a diagonal at the
junction, away from the target (`baseline/sign_map_T_U.png`), so the sign
constraint `1 - c <= kappa` cannot be met: quick T reached sign agreement
0.03-0.66 over 600 iterations (`baseline/quick_t.history.json`). Added
`side_reach_elements` / `--side-reach`, which drops nodes where two parts
within the reach disagree (default 0 = off). Its value is searched in
section 3.

### 2.3 Stale README statements
Widths already in metres since `2e128c3`; the volume cap is off by default
under the signed loss. The README paragraph was marked superseded.

## 3. Parameter search (quick mesh)

`tools/tune.py` (cyclic coordinate descent, 1-point acceptance threshold) and
`tools/random_search.py` (scrambled Sobol sample). Raw rows:
`tools/tune_results/<letter>.json`, `<letter>.random.json`.

### 3.1 Coordinate descent, letter D (finished)
Start (defaults) 94.6 %. First sweep: perimeter weight 0 / 0.1 / 0.5 gave
92.4 / 93.8 / 94.2 %; Heaviside width 0.04 / 0.12 gave 94.0 / 58.2 %; carrier
mode 4 / 6 gave 18.8 / 36.2 %; every other value within about 4 points of the
start. No move reached the +1 point threshold, so the defaults stand
(`tune_results/d.best.json`).

### 3.2 Letter U (in progress)
Perimeter weight 0.2 (default) 56.7 %; 0.0 gives **95.8 %**; 0.1 gives
95.6 %; 0.5 gives 59.1 % (quick mesh). **This did not carry over to the full
mesh:** full U with perimeter weight 0 converged after 239 iterations at
**59.1 %** traced (`baseline/full_u_pw0.*`), against 60.7 % at the default.

### 3.4 Why the quick mesh is not a preview of the full mesh
`ProblemConfig.coarsen` divides the zone widths (stored in elements) by the
mesh factor but floors them at one element. The band is 1 element, so it stays
1 element on the quick mesh. Measured widths in metres
(`examples/levelset_letters.py` config, printed from `build_config`):

| mesh | element | band | gap | surround |
|---|---|---|---|---|
| full | 0.02 m | 0.02 m | 0.04 m | 0.16 m |
| quick | 0.04 m | **0.04 m** | 0.04 m | 0.16 m |

The quick problem has a band twice as wide. The README's own estimate says the
band width scales how small `Avg(L, phi)` can get with its square, so the two
meshes are different problems. This is a candidate explanation for the
quick-versus-full gaps in section 1 (D 90.9 vs 62.4 %, U 53.3 vs 60.7 %); it is
not yet shown to be the cause. Test in progress: full-mesh runs with
`--band-elements 2` (band 0.04 m, the quick mesh's physical problem) and a
patched full-mesh D with the default band.

### 3.3 Letter T (quick mesh, 600 iterations, never converges)

**Noise.** The same configuration is not reproducible to better than several
points for T: the default point gave 53.2 % when launched with the BLAS thread
count unset and 60.2 % with it pinned to 1, and the junction option off spreads
39.0-59.1 % over three negligible perturbations of the step (0.008 + k*1e-5).
`tools/noise_check.py` repeats each configuration to measure this; every
comparison below uses repeats. Rows: `tune_results/t.noise.json`.

`side_reach` in quick-mesh elements (1 element = 0.04 m), all else default:

| reach | metres | repeats (traced %) | mean | sd |
|---|---|---|---|---|
| 0 (off) | 0 | 39.0, 42.3, 59.1 | 46.8 | 10.8 |
| 2 | 0.08 | 35.7, 43.2 | 39.5 | 5.3 |
| 3 | 0.12 | 40.1, 43.2 | 41.7 | 2.2 |
| **4** | **0.16** | **60.2, 60.2, 59.1** | **59.8** | **0.6** |
| 5 | 0.20 | 54.3, 43.2 | 48.8 | 7.8 |
| 6 | 0.24 | 39.6, 50.7 | 45.2 | 7.8 |
| 8 | 0.32 | 31.5, 31.8, 32.0 | 31.8 | 0.3 |
| 11 | 0.44 | 28.4, 29.0, 29.0 | 28.8 | 0.3 |

Correction to an earlier statement: "11 elements = band + gap + surround" holds
on the full mesh only. On the quick mesh the zone half-width is 1 + 1 + 4 = 6
elements = 0.24 m, so 11 was 0.44 m, far beyond the zone.

0.16 m is the surround half-width (`surround_elements` 8 full / 4 quick, times
the element size). That is a hypothesis for the best value, **not yet tested
on the full mesh** (prediction: 8 full-mesh elements).

**One-parameter sweeps from the reach-4 point** (single runs; the point itself
repeats to +-0.6, so these differences are larger than its noise), all lower
than 60.2 %: perimeter weight 0 / 0.1 / 0.5 -> 44.8 / 38.4 / 34.3; hole radius
0.25 / 0.45 -> 29.5 / 57.7; step 0.004 / 0.016 -> 35.9 / 59.9; smoothing
length 0.04 / 0.08 -> 46.0 / 46.5; Heaviside width 0.04 / 0.12 -> 51.3 / 52.4;
kappa 0.02 / 0.1 -> 59.3 / 59.3; eta_min 0.3 / 0.7 -> 53.2 / 44.6; hole grid
4x3 / 6x5 -> 44.3 / 53.2; carrier mode 8 / 10 -> 26.5 / 44.3.
No parameter move beat 60.2 %, so T sits at about 60 % within this parameter
set; the picture (`docs/tuned/quick_t_best_so_far.design.png`) shows the line
following the bar but not the stem.

### 3.5 Parity side signs for multi-part targets (T)
A mode's nodal set cannot end or fork inside the plate: where nodal lines meet,
an even number of arcs meet. The T of Case 2 as drawn has a three-arc
junction, which no two-sign pattern can describe (an odd cycle of regions).
`--side-mode parity` continues each open curve to the plate boundary and takes
a node's side from the parity of curve crossings to a reference point, a
consistent two-colouring (`selection.region_parity_sign`, sign map in
`baseline/sign_map_parity_T_U.png`). For the T this gives four regions
alternating in sign around the junction; the stem and bar extensions are
implied, not part of the target. Closed loops are unchanged.

Quick-mesh T, defaults, `side_reach` 0, three repeats of the step
(0.008 + k*1e-5 m), 600 iterations, none converged (`t.noise.json`):

| side signs | traced (%) | mean | sd |
|---|---|---|---|
| nearest part (original) | 39.0, 42.3, 59.1 | 46.8 | 10.8 |
| nearest + `side_reach` 4 | 60.2, 60.2, 59.1 | 59.8 | 0.6 |
| **parity** | **83.0, 83.0, 87.5** | **84.5** | **2.6** |

Picture: `docs/tuned/quick_t_parity.design.png`. The bar and the upper part of
the stem are followed; the stem drifts to the right of its target in its lower
half, the line closes round the region below the bar instead of crossing, and
extra lines remain near the bottom and the side edges (stray 0.51-0.57).
Quick mesh only; full-mesh confirmation pending.

### 3.6 T: improving on parity (quick mesh)

**A reproducibility bug in the resume code** affected re-evaluations of
finished configurations (it restored the old optimizer state before starting
over), producing 64.1 % where a fresh run gives 83.0 %. Fixed
(`tests/test_resume.py::test_finished_state_is_discarded_not_restored`); the
earlier T "noise" tables in 3.3 were produced before this code existed or by
first-time runs and are not affected, but the 53.2 vs 60.2 % discrepancy
(same designs to 0.4 Hz) is a threshold effect of the `traced` metric, not
this bug.

**Completed surround** (`--complete-surround`: `L~` also around the continued
lines): 51.8, 29.2, 48.5 % (three step repeats, defaults, parity) against 83.0
without it. Rejected. Rows: `t.complete.json`.

**Oscillation.** With the defaults T never settles: the objective's standard
deviation over the last 50 iterations is 0.108 (mean 0.703), and none of the
runs converged in 600 iterations. The Hamilton-Jacobi step decays 0.996 per
iteration from 0.008 m to a floor `step_min` = 0.002 m, reached at about
iteration 350. Lowering the floor (parity, defaults, two repeats each, rows in
`t.stepmin.json`):

| `step_min` (m) | traced (%) | last-50 objective sd |
|---|---|---|
| 0.002 (default) | 83.0, 83.0 | 0.108 |
| **0.001** | **90.5, 89.7** | 0.078 |
| 0.0005 | 90.3, 90.0 | 0.062 |
| 0.00025 | 90.3, 90.0 | not recorded |

Plateau at about 90 % from 0.001 downwards; 0.001 is the largest value on it.
Still none converged (600 iterations). Picture:
`docs/tuned/quick_t_parity_stepmin.design.png`: the bar is traced along its
whole length, the stem from the junction down (drifting right in its lower
third), and the stem's continuation above the bar appears, i.e. a crossing as
the parity signs intend. Remaining: extra lines near both side edges and the
bottom, stray length 0.46-0.53.

### 3.7 T: carrier mode and coordinate search under parity (quick mesh)

Carrier-mode sweep, parity, `step_min` 0.001, other parameters default, one
run each (`t.modes.json`):

| mode | traced (%) | stray | converged |
|---|---|---|---|
| 3 | 5.3 | 0.52 | no |
| 4 | 10.9 | 0.80 | no |
| 5 | 34.3 | 0.60 | no |
| 6 | 38.4 | 0.82 | no |
| **7** | 68.2 | 0.49 | **yes (274 it)** |
| 8 | 34.5 | 0.91 | no |
| 9 | 90.5, 89.7 (section 3.6) | 0.46-0.50 | no |
| 10 | 58.2 | 0.76 | yes (489 it) |

Mode 9 scores higher at the defaults, but mode 7 draws the cleaner T (bar
across, stem straight down, few stray lines; `quick_t_parity_mode7.design.png`)
and converges. Its stem sat about 0.1 m right of the target, outside the 0.06 m
metric window.

Coordinate descent from mode 7 (`t.parity.json`, acceptance 1 point, one run
per value, so single-run numbers):

| step | parameter | values tried -> traced (%) | taken |
|---|---|---|---|
| start | mode 7 defaults | 68.2 | |
| 1 | perimeter weight 0 / 0.1 / 0.5 | 95.3 / 71.3 / 68.5 | 0 |
| 2 | hole radius 0.25 / 0.45 | 16.7 / 98.1 | 0.45 |
| 3 | step 0.004 / 0.016 | 78.6 / 98.6 | keep 0.008 |
| 4 | smoothing length 0.04 / 0.08 | 100.0 / 100.0 | 0.04 |

The sweep continues with the remaining parameters. Current best,
`docs/tuned/quick_t_tuned.params.json`: **100.0 % traced, stray 0.15, mean gap
19 mm**, 600 iterations (not converged by the test). Picture:
`docs/tuned/quick_t_tuned.design.png`: the material layout is itself T-shaped,
the nodal line is a horizontal bar with a vertical stem running from the
junction to the bottom edge. Quick mesh only; the 0.06 m metric window is
tighter than the quick-mesh band + gap (0.08 m), so full-mesh confirmation
matters.

### 3.8 T: cutting the continuations (slots), quick mesh

A nodal line cannot stop inside solid plate, so the T's line continues past its
ends (stem to the bottom edge, bar ends, a stub above the bar). Nodal lines are
drawn only on solid plate, so a narrow void slot along each continuation ends
the visible line. `ls.slot_extensions` freezes a strip of half-width
`slot_half_width` (0.04 m) void along each continuation, starting `slot_start`
metres beyond the curve end. Tuned T parameters otherwise (`quick_t_tuned.params.json`),
one run each (`t.slots.json`, `t.slots2.json`):

| `slot_start` (m) | traced (%) | stray | mean gap (mm) |
|---|---|---|---|
| none | 100.0 | 0.15 | 19.0 |
| 0.00, 0.04, 0.08, 0.16 | 71.0 (identical) | 0.34 | 50.4 |
| **0.20** | **100.0** | 0.18 | 37.1 |
| 0.24 | 91.1 | 0.28 | 37.6 |

Starts up to 0.16 m give identical runs because the solid corridor around the
target (band + gap + Heaviside width = 0.16 m on the quick mesh) already covers
those nodes, so the slot only begins at about 0.16 m. At 0.20 m the stem line
ends near the target's end (y about 0.38 m against 0.35 m) and the bar's ends
stop near the target's ends; picture `docs/tuned/quick_t_slots.design.png`.
Costs: mean gap 37 mm against 19 mm. Remaining: two arcs along the left and
right edges and short stubs near the clamps; they are other nodal lines of the
mode on the edge material, not continuations of the T.

### 3.9 T with a mirror-symmetric design: the lines connect (quick mesh)

With an asymmetric design the stem and bar do not cross: the nodal lines show an
avoided crossing (the stem curls into one half of the bar). In a mirror-symmetric
plate every mode is symmetric or antisymmetric about the axis, and an
antisymmetric mode has an exactly straight nodal line on the axis, which then
crosses the bar's line exactly. `ls.symmetric` symmetrises `Phi` about the mesh's
vertical centre line after every update. The paper's T has its stem at x = 1.1 m,
0.1 m left of the bar's midpoint (1.2 m), so the symmetric problem moves the stem
to 1.2 m (`--shape ts`); everything else about the target is unchanged. This is a
change to the target, not only to the optimizer.

Tuned parameters of section 3.7 plus symmetry, one run per carrier mode
(`ts.json`):

| mode | traced (%) | stray | mean gap (mm) |
|---|---|---|---|
| 5 | 43.7 | 0.45 | 87.2 |
| 6 | 64.9 | 0.50 | 51.9 |
| **7** | **100.0** | 0.15 | **5.9** |
| 8 | 16.4 | 0.58 | 171.3 |
| 9 | 93.9 | 0.22 | 19.0 |
| 10 | 56.0 | 0.43 | 72.4 |

With the continuation slots (`ts.slots.json`), mode 7:

| `slot_start` (m) | traced (%) | stray | mean gap (mm) | converged |
|---|---|---|---|---|
| 0.16 | 100.0 | 0.15 | 6.6 | yes, 482 it |
| 0.20 | 100.0 | 0.15 | 9.6 | yes, 439 it |
| **0.24** | **100.0** | 0.15 | **5.3** | **yes, 262 it** |

Pictures: `docs/tuned/quick_ts_symmetric.design.png` (no slots) and
`quick_ts_symmetric_slots.design.png`. The bar runs straight across, the stem
straight down the centre line, and the lines cross at the junction; the slots
end the stem and the bar ends at the target's ends. Remaining: short arcs near
the left and right edges (other nodal lines of the mode on the edge material)
and a short stub of the stem above the bar. These are the first T runs that
converge by the test. Parameters: `docs/tuned/quick_ts_final.params.json`.
Quick mesh only; full-mesh check pending.

### 3.10 The cursive "Hi" (traced image), quick mesh

Source: `docs/hi_curves.json` and `docs/hi_loops.json`, traced from an image that is not included. Two encodings of the same word, plate 2.4 x 2.0 m,
word box 1.5-1.9 m wide, signed loss, other parameters default except
`perimeter_weight` 0 (strokes) and `step_min` 0.001, 600 iterations, none converged.

**Pen strokes as 15 open curves** (`tools/image_to_curves.py`, shape `hi`; `hi.json`),
carrier mode x side signs, one run each:

| mode | parity: traced (%) | nearest: traced (%) |
|---|---|---|
| 7 | 21.3 | 6.0 |
| 9 | 16.1 | 9.0 |
| 10 | 22.4 | 7.1 |

**Ink outlines as 4 closed loops** (outer boundary, two enclosed holes, the dot of the
i; `tools/image_to_loops.py`, shape `hil`; `hil.json`), one run per carrier mode:
mode 4 / 5 / 6 / 7 / 8 / 9 / 10 -> 13.3 / 15.2 / 15.1 / 14.2 / 15.9 / 14.3 / 15.3 % traced,
mean gap 197-234 mm. Picture: `docs/tuned/quick_hil_mode8.design.png`: the nodal line is
one smooth oval in the middle of the word; none of the letter features appear.

Reading: the strokes are 0.1-0.2 m wide (ink width 14 mm/px x 7-14 px), while the
nodal pattern of the low modes tried (4-10) varies over scales of the order of the
plate (about 0.5 m or more). The mode's nodal domains are too coarse for the target's
features regardless of the optimizer settings; scores are flat across all modes, which
is what a resolution limit looks like, not a tuning problem. A coarser target (thick
strokes comparable to the D's 1.0 x 1.2 m outline) is the next test; not run.

### 3.11 Bold block-letter "Hi" (3 closed loops), quick mesh

`hi_block_loops` (`examples/shapes.py`, shape `hib`): the H (1.2 m wide, 1.3 m high, legs
0.35 m, crossbar 0.3 m, corners rounded), the stem of the i (0.35 x 0.7 m) and its dot
(0.35 m across), centred on the plate; picture of the target `docs/hi_block_debug.png`.
Defaults except `step_min` 0.001, one run per carrier mode, 600 iterations, none converged
(`hib.json`):

| mode | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 14 | 16 | 18 | 20 | 24 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| traced (%) | 13.2 | 10.8 | 11.1 | 15.9 | 14.2 | 13.8 | 15.9 | 17.3 | 16.3 | 17.3 | 19.3 | 20.0 | 23.5 | **35.8** |
| stray | 0.40 | 0.39 | 0.39 | 0.36 | 0.40 | 0.55 | 0.44 | 0.45 | 0.52 | 0.55 | 0.55 | 0.60 | 0.73 | 0.83 |

The score rises with the mode number (finer nodal features) but so does the stray length
(extra nodal lines). Mode 24 (2148 Hz): the left leg of the H and part of the dot are
followed, the rest is not; the design stays an almost solid slab
(`docs/tuned/quick_hib_mode24.design.png`). The parameter search that lifted U and T
(perimeter weight 0, hole radius, smoothing length) has not yet been applied to it.

### 3.12 Block "Hi": what limits it (quick mesh)

Coordinate search on the three-loop block "Hi" from mode 24 (perimeter weight 0, `step_min`
0.001), `hib.json`: start 38.0 %; perimeter weight 0.2 / 0.1 / 0.5 -> 35.8 / 35.7 / 36.8;
hole radius 0.25 / 0.45 -> 36.0 / 32.0. Nothing moved it past 38 %, so tuning is not the
limit here (it was for U and T). Stopped after two coordinates.

Diagnostic: the H alone (one closed loop, as the D is), carrier mode sweep, defaults except
`step_min` 0.001 (`hh.json`):

| mode | 5 | 6 | 7 | 8 | 9 | 10 | 12 | 14 |
|---|---|---|---|---|---|---|---|---|
| traced (%) | 12.7 | **28.7** | 27.4 | 22.2 | 19.4 | 18.6 | 21.4 | 21.7 |

A fatter H (legs 0.5 m, crossbar 0.45 m, 1.4 x 1.4 m; `hh2.json`), modes 5-10: 13.4, **26.0**,
21.2, 16.0, 15.7, 19.5 %. So stroke width is not what limits the H; the D, a single
convex-ish outline of 1.0 x 1.2 m, reaches 94.6 % at its defaults. The H's outline has
concave notches (between the legs, above and below the crossbar) that the nodal line must
follow; none of the modes tried produce a lobe of that shape.

## 4. Full-resolution validation of the tuned letters

`tools/launch_full_validation.sh`: the full mesh (D 100 x 120 on its plate, U and T 120 x 100, each with the 0.3 m
void margin), 600 iterations, resumable; the machine restarted once mid-run and the runs continued from their saved
state. Files: `docs/fullres/`. None of the three converged by the test within 600 iterations.

| letter | settings | original code, full mesh | new code, full mesh | stray | mean gap | worst gap |
|---|---|---|---|---|---|---|
| D | defaults plus `ls.step_min` 0.001 (a variant not tried on the quick mesh) | 62.4 % | **95.7 %** | 0.00 | 11.1 mm | 55.7 mm |
| U | pw 0, step 0.016, width 0.04 | 60.7 % | **100.0 %** | 0.04 | 7.9 mm | 23.8 mm |
| T, symmetric (`ts`) | parity, mirror symmetry, slots 0.24 m, pw 0, hole radius 0.45, smoothing 0.04, `step_min` 0.001 | 40.4 % (the paper's T) | **100.0 %** | 0.15 | 12.1 mm | 31.8 mm |

Pictures: `docs/fullres/full_{d,u,ts}.design.png`. The U result is the one that did not carry over earlier
(perimeter weight 0 alone: 95.8 % quick, 59.1 % full); with the other two parameters changed it does. The
symmetric T is a different target from the paper's (stem at 1.2 m), so its baseline column is the paper's T
and not a like-for-like comparison. The D run used `step_min` 0.001, which was not tried on D in the quick-mesh
search; the D preset (`--tuned`) is the defaults, so that run validates a variant.

