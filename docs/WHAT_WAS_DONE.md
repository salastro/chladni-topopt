# What was done

This work is based on [`salastro/chladni-topopt`](https://github.com/salastro/chladni-topopt)
(base commit `3a192b0`). All changes are added on top of this commit. Every number below comes from a run of the code in this
repository; the raw rows are in `docs/baseline/`, `tools/tune_results/` and `docs/tuned/`, and
`docs/MEASUREMENTS.md` has the full tables with section numbers (cited here as "M3.7" etc.).

## In one paragraph

Re-measuring the level-set method on the signed loss found three real problems (a convergence test
that stopped runs too early, a signed loss that cannot describe a T-junction, and a quick mesh that
is a different problem from the full mesh). Fixing them, and searching the parameters, took the
letters U and T from about 50 % of the target traced to 100 % on the quick mesh, and D from 90.9 % to
94.6 %. A cursive and a block-letter "Hi" do not work, and the reason is a resolution limit, not tuning.
Full-resolution runs confirm the tuned letters (D 95.7 %, U 100 %, symmetric T 100 %; last section).

## Results (quick mesh, "traced" = fraction of the target within 0.06 m of a nodal line)

| letter | original code | new code | what changed |
|---|---|---|---|
| D | 90.9 % | 94.6 % | convergence-patience fix only (defaults were already the best found) |
| U | 53.3 % | **100.0 %**, mean gap 11 mm | perimeter weight 0, step 0.016 m, Heaviside width 0.04 m (M3.2) |
| T, the paper's | 40.7 % | about 90 % | parity side signs, lower final step (M3.5, M3.6) |
| T, symmetric (`ts`) | n/a | **100.0 %**, mean gap 5.3 mm, converged in 262 it | mirror symmetry, parity signs, slots (M3.9) |
| cursive "Hi" | n/a | 22.4 % (strokes), 15.9 % (outlines) | fails (M3.10) |
| block "Hi" | n/a | 38.0 % | fails (M3.11, M3.12) |

Run the tuned ones: `python examples/levelset_letters.py --shape {d,u,ts} --quick --tuned`
(`docs/tuned/README.md`). Pictures: `docs/tuned/*.design.png`.

## Problems found, and what was done about them

1. **Premature stop (fixed).** The windowed convergence test takes the absolute value of a signed sum,
   so one noisy iteration can cancel a falling objective. The full-resolution D stopped at iteration 61
   with the objective still falling (error 0.017-0.032, then 0.0012 after one +0.066 spike).
   `WindowedConvergence(patience=...)` now requires the test to hold on consecutive iterations for the
   level-set and spline problems; the density default is the paper's test unchanged.
   Test: `tests/test_convergence_patience.py` replays the recorded run. (M2.1)
2. **The signed loss cannot describe a T-junction (fixed for the T).** Nearest-part side signs flip along a
   diagonal at the bar/stem junction, and a plate mode cannot have a three-arc nodal junction at all
   (an even number of arcs meet). `--side-mode parity` continues each open curve to the plate boundary and
   takes a node's side from the parity of curve crossings, i.e. a two-colouring with a four-region crossing.
   Quick T went 46.8 % -> 59.8 % (an interim option, `--side-reach`) -> 84.5 % (parity) -> about 90 %
   (lower final step). (M2.2, M3.3, M3.5, M3.6)
3. **A mirror-symmetric design gives a true crossing (new).** Without symmetry the stem curls into one half
   of the bar. `ls.symmetric` keeps the design mirror-symmetric, which makes the stem an exact straight
   nodal line. This needs the stem on the plate's centre line (x = 1.2 m, the paper's is at 1.1 m), so it is
   a change to the target, flagged everywhere. (M3.9)
4. **Slots cut the continuations (new).** A nodal line cannot stop inside solid plate, so it runs past the
   target's ends. `ls.slot_extensions` voids a narrow strip along each continuation, so the visible line ends
   at the target. (M3.8, M3.9)
5. **Quick and full meshes are different problems (diagnosed, not fixed).** `ProblemConfig.coarsen` floors zone
   widths at one element, so the quick mesh's band is 0.04 m against 0.02 m on the full mesh. `--band-elements`
   exposes it. A quick-mesh result is therefore a hypothesis for the full mesh, not a result. (M3.4)
6. **A bug in the new resume code, found and fixed.** The new resumable-run code restored a finished run's optimizer state
   before restarting it. Test added. (M3.6)
7. **Stale README statements** (widths already in metres since `2e128c3`; the volume cap is off under the
   signed loss) are marked superseded in `README.md`.

## Code added

| file | what |
|---|---|
| `chladni_topopt/driver.py` | convergence `patience`; resumable runs (`state_path`, `--resume`) |
| `chladni_topopt/selection.py` | `region_parity_sign`, `side_conflict`, `complete_surround` (off by default) |
| `chladni_topopt/levelset/` | `extension_slots`, `mirror_nodes`, frozen-void and mirror support in the update |
| `examples/levelset_letters.py` | `--tuned`, `--set`, `--side-mode`, `--resume`, `--band-elements`, new shapes |
| `examples/shapes.py` | symmetric T, block and cursive "Hi" |
| `tools/` | `tune.py` (coordinate descent), `random_search.py`, `noise_check.py`, `image_to_curves.py`, `image_to_loops.py`, launch scripts |
| `tests/` | 7 new test files; 207 pass, 1 skipped |

## Method

Parameter search: cyclic coordinate descent on the quick mesh (one parameter at a time, 1-point acceptance),
scored by `traced`, which the loss never sees. Repeated runs with a negligible perturbation measured the noise
(the T was erratic until the loss was fixed: 46.8 +- 10.8 % before, 59.8 +- 0.6 % after the first fix). A random
Sobol search was built but only partly run (D, 9 of 32 points) and is not used for any conclusion.

## What did not work

* **Cursive "Hi" traced from an image**: 15 pen-stroke curves 6-22 %, ink outlines 13-16 %.
  The strokes are 0.1-0.2 m wide; the modes tried (4-10) vary over about 0.5 m or more. (M3.10)
* **Bold block "Hi"**: 38 % at mode 24 after parameter search. The H alone reaches 28.7 % (26.0 % with fat strokes),
  while the D, a convex outline of the same size, reaches 94.6 %: concave outlines are the limit. (M3.11, M3.12)
* `--complete-surround` (constrain the area around the continuations too) made the T worse and stays off.

## Limits and honesty notes

* The tuned numbers in the first table are quick mesh; the last section has full mesh. The earlier case that did not transfer (U with the perimeter penalty off) was 95.8 % quick
  and 59.1 % full, so quick results do not transfer by themselves (M3.2, M3.4).
* `traced` is a threshold metric: designs that differ by 0.4 Hz scored 53.2 % and 60.2 % (M3.3).
* Most level-set defaults (Heaviside width, step, smoothing, hole grid) have no literature value; they are labelled
  empirical in `docs/LITERATURE_REVIEW.md`, which was written once and has not been extended since.
* The parameter equation (relating tuned values to geometry) was **not derived**. One hypothesis exists: the best
  `side_reach` for the old T, 0.16 m, equals the surround half-width. It is untested on the full mesh.
* Not done: Case 2 of the paper, the COMSOL cross-check, the spline method's benchmarks, a CI smoke test, a
  Bayesian-optimization stage.

## Full-resolution validation

Run with `tools/launch_full_validation.sh` (full mesh, 600 iterations, resumable); files in `docs/fullres/`,
table in `docs/MEASUREMENTS.md` section 4.

| letter | original code | new code | mean gap |
|---|---|---|---|
| D | 62.4 % | **95.7 %** | 11.1 mm |
| U | 60.7 % | **100.0 %** | 7.9 mm |
| symmetric T | 40.4 % (the paper's T) | **100.0 %** | 12.1 mm |

None of the three converged by the test in 600 iterations. The D run used a smaller final step (`step_min` 0.001)
that was not tried on D on the quick mesh, and the symmetric T is a different target from the paper's (stem moved
0.1 m), so those two comparisons are not like for like.
