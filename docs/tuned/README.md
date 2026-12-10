# Tuned letters

Best settings found per letter, with the evidence. Apply with `--tuned`:

```
python examples/levelset_letters.py --shape d  --quick --tuned
python examples/levelset_letters.py --shape u  --quick --tuned
python examples/levelset_letters.py --shape ts --quick --tuned     # the symmetric T
```

Presets are in `TUNED` in `examples/levelset_letters.py`; flags you pass yourself win.
All numbers are quick-mesh (50 x 60 / 60 x 50) results from `docs/MEASUREMENTS.md`;
**full-mesh confirmation is in `docs/MEASUREMENTS.md` section 4** (D 95.7 %, U 100 %, symmetric T 100 %; the D run used `ls.step_min=0.001`, which was not tried on the quick mesh, so it validates a variant of this preset) and is recorded there when it finishes.

| letter | preset | traced, original code | traced, tuned (quick mesh) | evidence |
|---|---|---|---|---|
| D | the defaults (no parameter beat them) plus the convergence-patience fix, which is always on | 90.9 % | 94.6 % | section 2.1, 3.1 |
| U | perimeter weight 0, step 0.016 m, Heaviside width 0.04 m | 53.3 % | 100.0 % | section 3.2 (reproduced) |
| T (symmetric, `ts`) | parity side signs, mirror symmetry, slots from 0.24 m, perimeter weight 0, hole radius 0.45, smoothing length 0.04 m, `step_min` 0.001 | 40.7 % (the paper's T) | 100.0 %, mean gap 5.3 mm, converged | sections 3.6-3.9 |

Pictures: `quick_u_tuned.design.png`, `quick_ts_symmetric_slots.design.png`;
raw parameter sets: `quick_u_tuned.params.json`, `quick_ts_final.params.json`.

Notes
* `ts` moves the paper's T stem from x = 1.1 m to the plate's centre line (1.2 m); that is a
  change to the target (section 3.9). The paper's own T has no tuned preset: it reaches
  about 60 % with `--side-reach 4` and about 90 % with parity side signs, but not a true crossing.
* Not tuned (no preset): the cursive and block "Hi" shapes. See sections 3.10-3.12: no
  setting tried traces them, because their outlines are finer or more concave than the
  plate's modes can follow.
