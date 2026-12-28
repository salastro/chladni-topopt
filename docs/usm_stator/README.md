# Results behind the stator paper

Lengths and frequencies are those of the 2.4 x 2.0 x 0.2 m model. The paper's
12 x 10 x 1 mm plate is 200 times smaller, so its frequencies are 200 times
higher.

| file | in the paper |
|---|---|
| `base.json` | Table I, rows 1 to 4 (slits: see next row) |
| `slits5_retuned.json`, `slit_retune.json` | the re-tuned slits |
| `top5.json`, `notch_fref.json` | the best notch designs, by raw output and rescaled to one frequency |
| `simp_*.json`, `retrim_*.json` | the thickened level-set and SIMP designs |
| `next_study.json`, `next_study_rules.md` | the twelve further runs in the Discussion, failures included, and their rules |
| `stress.json`, `stress_rules.md`, `stress_maps.sh` | Finding 6 and the stress columns of Fig. 3: peak stress on smooth-edged meshes (`tools/field6/usm_stress.py`, needs gmsh); keys are design, cutter radius, mesh size, layers |
| `usm_3d_*.json` | 3D solids with and without patches, and with three layers |
| `usm_crisp.json`, `usm_perf_full_summary.json`, `usm_dc1_summary.json` | Table II |
| `usm_perf2_full_summary.json`, `usm_simp_*_summary.json` | the optimization runs |

`tools/field6/usm_metrics.py`, `usm_simp_eval.py`, `usm_retrim3d.py` and
`usm_notch_fref.py` write these files.
`tools/field6/usm_next_pipeline.sh` runs the twelve further designs.
