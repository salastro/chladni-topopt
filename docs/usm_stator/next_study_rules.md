# Stronger-design study: rules fixed before any result (2026-12-27)

1. Both methods optimise with the patches in the plate model (shear lag 0.05).
2. Step 1: outline fixed (level set 5x4 holes; SIMP x0 0.72, outer ring solid).
   Step 2: same starts, outline free to move inward.
   Step 3: outline free, five starts each: holes 5x4, 4x4, 6x5, 5x5, 7x6;
   SIMP uniform density 0.72, 0.5, 0.6, 0.8, 0.9.
3. Targets, set once and not corrected: level set 153.1 Hz (smooth model),
   SIMP 163 Hz (its cut design runs lower), both aiming at 160 Hz in 3D.
4. Evaluation: usm_simp_eval.py for every design (cut, open and thicken to
   three elements, 2D trim, 3D with patches, re-trim). A design counts if its
   3D split is within 0.5 %; its better matched variant is kept.
5. Primary number: 3D output at the common frequency (f^-4); also raw output.
   Per method: best, median and spread over the five starts, and how many match.
6. Every run is reported, failures included. No run is repeated with other settings.

Note, 2026-12-27 10:25: the first evaluation of simp_fixed_72 crashed (its
"open" variant falls apart, zero frequency) before "thicken" was evaluated.
The evaluator now records such a variant as failed and goes on; the same
design was evaluated again. No optimisation was repeated.

Note, 2026-12-27 10:45: all background jobs were killed at 10:38:06, during the
second evaluation of simp_fixed_72. The study was resumed with the same
settings; finished optimisations and evaluations are kept, not repeated.
