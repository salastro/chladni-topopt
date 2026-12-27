#!/usr/bin/env bash
# Level set against SIMP, patches in the plate model for both: runs, then the
# same cut / cleanup / trim / 3D evaluation for each (usm_simp_eval.py).
# Every stage takes the full-run lock in turn.   F0: mean-frequency target, Hz.
set -uo pipefail
cd "$(dirname "$0")/../.."
R=tools/field6/run_full.sh
F0=${F0:-$(tr -d '[:space:]' < results/usm_patch_F0.txt)}
lam="--patch-laminate neutral --shear-lag 0.05"
simp="--beta-max 32 --rmin-elements 3 --iterations 600 --freq-hz $F0 $lam"
ev() { $R "eval_$1" tools/field6/usm_simp_eval.py design "$1" "$2"; grep final "logs/eval_$1.log"; }
$R simp_free examples/usm_stator_simp.py $simp --outdir results/usm_simp_free
ev simp_free results/usm_simp_free/design.npz
$R usm_ls_live_full examples/usm_stator.py --loss perf --power 3 --width 0.04 --freq-tol 0.02 \
   --step-min 0.0005 --iterations 800 $lam --freq-hz "$F0" --live-edge --outdir results/usm_ls_live_full
ev ls_live results/usm_ls_live_full/design.npz
$R simp_fixed examples/usm_stator_simp.py $simp --outline-frozen --outdir results/usm_simp_fixed
ev simp_fixed results/usm_simp_fixed/design.npz
until [ -f results/usm_patch_full/design.npz ]; do sleep 30; done
ev ls_paper results/usm_patch_full/design.npz
$R simp_free_x05 examples/usm_stator_simp.py $simp --x0 0.5 --outdir results/usm_simp_free_x05
ev simp_free_x05 results/usm_simp_free_x05/design.npz
$R simp_report tools/field6/usm_simp_eval.py report; cat logs/simp_report.log
