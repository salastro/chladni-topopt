#!/usr/bin/env bash
# Level set against SIMP with the patches in the plate model, then a free
# outline, then five starts each.  Rules: results/next/RULES.md.
set -uo pipefail
cd "$(dirname "$0")/../.."
R=tools/field6/run_full.sh
lam="--patch-laminate neutral --shear-lag 0.05"
ls_="--loss perf --power 3 --width 0.04 --freq-tol 0.02 --step-min 0.0005 --iterations 800 --freq-hz 153.1 $lam"
simp="--beta-max 32 --rmin-elements 3 --iterations 600 --freq-hz 163 $lam"
go() {  # name, script, args...
    local n=$1; shift
    [ -f "results/next/$n/design.npz" ] || $R "next_$n" "$@" --outdir "results/next/$n" || { echo "$n FAILED run"; return; }
    [ -f "results/metrics/simp_next_$n.json" ] || $R "eval_next_$n" tools/field6/usm_simp_eval.py design "next_$n" "results/next/$n/design.npz" || echo "$n FAILED eval"
    echo "== $n"; grep final "logs/eval_next_$n.log"
}
L=examples/usm_stator.py; S=examples/usm_stator_simp.py
go ls_fixed_5x4 $L $ls_ --holes 5 4
go simp_fixed_72 $S $simp --x0 0.72 --outline-frozen
go ls_free_5x4 $L $ls_ --holes 5 4 --live-edge
go simp_free_72 $S $simp --x0 0.72
# push and drag start in the other order on these grids
sw="--push-mode 7 --drag-mode 6 --live-edge"
go ls_free_4x4 $L $ls_ --holes 4 4 $sw
go simp_free_50 $S $simp --x0 0.5
go ls_free_6x5 $L $ls_ --holes 6 5 $sw
go simp_free_60 $S $simp --x0 0.6
go ls_free_5x5 $L $ls_ --holes 5 5 $sw
go simp_free_80 $S $simp --x0 0.8
go ls_free_7x6 $L $ls_ --holes 7 6 $sw
go simp_free_90 $S $simp --x0 0.9
