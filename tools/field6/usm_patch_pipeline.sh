#!/usr/bin/env bash
# Stator runs checked as built: the main run, other starting hole grids, and
# one-change ablations.  Every stage takes the full-run lock in turn
# (run_full.sh); each run is followed by tools/field6/usm_patch_check.py
# (plate model as cut, 2D trim sweep, 3D with PZT patches as cut and trimmed).
#
#   MODEL=paper    F0=153.8           tools/field6/usm_patch_pipeline.sh starts|ablations
#   MODEL=laminate F0=... LAG=0.05    tools/field6/usm_patch_pipeline.sh main|starts|ablations
#
# MODEL=paper:    the paper's plate model (bare plate under the patches);
#                 runs go to results/usm_paper_*.
# MODEL=laminate: patches bonded into the plate model with shear-lag edge
#                 losses (LAG, model scale, tools/field6/usm_patch_calibrate.py);
#                 runs go to results/usm_patch_* and results/usm_abl_*.
# F0: mean frequency the smooth model is held at (the paper's run: 153.8 Hz).
# starts:    hole grids 4x4, 6x5, 5x5 (the main run uses 5x4)
# ablations: nodal-line objective; no frequency constraint; linear stiffness
set -euo pipefail
cd "$(dirname "$0")/../.."
R=tools/field6/run_full.sh
MODEL=${MODEL:-paper}
F0=${F0:?set F0}
if [ "$MODEL" = laminate ]; then
    LAG=${LAG:?set LAG}
    lam="--patch-laminate neutral --shear-lag $LAG"
    check="--laminate neutral --shear-lag $LAG"
    pre=usm_patch; abl=usm_abl
else
    lam=""
    check="--laminate off"
    pre=usm_paper; abl=usm_paper_abl
fi
common="--power 3 --width 0.04 --freq-tol 0.02 --step-min 0.0005 --iterations 800 $lam"

run() {  # name, extra args...
    local name=$1; shift
    $R "$name" examples/usm_stator.py "$@" --outdir "results/$name"
    $R "check_$name" tools/field6/usm_patch_check.py "results/$name" $check
    grep -v Warn "logs/check_$name.log" | tail -1
}

case "${1:-main}" in
main)
    run "${pre}_full" --loss perf $common --freq-hz "$F0" ;;
starts)
    for g in "4 4" "6 5" "5 5"; do
        run "${pre}_start_${g/ /x}" --loss perf $common --freq-hz "$F0" --holes $g
    done ;;
ablations)
    run "${abl}_nodal_full" --loss pattern $common
    run "${abl}_nofreq_full" --loss perf $common
    run "${abl}_linear_full" --loss perf ${common/--power 3/--power 1} --freq-hz "$F0" ;;
esac
