#!/usr/bin/env bash
# Performance-loss stator at full resolution, with the operating frequency
# held: run, cut-check, one defect-correction round on both the split and the
# mean frequency, cut-check, then score against the notch baseline.  Each
# stage takes the full-run lock in turn (tools/field6/run_full.sh).
#
#   tools/field6/usm_perf_pipeline.sh [target cut frequency in Hz, default 158.4]
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=/home/salastro/Documents/Research/eigenmodes/code/.venv-nix/bin/python
R=tools/field6/run_full.sh
F_CUT=${1:-158.4}          # the best notch design's operating frequency
F0=$(python3 -c "print($F_CUT / 1.03)")   # first guess: cutting adds about 3 %
common="--loss perf --power 3 --width 0.04 --freq-tol 0.02"

$R usm_perf2_full examples/usm_stator.py $common --step-min 0.0005 --freq-hz "$F0" \
   --iterations 800 --outdir results/usm_perf2_full
OMP_NUM_THREADS=4 $PY tools/field6/usm_crisp.py --power=3 results/usm_perf2_full | grep -v Warn

# Biases measured on this design: split (as a fraction) and mean frequency (ratio).
read split_target f1 < <(python3 - "$F_CUT" <<'EOF'
import json, sys
f_cut = float(sys.argv[1])
r = json.load(open("results/usm_crisp.json"))["usm_perf2_full"]
sm, cr = r["smooth"], r["crisp"]
bias = (cr["split_percent"] - sm["split_percent"]) / 100.0
mean = lambda x: 0.5 * (x["A"]["freq_hz"] + x["B"]["freq_hz"])
ratio = mean(cr) / mean(sm)
print(-bias, f_cut / ratio)
EOF
)
echo "split target $split_target; model frequency target $f1 Hz"

$R usm_perf2_dc1 examples/usm_stator.py $common --step-min 0.0003 --step 0.001 \
   --freq-hz "$f1" --split 0.002 --split-target "$split_target" --iterations 300 \
   --init results/usm_perf2_full/design.npz --outdir results/usm_perf2_dc1
OMP_NUM_THREADS=4 $PY tools/field6/usm_crisp.py --power=3 results/usm_perf2_dc1 | grep -v Warn
$R usm_perf2_score tools/field6/usm_slot_baseline.py --score-designs \
   results/usm_perf2_full/design.npz results/usm_perf2_dc1/design.npz
grep -v Warn logs/usm_perf2_score.log
