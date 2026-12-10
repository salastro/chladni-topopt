#!/bin/sh
cd "$(dirname "$0")/.."
R=results/full_validation
mkdir -p $R
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
nohup python examples/levelset_letters.py --shape d --resume --set ls.step_min=0.001 \
  --outdir $R/val_d >> $R/val_d.log 2>&1 &
nohup python examples/levelset_letters.py --shape u --resume \
  --set ls.perimeter_weight=0.0 --set ls.step=0.016 --set ls.width=0.04 \
  --outdir $R/val_u >> $R/val_u.log 2>&1 &
nohup python examples/levelset_letters.py --shape ts --resume --mode 7 --side-mode parity \
  --set ls.perimeter_weight=0.0 --set ls.hole_radius=0.45 --set ls.smooth_length=0.04 \
  --set ls.step_min=0.001 --set ls.symmetric=true --set ls.slot_extensions=true --set ls.slot_start=0.24 \
  --outdir $R/val_ts >> $R/val_ts.log 2>&1 &
