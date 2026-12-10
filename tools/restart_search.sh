#!/bin/sh
cd "$(dirname "$0")/.."
mkdir -p results
nohup python tools/tune.py --shape t --parity --workers 4 >> results/tune_t.log 2>&1 &
