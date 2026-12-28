#!/usr/bin/env bash
cd "$(dirname "$0")/../.."  # repository root; set GMSH first
export OMP_NUM_THREADS=10
s() { ../../../.venv-nix/bin/python tools/field6/usm_stress.py "$@" --h 0.01 --nz 4 --rounds 1 2>&1 | grep -v Warn; }
s notch_round1; s slits_round --r 0.009; s ls; s simp_thick
