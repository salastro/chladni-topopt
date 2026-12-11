"""Run a quick level-set design and record Phi, the design and the mode at every iteration.

    LETTER=d python tools/levelset_video/record.py        # also s_norm, u_paper

Uses the paper's settings on the quick mesh. Writes results/levelset_video/
frames{_LETTER}.npz and the run itself to results/levelset_video/run{_LETTER}/;
render.py turns them into a video.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]   # the repository
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results/levelset_video"
OUT.mkdir(parents=True, exist_ok=True)
import numpy as np
import os
LETTER = os.environ.get("LETTER", "d")
MODE = {"d": [], "s_norm": ["--mode", "9"], "u_paper": ["--mode", "10"]}[LETTER]
TAG = "" if LETTER == "d" else "_" + LETTER
sys.argv = ["x", "--shape", LETTER, *MODE, "--quick", "--live-edge", "--domain-margin", "0", "--tol", "1e-4",
            "--iterations", "800", "--loss", "signed", "--solver", "pardiso", "--checkpoint", "0",
            "--outdir", str(OUT / f"run{TAG}")]
import examples.levelset_letters as L

frames = {"phi": [], "xbar": [], "w": [], "obj": [], "freq": []}
orig = L.build_levelset_problem

def build(*a, **k):
    pb = orig(*a, **k)
    def rec(it, state, responses, history):
        frames["phi"].append(np.array(state.design.x, dtype=np.float32))
        frames["xbar"].append(np.array(state.design.xbar, dtype=np.float32))
        frames["w"].append(np.array(state.modes[0].phi_full[0::3], dtype=np.float32))
        frames["obj"].append(responses.objective)
        frames["freq"].append(state.modes[0].frequency)
    pb.driver.callbacks = list(pb.driver.callbacks) + [rec]
    return pb

L.build_levelset_problem = build
L.main()
np.savez_compressed(OUT / f"frames{TAG}.npz", **{k: np.array(v) for k, v in frames.items()})
print("frames", len(frames["phi"]))
