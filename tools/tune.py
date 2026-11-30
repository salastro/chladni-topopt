from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "tools" / "tune_results"
MIN_GAIN = 1.0

GRID = {
    "ls.perimeter_weight": [0.2, 0.0, 0.1, 0.5],
    "ls.holes": None,
    "ls.hole_radius": [0.35, 0.25, 0.45],
    "ls.step": [0.008, 0.004, 0.016],
    "ls.smooth_length": [0.057, 0.04, 0.08],
    "ls.width": [0.08, 0.04, 0.12],
    "loss.kappa": [0.05, 0.02, 0.1],
    "loss.eta_min": [0.5, 0.3, 0.7],
}
HOLES = {
    "d": ["4x5", "3x4", "5x6"],
    "t": ["5x4", "4x3", "6x5"],
    "u": ["5x4", "4x3", "6x5"],
    "hi": ["5x4", "4x3", "6x5"],
    "ts": ["5x4", "4x3", "6x5"],
    "hil": ["5x4", "4x3", "6x5"],
    "hib": ["5x4", "4x3", "6x5"],
    "hh": ["5x4", "4x3", "6x5"],
    "hi_only": ["5x4", "4x3", "6x5"],
    "hh2": ["5x4", "4x3", "6x5"],
}
MODE = {"d": 5, "t": 9, "u": 7, "hi": 7, "ts": 7, "hil": 7, "hib": 7, "hh": 7, "hi_only": 7, "hh2": 7}
SIDE_REACH = [0.0, 4.0, 8.0, 11.0]


PARITY = False


def start_point(shape: str) -> dict:
    p = {k: v[0] for k, v in GRID.items() if v}
    p["ls.holes"] = HOLES[shape][0]
    p["mode"] = MODE[shape]
    if shape == "t" and PARITY:
        p["side_mode"] = "parity"
        p["side_reach"] = 0.0
        p["ls.step_min"] = 0.001
        p["mode"] = 7
    elif shape == "hib":
        p["ls.perimeter_weight"] = 0.0
        p["ls.step_min"] = 0.001
        p["mode"] = 24
    elif shape == "t":
        p["side_reach"] = 4.0
    return p


def candidates(shape: str) -> dict[str, list]:
    g = {k: list(v) for k, v in GRID.items() if v}
    g["ls.holes"] = HOLES[shape]
    g["mode"] = [MODE[shape], MODE[shape] - 1, MODE[shape] + 1]
    if shape == "hib":
        g["mode"] = [24, 20, 28, 32]
        g["ls.step_min"] = [0.001, 0.002]
    elif shape == "t" and PARITY:
        g["mode"] = [7, 9, 10]
        g["ls.step_min"] = [0.001, 0.002, 0.0005]
    elif shape == "t":
        g["side_reach"] = SIDE_REACH
    return g


def key(params: dict) -> str:
    return json.dumps(params, sort_keys=True)


def command(shape: str, params: dict, outdir: Path, iterations: int) -> list[str]:
    cmd = [sys.executable, str(ROOT / "examples" / "levelset_letters.py"),
           "--shape", shape, "--quick", "--iterations", str(iterations),
           "--outdir", str(outdir), "--checkpoint", "0", "--resume"]
    for name, value in params.items():
        if name == "mode":
            cmd += ["--mode", str(value)]
        elif name == "side_reach":
            cmd += ["--side-reach", str(value)]
        elif name == "side_mode":
            cmd += ["--side-mode", str(value)]
        elif name == "complete_surround":
            if value:
                cmd += ["--complete-surround"]
        else:
            cmd += ["--set", f"{name}={value}"]
    return cmd


def parse(text: str) -> dict:
    m = re.search(r"traced\s+([\d.]+)%\s+stray\s+([\d.]+)\s+mean gap\s+([\d.]+) mm", text)
    c = re.search(r"converged=(\w+) after (\d+) iterations", text)
    if not (m and c):
        return {"ok": False, "tail": text[-400:]}
    return {"ok": True, "traced": float(m[1]), "stray": float(m[2]), "gap_mm": float(m[3]),
            "converged": c[1] == "True", "iterations": int(c[2])}


def evaluate(shape: str, params: dict, store: dict, path: Path, iterations: int) -> dict:
    k = key(params)
    if k in store:
        return store[k]
    scratch = Path(os.environ.get("TUNE_SCRATCH", ROOT / "tune_scratch"))
    outdir = scratch / shape / hashlib.md5(k.encode()).hexdigest()[:12]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    t0 = time.time()
    proc = subprocess.run(command(shape, params, outdir, iterations), capture_output=True,
                          text=True, env=env, cwd=ROOT)
    row = parse(proc.stdout + proc.stderr)
    row.update(params=params, seconds=round(time.time() - t0))
    store[k] = row
    path.write_text(json.dumps(list(store.values()), indent=1))
    return row


def score(row: dict) -> float:
    return row["traced"] if row.get("ok") else -1.0


def tune(shape: str, workers: int, iterations: int, max_passes: int) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / (f"{shape}.parity.json" if PARITY and shape == "t" else f"{shape}.json")
    store = {key(r["params"]): r for r in json.loads(path.read_text())} if path.exists() else {}
    best = start_point(shape)
    best_row = evaluate(shape, best, store, path, iterations)
    print(f"[{shape}] start {score(best_row):.1f}% traced", flush=True)
    for sweep in range(1, max_passes + 1):
        moved = False
        for name, values in candidates(shape).items():
            trials = [{**best, name: v} for v in values if v != best[name]]
            with ThreadPoolExecutor(workers) as pool:
                rows = list(pool.map(lambda p: evaluate(shape, p, store, path, iterations), trials))
            top = max(rows, key=score)
            line = ", ".join(f"{r['params'][name]}={score(r):.1f}" for r in rows)
            if score(top) >= score(best_row) + MIN_GAIN:
                best, best_row, moved = dict(top["params"]), top, True
                print(f"[{shape}] pass {sweep} {name}: {line} -> take {best[name]} "
                      f"({score(best_row):.1f}%)", flush=True)
            else:
                print(f"[{shape}] pass {sweep} {name}: {line} -> keep {best[name]}", flush=True)
        if not moved:
            break
    print(f"[{shape}] best {score(best_row):.1f}% traced with {best}", flush=True)
    (RESULTS / (f"{shape}.parity.best.json" if PARITY and shape == "t" else f"{shape}.best.json")).write_text(json.dumps({"params": best, **best_row}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--shape", choices=["d", "t", "u", "hi", "ts", "hil", "hib", "hh", "hi_only", "hh2"], required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--iterations", type=int, default=600)
    ap.add_argument("--max-passes", type=int, default=3)
    ap.add_argument("--parity", action="store_true", help="T only: tune the parity-side-sign loss")
    a = ap.parse_args()
    global PARITY
    PARITY = a.parity
    tune(a.shape, a.workers, a.iterations, a.max_passes)


if __name__ == "__main__":
    main()
