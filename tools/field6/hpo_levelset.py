"""Hyperparameter search for the level-set stator, with the same budget as the
density-based search (tools/field6/hpo_simp*.py): 30 quick screens, 5 full runs.

    python tools/field6/hpo_levelset.py screen      # 30 quick runs, 2 at a time
    python tools/field6/hpo_levelset.py select      # 3 best feasible + 2 random feasible
    python tools/field6/hpo_levelset.py full        # full runs + checks, through the lock
    python tools/field6/hpo_levelset.py summarize   # results/hpo/levelset_summary.json

The problem is fixed (performance loss, E ~ xbar^3, model frequency target
153.8 Hz +- 2 %, split 0.5 %, patch and support conditions); only the
method's own settings are sampled, by a Latin hypercube with seed 2027.
Screening score: the run's final absolute P_A * P_B (summary "perf_abs"),
among runs whose final constraints all hold.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PY = "/home/salastro/Documents/Research/eigenmodes/code/.venv-nix/bin/python"
OUT = ROOT / "results" / "hpo"
SEED, N, N_FULL = 2027, 30, 5
FIXED = ["--loss", "perf", "--power", "3", "--freq-hz", "153.8", "--freq-tol", "0.02",
         "--split", "0.005"]


def sample():
    rng = np.random.default_rng(SEED)

    def lhs():
        return (rng.permutation(N) + rng.random(N)) / N

    u = {k: lhs() for k in ("live", "nx", "ny", "radius", "step", "step_min",
                             "perim", "width", "smooth")}
    cfgs = []
    for i in range(N):
        cfgs.append({
            "id": i,
            "live_edge": bool(u["live"][i] >= 0.5),
            "holes": [int(4 + np.floor(u["nx"][i] * 5)), int(3 + np.floor(u["ny"][i] * 4))],
            "hole_radius": round(0.25 + 0.20 * u["radius"][i], 4),
            "step": round(0.004 + 0.008 * u["step"][i], 5),
            "step_min": round(0.0003 + 0.0007 * u["step_min"][i], 6),
            "perimeter_weight": round(0.4 * u["perim"][i], 4),
            "width": round(0.04 + 0.02 * u["width"][i], 4),
            "smooth_length": round(0.04 + 0.04 * u["smooth"][i], 4),
        })
    return cfgs


def args_for(c):
    a = FIXED + ["--holes", str(c["holes"][0]), str(c["holes"][1]),
                 "--hole-radius", str(c["hole_radius"]), "--step", str(c["step"]),
                 "--step-min", str(c["step_min"]), "--perimeter-weight", str(c["perimeter_weight"]),
                 "--width", str(c["width"]), "--smooth-length", str(c["smooth_length"])]
    return a + (["--live-edge"] if c["live_edge"] else [])


def quick_dir(c):
    return ROOT / "results" / f"hpo_ls_q{c['id']:02d}"


def run_quick(c):
    d = quick_dir(c)
    if (d / "summary.json").exists():
        return
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps(c, indent=1))
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    with open(d / "run.log", "w") as log:
        subprocess.run([PY, "examples/usm_stator.py", "--quick", "--iterations", "600",
                        "--outdir", str(d)] + args_for(c), cwd=ROOT, env=env,
                       stdout=log, stderr=subprocess.STDOUT)


def metrics(d):
    p = d / "summary.json"
    if not p.exists():
        return {"ok": False, "error": "no summary"}
    s = json.loads(p.read_text())
    cons = s["constraints"]
    viol = max(0.0, max(cons.values()))
    f = s["final"]
    return {"ok": True, "feasible": viol <= 1e-3, "violation": viol,
            "area": s.get("perf_abs", {}).get("area"),
            "split": f["split_percent"],
            "f_mean": 0.5 * (f["mode_A"]["frequency_hz"] + f["mode_B"]["frequency_hz"]),
            "converged": s["converged"], "holes_final": f["holes"],
            "solid": f["solid_fraction"]}


def screen():
    cfgs = sample()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "levelset_configs.json").write_text(json.dumps(cfgs, indent=1))
    with ThreadPoolExecutor(2) as ex:
        list(ex.map(run_quick, cfgs))


def select():
    cfgs = sample()
    rows = [dict(c, quick=metrics(quick_dir(c))) for c in cfgs]
    feas = [r for r in rows if r["quick"].get("feasible") and r["quick"].get("area")]
    feas.sort(key=lambda r: -r["quick"]["area"])
    chosen = feas[:3]
    rest = feas[3:]
    rng = np.random.default_rng(SEED)
    if len(rest) >= 2:
        chosen += [rest[i] for i in rng.choice(len(rest), 2, replace=False)]
    else:
        chosen += rest
        others = [r for r in rows if r not in chosen and r["quick"].get("ok") and r["quick"].get("area")]
        others.sort(key=lambda r: r["quick"]["violation"])
        chosen += others[:N_FULL - len(chosen)]
    sel = {"screen": rows, "selected": [r["id"] for r in chosen],
           "selected_reason": ["top-3 feasible"] * min(3, len(feas)) + ["random feasible / least violating"] * (len(chosen) - min(3, len(feas)))}
    (OUT / "levelset_selection.json").write_text(json.dumps(sel, indent=1))
    print("feasible", len(feas), "of", len(rows), "selected", sel["selected"])


def full():
    sel = json.loads((OUT / "levelset_selection.json").read_text())
    cfgs = {c["id"]: c for c in sample()}
    for k, i in enumerate(sel["selected"]):
        c = cfgs[i]
        run = f"hpo_ls_full{k}"
        d = ROOT / "results" / run
        if not (d / "design.npz").exists():
            subprocess.run(["tools/field6/run_full.sh", f"hpo_ls_full{k}", "examples/usm_stator.py",
                            "--iterations", "800", "--outdir", str(d)] + args_for(c),
                           cwd=ROOT, check=True)
        (d / "config.json").write_text(json.dumps(c, indent=1))
        if not (OUT / f"ls_{k}" / "check.json").exists():
            subprocess.run(["tools/field6/run_full.sh", f"check_ls_{k}", "tools/field6/usm_check_design.py",
                            str(d / "design.npz"), "--name", f"ls_{k}", "--method", "levelset",
                            "--config", str(d / "config.json")], cwd=ROOT, check=True)


def summarize():
    sel = json.loads((OUT / "levelset_selection.json").read_text())
    checks = []
    for k, i in enumerate(sel["selected"]):
        p = OUT / f"ls_{k}" / "check.json"
        full_s = ROOT / "results" / f"hpo_ls_full{k}"
        checks.append({"k": k, "config_id": i, "full_model": metrics(full_s),
                       "check": json.loads(p.read_text()) if p.exists() else None})
    ref = OUT / "ref_ours" / "check.json"
    summ = {"budget": {"screen": N, "iterations_quick": 600, "full": N_FULL, "iterations_full": 800,
                       "seed": SEED},
            "screen": sel["screen"], "selected": sel["selected"], "checks": checks,
            "reference_paper_design": json.loads(ref.read_text()) if ref.exists() else None}
    (OUT / "levelset_summary.json").write_text(json.dumps(summ, indent=1, default=float))
    for c in checks:
        if c["check"]:
            f = c["check"]["final"]
            print(f"ls_{c['k']} (cfg {c['config_id']}): 3D split {f['split']:+.2f}% "
                  f"{'matched' if f['matched'] else 'NOT matched'}  per volt x{f['area_rel']:.2f}  "
                  f"per stress x{f['stress_rel']:.2f}  link {c['check']['link'].get('narrowest_link_elements')}")


if __name__ == "__main__":
    {"screen": screen, "select": select, "full": full, "summarize": summarize}[sys.argv[1]]()
