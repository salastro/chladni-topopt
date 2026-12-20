"""Hyperparameter tuning of the density-based (SIMP) stator baseline, equal budget.

Budget (the same as the level-set method's): 30 configurations, Latin
hypercube with seed 2027, screened at quick (half) resolution for 600
iterations, at most two at a time; 5 selected for full resolution (the 3
best feasible plus 2 more drawn at random, seed 2027, from the other
feasible ones; filled with the least-violating if fewer than 5 are
feasible); each full design checked with tools/field6/usm_check_design.py.

Sampled: density filter radius 1.5-4 elements, final projection sharpness
4-12, continuation period 30-90 iterations, MMA move limit 0.02-0.1,
starting density 0.5-0.9.  Everything else is the paper's problem.

The screening score is the absolute model output per volt, P_A * P_B, of
the best feasible iterate (the run's own ``perf`` is relative to its start,
which differs with the starting density).

    python tools/field6/usm_hpo_simp.py screen     # 30 quick runs
    python tools/field6/usm_hpo_simp.py select     # pick 5
    python tools/field6/usm_hpo_simp.py full       # 5 full runs, via run_full.sh
    python tools/field6/usm_hpo_simp.py check      # checks, via run_full.sh
    python tools/field6/usm_hpo_simp.py summary    # results/hpo/density_summary.json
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
RUN_FULL = str(ROOT / "tools/field6/run_full.sh")
OUT = ROOT / "results" / "hpo"
QUICK = OUT / "simp_quick"
FULL = OUT / "simp_full"
SEED = 2027
N = 30


def configs():
    from scipy.stats import qmc
    u = qmc.LatinHypercube(d=5, seed=SEED).random(N)
    out = []
    for k, (a, b, c, d, e) in enumerate(u):
        out.append(dict(k=k,
                        rmin_elements=float(round(1.5 + 2.5 * a, 3)),
                        beta_max=float(round(4.0 + 8.0 * b, 3)),
                        beta_interval=int(round(30 + 60 * c)),
                        move=float(round(0.02 + 0.08 * d, 4)),
                        x0=float(round(0.5 + 0.4 * e, 3))))
    return out


def args_of(cfg):
    return ["--rmin-elements", str(cfg["rmin_elements"]), "--beta-max", str(cfg["beta_max"]),
            "--beta-interval", str(cfg["beta_interval"]), "--move", str(cfg["move"]),
            "--x0", str(cfg["x0"])]


def run_quick(cfg):
    d = QUICK / f"q{cfg['k']:02d}"
    if (d / "summary.json").exists():
        return cfg["k"], 0
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps(cfg))
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    with open(d / "run.log", "w") as log:
        r = subprocess.run([PY, "examples/usm_stator_simp.py", "--quick", "--iterations", "600",
                            *args_of(cfg), "--outdir", str(d)], cwd=ROOT, env=env,
                           stdout=log, stderr=subprocess.STDOUT)
    return cfg["k"], r.returncode


def model_score(run_dir: Path, quick: bool):
    """Absolute P_A * P_B of the saved state, and the summary."""
    sys.path.insert(0, str(ROOT))
    from chladni_topopt.config import MeshConfig
    from chladni_topopt.usm import StatorGeometry, StatorPerformanceFormulation

    s = json.loads((run_dir / "summary.json").read_text())
    d = np.load(run_dir / "design.npz")
    g = StatorGeometry()
    n = 2 if quick else 1
    mesh = MeshConfig(lx=g.lx, ly=g.ly, nx=120 // n, ny=100 // n, thickness=0.2).build()
    f = StatorPerformanceFormulation(mesh=mesh, geometry=g)
    base = f._base
    P = []
    for phi, fr, w, dof in ((d["phi_a"], s["freq_A"], base._patch_w[0], base._tip_w),
                            (d["phi_b"], s["freq_B"], base._patch_w[1], base._tip_tx)):
        Q, _, _, _ = f._charge(w, phi)
        lam = (2 * np.pi * fr) ** 2
        P.append(abs(Q * phi[dof]) / lam)
    viol = float(max(0.0, max(s["constraints"].values())))
    feasible = s["best_feasible_iteration"] is not None
    return dict(score=P[0] * P[1], P_A=P[0], P_B=P[1], feasible=feasible, max_violation=viol,
                split=100 * (s["freq_B"] - s["freq_A"]) / (0.5 * (s["freq_A"] + s["freq_B"])),
                mean_freq=0.5 * (s["freq_A"] + s["freq_B"]), solid=s["solid_fraction"],
                grey=s["grey_fraction"], best_it=s["best_feasible_iteration"])


def screen():
    cfgs = configs()
    with ThreadPoolExecutor(2) as ex:
        for k, rc in ex.map(run_quick, cfgs):
            print(f"q{k:02d} exit {rc}", flush=True)


def collect():
    rows = []
    for cfg in configs():
        d = QUICK / f"q{cfg['k']:02d}"
        row = dict(config=cfg)
        try:
            row.update(model_score(d, quick=True))
        except Exception as exc:  # noqa: BLE001
            row.update(failed=True, error=str(exc)[:200])
        rows.append(row)
    return rows


def select():
    rows = collect()
    ok = [r for r in rows if r.get("feasible")]
    ok.sort(key=lambda r: -r["score"])
    chosen = ok[:3]
    rest = ok[3:]
    rng = np.random.default_rng(SEED)
    if len(rest) >= 2:
        idx = rng.choice(len(rest), 2, replace=False)
        chosen += [rest[i] for i in sorted(idx)]
    else:
        chosen += rest
    if len(chosen) < 5:
        bad = [r for r in rows if not r.get("feasible") and not r.get("failed")]
        bad.sort(key=lambda r: r["max_violation"])
        chosen += bad[:5 - len(chosen)]
    sel = [dict(rank=i, why="top3" if i < 3 else "random", quick_score=r.get("score"), feasible=bool(r.get("feasible")), **r["config"])
           for i, r in enumerate(chosen)]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "simp_selected.json").write_text(json.dumps(sel, indent=1))
    print(f"{len(ok)}/{len(rows)} feasible, {sum(1 for r in rows if r.get('failed'))} failed")
    for s in sel:
        print(s)


def full():
    sel = json.loads((OUT / "simp_selected.json").read_text())
    for i, s in enumerate(sel):
        d = FULL / f"sd_{i}"
        if (d / "summary.json").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        cfg = {k: s[k] for k in ("k", "rmin_elements", "beta_max", "beta_interval", "move", "x0")}
        (d / "config.json").write_text(json.dumps(cfg))
        r = subprocess.run([RUN_FULL, f"hpo_simp_full_{i}", "examples/usm_stator_simp.py",
                            "--iterations", "800", *args_of(cfg), "--outdir", str(d)], cwd=ROOT)
        print(f"sd_{i} exit {r.returncode}", flush=True)


def check():
    jobs = [("ref_simp", ROOT / "results/usm_simp_full/design.npz", None)]
    sel = json.loads((OUT / "simp_selected.json").read_text())
    for i in range(len(sel)):
        d = FULL / f"sd_{i}"
        jobs.append((f"sd_{i}", d / "design.npz", d / "config.json"))
    for name, path, cfg in jobs:
        if (OUT / name / "check.json").exists() or not path.exists():
            continue
        cmd = [RUN_FULL, f"check_{name}", "tools/field6/usm_check_design.py", str(path),
               "--name", name, "--method", "density"]
        if cfg is not None:
            cmd += ["--config", str(cfg)]
        r = subprocess.run(cmd, cwd=ROOT)
        print(f"{name} exit {r.returncode}", flush=True)


def summary():
    rows = collect()
    sel = json.loads((OUT / "simp_selected.json").read_text())
    full_rows = []
    for i, s in enumerate(sel):
        d = FULL / f"sd_{i}"
        fr = dict(name=f"sd_{i}", selection=s)
        try:
            fr["full_model"] = model_score(d, quick=False)
        except Exception as exc:  # noqa: BLE001
            fr["full_model"] = dict(failed=True, error=str(exc)[:200])
        c = OUT / f"sd_{i}" / "check.json"
        fr["check"] = json.loads(c.read_text()) if c.exists() else None
        full_rows.append(fr)
    ref = OUT / "ref_simp" / "check.json"
    out = dict(method="density", budget=dict(configs=N, quick_iterations=600, full=len(sel),
                                             full_iterations=800, seed=SEED),
               screening=rows, selected=sel, full=full_rows,
               reference=json.loads(ref.read_text()) if ref.exists() else None)
    (OUT / "density_summary.json").write_text(json.dumps(out, indent=1, default=float))
    print("wrote", OUT / "density_summary.json")


if __name__ == "__main__":
    {"screen": screen, "select": select, "full": full, "check": check, "summary": summary}[sys.argv[1]]()
