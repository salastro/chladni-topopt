from __future__ import annotations

import argparse
import json
import math
import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.stats import qmc, spearmanr

from tune import HOLES, MODE, RESULTS, SIDE_REACH, evaluate, key, score

RANGES = {
    "ls.perimeter_weight": (0.0, 0.5, False),
    "ls.hole_radius": (0.25, 0.45, False),
    "ls.step": (0.004, 0.016, True),
    "ls.smooth_length": (0.04, 0.08, False),
    "ls.width": (0.04, 0.12, False),
    "loss.kappa": (0.02, 0.1, False),
    "loss.eta_min": (0.3, 0.7, False),
}


def sample(shape: str, n: int, seed: int) -> list[dict]:
    names = list(RANGES) + (["side_reach"] if shape == "t" else [])
    unit = qmc.Sobol(d=len(names), scramble=True, seed=seed).random(n)
    rng = random.Random(seed)
    out = []
    for row in unit:
        p = {}
        for u, name in zip(row, names):
            if name == "side_reach":
                p[name] = float(round(u * SIDE_REACH[-1], 2))
                continue
            lo, hi, log = RANGES[name]
            v = math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo))) if log else lo + u * (hi - lo)
            p[name] = float(f"{v:.3g}")
        p["ls.holes"] = rng.choice(HOLES[shape])
        p["mode"] = rng.choice([MODE[shape], MODE[shape] - 1, MODE[shape] + 1])
        out.append(p)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--shape", choices=["d", "t", "u"], required=True)
    ap.add_argument("--n", type=int, default=32, help="a power of two keeps the Sobol sample balanced")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iterations", type=int, default=600)
    a = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{a.shape}.random.json"
    store = {key(r["params"]): r for r in json.loads(path.read_text())} if path.exists() else {}
    points = sample(a.shape, a.n, a.seed)
    with ThreadPoolExecutor(a.workers) as pool:
        rows = list(pool.map(lambda p: evaluate(a.shape, p, store, path, a.iterations), points))

    ok = [r for r in rows if r.get("ok")]
    s = np.array([score(r) for r in ok])
    print(f"[{a.shape}] {len(ok)}/{len(rows)} runs ok; traced % min {s.min():.1f} "
          f"q25 {np.percentile(s, 25):.1f} median {np.median(s):.1f} "
          f"q75 {np.percentile(s, 75):.1f} max {s.max():.1f}")
    best = max(ok, key=score)
    print(f"[{a.shape}] best {score(best):.1f}% with {best['params']}")
    print(f"[{a.shape}] Spearman rank correlation of each parameter with traced %:")
    for name in sorted({k for r in ok for k in r["params"]}):
        x = [r["params"][name] for r in ok]
        if len(set(x)) < 2:
            continue
        if isinstance(x[0], str):
            x = [HOLES[a.shape].index(v) for v in x]
        rho, p = spearmanr(x, s)
        print(f"    {name:22s} rho {rho:+.2f}  (p {p:.2f})")


if __name__ == "__main__":
    main()
