from __future__ import annotations

import argparse
import json
import statistics
from concurrent.futures import ThreadPoolExecutor

import tune


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--shape", choices=["d", "t", "u"], required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--side-reach", type=float, nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--side-mode", choices=["nearest", "parity"], default=None)
    a = ap.parse_args()

    path = tune.RESULTS / f"{a.shape}.noise.json"
    store = {tune.key(r["params"]): r for r in json.loads(path.read_text())} if path.exists() else {}
    base = tune.start_point(a.shape)
    if a.side_mode:
        base["side_mode"] = a.side_mode
    groups = [{"side_reach": v} for v in a.side_reach] if a.side_reach else [{}]
    trials = []
    for g in groups:
        for k in range(a.reps):
            trials.append({**base, **g, "ls.step": round(base["ls.step"] + k * 1e-5, 6)})
    with ThreadPoolExecutor(a.workers) as pool:
        rows = list(pool.map(lambda p: tune.evaluate(a.shape, p, store, path, 600), trials))

    for g in groups:
        sel = [r for r in rows if all(r["params"].get(k) == v for k, v in g.items()) and r.get("ok")]
        s = [r["traced"] for r in sel]
        label = ", ".join(f"{k}={v}" for k, v in g.items()) or "defaults"
        if s:
            sd = statistics.stdev(s) if len(s) > 1 else float("nan")
            print(f"[{a.shape}] {label}: traced {s}  mean {statistics.mean(s):.1f}  sd {sd:.1f}")


if __name__ == "__main__":
    main()
