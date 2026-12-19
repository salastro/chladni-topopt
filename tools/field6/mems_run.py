"""Run ``examples/mems_anchor.py`` with the void stiffness penalised as ``xbar^power``
and, optionally, a narrower smoothed-Heaviside band (``--width``, metres).

Same patch as :mod:`tools.field6.harvester_run`: mass stays linear in the
density, stiffness falls as ``xbar^p``, so a grey neck is soft for its weight
and behaves like the hole it becomes when the plate is cut.

    python tools/field6/mems_run.py --power 3 -- --anchors midsides --quick
    python tools/field6/mems_run.py --power 3 --width 0.04 -- --anchors midsides

At full resolution the default 0.08 m band is four elements wide on each side;
features thinner than the band are all grey and do not survive a cut.
"""

from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import chladni_topopt.levelset.config as levelset_config  # noqa: E402
from dataclasses import replace  # noqa: E402

import chladni_topopt.levelset as levelset_pkg  # noqa: E402
from harvester_run import penalised  # noqa: E402

argv = sys.argv[1:]
split = argv.index("--") if "--" in argv else len(argv)
parser = argparse.ArgumentParser()
parser.add_argument("--power", type=float, default=3.0)
parser.add_argument("--width", type=float, default=None, help="Heaviside half-width, metres")
own = parser.parse_args(argv[:split])
if own.power != 1.0:
    levelset_config.SolidVoidErsatz = penalised(own.power)
if own.width is not None:
    original = levelset_pkg.build_levelset_problem

    def build_levelset_problem(config, levelset, *a, **kw):
        return original(config, replace(levelset, width=own.width), *a, **kw)

    # examples/mems_anchor.py imports the name from the package when it runs.
    levelset_pkg.build_levelset_problem = build_levelset_problem
sys.argv = [str(root / "examples/mems_anchor.py")] + argv[split + 1:]
runpy.run_path(sys.argv[0], run_name="__main__")
