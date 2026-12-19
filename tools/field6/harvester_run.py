"""Run ``examples/field6_apps.py`` with a different smoothed-Heaviside width.

The width of the Heaviside (``LevelSetConfig.width``, 0.08 m by default) is
the band over which the plate fades into the void.  A neck narrower than the
band is all intermediate density: a soft, light hinge that the real, cut
plate does not have.  The harvester's optimiser exploits such hinges (see
``tools/field6/harvester_baseline.py --crisp``), so this wrapper reruns it
with a narrower band.

    python tools/field6/harvester_run.py --width 0.04 -- harvester --retune 0.9 --tag _w04
    python tools/field6/harvester_run.py --power 3 -- harvester --retune 0.9 --tag _p3

``--power p`` makes the void's stiffness fall as ``xbar^p`` while its mass
stays linear, so a grey neck is soft for its weight and behaves like the
hole it becomes when the plate is cut.  Narrowing the band alone does not
help: the optimiser then makes thinner hinges.

Everything after ``--`` goes to ``examples/field6_apps.py`` unchanged.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np  # noqa: E402

import chladni_topopt.levelset.config as levelset_config  # noqa: E402
import examples.field6_apps as apps  # noqa: E402
from chladni_topopt.material import SolidVoidErsatz  # noqa: E402


def penalised(power: float):
    """``SolidVoidErsatz`` with stiffness ``e (e_void + (1 - e_void) xbar^power)``."""

    class PenalisedErsatz(SolidVoidErsatz):
        def youngs(self, xbar):
            return self.e * (self.e_void + (1.0 - self.e_void) * np.asarray(xbar) ** power)

        def d_youngs(self, xbar):
            x = np.maximum(np.asarray(xbar), 0.0)
            return self.e * (1.0 - self.e_void) * power * x ** (power - 1.0)

    return PenalisedErsatz


def main() -> None:
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=float, default=None, help="Heaviside half-width, metres")
    parser.add_argument("--power", type=float, default=1.0, help="stiffness exponent of the ersatz void")
    parser.add_argument("--step-min", type=float, default=None, help="final HJ step, metres")
    own = parser.parse_args(argv[:split])
    original = apps.build

    def build(args):
        s, config, levelset = original(args)
        changes = {} if own.width is None else {"width": own.width}
        if own.step_min is not None:
            changes["step_min"] = own.step_min
        return s, config, replace(levelset, **changes)

    apps.build = build
    if own.power != 1.0:
        levelset_config.SolidVoidErsatz = penalised(own.power)
    sys.argv = [sys.argv[0]] + argv[split + 1:]
    apps.main()


if __name__ == "__main__":
    main()
