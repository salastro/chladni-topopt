"""Shared by the usm_patch_* scripts: the plate model with laminated patches.

``usm_slot_baseline`` evaluates crisp designs on the bare plate; this swaps
its assembler for one whose patch elements carry the bonded PZT-5A layer
(:class:`chladni_topopt.usm.PatchLaminate`), so every helper built on it
(``evaluate``, ``perf_eval``, ``usm_3d.refs_2d``) sees the laminate too.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import usm_slot_baseline as base  # noqa: E402

from chladni_topopt.usm import (  # noqa: E402
    PatchLaminate,
    StatorFormulation,
    laminated_assembler,
    patch_elements,
)

PATCH_T = 0.05  # model scale, as in usm_3d.py


def use_laminate(reference: str | None, thickness: float = PATCH_T, efficiency: float = 1.0,
                 shear_lag: float | None = None) -> None:
    """``None``/``"off"``: bare plate; ``"neutral"`` or ``"plate"``: laminated patches.

    With ``shear_lag`` the patch charge takes the same edge losses as the
    laminate's stiffness (``StatorFormulation.charge_efficiency``).
    """
    if not base._ctx:
        base._init()
    ctx = base._ctx
    ctx.setdefault("asm_bare", ctx["asm"])
    ctx.setdefault("form_bare", ctx["form"])
    ctx["form"] = ctx["form_bare"]
    if reference in (None, "off"):
        ctx["asm"] = ctx["asm_bare"]
        return
    lam = PatchLaminate(thickness=thickness, reference=reference, efficiency=efficiency,
                        shear_lag=shear_lag)
    ctx["asm"] = laminated_assembler(
        ctx["asm_bare"], patch_elements(ctx["mesh"], ctx["geom"]), lam, base.E, base.RHO, ctx["geom"],
    )
    if shear_lag is not None:
        ctx["form"] = StatorFormulation(mesh=ctx["mesh"], geometry=ctx["geom"],
                                        charge_efficiency=lam.efficiencies(ctx["mesh"], ctx["geom"]))
