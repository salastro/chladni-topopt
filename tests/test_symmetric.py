from __future__ import annotations

import argparse

import numpy as np

from chladni_topopt.levelset import build_levelset_problem
from chladni_topopt.levelset.initial import mirror_nodes
from chladni_topopt.mesh import StructuredQuadMesh
from examples.levelset_letters import build_config


def test_mirror_is_an_involution_that_flips_x():
    mesh = StructuredQuadMesh(lx=2.4, ly=2.0, nx=24, ny=20)
    m = mirror_nodes(mesh)
    xy = mesh.node_coords()
    assert (m[m] == np.arange(len(m))).all()
    np.testing.assert_allclose(xy[m, 0], 2.4 - xy[:, 0], atol=1e-9)
    np.testing.assert_allclose(xy[m, 1], xy[:, 1], atol=1e-9)


def test_symmetric_run_stays_symmetric():
    args = argparse.Namespace(
        shape="ts", quick=True, mode=None, iterations=3, holes=None, perimeter_weight=0.0,
        live_edge=False, no_protect=False, domain_margin=0.3, loss="signed", vstar=None,
        solver="auto", outdir=None, checkpoint=0, update="hj", set=["ls.symmetric=true"],
        side_reach=0.0, band_elements=None, resume=False, side_mode="parity", complete_surround=False,
    )
    config, levelset = build_config(args)
    config = config.coarsen(2)
    problem = build_levelset_problem(config, levelset, verbose=False)
    problem.driver.max_iterations = 3
    result = problem.run()
    mirror = mirror_nodes(problem.mesh)
    np.testing.assert_allclose(result.x, result.x[mirror], atol=1e-9)
