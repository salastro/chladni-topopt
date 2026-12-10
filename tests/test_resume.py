from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pytest

from chladni_topopt.config import (
    FilterConfig,
    MeshConfig,
    OptimizerConfig,
    ProblemConfig,
    TargetConfig,
    build_problem,
)
from chladni_topopt.driver import WindowedConvergence
from chladni_topopt.formulations import ConstraintFormulation
from chladni_topopt.levelset import build_levelset_problem
from examples.levelset_letters import build_config
from examples.shapes import letter_d


def _problem(iterations: int, state_path: Path | None, extra=()):
    args = argparse.Namespace(
        shape="d", quick=True, mode=None, iterations=iterations, holes=None,
        perimeter_weight=0.2, live_edge=False, no_protect=False, domain_margin=0.3,
        loss="signed", vstar=None, solver="auto", outdir=None, checkpoint=0,
        update="hj", set=list(extra), side_reach=0.0, band_elements=None, resume=False,
        side_mode="nearest", complete_surround=False,
    )
    config, levelset = build_config(args)
    config = config.coarsen(2)
    problem = build_levelset_problem(config, levelset, verbose=False)
    problem.driver.max_iterations = iterations
    problem.driver.state_path = state_path
    problem.driver.save_every = 1
    return problem


def _objectives(result) -> np.ndarray:
    return np.array([r.objective for r in result.history.records])


class _Stop(Exception):
    pass


def _stop_at(iteration: int):
    def callback(it, state, responses, history):
        if it == iteration:
            raise _Stop
    return callback


def test_resume_matches_uninterrupted(tmp_path):
    straight = _problem(8, None).run()

    state = tmp_path / "state.pkl"
    _problem(4, state).run()
    assert state.exists()
    resumed = _problem(8, state).run()

    a = _objectives(straight)
    b = _objectives(resumed)
    assert len(a) == len(b) == 8
    np.testing.assert_allclose(b, a, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(resumed.x, straight.x, rtol=1e-6, atol=1e-8)


def test_finished_state_is_discarded_not_restored(tmp_path):
    state = tmp_path / "state.pkl"
    first = _problem(6, state).run()
    assert state.exists()
    again = _problem(6, state).run()
    a = _objectives(first)
    b = _objectives(again)
    assert len(b) == 6
    np.testing.assert_allclose(b, a, rtol=1e-8, atol=1e-10)


def test_resume_with_changed_settings_is_refused(tmp_path):
    state = tmp_path / "state.pkl"
    _problem(3, state).run()
    changed = _problem(6, state, extra=["ls.perimeter_weight=0.1"])
    with pytest.raises(ValueError, match="different settings"):
        changed.run()
    assert state.exists()


def test_lower_limit_keeps_an_unfinished_checkpoint(tmp_path):
    state = tmp_path / "state.pkl"
    interrupted = _problem(8, state)
    interrupted.driver.callbacks = [_stop_at(5)]
    with pytest.raises(_Stop):
        interrupted.run()
    with open(state, "rb") as fh:
        assert pickle.load(fh)["next_it"] == 5

    with pytest.raises(ValueError, match="unfinished run"):
        _problem(3, state).run()
    assert state.exists()

    straight = _problem(8, None).run()
    resumed = _problem(8, state).run()
    np.testing.assert_allclose(_objectives(resumed), _objectives(straight), rtol=1e-8, atol=1e-10)


def test_early_convergence_counts_as_finished(tmp_path):
    def converging(iterations, path):
        problem = _problem(iterations, path)
        problem.driver.convergence = WindowedConvergence(window=1, tol=1e9, feasibility_tol=1e9)
        return problem

    state = tmp_path / "state.pkl"
    first = converging(8, state).run()
    assert first.converged
    assert first.iterations < 8
    with open(state, "rb") as fh:
        assert pickle.load(fh)["converged"]

    again = converging(8, state).run()
    assert again.iterations == first.iterations
    np.testing.assert_allclose(_objectives(again), _objectives(first), rtol=1e-8, atol=1e-10)


def _density(iterations: int, state_path: Path | None):
    config = ProblemConfig(
        targets=[TargetConfig(loops=letter_d(1.0, 1.2, 1.0, 1.2), mode_index=4)],
        mesh=MeshConfig(nx=100, ny=120),
        filter=FilterConfig(beta_interval=2),
        optimizer=OptimizerConfig(max_iterations=iterations),
        formulation=ConstraintFormulation(),
        n_modes=8,
    ).coarsen(4)
    problem = build_problem(config, verbose=False)
    problem.driver.max_iterations = iterations
    problem.driver.state_path = state_path
    problem.driver.save_every = 1
    return problem


def test_density_resume_carries_beta_into_the_analysis(tmp_path):
    straight = _density(7, None).run()

    state = tmp_path / "state.pkl"
    _density(3, state).run()
    resumed_problem = _density(7, state)
    resumed = resumed_problem.run()

    betas = [r.beta for r in resumed.history.records]
    assert betas == [r.beta for r in straight.history.records]
    assert max(betas) > 1.0
    assert resumed_problem.analysis.projection.beta == resumed_problem.driver.continuation.beta
    np.testing.assert_allclose(_objectives(resumed), _objectives(straight), rtol=1e-8, atol=1e-10)
