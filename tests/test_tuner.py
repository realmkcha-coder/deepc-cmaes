import csv
import math

import numpy as np
import pytest

from deepc_cmaes import CMAESTuner, Param, SearchSpace, StopCriteria, StopReason, evaluate


def space2():
    return SearchSpace([Param('a', 1.0, 1e-4, 1e4), Param('b', 1.0, 1e-4, 1e4)])


def log_sphere(params):
    """Minimum 0 at a = 10, b = 0.1."""
    return (math.log(params['a']) - math.log(10)) ** 2 + (math.log(params['b']) - math.log(0.1)) ** 2


def test_run_converges_on_log_sphere():
    stop = StopCriteria(max_generations=200, flat_tol=None, patience=None, min_std=1e-3)
    result = CMAESTuner(space2(), log_sphere, seed=3, stop=stop, verbose=False).run()
    assert result.stop_reason == StopReason.MIN_STD
    assert result.best_params['a'] == pytest.approx(10, rel=1e-2)
    assert result.best_params['b'] == pytest.approx(0.1, rel=1e-2)
    assert result.evaluations == result.generations * 6  # pycma default popsize for n = 2


def test_ask_tell_matches_run_and_parallel():
    stop = StopCriteria(max_generations=5)
    serial = CMAESTuner(space2(), log_sphere, popsize=6, seed=7, stop=stop, verbose=False).run()
    parallel = CMAESTuner(space2(), lambda p: log_sphere(p), popsize=6, seed=7, stop=stop,
                          verbose=False).run(n_workers=3)
    manual = CMAESTuner(space2(), popsize=6, seed=7, stop=stop, verbose=False)
    while not manual.should_stop():
        manual.tell([log_sphere(p) for p in manual.ask()])
    assert serial.best_cost == parallel.best_cost == manual.best_cost
    assert serial.best_params == parallel.best_params == manual.best_params


def test_ask_tell_misuse():
    t = CMAESTuner(space2(), verbose=False)
    with pytest.raises(RuntimeError):
        t.tell([0.0] * t.popsize)
    t.ask()
    with pytest.raises(RuntimeError):
        t.ask()
    with pytest.raises(ValueError):
        t.tell([0.0])


def test_failed_candidates_get_penalty_and_run_continues():
    def flaky(params):
        if params['a'] > 30:
            raise RuntimeError('solver failed')
        return log_sphere(params)

    result = CMAESTuner(space2(), flaky, seed=1, stop=StopCriteria(max_generations=10),
                        verbose=False).run()
    assert result.n_failures > 0
    assert result.best_cost < 1e9 and result.best_params['a'] <= 30


def test_nan_cost_counts_as_failure():
    t = CMAESTuner(space2(), seed=1, fail_penalty=123.0, verbose=False)
    t.ask()
    t.tell([math.nan] + [1.0] * (t.popsize - 1))
    assert t.n_failures == 1


def test_max_evaluations_budget():
    result = CMAESTuner(space2(), log_sphere, popsize=6, stop=StopCriteria(max_evaluations=40),
                        verbose=False).run()
    assert result.stop_reason == StopReason.MAX_EVALUATIONS
    assert result.evaluations == 36


def test_nearly_flat_cost_stops_on_flat_fitness():
    # Not exactly constant (pycma's own tolflatfitness would catch that): differences ~1e-8 relative
    result = CMAESTuner(space2(), lambda p: 5.0 + 1e-8 * log_sphere(p), stop=StopCriteria(flat_window=3),
                        verbose=False).run()
    assert result.stop_reason == StopReason.FLAT_FITNESS
    assert result.generations == 3


def test_request_stop():
    t = CMAESTuner(space2(), log_sphere, verbose=False)
    t.request_stop()
    assert t.run().generations == 0


def test_logs(tmp_path):
    t = CMAESTuner(space2(), log_sphere, popsize=4, stop=StopCriteria(max_generations=3),
                   log_dir=str(tmp_path), name='run', verbose=False)
    t.run()
    cand = list(csv.DictReader(open(tmp_path / 'run_candidates.csv')))
    state = list(csv.DictReader(open(tmp_path / 'run_state.csv')))
    assert len(cand) == 12 and set(cand[0]) == {'generation', 'candidate', 'a', 'b', 'cost', 'sigma'}
    assert len(state) == 3
    assert float(state[0]['mean_a']) == pytest.approx(0.0)  # log(1.0)
    assert {'C_11', 'C_12', 'C_22', 'std_a', 'std_b'} <= set(state[0])


def test_evaluate_reports_nan_for_failures():
    def f(params):
        if params['a'] > 1:
            raise ValueError
        return params['a']

    assert evaluate(f, [{'a': 0.5}, {'a': 2.0}])[0] == 0.5
    assert np.isnan(evaluate(f, [{'a': 0.5}, {'a': 2.0}], n_workers=2)[1])


def test_default_sigma0_scales_with_box():
    t = CMAESTuner(SearchSpace([Param('a', 1.0, 1e-5, 1e5)]), verbose=False)
    assert t.es.sigma0 == pytest.approx(0.15 * 2 * math.log(1e5))
