import math

import numpy as np
import pytest

from deepc_cmaes import Param, SearchSpace, StopCriteria, StopReason, flat_spread
from deepc_cmaes.stopping import StopMonitor


def test_space_roundtrip_and_scales():
    s = SearchSpace([Param('g', 50.0, 1e-5, 1e5), Param('k', 0.5, -1.0, 1.0, log=False)])
    assert s.names == ['g', 'k'] and s.dim == 2
    assert s.x0 == pytest.approx([math.log(50), 0.5])
    assert s.to_params(s.to_internal({'g': 3.0, 'k': -0.2})) == pytest.approx({'g': 3.0, 'k': -0.2})
    assert s.to_params([100.0, 5.0]) == {'g': 1e5, 'k': 1.0}  # clipped to the box


@pytest.mark.parametrize('kwargs', [dict(init=1, lower=2, upper=3), dict(init=1, lower=0, upper=3),
                                    dict(init=1, lower=3, upper=2)])
def test_param_validation(kwargs):
    with pytest.raises(ValueError):
        Param('x', **kwargs)


def test_space_rejects_duplicates():
    with pytest.raises(ValueError):
        SearchSpace([Param('x', 1, 0.1, 10), Param('x', 1, 0.1, 10)])


def test_flat_spread_ignores_worst_tail():
    costs = [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 1e9, 1e9]
    assert flat_spread(costs, 0.7) == 0.0
    assert flat_spread([100.0, 101.0, 200.0, 300.0], 0.5) == pytest.approx(0.01)


def monitor(**kw):
    return StopMonitor(StopCriteria(**kw), popsize=8)


def test_flat_rule_needs_consecutive_generations():
    m = monitor(flat_tol=1e-3, flat_window=2, patience=None, min_std=None)
    flat, rugged = [1.0] * 8, list(np.linspace(1, 2, 8))
    assert m.update(generations=1, evaluations=8, costs=flat, best_cost=1, max_std=1)[0] is None
    assert m.update(generations=2, evaluations=16, costs=rugged, best_cost=1, max_std=1)[0] is None
    assert m.update(generations=3, evaluations=24, costs=flat, best_cost=1, max_std=1)[0] is None
    assert m.update(generations=4, evaluations=32, costs=flat, best_cost=1, max_std=1)[0] == StopReason.FLAT_FITNESS


def test_stagnation_waits_for_narrow_search():
    m = monitor(flat_tol=None, patience=2, stall_std=0.5, min_std=None)
    costs = list(np.linspace(1, 2, 8))
    reasons = [m.update(generations=g, evaluations=8 * g, costs=costs, best_cost=1.0, max_std=s)[0]
               for g, s in ((1, 2.0), (2, 2.0), (3, 2.0), (4, 0.4))]
    assert reasons == [None, None, None, StopReason.STAGNATION]


def test_target_and_generation_cap():
    m = monitor(target_cost=0.5)
    assert m.update(generations=1, evaluations=8, costs=[0.4] + [1] * 7, best_cost=0.4,
                    max_std=1)[0] == StopReason.TARGET_COST
    m = monitor(max_generations=1, flat_tol=None)
    assert m.update(generations=1, evaluations=8, costs=list(range(1, 9)), best_cost=1,
                    max_std=1)[0] == StopReason.MAX_GENERATIONS
