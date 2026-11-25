import numpy as np
import pytest

from deepc_cmaes import (ClosedLoopCost, InitialCondition, QuadraticCost, data_initial_conditions,
                         split_starts, warm_start)


def scalar_plant(x, u):
    x = 0.5 * x + u[0]
    return x, np.array([x])


def test_closed_loop_cost_by_hand():
    # u = -k * y, x0 = 1: x1 = 0.5 - k, cost per step y^2 + u^2
    ic = InitialCondition(u_ini=np.zeros((1, 1)), y_ini=np.ones((1, 1)), x0=1.0)
    cost = ClosedLoopCost(lambda p: (lambda u_ini, y_ini: np.array([-p['k'] * y_ini[-1]])),
                          scalar_plant, [ic], steps=1, stage_cost=QuadraticCost(1.0, 1.0, [0.0]))
    k = 0.2
    assert cost({'k': k}) == pytest.approx((0.5 - k) ** 2 + k ** 2)


def test_controller_failure_adds_penalty_and_stops_rollout():
    calls = []

    def make_controller(p):
        def ctrl(u_ini, y_ini):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError('infeasible')
            return np.array([0.0])
        return ctrl

    ic = InitialCondition(np.zeros((1, 1)), np.ones((1, 1)), 1.0)
    cost = ClosedLoopCost(make_controller, scalar_plant, [ic], steps=5,
                          stage_cost=QuadraticCost(1.0, 1.0, [0.0]), fail_penalty=1e6)
    assert cost({}) == pytest.approx(0.25 + 1e6)
    assert len(calls) == 2


def test_warm_start_and_data_windows():
    ic = warm_start(scalar_plant, 0.0, np.array([[1.0], [1.0]]))
    assert ic.y_ini.ravel() == pytest.approx([1.0, 1.5]) and ic.x0 == pytest.approx(1.5)
    ud, yd = np.arange(10.0).reshape(-1, 1), np.arange(10.0, 20.0).reshape(-1, 1)
    train, held = split_starts(10, 2, 3, seed=0)
    assert not set(train) & set(held)
    ics = data_initial_conditions(ud, yd, 2, [4])
    assert ics[0].u_ini.ravel() == pytest.approx([4, 5]) and ics[0].x0 == pytest.approx([15.0])


cp = pytest.importorskip('cvxpy')


def test_deepc_tracks_on_noiseless_lti():
    from deepc_cmaes.deepc import DeePC, hankel

    A, B = np.array([[0.9, 0.2], [-0.2, 0.9]]), np.array([0.0, 1.0])

    def plant(x, u):
        x = A @ x + B * u[0]
        return x, x[:1].copy()

    rng = np.random.default_rng(0)
    ud = rng.uniform(-1, 1, (80, 1))
    x, yd = np.zeros(2), []
    for u in ud:
        x, y = plant(x, u)
        yd.append(y)
    assert hankel(ud, 5).shape == (5, 76)

    ctrl = DeePC(ud, np.array(yd), tini=3, horizon=10, Q=10.0, R=0.01, y_ref=[0.3],
                 u_min=-2, u_max=2).set_weights(lam_g=1e-3, lam_y=1e3)
    ic = warm_start(plant, np.zeros(2), np.zeros((3, 1)))
    J, ys, us, failed = ClosedLoopCost(lambda p: ctrl, plant, [ic], 30,
                                       QuadraticCost(10.0, 0.01, [0.3])).rollout(ctrl, ic)
    assert not failed
    assert ys[-1, 0] == pytest.approx(0.3, abs=1e-2)
    assert np.all(np.abs(us) <= 2 + 1e-6)
