"""Tune a DeePC controller for a 4th-order linear system from noisy data.

The data are corrupted by measurement noise, so an unregularized DeePC overfits the noise;
lam_g (on ||g||_1) and lam_y (on the slack sigma_y) trade that off and are tuned here by
CMA-ES on the closed-loop tracking cost. Swap in your own plant, data and controller:
only `plant`, `make_controller` and the search space are problem specific.

    pip install -e ".[deepc]"
    python examples/linear_system.py
"""
import os

for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(var, '1')  # one BLAS thread per worker process

import numpy as np

from deepc_cmaes import (ClosedLoopCost, CMAESTuner, Param, QuadraticCost, SearchSpace, StopCriteria,
                         evaluate, warm_start)
from deepc_cmaes.deepc import DeePC

# --- Plant: x+ = A x + B u, y = C x ------------------------------------------------------
A = np.array([[0.9, 0.2, 0.0, 0.0],
              [-0.2, 0.9, 0.1, 0.0],
              [0.0, 0.0, 0.8, 0.3],
              [0.0, 0.0, -0.3, 0.8]])
B = np.array([0.0, 0.0, 0.0, 1.0])
C = np.array([1.0, 0.0, 0.0, 0.0])


def plant(x, u):
    x_next = A @ x + B * u[0]
    return x_next, np.array([C @ x_next])


# --- Data: random inputs, noisy outputs --------------------------------------------------
TINI, HORIZON, T_DATA, NOISE = 4, 15, 200, 0.02
rng = np.random.default_rng(0)
ud = rng.uniform(-1, 1, (T_DATA, 1))
x, yd = np.zeros(4), []
for u in ud:
    x, y = plant(x, u)
    yd.append(y + NOISE * rng.standard_normal(1))
yd = np.array(yd)

# --- Closed-loop cost: track y_ref from random initial conditions -----------------------
Y_REF, Q, R = np.array([0.1]), 100.0, 0.1
U_MIN, U_MAX = -1.0, 1.0
STEPS = 40


def make_ics(n, seed):
    r = np.random.default_rng(seed)
    return [warm_start(plant, r.normal(0, 0.1, 4), r.uniform(-1, 1, (TINI, 1))) for _ in range(n)]


def make_controller(params):
    return DeePC(ud, yd, TINI, HORIZON, Q=Q, R=R, y_ref=Y_REF, u_min=U_MIN, u_max=U_MAX,
                 g_norm='l1').set_weights(lam_g=params['lam_g'], lam_y=params['lam_y'])


train_cost = ClosedLoopCost(make_controller, plant, make_ics(8, seed=1), STEPS, QuadraticCost(Q, R, Y_REF))
heldout_cost = train_cost.with_initial_conditions(make_ics(8, seed=2))

# Start from a barely regularized DeePC (lam_g = 1e-3), which overfits the measurement noise
space = SearchSpace([
    Param('lam_g', init=1e-3, lower=1e-4, upper=1e4),
    Param('lam_y', init=1.0, lower=1e-4, upper=1e4),
])

if __name__ == '__main__':
    workers = min(os.cpu_count() or 1, 8)
    tuner = CMAESTuner(space, train_cost, popsize=8, seed=1, stop=StopCriteria(max_generations=20),
                       log_dir='runs', name='linear_system')
    result = tuner.run(n_workers=workers)

    # Overfitting check: start point vs tuned parameters on unseen initial conditions
    J0, Jb = evaluate(heldout_cost, [result.init_params, result.best_params], n_workers=2)
    print(f'held-out J: start {J0:.4g} -> tuned {Jb:.4g} ({100 * (Jb / J0 - 1):+.1f} %)')
