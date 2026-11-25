"""Reproduce the CMA-ES runs of the DeePC-HUNT rocket-landing comparison.

Tunes (lam_g1, lam_g2, lam_y) of DeePC-HUNT's npDeePC on the closed-loop cost of the
rocket surrogate model (RocketDx, model B), with the settings of the paper runs:
popsize 8, sigma0 1.5, start (50, 50, 1000), 16 training windows, seed 1..3.
`--steps 20` gives the "N20" runs, `--steps 100` the long-rollout runs.

Needs the DeePC-HUNT package and its data (https://github.com/michael-cummins/DeePC-HUNT):

    pip install -e /path/to/DeePC-HUNT
    python examples/rocket_deepc_hunt.py --deepc-hunt-dir /path/to/DeePC-HUNT --steps 20 --seed 1

The paper runs used a 30-generation cap and no flat-fitness rule; pass `--no-flat` to
reproduce them exactly (same pycma samples for the same seed).
"""
import os

for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(var, '1')

import argparse

import cvxpy as cp
import numpy as np
import torch
from deepc_hunt.controllers import npDeePC
from deepc_hunt.dynamics import RocketDx

from deepc_cmaes import (ClosedLoopCost, CMAESTuner, Param, QuadraticCost, SearchSpace, StopCriteria,
                         data_initial_conditions, evaluate, split_starts)

# Problem setup of the DeePC-HUNT paper (Section 4.3)
M, P, N_STATE, TINI, HORIZON = 3, 6, 6, 1, 10
Q_DIAG = [100, 10, 5, 1, 3000, 30]    # (x, y, x_dot, y_dot, theta, theta_dot)
R_DIAG = [0.01, 0.01, 0.01]           # (F_E, F_s, phi)
LANDING_REF = np.array([16.6, 7.47, 0, 0, 0, 0])
Y_CONSTRAINTS = (np.kron(np.ones(HORIZON), [0, 7, -100, -100, -0.6, -100]),
                 np.kron(np.ones(HORIZON), [33, 26.6, 100, 100, 0.6, 100]))
U_CONSTRAINTS = (np.kron(np.ones(HORIZON), [0, -1, -1]), np.kron(np.ones(HORIZON), [1, 1, 1]))


class RocketController:
    def __init__(self, ud, yd, params):
        torch.set_num_threads(1)
        self.policy = npDeePC(ud=ud, yd=yd, u_constraints=U_CONSTRAINTS, y_constraints=Y_CONSTRAINTS,
                              Tini=TINI, N=HORIZON, m=M, p=P, n=N_STATE).setup(
            Q=np.diag(Q_DIAG), R=np.diag(R_DIAG), lam_g1=params['lam_g1'], lam_g2=params['lam_g2'],
            lam_y=params['lam_y'], compact_g1=True)
        self.policy._solver_switch, self.policy._solver = True, cp.ECOS
        self.yref, self.uref = np.tile(LANDING_REF, HORIZON), np.zeros(M * HORIZON)

    def __call__(self, u_ini, y_ini):
        return self.policy.solve(y_ref=self.yref, u_ref=self.uref, u_ini=u_ini, y_ini=y_ini)[0]


class RocketPlant:
    """RocketDx surrogate (model B). Full-state measurement: the state is the output."""

    def __init__(self):
        self.model = RocketDx(true_model=False)

    def __call__(self, x, u):
        y = self.model(torch.tensor(x, dtype=torch.float32),
                       torch.tensor(u, dtype=torch.float32)).squeeze(0).numpy().astype(float)
        return y, y


def main(args):
    data_dir = os.path.join(args.deepc_hunt_dir, 'examples', 'data')
    ud = np.genfromtxt(os.path.join(data_dir, 'rocket_ud.csv'), delimiter=',')
    yd = np.genfromtxt(os.path.join(data_dir, 'rocket_yd.csv'), delimiter=',')

    train, heldout = split_starts(len(ud), TINI, args.windows, seed=0)
    cost = ClosedLoopCost(lambda params: RocketController(ud, yd, params), RocketPlant(),
                          data_initial_conditions(ud, yd, TINI, train), args.steps,
                          QuadraticCost(np.diag(Q_DIAG), np.diag(R_DIAG), LANDING_REF))
    space = SearchSpace([Param('lam_g1', args.lam0[0], 1e-5, 1e5),
                         Param('lam_g2', args.lam0[1], 1e-5, 1e5),
                         Param('lam_y', args.lam0[2], 1e-5, 1e5)])
    stop = StopCriteria(max_generations=args.generations, flat_tol=None if args.no_flat else 1e-4)
    tuner = CMAESTuner(space, cost, sigma0=args.sigma0, popsize=args.popsize, seed=args.seed, stop=stop,
                       log_dir=args.log_dir, name=f'rocket_N{args.steps}_s{args.seed}')
    result = tuner.run(n_workers=args.popsize)

    J0_held, Jb_held = evaluate(cost.with_initial_conditions(data_initial_conditions(ud, yd, TINI, heldout)),
                                [result.init_params, result.best_params], n_workers=2)
    print(f'held-out J: start {J0_held:.1f} -> best {Jb_held:.1f} ({100 * (Jb_held / J0_held - 1):+.1f} %)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--deepc-hunt-dir', required=True, help='root of the DeePC-HUNT repository')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--steps', type=int, default=20, help='rollout length per window')
    parser.add_argument('--windows', type=int, default=16)
    parser.add_argument('--lam0', type=float, nargs=3, default=[50, 50, 1000], metavar=('G1', 'G2', 'Y'))
    parser.add_argument('--sigma0', type=float, default=1.5)
    parser.add_argument('--popsize', type=int, default=8)
    parser.add_argument('--generations', type=int, default=30)
    parser.add_argument('--no-flat', action='store_true', help='disable the flat-fitness rule (paper runs)')
    parser.add_argument('--log-dir', default='runs')
    main(parser.parse_args())
