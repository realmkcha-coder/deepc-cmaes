"""Closed-loop cost: what the tuner minimizes.

    J(params) = mean over initial conditions c of  sum_{t=1..steps} stage_cost(y_t, u_t)

Each initial condition is a plant state plus the last Tini inputs / outputs that lead to
it (the data a DeePC controller needs to start). The controller is rebuilt from the
candidate's params, and the loop is rolled out on a plant model (a simulator, a
nonlinear model, or an identified surrogate). Keep J deterministic: fix every random
seed inside the plant and use the same initial conditions for every candidate.

Protocols (plain callables, no base class needed):

    make_controller(params: dict) -> controller
    controller(u_ini: (Tini*m,), y_ini: (Tini*p,)) -> u: (m,)     # first input to apply
    plant(x, u) -> (x_next, y_next)                               # x: any object
    stage_cost(y, u) -> float
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

Controller = Callable[[np.ndarray, np.ndarray], np.ndarray]
Plant = Callable[[Any, np.ndarray], Tuple[Any, np.ndarray]]


@dataclass
class InitialCondition:
    u_ini: np.ndarray  # (Tini, m) inputs applied before the loop starts
    y_ini: np.ndarray  # (Tini, p) outputs measured after those inputs
    x0: Any            # plant state after the last of those inputs


class QuadraticCost:
    """stage_cost(y, u) = (y - y_ref)' Q (y - y_ref) + (u - u_ref)' R (u - u_ref)."""

    def __init__(self, Q, R, y_ref, u_ref=None):
        self.Q, self.R = np.atleast_2d(np.asarray(Q, float)), np.atleast_2d(np.asarray(R, float))
        self.y_ref = np.asarray(y_ref, float).ravel()
        self.u_ref = np.zeros(self.R.shape[0]) if u_ref is None else np.asarray(u_ref, float).ravel()

    def __call__(self, y, u) -> float:
        e, d = np.asarray(y, float).ravel() - self.y_ref, np.asarray(u, float).ravel() - self.u_ref
        return float(e @ self.Q @ e + d @ self.R @ d)


def warm_start(plant: Plant, x0: Any, u_seq: np.ndarray) -> InitialCondition:
    """Apply ``u_seq`` (Tini, m) from state ``x0`` and record the resulting initial condition."""
    u_seq = np.atleast_2d(np.asarray(u_seq, float))
    x, ys = x0, []
    for u in u_seq:
        x, y = plant(x, u)
        ys.append(np.asarray(y, float).ravel())
    return InitialCondition(u_ini=u_seq, y_ini=np.array(ys), x0=x)


def data_initial_conditions(ud: np.ndarray, yd: np.ndarray, tini: int, starts: Sequence[int],
                            state_from_output: Callable[[np.ndarray], Any] = np.copy
                            ) -> List[InitialCondition]:
    """Initial conditions taken from recorded data, for plants whose state is (a function of)
    the measured output, e.g. full-state measurement. Window k uses samples k .. k+tini-1."""
    out = []
    for k in starts:
        u_ini, y_ini = ud[k:k + tini], yd[k:k + tini]
        out.append(InitialCondition(u_ini=u_ini, y_ini=y_ini, x0=state_from_output(y_ini[-1])))
    return out


def split_starts(n_samples: int, tini: int, n_train: int, n_heldout: Optional[int] = None,
                 seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Disjoint random window starts into a data set: training and held-out."""
    n_heldout = n_train if n_heldout is None else n_heldout
    order = np.random.default_rng(seed).permutation(n_samples - tini)
    if n_train + n_heldout > len(order):
        raise ValueError(f'at most {len(order)} windows in {n_samples} samples')
    return order[:n_train], order[n_train:n_train + n_heldout]


class ClosedLoopCost:
    """Callable params -> J(params). Pass it as ``cost_fn`` to :class:`CMAESTuner`.

    A controller failure (exception, or a non-finite input) adds ``fail_penalty`` to that
    initial condition's cost and ends its rollout, so failing candidates still rank by
    how far they got. Use the same object with other initial conditions (``with_initial_conditions``)
    to score held-out cases.
    """

    def __init__(self, make_controller: Callable[[Dict[str, float]], Controller], plant: Plant,
                 initial_conditions: Sequence[InitialCondition], steps: int,
                 stage_cost: Callable[[np.ndarray, np.ndarray], float], fail_penalty: float = 1e9):
        if not initial_conditions:
            raise ValueError('need at least one initial condition')
        self.make_controller = make_controller
        self.plant = plant
        self.initial_conditions = list(initial_conditions)
        self.steps = steps
        self.stage_cost = stage_cost
        self.fail_penalty = fail_penalty

    def with_initial_conditions(self, initial_conditions) -> 'ClosedLoopCost':
        return ClosedLoopCost(self.make_controller, self.plant, initial_conditions, self.steps,
                              self.stage_cost, self.fail_penalty)

    def rollout(self, controller: Controller, ic: InitialCondition):
        """Run one closed loop. Returns (cost, ys (steps, p), us (steps, m), failed)."""
        u_ini = np.asarray(ic.u_ini, float).ravel().copy()
        y_ini = np.asarray(ic.y_ini, float).ravel().copy()
        x, cost, ys, us = ic.x0, 0.0, [], []
        for _ in range(self.steps):
            try:
                u = np.asarray(controller(u_ini, y_ini), float).ravel()
                if not np.all(np.isfinite(u)):
                    raise FloatingPointError('controller returned a non-finite input')
            except Exception:
                return cost + self.fail_penalty, np.array(ys), np.array(us), True
            x, y = self.plant(x, u)
            y = np.asarray(y, float).ravel()
            cost += float(self.stage_cost(y, u))  # cost on the output after the input
            ys.append(y)
            us.append(u)
            u_ini = np.concatenate([u_ini, u])[-len(u_ini):]
            y_ini = np.concatenate([y_ini, y])[-len(y_ini):]
        return cost, np.array(ys), np.array(us), False

    def __call__(self, params: Dict[str, float]) -> float:
        controller = self.make_controller(params)
        return float(np.mean([self.rollout(controller, ic)[0] for ic in self.initial_conditions]))
