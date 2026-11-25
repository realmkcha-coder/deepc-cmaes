"""Stopping rules for closed-loop hyperparameter tuning.

Every candidate costs a full closed-loop simulation, so a tuning run is short (tens of
generations) and the rules below are tuned for that regime rather than for reaching
machine precision. They are checked after every generation, in this order:

1. ``target_cost``      best cost so far <= target
2. ``flat_fitness``     the generation's costs are flat: the ``flat_quantile`` best
                        candidates lie within ``flat_tol`` (relative) of the best one,
                        for ``flat_window`` generations in a row. The controller is
                        insensitive to the hyperparameters at the current search scale,
                        so further generations only wander. Unlike rule 3 it does not
                        wait for the search to narrow: on a flat landscape the step size
                        does not shrink.
3. ``stagnation``       the best cost has not improved by ``min_improve`` (relative)
                        for ``patience`` generations, once the search has narrowed
                        (largest per-coordinate std < ``stall_std``)
4. ``min_std``          largest per-coordinate std < ``min_std`` (search has converged)
5. ``max_evaluations``  the next generation would exceed the evaluation budget
6. ``max_generations``

Set a rule's threshold to ``None`` to disable it. Stds are in the internal (log) space:
a std of 0.1 means candidates within about +-10 % of the mean.

The defaults are generic: relative tolerances (independent of the cost's scale) and
log-space stds (independent of the parameters' magnitude). ``max_generations`` is the
budget knob: set it, or ``max_evaluations``, from how long one closed-loop evaluation takes.
On the DeePC-HUNT rocket benchmark, ``flat_tol=1e-4, flat_window=3`` stopped every run whose
costs had gone flat (6 of 14) after 13.5 instead of 28.0 generations on average, losing at most 0.004 %
of the best cost, and never fired on the other 8 runs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Sequence, Tuple

import numpy as np


class StopReason(str, Enum):
    TARGET_COST = 'target_cost'
    FLAT_FITNESS = 'flat_fitness'
    STAGNATION = 'stagnation'
    MIN_STD = 'min_std'
    MAX_EVALUATIONS = 'max_evaluations'
    MAX_GENERATIONS = 'max_generations'
    CMA = 'cma'    # one of pycma's own termination criteria
    USER = 'user'  # request_stop() was called


@dataclass
class StopCriteria:
    max_generations: int = 100
    max_evaluations: Optional[int] = None
    target_cost: Optional[float] = None
    flat_tol: Optional[float] = 1e-4
    flat_window: int = 3
    flat_quantile: float = 0.7
    patience: Optional[int] = 5
    min_improve: float = 1e-3
    stall_std: Optional[float] = 0.5
    min_std: Optional[float] = 0.1

    def __post_init__(self):
        if self.max_generations < 1:
            raise ValueError('max_generations must be >= 1')
        if self.flat_window < 1:
            raise ValueError('flat_window must be >= 1')
        if not 0 < self.flat_quantile <= 1:
            raise ValueError('flat_quantile must be in (0, 1]')


def flat_spread(costs: Sequence[float], quantile: float = 0.7) -> float:
    """Relative gap between the best cost and the ceil(quantile * n)-th best cost.

    Using a quantile instead of the worst cost keeps a few failed candidates (penalty
    costs) from hiding an otherwise flat generation.
    """
    c = np.sort(np.asarray(costs, dtype=float))
    k = max(math.ceil(quantile * len(c)) - 1, 0)
    gap = c[k] - c[0]
    if gap == 0:
        return 0.0
    return float(gap / abs(c[0])) if c[0] != 0 else math.inf


class StopMonitor:
    """Tracks the rules of :class:`StopCriteria` across generations."""

    def __init__(self, criteria: StopCriteria, popsize: int):
        self.criteria = criteria
        self.popsize = popsize
        self.flat_run = 0
        self.stalled = 0
        self.last_spread = math.inf
        self._ref_best = math.inf

    def update(self, *, generations: int, evaluations: int, costs: Sequence[float],
               best_cost: float, max_std: float) -> Tuple[Optional[StopReason], str]:
        """Call once after each generation. ``generations`` = number completed so far."""
        c = self.criteria
        self.last_spread = flat_spread(costs, c.flat_quantile)
        flat = c.flat_tol is not None and self.last_spread <= c.flat_tol
        self.flat_run = self.flat_run + 1 if flat else 0
        if not math.isfinite(self._ref_best) or best_cost <= self._ref_best - c.min_improve * abs(self._ref_best):
            self._ref_best, self.stalled = best_cost, 0
        else:
            self.stalled += 1

        if c.target_cost is not None and best_cost <= c.target_cost:
            return StopReason.TARGET_COST, f'best cost {best_cost:.6g} <= target {c.target_cost:.6g}'
        if c.flat_tol is not None and self.flat_run >= c.flat_window:
            return StopReason.FLAT_FITNESS, (
                f'costs flat for {self.flat_run} generations (spread {self.last_spread:.2e} <= {c.flat_tol:g})')
        if (c.patience is not None and self.stalled >= c.patience
                and (c.stall_std is None or max_std < c.stall_std)):
            return StopReason.STAGNATION, (
                f'no {100 * c.min_improve:g}% improvement for {self.stalled} generations (max std {max_std:.3g})')
        if c.min_std is not None and max_std < c.min_std:
            return StopReason.MIN_STD, f'max std {max_std:.3g} < {c.min_std:g}'
        if c.max_evaluations is not None and evaluations + self.popsize > c.max_evaluations:
            return StopReason.MAX_EVALUATIONS, (
                f'{evaluations} evaluations used, the next generation would exceed {c.max_evaluations}')
        if generations >= c.max_generations:
            return StopReason.MAX_GENERATIONS, f'{generations} generations'
        return None, ''
