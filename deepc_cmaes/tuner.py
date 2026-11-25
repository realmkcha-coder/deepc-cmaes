"""CMA-ES tuner for closed-loop controller hyperparameters."""
from __future__ import annotations

import math
import multiprocessing as mp
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import cma
import numpy as np

from .logger import RunLogger
from .space import SearchSpace
from .stopping import StopCriteria, StopMonitor, StopReason

CostFn = Callable[[Dict[str, float]], float]


@dataclass
class TuneResult:
    best_params: Dict[str, float]
    best_cost: float
    init_params: Dict[str, float]
    generations: int
    evaluations: int
    n_failures: int
    stop_reason: Optional[StopReason]
    stop_message: str
    elapsed_s: float
    history: List[dict] = field(default_factory=list)

    def summary(self) -> str:
        params = ', '.join(f'{k}={v:.4g}' for k, v in self.best_params.items())
        reason = self.stop_reason.value if self.stop_reason else 'running'
        return (f'best cost {self.best_cost:.6g} at ({params}) after {self.generations} generations, '
                f'{self.evaluations} evaluations ({self.n_failures} failed), {self.elapsed_s / 60:.1f} min; '
                f'stop: {reason} ({self.stop_message})')


# ---------------------------------------------------------------------------------------
# Cost evaluation (serial or in a process pool)
# ---------------------------------------------------------------------------------------
_WORKER_COST_FN: Optional[CostFn] = None


def _init_worker(cost_fn):
    global _WORKER_COST_FN
    _WORKER_COST_FN = cost_fn


def _safe_cost(cost_fn: CostFn, params: Dict[str, float]) -> Tuple[float, Optional[str]]:
    """(cost, None), or (nan, error message) when the cost function raises."""
    try:
        return float(cost_fn(params)), None
    except Exception as e:  # a failed candidate must not end the run
        return math.nan, f'{type(e).__name__}: {e}'


def _worker_eval(params):
    return _safe_cost(_WORKER_COST_FN, params)


def _make_pool(cost_fn: CostFn, n_workers: int):
    # 'fork' passes cost_fn to the workers without pickling, so closures and lambdas work.
    # Elsewhere (spawn) cost_fn must be picklable, e.g. a module-level function or a class instance.
    method = 'fork' if 'fork' in mp.get_all_start_methods() else None
    return mp.get_context(method).Pool(n_workers, initializer=_init_worker, initargs=(cost_fn,))


def evaluate(cost_fn: CostFn, params_list: Sequence[Mapping[str, float]],
             n_workers: int = 1) -> List[float]:
    """Cost of each parameter set (nan where the cost function raised).

    Use it after tuning to re-score the start point and the best parameters on
    held-out initial conditions (overfitting check).
    """
    params_list = [dict(p) for p in params_list]
    if n_workers > 1:
        with _make_pool(cost_fn, min(n_workers, len(params_list))) as pool:
            results = pool.map(_worker_eval, params_list)
    else:
        results = [_safe_cost(cost_fn, p) for p in params_list]
    return [v for v, _ in results]


# ---------------------------------------------------------------------------------------
# Tuner
# ---------------------------------------------------------------------------------------
class CMAESTuner:
    """Tune controller hyperparameters with CMA-ES on a closed-loop cost.

    Two ways to use it:

    * ``run()``: give ``cost_fn`` (params dict -> float) and let the tuner evaluate the
      candidates, optionally in ``n_workers`` processes.
    * ``ask()`` / ``tell()``: evaluate the candidates yourself (GPU batch, cluster, ...)::

          while not tuner.should_stop():
              candidates = tuner.ask()          # list of params dicts
              tuner.tell([my_cost(p) for p in candidates])
          result = tuner.result()

    Costs that are nan/inf, and candidates whose ``cost_fn`` raised, get ``fail_penalty``.
    CMA-ES only uses the ranking of the costs, so the penalty value only has to be larger
    than any real cost.

    The CMA-ES core is pycma (``cma.CMAEvolutionStrategy``, active CMA, BoundTransform
    for the box). ``cma_options`` is passed through to pycma and overrides the defaults.
    """

    def __init__(self, space: SearchSpace, cost_fn: Optional[CostFn] = None, *,
                 sigma0: Optional[float] = None, popsize: Optional[int] = None, seed: int = 1,
                 stop: Optional[StopCriteria] = None, fail_penalty: float = 1e9,
                 log_dir: Optional[str] = None, name: str = 'cmaes',
                 cma_options: Optional[dict] = None, verbose: bool = True):
        """
        sigma0   initial step size in the internal (log) space. Default: 0.15 x the mean
                 width of the box, e.g. 3.5 for [1e-5, 1e5] (about 1/6 of the range, the
                 usual CMA-ES advice). Use a smaller value to search near a known-good init.
        popsize  candidates per generation. Default: pycma's 4 + floor(3 ln n)
                 (7 for 3 parameters). Larger is more robust on rugged costs but costs
                 more closed-loop simulations per generation; a multiple of your CPU count
                 avoids idle workers.
        """
        if sigma0 is None:
            sigma0 = 0.15 * float(np.mean(space.upper - space.lower))
        if sigma0 <= 0:
            raise ValueError('sigma0 must be > 0')
        if seed < 1:
            raise ValueError('seed must be >= 1 (pycma draws a random seed for 0)')
        self.space = space
        self.cost_fn = cost_fn
        self.stop_criteria = stop or StopCriteria()
        self.fail_penalty = float(fail_penalty)
        self.verbose = verbose
        opts = {'seed': seed, 'bounds': [list(space.lower), list(space.upper)],
                'maxiter': 10 * self.stop_criteria.max_generations + 100, 'verbose': -9}
        if popsize is not None:
            opts['popsize'] = popsize
        opts.update(cma_options or {})
        self.es = cma.CMAEvolutionStrategy(list(space.x0), sigma0, opts)
        self.popsize = self.es.popsize
        self.monitor = StopMonitor(self.stop_criteria, self.popsize)
        self.logger = RunLogger(log_dir, name, space.names) if log_dir else None

        self.generations = 0
        self.evaluations = 0
        self.n_failures = 0
        self.best_params: Dict[str, float] = space.init_params
        self.best_cost = math.inf
        self.history: List[dict] = []
        self.stop_reason: Optional[StopReason] = None
        self.stop_message = ''
        self._pending: Optional[list] = None
        self._t_start = time.time()
        self._t_gen = time.time()

    # -- ask / tell --------------------------------------------------------------------
    def ask(self) -> List[Dict[str, float]]:
        """Sample the next generation; returns one params dict per candidate."""
        if self._pending is not None:
            raise RuntimeError('tell() the costs of the previous generation before asking again')
        if self.stop_reason is not None:
            raise RuntimeError(f'the run has stopped ({self.stop_reason.value}: {self.stop_message})')
        if self.logger:
            self.logger.state(self.generations, self.es.mean, self.es.sigma, self.es.sm.C, self.es.stds)
        self._t_gen = time.time()
        self._pending = [np.asarray(x, dtype=float) for x in self.es.ask()]
        return [self.space.to_params(x) for x in self._pending]

    def tell(self, costs: Sequence[float], errors: Optional[Sequence[Optional[str]]] = None) -> None:
        """Report the costs of the candidates returned by the last ask(), in the same order."""
        if self._pending is None:
            raise RuntimeError('tell() called without a preceding ask()')
        X, self._pending = self._pending, None
        if len(costs) != len(X):
            raise ValueError(f'expected {len(X)} costs, got {len(costs)}')
        F = []
        for k, v in enumerate(costs):
            v = float(v)
            if not math.isfinite(v):
                self.n_failures += 1
                if self.verbose and errors and errors[k]:
                    print(f'  candidate {k} failed: {errors[k]}', flush=True)
                v = self.fail_penalty
            F.append(v)
        self.es.tell([x.copy() for x in X], F)

        params = [self.space.to_params(x) for x in X]
        i = int(np.argmin(F))
        if F[i] < self.best_cost:
            self.best_cost, self.best_params = F[i], params[i]
        if self.logger:
            self.logger.candidates(self.generations, params, F, self.es.sigma)

        self.generations += 1
        self.evaluations += len(F)
        max_std = float(np.max(self.es.stds))
        reason, message = self.monitor.update(generations=self.generations, evaluations=self.evaluations,
                                              costs=F, best_cost=self.best_cost, max_std=max_std)
        if reason is None and self.es.stop():
            reason = StopReason.CMA
            message = ', '.join(f'{k} {v}' for k, v in self.es.stop().items())
        self.stop_reason, self.stop_message = reason, message
        self.history.append({'generation': self.generations - 1, 'best_gen_cost': F[i],
                             'best_cost': self.best_cost, 'sigma': float(self.es.sigma),
                             'max_std': max_std, 'spread': self.monitor.last_spread,
                             'seconds': time.time() - self._t_gen})
        if self.verbose:
            print(f'gen {self.generations - 1:3d} | best of gen {F[i]:.6g} at ({_fmt(params[i])}) '
                  f'| best {self.best_cost:.6g} | sigma {self.es.sigma:.3g}, max std {max_std:.3g}, '
                  f'spread {self.monitor.last_spread:.2e}, stalled {self.monitor.stalled} '
                  f'| {time.time() - self._t_gen:.0f} s', flush=True)

    def should_stop(self) -> bool:
        return self.stop_reason is not None

    def request_stop(self, message: str = 'requested by the user') -> None:
        self.stop_reason, self.stop_message = StopReason.USER, message

    # -- driver ------------------------------------------------------------------------
    def run(self, n_workers: int = 1) -> TuneResult:
        """Ask / evaluate / tell until a stopping rule fires. Needs ``cost_fn``."""
        if self.cost_fn is None:
            raise ValueError('run() needs cost_fn; or drive the tuner with ask() / tell()')
        pool = _make_pool(self.cost_fn, n_workers) if n_workers > 1 else None
        try:
            while not self.should_stop():
                candidates = self.ask()
                if pool is not None:
                    results = pool.map(_worker_eval, candidates)
                else:
                    results = [_safe_cost(self.cost_fn, p) for p in candidates]
                self.tell([v for v, _ in results], errors=[e for _, e in results])
        finally:
            if pool is not None:
                pool.close()
                pool.join()
        result = self.result()
        if self.verbose:
            print(result.summary(), flush=True)
        return result

    def result(self) -> TuneResult:
        return TuneResult(best_params=dict(self.best_params), best_cost=self.best_cost,
                          init_params=self.space.init_params, generations=self.generations,
                          evaluations=self.evaluations, n_failures=self.n_failures,
                          stop_reason=self.stop_reason, stop_message=self.stop_message,
                          elapsed_s=time.time() - self._t_start, history=list(self.history))


def _fmt(params: Mapping[str, float]) -> str:
    return ', '.join(f'{v:.4g}' for v in params.values())
