# deepc-cmaes

Derivative-free hyperparameter tuning for **DeePC** (Data-enabled Predictive Control) and
other data-driven predictive controllers, with **CMA-ES** on the closed-loop cost.

DeePC's regularization weights (λ_g, λ_y, ...) decide whether the controller works, and
they span several decades. Gradient-based tuning (e.g. DeePC-Hunt) needs a differentiable
optimization layer and a differentiable plant model. This library needs neither: it treats
the closed loop as a black box, `params -> J(params)`, so you can tune **any** DeePC
formulation, solver or plant (simulator, nonlinear model, identified surrogate).

```
          ┌──────────── CMA-ES (pycma) ────────────┐
          │ ask: sample log(λ) ~ N(m, σ²C)          │
          │ tell: rank costs, adapt m, σ, C         │
          └───────▲────────────────────┬────────────┘
                  │ J(λ)               │ λ
        ┌─────────┴────────────────────▼──────────┐
        │ closed loop: your DeePC(λ) + your plant │
        │ J = mean over initial conditions of     │
        │     Σ_t stage_cost(y_t, u_t)            │
        └─────────────────────────────────────────┘
```

## Install

```bash
pip install -e .            # core: numpy + cma
pip install -e ".[deepc]"   # + cvxpy, for the reference DeePC controller and examples
pip install -e ".[test]"    # + pytest
```

## Quick start: tune your own DeePC

You provide three things. Everything else (search in log scale, box constraints,
parallel evaluation, stopping, logs) is handled by the library.

```python
from deepc_cmaes import (CMAESTuner, ClosedLoopCost, Param, QuadraticCost, SearchSpace,
                         StopCriteria, evaluate, warm_start)

# 1. The controller, built from a candidate's hyperparameters.
#    It must map (u_ini, y_ini) -> first input u. Any implementation works.
def make_controller(params):
    ctrl = MyDeePC(ud, yd, ...)                       # your DeePC
    ctrl.set_regularization(params['lam_g'], params['lam_y'])
    return lambda u_ini, y_ini: ctrl.solve(u_ini, y_ini)[0]

# 2. The plant used for the closed-loop rollouts: (state, input) -> (next state, output)
def plant(x, u):
    x = A @ x + B @ u
    return x, C @ x

# 3. Initial conditions: plant state + the last Tini inputs/outputs that lead to it
train_ics = [warm_start(plant, x0, u_seq) for x0, u_seq in my_training_cases]

cost = ClosedLoopCost(make_controller, plant, train_ics, steps=50,
                      stage_cost=QuadraticCost(Q, R, y_ref))
space = SearchSpace([Param('lam_g', init=1.0, lower=1e-5, upper=1e5),   # log scale by default
                     Param('lam_y', init=1e3, lower=1e-5, upper=1e5)])

result = CMAESTuner(space, cost, seed=1, log_dir='runs').run(n_workers=8)
print(result.best_params, result.stop_reason)

# Overfitting check on initial conditions not used for tuning
J_start, J_best = evaluate(cost.with_initial_conditions(heldout_ics),
                           [result.init_params, result.best_params], n_workers=2)
```

No DeePC implementation yet? `deepc_cmaes.deepc.DeePC` is a regularized DeePC
(L1 / L2 on g, L1 slack on y_ini, optional projection regularizer, input/output box
constraints) built from Hankel matrices of your data:

```python
from deepc_cmaes.deepc import DeePC

def make_controller(params):
    return DeePC(ud, yd, tini=4, horizon=15, Q=100.0, R=0.1, y_ref=[0.1],
                 u_min=-1, u_max=1).set_weights(lam_g=params['lam_g'], lam_y=params['lam_y'])
```

### Your own evaluation loop (ask / tell)

If you evaluate candidates yourself (batched GPU solves, a cluster, hardware in the loop):

```python
tuner = CMAESTuner(space, seed=1, log_dir='runs')
while not tuner.should_stop():
    candidates = tuner.ask()                     # list of {'lam_g': ..., 'lam_y': ...}
    tuner.tell([my_batch_cost(p) for p in candidates])
result = tuner.result()
```

## What the tuner does for you

| | |
|---|---|
| **Log-scale search** | `Param(log=True)` (default) searches log λ, so one step is the same relative change at any magnitude. |
| **Box constraints** | pycma's BoundTransform keeps every candidate inside `[lower, upper]`. |
| **Failed solves** | an infeasible / failed controller adds `fail_penalty` and ends that rollout; a raising `cost_fn` or a nan/inf cost is counted as a failure. The run continues. |
| **Parallel evaluation** | `run(n_workers=k)` evaluates candidates in `k` processes. Set `OMP_NUM_THREADS=1` (see the examples) so the workers do not fight over BLAS threads. |
| **Stopping rules** | see below; `result.stop_reason` says which rule fired. |
| **Logs** | `<name>_candidates.csv` (every candidate and its cost), `<name>_state.csv` (mean, σ, covariance and per-parameter std of every generation's search distribution). |

### Stopping rules

Every candidate costs a full closed-loop simulation, so runs are short and the rules are
built for that (`StopCriteria`, any rule can be disabled with `None`):

| reason | fires when | default |
|---|---|---|
| `target_cost` | best cost ≤ target | off |
| `flat_fitness` | the best 70 % of a generation lie within `flat_tol` (relative) of the best, for `flat_window` generations in a row: the controller is insensitive to λ at the current scale | `1e-4`, 3 |
| `stagnation` | no `min_improve` gain in the best cost for `patience` generations, once the search has narrowed (max std of log λ < `stall_std`) | 0.1 %, 5, 0.5 |
| `min_std` | max std of log λ < `min_std` (candidates within ~±10 %) | 0.1 |
| `max_evaluations` | the next generation would exceed the budget, for comparisons at equal simulation cost | off |
| `max_generations` | | 100 |

The `flat_fitness` rule matters on flat cost landscapes, where the CMA-ES step size does
not shrink and `stagnation` therefore never fires. On the DeePC-Hunt rocket benchmark
below it stopped the 6 runs whose costs had gone flat after 13.5 generations on average
instead of 28.0, losing at most 0.004 % of the best cost, and it never fired on the
other 8 runs.

## Examples

| file | what |
|---|---|
| [examples/linear_system.py](examples/linear_system.py) | 4th-order linear system with noisy data, reference DeePC, tunes (λ_g, λ_y). About 1 minute on 8 cores. Held-out cost 68.8 → 29.6 (−57 %) starting from a barely regularized DeePC. |
| [examples/rocket_deepc_hunt.py](examples/rocket_deepc_hunt.py) | Rocket landing benchmark of [DeePC-Hunt](https://github.com/michael-cummins/DeePC-HUNT) with its `npDeePC` and surrogate model. With `--no-flat` it reproduces the CMA-ES runs of the comparison below (same candidates and costs for the same seed). |

## Reference result: CMA-ES vs DeePC-Hunt (rocket landing)

Tuning (λ_g1, λ_g2, λ_y) of DeePC on the DeePC-Hunt rocket-landing benchmark with the
same training objective (20-step closed-loop cost) and the same start points, 3 seeds for
each of two initializations (λ_y⁰ = 1000 and 100), 150 landings per method in Gym:

| | CMA-ES (this library) | DeePC-Hunt |
|---|---|---|
| landing success, λ_y⁰ = 1000 | **76.7 ± 12.7 %** | 58.7 ± 4.6 % |
| landing success, λ_y⁰ = 100 | **61.3 ± 13.0 %** | 39.3 ± 6.1 % |
| ΔJ on unseen initial conditions (J − lowest observed J) | **0.21 ± 0.26** | 2.13 ± 0.89 |
| closed-loop simulations | 3,584 ± 627 (~36× more) | 100 |
| tuning time | 30.8 ± 5.7 min | 40.3 ± 4.6 min |

Both success-rate gains are significant (+18.0 %p and +22.0 %p, McNemar p < 1e-4).
CMA-ES needs no gradients, so its simulations are cheaper and run in parallel; it uses
more of them but finishes in comparable wall-clock time.

Caveats from the same study: the choice of training objective matters more than the
optimizer (CMA-ES on a 100-step cost reached only 30 % success), and a DeePC-Hunt run with
a longer rollout and log-scale λ caught up with CMA-ES at λ_y⁰ = 100 (60.0 % vs 61.3 %).

## Tests

```bash
pytest
```
