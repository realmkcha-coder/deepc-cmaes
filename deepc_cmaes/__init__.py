"""deepc-cmaes: derivative-free (CMA-ES) hyperparameter tuning for DeePC controllers.

Core (numpy + pycma):
    Param, SearchSpace          what to tune (log scale by default)
    CMAESTuner, TuneResult      run() with a cost function, or ask() / tell()
    StopCriteria, StopReason    stopping rules for expensive closed-loop costs
    ClosedLoopCost, ...         J(params) = mean closed-loop cost over initial conditions
    evaluate                    re-score parameter sets (e.g. on held-out initial conditions)

Optional (cvxpy):
    deepc_cmaes.deepc.DeePC     reference regularized DeePC controller
"""
from .closed_loop import (ClosedLoopCost, InitialCondition, QuadraticCost, data_initial_conditions,
                          split_starts, warm_start)
from .space import Param, SearchSpace
from .stopping import StopCriteria, StopReason, flat_spread
from .tuner import CMAESTuner, TuneResult, evaluate

__version__ = '0.1.0'

__all__ = ['Param', 'SearchSpace', 'CMAESTuner', 'TuneResult', 'evaluate', 'StopCriteria', 'StopReason',
           'flat_spread', 'ClosedLoopCost', 'InitialCondition', 'QuadraticCost', 'warm_start',
           'data_initial_conditions', 'split_starts']
