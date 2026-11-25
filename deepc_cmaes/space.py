"""Search space: named controller hyperparameters, searched in log scale by default."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class Param:
    """One hyperparameter to tune.

    With ``log=True`` (the default) the tuner searches ``log(value)``, so a CMA-ES step
    means the same relative change at any magnitude. DeePC regularization weights
    (lambda_g, lambda_y, ...) span several decades and should be searched in log scale.
    """

    name: str
    init: float
    lower: float
    upper: float
    log: bool = True

    def __post_init__(self):
        if not self.lower < self.upper:
            raise ValueError(f'{self.name}: lower ({self.lower}) must be < upper ({self.upper})')
        if not self.lower <= self.init <= self.upper:
            raise ValueError(f'{self.name}: init {self.init} outside [{self.lower}, {self.upper}]')
        if self.log and self.lower <= 0:
            raise ValueError(f'{self.name}: a log-scale parameter needs lower > 0')

    def to_internal(self, value: float) -> float:
        return math.log(value) if self.log else float(value)

    def from_internal(self, x: float) -> float:
        value = math.exp(x) if self.log else float(x)
        return min(max(value, self.lower), self.upper)  # guard against round-off at the bounds


class SearchSpace:
    """Ordered set of :class:`Param`. Converts between named values and the CMA-ES vector."""

    def __init__(self, params: Sequence[Param]):
        params = tuple(params)
        if not params:
            raise ValueError('the search space needs at least one parameter')
        names = [p.name for p in params]
        if len(set(names)) != len(names):
            raise ValueError(f'duplicate parameter names: {names}')
        self.params = params

    @property
    def names(self) -> list:
        return [p.name for p in self.params]

    @property
    def dim(self) -> int:
        return len(self.params)

    @property
    def x0(self) -> np.ndarray:
        return np.array([p.to_internal(p.init) for p in self.params])

    @property
    def lower(self) -> np.ndarray:
        return np.array([p.to_internal(p.lower) for p in self.params])

    @property
    def upper(self) -> np.ndarray:
        return np.array([p.to_internal(p.upper) for p in self.params])

    @property
    def init_params(self) -> Dict[str, float]:
        return {p.name: p.init for p in self.params}

    def to_internal(self, values: Mapping[str, float]) -> np.ndarray:
        return np.array([p.to_internal(values[p.name]) for p in self.params])

    def to_params(self, x: Sequence[float]) -> Dict[str, float]:
        if len(x) != self.dim:
            raise ValueError(f'expected a vector of length {self.dim}, got {len(x)}')
        return {p.name: p.from_internal(float(v)) for p, v in zip(self.params, x)}

    def __repr__(self):
        return f'SearchSpace({list(self.params)!r})'
