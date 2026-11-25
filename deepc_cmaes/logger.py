"""CSV logs of a tuning run.

``<name>_candidates.csv``  every evaluated candidate: generation, candidate, <params>, cost, sigma
``<name>_state.csv``       the search distribution N(mean, sigma^2 C) that generated each
                           generation, in the internal (log) space: generation,
                           mean_<param>..., sigma, C_ij (upper triangle), std_<param>...
                           (std = per-coordinate std of that distribution)
"""
from __future__ import annotations

import csv
import os
from typing import Mapping, Sequence

import numpy as np


class RunLogger:
    def __init__(self, log_dir: str, name: str, param_names: Sequence[str]):
        os.makedirs(log_dir, exist_ok=True)
        self.names = list(param_names)
        self.candidates_path = os.path.join(log_dir, f'{name}_candidates.csv')
        self.state_path = os.path.join(log_dir, f'{name}_state.csv')
        n = len(self.names)
        self._triu = [(i, j) for i in range(n) for j in range(i, n)]
        with open(self.candidates_path, 'w', newline='') as f:
            csv.writer(f).writerow(['generation', 'candidate', *self.names, 'cost', 'sigma'])
        with open(self.state_path, 'w', newline='') as f:
            csv.writer(f).writerow(['generation', *[f'mean_{p}' for p in self.names], 'sigma',
                                    *[f'C_{i + 1}{j + 1}' for i, j in self._triu],
                                    *[f'std_{p}' for p in self.names]])

    def state(self, generation: int, mean: np.ndarray, sigma: float, C: np.ndarray, stds: np.ndarray):
        with open(self.state_path, 'a', newline='') as f:
            csv.writer(f).writerow([generation, *[f'{v:.6g}' for v in mean], f'{sigma:.6g}',
                                    *[f'{C[i, j]:.6g}' for i, j in self._triu],
                                    *[f'{v:.6g}' for v in stds]])

    def candidates(self, generation: int, params: Sequence[Mapping[str, float]],
                   costs: Sequence[float], sigma: float):
        with open(self.candidates_path, 'a', newline='') as f:
            writer = csv.writer(f)
            for k, (p, J) in enumerate(zip(params, costs)):
                writer.writerow([generation, k, *[f'{p[n]:.6g}' for n in self.names], f'{J:.10g}', f'{sigma:.4g}'])
