"""Reference regularized DeePC controller (needs cvxpy: ``pip install deepc-cmaes[deepc]``).

Use it as is, or as a template: the tuner only needs ``make_controller(params)``, so any
DeePC variant (your own formulation, solver, or code base) can be tuned the same way.

Problem solved at every step (Coulson, Lygeros, Dorfler 2019; projection regularizer from
Dorfler, Coulson, Markovsky 2022), with Hankel matrices of depth Tini + N built from
the data (ud, yd):

    min_{g, u, y, sigma_y}  sum_k ||y_k - r||_Q^2 + ||u_k - u_r||_R^2
                            + lam_g    * ||g||_1          (g_norm='l1')  or ||g||_2^2 ('l2')
                            + lam_y    * ||sigma_y||_1
                            + lam_proj * ||(I - Pi) g||_2^2   (only with projection=True)
    s.t.  Up g = u_ini,  Yp g = y_ini + sigma_y,  Uf g = u,  Yf g = y,
          u_min <= u_k <= u_max,  y_min <= y_k <= y_max

Pi is the projector onto the row space of [Up; Yp; Uf]. The weights are cvxpy
Parameters, so ``set_weights`` re-solves without rebuilding the problem.
"""
from __future__ import annotations

import warnings
from typing import Optional

import numpy as np

try:
    import cvxpy as cp
except ImportError as e:  # pragma: no cover
    raise ImportError('deepc_cmaes.deepc needs cvxpy: pip install "deepc-cmaes[deepc]"') from e


def hankel(data: np.ndarray, depth: int) -> np.ndarray:
    """Block Hankel matrix of depth ``depth`` from data (T, k): shape (depth*k, T-depth+1)."""
    data = np.atleast_2d(np.asarray(data, float))
    T, k = data.shape
    cols = T - depth + 1
    if cols < 1:
        raise ValueError(f'{T} samples are too few for depth {depth}')
    return np.vstack([data[i:i + cols].T for i in range(depth)])


def _weight_matrix(W, k: int, name: str) -> np.ndarray:
    """A scalar or a length-k vector becomes a diagonal matrix; a matrix must be (k, k)."""
    W = np.asarray(W, float)
    if W.ndim < 2:
        W = np.diag(np.broadcast_to(W.ravel() if W.ndim else W, (k,)))
    if W.shape != (k, k):
        raise ValueError(f'{name} must be a scalar, a length-{k} vector or a ({k}, {k}) matrix')
    return W


def _psd_sqrt(M: np.ndarray) -> np.ndarray:
    w, V = np.linalg.eigh((M + M.T) / 2)
    if w.min() < -1e-9 * max(1.0, abs(w).max()):
        raise ValueError('cost weight matrices must be positive semidefinite')
    return V @ np.diag(np.sqrt(np.clip(w, 0, None))) @ V.T


class DeePC:
    def __init__(self, ud: np.ndarray, yd: np.ndarray, tini: int, horizon: int, Q, R,
                 y_ref=None, u_ref=None, u_min=None, u_max=None, y_min=None, y_max=None,
                 g_norm: str = 'l1', projection: bool = False,
                 solver: Optional[str] = None, solver_options: Optional[dict] = None):
        """``projection=True`` adds the lam_proj term. It is off by default because it is a
        dense (n_g x n_g) quadratic that makes every solve several times slower."""
        ud, yd = np.atleast_2d(np.asarray(ud, float)), np.atleast_2d(np.asarray(yd, float))
        if ud.shape[0] != yd.shape[0]:
            raise ValueError('ud and yd need the same number of samples')
        if g_norm not in ('l1', 'l2'):
            raise ValueError("g_norm must be 'l1' or 'l2'")
        self.m, self.p, self.tini, self.N = ud.shape[1], yd.shape[1], tini, horizon
        m, p, N, L = self.m, self.p, horizon, tini + horizon

        H_u, H_y = hankel(ud, L), hankel(yd, L)
        if np.linalg.matrix_rank(H_u) < m * L:
            warnings.warn('the input data is not persistently exciting of order Tini + N '
                          f'(rank {np.linalg.matrix_rank(H_u)} < {m * L}); collect more or richer data')
        Up, Uf = H_u[:m * tini], H_u[m * tini:]
        Yp, Yf = H_y[:p * tini], H_y[p * tini:]
        n_g = H_u.shape[1]

        SQ = np.kron(np.eye(N), _psd_sqrt(_weight_matrix(Q, p, 'Q')))
        SR = np.kron(np.eye(N), _psd_sqrt(_weight_matrix(R, m, 'R')))

        self.lam_g = cp.Parameter(nonneg=True, value=0.0)
        self.lam_y = cp.Parameter(nonneg=True, value=0.0)
        self.lam_proj = cp.Parameter(nonneg=True, value=0.0)
        self.u_ini = cp.Parameter(m * tini, value=np.zeros(m * tini))
        self.y_ini = cp.Parameter(p * tini, value=np.zeros(p * tini))
        self.y_ref = cp.Parameter(p * N, value=np.zeros(p * N))
        self.u_ref = cp.Parameter(m * N, value=np.zeros(m * N))
        self.set_reference(np.zeros(p) if y_ref is None else y_ref, u_ref)

        g, u, y = cp.Variable(n_g), cp.Variable(m * N), cp.Variable(p * N)
        sigma_y = cp.Variable(p * tini)
        reg_g = cp.norm1(g) if g_norm == 'l1' else cp.sum_squares(g)
        objective = (cp.sum_squares(SQ @ (y - self.y_ref)) + cp.sum_squares(SR @ (u - self.u_ref))
                     + self.lam_g * reg_g + self.lam_y * cp.norm1(sigma_y))
        if projection:
            # Projector onto the null space of [Up; Yp; Uf] (the part of g the data does not pin down)
            A = np.vstack([Up, Yp, Uf])
            objective = objective + self.lam_proj * cp.sum_squares((np.eye(n_g) - np.linalg.pinv(A) @ A) @ g)
        self.projection = projection
        cons = [Up @ g == self.u_ini, Yp @ g == self.y_ini + sigma_y, Uf @ g == u, Yf @ g == y]
        for var, lo, hi, k in ((u, u_min, u_max, m), (y, y_min, y_max, p)):
            if lo is not None:
                cons.append(var >= np.tile(np.broadcast_to(np.asarray(lo, float), (k,)), N))
            if hi is not None:
                cons.append(var <= np.tile(np.broadcast_to(np.asarray(hi, float), (k,)), N))
        self.problem = cp.Problem(cp.Minimize(objective), cons)
        self._u, self._y, self._g = u, y, g
        # Default: Clarabel (interior point) when available. cvxpy would otherwise pick OSQP, a
        # first-order method that often stops "inaccurate" on heavily regularized problems.
        if solver is None and 'CLARABEL' in cp.installed_solvers():
            solver = 'CLARABEL'
        self.solver, self.solver_options = solver, dict(solver_options or {})

    def set_weights(self, lam_g: float = 0.0, lam_y: float = 0.0, lam_proj: float = 0.0) -> 'DeePC':
        if lam_proj and not self.projection:
            raise ValueError('lam_proj needs DeePC(..., projection=True)')
        self.lam_g.value, self.lam_y.value, self.lam_proj.value = float(lam_g), float(lam_y), float(lam_proj)
        return self

    def set_reference(self, y_ref, u_ref=None) -> 'DeePC':
        """Constant (p,) / (m,) or full-horizon (N*p,) / (N*m,) references."""
        y_ref = np.asarray(y_ref, float).ravel()
        self.y_ref.value = np.tile(y_ref, self.N) if y_ref.size == self.p else y_ref
        u_ref = np.zeros(self.m) if u_ref is None else np.asarray(u_ref, float).ravel()
        self.u_ref.value = np.tile(u_ref, self.N) if u_ref.size == self.m else u_ref
        return self

    def solve(self, u_ini: np.ndarray, y_ini: np.ndarray):
        """Optimal input and output trajectories over the horizon: (u (N, m), y (N, p))."""
        self.u_ini.value = np.asarray(u_ini, float).ravel()
        self.y_ini.value = np.asarray(y_ini, float).ravel()
        self.problem.solve(solver=self.solver, **self.solver_options)
        if self.problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or self._u.value is None:
            raise RuntimeError(f'DeePC problem {self.problem.status}')
        return self._u.value.reshape(self.N, self.m), self._y.value.reshape(self.N, self.p)

    def __call__(self, u_ini: np.ndarray, y_ini: np.ndarray) -> np.ndarray:
        """First input of the optimal trajectory (receding horizon)."""
        return self.solve(u_ini, y_ini)[0][0]
