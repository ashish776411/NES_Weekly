"""Continuous, concave allocation with a global first-order gap certificate.

Maximize F(x) subject to sum(x)=budget and lower<=x<=upper. The forward
adstock/delivery map is affine, and positive-weight A/(K+A) is concave for
nonnegative spends. A linear oracle supplies an upper bound on the global
optimum, independently of the projected-gradient iteration's stopping rule.
"""
from __future__ import annotations

import time
import numpy as np


def project_budget(y, lower, upper, budget):
    """Euclidean projection onto a bounded simplex; preserves equal bounds."""
    shape = np.shape(y)
    y, lo, hi = [np.asarray(a, dtype=float).reshape(-1) for a in (y, lower, upper)]
    if not np.isfinite(y).all() or lo.sum() > budget+1e-9 or hi.sum() < budget-1e-9 or (hi < lo).any():
        raise ValueError('Nonfinite iterate or infeasible bounded budget')
    left, right = np.min(y-hi), np.max(y-lo)
    for _ in range(65):
        mid = .5*(left+right)
        if np.clip(y-mid, lo, hi).sum() > budget:
            left = mid
        else:
            right = mid
    result = np.clip(y-.5*(left+right), lo, hi)
    # Repair only rounding error; never change a locked coordinate.
    residual = budget-result.sum()
    room = hi-result if residual > 0 else result-lo
    candidates = np.flatnonzero(room > abs(residual))
    if len(candidates):
        result[candidates[0]] += residual
    return result.reshape(shape)


def linear_oracle(gradient, lower, upper, budget):
    """Maximize gradient dot x over the feasible bounded budget."""
    g, lo, hi = [np.asarray(a).reshape(-1) for a in (gradient, lower, upper)]
    order = np.argsort(-g, kind='stable')
    capacity = (hi-lo)[order]
    remaining = max(0., budget-lo.sum())
    allocation = np.minimum(capacity, np.maximum(0., remaining-np.r_[0., np.cumsum(capacity)[:-1]]))
    x = lo.copy()
    x[order] += allocation
    return x.reshape(np.shape(gradient))


def maximize(problem, start=None, maxiter=3000, relative_gap=1e-5, absolute_gap_inr=100., progress=None):
    d = problem.data
    if maxiter < 1 or relative_gap < 0 or absolute_gap_inr < 0:
        raise ValueError('Invalid solver iteration limit or gap tolerances')
    x = d.x0.copy() if start is None else np.asarray(start).copy()
    if not d.check(x)['feasible']:
        raise ValueError('Optimization starting plan must satisfy all business constraints')
    # Always start at least as good as the original plan.
    if problem.value_gradient(x, False) < problem.value_gradient(d.x0, False):
        x = d.x0.copy()
    y, momentum, step = x.copy(), 1., 10.
    value, gradient = problem.value_gradient(x)
    history = []
    started = time.perf_counter()
    for iteration in range(maxiter+1):
        vertex = linear_oracle(gradient, d.lower, d.upper, d.budget)
        gap = max(0., float(np.sum(gradient*(vertex-x))))
        threshold = max(absolute_gap_inr/1e7, relative_gap*max(abs(value), 1e-12))
        converged = gap <= threshold
        if iteration % 25 == 0 or converged or iteration == maxiter:
            row = {'iteration': iteration, 'incremental_nr_inr': value*1e7,
                   'global_gap_upper_bound_inr': gap*1e7,
                   'relative_gap': gap/max(abs(value), 1e-12)}
            history.append(row)
            if progress:
                progress(row)
        if converged or iteration == maxiter:
            break
        vy, gy = problem.value_gradient(y)
        if gy is None:
            y, momentum = x.copy(), 1.
            vy, gy = value, gradient
        trial_step = step*1.25
        # Concave quadratic minorant (backtracking on -F).
        for _ in range(100):
            candidate = project_budget(y+trial_step*gy, d.lower, d.upper, d.budget)
            delta = candidate-y
            next_value, next_gradient = problem.value_gradient(candidate)
            minorant = vy + np.sum(gy*delta) - np.sum(delta*delta)/(2*trial_step)
            if next_value >= minorant - 1e-11*max(1., abs(vy)):
                break
            trial_step *= .5
        else:
            raise RuntimeError('Solver backtracking failed')
        if next_value < value - 1e-12*max(1., abs(value)):
            y, momentum, step = x.copy(), 1., trial_step
            continue
        new_momentum = .5*(1+np.sqrt(1+4*momentum**2))
        y = candidate + ((momentum-1)/new_momentum)*(candidate-x)
        x, value, gradient, momentum, step = candidate, next_value, next_gradient, new_momentum, trial_step
    checks = d.check(x)
    if not checks['feasible']:
        raise RuntimeError(f'Solver returned an infeasible plan: {checks}')
    return x, {'success': bool(converged), 'method': 'accelerated projected gradient with backtracking',
               'iterations': iteration, 'elapsed_seconds': time.perf_counter()-started,
               'incremental_nr_inr': value*1e7, 'global_gap_upper_bound_inr': gap*1e7,
               'relative_gap': gap/max(abs(value), 1e-12),
               'requested_relative_gap': relative_gap, 'requested_absolute_gap_inr': absolute_gap_inr,
               'status': 'global objective gap tolerance met' if converged else 'iteration limit; feasible provisional plan',
               'constraints': checks, 'history': history}
