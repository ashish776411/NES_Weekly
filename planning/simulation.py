"""Exact forward equation and reverse-mode spend sensitivities; no refitting."""
import numpy as np
from scipy.signal import lfilter
from scipy.sparse import csr_matrix


class PlanProblem:
    def __init__(self, data):
        self.data = data
        d = data
        self.delivery = csr_matrix((d.shares, (np.arange(d.E), d.entity_lever)), shape=(d.E, d.L))
        self.groups = [(rho, np.flatnonzero(d.rho == rho)) for rho in np.unique(d.rho)]
        self.reference_A = self.accumulate(d.outside)
        self.Kref = d.K + self.reference_A
        self.multiplier = np.repeat(d.media_context.reshape(d.T, -1), d.V, axis=1) * d.beta[None]
        self.prices = np.repeat(d.nrkg.reshape(d.T, -1), d.V, axis=1)
        self.coefficient = self.multiplier * self.prices / 1e7  # objective in INR crore

    def accumulate(self, spend):
        a = np.empty_like(spend)
        for rho, cols in self.groups:
            a[:, cols] = lfilter([1.], [1., -rho], spend[:, cols], axis=0,
                                zi=(rho*self.data.initial[cols])[None])[0]
        return a

    def regional_spend(self, x):
        s = self.data.outside.copy()
        s[:self.data.Tp] += self.delivery.dot(np.asarray(x).T).T
        return s

    def value_gradient(self, x, gradient=True):
        d = self.data
        a = self.accumulate(self.regional_spend(x))
        denominator = d.K+a
        if np.any(denominator <= 0):
            return (-np.inf, None) if gradient else -np.inf
        delta_h = d.K*(a-self.reference_A)/(denominator*self.Kref)
        value = float(np.sum(self.coefficient*delta_h))
        if not gradient:
            return value
        ga = self.coefficient*d.K / denominator**2
        gs = np.empty_like(ga)
        for rho, cols in self.groups:
            gs[:, cols] = lfilter([1.], [1., -rho], ga[::-1, cols], axis=0)[::-1]
        return value, self.delivery.T.dot(gs[:d.Tp].T).T

    def simulate(self, x):
        d = self.data
        spend = self.regional_spend(x)
        a = self.accumulate(spend)
        denominator = d.K+a
        media = self.multiplier*a/denominator
        reference_media = self.multiplier*self.reference_A/self.Kref
        incremental = self.multiplier*d.K*(a-self.reference_A)/(denominator*self.Kref)
        base = d.base*d.context
        total = base + media.reshape(d.T, d.B, d.R, d.V).sum(axis=-1)
        reference_total = base + reference_media.reshape(d.T, d.B, d.R, d.V).sum(axis=-1)
        return dict(spend=spend, A=a, media=media, reference_media=reference_media,
                    incremental_volume=incremental, incremental_nr=incremental*self.prices,
                    base=base, total=total, reference_total=reference_total)
