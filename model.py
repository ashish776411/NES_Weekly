"""Agreed multiplicative-context, spend-only, concave response model.

Fast mode optimizes a joint hierarchical MAP objective with exact gradients.
It is a point estimate, NOT posterior sampling or an uncertainty interval.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import expit, logit


@dataclass
class Layout:
    blocks: list

    def __post_init__(self):
        self.slices, self.shapes, start = {}, {}, 0
        for name, shape in self.blocks:
            size = int(np.prod(shape))
            self.slices[name] = slice(start, start + size)
            self.shapes[name] = shape
            start += size
        self.size = start

    def unpack(self, theta):
        return {name: theta[self.slices[name]].reshape(shape) for name, shape in self.blocks}

    def pack(self, values):
        return np.concatenate([np.asarray(values[name]).reshape(-1) for name, _ in self.blocks])


def parameter_layout(B, R, V, F, C, L):
    """Shared fitted-parameter contract for training and forward planning."""
    return Layout([
        ("eta", (B, R)), ("trend", (B,)), ("season", (B, L)),
        ("gamma", (B, F)), ("log_beta_group", (B, V)),
        ("beta_offset", (B, R, V)), ("log_K", (B, V)),
        ("rho_logit", (C,)), ("alpha_logit", (1,)), ("log_sigma", (B, R))])


class SpendMMM:
    """Parameter levels: beta[b,r,v], K[b,v], rho[channel], alpha[global], gamma[b,f]."""

    def __init__(self, data, metadata):
        self.data, self.meta = data, metadata
        self.T, self.B, self.R = data["y"].shape
        self.V, self.F = data["spend"].shape[-1], data["x"].shape[-1]
        self.C, self.L = len(metadata["channels"]), data["fourier"].shape[-1]
        self.channel = np.array(metadata["channel_index"], dtype=int)
        self.warmup = metadata["n_warmup"]
        self.train = metadata["n_train"]
        self.pool_sd = float(metadata["config"]["regional_pooling_sd"])
        self.layout = parameter_layout(self.B, self.R, self.V, self.F, self.C, self.L)
        self.prior_mean, self.prior_sd = self._priors()

    def _priors(self):
        """Weakly regularizing empirical centers use training outcomes/spends only.

        Regional log-beta offsets have a fixed pooling SD; estimating an extra
        pooling variance is deliberately omitted in this small first model.
        """
        y = self.data["y"][:self.train]
        median = np.median(y, axis=0)
        mean, sd = {}, {}
        for name, shape in self.layout.blocks:
            mean[name], sd[name] = np.zeros(shape), np.ones(shape)
        mean["eta"] = np.log(median * .75)
        sd["eta"][:] = .5
        sd["trend"][:] = .10
        sd["season"][:] = .10
        sd["gamma"][:] = self.meta["config"]["gamma_prior_sd"]
        brand_scale = np.median(y, axis=(0, 2))
        mean["log_beta_group"] = np.broadcast_to(np.log(brand_scale[:, None] * .25 / self.V), (self.B, self.V)).copy()
        sd["log_beta_group"][:] = 1.0
        # At rho=.5, steady accumulated input is approximately twice weekly spend.
        training_spend = self.data["spend"][self.warmup:self.warmup+self.train]
        for b in range(self.B):
            for v in range(self.V):
                positive = training_spend[:, b, :, v]
                positive = positive[positive > 0]
                if not len(positive):
                    raise ValueError(f"No positive training spend for {self.meta['brands'][b]}/{self.meta['vehicles'][v]}; remove or pool this unidentifiable vehicle before fitting.")
                mean["log_K"][b, v] = np.log(2 * np.median(positive))
        sd["log_K"][:] = 1.0
        mean["rho_logit"][:] = logit(.5)
        sd["rho_logit"][:] = 1.0
        mean["alpha_logit"][:] = 0.0
        sd["alpha_logit"][:] = 1.0
        mean["log_sigma"] = np.log(np.maximum(.04 * median, .01))
        sd["log_sigma"][:] = .7
        return self.layout.pack(mean), self.layout.pack(sd)

    def adstock(self, rho):
        """Unnormalized geometric recurrence, using media-only prehistory."""
        spend = self.data["spend"]
        accumulated = np.empty_like(spend)
        sensitivity = np.empty_like(spend)
        for v in range(self.V):
            rate = rho[self.channel[v]]
            accumulated[..., v] = lfilter([1.], [1., -rate], spend[..., v], axis=0)
            sensitivity[..., v] = lfilter([0., 1.], [1., -rate], accumulated[..., v], axis=0)
        return accumulated[self.warmup:], sensitivity[self.warmup:], accumulated

    def forward(self, theta):
        p = self.layout.unpack(np.asarray(theta))
        rho, alpha = expit(p["rho_logit"]), float(expit(p["alpha_logit"])[0])
        accumulated, d_accumulated, all_accumulated = self.adstock(rho)
        beta = np.exp(p["log_beta_group"][:, None, :] + self.pool_sd * p["beta_offset"])
        k = np.exp(p["log_K"])
        h = accumulated / (k[None, :, None, :] + accumulated)
        usual = beta[None] * h
        log_baseline = (p["eta"][None] + self.data["time"][:, None, None] * p["trend"][None, :, None]
                        + np.einsum("tl,bl->tb", self.data["fourier"], p["season"])[:, :, None])
        baseline = np.exp(log_baseline)
        log_multipliers = self.data["x"] * p["gamma"][None, :, None, :]
        log_context = log_multipliers.sum(axis=-1)
        context = np.exp(log_context)
        media_context = np.exp(alpha * log_context)
        baseline_adjusted = baseline * context
        media = usual * media_context[..., None]
        return {"mu": baseline_adjusted + media.sum(axis=-1), "baseline": baseline,
                "baseline_adjusted": baseline_adjusted, "log_multipliers": log_multipliers,
                "log_context": log_context, "context": context, "media_context": media_context,
                "usual": usual, "media": media, "A": accumulated, "all_A": all_accumulated,
                "dA_drho": d_accumulated, "H": h, "beta": beta, "K": k, "rho": rho,
                "alpha": alpha, "sigma": np.exp(p["log_sigma"])}

    def objective(self, theta):
        """Gaussian likelihood plus Normal priors on explicitly named latent parameters."""
        values = self.forward(theta)
        n = self.train
        y, mu = self.data["y"][:n], values["mu"][:n]
        sigma = values["sigma"]
        error = mu - y
        inv_variance = 1 / sigma**2
        z_prior = (theta - self.prior_mean) / self.prior_sd
        loss = .5 * np.sum(error**2 * inv_variance) + n * np.log(sigma).sum() + .5 * z_prior.dot(z_prior)
        g = error * inv_variance
        gb = g * values["baseline_adjusted"][:n]
        gradients = {}
        gradients["eta"] = gb.sum(axis=0)
        gradients["trend"] = np.einsum("tbr,t->b", gb, self.data["time"][:n])
        gradients["season"] = np.einsum("tbr,tl->bl", gb, self.data["fourier"][:n])
        gs = g * (values["baseline_adjusted"][:n] + values["alpha"] * values["media"][:n].sum(axis=-1))
        gradients["gamma"] = np.einsum("tbr,tbrf->bf", gs, self.data["x"][:n])
        g_beta = (g[..., None] * values["media"][:n]).sum(axis=0)
        gradients["log_beta_group"] = g_beta.sum(axis=1)
        gradients["beta_offset"] = self.pool_sd * g_beta
        gradients["log_K"] = -(g[..., None] * values["media"][:n] * (1-values["H"][:n])).sum(axis=(0, 2))
        derivative = (values["beta"][None] * values["K"][None, :, None, :] /
                      (values["K"][None, :, None, :] + values["A"][:n])**2)
        grho_vehicle = (g[..., None] * values["media_context"][:n, ..., None] * derivative * values["dA_drho"][:n]).sum(axis=(0, 1, 2))
        gradients["rho_logit"] = np.bincount(self.channel, weights=grho_vehicle, minlength=self.C) * values["rho"] * (1-values["rho"])
        ga = (g * values["media"][:n].sum(axis=-1) * values["log_context"][:n]).sum()
        gradients["alpha_logit"] = np.array([ga * values["alpha"] * (1-values["alpha"])])
        gradients["log_sigma"] = (1-error**2 * inv_variance).sum(axis=0)
        gradient = self.layout.pack(gradients) + z_prior / self.prior_sd
        if not np.isfinite(loss) or not np.isfinite(gradient).all():
            raise FloatingPointError("Non-finite model evaluation; inspect data scales and priors.")
        return float(loss), gradient

    def fit_map(self, output_dir, maxiter=4000, starts=2):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(self.meta["config"]["seed"])
        attempts, results = [], []
        bounds = []
        for name, shape in self.layout.blocks:
            interval = (-20, 20) if name in ["eta", "log_beta_group", "log_K", "log_sigma"] else ((-8, 8) if "logit" in name else (-5, 5))
            bounds.extend([interval] * int(np.prod(shape)))
        # Diagonal curvature preconditioning changes optimizer coordinates only;
        # it does not change the likelihood or the reported parameter units.
        curvature = np.empty(self.layout.size)
        for i in range(self.layout.size):
            step = 1e-4 * max(1., abs(self.prior_mean[i]))
            plus, minus = self.prior_mean.copy(), self.prior_mean.copy()
            plus[i] += step
            minus[i] -= step
            curvature[i] = abs((self.objective(plus)[1][i]-self.objective(minus)[1][i])/(2*step))
        optimizer_scale = 1/np.sqrt(np.maximum(curvature, 1/self.prior_sd**2))
        def scaled_objective(position):
            value, gradient = self.objective(self.prior_mean+optimizer_scale*position)
            return value, gradient*optimizer_scale
        scaled_bounds = [((lo-center)/scale,(hi-center)/scale)
                         for (lo,hi),center,scale in zip(bounds,self.prior_mean,optimizer_scale)]
        for attempt in range(int(starts)):
            initial = self.prior_mean.copy()
            if attempt:
                initial += rng.normal(0, .1, len(initial)) * self.prior_sd
            began = time.monotonic()
            def callback(position):
                callback.iteration += 1
                if callback.iteration % 250 == 0:
                    print(f"MAP start {attempt+1}: iteration {callback.iteration}, objective {scaled_objective(position)[0]:.2f}", flush=True)
            callback.iteration = 0
            result = minimize(scaled_objective, (initial-self.prior_mean)/optimizer_scale,
                              method="L-BFGS-B", jac=True, bounds=scaled_bounds,
                              callback=callback, options={"maxiter": maxiter, "ftol": 1e-10, "gtol": 1e-5, "maxls": 40, "maxcor": 30})
            result.x = self.prior_mean+optimizer_scale*result.x
            record = {"start": attempt+1, "success": bool(result.success), "message": str(result.message),
                      "objective": float(result.fun), "iterations": int(result.nit), "seconds": time.monotonic()-began,
                      "max_abs_preconditioned_gradient": float(np.abs(result.jac).max())}
            print(json.dumps(record), flush=True)
            attempts.append(record)
            results.append(result)
        converged = [r for r in results if r.success]
        best = min(converged or results, key=lambda r: r.fun)
        fit = {"method": "hierarchical_MAP", "posterior_sampled": False, "success": bool(best.success),
               "objective": float(best.fun), "attempts": attempts, "parameter_count": len(best.x),
               "uncertainty": "MAP point estimate only; no credible or predictive intervals are claimed.",
               "priors": "Training-centered regularizing Normal priors on latent parameters; fixed regional log-beta pooling SD.",
               "numerical_bounds": "Log-positive parameters in [-20,20], logits in [-8,8], other latent parameters in [-5,5]; inspect boundary diagnostics.",
               "equation": "mu=B*P + P**alpha*sum_j(beta_j*A_j/(K_j+A_j)); P=exp(sum_i(gamma_i*z_i)); A_t=spend_t+rho_channel*A_(t-1)",
               "synthetic_truth_note": "Observed v2 simulator differs from fitted equation. No ground-truth inputs were read."}
        np.savez_compressed(output_dir / "fitted_parameters.npz", theta=best.x, prior_mean=self.prior_mean, prior_sd=self.prior_sd)
        (output_dir / "fit.json").write_text(json.dumps(fit, indent=2))
        return best.x, fit

    def save_parameter_tables(self, theta, output_dir):
        import pandas as pd
        p, v = self.layout.unpack(theta), self.forward(theta)
        rows = []
        volume_unit = self.meta["config"]["volume_unit_kg"]
        spend_unit = self.meta["config"]["spend_unit_inr"]
        for b, brand in enumerate(self.meta["brands"]):
            for r, region in enumerate(self.meta["regions"]):
                rows.append({"parameter":"baseline_log_intercept","brand":brand,"region":region,
                             "value":p["eta"][b,r],"unit":"log_tonnes_intercept_before_trend_and_seasonality"})
                rows.append({"parameter":"residual_sigma","brand":brand,"region":region,
                             "value":v["sigma"][b,r]*volume_unit,"unit":"kg"})
                for j, vehicle in enumerate(self.meta["vehicles"]):
                    rows.append({"parameter": "beta", "brand": brand, "region": region, "vehicle_id": vehicle,
                                 "media_channel": self.meta["channels"][self.channel[j]], "value": v["beta"][b,r,j]*volume_unit, "unit": "kg_per_week_at_reference_context"})
            for j, vehicle in enumerate(self.meta["vehicles"]):
                rows.append({"parameter": "K", "brand": brand, "region": "ALL", "vehicle_id": vehicle,
                             "media_channel": self.meta["channels"][self.channel[j]], "value": v["K"][b,j]*spend_unit, "unit": "INR_accumulated_input"})
            for f, feature in enumerate(self.meta["features"]):
                rows.append({"parameter": "gamma", "brand": brand, "region": "ALL", "feature": feature,
                             "value": p["gamma"][b,f], "unit": "log_multiplier_per_transformed_unit"})
            rows.append({"parameter":"trend","brand":brand,"region":"ALL","value":p["trend"][b],"unit":"log_volume_per_year"})
            for j in range(self.L):
                rows.append({"parameter":"seasonality","brand":brand,"region":"ALL","feature":f"fourier_{j}",
                             "value":p["season"][b,j],"unit":"log_volume_coefficient"})
        for c, channel in enumerate(self.meta["channels"]):
            rows.append({"parameter": "rho", "brand": "ALL", "region": "ALL", "media_channel": channel, "value": v["rho"][c], "unit": "fraction_per_week"})
        rows.append({"parameter": "alpha", "brand": "ALL", "region": "ALL", "value": v["alpha"], "unit": "dimensionless"})
        pd.DataFrame(rows).to_csv(Path(output_dir) / "parameter_estimates.csv", index=False)


def load_model(output_dir):
    from data_pipeline import load_prepared
    data, meta = load_prepared(output_dir)
    with np.load(Path(output_dir) / "fitted_parameters.npz", allow_pickle=False) as stored:
        theta = stored["theta"]
    return SpendMMM(data, meta), theta
