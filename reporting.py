"""Signed, explicitly defined feature attribution and holdout diagnostics.

Multiplicative effects have no unique additive allocation. We use the straight
line from zero to the fitted log multipliers (an integrated-gradient/log-path
allocation). This is a declared accounting convention, not discrete Shapley.
"""
from __future__ import annotations

from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd


def expm1_over_x(x):
    """Stable (exp(x)-1)/x, including exact cancelling log-context effects."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    near = np.abs(x) < 1e-6
    out[near] = 1 + x[near]/2 + x[near]**2/6 + x[near]**3/24
    np.divide(np.expm1(x), x, out=out, where=~near)
    return out


def attribute(values):
    """Return direct-baseline, media-interaction and counterfactual feature effects.

    B + sum_i(baseline_allocation_i) + sum_j(adjusted_media_j) = mu.
    Also B + sum_i(total_allocation_i) + sum_j(reference_media_j) = mu.
    One-feature-at-a-time counterfactuals are NOT additive across features.
    """
    u, s = values["log_multipliers"], values["log_context"]
    alpha = values["alpha"]
    direct = u * (values["baseline"] * expm1_over_x(s))[..., None]
    interaction = u * (values["usual"].sum(axis=-1) * alpha * expm1_over_x(alpha*s))[..., None]
    counterfactual = (values["baseline_adjusted"][..., None] * -np.expm1(-u)
                      + values["media"].sum(axis=-1)[..., None] * -np.expm1(-alpha*u))
    return {"allocated_baseline": direct, "allocated_media_interaction": interaction,
            "allocated_total": direct+interaction, "counterfactual_total": counterfactual}


def _metrics(actual, predicted):
    error = actual-predicted
    denominator = np.abs(actual).sum()
    variance = ((actual-actual.mean())**2).sum()
    return {"mae_kg": float(np.abs(error).mean()), "rmse_kg": float(np.sqrt(np.mean(error**2))),
            "wape_pct": float(100*np.abs(error).sum()/denominator) if denominator else None,
            "r2": float(1-(error**2).sum()/variance) if variance else None,
            "mean_error_kg": float(error.mean())}


def write_reports(model, theta_draws, output_dir, estimate_type="MAP", seed=20261128):
    """Average decompositions draw by draw so all reported mean components reconcile."""
    output_dir = Path(output_dir)
    if np.asarray(theta_draws).ndim == 1:
        theta_draws = np.asarray(theta_draws)[None, :]
    averages, mu_draws, predictive_draws = {}, [], []
    rng = np.random.default_rng(seed)
    for theta in theta_draws:
        value = model.forward(theta)
        allocations = attribute(value)
        kept = {k: value[k] for k in ["mu", "baseline", "baseline_adjusted", "context", "A", "usual", "media", "K"]}
        kept.update(allocations)
        kept["multipliers"] = np.exp(value["log_multipliers"])
        for key, array in kept.items():
            averages[key] = averages.get(key, 0) + array/len(theta_draws)
        mu_draws.append(value["mu"])
        if len(theta_draws) > 1:
            predictive_draws.append(value["mu"] + rng.normal(size=value["mu"].shape)*value["sigma"])
    scale = model.meta["config"]["volume_unit_kg"]
    spend_scale = model.meta["config"]["spend_unit_inr"]
    meta, data = model.meta, model.data
    index = list(product(meta["weeks"], meta["brands"], meta["regions"]))
    keys = pd.DataFrame(index, columns=["week", "brand", "region"])
    keys["split"] = np.repeat(meta["splits"], model.B*model.R)
    prediction = keys.copy()
    prediction["actual_volume_kg"] = data["y"].ravel()*scale
    prediction["predicted_volume_kg"] = averages["mu"].ravel()*scale
    prediction["neutral_baseline_kg"] = averages["baseline"].ravel()*scale
    prediction["baseline_after_context_kg"] = averages["baseline_adjusted"].ravel()*scale
    prediction["media_after_context_kg"] = averages["media"].sum(axis=-1).ravel()*scale
    prediction["context_multiplier"] = averages["context"].ravel()
    prediction["residual_kg"] = prediction.actual_volume_kg-prediction.predicted_volume_kg
    prediction["estimate_type"] = estimate_type
    if len(theta_draws) > 1:
        lo, hi = np.quantile(np.asarray(mu_draws)*scale, [.05, .95], axis=0)
        prediction["mean_volume_ci90_lower_kg"], prediction["mean_volume_ci90_upper_kg"] = lo.ravel(), hi.ravel()
        lo, hi = np.quantile(np.asarray(predictive_draws)*scale, [.05, .95], axis=0)
        prediction["volume_pi90_lower_kg"], prediction["volume_pi90_upper_kg"] = lo.ravel(), hi.ravel()
    prediction.to_csv(output_dir/"weekly_predictions.csv", index=False)

    media_index = list(product(meta["weeks"], meta["brands"], meta["regions"], meta["vehicles"]))
    media = pd.DataFrame(media_index, columns=["week", "brand", "region", "vehicle_id"])
    media["media_channel"] = np.tile([meta["channels"][c] for c in model.channel], model.T*model.B*model.R)
    media["split"] = np.repeat(meta["splits"], model.B*model.R*model.V)
    media["spend_inr"] = data["spend"][model.warmup:].ravel()*spend_scale
    media["accumulated_input_inr"] = averages["A"].ravel()*spend_scale
    media["reference_impact_kg"] = averages["usual"].ravel()*scale
    media["context_adjusted_impact_kg"] = averages["media"].ravel()*scale
    media["context_interaction_kg"] = media.context_adjusted_impact_kg-media.reference_impact_kg
    media.to_csv(output_dir/"media_impacts.csv", index=False)
    media.groupby(["week", "brand", "region", "media_channel", "split"], as_index=False)[
        ["spend_inr", "reference_impact_kg", "context_adjusted_impact_kg"]].sum().to_csv(output_dir/"channel_impacts.csv", index=False)

    non_index = list(product(meta["weeks"], meta["brands"], meta["regions"], meta["features"]))
    nonmedia = pd.DataFrame(non_index, columns=["week", "brand", "region", "feature"])
    nonmedia["split"] = np.repeat(meta["splits"], model.B*model.R*model.F)
    nonmedia["feature_multiplier"] = averages["multipliers"].ravel()
    for key in ["allocated_baseline", "allocated_media_interaction", "allocated_total", "counterfactual_total"]:
        nonmedia[key+"_impact_kg"] = averages[key].ravel()*scale
    nonmedia.to_csv(output_dir/"non_media_impacts.csv", index=False)

    baseline = keys.copy()
    baseline["component_type"], baseline["component"] = "baseline", "neutral_baseline"
    baseline["impact_kg"] = averages["baseline"].ravel()*scale
    nm = nonmedia.rename(columns={"feature": "component", "allocated_baseline_impact_kg": "impact_kg"}).copy()
    nm["component_type"] = "non_media_baseline_allocation"
    mm = media.rename(columns={"vehicle_id": "component", "context_adjusted_impact_kg": "impact_kg"}).copy()
    mm["component_type"] = "media_including_context"
    cols = ["week", "brand", "region", "split", "component_type", "component", "impact_kg"]
    components = pd.concat([baseline[cols], nm[cols], mm[cols]], ignore_index=True)
    components.to_csv(output_dir/"additive_components.csv", index=False)
    reconciled = components.groupby(["week", "brand", "region"]).impact_kg.sum()
    expected = prediction.set_index(["week", "brand", "region"]).predicted_volume_kg.reindex(reconciled.index)
    max_error = float(np.abs(reconciled-expected).max())
    if not np.allclose(reconciled, expected, rtol=1e-10, atol=1e-6):
        raise AssertionError("Feature attribution does not reconstruct predictions.")
    # Whole-year lag benchmark; held-out examples use only earlier observed weeks.
    seasonal_naive = np.full_like(data["y"], np.nan)
    seasonal_naive[52:] = data["y"][:-52]
    prediction["seasonal_naive_kg"] = seasonal_naive.ravel()*scale
    metrics = []
    for split in ["train", "validation", "test"]:
        for brand, region in [("ALL", "ALL")] + list(product(meta["brands"], meta["regions"])):
            rows = prediction[prediction.split.eq(split)]
            if brand != "ALL":
                rows = rows[rows.brand.eq(brand) & rows.region.eq(region)]
            record = {"split": split, "brand": brand, "region": region, "rows": len(rows)}
            record.update(_metrics(rows.actual_volume_kg.to_numpy(), rows.predicted_volume_kg.to_numpy()))
            known = rows.dropna(subset=["seasonal_naive_kg"])
            if len(known):
                record["seasonal_naive_mae_kg"] = _metrics(known.actual_volume_kg.to_numpy(), known.seasonal_naive_kg.to_numpy())["mae_kg"]
            if brand != "ALL" and len(rows) > 2:
                err = rows.residual_kg.to_numpy()
                record["residual_lag1_correlation"] = float(np.corrcoef(err[:-1], err[1:])[0,1]) if err.std()>0 else None
            if "volume_pi90_lower_kg" in rows:
                record["predictive_interval_90_coverage"] = float(((rows.actual_volume_kg>=rows.volume_pi90_lower_kg)&(rows.actual_volume_kg<=rows.volume_pi90_upper_kg)).mean())
            metrics.append(record)
    pd.DataFrame(metrics).to_csv(output_dir/"metrics.csv", index=False)
    diagnostics = {"attribution_reconciliation_max_error_kg": max_error,
                   "negative_nonmedia_baseline_allocations": int((nonmedia.allocated_baseline_impact_kg < 0).sum()),
                   "negative_nonmedia_total_counterfactuals": int((nonmedia.counterfactual_total_impact_kg < 0).sum()),
                   "media_negative_count": int((media.context_adjusted_impact_kg < 0).sum()),
                   "report_draw_count": len(theta_draws), "estimate_type": estimate_type,
                   "attribution_rule": "Additive components allocate baseline context via a straight path in log multipliers; media receives its context adjustment. Total and one-at-a-time feature effects are separate views and must not be summed with adjusted media.",
                   "intervals": "Absent for MAP. For posterior mode, mean credible intervals and observation predictive intervals are different outputs.",
                   "causal_scope": "Model-dependent conditional effects; this synthetic fit is not evidence of real brand effectiveness."}
    (output_dir/"report_diagnostics.json").write_text(json.dumps(diagnostics, indent=2))
    # Saturation support, independently of the forced mathematical curve shape.
    support=[]
    for b, brand in enumerate(meta["brands"]):
        for v, vehicle in enumerate(meta["vehicles"]):
            aval=averages["A"][:model.train,b,:,v]*spend_scale
            k=averages["K"][b,v]*spend_scale
            support.append({"brand":brand,"vehicle_id":vehicle,"training_A_min_inr":float(aval.min()),
                            "training_A_max_inr":float(aval.max()),"K_point_inr":float(k),
                            "half_saturation_outside_training_range":bool(k<aval.min() or k>aval.max())})
    pd.DataFrame(support).to_csv(output_dir/"saturation_support.csv",index=False)
    return diagnostics
