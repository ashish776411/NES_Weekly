"""Optional full posterior sampler. Install requirements_bayesian.txt first.

Uses the same latent Normal priors, parameter sharing and unnormalized adstock
as model.py. Standard PyMC initialization is used, not a MAP-based NUTS start.
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np


def build_pymc_model(model):
    try:
        import pymc as pm
        import pytensor
        import pytensor.tensor as pt
    except ImportError as error:
        raise RuntimeError("Bayesian sampling needs: python -m pip install -r requirements_bayesian.txt") from error
    data, meta = model.data, model.meta
    coords={"parameter":np.arange(model.layout.size),"week":meta["weeks"],
            "training_week":meta["weeks"][:model.train],"brand":meta["brands"],
            "region":meta["regions"],"vehicle":meta["vehicles"],"channel":meta["channels"]}
    with pm.Model(coords=coords) as graph:
        latent=pm.Normal("latent",mu=model.prior_mean,sigma=model.prior_sd,dims="parameter")
        p={name:latent[model.layout.slices[name]].reshape(shape) for name,shape in model.layout.blocks}
        rho=pm.Deterministic("rho",pm.math.sigmoid(p["rho_logit"]),dims="channel")
        alpha=pm.Deterministic("alpha",pm.math.sigmoid(p["alpha_logit"])[0])
        beta=pm.Deterministic("beta",pt.exp(p["log_beta_group"][:,None,:]+model.pool_sd*p["beta_offset"]),dims=("brand","region","vehicle"))
        k=pm.Deterministic("K",pt.exp(p["log_K"]),dims=("brand","vehicle"))
        accumulated,_=pytensor.scan(fn=lambda spending,previous,rates:spending+rates[None,None,:]*previous,
                                   sequences=[pt.as_tensor_variable(data["spend"])],
                                   outputs_info=[pt.zeros_like(pt.as_tensor_variable(data["spend"][0]))],
                                   non_sequences=[rho[model.channel]],strict=True)
        a=accumulated[model.warmup:]
        usual=beta[None]*a/(k[None,:,None,:]+a)
        seasonal=pt.dot(pt.as_tensor_variable(data["fourier"]),p["season"].T)
        baseline=pt.exp(p["eta"][None]+pt.as_tensor_variable(data["time"])[:,None,None]*p["trend"][None,:,None]+seasonal[:,:,None])
        log_context=(pt.as_tensor_variable(data["x"])*p["gamma"][None,:,None,:]).sum(axis=-1)
        mu=baseline*pt.exp(log_context)+usual.sum(axis=-1)*pt.exp(alpha*log_context)
        pm.Deterministic("mu_full",mu,dims=("week","brand","region"))
        pm.Normal("observed_volume",mu=mu[:model.train],sigma=pt.exp(p["log_sigma"]),
                  observed=data["y"][:model.train],dims=("training_week","brand","region"))
    return graph


def fit_nuts(model,output_dir,draws=1000,tune=1000,chains=4,cores=2,report_draws=200):
    graph=build_pymc_model(model)
    import pymc as pm
    import arviz as az
    output_dir=Path(output_dir)
    with graph:
        posterior=pm.sample(draws=draws,tune=tune,chains=chains,cores=cores,
                            target_accept=.95,random_seed=model.meta["config"]["seed"],
                            return_inferencedata=True)
    posterior.to_netcdf(output_dir/"posterior.nc",engine="h5netcdf")
    summary=az.summary(posterior,var_names=["latent","rho","alpha","K","beta"])
    summary.to_csv(output_dir/"posterior_summary.csv")
    latent=posterior.posterior["latent"].values.reshape(-1,model.layout.size)
    chosen=latent[np.linspace(0,len(latent)-1,min(report_draws,len(latent)),dtype=int)]
    np.savez_compressed(output_dir/"posterior_report_draws.npz",theta=chosen)
    # This is a documented plug-in value for parameter tables only. Contributions
    # and predictive intervals are computed separately at individual draws.
    np.savez_compressed(output_dir/"fitted_parameters.npz",theta=latent.mean(axis=0),
                        prior_mean=model.prior_mean,prior_sd=model.prior_sd)
    divergences=int(posterior.sample_stats["diverging"].sum())
    max_rhat=float(summary.r_hat.max()) if "r_hat" in summary else None
    min_ess=float(summary.ess_bulk.min()) if "ess_bulk" in summary else None
    success=bool(chains>=2 and max_rhat is not None and np.isfinite(max_rhat) and
                 max_rhat<1.01 and divergences==0 and min_ess is not None and min_ess>=100)
    fit={"method":"NUTS","posterior_sampled":True,"success":success,"chains":chains,"draws":draws,"tune":tune,
         "divergences":divergences,"max_rhat":max_rhat,"min_bulk_ess":min_ess,"report_draws":len(chosen),
         "parameter_table_note":"parameter_estimates.csv uses posterior latent means; posterior_summary.csv contains posterior parameter summaries. Contributions average individual posterior draws.",
         "acceptance_note":"success requires >=2 chains, finite max R-hat<1.01, no divergences and min bulk ESS>=100; this is not a causal validity test."}
    (output_dir/"fit.json").write_text(json.dumps(fit,indent=2))
    return chosen,fit
