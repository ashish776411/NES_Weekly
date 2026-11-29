"""Historical scatter and controlled response curves are deliberately separate."""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def response_plot(model, theta_draws, output_dir, brand, region, vehicle, channel=None):
    if np.asarray(theta_draws).ndim==1:
        theta_draws=np.asarray(theta_draws)[None,:]
    b=model.meta["brands"].index(brand)
    r=model.meta["regions"].index(region)
    v=model.meta["vehicles"].index(vehicle)
    expected_channel=model.meta["channels"][model.channel[v]]
    if channel and channel!=expected_channel:
        raise ValueError(f"{vehicle} belongs to {expected_channel}, not {channel}.")
    volume_scale=model.meta["config"]["volume_unit_kg"]
    spend_scale=model.meta["config"]["spend_unit_inr"]
    s=model.data["spend"][model.warmup:,b,r,v]*spend_scale/100000
    history=[]
    for theta in theta_draws:
        f=model.forward(theta)
        history.append(np.column_stack([f["A"][:,b,r,v]*spend_scale/100000,
                                        f["usual"][:,b,r,v]*volume_scale,
                                        f["media"][:,b,r,v]*volume_scale,f["context"][:,b,r]]))
    avg=np.mean(history,axis=0)
    # Plot extends enough to display the asymptote direction, clearly marking extrapolation.
    k_values=[model.forward(t)["K"][b,v]*spend_scale/100000 for t in theta_draws]
    xmax=max(float(avg[:,0].max())*1.25,float(np.median(k_values))*4)
    grid=np.linspace(0,xmax,240)
    usual_curves=[]
    for theta in theta_draws:
        f=model.forward(theta)
        usual_curves.append(f["beta"][b,r,v]*volume_scale*grid/(f["K"][b,v]*spend_scale/100000+grid))
    curve=np.mean(usual_curves,axis=0)
    fig,axes=plt.subplots(1,3,figsize=(17,5.2),layout="constrained")
    fig.suptitle(f"{brand} | {region} | {expected_channel} | {vehicle}",fontsize=15,fontweight="bold")
    color=axes[0].scatter(s,avg[:,2],c=avg[:,3],cmap="viridis",s=19,alpha=.75)
    fig.colorbar(color,ax=axes[0],label="Non-media multiplier P")
    axes[0].set(title="Historical weekly scatter",xlabel="Weekly spend (INR lakh)",ylabel="Context-adjusted media impact (kg)")
    axes[1].plot(grid,curve,color="#1565c0",lw=2,label="Fitted response at P = 1")
    if len(theta_draws)>1:
        low,high=np.quantile(usual_curves,[.05,.95],axis=0)
        axes[1].fill_between(grid,low,high,color="#1565c0",alpha=.14,label="90% credible band")
    axes[1].scatter(avg[:,0],avg[:,1],s=12,color="#ef6c00",alpha=.5,label="Model-implied historical points")
    axes[1].axvspan(float(avg[:,0].max()),xmax,color="gray",alpha=.12,label="Beyond observed A range")
    axes[1].set(title="Concave curve in accumulated spend",xlabel="Accumulated input A (INR lakh)",ylabel="Reference-context impact (kg)")
    axes[1].legend(fontsize=7,loc="lower right")
    # Current-spend intervention with earlier adstock state held fixed at last observed week.
    weekly=np.linspace(0,max(s.max()*2,1),240)
    conditional=[]
    for theta in theta_draws:
        f=model.forward(theta)
        previous=f["all_A"][-2,b,r,v]
        carry=f["rho"][model.channel[v]]*previous
        future_a=weekly*100000/spend_scale+carry
        context=f["context"][-1,b,r]**f["alpha"]
        conditional.append(f["beta"][b,r,v]*volume_scale*future_a/(f["K"][b,v]+future_a)*context)
    conditional_mean=np.mean(conditional,axis=0)
    axes[2].plot(weekly,conditional_mean,lw=2,color="#00897b")
    if len(theta_draws)>1:
        low,high=np.quantile(conditional,[.05,.95],axis=0)
        axes[2].fill_between(weekly,low,high,color="#00897b",alpha=.14)
    axes[2].set(title=f"Current spend response: {model.meta['weeks'][-1]}\nPrior carryover and context held fixed",
                xlabel="Counterfactual weekly spend (INR lakh)",ylabel="Context-adjusted media impact (kg)")
    for ax in axes:
        ax.grid(alpha=.2)
        ax.set_ylim(bottom=0)
        ax.spines[["top","right"]].set_visible(False)
    output_dir=Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    slug=re.sub(r"[^a-zA-Z0-9_-]+","_",f"{brand}_{region}_{vehicle}")
    target=output_dir/f"response_{slug}.png"
    fig.savefig(target,dpi=160)
    plt.close(fig)
    pd.DataFrame({"accumulated_spend_inr":grid*100000,"reference_impact_kg":curve}).to_csv(output_dir/f"response_curve_{slug}.csv",index=False)
    pd.DataFrame({"counterfactual_weekly_spend_inr":weekly*100000,"conditional_impact_kg":conditional_mean,
                  "reference_week":model.meta["weeks"][-1]}).to_csv(output_dir/f"conditional_curve_{slug}.csv",index=False)
    pd.DataFrame({"week":model.meta["weeks"],"weekly_spend_inr":s*100000,"accumulated_input_inr":avg[:,0]*100000,
                  "reference_impact_kg":avg[:,1],"context_adjusted_impact_kg":avg[:,2],"context_multiplier":avg[:,3]}).to_csv(output_dir/f"historical_scatter_{slug}.csv",index=False)
    return target


def fit_plot(output_dir):
    output_dir=Path(output_dir)
    df=pd.read_csv(output_dir/"weekly_predictions.csv")
    groups=list(df.groupby(["brand","region"],sort=True))
    rows=max(1,(len(groups)+3)//4)
    fig,axes=plt.subplots(rows,4,figsize=(17,3*rows),sharex=True,layout="constrained",squeeze=False)
    for ax,((brand,region),rows) in zip(np.asarray(axes).ravel(),groups):
        rows=rows.sort_values("week")
        dates=pd.to_datetime(rows.week)
        ax.plot(dates,rows.actual_volume_kg/1000,color="#424242",lw=.9,label="Observed")
        ax.plot(dates,rows.predicted_volume_kg/1000,color="#1565c0",lw=1,label="Fitted mean")
        val=dates[rows.split.eq("validation")]
        test=dates[rows.split.eq("test")]
        if len(val): ax.axvspan(val.iloc[0],val.iloc[-1],color="#ffb300",alpha=.12)
        if len(test): ax.axvspan(test.iloc[0],test.iloc[-1],color="#43a047",alpha=.12)
        ax.set_title(f"{brand} | {region}",fontsize=10)
        ax.grid(alpha=.15)
    np.asarray(axes).ravel()[0].legend(fontsize=8)
    for ax in np.asarray(axes).ravel()[len(groups):]:
        ax.set_visible(False)
    fig.suptitle("Weekly volume in tonnes | yellow: validation | green: test",fontsize=14)
    fig.savefig(output_dir/"observed_vs_predicted.png",dpi=150)
    plt.close(fig)
