"""Auditable cost, demand and incremental-NR reports, including carryover tail."""
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd


def totals(problem, x, simulation):
    d = problem.data
    incremental_nr = simulation['incremental_nr']
    spend = float(x.sum()*d.unit)
    nr = float(incremental_nr.sum())
    return {'spend_inr': spend, 'predicted_incremental_volume_kg': float(simulation['incremental_volume'].sum()),
            'predicted_incremental_nr_inr': nr,
            'planning_weeks_incremental_nr_inr': float(incremental_nr[:d.Tp].sum()),
            'carryover_tail_incremental_nr_inr': float(incremental_nr[d.Tp:].sum()),
            'revenue_roas': nr/spend if spend > 0 else None}


def scenario_files(problem, x, out):
    d = problem.data
    out.mkdir(parents=True, exist_ok=True)
    sim = problem.simulate(x)
    allocation = d.plan.copy()
    allocation['spend_inr'] = (x*d.unit).reshape(-1)
    allocation['change_from_business_plan_inr'] = allocation.spend_inr-allocation.planned_spend_inr
    allocation.to_csv(out/'plan.csv', index=False)
    idx = pd.MultiIndex.from_product([d.all_weeks, d.brands, d.regions, d.vehicles], names=['week', 'brand', 'region', 'vehicle_id'])
    media = idx.to_frame(index=False)
    media['role'] = np.repeat(['planning']*d.Tp+['carryover_tail']*(d.T-d.Tp), d.E)
    media['media_channel'] = np.tile(d.buying.media_channel.to_numpy(), d.T)
    media['lever_id'] = np.tile(d.buying.lever_id.to_numpy(), d.T)
    plan_cost = np.zeros((d.T, d.E))
    plan_cost[:d.Tp] = problem.delivery.dot(x.T).T*d.unit
    for name, array in [('new_plan_spend_inr', plan_cost), ('outside_plan_fixed_spend_inr', d.outside*d.unit),
                        ('accumulated_spend_inr', sim['A']*d.unit), ('total_media_volume_kg', sim['media']),
                        ('reference_media_volume_kg', sim['reference_media']), ('incremental_volume_kg', sim['incremental_volume']),
                        ('incremental_nr_inr', sim['incremental_nr']), ('nr_per_kg', problem.prices)]:
        media[name] = array.reshape(-1)
    support = pd.read_csv(d.source/'historical_spend_support.csv')
    media = media.merge(support.drop(columns=['use']), on=['brand', 'region', 'vehicle_id'], how='left', validate='many_to_one')
    media['above_training_accumulated_max'] = media.accumulated_spend_inr > media.training_accumulated_max_inr
    media['above_training_weekly_spend_max'] = (media.new_plan_spend_inr+media.outside_plan_fixed_spend_inr) > media.training_spend_max_inr
    media.to_csv(out/'weekly_media_impacts.csv', index=False)
    weekly = d.features[['week', 'brand', 'region', 'role', 'net_realization_inr_per_kg']].copy()
    for name, array in [('baseline_volume_kg', d.base), ('context_multiplier', d.context),
                        ('adjusted_baseline_volume_kg', sim['base']), ('predicted_volume_kg', sim['total']),
                        ('reference_volume_kg', sim['reference_total']),
                        ('incremental_volume_kg', sim['incremental_volume'].reshape(d.T, d.B, d.R, d.V).sum(axis=-1)),
                        ('incremental_nr_inr', sim['incremental_nr'].reshape(d.T, d.B, d.R, d.V).sum(axis=-1))]:
        weekly[name] = array.reshape(-1)
    weekly['predicted_total_nr_inr'] = weekly.predicted_volume_kg*weekly.net_realization_inr_per_kg
    weekly.to_csv(out/'weekly_predictions.csv', index=False)
    # Signed log-path allocation of the nonmedia effect on baseline. Context
    # amplification of media stays with the media, matching original reports.
    s = d.log_context
    ratio = np.ones_like(s)
    np.divide(np.expm1(s), s, out=ratio, where=np.abs(s) > 1e-10)
    effects = d.base[..., None]*ratio[..., None]*d.log_multipliers
    nonmedia_idx = pd.MultiIndex.from_product([d.all_weeks, d.brands, d.regions, d.meta['features']], names=['week', 'brand', 'region', 'feature'])
    nonmedia = nonmedia_idx.to_frame(index=False)
    nonmedia['allocated_volume_kg'] = effects.reshape(-1)
    nonmedia.to_csv(out/'nonmedia_baseline_impacts.csv', index=False)
    summary = totals(problem, x, sim)
    summary['advisory_rows_above_training_accumulated_max'] = int(media.above_training_accumulated_max.sum())
    summary['constraints'] = d.check(x)
    (out/'summary.json').write_text(json.dumps(summary, indent=2))
    return summary, media


def write_comparison(problem, x, out, label, solver=None, extra_inputs=()):
    d = problem.data
    out = Path(out).resolve()
    # Never overwrite model/input files by accidentally using --out on a source.
    for protected in [d.source, d.model_path, Path(__file__).resolve().parents[1]/'example_run']:
        if out == protected or protected in out.parents:
            raise ValueError('Choose a separate output folder, outside planning inputs/model runs')
    out.mkdir(parents=True, exist_ok=True)
    baseline, baseline_media = scenario_files(problem, d.x0, out/'business_plan')
    scenario, scenario_media = scenario_files(problem, x, out/label)
    comparison = {'scenario': label, 'business_plan': baseline, label: scenario,
                  'predicted_nr_lift_inr': scenario['predicted_incremental_nr_inr']-baseline['predicted_incremental_nr_inr'],
                  'predicted_nr_lift_pct': 100*(scenario['predicted_incremental_nr_inr']/baseline['predicted_incremental_nr_inr']-1) if baseline['predicted_incremental_nr_inr'] else None,
                  'objective_includes_carryover_tail': True, 'all_inputs_are_synthetic': True,
                  'financial_definition': 'Model-equivalent consumer demand NR; revenue ROAS = incremental NR / new plan spend, not profit ROI',
                  'counterfactual': d.rules['revenue_counterfactual'],
                  'calendar': '53 Sun-Sat model buckets intersect Jan-Dec 2027; boundary buckets contain only budget-year spend; outputs forecast full model weeks',
                  'uncertainty': 'MAP point estimate only; no posterior uncertainty propagation'}
    (out/'comparison.json').write_text(json.dumps(comparison, indent=2))
    if solver:
        (out/'solver.json').write_text(json.dumps(solver, indent=2))
        pd.DataFrame(solver['history']).to_csv(out/'solver_history.csv', index=False)
    allocation = d.plan[['week', 'lever_id', 'brand', 'buying_scope', 'buying_region', 'media_channel', 'vehicle_id', 'is_locked']].copy()
    allocation['business_spend_inr'] = (d.x0*d.unit).reshape(-1)
    allocation['scenario_spend_inr'] = (x*d.unit).reshape(-1)
    allocation['change_inr'] = allocation.scenario_spend_inr-allocation.business_spend_inr
    allocation.to_csv(out/'allocation_comparison.csv', index=False)
    grouped = allocation.groupby(['brand', 'media_channel', 'vehicle_id'])[['business_spend_inr', 'scenario_spend_inr', 'change_inr']].sum().reset_index()
    grouped.to_csv(out/'spend_summary.csv', index=False)
    by_brand = pd.DataFrame({'business_incremental_nr_inr': baseline_media.groupby('brand').incremental_nr_inr.sum(),
                             'scenario_incremental_nr_inr': scenario_media.groupby('brand').incremental_nr_inr.sum()})
    by_brand.to_csv(out/'revenue_comparison_by_brand.csv')
    d.features.to_csv(out/'forecast_inputs_used.csv', index=False)
    used = [d.source/p for p in ['constraints.json', 'calendar.csv', 'business_plan_weekly.csv', 'buying_map.csv', 'adstock_states.csv', 'model_week_spend.csv', 'future_features.csv', 'bridge_spend_weekly.csv', 'historical_spend_support.csv']]
    used += list(d.model_path.glob('*.json')) + [d.model_path/'fitted_parameters.npz', d.model_path/'preprocessing.csv']
    used += [Path(p) for p in extra_inputs if p]
    code_root = Path(__file__).resolve().parents[1]
    code = list(code_root.glob('*.py'))+list((code_root/'planning').glob('*.py'))
    provenance = {'model_directory': str(d.model_path), 'input_directory': str(d.source),
                  'input_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in used},
                  'code_sha256': {str(p.relative_to(code_root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in code},
                  'python': platform.python_version()}
    import numpy, pandas, scipy, matplotlib
    provenance['versions'] = {name: mod.__version__ for name, mod in [('numpy', numpy), ('pandas', pandas), ('scipy', scipy), ('matplotlib', matplotlib)]}
    (out/'provenance.json').write_text(json.dumps(provenance, indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    cost = allocation.groupby('brand')[['business_spend_inr', 'scenario_spend_inr']].sum()/1e7
    cost.plot.bar(ax=axes[0], rot=0, color=['#a8bdd0', '#167d92'])
    (by_brand/1e7).plot.bar(ax=axes[1], rot=0, color=['#a8bdd0', '#167d92'])
    for ax, title in zip(axes, ['New plan spend (INR crore)', 'Predicted incremental NR, including tail (INR crore)']):
        ax.set_title(title)
        ax.set_xlabel('')
        ax.legend(['Business plan', label.capitalize()], fontsize=8)
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('Synthetic planning example · MAP point estimate')
    fig.tight_layout()
    fig.savefig(out/'plan_comparison.png', dpi=160)
    plt.close(fig)
    return comparison
