"""Offline, guardrailed natural-language interface for planning scenarios.

This is intentionally a small deterministic phrase interpreter, not a general
language model. It only executes requests it can map to validated operations.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from .data import DEFAULT_INPUTS, PlanningData
from .simulation import PlanProblem
from .optimizer import maximize
from .reporting import write_comparison


def _canon(text):
    return re.sub(r"[^a-z0-9]+", " ", str(text).casefold()).strip()


def _find_catalog_name(text, names):
    """Return the longest whole-phrase catalog match in text, if any."""
    haystack = f" {_canon(text)} "
    matches = []
    for name in names:
        normalized = _canon(name)
        if normalized and f" {normalized} " in haystack:
            matches.append((len(normalized), name))
    return max(matches, default=(0, None))[1]


def _vehicle_alias(text, data):
    aliases = {}
    labels = data.meta.get('vehicle_labels', [])
    label_by_vehicle = dict(zip(data.vehicles, labels))
    for vehicle in data.vehicles:
        aliases[_canon(vehicle)] = vehicle
        label = label_by_vehicle.get(vehicle)
        if label:
            aliases[_canon(label)] = vehicle
    aliases.update({'youtube': 'youtube', 'you tube': 'youtube'})
    found = []
    normalized = f" {_canon(text)} "
    for alias, value in aliases.items():
        if alias and f" {alias} " in normalized:
            found.append((len(alias), value))
    return max(found, default=(0, None))[1]


def _entity_filter(data, brand, entity_text):
    """Resolve a channel or vehicle to the plan rows it denotes."""
    vehicle = _vehicle_alias(entity_text, data)
    if vehicle and vehicle in data.plan.vehicle_id.unique():
        mask = (data.plan.brand == brand) & (data.plan.vehicle_id == vehicle)
        return mask.to_numpy(), vehicle

    channels = list(data.plan.media_channel.dropna().unique())
    channel = _find_catalog_name(entity_text, channels)
    if channel is None:
        aliases = {'tv': 'Television', 'television': 'Television'}
        normalized = _canon(entity_text)
        for alias, canonical in aliases.items():
            if re.search(rf"\b{re.escape(alias)}\b", normalized):
                channel = next((c for c in channels if _canon(c) == _canon(canonical)), None)
                break
    if channel:
        mask = (data.plan.brand == brand) & (data.plan.media_channel == channel)
        return mask.to_numpy(), channel
    return None, None


def _extract_transfer(text, data):
    # This first interpreter handles whole-plan transfers only. It must not
    # silently broaden a region-, week-, quarter-, or year-specific request.
    scoped = re.search(r"\b(q[1-4]|quarter|month|during|between|per\s+week|each\s+week|week\s+(?:ending|of|\d))\b", text, re.I)
    named_region = _find_catalog_name(text, data.regions)
    all_regions = bool(re.search(r"\ball\s+regions\b", text, re.I))
    if scoped or (named_region and not all_regions):
        raise ValueError("This first offline version only handles whole-plan transfers. It does not yet translate region- or time-limited transfers; no scenario was run.")
    percent = re.search(r"\b(\d+(?:\.\d+)?)\s*%", text)
    if not percent:
        return None
    match = re.search(r"\bfrom\s+(.+?)\s+to\s+(.+?)(?:\s+(?:and then|then|during|in|for|over|across)\b|[.,;]|$)", text, re.I)
    if not match:
        return None
    brand = _find_catalog_name(text, data.brands)
    if not brand:
        raise ValueError("I couldn't find a brand from the planning data in that request. Available brands: " + ', '.join(data.brands))
    source_mask, source_name = _entity_filter(data, brand, match.group(1))
    target_mask, target_name = _entity_filter(data, brand, match.group(2))
    if source_mask is None or target_mask is None:
        available = sorted(set(data.plan.loc[data.plan.brand == brand, 'media_channel'].tolist()))
        vehicles = sorted(set(data.plan.loc[data.plan.brand == brand, 'vehicle_id'].tolist()))
        raise ValueError(f"I couldn't resolve the source and destination from the plan. Channels: {', '.join(available)}. Vehicles: {', '.join(vehicles)}.")
    if source_name == target_name or (source_mask & target_mask).any():
        raise ValueError("The source and destination resolve to overlapping plan rows.")
    if not (0 < float(percent.group(1)) <= 100):
        raise ValueError("The transfer percentage must be greater than 0 and at most 100.")
    return {'brand': brand, 'source': source_name, 'target': target_name,
            'source_mask': source_mask, 'target_mask': target_mask,
            'fraction': float(percent.group(1))/100}


def _extract_additional_spend(text, data):
    amount = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:cr|crore)\b", text, re.I)
    if not amount or not re.search(r"\b(additional|extra|on top|increase)\b", text, re.I):
        return None
    scoped = re.search(r"\b(q[1-4]|quarter|month|during|between|per\s+week|each\s+week|week\s+(?:ending|of|\d))\b", text, re.I)
    named_region = _find_catalog_name(text, data.regions)
    all_regions = bool(re.search(r"\ball\s+regions\b", text, re.I))
    if scoped or (named_region and not all_regions):
        raise ValueError("This first version only evaluates additional spend across the full 2027 plan period; it cannot target selected weeks or regions.")
    brand = _find_catalog_name(text, data.brands)
    if not brand:
        raise ValueError("I couldn't find a brand from the planning data in that request. Available brands: " + ', '.join(data.brands))
    target_mask, target_name = _entity_filter(data, brand, text)
    if target_mask is None:
        vehicles = sorted(set(data.plan.loc[data.plan.brand == brand, 'vehicle_id'].tolist()))
        raise ValueError(f"I couldn't resolve the destination to a channel or vehicle for {brand}. Available vehicles: {', '.join(vehicles)}.")
    return {'brand': brand, 'target': target_name,
            'target_mask': target_mask, 'amount_inr': float(amount.group(1))*1e7}


def _additional_spend_plan(data, addition):
    start = data.x0.reshape(-1).copy()
    eligible = addition['target_mask'] & ~data.locked.reshape(-1)
    weights = start[eligible]
    if weights.sum() <= 0:
        raise ValueError("The destination has no existing spend to define a proportional weekly and regional schedule.")
    amount_internal = addition['amount_inr']/data.unit
    candidate = start
    candidate[eligible] += amount_internal*weights/weights.sum()
    candidate = candidate.reshape(data.Tp, data.L)
    check = data.check(candidate)
    row_errors = max(check['maximum_lock_error_inr'], check['maximum_lower_bound_violation_inr'],
                     check['maximum_upper_bound_violation_inr'])
    if row_errors > .01:
        raise ValueError(f"The additional spend violates row bounds or locks: {check}")
    return candidate, check


def _extract_period_cut(text, data):
    percent = re.search(r"\b(\d+(?:\.\d+)?)\s*%", text)
    if not percent or not re.search(r"\b(reduce|cut|decrease|lower)\b", text, re.I):
        return None
    if not re.search(r"\b(second\s+half|h2)\b", text, re.I):
        raise ValueError("This reduction scenario currently supports the second half of the planning year only.")
    start, end = data.rules['plan_start'], data.rules['plan_end']
    if not re.search(r"\b2027\b", text):
        print("I interpret 'second half' as July 1–December 31, 2027, the bundled planning year.")
        answer = input("Proceed with that period? [y/N] ").strip().casefold()
        if answer not in {'y', 'yes'}:
            raise ValueError("No run started. Specify the planning year and half-year period.")
    start, end = '2027-07-01', '2027-12-31'
    if start < data.rules['plan_start'] or end > data.rules['plan_end']:
        raise ValueError("The requested second-half dates are not covered by the active planning inputs.")
    brand = _find_catalog_name(text, data.brands)
    if not brand:
        raise ValueError("I couldn't find a brand from the planning data in that request. Available brands: " + ', '.join(data.brands))
    target, vehicle_or_channel = _entity_filter(data, brand, text)
    if target is None:
        raise ValueError(f"I couldn't resolve a YouTube or channel selection for {brand} from the planning data.")
    cal = data.calendar
    weeks = set(cal.loc[(cal.plan_end_in_week >= start) & (cal.plan_start_in_week <= end), 'week'].astype(str))
    rows_in_period = data.plan.week.astype(str).isin(weeks).to_numpy()
    mask = target & rows_in_period
    if not mask.any():
        raise ValueError(f"No {brand} {vehicle_or_channel} spend rows overlap {start} through {end}.")
    fraction = float(percent.group(1))/100
    if not (0 < fraction <= 1):
        raise ValueError("The reduction percentage must be greater than 0 and at most 100.")
    if re.search(r"\b(to|reallocate|transfer|shift)\b", text, re.I):
        raise ValueError("This request also mentions moving the saved budget. This reduction mode leaves it unspent; transfers require a separately specified destination and allocation.")
    return {'brand': brand, 'target': vehicle_or_channel, 'mask': mask, 'request': text,
            'fraction': fraction, 'period_start': start, 'period_end': end}


def _run_period_cut(data, cut, out):
    leaves_unspent = re.search(r"\b(leave|keep)\b.{0,25}\b(unspent|unused)\b|\b(reduce|lower)\b.{0,20}\b(total|overall)\s+(plan\s+)?budget\b", cut['request'], re.I)
    if not leaves_unspent:
        print("This reduction lowers total plan spend only if the saved amount stays unspent.")
        answer = input("Should I leave the saved budget unspent? [y/N] ").strip().casefold()
        if answer not in {'y', 'yes'}:
            print("No run started. Reallocation needs a specified destination and schedule, which this version does not support for H2 cuts.")
            return
    start = data.x0.reshape(-1).copy()
    selected = cut['mask'] & ~data.locked.reshape(-1)
    before = float(start[selected].sum())
    if before <= 0:
        raise ValueError("The selected brand/vehicle has no movable spend during the requested period.")
    cut_internal = before*cut['fraction']
    candidate = start
    candidate[selected] *= (1-cut['fraction'])
    candidate = candidate.reshape(data.Tp, data.L)
    check = data.check(candidate)
    row_errors = max(check['maximum_lock_error_inr'], check['maximum_lower_bound_violation_inr'],
                     check['maximum_upper_bound_violation_inr'])
    if row_errors > .01:
        raise ValueError(f"The reduction violates row bounds or locks: {check}")

    destination = _unique_output(out)
    destination.mkdir(parents=True, exist_ok=False)
    problem = PlanProblem(data)
    base, scenario = problem.simulate(data.x0), problem.simulate(candidate)
    bv, sv = base['incremental_volume'].sum(axis=1), scenario['incremental_volume'].sum(axis=1)
    bn, sn = base['incremental_nr'].sum(axis=1), scenario['incremental_nr'].sum(axis=1)
    volume_change, nr_change = sv-bv, sn-bn
    d = data
    summary = {
        'scenario_type': 'time_limited_spend_reduction', 'brand': cut['brand'], 'destination': cut['target'],
        'period_start': cut['period_start'], 'period_end': cut['period_end'],
        'reduction_fraction': cut['fraction'], 'spend_reduced_inr': float(cut_internal*d.unit),
        'released_budget_treatment': 'left unspent; total plan spend decreases',
        'business_plan_spend_inr': float(d.x0.sum()*d.unit),
        'scenario_spend_inr': float(candidate.sum()*d.unit),
        'business_plan_incremental_volume_kg': float(bv.sum()),
        'scenario_incremental_volume_kg': float(sv.sum()),
        'incremental_volume_change_kg': float(volume_change.sum()),
        'business_plan_incremental_nr_inr': float(bn.sum()),
        'scenario_incremental_nr_inr': float(sn.sum()),
        'incremental_nr_change_inr': float(nr_change.sum()),
        'planning_period_volume_change_kg': float(volume_change[:d.Tp].sum()),
        'carryover_tail_volume_change_kg': float(volume_change[d.Tp:].sum()),
        'planning_period_incremental_nr_change_inr': float(nr_change[:d.Tp].sum()),
        'carryover_tail_incremental_nr_change_inr': float(nr_change[d.Tp:].sum()),
        'locked_rows_preserved': check['maximum_lock_error_inr'] <= .01,
        'row_bounds_respected': row_errors <= .01,
        'annual_budget_reduction_matches': abs(float(d.x0.sum()*d.unit)-float(candidate.sum()*d.unit)-float(cut_internal*d.unit)) <= .01,
        'uncertainty': 'MAP point estimate; no posterior uncertainty propagation',
        'data_scope': 'Bundled synthetic planning data; conditional model predictions, not guaranteed causal outcomes.'
    }
    d.plan.assign(scenario_spend_inr=(candidate*d.unit).reshape(-1),
                  change_from_business_plan_inr=((candidate-d.x0)*d.unit).reshape(-1)).to_csv(destination/'plan.csv', index=False)
    import pandas as pd
    pd.DataFrame({'week': d.all_weeks, 'incremental_volume_change_kg': volume_change,
                  'incremental_nr_change_inr': nr_change}).to_csv(destination/'weekly_comparison.csv', index=False)
    (destination/'summary.json').write_text(json.dumps(summary, indent=2))
    print(f"Simulation complete. Output: {destination.resolve()}")
    print(f"Spend reduced: INR {summary['spend_reduced_inr']:,.0f}; saved budget left unspent.")
    print(f"Change in predicted incremental volume vs business plan: {summary['incremental_volume_change_kg']:+,.0f} kg")
    print(f"Change in predicted incremental net revenue vs business plan: INR {summary['incremental_nr_change_inr']:+,.0f}")
    print("Results are conditional predictions from the synthetic MAP model.")


def _run_additional_spend(data, addition, out):
    candidate, check = _additional_spend_plan(data, addition)
    destination = _unique_output(out)
    destination.mkdir(parents=True, exist_ok=False)
    problem = PlanProblem(data)
    base, scenario = problem.simulate(data.x0), problem.simulate(candidate)
    base_volume = base['incremental_volume'].sum(axis=1)
    scenario_volume = scenario['incremental_volume'].sum(axis=1)
    base_nr = base['incremental_nr'].sum(axis=1)
    scenario_nr = scenario['incremental_nr'].sum(axis=1)
    d = data
    weeks = d.all_weeks
    summary = {
        'scenario_type': 'additional_spend',
        'brand': addition['brand'],
        'destination': addition['target'],
        'additional_spend_inr': addition['amount_inr'],
        'allocation_rule': 'proportional to existing destination spend across all planning weeks and regions',
        'business_plan_spend_inr': float(d.x0.sum()*d.unit),
        'scenario_spend_inr': float(candidate.sum()*d.unit),
        'business_plan_incremental_volume_kg': float(base_volume.sum()),
        'scenario_incremental_volume_kg': float(scenario_volume.sum()),
        'incremental_volume_change_kg': float((scenario_volume-base_volume).sum()),
        'business_plan_incremental_nr_inr': float(base_nr.sum()),
        'scenario_incremental_nr_inr': float(scenario_nr.sum()),
        'incremental_nr_change_inr': float((scenario_nr-base_nr).sum()),
        'planning_period_volume_change_kg': float((scenario_volume[:d.Tp]-base_volume[:d.Tp]).sum()),
        'carryover_tail_volume_change_kg': float((scenario_volume[d.Tp:]-base_volume[d.Tp:]).sum()),
        'planning_period_incremental_nr_change_inr': float((scenario_nr[:d.Tp]-base_nr[:d.Tp]).sum()),
        'carryover_tail_incremental_nr_change_inr': float((scenario_nr[d.Tp:]-base_nr[d.Tp:]).sum()),
        'annual_budget_inr': float(d.budget*d.unit),
        'scenario_budget_inr': float(candidate.sum()*d.unit),
        'constraint_checks': {
            'locked_rows_preserved': check['maximum_lock_error_inr'] <= .01,
            'row_bounds_respected': max(check['maximum_lower_bound_violation_inr'], check['maximum_upper_bound_violation_inr']) <= .01,
            'annual_budget_increased_as_requested': abs(float(candidate.sum()*d.unit)-float(d.budget*d.unit)-addition['amount_inr']) <= .01,
        },
        'uncertainty': 'MAP point estimate; no posterior uncertainty propagation',
        'data_scope': 'Bundled synthetic planning data; conditional model predictions, not guaranteed causal outcomes.'
    }
    d.plan.assign(
        scenario_spend_inr=(candidate*d.unit).reshape(-1),
        change_from_business_plan_inr=((candidate-d.x0)*d.unit).reshape(-1)
    ).to_csv(destination/'plan.csv', index=False)
    import pandas as pd
    pd.DataFrame({
        'week': weeks,
        'business_plan_incremental_volume_kg': base_volume,
        'scenario_incremental_volume_kg': scenario_volume,
        'incremental_volume_change_kg': scenario_volume-base_volume,
        'business_plan_incremental_nr_inr': base_nr,
        'scenario_incremental_nr_inr': scenario_nr,
        'incremental_nr_change_inr': scenario_nr-base_nr,
    }).to_csv(destination/'weekly_comparison.csv', index=False)
    (destination/'summary.json').write_text(json.dumps(summary, indent=2))
    print(f"Simulation complete. Output: {destination.resolve()}")
    print(f"Additional spend: INR {addition['amount_inr']:,.0f} for {addition['brand']} {addition['target']}.")
    print(f"Incremental volume change vs business plan: {summary['incremental_volume_change_kg']:+,.0f} kg")
    print(f"Incremental net revenue change vs business plan: INR {summary['incremental_nr_change_inr']:+,.0f}")
    print("Allocation: proportional to existing destination spend across the 2027 weeks and regions.")
    print("Results are conditional predictions from the synthetic MAP model.")


def _transfer_plan(data, transfer):
    """Apply a percent cut and proportional destination schedule."""
    start = data.x0.reshape(-1).copy()
    source = transfer['source_mask']
    target = transfer['target_mask']
    source_rows = source & ~data.locked.reshape(-1)
    target_rows = target & ~data.locked.reshape(-1)
    source_total = float(start[source_rows].sum())
    if source_total <= 0:
        raise ValueError("There is no movable spend in the selected source rows.")
    moved = source_total * transfer['fraction']
    target_weights = start[target_rows]
    if target_weights.sum() <= 0:
        raise ValueError("The destination has no existing spend to use as a proportional weekly allocation. Specify a weekly allocation rule or provide a nonzero destination plan.")
    candidate = start
    candidate[source_rows] *= (1-transfer['fraction'])
    candidate[target_rows] += moved * target_weights/target_weights.sum()
    candidate = candidate.reshape(data.Tp, data.L)
    checks = data.check(candidate)
    if not checks['feasible']:
        raise ValueError(f"The generated plan violates current constraints: {checks}")
    return candidate, moved, checks


def _intent(text):
    value = _canon(text)
    optimize = any(w in value.split() for w in ('optimize', 'optimise', 'optimization', 'optimisation', 'optimal', 'best', 'recommend', 'recommended'))
    simulate = any(w in value.split() for w in ('simulate', 'simulation', 'scenario'))
    transfer = bool(re.search(r"\b(move|shift|transfer|reduce)\b", value))
    additional_scenario = bool(re.search(r"\b(if i spend|additional spend|additional|extra spend|what if)\b", value))
    if optimize and simulate:
        return None
    if optimize:
        return 'optimize'
    if simulate or transfer or additional_scenario:
        return 'simulate'
    return None


def _unsupported_optimizer_constraint(text):
    value = f" {_canon(text)} "
    hints = (' from ', ' at least ', ' no less than ', ' floor ', ' share ',
             ' percentage ', ' percent ', ' reduce ', ' shift ', ' move ', ' cap ')
    return (any(hint in value for hint in hints)
            or bool(re.search(r"\b\d+(?:\.\d+)?\s*%", text)))


def _unique_output(path):
    path = Path(path)
    if not path.exists():
        return path
    index = 2
    while path.with_name(f'{path.name}_{index}').exists():
        index += 1
    return path.with_name(f'{path.name}_{index}')


def _run(text, data, out):
    intent = _intent(text)
    if intent is None:
        print("I couldn't tell whether you want a simulation or an optimization.")
        answer = input("Should I simulate your proposed plan or optimize the allocation? ").strip()
        if _intent(answer) == 'simulate':
            text += ' simulate'
        elif _intent(answer) == 'optimize':
            text += ' optimize'
        intent = _intent(text)
        if intent is None:
            raise ValueError("No run started. Please say 'simulate' or 'optimize' and restate the request.")
    problem = PlanProblem(data)
    if intent == 'optimize':
        if _unsupported_optimizer_constraint(text):
            raise ValueError("This request appears to contain a custom or aggregate allocation constraint. The current optimizer supports the fixed annual budget, per-row bounds, and locked rows only; it won't approximate or silently ignore that constraint.")
        start, solver = maximize(problem)
        if not solver['success']:
            raise ValueError("The optimizer did not meet its convergence tolerance. It wrote a provisional result; inspect solver.json before using it.")
        destination = _unique_output(out)
        result = write_comparison(problem, start, destination, 'optimized', solver)
        print(f"Optimization complete. Output: {destination.resolve()}")
        print(f"Predicted incremental volume: {result['optimized']['predicted_incremental_volume_kg']:,.0f} kg")
        print(f"Predicted incremental net revenue: INR {result['optimized']['predicted_incremental_nr_inr']:,.0f}")
        print(f"Lift vs business plan: {result['predicted_nr_lift_pct']:.3f}% (INR {result['predicted_nr_lift_inr']:,.0f})")
        return

    transfer = _extract_transfer(text, data)
    addition = _extract_additional_spend(text, data)
    if addition is not None:
        if not re.search(r"\b(proportionally|proportional|same proportion|current weekly schedule)\b", text, re.I):
            print("KitKat YouTube is regional. I can distribute the added spend proportionally across its existing regions and weekly schedule.")
            answer = input("Use that allocation? [y/N] ").strip().casefold()
            if answer not in {'y', 'yes'}:
                print("No run started. Specify the allocation across regions and weeks.")
                return
        _run_additional_spend(data, addition, out)
        return
    cut = _extract_period_cut(text, data)
    if cut is not None:
        _run_period_cut(data, cut, out)
        return
    if transfer is None:
        raise ValueError("I can currently simulate percentage transfers phrased like: 'Simulate moving 5% of KitKat Television spend to KitKat YouTube, using proportional weekly schedules.'")
    if not re.search(r"\b(annual|year|total|overall)\b", text, re.I):
        print("I interpret the percentage as a share of the selected source's total 2027 plan spend.")
        answer = input("Proceed with that interpretation? [y/N] ").strip().casefold()
        if answer not in {'y', 'yes'}:
            print("No run started. Please specify the percentage base (for example, total annual source spend).")
            return
    if not re.search(r"\b(proportionally|proportional|same proportion|current weekly schedule)\b", text, re.I):
        print("I need a weekly allocation rule. This first version supports reducing source rows proportionally and adding the funds to destination rows in proportion to their current spend.")
        answer = input("Use proportional weekly schedules for both sides? [y/N] ").strip().casefold()
        if answer not in {'y', 'yes'}:
            print("No run started. This version only supports the proportional schedule rule.")
            return
    candidate, moved, checks = _transfer_plan(data, transfer)
    destination = _unique_output(out)
    result = write_comparison(problem, candidate, destination, 'scenario')
    base = result['business_plan']
    scenario = result['scenario']
    volume_lift = scenario['predicted_incremental_volume_kg']-base['predicted_incremental_volume_kg']
    nr_lift = result['predicted_nr_lift_inr']
    print(f"Simulation complete. Output: {destination.resolve()}")
    print(f"{transfer['brand']}: moved INR {moved*data.unit:,.0f} from {transfer['source']} to {transfer['target']}.")
    print(f"Plan constraints: passed (annual budget error INR {checks['annual_budget_error_inr']:.2f}; locked spend preserved).")
    print(f"Change in predicted incremental volume vs business plan: {volume_lift:+,.0f} kg")
    print(f"Change in predicted incremental net revenue vs business plan: INR {nr_lift:+,.0f}")
    print("These are synthetic-data MAP model predictions, not a guarantee of realized sales.")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Budget Planning Assistant (offline phrase interpreter)")
    parser.add_argument('--inputs', default=str(DEFAULT_INPUTS), help='Planning input folder')
    parser.add_argument('--model-run', help='Optional converged MAP run; default is bundled model')
    parser.add_argument('--out', default='assistant_results', help='Output folder; existing folders are not overwritten')
    parser.add_argument('--request', help='Natural-language request; omit to enter an interactive session')
    args = parser.parse_args(argv)
    try:
        data = PlanningData(args.inputs, args.model_run)
    except Exception as exc:
        print(f"Could not load planning data: {exc}", file=sys.stderr)
        return 2

    print("Budget Planning Assistant (offline mode; supported request patterns only)")
    print("Brands:", ', '.join(data.brands))
    print("Regions:", ', '.join(data.regions))
    print("Channels:", ', '.join(sorted(set(data.plan.media_channel))))
    print("Vehicles:", ', '.join(sorted(set(data.plan.vehicle_id))))
    if args.request:
        requests = [args.request]
    else:
        print("Enter a simulation or optimization request, or 'quit' to exit.")
        requests = []
    while True:
        if requests:
            text = requests.pop(0)
        else:
            try:
                text = input("You> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
        if not text:
            if args.request:
                return 2
            continue
        if _canon(text) in {'quit', 'exit'}:
            return 0
        try:
            _run(text, data, Path(args.out))
        except (ValueError, KeyError) as exc:
            print(f"Assistant> {exc}")
        if args.request:
            return 0


if __name__ == '__main__':
    raise SystemExit(main())
