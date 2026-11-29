---
name: data-analyzer
description: Build and validate analytical datasets for the Media ROI multi-brand project from completed modelling, simulation and optimization runs. Use for weekly performance, signed media/nonmedia contributions, controlled spend-response grids, scenario comparisons, finance/planning summaries, Excel or BI exports, and refreshes with documented lineage. Reuse fitted results and preserve attribution, calendar, spend units, buying scopes and counterfactual definitions.
---

# Media ROI analytical dataset workflow

## 1. Resolve the request and inputs

Read `AGENTS.md` beside this file. Identify the requested audience, tables, dimensions, time scope, source runs and destination. Use CSV by default; record other requested formats. Ask only for missing choices that materially affect results.

Inventory supplied project files. Read run metadata, fit/solver diagnostics, comparison definitions, relevant code and CSV headers before transforming data. Resolve "latest completed run" from explicit run metadata or user selection; ask if multiple runs remain plausible. Do not select a different fit merely because its directory modification time is newer.

Set a request identifier, `model_run_id`, `analysis_run_id` and `scenario_id` as applicable. Use explicit source identifiers when available; otherwise derive stable identifiers from documented source hashes. Do not mix unrelated model fits, forecast assumptions or counterfactuals in a scenario comparison.

Distinguish observed-data inputs from generator ground truth. Read only approved observed files from a historical archive; do not extract unsafe paths or use `ground_truth/` to fill missing data or effects. Preserve the actual `is_synthetic` status; use unknown rather than assuming real data when provenance is missing.

### Current pipeline source map

Resolve paths relative to the supplied project or explicitly selected runs. The following are schema guides, not substitutes for inspection:

| Purpose | Sources |
|---|---|
| Historical totals | `<model_run>/weekly_predictions.csv`, `joined_observations.csv` |
| Historical vehicle spend/effects | `<model_run>/media_impacts.csv` |
| Historical feature effects | `<model_run>/non_media_impacts.csv`, `additive_components.csv` |
| Fitted definitions | `metadata.json`, `preprocessing.csv`, `parameter_estimates.csv`, `fitted_parameters.npz`, `fit.json`, reporting/model code |
| Existing response grids | `response_curve_*.csv`, `conditional_curve_*.csv`; preserve their different input bases |
| Buying-level scenario spend | `<planning_run>/<scenario>/plan.csv`, `allocation_comparison.csv` |
| Regional scenario impacts | `<planning_run>/<scenario>/weekly_media_impacts.csv`, `weekly_predictions.csv`, `nonmedia_baseline_impacts.csv` |
| Scenario meaning/status | `<planning_run>/comparison.json`, `solver.json`, `provenance.json`, `forecast_inputs_used.csv` |
| Planning structure | `<inputs>/calendar.csv`, `buying_map.csv`, `constraints.json`, `business_plan_weekly.csv`, `future_features.csv`, `adstock_states.csv`, `model_week_spend.csv` |

Treat historical and planning files with the same basename as separate schemas. Historical predictions contain `actual_volume_kg` and `neutral_baseline_kg`; planning predictions contain `reference_volume_kg`, `baseline_volume_kg` and incremental measures. Do not rename these as though they have identical meanings.

Inspect completed-run diagnostics before interpreting outputs. Retain failed/provisional status when the user requests such outputs; mark them explicitly instead of presenting them as a converged result. Preserve existing posterior intervals when present. Do not fabricate intervals for MAP estimates or combine interval endpoints by simple summation.

## 2. Define only the requested analytical products

Choose the required products below. Declare the composite primary key before creating each table. Prefix keys with the relevant run/model/scenario identifiers when combining sources.

### A. Weekly performance

Use grain `model_run_id × scenario_id × week × brand × region`.

Retain observed volume/NR when available, predicted volume, neutral baseline, adjusted baseline, context multiplier, media contribution, total spend and residual. Retain train/validation/test split for history and planning/tail role for scenarios. Leave future actuals and residuals null with an availability explanation.

Use `joined_observations.csv` for source actual NR and NR/kg; verify its brand-region-week keys before joining. Label `predicted_volume_kg * nr_per_kg` as model-implied total NR rather than booked revenue. Keep actual NR unchanged when it is already supplied.

Aggregate regional media spend to brand-region-week before joining to predictions. Do not repeat an entire brand-region outcome on every vehicle row and then sum it.

### B. Feature contributions

Use grain `model_run_id × scenario_id × week × brand × region × attribution_method × component_type × component_id`.

Provide baseline, signed nonmedia and media components with `impact_volume_kg`, relevant channel/vehicle identifiers and an explicit attribution definition. Keep channel/vehicle null for nonmedia and baseline rows. Keep attributed NR separate from incremental plan NR; when requested, derive attributed NR at fixed matching NR/kg and label that convention.

Use the default additive identity:

```
neutral baseline
+ sum(nonmedia allocation on baseline)
+ sum(context-adjusted vehicle contributions)
= predicted volume
```

Map historical `allocated_baseline_impact_kg` to the nonmedia component and `context_adjusted_impact_kg` to media. Prefer the already reconciled `additive_components.csv` where available. Map planning `allocated_volume_kg` from `nonmedia_baseline_impacts.csv` and `total_media_volume_kg` from `weekly_media_impacts.csv` to the equivalent convention.

Keep historical `allocated_total_impact_kg`, `allocated_media_interaction_impact_kg` and `counterfactual_total_impact_kg` as separately labelled views. Do not add total nonmedia allocation to context-adjusted media: that would allocate the media interaction twice. Do not sum one-feature-at-a-time counterfactuals as an additive decomposition. Keep observed-minus-predicted residual distinct from model feature impacts.

### C. Controlled response curves

Use grain `model_run_id × brand × region × vehicle_id × curve_context_id × response_basis × grid_index`.

Include `media_channel`, reference week/context, spend/input value in INR, input basis, volume response in kg, NR/kg if available, NR response where defined, and derivative/marginal response when requested. Reuse compatible saved grids first. Otherwise evaluate the saved parameters with frozen context; do not fit a curve to raw weekly scatter or refit the MMM.

Preserve the agreed equation:

```
P_t = exp(sum_i gamma_i * z_i,t)
A_j,t = spend_j,t + rho_channel(j) * A_j,t-1
R_j,t = beta_j * A_j,t / (K_j + A_j,t)
predicted_volume_t = B_t * P_t + P_t**alpha * sum_j R_j,t
```

Respect fitted levels: beta at brand-region-vehicle; K at brand-vehicle; rho at channel; gamma at brand-feature; alpha global. Use fitted preprocessing for z. Fitted arrays can use internal lakh/tonne units; convert consistently using saved metadata. Never apply a raw INR grid to K expressed in lakh.

Declare whether the input is accumulated spend, current-week spend with fixed starting carryover, steady-state weekly spend, or a specified multiweek schedule. Do not silently substitute one basis for another. For a current-week curve, freeze prior accumulated spend and use `A = spend + rho * prior_A`; for steady state use `A = spend / (1-rho)`. Record the evaluation horizon and reference context.

If expressing an increment versus zero current spend, subtract the matching zero-current-spend response while keeping prior carryover and context fixed. Total media contribution can remain positive at zero current spend. Do not force it through zero. Distinguish zero-current-spend from zero-all-new-plan-spend counterfactuals.

Validate increasing response and diminishing marginal returns for the controlled curve. A financial curve requires fixed, documented NR/kg within that curve context. Flag extrapolation against available training support; do not turn support ranges into business constraints. Preserve historical scatter separately because varying carryover/context can prevent it from tracing one controlled curve.

### D. Scenario spend and impacts

Maintain two facts:

- `plan_spend`: `analysis_run_id × scenario_id × plan_year × week × lever_id`. Include brand, scope, buying region, channel, vehicle, plan bucket, in-year days, original/scenario spend, bounds and locks.
- `plan_impacts`: `analysis_run_id × scenario_id × week × brand × region × vehicle_id`. Include role, lever, allocated new-plan spend, fixed outside-plan spend, accumulated spend, total media volume, reference media volume, incremental volume, incremental NR and NR/kg.

Use `plan.csv:spend_inr` as the actual scenario allocation. Its `planned_spend_inr` column remains the original baseline. Use baseline `business_plan_weekly.csv:planned_spend_inr` for the immutable business plan. Do not confuse the two columns.

Count buying-level national costs once. Use the supplied fractions only to allocate actual purchase cost into model regions; do not create investment weights. Regional allocated costs must sum back to the corresponding buying lever. Do not sum purchase costs and regional allocations together. Do not join buying spend to multiple regions without allocating it first.

Calculate financial measures using the saved run's reference:

```
incremental_NR_j,t = incremental_volume_kg_j,t * NR_per_kg_brand,region,t
scenario_lift_NR = scenario_incremental_NR - business_incremental_NR
revenue_ROAS = sum(incremental_NR over declared horizon) / sum(new-plan purchase spend)
```

For the bundled planning run, the common reference removes all new plan spend, including locked media only for this hypothetical reference. It preserves starting carryover, fixed outside-year spend and nonmedia assumptions. Feasible evaluated plans still preserve Billboards. Keep existing carryover out of new-plan incremental credit.

Keep planning and carryover-tail NR separately, alongside the combined objective. Keep fixed outside-year spend separate from budget-year spend. Preserve all 53 planning buckets for the 2027 example and the 26-week tail. Use `plan_year` and calendar overlap, not the year of the week-ending label, to select the business plan.

For vehicle/channel return rankings, aggregate incremental NR over the full selected plan-response horizon, including its declared tail, and match it to the new-plan spend. Recompute the ratio from sums; do not average weekly ROAS. Return null plus a reason when the denominator is zero. Do not use historical same-week media contribution divided by same-week spend as plan revenue ROAS. A quarter-specific investment return requires a dedicated spend-cohort counterfactual; do not infer it from calendar-quarter response totals.

Build original-versus-scenario comparisons only after aligning model identity, raw forecast assumptions, counterfactual, calendar and evaluation horizon. A scenario called `business_plan` in two different run folders may use different assumptions; include its parent run identity. Keep incompatible comparisons blocked or explicitly descriptive rather than presenting them as allocation lift.

### E. Summaries and dimensions

Aggregate requested brand, region, channel, vehicle and time summaries from the correct detailed fact. Sum flows such as spend, volume and NR; recompute ratios from their denominators. Treat price, NR/kg, distribution, context multipliers and accumulated-spend states as non-additive. Preserve the weekly source values or define an explicitly requested aggregation.

Provide dimensions/calendar and relationship notes when needed for BI. Use one-to-many dimension joins and document relationships. Avoid direct many-to-many joins between contribution, spend and outcome facts. Recompute aggregate accuracy metrics from actuals/predictions; do not average subgroup WAPE or R-squared values.

## 3. Transform safely and repeatably

Use explicit selected columns, key-based joins and merge-cardinality checks. Preserve identifiers as strings, dates in ISO format, full numeric precision and signed impacts. Reject missing or duplicate keys before aggregation. Do not deduplicate conflicts arbitrarily, fill missing impacts with zero, forward-fill outcomes, or fabricate absent assumptions.

Capture table-specific filters and transformations. Reuse existing project code where useful without modifying source runs. When adding reusable export code, require explicit source/destination arguments and run it on the requested inputs. Keep outputs in a separate directory such as `analytical_outputs/<request_id>/` within the user's chosen project destination.

Keep historical and forecast tables separate or label them clearly; never populate forecast actuals. Keep missing, zero, not-applicable and unavailable values distinct. Preserve negative nonmedia effects and valid negative scenario lift.

If edited Excel inputs or changed forecast assumptions no longer match the completed run, report that mismatch. Do not combine edited spends with old predicted effects. Request a corresponding completed simulation/optimization or an explicit instruction to run the relevant pipeline stage.

## 4. Validate before delivery

Write machine-readable check results with `check_id`, table, severity, expected value, actual value and status. Report:

1. Input availability, schema compatibility, model/run linkage and estimation/solver status.
2. Primary-key uniqueness, required-field completeness, date continuity and expected key coverage, including explicit zero-spend rows.
3. Join cardinality and unmatched keys before and after each relevant join.
4. Finite numeric values; nonnegative spend; positive NR/kg when a return is claimed; valid units and no accidental repeated scaling. Permit signed nonmedia allocations and scenario lift.
5. Additive component-to-prediction reconciliation per brand-region-week and after aggregation. Use absolute tolerance 1e-6 kg plus documented relative tolerance 1e-9 for exported floating-point volume.
6. Buying-to-regional cost reconciliation and detail-to-summary NR/volume totals. For budget and lock checks use absolute tolerance INR 0.01, not a percentage of the portfolio budget.
7. The annual plan total and every KitKat Billboards region-week lock, including zero rows; any supplied extra bounds/locks; no new spend in a declared zero-spend tail.
8. `incremental_volume_kg * matching_NR_per_kg = incremental_NR`; scenario-minus-business lift; correct planning/tail split and protected boundary weeks.
9. Controlled-curve units, frozen assumptions, monotonicity/concavity, basis and support labels.
10. Missing outputs, provisional runs and extrapolation advisories separately from failed integrity checks.

Mark failed required checks clearly and withhold a validated status for affected products. Preserve evidence rather than silently repairing the source. Complete independent valid products and identify exactly what is blocked. Never claim that a mathematical curve shape or a passed accounting check establishes real-world causality.

## 5. Deliver the requested datasets and definitions

Use stable descriptive names such as `weekly_performance.csv`, `feature_contributions.csv`, `response_curves.csv`, `plan_spend.csv`, `plan_impacts.csv` and `plan_comparison.csv`. Produce only the relevant tables; do not create empty files to imply coverage.

Include these supporting files with a dataset set:

- `data_dictionary.csv`: table, column, meaning, type, unit, null meaning, key membership and aggregation rule.
- `validation_report.json`: table coverage, required check results, warnings, failures, and overall/per-table status.
- `manifest.json`: request specification, generated-at UTC, output schemas/row counts/keys/hashes, source paths/hashes, run/model/scenario identifiers, synthetic status, filters, transformations, units, attribution convention, reference/horizon, estimation status and unresolved issues. Exclude its own hash to avoid a circular checksum.
- `dataset_notes.md`: audience, grain, usage examples, joins, metric meanings, forecast/actual distinction and material limitations. Keep the notes brief.

Verify each declared output exists and its row count/schema matches the manifest. Save deliverables through the environment's supported persistent file mechanism when available. End with links, source scope and a concise account of checks and limitations. Create analytical datasets only when requested; this skill file itself is an instruction, not a dataset build request.
