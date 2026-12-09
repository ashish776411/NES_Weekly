# Simulation and optimization

Run commands from the repository root. The planning code expects inputs in
`planning_inputs/2027`. That bundle, saved model runs and generated example
outputs are not included in the current public GitHub snapshot, so the planning
commands below require those inputs to be supplied separately. No model training
is needed when a compatible saved fit is available. Core dependencies are
NumPy, pandas, SciPy and matplotlib; optional Bayesian dependencies are not
required for planning.

## Commands

```bash
python -m pip install -r requirements.txt
python run_pipeline.py simulate --out simulation_results
python run_pipeline.py simulate --plan examples/scenario_plan.csv --out scenario_results
python run_pipeline.py optimize --out optimization_results
python -m unittest discover -s tests -v
```

### Budget Planning Assistant

The offline, rule-based CLI can be started with `python run_pipeline.py assistant`.
It uses the current planning catalog and does not require an API key.
The first version supports whole-plan percentage transfers for one brand, with
proportional cuts from the source schedule and proportional additions to an
already-spending destination. It also supports explicit additional-spend
simulations for one brand and destination, increasing scenario spend while
preserving row bounds and locks, and percentage cuts over selected vehicle rows
in H2 2027 when savings remain unspent. It asks before applying proportional
schedule defaults or assuming savings treatment. These are simulations; the
optimizer still holds the annual budget fixed. It also accepts unconstrained
optimization requests under the existing annual budget, row bounds and locks.
It rejects custom aggregate optimizer constraints and other region/time-limited
scenarios; it does not silently approximate them. This is a bounded phrase
interpreter, not a general-purpose language model.

Example:

```bash
python run_pipeline.py assistant --request "Simulate moving 5% of KitKat Television annual spend to KitKat YouTube proportionally across the current weekly schedules."
```

Use `python run_pipeline.py simulate --help` or `optimize --help` for all flags.
Equivalent entry points are `python -m planning.cli simulate` and `optimize`.

`simulate` evaluates the business plan by default. `--plan candidate.csv` scores
another feasible allocation. Candidate CSV columns are `week`, `lever_id` and
`spend_inr`; `planned_spend_inr` is also accepted. There must be one row for every
expected week-lever pair, including explicit zeros. Rows may be reordered.
Use `examples/scenario_plan.csv` or `optimization_results/optimized/plan.csv`
as a template. Spend stays in INR; the program handles internal unit conversion.

`optimize` starts from the supplied plan (or a better feasible candidate with
`--plan`) and writes the recommended continuous allocation. No buying platform
is updated. Baseline input files are never overwritten. Choose a separate output
folder; rerunning the same command replaces its generated reports.

## What the objective means

For a fixed fitted model and future nonmedia/NR assumptions:

```
A_j,t(x) = delivered_new_plan_spend_j,t(x)
           + outside_plan_fixed_spend_j,t + rho[channel(j)] * A_j,t-1
media_kg_j,t(x) = P_t**alpha * beta_j * A_j,t(x) / (K_j + A_j,t(x))
incremental_kg_j,t(x) = media_kg_j,t(x) - media_kg_j,t(zero_new_plan)
incremental_NR(x) = sum_t,brand,region,vehicle incremental_kg_j,t(x) * NR_per_kg_t
maximize incremental_NR(x), subject to the business constraints below
```

The full volume prediction still follows the agreed equation:
`predicted_kg = B_t * P_t + sum_j media_kg_j,t`. Beta and K are fitted to volume;
financial response comes from multiplying incremental kg by the matching NR/kg.
The simulator reuses the exact fitted parameter layout, training reference/scale,
trend, annual Fourier terms, signed nonmedia gamma, channel decay and alpha.
It does not train parameters on the future plan or future sales labels.

The common reference removes **all new 2027 plan spend**, including Billboards,
only for this hypothetical financial comparison. It preserves the initial
adstock, outside-year spending and nonmedia assumptions. Thus existing carryover
is excluded from the incremental effect of the new plan. Every *feasible actual
plan* preserves the Billboards lock. The reported lift is optimized incremental
NR minus business-plan incremental NR under the same reference.

`revenue_roas = incremental_NR / new_plan_spend`. Because spend is fixed,
maximizing incremental NR also maximizes this ratio. Profit ROI would require
contribution margin/cost information and is not calculated. These are predicted
consumer demand equivalents, not booked shipment revenue or accounting profit.
The module implements fixed-budget maximization. Minimum spend to reach an NR
target is a separate optimization problem and is not implemented in this release.

## Calendar and carryover

The synthetic plan uses **1 January–31 December 2027**. The original model uses
Sunday–Saturday weeks labelled by Saturday, so 53 intersecting model buckets
cover all 365 calendar days. The first bucket has two budget-year days and the
last has six; the final label is 1 January 2028. Do not filter that row out by
the year in the week label. Bucket numbers are not ISO week numbers.

The initial accumulated state is the close of 26 December 2026, including the
eight synthetic bridge weeks after the observed history. The five fixed days
27–31 December complete the first model week; their cost is outside the annual
budget. Only `outside_plan_fixed_spend_inr` is added from `model_week_spend.csv`;
its cached baseline plan is not added a second time. There is no new tail spend.

The objective includes the 53 planning buckets plus **26 carryover tail weeks**
through 1 July 2028. Reports separate planning and tail NR. Volume is forecast
for full model weeks; exact annual spend proration does not identify daily
volume. Do not interpret the objective as strictly calendar-year booked NR.

## Constraints and edits

The authoritative baseline is `business_plan_weekly.csv`; the portfolio budget
and structural rules are in `constraints.json`. The current budget is
INR 2,213,553,700.1134834 (about INR 221.36 crore). Supported constraints are:

- The sum of new purchase-level spends equals the annual budget.
- Spend is nonnegative and respects `lower_bound_inr` / `upper_bound_inr` per row.
- All KitKat Billboards region-week spends equal the baseline, including zeros.
- Other rows marked `is_locked=True` also equal their baseline amounts.
- A national lever has one spend with fixed regional delivery shares; national
  costs are counted once. Buying scopes and vehicle-channel mappings are fixed.

Everything else can move across brands, regions, vehicles and weeks. No brand
floor, weekly total, historical-support cap, integer booking, minimum campaign
size or ramp constraint has been invented. The supplied plan is feasible under
the current rules. Row upper bounds equal the annual budget unless a row is
locked; that is a redundant bound rather than an added per-vehicle cap.

To add row caps or floors, copy the input folder, edit the row bounds, and pass
`--inputs path/to/copy`. Keep the original business plan feasible. To set an
extra lock, update `is_locked`, `locked_spend_inr` and its lower/upper bounds to
the baseline. To change the overall budget, supply a revised business plan whose
sum matches `annual_budget_inr` and update any affected row bounds. Changing
annual spend is a new business-plan baseline, not a candidate reallocation.

Aggregate brand/channel floors, locked weekly totals, restricted movement and
integer decisions are not supported by this solver. Unsupported aggregate rules
in the known constraint fields are rejected; adding a new JSON field does not
implement a new constraint. Such rules require a solver extension and tests.

### Excel and future assumptions

```bash
python run_pipeline.py simulate --workbook planning_inputs/2027/optimizer_review_2027.xlsx --out workbook_results
python run_pipeline.py optimize --workbook planning_inputs/2027/optimizer_review_2027.xlsx --out workbook_optimization
python run_pipeline.py simulate --plan my_plan.csv --future-features my_future_features.csv --out my_scenario
```

The workbook reader expects the supplied sheet names and row/column structure.
It reads literal values from **Weekly plan, column H** and **Forecast inputs**.
It joins by full keys, verifies complete grids, checks the spend budget/locks
against the authoritative CSV/JSON baseline, and recomputes P, P**alpha and B
from imported raw features. Derived workbook totals and cached model constants
are not used. Formulas in editable input cells are rejected: paste values and
save first. Keep identifier, role, calendar and lock columns unchanged. Changing
the workbook's display-only lock/rule cells does not change optimizer rules.

With `--workbook`, imported future features apply to both the business baseline
and candidate so their comparison uses the same environment. In optimization,
the imported spend plan is a feasible starting allocation, not a new baseline.
Original CSV snapshots remain unchanged. Without that flag, CSV inputs are used.
`--future-features` can replace the complete raw forecast CSV; it cannot be
combined with `--workbook`. Price, distribution, weather, calendar and NR/kg are
scenario assumptions held fixed within a solve, not optimization decisions.

### Use another fitted model

```bash
python run_pipeline.py run --data data/nestle_confectionery_weekly_v2.zip --out new_fit
python run_pipeline.py optimize --model-run new_fit --out optimization_new_fit
```

The planning categories and input grids must match the new fit. A converged MAP
run is required. When `--model-run` is supplied, the loader recomputes closing
historical adstock and applies the supplied bridge spends with the new fitted
rho. It does not reuse an initial state computed under an old decay parameter.
It also reuses that fit's own training scaling. If history or the bridge period
changes, provide a consistent new planning input folder. Posterior-draw planning
and risk-adjusted optimization are not implemented.

## Algorithm and diagnostics

With fixed positive beta, K, context and nonnegative NR/kg, `A/(K+A)` is concave.
Adstock and national delivery are affine in planned spends. Maximizing the sum
of these concave revenues under an annual equality and row bounds is a convex
optimization problem. The implementation uses accelerated projected gradient
with backtracking, an exact reverse-time adstock gradient, and bounded-budget
projection. It requires no commercial solver or extra optimization package.

At each iteration it also solves a linear allocation problem over the same
feasible set. Concavity gives:

```
optimal_incremental_NR <= current_incremental_NR + max_feasible_v grad_NR(x) @ (v-x)
```

`solver.json` reports this global objective gap upper bound in INR and relative
to the current objective. Success requires the gap to be at most the greater of
`--relative-gap` times the objective (default 0.00001) and `--absolute-gap-inr`
(default INR 100). This is numerical precision conditional on the fitted model,
not statistical certainty. The budget and locks are checked to INR 0.01. A
maximum-iteration stop returns exit code 2 and a feasible provisional plan with
`success=false`; it does not claim convergence. Invalid inputs also return 2.

## Output files

Each run contains baseline and scenario folders (`business_plan/` plus
`scenario/` or `optimized/`) with:

| File | Contents |
|---|---|
| plan.csv | Buying-level spends with change from baseline; usable as a candidate input |
| weekly_predictions.csv | Brand-region total kg, baseline/context, reference kg and incremental NR |
| weekly_media_impacts.csv | Regional vehicle spend, accumulated spend, total media kg, reference kg, incremental kg/NR and support flags |
| nonmedia_baseline_impacts.csv | Signed nonmedia allocation on baseline, using the same log-path convention as the original pipeline |
| summary.json | Portfolio spend, incremental kg/NR, planning/tail split, revenue ROAS and constraint checks |

Top-level reports include `comparison.json`, `allocation_comparison.csv`,
`spend_summary.csv`, `revenue_comparison_by_brand.csv`, `plan_comparison.png`,
`forecast_inputs_used.csv`, and `provenance.json` with input/code hashes and
runtime versions. Optimization also writes `solver.json` and
`solver_history.csv`. Revenue and costs must not be summed across both
purchase-level and regional-delivery reports; they are two views of the same
cost. Signed nonmedia baseline allocations plus baseline plus context-adjusted
media reconcile to predicted volume. These descriptive allocations are not
separate causal counterfactuals.

The historical support flags are advisory. The current synthetic optimized
plan puts some cells beyond training ranges; a business-approved cap should be
added if that extrapolation is unacceptable. A controlled spend-response curve
is concave under this equation. Raw weekly spend-versus-impact points need not
sit on one curve because carryover, nonmedia and NR/kg can vary by week.

## Earlier executed examples

The original authoring workspace had an historical MAP fit in `example_run/`, a
simulation in `example_simulation/`, and an optimized plan in
`example_optimization/`. Those generated folders and the 2027 planning inputs
used for the runs are not included in the current public repository. The
summaries in `PLANNING_EXAMPLE_RESULTS.md` are retained as synthetic examples,
but cannot be reproduced from a fresh clone until the planning bundle is
supplied. The source data, future plan and NR assumptions are synthetic;
predicted uplift is not evidence that this return will occur in a real business.
