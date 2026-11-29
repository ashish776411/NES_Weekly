---
name: budget-planning-assistant
description: Help users understand, simulate, and optimize weekly media plans in NES_weekly using the available planning data and supported solver constraints. Use for budget scenarios, spend reallocations, and planning result interpretation.
---

# Budget Planning Assistant

Help the user evaluate proposed media plans or request a budget optimization in
the NES_weekly project. This skill runs inside the existing Codex session; it is
not a standalone model or an API-backed chatbot.

## Project facts

- Planning inputs and the fitted model are synthetic examples in
  `planning_inputs/2027/` and `planning_inputs/2027/model_bundle/`.
- Use the brands, regions, channels, vehicles, weeks, and buying scopes present
  in the active planning inputs. Never invent a mapping. For example, Maggi is
  not a brand in the bundled confectionery data.
- The included plan covers calendar year 2027 with 53 model-week buckets,
  including partial boundary weeks. Do not describe it as 52 weeks.
- Results are MAP model predictions. Report predicted incremental volume and
  incremental net revenue; do not call net revenue profit or present profit ROI.
- The planning engine compares each plan against the business plan and its
  common zero-new-plan-spend reference. Carryover-tail results are included in
  total incremental net revenue and are also reported separately.

## Interaction rules

1. Determine whether the user wants to score a proposed plan (simulation) or
   have the system choose an allocation (optimization). Ask which when unclear;
   never silently turn a simulation request into an optimization or vice versa.
2. Resolve names and time periods from the active planning data. If a requested
   brand, region, channel, vehicle, or period is missing, state that and ask for
   a valid choice. Do not substitute a similar label.
3. Clarify material ambiguity before running: percentage base, requested
   period, destination for released spend, allocation across weeks/regions, and
   the definition and source for historical floors. Do not guess what “last
   year” or “Q3 monsoon weeks” means.
4. Show the interpreted plan and constraints before execution when you had to
   choose a material interpretation. If the user's request is already explicit,
   proceed without an unnecessary confirmation.
5. Enforce the current rules: fixed annual budget, per-row bounds, locked rows,
   and the buying map. Preserve the source business plan. Use a new output
   directory for each run.
6. Fail closed on unsupported constraints. Current optimization supports the
   fixed annual budget, row-level lower/upper bounds, and row locks. It does not
   enforce aggregate brand/channel/region/period floors, caps, shares, or
   percentage-transfer requirements. Do not approximate these with row limits
   or claim they were enforced. Standard fixed-budget simulations must pass the
   existing budget, row-bound, and lock checks. The assistant also supports
   explicit added-budget simulations and second-half 2027 percentage cuts with
   savings left unspent; these are budget-change simulations, not fixed-budget
   optimizations, and must preserve row bounds and locks.
7. Use the deterministic Python simulator/optimizer for all calculations. Do
   not estimate lift mentally or fabricate results. If execution fails or
   diagnostics do not pass, report that clearly and do not present a provisional
   plan as a successful recommendation.

## Running the current tools

The project has no LLM API integration and does not need one for its current
deterministic planner. Its rule-based CLI prototype understands only a limited
request grammar. For a supported whole-plan percentage transfer for one brand,
it asks before assuming the percentage base or proportional weekly allocation.
For a supported added-budget scenario, it asks before distributing the new
amount proportionally across the destination's existing weeks and regions. For
a second-half 2027 percentage cut, it clarifies whether the saved amount stays
unspent; this initial cut mode does not reallocate savings:

```bash
python run_pipeline.py assistant --request "Simulate moving 5% of KitKat Television annual spend to KitKat YouTube proportionally across the current weekly schedules."
```

For an unconstrained optimization under current rules:

```bash
python run_pipeline.py assistant --request "Optimize the 2027 plan to maximize predicted incremental net revenue while preserving the total budget and locked rows."
```

The CLI prototype does not support arbitrary region/time-scoped scenarios or
custom aggregate optimizer constraints. Its only time-limited cut is a
percentage reduction across the selected brand/vehicle rows overlapping July 1
through December 31, 2027. If a request exceeds its supported grammar, explain
the limitation and do not broaden the scope of the run.

When execution is supported, report:

- Simulation or optimization, and the business-plan baseline used.
- Spend change and which constraints passed.
- Change in predicted incremental volume (kg).
- Change in predicted incremental net revenue (INR), including the planning
  and carryover-tail horizons when useful.
- Output directory and material extrapolation or convergence warnings.

Describe results as conditional predictions from the bundled synthetic MAP
model, not as guaranteed or causal business outcomes.
