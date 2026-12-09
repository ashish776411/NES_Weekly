# NES_Weekly: media modelling, simulation and optimization

This repository contains the weekly media mix modelling pipeline, the extracted
synthetic v2 dataset, the `planning/` source module, two Codex skills and a
project overview deck. The public snapshot does not include the 2027 planning
input bundle, saved model runs or generated simulation/optimization outputs.

The historical modelling pipeline can be run with the included dataset. The
simulation, optimization and planning-assistant commands require the separate
`planning_inputs/2027` bundle, which is not currently part of the public
repository. The example result documents describe synthetic runs whose output
folders are also not published here.

## Run a simulation or optimization

From the repository root, use Python 3.10 or newer (tested with Python 3.12).
After obtaining the planning input bundle, install dependencies and run:

```bash
python -m pip install -r requirements.txt
python run_pipeline.py simulate --out simulation_results
python run_pipeline.py optimize --out optimization_results
```

These planning commands will not run from a fresh public clone until
`planning_inputs/2027` is supplied.

Simulation scores the business plan or an edited candidate. Optimization
redistributes the same annual spend to maximize predicted incremental net
revenue. KitKat Billboards remains fixed in every region and week, including
zero-spend rows. National TV and Hotstar are purchased once and delivered to
regions through the buying map. Nonmedia assumptions, NR/kg and model parameters
stay fixed during a given optimization.

For an example edited plan and the Excel review workbook (both planning
commands require `planning_inputs/2027`):

```bash
python run_pipeline.py simulate --plan examples/scenario_plan.csv --out scenario_results
python run_pipeline.py simulate --workbook planning_inputs/2027/optimizer_review_2027.xlsx --out workbook_results
```

The workbook reader imports literal spend and future-assumption cells; it
recomputes model context from the saved preprocessing and coefficients. It
does not depend on the workbook's derived formula caches. A candidate must
preserve the budget and locks in the authoritative CSV/JSON inputs. To optimize
using a different converged MAP fit, add `--model-run new_fit`.

See [PLANNING.md](PLANNING.md) for input contracts, constraints, financial
definitions, solver diagnostics and instructions for changing business rules.
`PLANNING_EXAMPLE_RESULTS.md` summarizes earlier synthetic examples. The
generated `example_simulation/` and `example_optimization/` folders are not in
the public repository.

## Budget Planning Assistant (offline prototype)

The CLI includes a no-API-key, rule-based assistant for a limited set of
requests, including fixed-budget transfers, added-budget scenarios, and
second-half 2027 percentage cuts.
Start it with:

```bash
python run_pipeline.py assistant
```

The assistant also needs `planning_inputs/2027`, so it cannot run from a fresh
public clone until that bundle is supplied.

Example added-budget request:

```bash
python run_pipeline.py assistant --request "What incremental volume if I spend 24 crore additional on YouTube for KitKat?"
```

For example, it can simulate a whole-plan percentage transfer or an explicit
additional-spend scenario for one brand and destination, asking before it
assumes the base or proportional weekly/regional schedule. An additional-spend
scenario increases plan spend and is checked against row bounds and locks; it
does not use the fixed-budget optimizer. It can also model a percentage
reduction for a selected brand/vehicle in H2 2027, asking whether the savings
should stay unspent. The assistant can also run an unconstrained optimization
under the existing annual budget, row bounds and locks. It rejects custom
aggregate optimizer constraints that the solver does not support. This
prototype is not an LLM: unfamiliar phrasing must be reworded, and other
region- or time-limited scenarios are not yet supported.

## Historical modelling pipeline

This package reads a synthetic v2 ZIP or its extracted folder. The public
repository includes the extracted dataset at
`data/nestle_confectionery_weekly_v2/`; the ZIP archive is not published.
It validates and preprocesses observed data, fits the agreed equation, exports
signed feature impacts, and plots controlled concave response curves alongside
historical scatter. No impressions, GRPs, simulator inputs or ground-truth files
are used as predictors, priors or fitting targets.

The original authoring workspace has an actual fitted **MAP point-estimate**
run, but `example_run/` is not published in this repository. It is not a full
Bayesian posterior run. The optional PyMC sampler is included in the source, but
could not be executed in the authoring environment because PyMC was unavailable
and its package installation did not succeed.

## Quick start

Use Python 3.10 or newer (tested here with Python 3.12). From the repository
root, create an environment and install the dependencies:

```bash
python -m venv .venv
```

Activate the environment (`source .venv/bin/activate` on macOS/Linux,
`.venv\Scripts\activate` on Windows), then:

```bash
python -m pip install -r requirements.txt
python run_pipeline.py run --data data/nestle_confectionery_weekly_v2 --out results
```

The pipeline accepts either a ZIP archive or an extracted dataset folder.
Default example plot: KitKat / North / Paid social / Meta.

To plot a different selection after fitting:

```bash
python run_pipeline.py plot --out results --brand Munch --region South --channel "Digital video" --vehicle youtube
```

The vehicle ID, rather than its display name, is required. Consult
`results/metadata.json` for valid IDs and channel mappings. Labels are case-sensitive.

## Separate pipeline stages

```bash
python run_pipeline.py validate --data "/path/to/v2.zip"
python run_pipeline.py prepare --data "/path/to/v2.zip" --out results
python run_pipeline.py fit --out results --method map --maxiter 4000 --starts 2
python run_pipeline.py report --out results
python -m unittest discover -s tests -v
```

`validate` does not preprocess or write data. `prepare` writes separate processed
outputs. `fit` also produces reports and plots. Use a new output directory when
changing data, configuration or estimation method; a rerun overwrites generated
outputs in the selected directory. Exit status 2 means fitting diagnostics did
not pass; generated effects should then be treated as provisional.

## Equation and parameter levels

For week t, brand b, region r, vehicle j and channel c(j):

```text
z_i          = (observed feature_i - training reference_i) / training scale_i
M_i          = exp(gamma[b,i] * z_i)
P            = product_i(M_i) = exp(sum_i(gamma[b,i] * z_i))
A[b,r,j,t]   = spend[b,r,j,t] + rho[channel(j)] * A[b,r,j,t-1]
R[b,r,j,t]   = beta[b,r,j] * A[b,r,j,t] / (K[b,j] + A[b,r,j,t])
B[b,r,t]     = exp(intercept[b,r] + trend[b]*time + annual_Fourier[b,t])
mu[b,r,t]    = B[b,r,t]*P[b,r,t] + P[b,r,t]**alpha * sum_j(R[b,r,j,t])
y[b,r,t]     ~ Normal(mu[b,r,t], sigma[b,r])
```

- beta: brand x region x vehicle; positive; regional values partially pooled
  through a common brand-vehicle log-beta mean and a fixed pooling SD.
- K: brand x vehicle, shared across regions; positive.
- rho: media channel, shared across brands/regions/vehicles in that channel;
  logistic parameterization ensures 0 < rho < 1.
- alpha: one global logistic parameter, ensuring **0 < alpha < 1**.
- gamma: brand x non-media feature, shared across regions; either sign is allowed.
- baseline: brand-region intercept and brand-level linear trend plus two annual
  Fourier harmonics. It is intentionally less flexible than a free weekly baseline.

All parameters are jointly estimated. MAP uses a Gaussian observation likelihood
and explicit Normal regularization priors on latent parameters. Prior centers for
volume scales and K use training observations only; they are empirical regularizers,
not externally calibrated priors. The fixed regional pooling SD is a configuration
choice, not an estimated hyperparameter. MAP includes broad numerical search
bounds documented in `fit.json`; PyMC samples the corresponding unbounded latent
Normal priors. Neither mode reads synthetic ground-truth coefficients.

## Preprocessing

The 253 weeks are split chronologically into 201 training, 26 validation and 26
test weeks. Every brand/region uses the same boundaries. The holdout outcome is
not used for parameter fitting, prior centering, feature scaling or optimization
start selection. This package does not automatically tune to validation/test scores.

- Spend uses a fixed INR / 100,000 conversion; volume uses kg / 1,000 internally.
  All reported impacts are converted back to kg and monetary fields to INR.
- Continuous non-media variables are centered/scaled **using training weeks only,
  separately by brand and jointly across regions**. Transformations are saved.
- Holiday flags remain 0/1. A missing/inactive holiday is neutral via exp(0)=1.
- No min-max scaling or z-scoring of media spend; zero spend stays zero.
- No region-specific spend scaling, because K is shared across regions.
- Missing required values, duplicated source keys, inconsistent channel mappings
  and incomplete media panels cause a validation error. Missing rows are not
  silently converted to zero. Inactive media must have an explicit zero-spend row.
- All 26 prehistory weeks initialize adstock; no prehistory outcomes are required.
  The state is carried through validation/test without resetting. The initial
  state before supplied prehistory is zero, so very long inferred carryover would
  require more prehistory or explicit initial-state modelling.
- The feature allowlist is in `config.json`. CPI is initially excluded to reduce
  overlap with inflation/income/trend. Both distribution measures are present,
  with shrinkage; their correlation and separate effects should be reviewed.
- This uses realized historical controls for **conditional** held-out prediction.
  Forecasting future weeks would require known/forecast controls, not future actuals.

## Which impact file should I use?

### Media

`media_impacts.csv` has one row per week-brand-region-vehicle, with channel labels:

- `spend_inr`: actual synthetic weekly investment, never the adstock total.
- `accumulated_input_inr`: spending plus surviving effects from past spending.
- `reference_impact_kg`: R_j, before non-media interaction.
- `context_adjusted_impact_kg`: P**alpha * R_j, including the interaction.
- `context_interaction_kg`: their difference; do not add it again to the adjusted impact.

`channel_impacts.csv` sums vehicles into channels. Do not add channel and vehicle
reports together: they are alternative aggregation levels.

### Non-media, including negative effects

Multiplicative effects do not have a unique additive decomposition. We publish
two explicit accounting views plus a model counterfactual. Let u_i=gamma_i*z_i,
s=sum_i(u_i), and Q=sum_j(R_j).

```text
allocated_baseline_i     = u_i * B * (exp(s)-1)/s
allocated_interaction_i  = u_i * Q * (exp(alpha*s)-1)/s
allocated_total_i        = allocated_baseline_i + allocated_interaction_i
counterfactual_total_i   = mu(all features) - mu(feature_i reset to its reference)
```

These expressions use continuous limits at s=0, so equal positive/negative log
effects are supported. This is a straight-path allocation in log multipliers
(integrated gradients), **not discrete Shapley** or a uniquely identified causal
allocation. Negative contributions mean a reduction relative to the saved reference.

The ready-to-sum report is **`additive_components.csv`**:

```text
neutral baseline + non-media baseline allocations + context-adjusted media = prediction
```

This convention assigns media-context interactions to media. If instead using
`allocated_total_impact_kg` from `non_media_impacts.csv`, combine it with media's
**reference** impacts. Never add total non-media allocations to already-adjusted
media. One-feature-at-a-time counterfactual effects generally **do not add up**.
The pipeline checks exact reconciliation for the published additive report.

## Should a spend-versus-impact scatter show a C-shaped curve?

The **controlled model response** is concave by construction. For beta,K>0:

```text
R'(A)  = beta*K / (K+A)^2 > 0
R''(A) = -2*beta*K / (K+A)^3 < 0
```

The three-panel plot shows:

1. **Historical weekly spend vs adjusted impact.** Points need not fall on one
   curve: prior spending and non-media conditions vary. Positive effects at zero
   current spend are possible because of carryover.
2. **Accumulated spend vs reference impact.** MAP model-implied points lie on
   the fitted concave curve. These points are model outputs, not independently
   observed vehicle sales or proof of effectiveness. Extrapolation is shaded.
3. **Current weekly spend intervention.** Prior adstock and non-media context
   are held fixed at the last observed week. This is also concave, but may have a
   positive intercept from earlier spend. It is the vehicle's total surviving
   contribution under that intervention, not impact attributable only to new spend.

Curve CSVs and the historical scatter CSV are saved alongside each PNG. An
observed-range-only plot can appear almost linear when data cover little of the
curve. `saturation_support.csv` flags half-saturation estimates outside the
training range. A visually concave fitted curve does not prove that beta/K are
precisely identified.

## Full Bayesian sampling (optional)

```bash
python -m pip install -r requirements_bayesian.txt
python run_pipeline.py run --data "/path/to/v2.zip" --out results_bayesian --method nuts --draws 1000 --tune 1000 --chains 4 --cores 2
```

This uses a custom PyMC graph with the same equation, learned adstock and latent
priors. Sampling can take substantially longer. Standard PyMC initialization is
used; the MAP result is not used to initialize NUTS. `posterior.nc` contains the
full trace. A bounded subset of posterior draws is used for reporting, averaging
each decomposition **after** applying the nonlinear equation. `posterior_summary.csv`
contains uncertainty and sampler diagnostics. The parameter point table uses
posterior latent means and is labelled separately from draw-wise contributions.

Posterior reports distinguish 90% credible intervals for mean volume from 90%
predictive intervals for observations. MAP reports contain **no fabricated
uncertainty intervals**. A sampler run is marked successful only with at least
two chains, finite max R-hat below 1.01, no divergences and bulk ESS >=100; further
model/causal validation is still needed.

The optional sampler was syntax-checked, but not run here due to unavailable
dependencies. The NumPy/SciPy MAP path, preprocessing, attribution and plotting
were executed against the synthetic v2 data and exercised by automated tests.

## Files and outputs

| Python file | Responsibility |
|---|---|
| run_pipeline.py | CLI and orchestration |
| data_pipeline.py | Safe ZIP/directory reading, validation, joins and training-only preprocessing |
| model.py | NumPy model, exact gradients, hierarchical MAP fitting and persistence |
| bayesian.py | Optional custom PyMC graph and posterior sampling |
| reporting.py | Signed attribution, predictions, holdout metrics and reconciliation |
| plots.py | Response/scatter plots and observed-versus-predicted plots |
| tests/*.py | Equation, gradient, attribution, carryover, leakage and data-contract checks |

Outputs include preprocessing definitions, source hashes, the processed input
arrays, fitted parameters, fit diagnostics, weekly predictions, signed feature
impacts, additive components, channel impacts, response plots/CSVs and validation
metrics. The model bundle contains a parameter vector plus explicit category
metadata; no pickle loading is required.

Historical attribution remains available through the original commands. The
new planning module adds a common zero-new-plan-spend counterfactual over the
planning and carryover horizon before calculating revenue ROAS; see PLANNING.md.

## Interpretation of this first run

The synthetic v2 generator used exposures, Hill saturation and a different
context specification. This pipeline deliberately fits our **new spend-only,
concave, multiplicative-context equation with alpha between 0 and 1** to its
observed tables. A good held-out prediction score does not establish correct
attribution, precise saturation recovery or real company ROI. Ground truth is
not relabelled to pretend the generating equation matched the fitted one.

Source code and dependency references:
- https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html
- https://www.pymc.io/projects/docs/en/stable/api/generated/pymc.sample.html
- https://www.pymc-marketing.io/en/stable/notebooks/mmm/mmm_components.html
