# Earlier synthetic planning example

This summarizes an earlier local run. The generated result folders and
`planning_inputs/2027` bundle used to produce it are not included in the current
public GitHub snapshot, so the commands are not reproducible from a fresh clone
until those inputs are supplied.

Both commands used the supplied MAP fit and raw synthetic planning inputs;
there was no new model training. These are the original commands from the
authoring workspace; they require the planning bundle that is not in the public
snapshot:

```bash
python run_pipeline.py simulate --plan examples/scenario_plan.csv --out example_simulation
python run_pipeline.py optimize --out example_optimization
```

| Metric | Business plan | Optimized plan |
|---|---:|---:|
| Annual spend (INR crore) | 221.355370 | 221.355370 |
| Predicted incremental volume (kg) | 20,246,979 | 23,276,896 |
| Predicted incremental NR, including tail (INR crore) | 962.841619 | 1,108.802395 |
| Planning-bucket incremental NR (INR crore) | 919.121670 | 1,013.355765 |
| Carryover-tail incremental NR (INR crore) | 43.719949 | 95.446630 |
| Revenue ROAS (incremental NR / spend) | 4.349755 | 5.009151 |

Predicted incremental NR lift: **15.1594%**
(INR 145.960776 crore).

The solver reached its global objective gap tolerance in 503
iterations. The upper bound on remaining improvement was INR
110,542.69, or
0.000997% of the objective. This certifies numerical
optimization of this fitted equation; it does not quantify modelling uncertainty.

The annual budget was preserved with reported error INR
0.00000000. All 212 KitKat Billboards
region-week rows, including 42 zero-spend rows, were preserved exactly.

The small edited-plan simulation changes predicted NR by INR
-229,132.65; its full results are in example_simulation.
The example is only an input-format demonstration, not an optimized choice.

Validation: 23 unit/integration tests passed, covering the original model and
new forward-equation equivalence, national cost allocation, boundary weeks,
carryover reference, reverse adstock gradients, analytic two-vehicle optimum,
concavity, budget/locks, keyed candidate input, workbook imports/formula
rejection, signed attribution reconciliation and unchanged source files.

The current rules do not cap extrapolation. The optimized report flags
2699 regional vehicle-week rows
above that entity's training accumulated-spend maximum (business baseline:
767). These are advisory flags;
no unsupplied business limits were imposed. Review limits before applying the
approach to a real plan. Amounts, future assumptions and data are synthetic,
and returns are MAP predictions rather than observed causal outcomes.
