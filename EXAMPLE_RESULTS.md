# Historical synthetic example run

This document summarizes an earlier local run. Its generated `example_run/`
folder is not included in the current public GitHub snapshot. The historical
pipeline can be rerun using the extracted synthetic data described in README.md.

This is a fitted MAP point estimate using the unchanged synthetic weekly v2 data.
No posterior samples or uncertainty intervals were produced in this run.

| Split | Observations | MAE (kg) | WAPE |
|---|---:|---:|---:|
| train | 2,412 | 2,293.93 | 2.020% |
| validation | 312 | 2,720.56 | 2.089% |
| test | 312 | 2,648.33 | 2.096% |

- Both optimization starts converged using training data only.
- 12 automated tests passed, including numerical gradient and future-data leakage checks.
- Feature impacts reconcile to the predicted mean within 1e-6 kg.
- Signed non-media effects and nonnegative vehicle impacts are exported.
- The sample response plots were visually inspected.
- Raw weekly scatter is not constrained to a single curve; controlled responses are concave.
- These prediction scores do not validate causal attribution or actual company ROI.
- The optional PyMC sampler could not be executed because its dependency was unavailable.

Start with README.md for commands and the attribution conventions.
