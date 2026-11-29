# Weekly synthetic confectionery data — v2

**All business observations, investments, exposures, macro/weather observations, prices and contracts are synthetic. These are not actual Nestle data or vendor quotes.** The calendar uses chosen real event dates; effect sizes are invented. This weekly edition supersedes the monthly modelling scope and contains **no halo or cannibalization**.

## Calendar and scope

- 253 complete Sunday–Saturday weeks, labelled by Saturday: 1 January 2022 through 31 October 2026 inclusive.
- The first full week includes **26–31 December 2021**, ending 1 January 2022. No one-day partial week is included.
- Three brands: KitKat, Munch, Milkybar. Four proposed regions: North, South, East, West. Five media channels and twelve vehicles, with Facebook/Instagram combined as Meta.
- No sales-channel dimension. Media channel is an input classification, not an observed sales-outcome dimension.
- Historical volume outcomes are generated afresh at weekly frequency. The old monthly target, its residuals and its cross-brand effects are not interpolated into weekly outcomes.

## Recommended file architecture

| File | Unique key | Contents |
|---|---|---|
| data/volume_nr.csv | week, region, brand | volume_kg, net_revenue_inr, numeric_distribution, weighted_distribution, price_index_comp, net_realization_inr_per_kg |
| data/media_investment.csv | week, region, brand, vehicle_id | media_channel, vehicle, inr_spend; investment is simply the unweighted spend in INR |
| data/media_exposure.csv | week, region, brand, vehicle_id | Separate optional impressions, GRPs and native exposure units |
| data/media_delivery_details.csv | week, region, brand, vehicle_id | Separate optional buying scope, booked/flexible cost components and contract references |
| data/holidays.csv | week | Binary calendar flags and separate binary pre/post-Diwali flags; national/common calendar broadcast at join time |
| data/macro.csv | week, country | Derived national weekly macro levels; source frequency and mapping are explicit |
| data/macro_monthly_source.csv | month, country | Original synthetic monthly macro reference periods |
| data/weather.csv | week, region | Weekly average temperature and total rainfall |
| data/assembled_weekly.csv | week, region, brand | Convenience join of observed inputs and 12 spend columns; 3,036 rows; not a final feature matrix |
| data/media_warmup.csv | week, region, brand, vehicle_id | 26 media-only weeks before the target period, for carryover initialization |
| data/media_exposure_warmup.csv | week, region, brand, vehicle_id | Matching optional prehistory exposure observations |
| data/media_contracts.csv | contract_id | One synthetic agreement per row; count national contract value once |
| data/contract_delivery_weekly.csv | contract_id, week, region, brand, vehicle_id | Weekly delivered/committed cost with boundary weeks handled by calendar-day allocation |
| data/contract_payments.csv | contract_id, payment_date | Cash payments, kept separate from ad delivery |

Metadata includes the full 36-state/UT region lookup, vehicle/channel lookup, week calendar, event dates, synthetic TV audience assumptions, data dictionary and integrity checks. The region map is our working grouping, not an official company territory map.

## Starting point for our next session

Use the five main source tables: volume_nr.csv, media_investment.csv, holidays.csv, macro.csv and weather.csv. Investment is just inr_spend; there are no investment weights, scores or weighted budgets. Exposures and delivery/contract information are separate supporting tables.

assembled_weekly.csv is an untransformed convenience join. No scaling, log transforms, lag features, adstock features, saturation features, imputation, feature selection or train/test split has been applied. Basic generation checks are recorded, but exploratory validation and feature design are the next work stage. The generator's private simulated response mechanism is not a fitted feature pipeline.

Choose volume_kg or net_revenue_inr as the outcome during preprocessing. net_revenue_inr is calculated from volume_kg and net realization: never use one outcome to predict the other as a contemporaneous feature. Ground-truth and generator-input files are not candidate training features.

## Why outcome rows do not contain media_channel

We observe one consumer sales total for each week-region-brand. The model estimates how multiple media vehicles explain that total. Repeating it once for each channel would duplicate the outcome and could multiply total volume/revenue in joins. Channel-level decomposition and ROI are derived reporting views. Media channel is functionally determined by vehicle_id in the lookup.

There is no requirement that every source file has identical keys. Join national holidays/macro many-to-one by week, weather many-to-one by week-region, and pivot media to one row per week-region-brand before joining it to volume. The assembly enforces these key cardinalities. Copying shared covariates to outcome rows does not create independent national macro or holiday observations for each brand/region.

## Definitions and units

- week always means the Saturday **week-ending date**, YYYY-MM-DD; week_start is in the calendar lookup.
- volume_kg is consumer sell-out in kg; fractional values represent aggregated weight.
- net_revenue_inr is synthetic **company-net-revenue-equivalent consumer demand**, equal to volume_kg × company net realization per kg. It is not consumer retail MRP or a claim of same-week booked shipment revenue. No sell-in target is included.
- Distribution values are fractions 0–1, not percentages 0–100. They are levels, never spread/summed across vehicles.
- price_index_comp = comparable own price / comparable competitor reference price; it is dimensionless. Both prices use a compatible synthetic net-price basis.
- Macro inflation and unemployment_rate are percentage-point levels, e.g. 5.2 means 5.2%, not 0.052. CPI and income are indices. A rate/index must not be divided by the number of weeks.
- temperature_c is a weekly mean; rainfall_mm is a weekly total. Neither is duplicated as a media investment.

## Exposure handling

Digital media has synthetic platform impressions. TV includes synthetic GRPs, with an additional estimated impression count derived as GRPs/100 × a declared **synthetic** regional audience universe. Outdoor impressions are explicitly estimated. These offline counts are not asserted to be measured impressions. `impressions_estimated` and `impressions_method` document the distinction.

`model_exposure` uses GRPs for TV and impressions for the other vehicles; exposure_unit identifies which. The initial model should choose one advertising input per vehicle, not count spend, impressions and GRPs as three separate marketing effects. Spend is retained for monetary allocation/ROI, with a documented spend-to-exposure conversion. Do not sum GRPs and impressions. Choose either TV GRPs or its derived impression series, not both.

## Replication versus allocation

**Shared levels/flags:** national calendar features are stored once per week and joined across brands/regions. Monthly macro levels are mapped to weekly reference periods using the seven days' month memberships: a week wholly within a month repeats that month's level; a boundary week is a weighted mean. This is a derived historical covariate, not a new weekly economic release. The original monthly reference is preserved. Future planning would use forecast/known-as-of macro assumptions rather than assume future realized values are known.

**Additive investments:** each synthetic monthly spend is divided by its calendar-day count and summed into Saturday-ending weeks. This is a constant daily rate, with no campaign weighting. Exposure seeds use the same calendar-day mapping. Monthly total spend and exposure are preserved before the requested week window is selected; summaries/monthly_to_weekly_reconciliation.csv records the reconciliation, including any amounts outside the retained history/warmup window. These weekly inputs are constructed synthetic values, not recovered real weekly buying observations. Quarter/month boundaries can cut through weeks; reconcile full contracts using their actual delivery dates/schedules, not simply the quarter of a week-ending label.

**National purchases:** national TV/streaming package costs have one agreement value. Regional measurement rows sum back to it using declared scenario shares. Those shares do not establish independent regional purchasing freedom. Mixed vehicles such as Amazon can also contain a locked national retainer plus flexible regional activity; national_allocated_committed_spend_inr identifies that component.

**Missing observations:** the synthetic base has complete requested keys. Zero spend means no activity; unknown/missing source values should not silently be converted to zero in later real-data work.

## Calendar design

Flags include new_year, republic_day, valentines_day, womens_day, independence_day, gandhi_jayanti, christmas, holi, dussehra and diwali. Valentine's/Women's Day are commercial observances, not labelled public office holidays. Each primary flag is one only for the week containing the chosen event date. Separate diwali_pre_1wk, diwali_pre_2wk and diwali_post_1wk fields represent shopping-window hypotheses without redefining the holiday date. Region/brand holiday effect sizes may differ even when the date flag is shared.

The draft uses common Holi/Dussehra/Diwali anchors and does not attempt all local observance variations or an exhaustive India festival calendar. metadata/holiday_dates.csv lists the chosen dates. Adding region-specific calendars later would change the holiday key to week-region, without requiring brand/channel duplicates.

## Weekly outcome mechanism

    adstock[t] = exposure[t] + rho_vehicle * adstock[t-1]
    usual_media_v[t] = amplitude_kg_v * Hill(adstock_v[t])
    E[t] = sum(signed proportional non-media effects relative to the same neutral baseline)
    adjusted_media_v[t] = usual_media_v[t] * (1 + E[t])^alpha_channel
    volume[t] = neutral_baseline[t] * (1 + E[t]) + sum(adjusted_media_v[t]) + residual[t]

Weekly carryover coefficients are explicitly defined in generate_weekly.py; monthly decay values are not reused unchanged. Alpha is above one and shared at media-channel level. Context factors are positive. The observed growth rate of Y is never used as an input multiplier. The baseline has modest trend/seasonality, non-media variables have declared signed effects, and residuals have mild serial dependence.

There are **no cross-brand terms**: one brand's generated volume does not depend on another brand's advertising or volume. Shared input conditions/brand learning are conceptually distinct from halo. Ground-truth files contain parameters and exact contributions for later checks only; none are predictors in assembled_weekly.csv. Generator seed inputs are included for reproducibility and are also not model training tables.

## Optimization scope

The change to weekly modelling does not authorize shifting budget between weeks. Annual region/brand/media totals can change while a supplied weekly delivery/spending profile is preserved. Booked contract delivery remains locked. In a vehicle with a committed and discretionary component, preserve booked cost and scale the discretionary component's supplied weekly profile. National package scope remains binding. No fitted Bayesian model or optimizer is included in this data revision.

## Reproduction

Run `python generate_weekly.py` with numpy and pandas. The archive includes fixed monthly synthetic driver seeds in generator_inputs. Those seeds supply input levels and investment envelopes only; weekly targets are newly simulated without cross-brand effects. The 26-week prehistory contains media inputs only, not additional target outcomes. metadata/manifest.json lists completed checks and row counts. The prior monthly archive is preserved separately and is not the current modelling dataset.

## Reference sources

- MMM input dimensions and weekly grain: https://developers.google.com/meridian/docs/pre-modeling/collect-data
- Media prehistory for adstock: https://developers.google.com/meridian/docs/advanced-modeling/input-data
- 2022 calendar: https://www.lpsc.gov.in/holidaysBangalore2022.html
- 2023 calendar: https://www.lpsc.gov.in/holidaysBangalore2023.html
- 2024 calendar: https://www.lpsc.gov.in/holidaysBangalore2024.html
- 2025 calendar: https://www.lpsc.gov.in/holidaysBangalore2025.html
- 2026 calendar: https://www.iirs.gov.in/holidaycalender

Calendar sources support event dates, not the invented business effect sizes. All numerical business scales and platform buying arrangements remain illustrative.
