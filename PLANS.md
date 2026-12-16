# AirPulse AI • Three-day plan

Two students share one historical question. Given observations available by the end of day t in Kolkata, how accurately can we predict AQI on calendar day t + 1? Each phase ends when its checks below pass. Review each other's work at the end of each day.

## Day 1 · Phase 0 — Setup

- Inspect every tracked file and record gaps in PROGRESS.md.
- Rebuild the Python 3.11 environment from pins, import the required stack and pass dependency checks.
- Run Notebook 01 from a fresh kernel. Confirm the profile matches the CSV and its checksum is unchanged.

## Day 1 · Phase 1 — Data quality and cleaning

- Student A completes Notebook 01 findings and Notebook 02 with reusable cleaning functions. Audit missingness by city and year, units, outliers, duplicates and gaps. Reconcile input and output counts and explain each exclusion.
- Student B tests unique city-date keys, sorted dates, missing days and city boundaries. Quantify Kolkata's observed consecutive AQI pairs. Save cleaned data separately in data/processed/ with missing targets intact.
- Agree on chronological train, validation and test boundaries by **target date**. Publish date ranges and eligible counts, keep the test period out of model decisions.

## Day 2 · Phase 2 — Exploration and inference

- A plots historical trends, seasonal distributions and comparable city windows with units, dates, missingness and sample counts. Keep model-directed exploration within training dates.
- State a seasonal AQI hypothesis before testing. Check coverage and serial dependence, use a suitable method such as regression with autocorrelation-robust errors, justify lag choice and report effect, confidence interval, p-value and limitations. Avoid causal claims.

## Day 2 · Phase 3 — Forecasting

- B builds a seeded training script and reusable feature pipeline. Align by city and calendar date, use only information through t, and fit transformations on training rows only. Test gaps, cross-city isolation, unchanged features after future data changes and disjoint target dates.
- Compare persistence (AQI at t), linear regression, random forest, gradient boosting and XGBoost on identical eligible dates. Never impute evaluation targets. Select by validation MAE, freeze choices, then evaluate the held-out period once.
- Save MAE, RMSE, R², row counts, split dates, predictions and model artifacts. Verify reloaded predictions agree. Report honestly if persistence wins.

## Day 3 · Phase 4 — Dashboard, report and delivery

- A builds Streamlit views for overview, history, city comparison, statistical insights, next-day forecasts and model comparison. Check missing inputs and distinguish observed values from historical predictions. No live AQI claims.
- B writes the academic report with source, methods, figures, measured results, limitations and reproducible commands. Cross-check every metric against saved outputs.
- Reserve the final half-day for a clean install, ordered notebook execution, pytest, model regeneration and dashboard smoke test. Confirm raw checksum and rehearse the demo. Defer multi-city forecasting and extra tuning if time runs short.
