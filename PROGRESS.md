# AirPulse AI progress

## Phase 0 · Complete

Audited main at a197f1c. The original tree contained four files. AGENTS.md defines the project, README.md was empty, data/raw/city_day.csv was tracked and notebooks/AirPulse_AI_01_Data_Acquisition.ipynb had no saved execution results and an unfinished findings section. There was no dependency manifest, ignore file, test suite, cleaning module, training script, dashboard or final report.

- [x] Preserved existing paths and original data. Added raw byte protection for Git checkouts.
- [x] Documented setup and recovery, locked the required Python stack and added two raw input tests.
- [x] Corrected the notebook's working directory assumption and guarded its optional copy step against overwriting the CSV.
- [x] Ran acquisition inspection without a network download. Generated reports/initial_data_profile.json locally.

### Checks on Linux x86-64

| Check | Result |
| --- | --- |
| uv 0.13.9, CPython 3.11.18, isolated .venv | Installed 130 packages. Repeat install dry run proposed no changes. |
| uv pip check and required imports | Passed |
| python -m pytest -q | 2 passed, covering snapshot integrity and forecasting inputs |
| jupyter nbconvert --execute | All 10 code cells ran, with three plots. Executed notebook passed nbformat validation. |
| Independent pandas checks | Shape, city count, dates, missing counts and duplicates match the generated profile. |
| SHA-256 before and after | Unchanged, 0d84b21c3e4878bbad8df362f2ab05f61ad959538dddf5918e714077ed3c1847 |

The default home cache was read-only. Use the workspace paths in README.md. Jupyter warned about unencrypted local kernel traffic. Keep the kernel private.

### Findings and open issues

The CSV contains 29,531 rows and 16 columns across 26 cities from 2015-01-01 through 2020-07-01. No duplicate rows or duplicate city-date keys were found. AQI is missing on 4,681 rows and Xylene on 18,109.

Kolkata spans 2018-04-10 through 2020-07-01 with 814 rows and 60 missing AQI values. There are 752 adjacent calendar-day pairs with AQI observed on both days before split or feature restrictions. These are potential persistence comparisons, not a final evaluation sample.

No Phase 0 blocker remains. Phase 1 must finish the notebook findings, investigate missingness and unusual values, test cleaning and define target-date splits. Leave missing evaluation targets unfilled.

## Phase 1 · Acquisition and cleaning complete

The executed notebooks/01_data_acquisition.ipynb and notebooks/02_data_cleaning.ipynb use the tracked Kaggle file. The Phase 0 notebook remains intact. Reusable logic lives in src/preprocessing.py with regression checks in tests/test_preprocessing.py. README.md documents execution and .gitignore allows the requested cleaned snapshot.

### Reconciliation

| Measure | Raw | Cleaned |
| --- | ---: | ---: |
| Records | 29,531 | 29,531 |
| Fields | 16 | 20 |
| Cities | 26 | 26 |
| Invalid dates / invalid numeric cells | 0 / 0 | 0 / 0 |
| Exact repeats / duplicate city-days | 0 / 0 | 0 / 0 |
| Missing dates within city spans | 0 | 0 |
| Missing AQI | 4,681 | 4,681 |

The export data/processed/cleaned_air_quality.csv retains every original reading and adds year, month, weekday and season. No imputation or filtering was applied. The 60 absent Kolkata AQI readings are confined to 2018. See [before and after](reports/data_quality_before_after.csv), [dictionary](reports/data_dictionary.csv), [coverage](reports/city_coverage.csv), [ranges](reports/numeric_ranges.csv), [flags](reports/readings_for_review.csv) and missingness by [city](reports/missing_by_city.csv), [year](reports/missing_by_year.csv) and [city-year](reports/missing_by_city_year.csv).

### Verification and handoff

- Both notebooks passed fresh-kernel execution with jupyter nbconvert after redirecting Jupyter config to writable storage and aligning nullable text dtypes during the equality check. Exact read-back comparisons passed. Raw SHA-256 matches Phase 0. Both notebooks passed nbformat validation. A second execution reproduced the cleaned CSV and all nine report CSVs byte for byte.
- python -m pytest -q passed all 10 tests, including eight Phase 1 cases covering malformed readings, duplicates, key validation, ordering, calendar construction, future independence, gaps, city isolation and split accounting.
- [Kolkata target dates](reports/kolkata_splits.csv) give 477 train pairs (2018-04-12 through 2019-09-30), 152 validation pairs (2019-10-01 through 2020-02-29) and 123 test pairs (2020-03-01 through 2020-07-01). These counts require observed adjacent AQI only. Longer lags may reduce eligibility.
- Open issues include unverified concentration units, 543 AQI readings above 500, 256 PM2.5 values above PM10, and identical NO and CO in 1,317 of 1,400 jointly observed Ahmedabad records. Verify provenance before interpreting these patterns. No source corrections were assumed.
- Phase 2 should compare overlapping observation periods and assess seasonal effects with serial dependence in mind. Use training dates for model decisions. Validation and test cover different seasons, and 2020 is partial.

## Phase 2 · Exploration and statistical analysis complete

- [Notebook 03](notebooks/03_exploratory_analysis.ipynb) covers the 26-city archive, Delhi time series, matched 2019 dates, categories, particles, missingness and Kolkata seasonal and pollutant relationships.
- [Notebook 04](notebooks/04_statistical_analysis.ipynb) reports descriptive statistics, pairwise correlations, daily dependence, weekly and monthly aggregates and one two-sided seasonal test. See [11 figures](reports/figures/) and [21 CSV tables](reports/phase2/).
- The [archive](reports/phase2/descriptive_statistics.csv) has 24,850 observed AQI values among 29,531 rows. Mean AQI was 166.46, median 118 and standard deviation 140.70. Reporting windows vary. On [365 shared days in 2019](reports/phase2/matched_2019_summary.csv), Delhi averaged 232.10, Kolkata 143.91 and Mumbai 107.95 points.
- [Kolkata correlations](reports/phase2/aqi_correlations.csv) use available pairs through 30 September 2019. PM2.5 had Pearson r of 0.974 and Spearman ρ of 0.934 over 479 paired days. The AQI formula can include particulate measurements. Same-day associations provide no evidence of causation or out-of-sample forecasting performance.
- The [seasonal test](reports/phase2/winter_monsoon_test.csv) uses 365 consecutive training dates from October 2018 through September 2019. Winter averaged 323.58 versus 58.49 during monsoon. Lag-one residual autocorrelation was 0.825. A seasonal indicator model with Bartlett HAC errors at 14 days estimated a winter excess of 265.09 points (95% CI 226.37–303.80, Wald z = 13.419, two-sided p ≈ 4.69 × 10⁻⁴¹). Reject equality at α = 0.05 under the model. [Intervals at 7 and 28 days](reports/phase2/hac_sensitivity.csv) also exclude zero.
- Interpretation remains exploratory. One cycle cannot establish between-year variability. Serial dependence, changing conditions, uneven coverage, uncertain pollutant units and the Phase 1 flags remain limitations. The p-value uses an asymptotic approximation.
- Both notebooks executed with jupyter nbconvert and passed nbformat validation (16 code cells, 11 embedded charts). Verified PNG integrity and 300 dpi metadata. Both data checksums are unchanged. python -m pytest -q passed all 13 tests including tests/test_phase2.py checks of matched dates, coefficients and an independent calculation of the HAC contrast. README.md includes the reproduction commands.
- Next, build calendar-aligned forecasting features using only available history. Keep the Phase 1 target-date boundaries and compare all methods on the same eligible dates. Full-archive summaries and the 2019 comparison are descriptive only.

## Phase 3 · Kolkata forecasting complete

[Notebook 05](notebooks/05_machine_learning.ipynb) documents the 41 predictors, training-only medians, date alignment, model selection, error analysis and explanations. The four modules in src/ cover feature engineering, training, evaluation and dashboard prediction. [Metadata](models/metadata.json) records the one-day horizon, supported city, schema, configuration and metrics. models/kolkata.joblib includes the selected fitted pipeline. models/best_learned.joblib holds the leading learned pipeline, which is also the selected model here.

Four [expanding folds](reports/phase3/folds.csv) checked 60 later targets each inside 477 training pairs. [CV](reports/phase3/cv.csv) chose settings by mean fold MAE. After training-only refits, validation MAE over 152 targets selected Linear Regression before scoring 123 held-out targets. Fixed models used actual daily observations as they became available. The validation period ran from October 2019 through February 2020 and the test from 1 March through 1 July 2020.

| Model | Validation MAE | Test MAE | Test RMSE | Test R² | Test MAE reduction vs persistence |
| --- | ---: | ---: | ---: | ---: | ---: |
| Persistence | 35.16 | 11.35 | 16.64 | 0.8116 | 0.00% |
| Linear Regression | 26.86 | 10.80 | 14.41 | 0.8587 | 4.81% |
| Random Forest | 29.66 | 10.27 | 14.02 | 0.8662 | 9.48% |
| Gradient Boosting | 27.64 | 10.69 | 14.47 | 0.8575 | 5.82% |
| XGBoost | 27.97 | 9.71 | 13.37 | 0.8784 | 14.47% |

- [Full comparison](reports/phase3/comparison.csv) and [daily predictions](reports/phase3/test_predictions.csv). XGBoost scored best on test. The selected model remains Linear Regression to preserve the holdout. Its mean observed-minus-predicted residual was −2.93 points. Its validation advantage of 23.60% shrank to 4.81% on test.
- [Historical forecasts](reports/figures/12_forecast.png), [residuals](reports/figures/13_residuals.png) and [validation permutation importance](reports/figures/14_importance.png). Seven-day AQI mean and current PM10 led permutation importance. Exact linear interventional SHAP and native XGBoost TreeSHAP contributions reconstruct validation predictions. Correlated inputs limit attribution and no causal inference is implied.
- Ran python -m src.train, executed all seven Notebook 05 code cells through nbconvert and validated the notebook. Reloaded models matched held-out predictions. python -m pytest -q passed 17 tests including four forecasting tests covering future mutation, city isolation, missing days, lags, labels, training medians, chronological boundaries, scores and dashboard replay. Raw and cleaned data hashes remain unchanged.
- Limitations include short seasonal windows, dependent errors, unverified end-of-day reporting times and a single supported city. Separate validation is needed before expansion. No live data or guaranteed future improvement. Next, connect src.predict.predict_next_day to a historical Streamlit demo, prepare the report and rehearse the clean rerun.

## Phase 4 · Streamlit dashboard complete

Built [dashboard/app.py](dashboard/app.py), [reusable Plotly figures](dashboard/visualizations.py) and the Streamlit theme in .streamlit/config.toml. Updated src/predict.py to support a cached model bundle through the existing schema and cutoff checks. README.md covers startup and controls.

- Started Streamlit on 127.0.0.1 port 8501. The /_stcore/health endpoint returned ok. Headless Chromium rendered all six sections with 2, 4, 1, 1, 1 and 3 Plotly charts respectively. Inspected desktop screenshots and corrected the sidebar logo and navigation styling.
- Verified the Kolkata replay for 29 February 2020. The saved Linear Regression pipeline forecast 174.31 AQI (Moderate) for 1 March from observations through the origin only. The chart separates recent measurements from the forecast. The dashboard requires measured AQI on the origin and previous seven days.
- python -m pytest -q passed all 21 tests. Four new dashboard tests in tests/test_dashboard.py exercise navigation, pollutant and city changes, matched dates, empty overlap, model inspection, final-date replay, AQI thresholds, missing data/model files and insufficient history. Raw and cleaned checksums are unchanged.
- The archive ends 1 July 2020. Forecast support is limited to historical Kolkata. No additional city models or live readings are available. The academic report and final clean-install rehearsal remain separate delivery tasks.

## Remaining milestones

- [x] Phase 1 · Cleaning and chronological boundaries
- [x] Phase 2 · EDA and hypothesis testing
- [x] Phase 3 · Forecast comparison and reproducible training
- [x] Phase 4 · Streamlit dashboard and smoke tests
- [x] Final academic report and clean rerun

For each phase record changed files, commands, results, unresolved issues and the next handoff here. Acceptance criteria are in PLANS.md.

## Final review · Reproducibility and submission materials

A separate source export of 55f3164 was populated with the updated dependency files and release tests. It started without processed data, charts, report tables or models. A fresh CPython 3.11.18 environment installed 130 packages from the local uv cache. Direct dependencies now include IPython, nbformat and Pillow. No package version changed.

All five numbered notebooks ran in order (32 code cells), with model training between 04 and 05. Every stored output matched the corresponding fresh notebook output. The 41 CSV reports, 14 PNGs, cleaned CSV, both Joblib files and metadata JSON reproduced byte for byte. The original raw digest was unchanged.

The final clean suite passed 25 tests. Four release tests check notebook and figure integrity, numerical summaries, all 41 feature columns, all 123 prediction replays, validation and test metrics, CV ranking and the written model comparison tables. Streamlit returned a healthy response and all six sections rendered in headless Chromium. No project runtime, import or path errors were found during the final run.

- [Academic report](reports/academic_report.pdf) and [editable source](reports/academic_report.md)
- [40 viva questions](reports/viva_questions.md) and [12-slide outline](reports/presentation_outline.md)
- [Final verification and executed commands](reports/final_verification.md)

Before submission, supply the institutional details, supervisor, names, roll numbers and actual contributions. The historical data limitations still apply. No remote publication or submission was performed.

## Independent review after 7664cef

[Examiner review](reports/examiner_review.md) records the failure reproductions and statistical sensitivity check. Training now fingerprints the dashboard artifacts. Forecast replay checks the historical snapshot and performance tables are checked before rendering. A root pytest configuration fixes standalone test discovery. The five-notebook clean rebuild matched the submitted evidence before these changes. Retraining and rerunning Notebook 05 preserved all scores. Both test entry points passed 28 tests and Chromium rendered six pages. The original 25-test verification describes the prior revision. Academic identifiers and actual team contributions still need completion.

## Joint academic presentation

- Added the university, subject and both presenters’ names and student IDs to the README, academic report and PowerPoint.
- Prepared 12 slides with presenter notes, four editable charts, four tables and a historical dashboard screenshot. Jeet presents slides 1–6 and Ashif presents slides 7–12.
- Checked the PowerPoint package, slide geometry and speaker notes. Reviewed rendered slides and the updated PDF cover. The project suite passed all 28 tests. No model parameters or results changed.
