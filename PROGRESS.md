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

## Remaining milestones

- [x] Phase 1 · Cleaning and chronological boundaries
- [ ] Phase 2 · EDA and hypothesis testing
- [ ] Phase 3 · Forecast comparison and reproducible training
- [ ] Phase 4 · Dashboard, report and clean rerun

For each phase record changed files, commands, results, unresolved issues and the next handoff here. Acceptance criteria are in PLANS.md.
