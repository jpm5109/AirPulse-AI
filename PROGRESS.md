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

## Remaining milestones

- [ ] Phase 1 · Cleaning and chronological boundaries
- [ ] Phase 2 · EDA and hypothesis testing
- [ ] Phase 3 · Forecast comparison and reproducible training
- [ ] Phase 4 · Dashboard, report and clean rerun

For each phase record changed files, commands, results, unresolved issues and the next handoff here. Acceptance criteria are in PLANS.md.
