# AirPulse AI · Independent submission review

> **Presentation update.** This review predates the [joint presentation](AirPulse_AI.pptx). The team has since supplied the university, subject, names and student IDs. The report and README now include those details. The professor and submission date remain unspecified.

**Decision.** The checked-in historical Kolkata demonstration passes technical review after the changes below. No unresolved critical or high-severity technical defect was found in the tested workflow. The university submission remains incomplete until the students supply the administrative details and confirm their contributions.

The review began at commit 7664cef. Locations below use that revision for the original defects. The review used the archived source data, code, stored outputs and an independent run. It did not rely on prior pass counts.

## Findings by severity

| Severity and status | Location | Evidence and action |
| --- | --- | --- |
| High · fixed | dashboard/app.py, forecast and performance at original lines 238–300, src/train.py 97–111 | The replay and performance views could silently combine mismatched inputs. In temporary copies, removing the 29 February 2020 PM10 value changed the replay from 174.31 to 168.44. Substituting validation predictions for the test file kept the test metrics beside a chart of a different period. The actual repository files matched. Training now writes SHA-256 digests for the dashboard model, comparison, prediction files and importance table. The dashboard checks the model bytes before loading, validates the cleaned snapshot against the model and checks the displayed reports against the training record. Three new regression tests exercise these failures. |
| Medium · fixed | tests/test_dashboard.py, tests/test_forecasting.py, tests/test_preprocessing.py and tests/test_release.py imports | The standalone pytest launcher failed collection in these four modules because the root was absent from the import path. Added pytest.ini. Both launch methods now pass. |
| Medium · submission action | reports/academic_report.md lines 9–15, corresponding PDF cover, README.md team section and reports/presentation_outline.md slide 1 | University, course, names, roll numbers, professor, date and contribution details are placeholders. Complete them consistently and export the revised report before submission. The actual contribution split cannot be inferred from this checkout. |
| Medium · interpretation | reports/academic_report.md sections 06–08 and notebooks/05_machine_learning.ipynb, held-out evaluation | The observed improvement is small and varies over time. The report appropriately limits its claim to this window. Present the uncertainty check below alongside the percentage gain. XGBoost had the lowest test error. Switching after seeing those scores would compromise selection. |
| Medium · data provenance | notebooks/01_data_acquisition.ipynb, numerical ranges and reports/readings_for_review.csv | Unverified units, 543 AQI readings above 500, 256 PM2.5 readings above PM10 and repeated NO/CO readings in Ahmedabad require source investigation before environmental or health recommendations. Daily publication times are unavailable. The end-of-day availability assumption is essential. |
| Low · portability | notebooks/01–05, particularly Notebook 05’s SHAP cell, and reports/academic_report.md | The prose and some assertions describe a fixed snapshot. The linear explanation assumes the selected estimator is linear. Review the narrative, assertions, figures, README and PDF together before changing the dataset or winner. The legacy acquisition notebook still contains an empty handover template. It is excluded from the documented numbered workflow. |
| Low · trusted inputs only | src/predict.py line 11, dashboard/app.py load_bundle and Notebook 05 | Joblib deserialisation requires trusted inputs. The dashboard checksum guards against accidental mismatch. Anyone who controls both the manifest and the files could replace both. The Python API accepts a local model path. Keep it out of untrusted upload flows. |

## Forecast and statistical audit

- The target is AQI on the next calendar date in the same city. Reindexing to daily frequency precedes shifting. Three- and seven-day rolling statistics end at the forecast origin. All 41 inputs were compared with date-based calculations. Removing a date, mutating later measurements and mixing cities in a shuffled input did not reveal future or cross-city access.
- The 752 observed pairs partition by target date into 477 training, 152 validation and 123 test rows. The final check in each expanding fold precedes validation. The model-selection rule uses validation MAE. The imputer sits inside each CV fit. A fresh median imputer and linear fit on training rows independently reproduced all 123 stored predictions. Every held-out origin also passed truncated-history replay.
- The measured validation winner was Linear Regression. Test MAE, RMSE and R² were 10.8042, 14.4093 and 0.8587. Persistence MAE was 11.3496. XGBoost scored 9.7077 MAE. Model scores were reconciled to predictions and written tables. The review found no fabricated results in the checked snapshot.
- The seasonal comparison covers one fully observed October–September cycle. The recomputed winter excess is 265.09 points with a 14-lag HAC interval of 226.37–303.80. Seasonal observations are dependent. Inspecting the seasonal plots before the contrast makes the analysis exploratory. The normal-reference p-value is conditional on the model. It cannot identify a causal mechanism or capture between-year variability.

### How certain is the forecasting advantage?

For each target, subtract the selected model’s absolute error from persistence’s absolute error. Positive values favour the selected model. Mean savings were 0.545 points (4.81%). Linear Regression won 60 days and persistence won 63. Larger wins on some days can lower the average without winning most days.

An exploratory intercept-only regression on paired daily savings, with Bartlett HAC errors and finite-sample correction, yields a 95% interval of −1.52 to 2.61 points at seven lags. The intervals at 14 and 28 lags are −1.75 to 2.85 and −2.04 to 3.13. All include zero. This post-evaluation sensitivity check assumes short-range dependence and a meaningful average over this window. It does not prove equal performance. It did not influence model selection.

Reproduce from the project root in the project environment.

```python
import numpy as np
import pandas as pd
import statsmodels.api as sm

p = pd.read_csv("reports/phase3/test_predictions.csv")
gain = (p.actual - p.Persistence).abs() - (p.actual - p["Linear Regression"]).abs()
print(gain.mean(), (gain > 0).sum(), (gain < 0).sum())
for lag in (7, 14, 28):
    fit = sm.OLS(gain, np.ones(len(gain))).fit(
        cov_type="HAC", cov_kwds={"maxlags": lag, "use_correction": True}, use_t=False
    )
    print(lag, fit.conf_int().to_numpy())
```

## Execution evidence

1. Inspected the 94 tracked files at the baseline, including the six notebook files, six test modules, project instructions, score files, model metadata and PDF text. The canonical pipeline uses notebooks 01–05. The legacy notebook was inspected only.
2. Exported sources, raw data, instructions and documentation into an isolated directory without derived CSVs, models or charts. Created a CPython 3.11 environment with uv venv --offline and installed the lock using the local package cache. Dependency checks passed. No publisher download or external registry test was performed.
3. Ran the following sequence. All 32 numbered code cells ran. The original 25 tests passed. The fresh outputs matched all five sets of stored cell outputs, 41 CSV reports, 14 figures, both datasets and all three model files byte for byte, excluding notebook execution metadata.
4. After the fix, reran training, Notebook 05 and the expanded suite. The numerical results and model bytes remained unchanged. Only the metadata file gained the integrity record. The isolated build passed 28 tests through python -m pytest. The working tree passed 28 through pytest.
5. The local health endpoint returned ok. Headless Chromium loaded Overview, Air Quality Analytics, City Comparison, Statistical Insights, AQI Forecast and Model Performance, with 2, 4, 1, 1, 1 and 3 Plotly charts respectively. No Streamlit exceptions appeared. AppTest exercised filter changes, missing inputs, inadequate history, replay and mismatched files.
6. Scanned tracked filenames and 111 reachable Git blobs at baseline for common private-key markers, token patterns, credential URLs and literal password assignments. One pattern matched embedded PNG data in Notebook 05. No confirmed credentials were found. This was a pattern-based check, with no assurance about remote-only branches, external systems or arbitrary encodings.

```bash
uv venv --offline
source .venv/bin/activate
uv pip install --offline -r requirements.txt
uv pip check
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
jupyter nbconvert --to notebook --execute --inplace notebooks/0[1-4]_*.ipynb
python -m src.train
jupyter nbconvert --to notebook --execute --inplace notebooks/05_machine_learning.ipynb
python -m pytest -q
pytest -q
python -m streamlit run dashboard/app.py --server.headless true --server.port 8531 --server.address 127.0.0.1
```

**Academic coverage.** The numbered notebooks and report cover acquisition, structural cleaning, visualisation, statistical inference, forecasting and evaluation. The six-section dashboard, reusable modules, training scripts, tests and documentation are present. The presentation artifact is a slide outline. Check institutional formatting and presentation requirements separately. This review covers historical evaluation on Linux and Chromium. No independent future cohort, live service, mobile certification or remote submission was tested.
