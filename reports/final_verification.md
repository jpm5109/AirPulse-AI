# AirPulse AI · Final verification

> **Presentation update.** This review predates the [joint presentation](AirPulse_AI.pptx). The team has since supplied the university, subject, names and student IDs. The report and README now include those details. The professor and submission date remain unspecified.

See the [subsequent examiner review](examiner_review.md) for the integrity fixes, standalone pytest configuration and 28-test rerun.

**Outcome.** All five numbered notebooks ran in sequence, all five forecasting approaches were scored and all six dashboard views rendered. The final suite passed 25 tests. No reproducibility blocker was found for the tested Linux environment.

## Scope and evidence

The source baseline was local commit 55f3164. We inspected the tracked tree, instructions, code, notebooks, reports, tests and saved artifacts. A separate export omitted processed data, reports and models. It used the updated dependency files and a new virtual environment. Source acquisition meant reading the tracked Kaggle snapshot. No new download or publisher-side comparison was performed.

| Stage | Executed evidence |
| --- | --- |
| 01 · Acquisition | 4 code cells. Verified raw digest, coverage, types, nulls, duplicate keys, numerical ranges and review flags. |
| 02 · Cleaning | 5 code cells. All 29,531 records retained, 16 original fields reconciled, four calendar fields added. |
| 03 · Exploration | 11 code cells. Ten plots, including matched 2019 dates, time trends, particle distributions, coverage and correlations. |
| 04 · Inference | 5 code cells. Descriptive summaries, rank and linear correlations, seasonal means, dependence diagnostic and robust contrast. |
| Training | Four chronological folds, 14 candidate configurations across five methods. Rebuilt predictors, both Joblib files and metadata. |
| 05 · Evaluation | 7 code cells. Scores, forecast and residual charts, permutation importance, linear and tree SHAP reconstruction and historical replay. |
| Application | Local HTTP health response ok. Chromium rendered 2, 4, 1, 1, 1 and 3 Plotly charts in sidebar order, with no Streamlit exceptions. |
| Documentation | README with Mermaid architecture, editable report, 10-page PDF with four generated charts, 40 viva answers and 12-slide outline. |

The original unnumbered acquisition example was preserved and was outside this five-notebook run. We compared cell outputs independently of execution timing metadata. All five sets of outputs matched. Byte comparisons also matched all 41 CSV reports, 14 PNGs, the processed dataset, model metadata and two Joblib artifacts. These are exact reproductions on the tested platform. Different library or font versions may affect serialized files and rendering.

## QA findings

- **Timing.** For all 752 eligible pairs, checks align inputs to the preceding day and labels to observed target dates. A separate calculation checked current readings, 1/3/7-day offsets, trailing means and sample deviations, weekdays, months and seasons. Gap deletion, shuffled rows, future mutation and other-city changes were exercised. No feature leakage was detected under the stated availability assumption.
- **Splits.** Target dates give 477 training, 152 validation and 123 test pairs. Each expanding fold ends before its checking window. The last known outcome can be used as the next origin reading. The model and median imputer fit inside GridSearchCV. The saved medians match training rows. Each family’s chosen settings minimise its fold-average MAE.
- **Statistics.** Tests recalculate the descriptive table from raw values, matched dates and city means, paired AQI correlations, seasonal summaries and the Bartlett-weighted variance, Wald statistic, interval and p-value. The winter excess is 265.09 points (95% interval 226.37–303.80) in one cycle. The 41 reproduced CSVs cover the remaining tabulations. Reproduction of a calculation cannot independently validate source measurements.
- **Scores.** Both periods’ predictions were aligned to observed targets. Recalculation covered MAE, RMSE, R², bias, lag-one residual correlation, 90th percentile absolute miss and absolute and percentage MAE savings. CSV and metadata agree. The [score table](phase3/comparison.csv) matches the rounded README, report and progress tables. Validation chose Linear Regression. Its test MAE of 10.80 was 4.81% below persistence (11.35). XGBoost recorded 9.71 on test. No test-driven reselection was performed.
- **Replay.** All 123 selected-model forecasts matched after truncating the input separately before each target date. Pipeline reloads matched stored predictions. At the end of 29 February 2020, the forecast for 1 March was 174.31 (Moderate). The observation was 196. The dashboard separately checks the final replay date.
- **Dashboard.** Overview, Air Quality Analytics, City Comparison, Statistical Insights, AQI Forecast and Model Performance rendered in Chromium. AppTest exercised navigation, pollutant and city changes, matched and empty intersections, period and model switching, date replay, missing model/data files, inadequate history and category boundaries.
- **Execution issues.** No project runtime error, broken import or incorrect path required a code change during this run. The notebook kernel warned about unencrypted local transport. Keep kernels private. A font-cache warning during the first PDF inspection did not prevent rendering. The project data and model did not change.

## Commands executed

The following records the substantive commands from the rehearsal. The temporary workspace paths describe this run. Use the [README](../README.md) for the portable sequence. The fresh environment used cached distributions, so external package registry availability was not tested.

```bash
# From the working repository
git status -sb
git ls-files
cat AGENTS.md
export HOME=/workspace/work UV_CACHE_DIR=/workspace/work/cache UV_PYTHON_INSTALL_DIR=/workspace/work/python
export XDG_CACHE_HOME=/workspace/work/cache MPLCONFIGDIR=/workspace/work/mpl IPYTHONDIR=/workspace/work/ipython
export JUPYTER_CONFIG_DIR=/workspace/work/jupyter JUPYTER_DATA_DIR=/workspace/work/jupyter-data JUPYTER_RUNTIME_DIR=/workspace/work/runtime
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv pip compile --offline --universal requirements.in -o requirements.txt --quiet
mkdir ../work/release
git archive HEAD .python-version .streamlit AGENTS.md data/raw dashboard notebooks src tests | tar -x -C ../work/release
cp requirements.* ../work/release
cd ../work/release
deactivate
uv venv --offline
source .venv/bin/activate
uv pip install --offline -r requirements.txt
uv pip check
python -V
jupyter nbconvert --to notebook --execute --inplace notebooks/0[1-4]_*.ipynb
python -m src.train
jupyter nbconvert --to notebook --execute --inplace notebooks/05_machine_learning.ipynb
python -m pytest -q
```

The additional release tests and updated documentation were copied into the source export during verification. The initial suite with three new checks passed 24 tests. The fourth added the independent CV and written-table comparison.

```bash
# From the working repository
cp tests/test_release.py ../work/release/tests/
cp README.md PROGRESS.md ../work/release/
cp reports/academic_report.md ../work/release/reports/
cd ../work/release
python -m pytest -q
sha256sum data/*/*csv
python -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8530 --server.headless true
```

In a separate shell, the browser check used the host Playwright and Chromium installation. The temporary browser and PDF build scripts were QA tools outside the application. The repository includes the repeatable Streamlit AppTest suite.

```bash
cd /workspace
curl -fsS http://127.0.0.1:8530/_stcore/health
python3 work/check-pages.py
cd AirPulse-AI/reports
python3 ../../work/pdf.py
pdftoppm -scale-to 450 -png academic_report.pdf ../../work/pg
pdftotext -layout academic_report.pdf ../../work/report.txt
```

The PDF was rendered and visually inspected. The original and processed SHA-256 digests were respectively

```text
0d84b21c3e4878bbad8df362f2ab05f61ad959538dddf5918e714077ed3c1847
adc5483d67e5f2ab3255f1b81c4404647bc4fe9541767dfc94ecb6bbb7313346
```

## Remaining limitations and handoff

The replay assumes daily readings were published by the end of their recorded date. The dataset cannot verify that assumption. Concentration units remain unverified, flagged anomalies are preserved, city coverage varies and the archive ends in July 2020. The model was evaluated only for Kolkata. Seasonal effects come from one cycle, and performance gains are descriptive for one historical holdout.

No live deployment, mobile or cross-browser certification, independent new holdout, remote push or university submission was performed. No technical blocker remains for the tested local demonstration. Replace the university, professor, student, roll number, submission date and contribution placeholders before academic submission. Keep the PDF consistent with the completed editable report.

## Final checkout check

Ran `python -m pytest -q` again in the working checkout after documentation updates. All 25 tests passed. The clean export also passed 25. Local Markdown paths resolved, the viva and outline numbering checks passed, and `pdfinfo reports/academic_report.pdf` confirmed ten A4 pages. Git whitespace checks passed.
