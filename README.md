# AirPulse AI

**Techno India University** · Advanced Data Science Lab

**Jeet Prosad Mandal** (241013007113) and **Ashif Anowar** (241013007124)

[Download the PowerPoint presentation](https://github.com/jpm5109/AirPulse-AI/raw/refs/heads/main/reports/AirPulse_AI.pptx)

**Can a model forecast tomorrow’s air quality in Kolkata more accurately than repeating today’s reading?** In a historical replay over 123 days, the model selected by validation reduced mean absolute error from 11.35 to 10.80 AQI points. The gain was 4.81% and varied across periods.

[Academic report (PDF)](reports/academic_report.pdf) · [Editable report](reports/academic_report.md) · [Examiner review](reports/examiner_review.md) · [Initial verification](reports/final_verification.md) · [Viva guide](reports/viva_questions.md) · [Presentation outline](reports/presentation_outline.md)

![Observed and predicted daily AQI for Kolkata on the test dates](reports/figures/12_forecast.png)

## Problem and scope

Air quality can change quickly, but consecutive days often resemble one another. A useful next-day forecast needs to improve on that persistence. AirPulse explores pollution patterns in 26 Indian cities and tests an end-of-day forecast for **Kolkata only**. The dashboard replays historical dates. The archive ends on 1 July 2020.

### Data

Rohan Rao, [Air Quality Data in India](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india), Kaggle. The tracked [city_day.csv](data/raw/city_day.csv) contains 29,531 city-days from 1 January 2015 to 1 July 2020. AQI is available on 24,850 rows. Monitoring periods vary, so the three-city comparison uses all 365 jointly observed days in 2019.

For recovery, restore a missing file from Git with `git restore --source=HEAD -- data/raw/city_day.csv` only if no local copy needs preserving. Alternatively download the Kaggle ZIP, extract only city_day.csv into data/raw/ and run `python -m pytest -q tests/test_raw_data.py`. Investigate a checksum mismatch before continuing. Keep credentials and local data edits out of version control.

## Architecture

```mermaid
flowchart TD
    A["Kaggle city_day.csv"] --> B["01 · Profile and audit"]
    A --> C["02 · Structural cleaning"]
    C --> D["Cleaned daily CSV"]
    D --> E["03–04 · Exploration and inference"]
    D --> F["Calendar features and next-day pairs"]
    F --> G["Training CV → validation selection → test scoring"]
    G --> H["Joblib pipeline and schema"]
    G --> I["05 · Metrics, residuals and explanations"]
    D --> J["Streamlit dashboard"]
    E --> J
    H --> K["Historical prediction API"]
    D --> K
    K --> J
    I --> J
```

## Reproduce the project

Use Bash, Git and [uv](https://docs.astral.sh/uv/getting-started/installation/). Run commands from the repository root. The tested environment uses CPython 3.11.18 on Linux x86-64 and the CPU build of XGBoost. The first install may download Python and packages.

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip check
```

Use the checkout containing the five numbered notebooks. If an environment already exists, activate it directly. For a read-only home directory, set writable cache paths **before** setup, as described in the [verification report](reports/final_verification.md). To adjust dependencies, edit requirements.in and regenerate with `uv pip compile --universal requirements.in -o requirements.txt`.

### Full pipeline

These commands regenerate derived files and update numbered notebooks in place. Preserve any local edits first. Notebook 01 profiles the tracked snapshot offline. The original AirPulse_AI_01_Data_Acquisition.ipynb remains as a legacy example outside the five-notebook workflow.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
jupyter nbconvert --to notebook --execute --inplace notebooks/0[1-4]_*.ipynb
python -m src.train
jupyter nbconvert --to notebook --execute --inplace notebooks/05_machine_learning.ipynb
python -m pytest -q
```

| Stage | Evidence |
| --- | --- |
| [01 Acquisition](notebooks/01_data_acquisition.ipynb) | [Dictionary](reports/data_dictionary.csv), date coverage and flagged readings |
| [02 Cleaning](notebooks/02_data_cleaning.ipynb) | [Quality audit](reports/data_quality_before_after.csv), calendar fields and preserved missing targets |
| [03 Exploration](notebooks/03_exploratory_analysis.ipynb) | [Matched comparisons](reports/phase2/matched_2019_summary.csv), seasonal distributions and trends |
| [04 Inference](notebooks/04_statistical_analysis.ipynb) | [Seasonal contrast](reports/phase2/winter_monsoon_test.csv) with autocorrelation-robust uncertainty |
| [Training](src/train.py) and [05 Evaluation](notebooks/05_machine_learning.ipynb) | [Scores](reports/phase3/comparison.csv), [model schema](models/metadata.json), residuals, permutation importance and SHAP |

## Methodology and results

Within each city the feature builder reindexes to calendar days. The 41 inputs use current values, 1/3/7-day lags, trailing 3/7-day means and standard deviations and calendar indicators. Today’s AQI and tomorrow’s observed AQI must both exist. The training pipeline learns predictor medians inside each fold. Neither targets nor missing days are filled with future data.

Four expanding folds of 60 evaluation targets tune each family on 477 training pairs. Validation MAE selects the model across 152 targets. The frozen pipelines score the same 123 test dates. Each new forecast uses readings available through its own origin. See [target windows](reports/kolkata_splits.csv) and [CV results](reports/phase3/cv.csv).

| Model | Validation MAE | Test MAE | Test RMSE | Test R² | Test MAE reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Persistence | 35.16 | 11.35 | 16.64 | 0.8116 | 0.00% |
| **Linear Regression** | **26.86** | 10.80 | 14.41 | 0.8587 | 4.81% |
| Random Forest | 29.66 | 10.27 | 14.02 | 0.8662 | 9.48% |
| Gradient Boosting | 27.64 | 10.69 | 14.47 | 0.8575 | 5.82% |
| XGBoost | 27.97 | 9.71 | 13.37 | 0.8784 | 14.47% |

MAE and RMSE are in AQI points. Reductions use unrounded MAE relative to persistence. **Linear Regression** won validation. XGBoost had the lowest test error. Switching models on that basis would turn the test period into a second selection set.

## Dashboard and prediction API

```bash
python -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```

Open [localhost:8501](http://127.0.0.1:8501) on the host. Start with **Overview**, choose a pollutant in **Air Quality Analytics**, then export matched dates in **City Comparison**. Explore seasonal uncertainty in **Statistical Insights**. **AQI Forecast** replays origins from 29 February through 30 June 2020 and requires eight consecutive AQI observations. **Model Performance** switches between validation and test results. No paid service or API key is needed.

```python
import pandas as pd
from src.feature_engineering import DATA
from src.predict import predict_next_day

history = pd.read_csv(DATA, parse_dates=["Date"])
print(predict_next_day(history, city="Kolkata", as_of="2020-02-29"))
```

The example forecasts 174.31 points for 1 March. The recorded AQI was 196. The function discards later records. Use trusted Joblib files only. The dashboard checks the historical snapshot, saved model and displayed forecast reports against the training record. Rebuild them together after a change. These checks detect file mismatches and assume a trusted source.

## Repository structure

| Path | Contents |
| --- | --- |
| data/raw, data/processed | Original CSV and cleaned daily table |
| notebooks | Five executed notebooks and the original inspection example |
| src | Preprocessing, feature construction, training, evaluation and prediction |
| models | Selected bundle, learned pipeline and metadata |
| dashboard, .streamlit | Application, Plotly charts and theme |
| reports | Academic materials, quality tables, figures, phase2 and phase3 results |
| tests | Data integrity, statistics, time alignment, forecasts, application and release checks |
| [PLANS.md](PLANS.md), [PROGRESS.md](PROGRESS.md) | Acceptance criteria and execution record |

## Limitations and future improvements

The dataset lacks publication timestamps and explicit concentration units. Extreme readings remain flagged. One seasonal cycle limits inference, and the short test period cannot show year-round reliability. Same-day associations cannot establish causation. A future study should verify source units and timestamps, add weather forecasts issued by the origin, test multiple years using rolling origins, calibrate prediction intervals and evaluate other cities separately.

## Presentation roles

The [12-slide PowerPoint](reports/AirPulse_AI.pptx) includes speaker notes and a handoff after slide 6.

| Presenter | Student ID | Suggested speaking assignment |
| --- | --- | --- |
| Jeet Prosad Mandal | 241013007113 | Slides 1–6, research question, data quality, city comparisons and seasonal analysis |
| Ashif Anowar | 241013007124 | Slides 7–12, forecasting, model evaluation, dashboard demonstration and conclusions |
