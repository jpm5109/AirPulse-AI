# AirPulse AI

Explore historical air quality across **26 Indian cities** and replay **next-day AQI forecasts for Kolkata**. The Streamlit dashboard lets you compare cities on the same dates, explore seasonal patterns and see how two models performed against recorded observations.

Built by **Jeet Prosad Mandal** and **Ashif Anowar**.

[Quick start](#quick-start) · [Dashboard tour](#dashboard-tour) · [Forecast results](#methodology-and-results) · [Python API](#dashboard-and-prediction-api) · [Notebooks](notebooks)

<picture>
  <source media="(prefers-color-scheme: light)" srcset="docs/overview-day.png">
  <img src="docs/overview-night.png" alt="AirPulse AI overview with monthly AQI trends and the distribution of AQI categories across 26 Indian cities">
</picture>

View the full dashboard preview in [Day mode](docs/overview-day.png) or [Night mode](docs/overview-night.png).

## Quick start

The repository includes the cleaned dataset, both trained models and evaluation results. To run the dashboard locally on Linux with [uv](https://docs.astral.sh/uv/getting-started/installation/), use the following commands.

```bash
git clone https://github.com/jpm5109/AirPulse-AI.git
cd AirPulse-AI
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
python -m streamlit run dashboard/app.py
```

Open [localhost:8501](http://localhost:8501). The app runs locally without an API key. The archive ends on **1 July 2020**, so all forecasts are historical replays.

## Dashboard tour

Use the floating sidebar to switch between six views. For a first comparison, open **City Comparison** with its default settings. Kolkata, Delhi and Mumbai all reported AQI on the same 365 days in 2019.

| View | What to explore |
| --- | --- |
| Overview | Check monthly AQI trends, category shares and gaps in city coverage. |
| Air Quality Analytics | Pick a city, period and pollutant to compare monthly and seasonal averages. |
| City Comparison | Compare up to six cities on shared observation dates and download the matched readings. |
| Statistical Insights | Examine Kolkata’s winter and monsoon AQI difference and its 95% confidence interval. |
| AQI Forecast | Choose a historical date in Kolkata and switch models to compare next-day forecasts. |
| Model Performance | Compare validation and test errors, inspect residuals and explore feature importance. |

Click or drag the **Day / Night** switch, or focus it with Tab and use Space or the arrow keys. The app starts in Night mode and remembers your preference when browser storage is available. The glass panels lift as the pointer approaches and stay still when reduced motion is enabled.

### Replay a forecast

In **AQI Forecast**, select **Kolkata** and **29 February 2020**. Linear Regression predicts **174.31** for 1 March. Switch to Random Forest to see **178.64**. The [recorded AQI](reports/phase3/test_predictions.csv) was **196**.

![Kolkata forecast for 1 March 2020 showing the previous 30 days of readings and a Linear Regression prediction of 174.31 AQI](docs/kolkata-forecast.png)

## Forecasting question

Does averaging decision trees improve on a linear forecast? We compare **two models implemented from scratch** in [src/models.py](src/models.py). NumPy handles the arithmetic. The project implements the fitting rules, tree splits, resampling, predictions, cross-validation and scoring.

- **Linear Regression** is the baseline. Each input has a weight. We center the training data, use the matrix pseudoinverse to find least-squares weights and recover the intercept.
- **Random Forest** averages 32 regression trees. Each tree samples training rows with replacement. At each split it tries the quartiles of six randomly chosen features and minimizes total squared error. Each child needs at least four rows. The restricted thresholds keep the search small.

For a walkthrough, open [the forecasting notebook](notebooks/05_machine_learning.ipynb). It shows the model code, checks both saved pipelines and replays the same historical date.

![Observed and predicted daily AQI for Kolkata on the test dates](reports/figures/12_forecast.png)

## Data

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

Start with the environment from [Quick start](#quick-start) and run `uv pip check`. The tested configuration uses CPython 3.11.18 on Linux x86-64. To adjust dependencies, edit `requirements.in` and regenerate the lock file with `uv pip compile --universal requirements.in -o requirements.txt`.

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
| [Training](src/train.py) and [05 Evaluation](notebooks/05_machine_learning.ipynb) | [Scores](reports/phase3/comparison.csv), [model schema](models/metadata.json), residuals, permutation importance and linear contributions |

## Methodology and results

Within each city the feature builder reindexes to calendar days. The 41 inputs use current values, 1/3/7-day lags, trailing 3/7-day means and standard deviations and calendar indicators. Today’s AQI and tomorrow’s observed AQI must both exist. The training pipeline learns predictor medians inside each fold. Neither targets nor missing days are filled with future data.

Four expanding folds of 60 evaluation targets compare tree depths 3 and 5 within the 477 training pairs. Depth 5 won. The linear baseline has no tuning parameters. Validation MAE selects the model across 152 targets. The frozen pipelines score the same 123 test dates. Each new forecast uses readings available through its own origin. See [target windows](reports/kolkata_splits.csv) and [CV results](reports/phase3/cv.csv).

| Model | Validation MAE | Test MAE | Test RMSE | Test R² | Test MAE reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Linear Regression** | **26.86** | 10.80 | 14.41 | 0.8587 | 0.00% |
| Random Forest | 31.01 | 10.36 | 14.62 | 0.8545 | 4.11% |

MAE and RMSE are in AQI points. **Linear Regression** won validation and remains the default. The forest reduced test MAE by 4.11% relative to the unrounded linear score. Linear regression had lower test RMSE and higher R². Earlier project versions used these same dates, so confirming performance requires new observations.

## Dashboard and prediction API

To reproduce the [dashboard example](#replay-a-forecast) in Python, run the following from the repository root. Choose an end-of-day date from 29 February through 30 June 2020. The replay needs measured AQI on that date and the seven preceding days.

```python
import pandas as pd
from src.feature_engineering import DATA
from src.predict import predict_next_day

history = pd.read_csv(DATA, parse_dates=["Date"])
for name in ["Linear Regression", "Random Forest"]:
    print(predict_next_day(history, city="Kolkata", as_of="2020-02-29", model=name))
```

The function discards records after the selected date. Use trusted Joblib files only. The dashboard checks the historical snapshot, saved model and displayed forecast reports against the training record. Rebuild them together after a change. These checks detect file mismatches and assume a trusted source.

## Repository structure

| Path | Contents |
| --- | --- |
| data/raw, data/processed | Original CSV and cleaned daily table |
| notebooks | Five executed notebooks and the original inspection example |
| src | Preprocessing, feature construction, training, evaluation and prediction |
| models | Both fitted pipelines in one Joblib bundle and a JSON training record |
| dashboard, .streamlit | Application, Plotly charts and theme |
| docs | Day and Night dashboard previews and a Kolkata forecast replay |
| reports | Data quality tables, figures, statistical summaries and model evaluations |
| tests | Data integrity, statistics, time alignment, forecasts, application and release checks |

## Limitations and future improvements

The dataset lacks publication timestamps and explicit concentration units. Extreme readings remain flagged. One seasonal cycle limits inference, and the short test period cannot show year-round reliability. Same-day associations cannot establish causation. A future study should verify source units and timestamps, add weather forecasts issued by the origin, test multiple years using rolling origins, calibrate prediction intervals and evaluate other cities separately.

## Visual credits

The dashboard bundles [Inter](https://rsms.me/inter/) under the [SIL Open Font License](dashboard/static/OFL.txt).

The switch takes inspiration from [FreeFrontend’s liquid glass pill](https://freefrontend.com/code/2025-06-12-css-liquid-glass/). The decorative [misty hills](https://images.unsplash.com/photo-1470071459604-3b5ec3a7fe05) and [mountain night sky](https://images.unsplash.com/photo-1519681393784-d120267933ba) photographs are bundled under the [Unsplash License](https://unsplash.com/license). The scenes follow your appearance setting, independently of the selected city, date and air quality.
