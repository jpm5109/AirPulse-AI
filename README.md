# AirPulse AI

Historical Indian air quality analysis and next-day AQI forecasting, starting with Kolkata. The project includes structural cleaning, historical comparisons and a seasonal analysis for Kolkata. See [the plan](PLANS.md) and [verification log](PROGRESS.md).

## Reproduce the setup

From the repository root with [uv](https://docs.astral.sh/uv/getting-started/installation/) installed, run these commands in Bash. The Python version comes from .python-version.

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip check
jupyter nbconvert --execute --to notebook --inplace notebooks/01_data_acquisition.ipynb notebooks/02_data_cleaning.ipynb
jupyter nbconvert --execute --to notebook --inplace notebooks/03_exploratory_analysis.ipynb notebooks/04_statistical_analysis.ipynb
python -m pytest -q
```

The notebook commands refresh the four numbered notebooks in place, regenerate data/processed/cleaned_air_quality.csv and update the reports. See [figures](reports/figures/) and [numerical results](reports/phase2/) for the Phase 2 outputs. The original AirPulse_AI_01_Data_Acquisition.ipynb remains available for the Phase 0 profile. For interactive use run `jupyter notebook` with the environment active. Choose its Python 3 kernel.

Edit direct dependencies in requirements.in. Regenerate pins with `uv pip compile --universal requirements.in -o requirements.txt` and repeat the checks. Pandas 2 preserves the original notebook's object-column summaries. Linux x86-64 uses the CPU build of XGBoost. KaggleHub is optional and only used in a commented download example.

## Source and recovery

The tracked file data/raw/city_day.csv comes from Rohan Rao's [Air Quality Data in India](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india). No credentials are needed for the checked-in snapshot.

If the file is missing, run `git restore --source=HEAD -- data/raw/city_day.csv` only after confirming there is no local copy to preserve. Alternatively, sign in to Kaggle, open the dataset link, select **Download** and download the dataset ZIP. Extract only city_day.csv into data/raw/ without renaming or re-saving it. Run the tests again. If the checksum differs, investigate the version or line endings before analysis. Keep credentials outside the repository.

### Cloud workspaces with a read-only home directory

In this checkout, set writable cache paths before the setup commands. If .venv already exists, skip `uv venv` and activate it directly.

```bash
export UV_CACHE_DIR=/workspace/work/cache UV_PYTHON_INSTALL_DIR=/workspace/work/python
export XDG_CACHE_HOME=/workspace/work/cache MPLCONFIGDIR=/workspace/work/mpl
export JUPYTER_CONFIG_DIR=/workspace/work/jupyter JUPYTER_DATA_DIR=/workspace/work/jupyter-data
export IPYTHONDIR=/workspace/work/ipython JUPYTER_RUNTIME_DIR=/workspace/work/runtime
```

## Next-day AQI for Kolkata

From the repository root with the environment active, regenerate the training artifacts and refresh the [forecast notebook](notebooks/05_machine_learning.ipynb).

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m src.train
jupyter nbconvert --execute --to notebook --inplace notebooks/05_machine_learning.ipynb
python -m pytest -q
```

The notebook reads the frozen run by default and exports the linear SHAP decomposition. See [model metadata](models/metadata.json) for the ordered 41 features, versions, horizon, supported city, split dates and scores. [Phase 3 reports](reports/phase3/) include CV results, predictions indexed by target date, residuals and validation explanations. The selected pipeline is bundled in models/kolkata.joblib. Load only trusted Joblib files.

### Dashboard replay

```python
import pandas as pd
from src.feature_engineering import DATA
from src.predict import predict_next_day

history = pd.read_csv(DATA, parse_dates=["Date"])
forecast = predict_next_day(history, city="Kolkata", as_of="2020-02-29")
print(forecast)
```

Provide cleaned daily City, Date, AQI, PM2.5, PM10, NO2, O3 and CO columns. Include the preceding seven calendar days for complete lag history. The function ignores later observations, requires current AQI, and uses training medians for unavailable predictors. Origins before the end of validation are rejected. For historical evaluation, use origins from 29 February through 30 June 2020. Omitting as_of uses the latest city reading. No observed next-day target is available after 1 July 2020. Clearly label predictions and observations separately.

## Streamlit dashboard

With the project environment active, run the following from the repository root.

```bash
python -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```

Open http://127.0.0.1:8501 on the machine running Streamlit. The app uses the local cleaned snapshot, Phase 2 and 3 reports and trusted Kolkata model. No API keys or external data service are required. Source files are cached by modification time.

- **Overview** shows recorded city-days and monthly means. **Air Quality Analytics** filters by city, dates and measurement.
- **City Comparison** intersects observed dates before aggregating. Export the matched daily CSV to reproduce the comparison.
- **Statistical Insights** shows the seasonal test and correlation matrices with pair counts.
- **AQI Forecast** replays the held-out period. Select an end-of-day origin between 29 February and 30 June 2020. The dashboard requires eight consecutive AQI readings to display the full lag history. The gold diamond is the following day's estimate.
- **Model Performance** switches between validation and test scores and lets you inspect each model's residuals. The importance plot refers to the validation-selected learned model.

Run `python -m pytest -q tests/test_dashboard.py` for the Streamlit smoke tests.
