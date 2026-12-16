# AirPulse AI

Historical Indian air quality analysis and next-day AQI forecasting, starting with Kolkata. Phase 1 provides a structurally cleaned dataset and data quality reports. See [the plan](PLANS.md) and [verification log](PROGRESS.md).

## Reproduce the setup

From the repository root with [uv](https://docs.astral.sh/uv/getting-started/installation/) installed, run these commands in Bash. The Python version comes from .python-version.

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip check
python -m pytest -q
jupyter nbconvert --execute --to notebook --inplace notebooks/01_data_acquisition.ipynb notebooks/02_data_cleaning.ipynb
```

The last command refreshes both notebooks in place and regenerates the CSV reports under reports/ and data/processed/cleaned_air_quality.csv. The original AirPulse_AI_01_Data_Acquisition.ipynb remains available for the Phase 0 profile. For interactive use run `jupyter notebook` with the environment active. Choose its Python 3 kernel.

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
