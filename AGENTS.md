# AirPulse AI — Project Instructions

## Project Overview

AirPulse AI is an advanced academic and resume-worthy data science and machine learning project developed by two BTech CSE Data Science students.

Project deadline: 3 days.

The objective is to analyse historical Indian air pollution data, discover pollution patterns, perform statistical analysis, and forecast next-day AQI using machine learning.

## Dataset

Source: https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india

Primary file: data/raw/city_day.csv

Preserve the original dataset without modifications.

## Mandatory Academic Requirements

1. Data acquisition
2. Data cleaning and preprocessing
3. Data visualisation and exploratory data analysis
4. Statistical analysis and hypothesis testing
5. Machine learning modelling and evaluation
6. Final project report

## Technology Stack

- Python 3.11
- Pandas and NumPy
- Matplotlib, Seaborn and Plotly
- SciPy and Statsmodels
- Scikit-learn and XGBoost
- Joblib
- Jupyter Notebook
- Streamlit
- Pytest

## Machine Learning Requirements

Predict next-day AQI using only information available at the forecast date.

Start with Kolkata as the primary forecasting city. Include other cities if their data quality is sufficient.

Compare the following:

- Persistence baseline
- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor
- XGBoost Regressor

Evaluate using MAE, RMSE and R².

Use chronological train, validation and test splits. Never use random splitting for forecasting.

Ensure lag features correspond to actual calendar days. Prevent cross-city contamination and target leakage.

Fit preprocessing transformations using training data only.

Do not impute missing target values for model evaluation.

## Development Rules

- Inspect the existing repository before modifying files.
- Preserve the existing folder structure wherever practical.
- Write modular, readable and well-commented Python code.
- Use reproducible random seeds.
- Use relative paths resolved from the repository root.
- Include meaningful Markdown explanations in notebooks.
- Execute notebooks and scripts whenever the environment permits.
- Write tests for critical preprocessing and forecasting functions.
- Never fabricate dataset statistics, model metrics, charts or test results.
- Report missing dependencies, unavailable data and execution failures explicitly.
- Do not commit API keys, passwords or credentials.
- Keep the project simple enough for two undergraduate students to explain during a viva.

## Dashboard Requirements

Create a professional Streamlit dashboard with:

- Project overview
- Historical air quality analysis
- City comparison
- Statistical insights
- Next-day AQI forecasting
- Model performance comparison

Clearly distinguish historical observations from predictions.

The dataset ends in 2020. Do not describe the application as a live AQI forecasting service.

## Completion Requirements

The final repository must include executable notebooks, reusable Python modules, trained model generation scripts, a functional dashboard, requirements.txt, README.md, tests and an academic report based on actual results.

Prioritise correctness and completion over unnecessary complexity.