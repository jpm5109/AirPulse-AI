# AirPulse AI

## Historical air quality in India and next-day AQI forecasting for Kolkata

BTech CSE · Data Science semester project

| Academic details | To be completed |
| --- | --- |
| University | [University name] |
| College and department | [College and department] |
| Course and semester | [Course code, semester and academic year] |
| Student 1 | [Name] · [Roll number] |
| Student 2 | [Name] · [Roll number] |
| Faculty supervisor | [Professor name, designation and department] |
| Submission | [Date] |

## Abstract

We studied daily air quality in 26 Indian cities and evaluated whether a next-day forecast for Kolkata could improve on repeating the current Air Quality Index (AQI). Of 29,531 city-days, 24,850 had measured AQI. We retained missing readings, aligned observations by calendar day and compared three cities on common dates. In one complete Kolkata cycle, winter mean AQI exceeded monsoon mean AQI by 265.09 points. We estimated uncertainty using daily errors adjusted for serial dependence.

We evaluated persistence and four regression methods using earlier dates for training and later dates for selection and testing. Linear Regression won validation. On 123 held-out dates its mean absolute error was 10.80 points, compared with 11.35 for persistence. The relative gain of 4.81% was smaller than the validation gain. The result supports historical replay within the evaluated window. Establishing reliable operational performance requires more seasons and verified reporting times.

<!-- page -->

# 01 · Research design

## Introduction

AQI combines information about air pollutants into a daily index that is easier to communicate than separate concentrations. Persistent episodes can make tomorrow resemble today, while abrupt changes can make simple extrapolation fail. A strong same-day association between a pollutant and AQI does not show that the pollutant improves a forecast. It may already contribute to the index.

## Problem statement

Given only observations available at the end of calendar day t in Kolkata, estimate the reported AQI on day t + 1. How much does the model chosen on validation dates reduce absolute error relative to using the most recent observed AQI? This is a sequence of one-day forecasts. Each origin can use the measurements that have become available since the preceding forecast.

## Objectives

1. Audit the archive for uneven coverage, ambiguous records and missing targets.
2. Compare pollution on matched dates and quantify a seasonal difference while allowing for dependent daily observations.
3. Compare five forecasting methods on identical dates using a predefined selection rule.
4. Deliver an inspectable pipeline and a dashboard that separates measurements from forecasts.

## Dataset description

Rohan Rao’s Air Quality Data in India [1] supplies city_day.csv. The snapshot covers 1 January 2015 through 1 July 2020. Each row contains city and date, twelve pollutant fields, numeric AQI and the reported AQI category. The pollutants include fine and coarse particulate measurements, nitrogen compounds, carbon monoxide, sulfur dioxide, ozone and three aromatic compounds.

| Archive measure | Observed result |
| --- | --- |
| Source dimensions | 29,531 rows × 16 columns |
| Distinct cities | 26 |
| Observed AQI | 24,850 city-days |
| Missing AQI | 4,681 city-days (15.85%) |
| Kolkata coverage | 10 April 2018 – 1 July 2020 |
| Kolkata observed AQI | 754 of 814 days |

The unit of analysis is a recorded city-day. Pooled means give longer reporting histories more weight. They cannot measure population exposure.

<!-- page -->

# 02 · From source to daily table

## Data acquisition

Notebook 01 reads the tracked Kaggle snapshot, verifies its dimensions and profiles types, nulls, ranges, dates and duplicate keys. A checksum test identifies the exact source revision. The final reproduction used these bytes offline. The data dictionary marks concentration units as unverified because the file does not state them.

## Data cleaning

Notebook 02 parses ISO dates, normalises city labels and requires a unique city-date key. The policy collapses identical rows but stops on conflicting readings for review. It treats malformed, infinite and negative numeric entries as missing. This snapshot contains no invalid dates, duplicate keys or such invalid measurements. We kept every row and added year, month, weekday and season.

| Field | Missing rows | Share |
| --- | ---: | ---: |
| Xylene | 18,109 | 61.32% |
| PM10 | 11,140 | 37.72% |
| Ammonia | 10,328 | 34.97% |
| PM2.5 | 4,598 | 15.57% |

There were no missing calendar dates within individual city spans. A date can still be present with no AQI. All 60 missing Kolkata AQI readings fell in 2018. Mumbai lacked AQI on 1,234 of 2,009 recorded days. Filling these gaps by interpolation could give earlier features access to future measurements.

## Data quality decisions

We flagged 543 AQI values above 500 and 256 records where PM2.5 exceeded PM10. The largest AQI was 2,049 in Ahmedabad on 19 February 2018. Ahmedabad’s NO and CO were exactly equal in 1,317 of 1,400 jointly measured rows. These patterns warrant source investigation. The available records do not identify which measurements are erroneous, so we preserved the values and flagged them separately.

A read-back comparison checked the saved 20-column table against all 16 original fields after parsing and ordering. We left missing predictors for the training pipeline and excluded missing targets only when constructing supervised examples.

Evidence files include data_dictionary.csv, data_quality_before_after.csv and readings_for_review.csv under reports/.

<!-- page -->

# 03 · Data visualisation

## Comparing cities on equal terms

Notebook 03 first describes the whole archive. The mean AQI was 166.46, the median was 118 and the middle half of observations lay between 81 and 208. The 95th percentile was 407. The upper tail raises the mean above the median. Moderate was the largest category, accounting for 8,829 of 24,850 classified days (35.53%).

We then matched observations by date. Delhi, Kolkata and Mumbai all reported AQI on every day of 2019. Including only those dates prevents a city with more winter observations from receiving a higher average merely because its reporting calendar differs.

![Figure 1. Monthly mean AQI on the same 365 dates in 2019.](figures/05_matched.png)

| City | Days | Mean AQI | Median AQI | Sample SD |
| --- | ---: | ---: | ---: | ---: |
| Delhi | 365 | 232.10 | 209 | 117.60 |
| Kolkata | 365 | 143.91 | 97 | 104.62 |
| Mumbai | 365 | 107.95 | 93 | 48.30 |

Kolkata and Mumbai had similar annual medians. Their January means differed substantially, at 360.84 and 165.52 respectively. The monthly view exposes variation hidden by an annual summary. Shared dates cannot control for differences in local weather, emissions or monitoring equipment. This descriptive comparison did not determine model settings.

<!-- page -->

# 04 · Statistical analysis

## Seasonal contrast in Kolkata

Notebook 04 uses the complete 365-day cycle from 1 October 2018 to 30 September 2019, before validation. Winter covers December–February, pre-monsoon March–May, monsoon June–September and post-monsoon October–November. Their mean AQI values were 323.58, 111.30, 58.49 and 222.38 respectively.

![Figure 2. Weekly averages and daily autocorrelation before and after fitting seasonal means.](figures/11_dependence.png)

At α = 0.05 the null hypothesis is that expected winter and monsoon daily means are equal. The two-sided alternative is that they differ. We fit four season indicators without an intercept. The coefficient difference compares 90 winter days with 122 monsoon days. Daily lag-one correlation was 0.960 and residual lag-one correlation was 0.825. Treating days as independent would understate dependence.

We used a Newey–West covariance estimator [2] with Bartlett weights, finite-sample correction and 14 daily lags to cover two weekly cycles. The estimated winter excess was 265.09 AQI points, with robust standard error 19.75 and approximate 95% interval 226.37–303.80. The Wald statistic was z = 13.419, with two-sided p ≈ 4.69 × 10⁻⁴¹. We reject equality under the fitted model.

The 7- and 28-day intervals were 230.57–299.60 and 220.98–309.19. Both exclude zero. The normal approximation assumes finite variance and dependence that weakens over time. The analysis is exploratory and covers only one winter and one monsoon. The intervals cannot measure between-year variability or establish causality.

<!-- page -->

# 05 · Machine learning methodology

## Timing and predictors

At each origin we use AQI, PM2.5, PM10, NO₂, O₃ and CO. Within each city a daily calendar preserves gaps. For instance, the three-day AQI lag for 29 February 2020 refers to 26 February. A missing date leaves a missing feature. The target for that origin is the observed AQI on 1 March.

| Feature group | Count | Definition |
| --- | ---: | --- |
| Current measurements | 6 | End of day t |
| Calendar lags | 18 | Six series at t − 1, t − 3 and t − 7 |
| Trailing statistics | 12 | AQI and both PM fields, mean and sample SD over 3 and 7 days |
| Calendar | 5 | Month, weekday and three season indicators with winter as reference |

All 41 inputs are available by the origin under the end-of-day assumption. A trailing window ends on t and requires its full span. We exclude the AQI category and require observed AQI at both ends of each pair. Training medians fill missing predictor values separately within each fold [3].

## Chronological design

| Target period | Inclusive dates | Pairs | Purpose |
| --- | --- | ---: | --- |
| Training | 12 Apr 2018 – 30 Sep 2019 | 477 | Fit and tune |
| Validation | 1 Oct 2019 – 29 Feb 2020 | 152 | Select by MAE |
| Test | 1 Mar – 1 Jul 2020 | 123 | Evaluate frozen models |

Four expanding folds used 237, 297, 357 and 417 earlier pairs, each followed by 60 eligible checking targets. The last training outcome is known at the first checking origin. The preprocessing and estimator are fitted together. Model settings minimise average fold MAE within each family.

Persistence repeats today’s AQI. Linear Regression fits least squares. Random Forest used 100 trees with depth 5 or unrestricted and minimum leaf size 2 or 6. Gradient Boosting tested depths 1 and 2, XGBoost [4] depths 2 and 3. Both tested 60 and 120 trees at learning rate 0.05. Randomised estimators used seed 42.

<!-- page -->

# 06 · Results and discussion

## Which method should the dashboard use?

XGBoost led training cross-validation with mean fold MAE of 15.71. Its chosen depth was 3 with 120 trees. Gradient Boosting selected depth 2 and 120 trees. Random Forest selected unrestricted depth and minimum leaf size 6. Each family was fitted again on all training pairs. Linear Regression achieved the lowest validation MAE and was frozen for the dashboard before test scoring.

| Method | Val. MAE | Test MAE | Test RMSE | Test R² | MAE saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Persistence | 35.16 | 11.35 | 16.64 | 0.8116 | 0.00% |
| Linear Regression | 26.86 | 10.80 | 14.41 | 0.8587 | 4.81% |
| Random Forest | 29.66 | 10.27 | 14.02 | 0.8662 | 9.48% |
| Gradient Boosting | 27.64 | 10.69 | 14.47 | 0.8575 | 5.82% |
| XGBoost | 27.97 | 9.71 | 13.37 | 0.8784 | 14.47% |

MAE averages absolute misses. RMSE takes the square root of mean squared misses and gives large errors more weight. Both use AQI points. R² equals one minus squared error divided by the total squared deviation from the evaluation mean. Savings equal 100 times one minus the ratio of model MAE to persistence MAE, using unrounded test scores.

![Figure 3. Frozen Linear Regression forecasts against observations on all 123 held-out dates.](figures/12_forecast.png)

The selected model saved 0.545 AQI points per test day on average. The relative gain declined from 23.60% on validation to 4.81% on test. XGBoost achieved the lowest test error. Replacing the selected pipeline after seeing those scores would turn test data into selection data.

<!-- page -->

# 07 · Error patterns and explanations

## When did the selected model miss?

For 1 March 2020, the model predicted 174.31 after observing 167 on 29 February. The actual AQI was 196. That day’s underprediction was 21.69 points. Over the entire test period, the average observed-minus-predicted residual was −2.93, indicating mild overprediction overall. The 90th percentile of absolute error was 24.53 points.

![Figure 4. Daily residuals and their distribution. Positive residuals indicate underprediction.](figures/13_residuals.png)

## How should the features be interpreted?

Training-period PM2.5 and same-day AQI had Pearson r = 0.974 and Spearman ρ = 0.934 on 479 paired days. PM10 had r = 0.975 and ρ = 0.935. These associations reflect both common conditions and the construction of AQI. They do not establish next-day predictive value on their own.

Shuffling the seven-day AQI mean across validation rows raised Linear Regression MAE by 14.62 points on average. Shuffling current PM10 raised it by 13.53. Ten repeats measure sensitivity to the shuffle. Correlated lagged values can make shuffled combinations unrealistic. These increases cannot be added together as separate gains.

The linear SHAP decomposition uses a training-mean reference. XGBoost’s native TreeSHAP [4, 5] assigned the largest mean absolute contribution to PM2.5, at 58.56 points. The notebook verified that each method’s contributions plus its base value reconstruct the corresponding validation prediction. These explanations describe model behaviour and do not identify causes of pollution.

<!-- page -->

# 08 · Dashboard and interpretation

## Dashboard implementation

Streamlit presents six views with interactive Plotly charts. Overview describes the archive. Air Quality Analytics filters one city and measurement. City Comparison intersects observed dates before averaging. Statistical Insights exposes paired counts and the seasonal test. AQI Forecast loads the selected Joblib pipeline, while Model Performance displays the saved comparisons, residuals and validation importance.

The replay accepts Kolkata origins from 29 February to 30 June 2020. It requires eight consecutive AQI readings, filters history through the selected origin and checks the ordered feature schema. Missing artifacts or insufficient history trigger a message. The model and data caches use file modification times.

## Limitations

One city and a short test window give limited evidence about generalisation. Validation includes winter, while the test runs from March into July. The periods have different distributions, and the residuals may remain dependent. The reported MAE reduction is an observed difference without a formal significance claim.

The archive ends in 2020, lacks release timestamps and does not state concentration units. It cannot establish whether final readings were available at the forecast cutoff. Missing observations can also select unusually well-monitored periods. The dashboard is appropriate for historical analysis and teaching.

## Conclusion

A simple linear model selected on later validation dates improved on persistence over the evaluated test window. Its small absolute gain and the different order of models across periods make persistence an important benchmark. The winter–monsoon comparison gives strong within-cycle evidence of different means. A causal explanation would need additional evidence.

## Future scope

First, verify units, sensor history and measurement release times. Next, evaluate multiple full years with rolling forecast origins and reserve a new final period for any revised model. Add weather forecasts issued by each origin, compare calibrated prediction intervals and validate each additional city separately.

<!-- page -->

# 09 · References and supporting evidence

## References

[1] R. Rao. Air Quality Data in India. Kaggle. https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india

[2] W. K. Newey and K. D. West (1987). A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix. Econometrica 55(3), 703–708. doi:10.2307/1913610.

[3] Scikit-learn developers. Cross-validation of time series data. https://scikit-learn.org/stable/modules/cross_validation.html#time-series-split

[4] T. Chen and C. Guestrin (2016). XGBoost. KDD, 785–794. doi:10.1145/2939672.2939785.

[5] S. Lundberg et al. (2020). From local explanations to global understanding with explainable AI for trees. Nature Machine Intelligence 2, 56–67. doi:10.1038/s42256-019-0138-9.

## Reproduction guide

The repository README gives the Python 3.11 setup and run order. The final verification report records the commands and results. These files connect the main claims to measured evidence.

| Question | Repository evidence |
| --- | --- |
| Which measurements are missing? | reports/data_dictionary.csv and reports/missing_by_city_year.csv |
| Were the cities compared on identical days? | reports/phase2/matched_2019_daily.csv |
| How sensitive is the seasonal interval? | reports/phase2/hac_sensitivity.csv |
| Which settings were tested? | reports/phase3/cv.csv and reports/phase3/folds.csv |
| How were scores obtained? | reports/phase3/test_predictions.csv and reports/phase3/comparison.csv |
| Which model powers the replay? | models/metadata.json and models/kolkata.joblib |

All figures in this report were generated from the tracked snapshot [1]. The archive’s reporting conditions and the historical cutoff apply throughout.
