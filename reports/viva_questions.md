# AirPulse AI · Viva questions and answers

Use the answers as explanations in your own words. Keep [the model results](phase3/comparison.csv), [the test predictions](phase3/test_predictions.csv) and [the seasonal test](phase2/winter_monsoon_test.csv) available during the demonstration.

## Data and quality

### 1. What question does AirPulse answer?

Can readings through the end of today predict tomorrow’s AQI in Kolkata more accurately than simply repeating today’s AQI? We also describe historical pollution across Indian cities.

### 2. What does one row represent?

One reporting city on one calendar date. Rohan Rao’s Kaggle city_day.csv has 29,531 rows across 26 cities, spanning 1 January 2015 to 1 July 2020.

### 3. Why choose Kolkata?

Kolkata is the project’s designated forecasting city. Its 814 records contain 754 observed AQI values, enough for a chronological demonstration. Other cities need their own validation.

### 4. How did you verify the input?

We checked the SHA-256 digest, required fields, city-date keys and date parsing. We compared every original field after saving and reloading the cleaned CSV.

### 5. Why did the cleaned table gain four columns without losing rows?

The source had no duplicate keys or structurally invalid readings. We added year, month, weekday and season. We retained incomplete records for analysis.

### 6. What happens if two records disagree for the same city and date?

The cleaner collapses exact repeats. It stops on conflicting readings so a reviewer can check provenance rather than averaging incompatible measurements.

### 7. Is a missing date the same as a missing AQI?

No. A city can have a row for a date and no AQI reading. Kolkata had 60 such rows, all in 2018, despite having no internal date gaps.

### 8. Why keep an AQI of 2,049?

That Ahmedabad reading is suspicious. The snapshot cannot tell us whether it is a calculation issue, a measurement issue or an extreme episode. We flag it and preserve the source. It does not enter Kolkata training.

### 9. Why avoid filling missing target values?

A filled target would score a prediction against another estimate. We evaluate only when tomorrow’s actual AQI is recorded.

### 10. Why use matched city dates?

Different months have different pollution patterns. All 365 days in 2019 have AQI in Delhi, Kolkata and Mumbai. Their means on those dates were 232.10, 143.91 and 107.95 respectively.

## Analysis and inference

### 11. Why show the median as well as the mean?

The pooled mean was 166.46 and the median was 118. Large readings pull the mean upward, while the median locates the middle observation.

### 12. What is the difference between Pearson and Spearman correlation?

Pearson describes linear association. Spearman uses ranks to describe monotone association. PM2.5 and Kolkata AQI gave 0.974 and 0.934 respectively on 479 jointly observed pre-validation dates.

### 13. Why does a high correlation with AQI fail to prove causation?

Pollutants may enter the index calculation, and weather can affect several series together. Same-day correlation also cannot establish tomorrow’s forecast accuracy.

### 14. What were the statistical hypotheses?

The null states that expected winter and monsoon daily AQI are equal under the seasonal model. The two-sided alternative allows either season to have the higher mean. We used a 5% significance level.

### 15. Why analyse October 2018 through September 2019?

It is a complete pre-validation cycle of 365 consecutive AQI observations. Earlier missing readings would distort daily lag calculations if we simply discarded the gaps.

### 16. Why use Newey–West standard errors?

Residual lag-one autocorrelation was 0.825. Nearby days contain overlapping information. Newey–West adjusts uncertainty for unequal variance and short-range serial dependence.

### 17. Why choose 14 lags?

Fourteen days cover two weekly cycles. We also checked seven and 28 days. Both alternative confidence intervals stayed above zero. This sensitivity check cannot replace additional years.

### 18. How large was the seasonal effect?

Winter averaged 323.58 and monsoon averaged 58.49. The estimated difference was 265.09 points, with an approximate 95% interval of 226.37 to 303.80.

### 19. What does the small p-value mean?

The Wald statistic was 13.419. Under equal means and the model’s large-sample assumptions, an absolute statistic at least this large would be extremely unlikely (p ≈ 4.69 × 10⁻⁴¹). This is not the probability that the null is true.

## Forecasting and validation

### 20. What exactly is the forecast horizon?

One calendar day. With readings through 29 February 2020, the target is the observed AQI on 1 March 2020.

### 21. What are the 41 predictors?

Six current readings, 18 lagged readings, 12 rolling statistics, month, weekday and three season indicators. Winter is the reference category.

### 22. How do you prevent incorrect lags across a gap?

Reindex each city to daily frequency before shifting. If yesterday is absent, the one-day lag stays missing. An older reading cannot slide into yesterday’s slot.

### 23. Do rolling features include the forecast day?

They include the origin t, ending after its measurements are available. A seven-day window spans t − 6 through t and never includes the target date t + 1.

### 24. What prevents leakage during imputation?

The median imputer sits inside the fitted pipeline. Each cross-validation fold estimates its own medians from the earlier training portion. The final pipeline uses training medians only.

### 25. Why split by target date?

A forecast made on 30 September 2019 predicts 1 October. That outcome belongs to validation. Splitting by the earlier origin could place it in training.

### 26. Why are there 752 examples rather than 754?

An eligible example needs measured AQI on consecutive dates. The 754 observations form two consecutive runs. Each run loses one pair at its boundary.

### 27. How did you tune the models?

We used four expanding splits within 477 training pairs. Each checked 60 later targets. Mean fold MAE selected the settings for each family. We then compared the fitted families on 152 validation targets.

### 28. How do Random Forest and boosting differ?

Random Forest averages predictions from many independently randomised trees. Gradient boosting adds trees sequentially to improve earlier estimates. XGBoost implements regularised boosting with efficient tree construction.

### 29. Why include persistence?

Repeating today’s observed AQI is an inexpensive and credible baseline for a highly persistent series. A high R² alone would not show that additional modelling helped.

### 30. What is the difference between MAE, RMSE and R²?

MAE is the average absolute miss in AQI points. RMSE weights large misses more heavily. R² compares squared errors against a constant equal to the evaluation mean. It is not a classification accuracy percentage.

### 31. Why select Linear Regression when XGBoost had lower test error?

Linear Regression won validation at 26.86 MAE. XGBoost scored 9.71 on test compared with 10.80 for Linear Regression. Selecting again after opening test results would bias the performance assessment.

### 32. How did you obtain the 4.81% gain?

Divide the reduction in MAE by persistence MAE and multiply by 100. Using 11.3495935 and 10.8042431 gives about 4.805%. Use unrounded scores for this calculation.

### 33. Is using the previous test day’s AQI leakage?

The daily replay assumes that reading is available by the next origin. The model weights stay fixed. A simultaneous forecast of the entire test horizon could not use those readings.

### 34. What does a negative mean residual imply?

We subtract prediction from observation. The test mean residual of −2.93 means the model overpredicted by 2.93 points on average. Opposite errors cancel, so MAE is also needed.

### 35. What did feature importance and SHAP tell you?

Shuffling the seven-day AQI mean increased validation MAE by 14.62 points for Linear Regression. SHAP decomposes individual predictions around a reference. Related predictors can share importance, so these measures do not identify causes.

## Demonstration and review

### 36. What does the saved model contain?

The trusted Joblib bundle stores the fitted imputer and regressor, the ordered feature list, supported city, horizon and training metadata. The dashboard checks the schema before predicting.

### 37. How do you know the dashboard replays the same forecasts?

The release test truncates history before each of the 123 test targets and compares the prediction with the saved result. Streamlit tests also exercise missing inputs and historical date selection.

### 38. What happens when the model file is absent?

The forecast page reports the missing artifact and rebuild command. Other pages can use their own data. The application never manufactures a fallback forecast.

### 39. Why is this a historical demonstration?

The archive ends in July 2020 and lacks reading release timestamps. The project has no live data feed and has not established present-day performance.

### 40. What would you improve first?

Verify timestamp availability and units. Then collect more years, repeat evaluation across seasons, reserve fresh test dates and evaluate prediction intervals before expanding to other cities.
