# AirPulse AI · Academic presentation

[Open the PowerPoint with speaker notes](AirPulse_AI.pptx)

**Jeet Prosad Mandal (241013007113)** presents slides 1–6. **Ashif Anowar (241013007124)** presents slides 7–12.

**12 slides · approximately 10 minutes.** Use navy headings, teal for observed data and orange for predictions. Keep chart units and dates visible. Credit Rohan Rao’s [Kaggle dataset](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india) on the data slide and cite the [report](academic_report.pdf) for references.

## 1. Can we forecast tomorrow’s AQI? · 25 seconds

Introduce AirPulse AI for Advanced Data Science Lab at Techno India University. Open with the challenge of improving on today’s reading in Kolkata.

## 2. What counts as a useful forecast? · 35 seconds

Draw a timeline from day t to t + 1. Introduce persistence as the benchmark. Explain how a daily replay differs from predicting a whole season at once.

## 3. The archive and its gaps · 45 seconds

Show the [coverage heatmap](figures/02_coverage.png). Identify 29,531 city-days, 26 cities and 4,681 missing AQI values. Point to uneven city coverage. The archive ends on 1 July 2020.

## 4. What cleaning changed · 40 seconds

Use the [quality audit](data_quality_before_after.csv). Show 16 original fields becoming 20, with all rows retained. Explain why missing labels and extreme values were preserved. Distinguish an absent date from a missing reading.

## 5. Comparing the same dates · 45 seconds

Use [matched city trends](figures/05_matched.png). All three cities have 365 measured days in 2019. Compare Delhi 232.10, Kolkata 143.91 and Mumbai 107.95. Highlight the Kolkata–Mumbai January contrast.

## 6. How different were the seasons? · 60 seconds

Use the [seasonal boxplots](figures/08_seasons.png) and a callout for residual correlation of 0.825 at lag one. Explain the two-sided equal-means hypothesis, 14-lag Newey–West adjustment and winter excess of 265.09 points (95% interval 226.37–303.80). Mention the single-cycle limitation.

## 7. Building a forecast without future data · 50 seconds

Diagram the 41 inputs and mark the end of day t. Give an example of a missing lag. Show how calendars are separated by city and medians learned only within training folds.

## 8. Model selection before the test · 55 seconds

Use the [split dates](kolkata_splits.csv) and [folds](phase3/folds.csv). Present 477 training, 152 validation and 123 test targets. Explain four expanding folds, tuning within model families and selection by validation MAE. Name the five methods.

## 9. What the test showed · 65 seconds

Display the [comparison table](phase3/comparison.csv). Highlight Linear Regression’s validation win. Compare its test MAE of 10.80 with persistence at 11.35, a 4.81% reduction using unrounded results. Acknowledge XGBoost’s 9.71 test MAE and explain why the team did not switch.

## 10. Where errors occur · 50 seconds

Show [test residuals](figures/13_residuals.png). Explain the −2.93 mean residual and larger early misses. Use the [importance plot](figures/14_importance.png) to discuss the seven-day AQI mean. Avoid causal claims.

## 11. Historical dashboard replay · 75 seconds

Open **AQI Forecast**, choose Kolkata and 29 February 2020. Show 174.31 predicted for 1 March, classified Moderate. Open **Model Performance** to compare with 196 observed. Use the [forecast figure](figures/12_forecast.png) as an offline backup. Show **City Comparison** if time permits.

## 12. What we can conclude · 55 seconds

The selected model improved on persistence over this window. One city, seasonal differences and unverified reporting times limit generalisation. Propose more years, time-stamped weather forecasts and calibrated uncertainty. Invite questions from the audience. Keep the [viva guide](viva_questions.md) ready.
