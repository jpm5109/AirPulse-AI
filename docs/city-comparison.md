# How City Comparison handles missing AQI

AirPulse compares cities on dates when every selected city
has an AQI reading.

Adding a city with missing readings can change the averages
for the other cities because fewer dates qualify.

Check the shared day count above the chart.

## Example for 2019

Kolkata, Delhi and Mumbai reported AQI on all 365 days.

| City | Mean AQI | Median AQI |
| --- | ---: | ---: |
| Kolkata | 143.91 | 97 |
| Delhi | 232.10 | 209 |
| Mumbai | 107.95 | 93 |

Kolkata and Mumbai differed by only 4 points in median AQI,
but their means differed by about 36 points.

High readings have more influence on the mean.

## Data references

- [Daily readings](../reports/phase2/matched_2019_daily.csv)
- [Summary statistics](../reports/phase2/matched_2019_summary.csv)
