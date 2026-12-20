# Part E: Monitoring and responsible AI

## 1. Data drift (input features)
- Reference window: orders before 2026-04-01. Current window: orders from 2026-04-01.
- Population Stability Index (PSI): below 0.1 stable, 0.1 to 0.25 moderate shift, above 0.25 major shift. KS test for numeric features.
- Reference rows: 9005, current rows: 2995

### Scenario A: real later period (no drift expected, the data is stationary)
| feature         | type        |   PSI |   KS_stat |   KS_p_value | status   |
|:----------------|:------------|------:|----------:|-------------:|:---------|
| distance_km     | numeric     | 0.006 |     0.033 |        0.015 | STABLE   |
| prep_time_min   | numeric     | 0.004 |     0.018 |        0.455 | STABLE   |
| order_value_inr | numeric     | 0.003 |     0.018 |        0.480 | STABLE   |
| rider_load      | categorical | 0.004 |   nan     |      nan     | STABLE   |
| items           | categorical | 0.011 |   nan     |      nan     | STABLE   |
| hour            | categorical | 0.003 |   nan     |      nan     | STABLE   |
| promo_used      | categorical | 0.000 |   nan     |      nan     | STABLE   |
| weather         | categorical | 0.001 |   nan     |      nan     | STABLE   |
| payment_mode    | categorical | 0.000 |   nan     |      nan     | STABLE   |
| city            | categorical | 0.002 |   nan     |      nan     | STABLE   |
- Features flagged MAJOR: 0, MODERATE: 0

### Scenario B: simulated drift (longer distances, slower kitchens, bigger orders, more heavy rain and cash orders)
| feature         | type        |   PSI |   KS_stat |   KS_p_value | status   |
|:----------------|:------------|------:|----------:|-------------:|:---------|
| distance_km     | numeric     | 0.314 |     0.253 |        0.000 | MAJOR    |
| prep_time_min   | numeric     | 0.429 |     0.277 |        0.000 | MAJOR    |
| order_value_inr | numeric     | 0.070 |     0.106 |        0.000 | STABLE   |
| rider_load      | categorical | 0.004 |   nan     |      nan     | STABLE   |
| items           | categorical | 0.011 |   nan     |      nan     | STABLE   |
| hour            | categorical | 0.003 |   nan     |      nan     | STABLE   |
| promo_used      | categorical | 0.000 |   nan     |      nan     | STABLE   |
| weather         | categorical | 0.546 |   nan     |      nan     | MAJOR    |
| payment_mode    | categorical | 0.205 |   nan     |      nan     | MODERATE |
| city            | categorical | 0.002 |   nan     |      nan     | STABLE   |
- Features flagged by the monitor: ['distance_km', 'prep_time_min', 'weather', 'payment_mode']
- The monitor stays quiet on the real data and raises alarms on the simulated shift, so it can tell the two apart.

## 2. Concept drift (the relationship between inputs and delivery time changes)
- The saved ETA model is frozen and scored week by week on the held-out Stage 1 test orders (it never saw them in training).
- Baseline MAE from the first 6 weeks: 3.61 min. Alert limit: 1.5 x baseline = 5.42 min, raised after 2 consecutive weeks above it.
- Simulated concept drift from week 13: delivery takes 3 min + 1.5 min per order already on the rider + 0.5 min per km longer than before (for example a rider shortage).
|   week | starts     |   n |   MAE_real |   MAE_simulated |   mean_error_simulated | alert_real   | alert_simulated   |
|-------:|:-----------|----:|-----------:|----------------:|-----------------------:|:-------------|:------------------|
|      0 | 2026-01-01 | 129 |       3.77 |            3.77 |                  -0.02 | ok           | ok                |
|      1 | 2026-01-08 | 130 |       3.43 |            3.43 |                   0.31 | ok           | ok                |
|      2 | 2026-01-15 | 118 |       3.60 |            3.60 |                   0.50 | ok           | ok                |
|      3 | 2026-01-22 | 134 |       3.54 |            3.54 |                  -0.97 | ok           | ok                |
|      4 | 2026-01-29 | 136 |       3.78 |            3.78 |                   0.05 | ok           | ok                |
|      5 | 2026-02-05 | 150 |       3.57 |            3.57 |                  -0.94 | ok           | ok                |
|      6 | 2026-02-12 | 121 |       3.48 |            3.48 |                   0.02 | ok           | ok                |
|      7 | 2026-02-19 | 103 |       3.05 |            3.05 |                   0.10 | ok           | ok                |
|      8 | 2026-02-26 | 126 |       3.44 |            3.44 |                  -0.51 | ok           | ok                |
|      9 | 2026-03-05 | 146 |       3.48 |            3.48 |                   0.27 | ok           | ok                |
|     10 | 2026-03-12 | 139 |       4.21 |            4.21 |                  -0.45 | ok           | ok                |
|     11 | 2026-03-19 | 120 |       3.21 |            3.21 |                  -0.10 | ok           | ok                |
|     12 | 2026-03-26 | 130 |       3.46 |            3.46 |                   0.38 | ok           | ok                |
|     13 | 2026-04-02 | 129 |       3.16 |            8.29 |                  -8.13 | ok           | ALERT             |
|     14 | 2026-04-09 | 139 |       3.38 |            7.95 |                  -7.88 | ok           | ALERT             |
|     15 | 2026-04-16 | 142 |       3.22 |            8.17 |                  -7.81 | ok           | ALERT             |
|     16 | 2026-04-23 | 136 |       3.38 |            7.86 |                  -7.64 | ok           | ALERT             |
|     17 | 2026-04-30 |  16 |       3.14 |            7.27 |                  -7.08 | ok           | ALERT             |
- Weeks above the limit on the real data: 0
- On the simulated data the alert condition (2 consecutive weeks above the limit) is first met in week: 14 (the shift began in week 13)
- mean_error_simulated is prediction minus actual. A negative value means the app promises faster delivery than reality.

### Cancellation rate control chart
- Baseline cancellation rate (first 6 weeks): 0.063. Upper control limit: baseline + 3 standard errors for each week's volume.
- Simulated shift from week 13: 5 percent of orders turn into extra cancellations.
|   week |   n |   rate_real |   rate_simulated |   upper_limit | alert_real   | alert_simulated   |
|-------:|----:|------------:|-----------------:|--------------:|:-------------|:------------------|
|      0 | 719 |       0.067 |            0.067 |         0.091 | ok           | ok                |
|      1 | 704 |       0.058 |            0.058 |         0.091 | ok           | ok                |
|      2 | 718 |       0.056 |            0.056 |         0.091 | ok           | ok                |
|      3 | 729 |       0.071 |            0.071 |         0.090 | ok           | ok                |
|      4 | 747 |       0.071 |            0.071 |         0.090 | ok           | ok                |
|      5 | 721 |       0.057 |            0.057 |         0.091 | ok           | ok                |
|      6 | 646 |       0.070 |            0.070 |         0.092 | ok           | ok                |
|      7 | 645 |       0.062 |            0.062 |         0.092 | ok           | ok                |
|      8 | 670 |       0.081 |            0.081 |         0.092 | ok           | ok                |
|      9 | 751 |       0.056 |            0.056 |         0.090 | ok           | ok                |
|     10 | 702 |       0.064 |            0.064 |         0.091 | ok           | ok                |
|     11 | 659 |       0.052 |            0.052 |         0.092 | ok           | ok                |
|     12 | 686 |       0.064 |            0.064 |         0.091 | ok           | ok                |
|     13 | 690 |       0.090 |            0.136 |         0.091 | ok           | ALERT             |
|     14 | 676 |       0.053 |            0.098 |         0.092 | ok           | ALERT             |
|     15 | 739 |       0.069 |            0.112 |         0.090 | ok           | ALERT             |
|     16 | 700 |       0.067 |            0.116 |         0.091 | ok           | ALERT             |
|     17 |  98 |       0.092 |            0.133 |         0.137 | ok           | ok                |

### Response plan
- Data drift: PSI above 0.25 on two or more important features (distance, preparation time, weather), or any single feature above 0.5, triggers a review.
- Concept drift: weekly MAE above 1.5 x baseline for 2 weeks in a row, or the weekly cancellation rate above its control limit, triggers retraining on the most recent orders.
- A retrained model runs in shadow mode (predicts but does not serve) and is promoted only if it beats the current model on recent data. The previous model file is kept for rollback.
- Labels (the true delivery time and cancellation) arrive after the order, so concept drift can only be measured with a delay. Data drift is checked on every batch because it needs no labels.

## 3. Fairness checks
- The data has no personal attributes (age, gender, religion). The groups available are city, payment mode and weather, so the checks use those. City can act as a proxy for socio-economic differences, and cash payment can correlate with income.
- Cancellation model scored on the stratified test set (2400 orders, 157 cancellations) at its tuned threshold 0.714.

### Cancellation model by city
| group     |       n |   cancellations |   actual_rate |   flag_rate |   recall_TPR |   FPR |   precision |
|:----------|--------:|----------------:|--------------:|------------:|-------------:|------:|------------:|
| Bengaluru | 458.000 |          25.000 |         0.055 |       0.096 |        0.280 | 0.085 |       0.159 |
| Delhi     | 463.000 |          28.000 |         0.060 |       0.054 |        0.321 | 0.037 |       0.360 |
| Hyderabad | 470.000 |          29.000 |         0.062 |       0.091 |        0.379 | 0.073 |       0.256 |
| Mumbai    | 531.000 |          40.000 |         0.075 |       0.105 |        0.500 | 0.073 |       0.357 |
| Pune      | 478.000 |          35.000 |         0.073 |       0.109 |        0.514 | 0.077 |       0.346 |
- Flag-rate ratio (lowest group / highest group): 0.50 (the four-fifths rule of thumb asks for 0.80 or more). Recall gap: 0.234. False-positive-rate gap: 0.049.

### Cancellation model by payment_mode
| group   |        n |   cancellations |   actual_rate |   flag_rate |   recall_TPR |   FPR |   precision |
|:--------|---------:|----------------:|--------------:|------------:|-------------:|------:|------------:|
| card    |  493.000 |          21.000 |         0.043 |       0.053 |        0.190 | 0.047 |       0.154 |
| cod     |  437.000 |          64.000 |         0.146 |       0.256 |        0.609 | 0.196 |       0.348 |
| upi     | 1225.000 |          62.000 |         0.051 |       0.060 |        0.339 | 0.046 |       0.284 |
| wallet  |  245.000 |          10.000 |         0.041 |       0.033 |        0.100 | 0.030 |       0.125 |
- Flag-rate ratio (lowest group / highest group): 0.13 (the four-fifths rule of thumb asks for 0.80 or more). Recall gap: 0.509. False-positive-rate gap: 0.166.
- Cash orders really do cancel more often (see actual_rate), so a higher flag rate for them is partly legitimate. It becomes unfair if it leads to worse treatment, so flags must only trigger a friendly confirmation step.

### Cancellation model by weather
| group      |        n |   cancellations |   actual_rate |   flag_rate |   recall_TPR |   FPR |   precision |
|:-----------|---------:|----------------:|--------------:|------------:|-------------:|------:|------------:|
| clear      | 1686.000 |         103.000 |         0.061 |       0.077 |        0.359 | 0.059 |       0.285 |
| heavy_rain |  195.000 |          31.000 |         0.159 |       0.256 |        0.645 | 0.183 |       0.400 |
| rain       |  482.000 |          21.000 |         0.044 |       0.073 |        0.333 | 0.061 |       0.200 |
| unknown    |   37.000 |           2.000 |         0.054 |       0.135 |        0.500 | 0.114 |       0.200 |
- Flag-rate ratio (lowest group / highest group): 0.28 (the four-fifths rule of thumb asks for 0.80 or more). Recall gap: 0.312. False-positive-rate gap: 0.124.
- Each group has only a few dozen cancellations, so small gaps are within statistical noise. Only large, consistent gaps should drive action.

### ETA model by city
| city      |      n |   MAE |   mean_error |
|:----------|-------:|------:|-------------:|
| Bengaluru | 460.00 |  3.49 |         0.58 |
| Delhi     | 424.00 |  3.26 |        -0.09 |
| Hyderabad | 400.00 |  3.65 |        -0.37 |
| Mumbai    | 517.00 |  3.78 |        -0.24 |
| Pune      | 443.00 |  3.20 |        -0.22 |
- Largest MAE / smallest MAE: 1.18 (a ratio above 1.25 would call for investigation). mean_error is prediction minus actual, so a negative value means the app promises faster than reality.

### ETA model by payment_mode
| payment_mode   |       n |   MAE |   mean_error |
|:---------------|--------:|------:|-------------:|
| card           |  467.00 |  3.51 |         0.02 |
| cod            |  418.00 |  3.21 |        -0.12 |
| upi            | 1147.00 |  3.54 |        -0.00 |
| wallet         |  212.00 |  3.68 |        -0.47 |
- Largest MAE / smallest MAE: 1.15 (a ratio above 1.25 would call for investigation). mean_error is prediction minus actual, so a negative value means the app promises faster than reality.

### ETA model by weather
| weather    |       n |   MAE |   mean_error |
|:-----------|--------:|------:|-------------:|
| clear      | 1541.00 |  3.44 |         0.03 |
| heavy_rain |  185.00 |  3.77 |        -0.52 |
| rain       |  475.00 |  3.46 |        -0.12 |
| unknown    |   43.00 |  4.06 |        -0.80 |
- Largest MAE / smallest MAE: 1.18 (a ratio above 1.25 would call for investigation). mean_error is prediction minus actual, so a negative value means the app promises faster than reality.

## 4. Responsible deployment
- Intended use: estimate delivery times for customers and rank orders for human review of cancellation risk. Not intended for automatic penalties, account blocking, pricing or any decision about a person.
- Human in the loop: a high-risk flag only triggers a confirmation message or a phone check. No order is cancelled and no customer is blocked automatically.
- Transparency: the cancellation output is a ranking score, not a probability. The API says so in every response.
- Privacy: emails, phone numbers and card numbers are removed from support text before processing. The support assistant has no database access. Logs should store request metadata but not personal text.
- Safety of inputs: every API field is validated (types, ranges, allowed values), and out-of-range input is rejected with HTTP 422.
- Governance: re-run the fairness table every quarter and after every retrain, keep the previous model for rollback, and publish the monitoring report.
- Known limits: all data is synthetic, the guardrails are rule based, and the support assistant retrieves text and does not generate answers.