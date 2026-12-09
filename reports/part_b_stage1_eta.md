# Part B, Stage 1: Delivery time (ETA) regression

- Rows in cleaned data: 12000
- Cancelled orders removed. Rows used: 11216
- Features: ['distance_km', 'prep_time_min', 'rider_load', 'items', 'order_value_inr', 'hour', 'day_of_week', 'is_weekend', 'is_peak', 'promo_used', 'weather', 'payment_mode', 'city']
- Not used as features: cancelled, refund_issued (not known at order time), ids, raw timestamp
- Train rows: 8972, test rows: 2244 (random split, seed 42)

## Model comparison (lower MAE and RMSE is better, higher R2 is better)
| model             |   cv_MAE_min |   test_MAE_min |   test_RMSE_min |   test_R2 |
|:------------------|-------------:|---------------:|----------------:|----------:|
| Baseline (mean)   |       11.086 |         11.088 |          13.950 |    -0.001 |
| Linear Regression |        3.555 |          3.486 |           4.739 |     0.884 |
| Decision Tree     |        4.721 |          4.613 |           6.029 |     0.813 |
| Random Forest     |        4.080 |          3.976 |           5.280 |     0.857 |

- Best model chosen by cross-validated MAE on the training data: **Linear Regression**

## Random Forest: top 10 most important features
|                         |   importance |
|:------------------------|-------------:|
| num__distance_km        |        0.699 |
| num__prep_time_min      |        0.167 |
| cat__weather_clear      |        0.057 |
| num__is_peak            |        0.026 |
| num__rider_load         |        0.023 |
| cat__weather_heavy_rain |        0.017 |
| num__hour               |        0.003 |
| num__order_value_inr    |        0.002 |
| cat__weather_rain       |        0.001 |
| num__day_of_week        |        0.001 |

## Linear Regression: average error (minutes) by weather
| weather    |   mean |   count |
|:-----------|-------:|--------:|
| clear      |   3.44 | 1541.00 |
| heavy_rain |   3.77 |  185.00 |
| rain       |   3.46 |  475.00 |
| unknown    |   4.06 |   43.00 |

- Saved Linear Regression to models/eta_model.joblib: 0.00 MB (limit is 25 MB)