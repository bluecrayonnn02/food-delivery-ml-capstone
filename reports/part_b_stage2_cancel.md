# Part B, Stage 2: Cancellation risk classification

- Rows: 12000. Cancelled orders: 784 (6.53%). Never-cancel accuracy would be 93.47%, so accuracy is not used.
- Not used as features: refund_issued and delivery_time_min (only known after the outcome), ids, raw timestamp
- Stratified split: train 9600, test 2400. Test cancellation rate: 6.54%
- Imbalance handling: class weights, stratified splits, PR-AUC as the main score, tuned decision threshold

## Model comparison. A random guess scores PR-AUC = 0.065 and ROC-AUC = 0.5
| model               |   cv_PR_AUC |   test_PR_AUC |   test_ROC_AUC |   threshold |   precision |   recall |    F1 |
|:--------------------|------------:|--------------:|---------------:|------------:|------------:|---------:|------:|
| Logistic Regression |       0.243 |         0.319 |          0.786 |       0.696 |       0.268 |    0.497 | 0.348 |
| Random Forest       |       0.245 |         0.314 |          0.785 |       0.523 |       0.239 |    0.522 | 0.328 |
| Gradient Boosting   |       0.247 |         0.309 |          0.771 |       0.714 |       0.295 |    0.414 | 0.345 |

- Best model chosen by cross-validated PR-AUC on the training data: **Gradient Boosting**

## Confusion matrix on the test set (Gradient Boosting, threshold 0.714)
|                   |   predicted: kept |   predicted: cancelled |
|:------------------|------------------:|-----------------------:|
| actual: kept      |              2088 |                    155 |
| actual: cancelled |                92 |                     65 |

## Permutation importance (drop in PR-AUC when a feature is shuffled)
|                 |   importance |
|:----------------|-------------:|
| rider_load      |       0.1007 |
| distance_km     |       0.0878 |
| order_value_inr |       0.0777 |
| payment_mode    |       0.0736 |
| weather         |       0.0433 |
| promo_used      |       0.0220 |
| items           |       0.0077 |
| prep_time_min   |       0.0074 |

- Saved Gradient Boosting to models/cancel_model.joblib: 0.11 MB (limit is 25 MB)