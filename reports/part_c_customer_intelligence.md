# Part C: Customer intelligence

## 1. Customer segmentation (K-means on standardised behaviour features)
|   k |   inertia |   silhouette |
|----:|----------:|-------------:|
|   2 |  3587.043 |        0.532 |
|   3 |   900.643 |        0.706 |
|   4 |   811.791 |        0.464 |
|   5 |   741.751 |        0.300 |
|   6 |   702.149 |        0.289 |
|   7 |   667.213 |        0.283 |
|   8 |   633.072 |        0.182 |
- Best k by silhouette score: 3

Segment profiles (mean of each feature):
|   cluster | segment                          |   monthly_orders |   avg_order_value_inr |   promo_share |   late_night_share |   customers |   share |
|----------:|:---------------------------------|-----------------:|----------------------:|--------------:|-------------------:|------------:|--------:|
|         0 | Late-night high spenders         |             5.08 |                647.27 |          0.15 |               0.40 |         338 |    0.19 |
|         1 | Casual low-frequency (cluster 1) |             3.06 |                280.62 |          0.10 |               0.05 |         842 |    0.47 |
|         2 | Frequent promo-driven            |             9.01 |                421.31 |          0.45 |               0.10 |         620 |    0.34 |

## 2. Principal component analysis
|     |   explained_variance |   cumulative |
|:----|---------------------:|-------------:|
| PC1 |                0.534 |        0.534 |
| PC2 |                0.405 |        0.939 |
| PC3 |                0.034 |        0.972 |
| PC4 |                0.028 |        1.000 |

Loadings of the first two components:
|                     |   PC1 |    PC2 |
|:--------------------|------:|-------:|
| monthly_orders      | 0.551 | -0.417 |
| avg_order_value_inr | 0.551 |  0.427 |
| promo_share         | 0.482 | -0.520 |
| late_night_share    | 0.402 |  0.611 |
- K-means on only the first 2 components agrees with the 4-feature clustering (adjusted Rand index 1.000), so 2 dimensions keep the structure.

## 3. Anomaly detection on orders (Isolation Forest)
- Orders: 12000. Injected anomalies (used only to evaluate, never for training): 120
- Isolation Forest flagged 120 orders (contamination 1 percent). Correctly found: 114
- Precision 0.950, recall 0.950
- Simple rule 'items >= 25' flags 120 orders, precision 1.000, recall 1.000
- The anomalies are huge baskets with huge values, so both methods find them. In real data the rule would be hard to write and the model would matter more.

## 4a. Item-based collaborative filtering (ratings panel)
- Matrix: 3000 users x 80 restaurants, 19694 ratings, sparsity 0.918
- Leave-one-out test: hide one liked restaurant (rating 4 or more) per user, recommend 10, check whether it appears. Users tested: 2584
|               |   hit_rate_at_10 |
|:--------------|-----------------:|
| Item-based CF |            0.334 |
| Most popular  |            0.159 |
| Random        |            0.135 |

## 4b. Content-based recommender (restaurant attributes)
- Features: cuisine (one-hot, weight 2), rating, preparation time, price tier (weight 0.5). Covers all 240 restaurants, including ones with no ratings (cold start).
- Share of the 5 nearest neighbours with the same cuisine: 1.000 (random would be about 0.167)
- Example: restaurants most similar to restaurant 1 (Desserts, rating 3.9):
|   restaurant_id | cuisine   |   rating |   price_tier |
|----------------:|:----------|---------:|-------------:|
|              65 | Desserts  |      3.9 |            2 |
|             156 | Desserts  |      4.2 |            2 |
|              78 | Desserts  |      4.1 |            2 |
|             149 | Desserts  |      3.4 |            2 |
|             161 | Desserts  |      4.3 |            2 |