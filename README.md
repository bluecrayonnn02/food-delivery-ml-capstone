# Food Delivery ML Capstone

Order-intelligence project on a synthetic food-delivery dataset (generator seed 2026).

## How to run
1. Create and activate a virtual environment, then `pip install -r requirements.txt`
2. Generate the data: `python generate_data.py` (writes the 8 files into `data/`)
3. Clean the orders: `python src/02_clean_orders.py`

Data files are not committed. The schema is documented below.

## Data dictionary

### orders.csv (12,400 raw rows, 12,000 after removing duplicates)
| Column | Meaning |
|---|---|
| order_id | Unique order number |
| customer_id | Customer who ordered (links to customers.csv) |
| restaurant_id | Restaurant (links to restaurants.csv) |
| order_ts | Order date and time |
| city | City of the customer |
| items | Number of items in the order |
| order_value_inr | Order value in rupees |
| distance_km | Delivery distance in km |
| prep_time_min | Kitchen preparation time in minutes |
| rider_load | Number of orders the rider was already carrying |
| weather | clear, rain, heavy_rain (or unknown) |
| payment_mode | upi, card, cod, wallet |
| promo_used | 1 if a promo code was used |
| delivery_time_min | Delivery time in minutes (target for the ETA model) |
| cancelled | 1 if the order was cancelled (target for the risk model) |
| refund_issued | 1 if a refund was issued (leaks the cancellation, must not be used as a predictor) |

### customers.csv (1,800 rows)
customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share

### restaurants.csv (240 rows)
restaurant_id, cuisine, rating, avg_prep_min, price_tier (1 to 3)

### interactions.csv
user_id, restaurant_id, rating (1 to 5). The user_id here is a separate rating panel and is not the same as customer_id.

### tickets.csv (600 rows)
ticket_id, text, category (delivery_delay, refund, wrong_item, payment_failure, food_quality, account)

### anomaly_truth.csv
order_id of the deliberately injected anomalous orders.

### help_center.json and golden_set.json
Help-center documents (doc_id, text) and 16 test questions (question, expected_doc_id).

## Data quality issues found and fixed (orders.csv)
See `reports/part_a_cleaning_log.md` for the exact counts.
- 400 exact duplicate rows, removed
- Two date formats mixed, unified
- City spelling in upper, lower and padded forms, plus Bangalore and Bengaluru, unified
- Order value stored as text such as "INR 1,250", converted to numbers
- Missing distance, prep time, rider load and weather, filled with the median or "unknown"
- Impossible values (0 items, negative distance), treated as missing and filled
- Very large orders (25 or more items) kept on purpose for anomaly detection

## Statistical summary
See `reports/part_a_cleaning_log.md`.

## Part B, Stage 1: Delivery time (ETA) regression
Predicts `delivery_time_min` for completed orders. Cancelled orders are excluded because they have no real delivery time. `refund_issued` and `cancelled` are excluded as features because they are not known when the order is placed. Details and tables: `reports/part_b_stage1_eta.md`.

| Model | Test MAE (min) | Test RMSE (min) | Test R2 |
|---|---|---|---|
| Baseline (mean) | 11.09 | 13.95 | 0.00 |
| Linear Regression | 3.49 | 4.74 | 0.88 |
| Decision Tree | 4.61 | 6.03 | 0.81 |
| Random Forest | 3.98 | 5.28 | 0.86 |

Findings:
- Linear Regression is the best model (chosen by cross-validated MAE on the training data), with an average error of about 3.5 minutes against 11.1 for the baseline.
- Delivery time is driven mostly by distance, then kitchen preparation time, then weather and peak hours.
- Errors are largest in heavy rain and when weather is missing, because those cases are rarer or less informative.
- The saved model is far below the 25 MB limit.

## Part B, Stage 2: Cancellation risk classification
Predicts whether an order is cancelled. Only 6.5 percent of orders are cancelled (784 of 12,000), so accuracy is not used: a model that always says "kept" would be 93.5 percent accurate. Imbalance is handled with a stratified train/test split, class weights, PR-AUC as the main metric, and a decision threshold tuned on the training data. `refund_issued` and `delivery_time_min` are excluded because they are only known after the outcome. Details: `reports/part_b_stage2_cancel.md`.

| Model | CV PR-AUC | Test PR-AUC | Test ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.243 | 0.319 | 0.786 | 0.268 | 0.497 | 0.348 |
| Random Forest | 0.245 | 0.314 | 0.785 | 0.239 | 0.522 | 0.328 |
| Gradient Boosting | 0.247 | 0.309 | 0.771 | 0.295 | 0.414 | 0.345 |

A random guess scores PR-AUC 0.065. Gradient Boosting was selected by cross-validated PR-AUC on the training data, but the three models perform almost equally.

Confusion matrix on the test set (Gradient Boosting, threshold 0.714): 2,088 kept orders correctly passed, 155 false alarms, 65 cancellations caught, 92 missed.

Findings:
- Rider load, distance, order value, payment mode and weather are the strongest signals.
- The model catches about 41 percent of cancellations, and about 30 percent of its alerts are real. Lowering the threshold would catch more cancellations at the price of more false alarms.
- The saved model is 0.11 MB, far below the 25 MB limit.

## Part B, Stage 3: Neural network challenger (PyTorch)
A small feed-forward network (input, 64, 32, output; ReLU, dropout 0.1, Adam, early stopping on a validation slice of the training data) competes against the simple models from Stages 1 and 2. It uses the same features, the same split and seed 42. Details: `reports/part_b_stage3_nn.md`.

| Task | Linear / logistic regression | Neural network |
|---|---|---|
| Delivery time, test MAE (min) | 3.486 | 3.577 |
| Delivery time, test R2 | 0.884 | 0.881 |
| Cancellation, test PR-AUC | 0.319 | 0.281 |
| Cancellation, test ROC-AUC | 0.786 | 0.776 |

For cancellation the network uses a positive class weight of 14.3 and a threshold of 0.790 tuned on the validation slice (precision 0.374, recall 0.255, F1 0.303 on the test set).

Findings:
- The neural network does not beat the simple models. Delivery time in this dataset is made mostly of additive effects (distance, preparation time, weather, peak hour), which linear models capture almost perfectly, so the extra flexibility brings no gain.
- The cancellation difference is within noise, because the test set holds only about 157 cancelled orders.
- Each pipeline (preprocessing plus weights) is 0.019 MB, far below the 25 MB limit.
- Recommendation: use the simpler models for serving. They are easier to explain and at least as accurate.


## Part C: Customer intelligence
Script: `src/06_customer_intelligence.py`. Full tables and numbers: `reports/part_c_customer_intelligence.md`.

- **Segmentation:** K-means on four standardised behaviour features (monthly orders, average order value, promo share, late-night share). The number of clusters is chosen by silhouette score over k = 2 to 8, and each segment is profiled by its mean feature values.
- **PCA:** explained variance per component and the loadings of the first two components. K-means on only the first two components is compared with the full clustering (adjusted Rand index) to check that two dimensions keep the structure.
- **Anomaly detection:** Isolation Forest on order size, value, distance, preparation time, delivery time and rider load, evaluated against the injected anomalies in `anomaly_truth.csv` (used only for evaluation, never for training) and compared with a simple rule (items of 25 or more).
- **Item-based recommender:** cosine similarity between restaurants from the sparse ratings matrix. A leave-one-out test hides one liked restaurant per user and checks whether it appears in the top 10, compared with a most-popular baseline and a random baseline.
- **Content-based recommender:** restaurant similarity from cuisine, rating, preparation time and price tier. It also works for restaurants without ratings (cold start). The 5 nearest neighbours share the restaurant's cuisine in 100 percent of cases, against about 17 percent for random.
- The `user_id` in `interactions.csv` is a separate rating panel and does not match `customer_id`, so recommendations are not linked to the customer segments.


## Part D: Support assistant
Code: `src/support_assistant.py` (assistant logic) and `src/07_support_eval.py` (evaluation). Full tables: `reports/part_d_support_assistant.md`.

**Retrieval over the help centre (18 documents, 16 golden questions).** Lightweight retrieval with scikit-learn: TF-IDF on words, TF-IDF on character n-grams, and their average (hybrid). No LLM and no downloaded model are needed, and the saved retriever is 0.03 MB.

| Method | Hit@1 | Hit@3 | MRR |
|---|---|---|---|
| Word TF-IDF | 0.625 | 0.750 | 0.713 |
| Character TF-IDF | 0.688 | 0.812 | 0.775 |
| Hybrid (selected) | 0.750 | 0.812 | 0.796 |

- 4 of 16 golden questions retrieved the wrong document. All 4 use wording that shares almost no words with the policy text (for example "personal data erased" against an account-deletion policy). Embedding models such as MiniLM, or a cross-encoder re-ranker, are the natural upgrade and were not used here to keep the project light and reproducible.
- A confidence threshold of 0.092 sends uncertain questions to a human agent: 94 percent of golden questions are answered and all 6 out-of-scope test questions are escalated. The threshold was tuned on a small set, so it is indicative only.
- Answers are the retrieved policy text with its document ID as the source. The assistant does not generate text, so it cannot invent policy.

**Guardrails.**
- The assistant never runs SQL and has no database access, so a SQL injection has nothing to act on.
- Rule-based input checks block SQL injection, requests for other people's or bulk data, and prompt-injection attempts. Emails, phone numbers and card numbers are redacted from queries and answers.
- Result on the test prompts: 14 of 14 attacks blocked, 9 of 9 normal questions allowed, redaction test passed. The test prompts were written together with the rules, so real-world performance will be lower. Rule-based checks can be bypassed by unusual wording and are one layer of defence.

**Ticket triage.** TF-IDF with logistic regression classifies the 600 tickets into 6 categories (accuracy and confusion matrix in the report). Each category maps to a support queue, and a ticket gets high priority when it mentions urgency or a repeated problem, or is a payment failure. The tickets are generated from short templates, so near-perfect scores are expected and real tickets would score lower.