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