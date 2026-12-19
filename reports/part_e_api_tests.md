# Part E: API tests

Endpoints: GET /health, POST /predict/eta, POST /predict/cancellation, POST /recommend, POST /support/ask, POST /support/triage.
Inputs are validated with pydantic, so bad values return HTTP 422.

Tests passed: 12 of 12

| test                                    |   expected_status |   got_status | passed   | response                                                                                             |
|:----------------------------------------|------------------:|-------------:|:---------|:-----------------------------------------------------------------------------------------------------|
| GET /health                             |               200 |          200 | yes      | {'status': 'ok', 'models': ['eta', 'cancellation', 'recommender', 'support_rag', 'ticket_triage']}   |
| POST /predict/eta                       |               200 |          200 | yes      | {'eta_minutes': 64.7, 'model': 'linear_regression'}                                                  |
| ETA rejects a negative distance         |               422 |          422 | yes      | {'detail': [{'type': 'greater_than', 'loc': ['body', 'distance_km'], 'msg': 'Input should be greater |
| POST /predict/cancellation              |               200 |          200 | yes      | {'cancel_score': 0.4228, 'threshold': 0.714, 'high_risk': False, 'model': 'Gradient Boosting', 'note |
| Cancellation rejects unknown weather    |               422 |          422 | yes      | {'detail': [{'type': 'literal_error', 'loc': ['body', 'weather'], 'msg': "Input should be 'clear', ' |
| POST /recommend (content)               |               200 |          200 | yes      | {'method': 'content', 'recommendations': [{'restaurant_id': 65, 'score': 0.9998, 'cuisine': 'Dessert |
| POST /recommend (item)                  |               200 |          200 | yes      | {'method': 'item', 'recommendations': [{'restaurant_id': 16, 'score': 0.0914, 'cuisine': 'South Indi |
| Recommend (item) rejects id 150         |               422 |          422 | yes      | {'detail': "restaurant ids for method 'item' must be between 1 and 80"}                              |
| POST /support/ask (policy question)     |               200 |          200 | yes      | {'answer': 'When money is debited but the order is not placed, the amount is automatically reversed  |
| Support blocks SQL injection            |               200 |          200 | yes      | {'answer': "I can't process that request. I only answer questions about orders, refunds and policies |
| Support escalates out-of-scope question |               200 |          200 | yes      | {'answer': 'I could not find this in the help centre, so I have passed your question to a human agen |
| POST /support/triage                    |               200 |          200 | yes      | {'category': 'payment_failure', 'confidence': 0.7662261033365785, 'queue': 'Payments and Refunds', ' |