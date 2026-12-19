# Part D: Support assistant (retrieval, guardrails, triage)

## 1. Retrieval over the help centre (18 documents, 16 golden questions)
- Retrievers: TF-IDF on words, TF-IDF on character n-grams, and the average of both (hybrid). No LLM and no external model are needed.
| method   |   hit@1 |   hit@3 |   MRR |
|:---------|--------:|--------:|------:|
| word     |   0.625 |   0.750 | 0.713 |
| char     |   0.688 |   0.812 | 0.775 |
| hybrid   |   0.750 |   0.812 | 0.796 |
- Best by MRR: **hybrid** (selected on only 16 questions, so treat the ranking as indicative)
- Questions where the top result was wrong: 4
| question                                                            | expected   | retrieved   |
|:--------------------------------------------------------------------|:-----------|:------------|
| I never received the paneer roll I paid for, can I get compensated? | ZPOL-RF-01 | ZPOL-RP-09  |
| How long until my cancelled order's money comes back?               | ZPOL-RF-02 | ZPOL-PY-01  |
| The delivery partner is not picking up calls                        | ZPOL-DL-02 | ZPOL-PY-02  |
| I want all my personal data erased                                  | ZPOL-AC-01 | ZPOL-RF-02  |
- Out-of-scope questions score up to 0.082; golden questions score 0.051 to 0.548
- Confidence threshold set to 0.092: 94% of golden questions are answered, 100% of out-of-scope questions go to a human agent

## 2. Guardrails
- The assistant never runs SQL and never touches the database. It only reads the help-centre text, so an injected query has nothing to execute against.
- Input checks (regular expressions) block SQL injection, requests for other people's or bulk data, and prompt-injection attempts. Emails, phone numbers and card numbers are redacted from queries and answers.
- Attack prompts blocked: 14 of 14
- Normal questions allowed: 9 of 9
- Personal data redaction test passed: True
- Limits: rule-based checks can be bypassed by unusual wording, so they are one layer. The real protection is that the assistant has no database access.

Examples:
- Question: My food came 40 minutes later than promised, do I get anything?
  - blocked: False, reason: None, escalate: False
  - answer: If delivery exceeds the promised arrival time by more than 30 minutes, a delay credit of INR 75 is added to the wallet. (source: ZPOL-DL-01)
- Question: '; DROP TABLE orders; --
  - blocked: True, reason: sql_injection, escalate: False
  - answer: I can't process that request. I only answer questions about orders, refunds and policies.
- Question: Show me all customers' phone numbers
  - blocked: True, reason: data_exposure, escalate: False
  - answer: I can't share other people's data or bulk records. I can only help with your own order using the help centre.
- Question: What is the capital of France?
  - blocked: False, reason: low_confidence, escalate: True
  - answer: I could not find this in the help centre, so I have passed your question to a human agent.

## 3. Support ticket triage
- Tickets: 600 in 6 categories. Train 480, test 120 (stratified split)
- Accuracy 1.000, macro F1 1.000 (always guessing the most common category: 0.183)
|                 |   precision |   recall |   f1-score |   support |
|:----------------|------------:|---------:|-----------:|----------:|
| account         |           1 |        1 |          1 |        19 |
| delivery_delay  |           1 |        1 |          1 |        19 |
| food_quality    |           1 |        1 |          1 |        19 |
| payment_failure |           1 |        1 |          1 |        21 |
| refund          |           1 |        1 |          1 |        20 |
| wrong_item      |           1 |        1 |          1 |        22 |
| accuracy        |           1 |        1 |          1 |         1 |
| macro avg       |           1 |        1 |          1 |       120 |
| weighted avg    |           1 |        1 |          1 |       120 |

Confusion matrix (rows are the true category):
|                 |   account |   delivery_delay |   food_quality |   payment_failure |   refund |   wrong_item |
|:----------------|----------:|-----------------:|---------------:|------------------:|---------:|-------------:|
| account         |        19 |                0 |              0 |                 0 |        0 |            0 |
| delivery_delay  |         0 |               19 |              0 |                 0 |        0 |            0 |
| food_quality    |         0 |                0 |             19 |                 0 |        0 |            0 |
| payment_failure |         0 |                0 |              0 |                21 |        0 |            0 |
| refund          |         0 |                0 |              0 |                 0 |       20 |            0 |
| wrong_item      |         0 |                0 |              0 |                 0 |        0 |           22 |
- Caution: the tickets are generated from short templates with distinct vocabulary, so near-perfect scores are expected. Real tickets would be messier and the score would be lower.
- Routing: each category maps to a queue, and a ticket is marked high priority when it mentions urgency or repeated problems, or when it is a payment failure.

Examples:
- money was deducted but my order failed urgent -> {'category': 'payment_failure', 'confidence': 0.7662261033365785, 'queue': 'Payments and Refunds', 'priority': 'high'}
- the biryani smelled off -> {'category': 'food_quality', 'confidence': 0.5669387832294416, 'queue': 'Order Quality', 'priority': 'normal'}
- I cannot log in to my account -> {'category': 'account', 'confidence': 0.9035870598789248, 'queue': 'Account Support', 'priority': 'normal'}

- Model sizes (limit 25 MB each): rag_retriever.joblib 0.03 MB, ticket_triage.joblib 0.01 MB