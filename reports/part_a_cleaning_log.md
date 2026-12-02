# Part A: Orders cleaning log

- Raw rows: 12400
- Exact duplicate rows removed: 400. Rows now: 12000. Unique order_id: 12000
- Dates written as dd/mm/yyyy converted: 2400. Unparseable dates left: 0
- City values after cleaning: ['Bengaluru', 'Delhi', 'Hyderabad', 'Mumbai', 'Pune']
- Order values stored as text converted to numbers: 1200
- Missing weather filled with 'unknown': 240
- Impossible values set to missing: items equal to 0 = 25, negative distance = 15

## Missing values before filling
|                 |   missing |
|:----------------|----------:|
| items           |        25 |
| distance_km     |       495 |
| prep_time_min   |       360 |
| rider_load      |       360 |
| order_value_inr |         0 |

- items: filled with median = 4
- distance_km: filled with median = 3.55
- prep_time_min: filled with median = 18.2
- rider_load: filled with median = 2
- Orders with 25 or more items kept on purpose (anomaly detection, Part C): 120

## Statistical summary of numeric columns
|                   |   count |      mean |     std |      min |       25% |       50% |       75% |      max |
|:------------------|--------:|----------:|--------:|---------:|----------:|----------:|----------:|---------:|
| order_id          |   12000 | 106000    | 3464.25 | 100001   | 103001    | 106000    | 109000    | 112000   |
| customer_id       |   12000 |    899.27 |  516.71 |      1   |    454    |    903    |   1344    |   1800   |
| restaurant_id     |   12000 |    119.8  |   69.52 |      1   |     60    |    120    |    180    |    240   |
| items             |   12000 |      3.79 |    3.3  |      1   |      2    |      4    |      5    |     39   |
| order_value_inr   |   12000 |   1018.38 | 2717.09 |     60   |    405.75 |    710    |   1064    |  39937   |
| distance_km       |   12000 |      4.15 |    2.72 |      0.4 |      2.19 |      3.55 |      5.45 |     18   |
| prep_time_min     |   12000 |     18.21 |    5.94 |      4   |     14.1  |     18.2  |     22.1  |     40.4 |
| rider_load        |   12000 |      1.99 |    1.4  |      0   |      1    |      2    |      3    |      9   |
| promo_used        |   12000 |      0.3  |    0.46 |      0   |      0    |      0    |      1    |      1   |
| delivery_time_min |   12000 |     53.87 |   14.59 |     15.2 |     43.7  |     52    |     62.3  |    146   |
| cancelled         |   12000 |      0.07 |    0.25 |      0   |      0    |      0    |      0    |      1   |
| refund_issued     |   12000 |      0.08 |    0.26 |      0   |      0    |      0    |      0    |      1   |

## Counts for city
| city      |   count |
|:----------|--------:|
| Mumbai    |    2652 |
| Pune      |    2443 |
| Bengaluru |    2416 |
| Delhi     |    2319 |
| Hyderabad |    2170 |

## Counts for weather
| weather    |   count |
|:-----------|--------:|
| clear      |    8266 |
| rain       |    2554 |
| heavy_rain |     940 |
| unknown    |     240 |

## Counts for payment_mode
| payment_mode   |   count |
|:---------------|--------:|
| upi            |    6144 |
| card           |    2413 |
| cod            |    2310 |
| wallet         |    1133 |

- Cancellation rate: 0.0653
- Order dates range from 2026-01-01 11:03:00 to 2026-04-30 23:04:00
- Final rows: 12000