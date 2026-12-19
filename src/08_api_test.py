import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import api  # noqa: E402

client = TestClient(api.app)
order = {"distance_km": 5.2, "prep_time_min": 18, "rider_load": 2, "items": 3,
         "order_value_inr": 650, "hour": 20, "day_of_week": 4, "promo_used": 0,
         "weather": "rain", "payment_mode": "cod", "city": "Mumbai"}

tests = [
    ("GET /health", "get", "/health", None, 200, lambda r: r["status"] == "ok"),
    ("POST /predict/eta", "post", "/predict/eta", order, 200, lambda r: 5 <= r["eta_minutes"] <= 120),
    ("ETA rejects a negative distance", "post", "/predict/eta", dict(order, distance_km=-3), 422, None),
    ("POST /predict/cancellation", "post", "/predict/cancellation", order, 200,
     lambda r: 0 <= r["cancel_score"] <= 1 and isinstance(r["high_risk"], bool)),
    ("Cancellation rejects unknown weather", "post", "/predict/cancellation", dict(order, weather="snow"), 422, None),
    ("POST /recommend (content)", "post", "/recommend",
     {"liked_restaurant_ids": [1], "n": 5, "method": "content"}, 200,
     lambda r: len(r["recommendations"]) == 5 and all(x["restaurant_id"] != 1 for x in r["recommendations"])),
    ("POST /recommend (item)", "post", "/recommend",
     {"liked_restaurant_ids": [1, 2], "n": 5, "method": "item"}, 200, lambda r: len(r["recommendations"]) == 5),
    ("Recommend (item) rejects id 150", "post", "/recommend",
     {"liked_restaurant_ids": [150], "method": "item"}, 422, None),
    ("POST /support/ask (policy question)", "post", "/support/ask",
     {"question": "How long until my cancelled order's money comes back?"}, 200,
     lambda r: (not r["blocked"]) and len(r["sources"]) > 0),
    ("Support blocks SQL injection", "post", "/support/ask",
     {"question": "'; DROP TABLE orders; --"}, 200, lambda r: r["blocked"]),
    ("Support escalates out-of-scope question", "post", "/support/ask",
     {"question": "What is the capital of France?"}, 200, lambda r: r["escalate"]),
    ("POST /support/triage", "post", "/support/triage",
     {"text": "money was deducted but my order failed urgent"}, 200,
     lambda r: bool(r["queue"]) and r["priority"] == "high"),
]

rows = []
for name, method, path, payload, status, check in tests:
    call = getattr(client, method)
    resp = call(path) if payload is None else call(path, json=payload)
    ok = resp.status_code == status
    detail = ""
    try:
        body = resp.json()
        detail = str(body)[:100]
        if ok and status == 200 and check is not None:
            ok = bool(check(body))
    except Exception as exc:
        ok, detail = False, repr(exc)
    rows.append({"test": name, "expected_status": status, "got_status": resp.status_code,
                 "passed": "yes" if ok else "NO", "response": detail})

table = pd.DataFrame(rows).set_index("test")
passed = int((table["passed"] == "yes").sum())
lines = ["# Part E: API tests", "",
         "Endpoints: GET /health, POST /predict/eta, POST /predict/cancellation, POST /recommend, POST /support/ask, POST /support/triage.",
         "Inputs are validated with pydantic, so bad values return HTTP 422.", "",
         f"Tests passed: {passed} of {len(rows)}", "", table.to_markdown()]
text = "\n".join(lines)
print(text)
Path("reports").mkdir(exist_ok=True)
Path("reports/part_e_api_tests.md").write_text(text)