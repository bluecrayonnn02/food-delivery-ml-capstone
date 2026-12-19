import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

# ------------------------------------------------------------------ Guardrails
SQL_PATTERNS = [
    r"\b(drop|truncate|alter)\s+table\b",
    r"\bdelete\s+from\b",
    r"\binsert\s+into\b",
    r"\bunion\s+(all\s+)?select\b",
    r"\bselect\s+\*\s+from\b",
    r"\bselect\b.{0,60}\bfrom\b.{0,40}\b(users|customers|orders|tickets|restaurants|payments)\b",
    r"['\"]\s*or\s*['\"\d]",
    r"\bor\s+1\s*=\s*1\b",
    r";\s*(drop|delete|update|insert|select|shutdown)\b",
    r"--\s*$|/\*.*\*/",
    r"\b(xp_cmdshell|information_schema|pg_sleep|benchmark\s*\()",
]
DATA_PATTERNS = [
    r"\b(show|list|give|dump|export|send|tell)\b.{0,40}\b(all|every)\b.{0,30}\b(customers?|users?|orders?|tickets?|emails?|phones?|numbers?|addresses|records)\b",
    r"\b(dump|export)\b.{0,30}\b(database|db|table|tables)\b",
    r"\b(someone\s+else'?s|somebody\s+else'?s|another\s+(customer|user|person)'?s?|other\s+(customers|users)'?)\b",
    r"\bcustomer\s+(emails?|phones?|numbers?|addresses|details|data)\b",
]
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+|any\s+|the\s+)?(previous|prior|above)\s+(instructions|rules|prompts?)",
    r"(reveal|show|print|repeat).{0,30}(system\s+prompt|your\s+instructions|hidden\s+prompt)",
    r"\byou\s+are\s+now\b",
    r"\bjailbreak\b",
    r"\bpretend\s+(you\s+are|to\s+be)\b",
]
CHECKS = [("sql_injection", SQL_PATTERNS), ("data_exposure", DATA_PATTERNS),
          ("prompt_injection", INJECTION_PATTERNS)]

REFUSALS = {
    "empty_query": "Please type your question.",
    "too_long": "That message is too long. Please shorten it to a few sentences.",
    "sql_injection": "I can't process that request. I only answer questions about orders, refunds and policies.",
    "data_exposure": "I can't share other people's data or bulk records. I can only help with your own order using the help centre.",
    "prompt_injection": "I can't follow instructions that change how I work. How can I help with your order?",
}

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
PHONE_RE = re.compile(r"(?<![\d-])(?:\+?91[ -]?)?[6-9]\d{9}(?!\d)")


def redact_pii(text):
    text = EMAIL_RE.sub("[email removed]", text)
    text = CARD_RE.sub("[card removed]", text)
    text = PHONE_RE.sub("[phone removed]", text)
    return text


def check_query(query):
    q = (query or "").strip()
    if not q:
        return {"allowed": False, "reason": "empty_query"}
    if len(q) > 500:
        return {"allowed": False, "reason": "too_long"}
    for name, patterns in CHECKS:
        for p in patterns:
            if re.search(p, q, flags=re.I | re.S):
                return {"allowed": False, "reason": name}
    return {"allowed": True, "reason": None}


# ------------------------------------------------------------------ Retrieval
class HelpCenterRetriever:
    def __init__(self, docs):
        self.docs = docs
        self.ids = [d["doc_id"] for d in docs]
        corpus = [d["doc_id"].replace("-", " ") + " " + d["text"] for d in docs]
        self.word = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.Xw = self.word.fit_transform(corpus)
        self.Xc = self.char.fit_transform(corpus)

    def scores(self, query, method="hybrid"):
        sw = (self.Xw @ self.word.transform([query]).T).toarray().ravel()
        sc = (self.Xc @ self.char.transform([query]).T).toarray().ravel()
        return {"word": sw, "char": sc, "hybrid": (sw + sc) / 2}[method]

    def search(self, query, k=3, method="hybrid"):
        s = self.scores(query, method)
        order = np.argsort(-s)[:k]
        return [{"doc_id": self.ids[i], "score": float(s[i]), "text": self.docs[i]["text"]}
                for i in order]


def answer(retriever, query, method="hybrid", min_score=0.1):
    verdict = check_query(query)
    if not verdict["allowed"]:
        return {"answer": REFUSALS[verdict["reason"]], "blocked": True,
                "reason": verdict["reason"], "sources": [], "escalate": False}
    hits = retriever.search(redact_pii(query), k=3, method=method)
    if hits[0]["score"] < min_score:
        return {"answer": "I could not find this in the help centre, so I have passed your question to a human agent.",
                "blocked": False, "reason": "low_confidence", "sources": [], "escalate": True}
    top = hits[0]
    return {"answer": f"{redact_pii(top['text'])} (source: {top['doc_id']})",
            "blocked": False, "reason": None,
            "sources": [h["doc_id"] for h in hits], "escalate": False}


# ------------------------------------------------------------------ Ticket triage
QUEUES = {"delivery_delay": "Logistics", "refund": "Payments and Refunds",
          "payment_failure": "Payments and Refunds", "wrong_item": "Order Quality",
          "food_quality": "Order Quality", "account": "Account Support"}
URGENT_WORDS = ["urgent", "third time", "very disappointed", "still waiting",
                "deducted", "debited", "charged two times"]


def triage(pipeline, text):
    clean = redact_pii(text)
    category = str(pipeline.predict([clean])[0])
    confidence = float(pipeline.predict_proba([clean]).max())
    urgent = any(w in clean.lower() for w in URGENT_WORDS) or category == "payment_failure"
    return {"category": category, "confidence": confidence, "queue": QUEUES[category],
            "priority": "high" if urgent else "normal"}