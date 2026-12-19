import json
import sys
from pathlib import Path
from typing import List, Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import support_assistant as sa  # noqa: E402

MODELS = BASE / "models"
NUM_FEATURES = ["distance_km", "prep_time_min", "rider_load", "items", "order_value_inr",
                "hour", "day_of_week", "is_weekend", "is_peak", "promo_used"]
CAT_FEATURES = ["weather", "payment_mode", "city"]

app = FastAPI(title="Food Delivery Intelligence API", version="1.0")

eta_model = joblib.load(MODELS / "eta_model.joblib")
cancel_model = joblib.load(MODELS / "cancel_model.joblib")
cancel_cfg = json.loads((MODELS / "cancel_threshold.json").read_text())
retriever = joblib.load(MODELS / "rag_retriever.joblib")
rag_cfg = json.loads((MODELS / "rag_config.json").read_text())
triage_model = joblib.load(MODELS / "ticket_triage.joblib")
item_sim = np.load(MODELS / "item_similarity.npy")
content_sim = np.load(MODELS / "restaurant_similarity.npy")
restaurants = json.loads((MODELS / "restaurant_meta.json").read_text())


class OrderIn(BaseModel):
    distance_km: float = Field(..., gt=0, le=50)
    prep_time_min: float = Field(..., ge=0, le=120)
    rider_load: int = Field(..., ge=0, le=10)
    items: int = Field(..., ge=1, le=60)
    order_value_inr: float = Field(..., gt=0, le=100000)
    hour: int = Field(..., ge=0, le=23)
    day_of_week: int = Field(..., ge=0, le=6)
    promo_used: int = Field(0, ge=0, le=1)
    weather: Literal["clear", "rain", "heavy_rain", "unknown"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]


class RecommendIn(BaseModel):
    liked_restaurant_ids: List[int] = Field(..., min_length=1, max_length=20)
    n: int = Field(5, ge=1, le=20)
    method: Literal["content", "item"] = "content"


class AskIn(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)


class TicketIn(BaseModel):
    text: str = Field(..., min_length=3, max_length=1000)


def to_frame(order: OrderIn) -> pd.DataFrame:
    d = order.model_dump()
    d["is_weekend"] = int(d["day_of_week"] >= 5)
    d["is_peak"] = int(19 <= d["hour"] <= 21)
    return pd.DataFrame([d])[NUM_FEATURES + CAT_FEATURES]


@app.get("/health")
def health():
    return {"status": "ok",
            "models": ["eta", "cancellation", "recommender", "support_rag", "ticket_triage"]}


@app.post("/predict/eta")
def predict_eta(order: OrderIn):
    minutes = float(eta_model.predict(to_frame(order))[0])
    return {"eta_minutes": round(max(minutes, 5.0), 1), "model": "linear_regression"}


@app.post("/predict/cancellation")
def predict_cancellation(order: OrderIn):
    score = float(cancel_model.predict_proba(to_frame(order))[0, 1])
    thr = float(cancel_cfg["threshold"])
    return {"cancel_score": round(score, 4), "threshold": round(thr, 3),
            "high_risk": bool(score >= thr), "model": cancel_cfg["model"],
            "note": "The score is a ranking score, not a calibrated probability. Use it to prioritise human review, never to block customers automatically."}


@app.post("/recommend")
def recommend(req: RecommendIn):
    ids = sorted(set(req.liked_restaurant_ids))
    sim = item_sim if req.method == "item" else content_sim
    limit = sim.shape[0]
    if ids[0] < 1 or ids[-1] > limit:
        raise HTTPException(status_code=422,
                            detail=f"restaurant ids for method '{req.method}' must be between 1 and {limit}")
    idx = [i - 1 for i in ids]
    scores = sim[idx].mean(axis=0).astype(float)
    scores[idx] = -np.inf
    out = []
    for j in np.argsort(-scores)[:req.n]:
        meta = restaurants[int(j)]
        out.append({"restaurant_id": int(j) + 1, "score": round(float(scores[j]), 4),
                    "cuisine": meta["cuisine"], "rating": meta["rating"]})
    return {"method": req.method, "recommendations": out}


@app.post("/support/ask")
def support_ask(req: AskIn):
    return sa.answer(retriever, req.question, rag_cfg["method"], rag_cfg["min_score"])


@app.post("/support/triage")
def support_triage(req: TicketIn):
    return sa.triage(triage_model, req.text)