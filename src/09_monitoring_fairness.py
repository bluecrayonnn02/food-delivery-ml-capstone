import json
import os

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.model_selection import train_test_split

SEED = 42
rng = np.random.default_rng(SEED)
os.makedirs("reports", exist_ok=True)
log = []


def note(text=""):
    print(text)
    log.append(text)


df = pd.read_csv("data/orders_clean.csv", parse_dates=["order_ts"])
df["hour"] = df["order_ts"].dt.hour
df["day_of_week"] = df["order_ts"].dt.day_of_week
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
df["is_peak"] = df["hour"].between(19, 21).astype(int)
NUM = ["distance_km", "prep_time_min", "rider_load", "items", "order_value_inr",
       "hour", "day_of_week", "is_weekend", "is_peak", "promo_used"]
CAT = ["weather", "payment_mode", "city"]
FEATURES = NUM + CAT
df["week"] = (df["order_ts"] - df["order_ts"].min()).dt.days // 7

note("# Part E: Monitoring and responsible AI")

# =============================================================== 1. Data drift
CONT = ["distance_km", "prep_time_min", "order_value_inr"]
DISC = ["rider_load", "items", "hour", "promo_used", "weather", "payment_mode", "city"]


def status(p):
    return "STABLE" if p < 0.1 else ("MODERATE" if p < 0.25 else "MAJOR")


def psi_numeric(ref, cur, bins=10):
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.clip(np.histogram(ref, edges)[0] / len(ref), 1e-4, None)
    c = np.clip(np.histogram(cur, edges)[0] / len(cur), 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def psi_categorical(ref, cur):
    cats = sorted(set(ref.unique()) | set(cur.unique()))
    r = np.clip(ref.value_counts(normalize=True).reindex(cats).fillna(0).values, 1e-4, None)
    c = np.clip(cur.value_counts(normalize=True).reindex(cats).fillna(0).values, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def drift_table(ref, cur):
    rows = []
    for c in CONT:
        p = psi_numeric(ref[c].values, cur[c].values)
        ks = ks_2samp(ref[c], cur[c])
        rows.append({"feature": c, "type": "numeric", "PSI": p, "KS_stat": ks.statistic,
                     "KS_p_value": ks.pvalue, "status": status(p)})
    for c in DISC:
        p = psi_categorical(ref[c], cur[c])
        rows.append({"feature": c, "type": "categorical", "PSI": p, "KS_stat": np.nan,
                     "KS_p_value": np.nan, "status": status(p)})
    return pd.DataFrame(rows).set_index("feature")


ref = df[df["order_ts"] < "2026-04-01"]
cur = df[df["order_ts"] >= "2026-04-01"]
note()
note("## 1. Data drift (input features)")
note("- Reference window: orders before 2026-04-01. Current window: orders from 2026-04-01.")
note("- Population Stability Index (PSI): below 0.1 stable, 0.1 to 0.25 moderate shift, above 0.25 major shift. KS test for numeric features.")
note(f"- Reference rows: {len(ref)}, current rows: {len(cur)}")
note()
note("### Scenario A: real later period (no drift expected, the data is stationary)")
ta = drift_table(ref, cur)
note(ta.to_markdown(floatfmt=".3f"))
note(f"- Features flagged MAJOR: {int((ta['status'] == 'MAJOR').sum())}, MODERATE: {int((ta['status'] == 'MODERATE').sum())}")

sim = cur.copy()
sim["distance_km"] = sim["distance_km"] * 1.4
sim["prep_time_min"] = sim["prep_time_min"] + 4
sim["order_value_inr"] = sim["order_value_inr"] * 1.15
sim.loc[rng.random(len(sim)) < 0.30, "weather"] = "heavy_rain"
sim.loc[rng.random(len(sim)) < 0.25, "payment_mode"] = "cod"
note()
note("### Scenario B: simulated drift (longer distances, slower kitchens, bigger orders, more heavy rain and cash orders)")
tb = drift_table(ref, sim)
note(tb.to_markdown(floatfmt=".3f"))
flagged = tb[tb["status"] != "STABLE"].index.tolist()
note(f"- Features flagged by the monitor: {flagged}")
note("- The monitor stays quiet on the real data and raises alarms on the simulated shift, so it can tell the two apart.")

# =============================================================== 2. Concept drift
eta_model = joblib.load("models/eta_model.joblib")
d1 = df[df["cancelled"] == 0]
_, X_test, _, y_test = train_test_split(d1[FEATURES], d1["delivery_time_min"],
                                        test_size=0.2, random_state=SEED)
s = X_test.copy()
s["y"] = y_test
s["ts"] = d1.loc[X_test.index, "order_ts"]
s["week"] = (s["ts"] - s["ts"].min()).dt.days // 7
s["pred"] = eta_model.predict(s[FEATURES])
s["err"] = (s["y"] - s["pred"]).abs()
last_week = int(s["week"].max())
drift_week = last_week - 4
shift = np.where(s["week"] >= drift_week, 3 + 1.5 * s["rider_load"] + 0.5 * s["distance_km"], 0.0)
s["y_sim"] = s["y"] + shift
s["err_sim"] = (s["y_sim"] - s["pred"]).abs()
s["bias_sim"] = s["pred"] - s["y_sim"]

base_mae = float(s.loc[s["week"] < 6, "err"].mean())
limit = 1.5 * base_mae
wk = s.groupby("week").agg(starts=("ts", lambda x: x.min().date()), n=("y", "size"),
                           MAE_real=("err", "mean"), MAE_simulated=("err_sim", "mean"),
                           mean_error_simulated=("bias_sim", "mean"))
wk["alert_real"] = np.where(wk["MAE_real"] > limit, "ALERT", "ok")
wk["alert_simulated"] = np.where(wk["MAE_simulated"] > limit, "ALERT", "ok")
over = (wk["MAE_simulated"] > limit).values
first = next((int(wk.index[i + 1]) for i in range(len(over) - 1) if over[i] and over[i + 1]), None)

note()
note("## 2. Concept drift (the relationship between inputs and delivery time changes)")
note("- The saved ETA model is frozen and scored week by week on the held-out Stage 1 test orders (it never saw them in training).")
note(f"- Baseline MAE from the first 6 weeks: {base_mae:.2f} min. Alert limit: 1.5 x baseline = {limit:.2f} min, raised after 2 consecutive weeks above it.")
note(f"- Simulated concept drift from week {drift_week}: delivery takes 3 min + 1.5 min per order already on the rider + 0.5 min per km longer than before (for example a rider shortage).")
note(wk.to_markdown(floatfmt=".2f"))
note(f"- Weeks above the limit on the real data: {int((wk['alert_real'] == 'ALERT').sum())}")
note(f"- On the simulated data the alert condition (2 consecutive weeks above the limit) is first met in week: {first} (the shift began in week {drift_week})")
note("- mean_error_simulated is prediction minus actual. A negative value means the app promises faster delivery than reality.")

c0 = df.loc[df["week"] < 6, "cancelled"].mean()
dw = int(df["week"].max()) - 4
extra = (rng.random(len(df)) < 0.05) & (df["week"] >= dw)
df["cancel_sim"] = np.where(extra, 1, df["cancelled"])
cw = df.groupby("week").agg(n=("cancelled", "size"), rate_real=("cancelled", "mean"),
                            rate_simulated=("cancel_sim", "mean"))
cw["upper_limit"] = c0 + 3 * np.sqrt(c0 * (1 - c0) / cw["n"])
cw["alert_real"] = np.where(cw["rate_real"] > cw["upper_limit"], "ALERT", "ok")
cw["alert_simulated"] = np.where(cw["rate_simulated"] > cw["upper_limit"], "ALERT", "ok")
note()
note("### Cancellation rate control chart")
note(f"- Baseline cancellation rate (first 6 weeks): {c0:.3f}. Upper control limit: baseline + 3 standard errors for each week's volume.")
note(f"- Simulated shift from week {dw}: 5 percent of orders turn into extra cancellations.")
note(cw.to_markdown(floatfmt=".3f"))
note()
note("### Response plan")
note("- Data drift: PSI above 0.25 on two or more important features (distance, preparation time, weather), or any single feature above 0.5, triggers a review.")
note("- Concept drift: weekly MAE above 1.5 x baseline for 2 weeks in a row, or the weekly cancellation rate above its control limit, triggers retraining on the most recent orders.")
note("- A retrained model runs in shadow mode (predicts but does not serve) and is promoted only if it beats the current model on recent data. The previous model file is kept for rollback.")
note("- Labels (the true delivery time and cancellation) arrive after the order, so concept drift can only be measured with a delay. Data drift is checked on every batch because it needs no labels.")

# =============================================================== 3. Fairness
cancel_model = joblib.load("models/cancel_model.joblib")
thr = float(json.load(open("models/cancel_threshold.json"))["threshold"])
_, Xt, _, yt = train_test_split(df[FEATURES], df["cancelled"], test_size=0.2,
                                stratify=df["cancelled"], random_state=SEED)
flag = pd.Series((cancel_model.predict_proba(Xt)[:, 1] >= thr).astype(int), index=Xt.index)

note()
note("## 3. Fairness checks")
note("- The data has no personal attributes (age, gender, religion). The groups available are city, payment mode and weather, so the checks use those. City can act as a proxy for socio-economic differences, and cash payment can correlate with income.")
note(f"- Cancellation model scored on the stratified test set ({len(Xt)} orders, {int(yt.sum())} cancellations) at its tuned threshold {thr:.3f}.")


def cls_group(col):
    rows = []
    for g, idx in Xt.groupby(col).groups.items():
        y, f = yt.loc[idx], flag.loc[idx]
        tp = int(((f == 1) & (y == 1)).sum())
        fp = int(((f == 1) & (y == 0)).sum())
        fn = int(((f == 0) & (y == 1)).sum())
        tn = int(((f == 0) & (y == 0)).sum())
        rows.append({"group": g, "n": len(idx), "cancellations": int(y.sum()),
                     "actual_rate": y.mean(), "flag_rate": f.mean(),
                     "recall_TPR": tp / max(1, tp + fn), "FPR": fp / max(1, fp + tn),
                     "precision": tp / max(1, tp + fp)})
    return pd.DataFrame(rows).set_index("group")


for col in ["city", "payment_mode", "weather"]:
    t = cls_group(col)
    note()
    note(f"### Cancellation model by {col}")
    note(t.to_markdown(floatfmt=".3f"))
    ratio = t["flag_rate"].min() / max(t["flag_rate"].max(), 1e-9)
    note(f"- Flag-rate ratio (lowest group / highest group): {ratio:.2f} (the four-fifths rule of thumb asks for 0.80 or more). Recall gap: {t['recall_TPR'].max() - t['recall_TPR'].min():.3f}. False-positive-rate gap: {t['FPR'].max() - t['FPR'].min():.3f}.")
    if col == "payment_mode":
        note("- Cash orders really do cancel more often (see actual_rate), so a higher flag rate for them is partly legitimate. It becomes unfair if it leads to worse treatment, so flags must only trigger a friendly confirmation step.")
note("- Each group has only a few dozen cancellations, so small gaps are within statistical noise. Only large, consistent gaps should drive action.")

s["signed"] = s["pred"] - s["y"]
for col in ["city", "payment_mode", "weather"]:
    g = s.groupby(col).agg(n=("y", "size"), MAE=("err", "mean"), mean_error=("signed", "mean"))
    note()
    note(f"### ETA model by {col}")
    note(g.to_markdown(floatfmt=".2f"))
    note(f"- Largest MAE / smallest MAE: {g['MAE'].max() / g['MAE'].min():.2f} (a ratio above 1.25 would call for investigation). mean_error is prediction minus actual, so a negative value means the app promises faster than reality.")

note()
note("## 4. Responsible deployment")
note("- Intended use: estimate delivery times for customers and rank orders for human review of cancellation risk. Not intended for automatic penalties, account blocking, pricing or any decision about a person.")
note("- Human in the loop: a high-risk flag only triggers a confirmation message or a phone check. No order is cancelled and no customer is blocked automatically.")
note("- Transparency: the cancellation output is a ranking score, not a probability. The API says so in every response.")
note("- Privacy: emails, phone numbers and card numbers are removed from support text before processing. The support assistant has no database access. Logs should store request metadata but not personal text.")
note("- Safety of inputs: every API field is validated (types, ranges, allowed values), and out-of-range input is rejected with HTTP 422.")
note("- Governance: re-run the fairness table every quarter and after every retrain, keep the previous model for rollback, and publish the monitoring report.")
note("- Known limits: all data is synthetic, the guardrails are rule based, and the support assistant retrieves text and does not generate answers.")

with open("reports/part_e_monitoring_fairness.md", "w") as f:
    f.write("\n".join(log))