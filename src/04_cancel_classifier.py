import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
os.makedirs("reports", exist_ok=True)
os.makedirs("models", exist_ok=True)
log = []


def note(text=""):
    print(text)
    log.append(text)


df = pd.read_csv("data/orders_clean.csv", parse_dates=["order_ts"])
note("# Part B, Stage 2: Cancellation risk classification")
note()

df["hour"] = df["order_ts"].dt.hour
df["day_of_week"] = df["order_ts"].dt.dayofweek
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
df["is_peak"] = df["hour"].between(19, 21).astype(int)

num_features = ["distance_km", "prep_time_min", "rider_load", "items",
                "order_value_inr", "hour", "day_of_week", "is_weekend",
                "is_peak", "promo_used"]
cat_features = ["weather", "payment_mode", "city"]
X = df[num_features + cat_features]
y = df["cancelled"]

rate = y.mean()
note(f"- Rows: {len(df)}. Cancelled orders: {int(y.sum())} ({rate:.2%}). Never-cancel accuracy would be {1 - rate:.2%}, so accuracy is not used.")
note("- Not used as features: refund_issued and delivery_time_min (only known after the outcome), ids, raw timestamp")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)
note(f"- Stratified split: train {len(X_train)}, test {len(X_test)}. Test cancellation rate: {y_test.mean():.2%}")
note("- Imbalance handling: class weights, stratified splits, PR-AUC as the main score, tuned decision threshold")


def make_pre(scale):
    num = StandardScaler() if scale else "passthrough"
    return ColumnTransformer([
        ("num", num, num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features),
    ])


models = {
    "Logistic Regression": Pipeline([("pre", make_pre(True)),
        ("model", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED))]),
    "Random Forest": Pipeline([("pre", make_pre(False)),
        ("model", RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=20,
                                         class_weight="balanced_subsample", n_jobs=-1, random_state=SEED))]),
    "Gradient Boosting": Pipeline([("pre", make_pre(False)),
        ("model", HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=200,
                                                 class_weight="balanced", random_state=SEED))]),
}

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
rows, fitted, thresholds = [], {}, {}
for name, pipe in models.items():
    cv_proba = cross_val_predict(pipe, X_train, y_train, cv=skf, method="predict_proba")[:, 1]
    cv_ap = average_precision_score(y_train, cv_proba)
    prec, rec, thr = precision_recall_curve(y_train, cv_proba)
    f1s = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    t = float(thr[np.argmax(f1s)])
    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= t).astype(int)
    rows.append({
        "model": name,
        "cv_PR_AUC": cv_ap,
        "test_PR_AUC": average_precision_score(y_test, proba),
        "test_ROC_AUC": roc_auc_score(y_test, proba),
        "threshold": t,
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
    })
    fitted[name] = pipe
    thresholds[name] = t

results = pd.DataFrame(rows).set_index("model")
note()
note(f"## Model comparison. A random guess scores PR-AUC = {rate:.3f} and ROC-AUC = 0.5")
note(results.to_markdown(floatfmt=".3f"))

best = results["cv_PR_AUC"].idxmax()
note()
note(f"- Best model chosen by cross-validated PR-AUC on the training data: **{best}**")

best_pipe, best_thr = fitted[best], thresholds[best]
pred = (best_pipe.predict_proba(X_test)[:, 1] >= best_thr).astype(int)
cm = confusion_matrix(y_test, pred)
note()
note(f"## Confusion matrix on the test set ({best}, threshold {best_thr:.3f})")
note(pd.DataFrame(cm, index=["actual: kept", "actual: cancelled"],
                  columns=["predicted: kept", "predicted: cancelled"]).to_markdown())

imp = permutation_importance(best_pipe, X_test, y_test, scoring="average_precision",
                             n_repeats=5, random_state=SEED, n_jobs=-1)
imp_s = pd.Series(imp.importances_mean, index=X_test.columns).sort_values(ascending=False).head(8)
note()
note("## Permutation importance (drop in PR-AUC when a feature is shuffled)")
note(imp_s.to_frame("importance").to_markdown(floatfmt=".4f"))

path = "models/cancel_model.joblib"
joblib.dump(best_pipe, path, compress=3)
with open("models/cancel_threshold.json", "w") as f:
    json.dump({"model": best, "threshold": best_thr}, f)
size_mb = os.path.getsize(path) / 1e6
note()
note(f"- Saved {best} to {path}: {size_mb:.2f} MB (limit is 25 MB)")
assert size_mb < 25, "Model is too large"

with open("reports/part_b_stage2_cancel.md", "w") as f:
    f.write("\n".join(log))