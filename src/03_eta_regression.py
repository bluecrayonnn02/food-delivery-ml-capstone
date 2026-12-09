import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

SEED = 42
os.makedirs("reports", exist_ok=True)
os.makedirs("models", exist_ok=True)
log = []


def note(text=""):
    print(text)
    log.append(text)


df = pd.read_csv("data/orders_clean.csv", parse_dates=["order_ts"])
note("# Part B, Stage 1: Delivery time (ETA) regression")
note()
note(f"- Rows in cleaned data: {len(df)}")

# Cancelled orders have no real delivery time, so they are left out of this stage
df = df[df["cancelled"] == 0].copy()
note(f"- Cancelled orders removed. Rows used: {len(df)}")

# Features that are known when the order is placed
df["hour"] = df["order_ts"].dt.hour
df["day_of_week"] = df["order_ts"].dt.dayofweek
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
df["is_peak"] = df["hour"].between(19, 21).astype(int)

num_features = ["distance_km", "prep_time_min", "rider_load", "items",
                "order_value_inr", "hour", "day_of_week", "is_weekend",
                "is_peak", "promo_used"]
cat_features = ["weather", "payment_mode", "city"]
target = "delivery_time_min"
note(f"- Features: {num_features + cat_features}")
note("- Not used as features: cancelled, refund_issued (not known at order time), ids, raw timestamp")

X = df[num_features + cat_features]
y = df[target]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
note(f"- Train rows: {len(X_train)}, test rows: {len(X_test)} (random split, seed {SEED})")


def make_pre(scale):
    num = StandardScaler() if scale else "passthrough"
    return ColumnTransformer([
        ("num", num, num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features),
    ])


models = {
    "Baseline (mean)": Pipeline([("pre", make_pre(False)), ("model", DummyRegressor())]),
    "Linear Regression": Pipeline([("pre", make_pre(True)), ("model", LinearRegression())]),
    "Decision Tree": Pipeline([("pre", make_pre(False)),
                               ("model", DecisionTreeRegressor(max_depth=8, min_samples_leaf=20, random_state=SEED))]),
    "Random Forest": Pipeline([("pre", make_pre(False)),
                               ("model", RandomForestRegressor(n_estimators=150, max_depth=12, min_samples_leaf=15,
                                                               n_jobs=-1, random_state=SEED))]),
}

rows = []
fitted = {}
for name, pipe in models.items():
    cv_mae = -cross_val_score(pipe, X_train, y_train, cv=5, scoring="neg_mean_absolute_error").mean()
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    rows.append({
        "model": name,
        "cv_MAE_min": cv_mae,
        "test_MAE_min": mean_absolute_error(y_test, pred),
        "test_RMSE_min": np.sqrt(mean_squared_error(y_test, pred)),
        "test_R2": r2_score(y_test, pred),
    })
    fitted[name] = pipe

results = pd.DataFrame(rows).set_index("model")
note()
note("## Model comparison (lower MAE and RMSE is better, higher R2 is better)")
note(results.to_markdown(floatfmt=".3f"))

real = results.drop(index="Baseline (mean)")
best = real["cv_MAE_min"].idxmin()
note()
note(f"- Best model chosen by cross-validated MAE on the training data: **{best}**")

rf = fitted["Random Forest"]
names = rf.named_steps["pre"].get_feature_names_out()
imp = pd.Series(rf.named_steps["model"].feature_importances_, index=names).sort_values(ascending=False).head(10)
note()
note("## Random Forest: top 10 most important features")
note(imp.to_frame("importance").to_markdown(floatfmt=".3f"))

best_pred = fitted[best].predict(X_test)
err = pd.DataFrame({"weather": X_test["weather"].values, "abs_error": np.abs(y_test.values - best_pred)})
note()
note(f"## {best}: average error (minutes) by weather")
note(err.groupby("weather")["abs_error"].agg(["mean", "count"]).to_markdown(floatfmt=".2f"))

path = "models/eta_model.joblib"
joblib.dump(fitted[best], path, compress=3)
size_mb = os.path.getsize(path) / 1e6
note()
note(f"- Saved {best} to {path}: {size_mb:.2f} MB (limit is 25 MB)")
assert size_mb < 25, "Model is too large"

with open("reports/part_b_stage1_eta.md", "w") as f:
    f.write("\n".join(log))