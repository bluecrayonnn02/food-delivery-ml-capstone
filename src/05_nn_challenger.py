import copy
import json
import os

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, mean_absolute_error,
                             mean_squared_error, precision_recall_curve,
                             precision_score, r2_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(2)
os.makedirs("reports", exist_ok=True)
os.makedirs("models", exist_ok=True)
log = []


def note(text=""):
    print(text)
    log.append(text)


df = pd.read_csv("data/orders_clean.csv", parse_dates=["order_ts"])
df["hour"] = df["order_ts"].dt.hour
df["day_of_week"] = df["order_ts"].dt.day_of_week
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
df["is_peak"] = df["hour"].between(19, 21).astype(int)

num_features = ["distance_km", "prep_time_min", "rider_load", "items",
                "order_value_inr", "hour", "day_of_week", "is_weekend",
                "is_peak", "promo_used"]
cat_features = ["weather", "payment_mode", "city"]
features = num_features + cat_features

note("# Part B, Stage 3: Neural network challenger (PyTorch)")
note()
note("- Same features, same splits and same seed (42) as Stages 1 and 2, so the comparison is fair")
note("- Network: input -> 64 -> 32 -> 1 (ReLU, dropout 0.1), Adam, early stopping on a validation slice of the training data")
note("- The pipeline is the preprocessing step plus the network weights; its total size must stay under 25 MB")


def make_pre():
    return ColumnTransformer([
        ("num", StandardScaler(), num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features),
    ])


class MLP(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 64), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x).squeeze(1)


def to_t(a):
    return torch.tensor(np.asarray(a, dtype="float32"))


def train_mlp(Xtr, ytr, Xval, yval, loss_fn, max_epochs=200, patience=15):
    model = MLP(Xtr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    Xtr_t, ytr_t, Xv_t, yv_t = to_t(Xtr), to_t(ytr), to_t(Xval), to_t(yval)
    gen = torch.Generator().manual_seed(SEED)
    best_loss, best_state, wait, epochs_run = float("inf"), None, 0, 0
    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(len(Xtr_t), generator=gen)
        for i in range(0, len(perm), 128):
            idx = perm[i:i + 128]
            opt.zero_grad()
            loss_fn(model(Xtr_t[idx]), ytr_t[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vloss = loss_fn(model(Xv_t), yv_t).item()
        epochs_run = epoch + 1
        if vloss < best_loss - 1e-5:
            best_loss, best_state, wait = vloss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, epochs_run


def file_mb(path):
    return os.path.getsize(path) / 1e6


# ---------------- Task 1: delivery time (regression) ----------------
d1 = df[df["cancelled"] == 0]
X, y = d1[features], d1["delivery_time_min"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, test_size=0.1, random_state=SEED)

pre1 = make_pre().fit(X_fit)
ymu, ysd = float(y_fit.mean()), float(y_fit.std())
model1, ep1 = train_mlp(pre1.transform(X_fit), (y_fit.values - ymu) / ysd,
                        pre1.transform(X_val), (y_val.values - ymu) / ysd, nn.MSELoss())
with torch.no_grad():
    pred_nn = model1(to_t(pre1.transform(X_test))).numpy() * ysd + ymu

lin = LinearRegression().fit(pre1.transform(X_train), y_train)
pred_lin = lin.predict(pre1.transform(X_test))


def reg_row(name, pred):
    return {"model": name, "test_MAE_min": mean_absolute_error(y_test, pred),
            "test_RMSE_min": np.sqrt(mean_squared_error(y_test, pred)),
            "test_R2": r2_score(y_test, pred)}


note()
note(f"## Task 1: Delivery time. Neural network trained for {ep1} epochs (early stopping)")
note(pd.DataFrame([reg_row("Linear Regression (reference)", pred_lin),
                   reg_row("Neural Network (PyTorch)", pred_nn)]).set_index("model").to_markdown(floatfmt=".3f"))

torch.save(model1.state_dict(), "models/nn_eta.pth")
joblib.dump(pre1, "models/nn_eta_preprocessor.joblib", compress=3)
size1 = file_mb("models/nn_eta.pth") + file_mb("models/nn_eta_preprocessor.joblib")
note(f"- Pipeline size (weights + preprocessing): {size1:.3f} MB (limit is 25 MB)")
assert size1 < 25, "ETA pipeline is too large"

# ---------------- Task 2: cancellation (classification) ----------------
X, y = df[features], df["cancelled"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, test_size=0.1, stratify=y_train, random_state=SEED)

pre2 = make_pre().fit(X_fit)
pos_weight = float((len(y_fit) - y_fit.sum()) / y_fit.sum())
loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))
model2, ep2 = train_mlp(pre2.transform(X_fit), y_fit.values, pre2.transform(X_val), y_val.values, loss_fn)

with torch.no_grad():
    p_val = torch.sigmoid(model2(to_t(pre2.transform(X_val)))).numpy()
    p_test = torch.sigmoid(model2(to_t(pre2.transform(X_test)))).numpy()

prec, rec, thr = precision_recall_curve(y_val, p_val)
f1s = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
t = float(thr[np.argmax(f1s)])
pred_cls = (p_test >= t).astype(int)

logit = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED)
logit.fit(pre2.transform(X_train), y_train)
p_log = logit.predict_proba(pre2.transform(X_test))[:, 1]

cls = pd.DataFrame([
    {"model": "Logistic Regression (reference)", "test_PR_AUC": average_precision_score(y_test, p_log),
     "test_ROC_AUC": roc_auc_score(y_test, p_log), "precision": np.nan, "recall": np.nan, "F1": np.nan},
    {"model": "Neural Network (PyTorch)", "test_PR_AUC": average_precision_score(y_test, p_test),
     "test_ROC_AUC": roc_auc_score(y_test, p_test),
     "precision": precision_score(y_test, pred_cls, zero_division=0),
     "recall": recall_score(y_test, pred_cls), "F1": f1_score(y_test, pred_cls)},
]).set_index("model")
note()
note(f"## Task 2: Cancellation risk. Neural network trained for {ep2} epochs, positive class weight {pos_weight:.1f}")
note(f"- A random guess scores PR-AUC = {y_test.mean():.3f}. Threshold {t:.3f} was tuned on the validation slice of the training data, not on the test set.")
note(cls.to_markdown(floatfmt=".3f"))

torch.save(model2.state_dict(), "models/nn_cancel.pth")
joblib.dump(pre2, "models/nn_cancel_preprocessor.joblib", compress=3)
size2 = file_mb("models/nn_cancel.pth") + file_mb("models/nn_cancel_preprocessor.joblib")
note(f"- Pipeline size (weights + preprocessing): {size2:.3f} MB (limit is 25 MB)")
assert size2 < 25, "Cancellation pipeline is too large"

with open("models/nn_meta.json", "w") as f:
    json.dump({"num_features": num_features, "cat_features": cat_features,
               "eta_target_mean": ymu, "eta_target_std": ysd,
               "cancel_threshold": t, "hidden_layers": [64, 32]}, f, indent=1)

with open("reports/part_b_stage3_nn.md", "w") as f:
    f.write("\n".join(log))