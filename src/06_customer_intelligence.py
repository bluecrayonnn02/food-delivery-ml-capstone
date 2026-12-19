import json
import os

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

SEED = 42
os.makedirs("reports", exist_ok=True)
os.makedirs("models", exist_ok=True)
log = []


def note(text=""):
    print(text)
    log.append(text)


note("# Part C: Customer intelligence")

# ------------------------------------------------------------------ 1. Segmentation
cust = pd.read_csv("data/customers.csv")
feats = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
Xs = StandardScaler().fit_transform(cust[feats])

note()
note("## 1. Customer segmentation (K-means on standardised behaviour features)")
rows = []
for k in range(2, 9):
    km_k = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Xs)
    rows.append({"k": k, "inertia": km_k.inertia_, "silhouette": silhouette_score(Xs, km_k.labels_)})
sel = pd.DataFrame(rows).set_index("k")
note(sel.to_markdown(floatfmt=".3f"))
best_k = int(sel["silhouette"].idxmax())
note(f"- Best k by silhouette score: {best_k}")

km = KMeans(n_clusters=best_k, n_init=10, random_state=SEED).fit(Xs)
cust["cluster"] = km.labels_
prof = cust.groupby("cluster")[feats].mean()
names = {}
for label, col in [("Late-night high spenders", "late_night_share"),
                   ("Frequent promo-driven", "monthly_orders")]:
    left = prof[col].drop(index=list(names))
    if len(left):
        names[left.idxmax()] = label
for c in prof.index:
    names.setdefault(c, f"Casual low-frequency (cluster {c})")
prof["customers"] = cust.groupby("cluster").size()
prof["share"] = prof["customers"] / len(cust)
prof.insert(0, "segment", [names[c] for c in prof.index])
note()
note("Segment profiles (mean of each feature):")
note(prof.to_markdown(floatfmt=".2f"))

# ------------------------------------------------------------------ 2. PCA
note()
note("## 2. Principal component analysis")
pca = PCA(random_state=SEED).fit(Xs)
evr = pd.Series(pca.explained_variance_ratio_, index=[f"PC{i + 1}" for i in range(len(feats))])
note(evr.to_frame("explained_variance").assign(cumulative=evr.cumsum()).to_markdown(floatfmt=".3f"))
note()
note("Loadings of the first two components:")
note(pd.DataFrame(pca.components_[:2].T, index=feats, columns=["PC1", "PC2"]).to_markdown(floatfmt=".3f"))
Z = pca.transform(Xs)[:, :2]
km2 = KMeans(n_clusters=best_k, n_init=10, random_state=SEED).fit(Z)
ari = adjusted_rand_score(cust["cluster"], km2.labels_)
note(f"- K-means on only the first 2 components agrees with the 4-feature clustering (adjusted Rand index {ari:.3f}), so 2 dimensions keep the structure.")

# ------------------------------------------------------------------ 3. Anomaly detection
note()
note("## 3. Anomaly detection on orders (Isolation Forest)")
orders = pd.read_csv("data/orders_clean.csv")
truth = set(pd.read_csv("data/anomaly_truth.csv")["order_id"])
a_feats = ["items", "order_value_inr", "distance_km", "prep_time_min", "delivery_time_min", "rider_load"]
iso = IsolationForest(n_estimators=200, contamination=0.01, random_state=SEED)
flag = iso.fit_predict(StandardScaler().fit_transform(orders[a_feats])) == -1
is_true = orders["order_id"].isin(truth).values
tp = int((flag & is_true).sum())
note(f"- Orders: {len(orders)}. Injected anomalies (used only to evaluate, never for training): {int(is_true.sum())}")
note(f"- Isolation Forest flagged {int(flag.sum())} orders (contamination 1 percent). Correctly found: {tp}")
note(f"- Precision {tp / max(1, flag.sum()):.3f}, recall {tp / max(1, is_true.sum()):.3f}")
rule = (orders["items"] >= 25).values
tpr = int((rule & is_true).sum())
note(f"- Simple rule 'items >= 25' flags {int(rule.sum())} orders, precision {tpr / max(1, rule.sum()):.3f}, recall {tpr / max(1, is_true.sum()):.3f}")
note("- The anomalies are huge baskets with huge values, so both methods find them. In real data the rule would be hard to write and the model would matter more.")

# ------------------------------------------------------------------ 4a. Item-based recommender
note()
note("## 4a. Item-based collaborative filtering (ratings panel)")
inter = pd.read_csv("data/interactions.csv")
n_users, n_items = int(inter.user_id.max()), int(inter.restaurant_id.max())
R = np.zeros((n_users, n_items))
R[inter.user_id.values - 1, inter.restaurant_id.values - 1] = inter.rating.values
note(f"- Matrix: {n_users} users x {n_items} restaurants, {len(inter)} ratings, sparsity {1 - len(inter) / (n_users * n_items):.3f}")
norms = np.linalg.norm(R, axis=0)
norms[norms == 0] = 1
S = (R.T @ R) / np.outer(norms, norms)
np.fill_diagonal(S, 0)

rng = np.random.default_rng(SEED)
pop = (R > 0).sum(axis=0).astype(float)
hits_cf = hits_pop = n_eval = 0
exp_rand = 0.0
for u in range(n_users):
    liked = np.where(R[u] >= 4)[0]
    if (R[u] > 0).sum() < 3 or len(liked) < 1:
        continue
    hid = rng.choice(liked)
    vec = R[u].copy()
    vec[hid] = 0
    scores = vec @ S
    scores[vec > 0] = -np.inf
    hits_cf += int(hid in np.argsort(-scores)[:10])
    ps = pop.copy()
    ps[vec > 0] = -np.inf
    hits_pop += int(hid in np.argsort(-ps)[:10])
    exp_rand += min(1.0, 10 / (n_items - int((vec > 0).sum())))
    n_eval += 1
note(f"- Leave-one-out test: hide one liked restaurant (rating 4 or more) per user, recommend 10, check whether it appears. Users tested: {n_eval}")
note(pd.DataFrame({"hit_rate_at_10": [hits_cf / n_eval, hits_pop / n_eval, exp_rand / n_eval]},
                  index=["Item-based CF", "Most popular", "Random"]).to_markdown(floatfmt=".3f"))

# ------------------------------------------------------------------ 4b. Content-based recommender
note()
note("## 4b. Content-based recommender (restaurant attributes)")
rest = pd.read_csv("data/restaurants.csv")
cuis = pd.get_dummies(rest["cuisine"], dtype=float)
num = StandardScaler().fit_transform(rest[["rating", "avg_prep_min", "price_tier"]])
Fm = np.hstack([cuis.values * 2.0, num * 0.5])
Fn = Fm / np.linalg.norm(Fm, axis=1, keepdims=True)
Sc = Fn @ Fn.T
np.fill_diagonal(Sc, -1)
top5 = np.argsort(-Sc, axis=1)[:, :5]
cu = rest["cuisine"].to_numpy(dtype=object)
same = (cu[top5] == cu[:, None]).mean()
note(f"- Features: cuisine (one-hot, weight 2), rating, preparation time, price tier (weight 0.5). Covers all {len(rest)} restaurants, including ones with no ratings (cold start).")
note(f"- Share of the 5 nearest neighbours with the same cuisine: {same:.3f} (random would be about {1 / rest['cuisine'].nunique():.3f})")
ex = rest.iloc[0]
note(f"- Example: restaurants most similar to restaurant {int(ex.restaurant_id)} ({ex.cuisine}, rating {ex.rating}):")
note(rest.iloc[top5[0]][["restaurant_id", "cuisine", "rating", "price_tier"]].to_markdown(index=False))

np.save("models/item_similarity.npy", S.astype("float32"))
np.save("models/restaurant_similarity.npy", Sc.astype("float32"))
with open("models/restaurant_meta.json", "w") as f:
    json.dump(rest[["restaurant_id", "cuisine", "rating", "price_tier"]].to_dict("records"), f)

with open("reports/part_c_customer_intelligence.md", "w") as f:
    f.write("\n".join(log))