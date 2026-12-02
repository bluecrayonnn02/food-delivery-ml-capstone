import os
import numpy as np
import pandas as pd

os.makedirs("reports", exist_ok=True)
log = []


def note(text=""):
    print(text)
    log.append(text)


raw = pd.read_csv("data/orders.csv")
df = raw.copy()

note("# Part A: Orders cleaning log")
note()
note(f"- Raw rows: {len(raw)}")

# 1. Exact duplicate rows
n_dup = int(df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)
note(f"- Exact duplicate rows removed: {n_dup}. Rows now: {len(df)}. Unique order_id: {df['order_id'].nunique()}")

# 2. Mixed date formats (yyyy-mm-dd and dd/mm/yyyy)
iso = pd.to_datetime(df["order_ts"], format="%Y-%m-%d %H:%M", errors="coerce")
dmy = pd.to_datetime(df["order_ts"], format="%d/%m/%Y %H:%M", errors="coerce")
n_dmy = int(iso.isna().sum())
df["order_ts"] = iso.fillna(dmy)
note(f"- Dates written as dd/mm/yyyy converted: {n_dmy}. Unparseable dates left: {int(df['order_ts'].isna().sum())}")

# 3. City: spaces, upper/lower case, Bangalore vs Bengaluru
df["city"] = (df["city"].str.strip().str.lower()
              .replace({"bangalore": "bengaluru"}).str.title())
note(f"- City values after cleaning: {sorted(df['city'].unique())}")

# 4. Order value stored as text like "INR 1,250"
n_text = int(df["order_value_inr"].astype(str).str.contains("INR").sum())
clean_val = (df["order_value_inr"].astype(str)
             .str.replace("INR", "", regex=False)
             .str.replace(",", "", regex=False).str.strip())
df["order_value_inr"] = pd.to_numeric(clean_val, errors="coerce")
note(f"- Order values stored as text converted to numbers: {n_text}")

# 5. Weather missing (written as the text NA)
df["weather"] = df["weather"].replace("NA", np.nan)
n_weather = int(df["weather"].isna().sum())
df["weather"] = df["weather"].fillna("unknown")
note(f"- Missing weather filled with 'unknown': {n_weather}")

# 6. Impossible values become missing, then all gaps are filled with the median
num_cols = ["items", "distance_km", "prep_time_min", "rider_load"]
for c in num_cols:
    df[c] = df[c].astype(float)
n_items0 = int((df["items"] == 0).sum())
n_dist_neg = int((df["distance_km"] < 0).sum())
df.loc[df["items"] == 0, "items"] = np.nan
df.loc[df["distance_km"] < 0, "distance_km"] = np.nan
note(f"- Impossible values set to missing: items equal to 0 = {n_items0}, negative distance = {n_dist_neg}")

note()
note("## Missing values before filling")
note(df[num_cols + ["order_value_inr"]].isna().sum().to_frame("missing").to_markdown())
note()
for c in num_cols:
    med = df[c].median()
    if c in ("items", "rider_load"):
        med = round(med)
    df[c] = df[c].fillna(med)
    note(f"- {c}: filled with median = {med}")
df["items"] = df["items"].astype(int)
df["rider_load"] = df["rider_load"].astype(int)

n_big = int((df["items"] >= 25).sum())
note(f"- Orders with 25 or more items kept on purpose (anomaly detection, Part C): {n_big}")
note()
note("## Statistical summary of numeric columns")
note(df.select_dtypes("number").describe().T.round(2).to_markdown())
for c in ["city", "weather", "payment_mode"]:
    note()
    note(f"## Counts for {c}")
    note(df[c].value_counts().to_frame("count").to_markdown())
note()
note(f"- Cancellation rate: {df['cancelled'].mean():.4f}")
note(f"- Order dates range from {df['order_ts'].min()} to {df['order_ts'].max()}")
note(f"- Final rows: {len(df)}")

df.to_csv("data/orders_clean.csv", index=False)
with open("reports/part_a_cleaning_log.md", "w") as f:
    f.write("\n".join(log))