"""Train all models. Run once before starting the app."""
import os, joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from mlxtend.frequent_patterns import apriori, association_rules

from preprocessing import load_raw, clean_transactions, build_rfm

DATA_PATH = "data/online_retail_II.xlsx"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

assert os.path.exists(DATA_PATH), (
    f"Missing {DATA_PATH}. Run `python download_data.py` first.")

# ---------- Load + clean ----------
print("Loading data...")
raw = load_raw(DATA_PATH)
df = clean_transactions(raw)
df.to_parquet("data/clean.parquet")
print(f"Cleaned rows: {len(df):,}  Customers: {df['Customer ID'].nunique()}")

# ---------- RFM + K-Means ----------
print("Building RFM...")
rfm = build_rfm(df)
feat = rfm[["R_log", "F_log", "M_log"]].values
scaler = StandardScaler().fit(feat)
X = scaler.transform(feat)

print("Fitting K-Means (k=4)...")
km = KMeans(n_clusters=4, random_state=42, n_init=10).fit(X)
rfm["Cluster"] = km.labels_
print(f"Silhouette: {silhouette_score(X, km.labels_):.3f}")

def name_segment(row):
    r, f, m = row["Recency"], row["Frequency"], row["Monetary"]
    if r <= 30 and f >= 5 and m >= 2000: return "Champions"
    if f >= 3 and m >= 1000:             return "Loyal Customers"
    if r > 180:                          return "At Risk"
    return "Occasional"

rfm["Segment"] = rfm.apply(name_segment, axis=1)

# ---- Save the three .pkl files promised in the tree ----
joblib.dump(km,     f"{MODEL_DIR}/kmeans.pkl")
joblib.dump(scaler, f"{MODEL_DIR}/scaler.pkl")
rfm.to_parquet("data/rfm.parquet")
print(rfm["Segment"].value_counts().to_string())

# ---------- Association rules ----------
print("Building baskets...")
baskets = (
    df.groupby(["Invoice", "Description"])["Quantity"]
      .sum().unstack(fill_value=0)
      .gt(0)
)
top_products = df["Description"].value_counts().head(200).index
baskets = baskets[top_products]

print("Mining rules (apriori, min_support=0.02)…")
freq = apriori(baskets, min_support=0.02, use_colnames=True, max_len=3)
if freq.empty:
    # Preserve the expected schema so the app can still start when no itemsets
    # meet the chosen support threshold.
    rules = pd.DataFrame(columns=[
        "antecedents", "consequents", "antecedent support",
        "consequent support", "support", "confidence", "lift",
        "leverage", "conviction", "zhangs_metric"
    ])
else:
    rules = association_rules(freq, metric="lift", min_threshold=1.2)
    rules = rules.sort_values("lift", ascending=False).reset_index(drop=True)
rules.to_parquet("data/rules.parquet")

# ---- Save rules.pkl too ----
joblib.dump(rules, f"{MODEL_DIR}/rules.pkl")
print(f"Rules saved: {len(rules)}")

# ---- For the what-if product dropdown ----
top_products_df = (
    df.groupby("Description")["Revenue"].sum()
      .sort_values(ascending=False).head(100).reset_index()
)
top_products_df.to_parquet("data/top_products.parquet")

print("✅ All models trained. Now run: streamlit run app.py")