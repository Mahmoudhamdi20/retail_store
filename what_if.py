"""
What-If simulator: modifies a customer's RFM features and re-runs the
trained K-Means to see the resulting segment change. Also supports
product-level what-if (recommendation impact).
"""
import joblib, numpy as np, pandas as pd

class WhatIfSimulator:
    def __init__(self, rfm, scaler, kmeans):
        self.rfm = rfm
        self.scaler = scaler
        self.kmeans = kmeans
        # map cluster id -> human segment (majority vote)
        self.cluster_to_segment = (
            rfm.groupby("Cluster")["Segment"]
               .agg(lambda s: s.value_counts().idxmax()).to_dict()
        )

    # ---- Customer-level what-if ----
    def predict_segment(self, recency: float, frequency: float, monetary: float) -> dict:
        x = np.array([[np.log1p(recency), np.log1p(frequency), np.log1p(monetary)]])
        z = self.scaler.transform(x)
        cid = int(self.kmeans.predict(z)[0])
        seg = self.cluster_to_segment.get(cid, f"Cluster {cid}")
        return {"cluster": cid, "segment": seg}

    def compare_customers(self, base: dict, modified: dict) -> dict:
        a = self.predict_segment(**base)
        b = self.predict_segment(**modified)
        return {
            "original":  {**base,  **a},
            "modified":  {**modified, **b},
            "changed":   a["segment"] != b["segment"],
        }

    # ---- Product-level what-if ----
    def recommendation_impact(self, rules, product: str, min_lift: float) -> pd.DataFrame:
        if rules.empty:
            return pd.DataFrame()
        m = rules[rules["antecedents"].apply(lambda s: product in s)].copy()
        if m.empty:
            return pd.DataFrame()
        m["Recommended"] = m["consequents"].apply(lambda s: next(iter(s)))
        before = m.sort_values("lift", ascending=False).head(5)
        after  = (m[m["lift"] >= min_lift]
                    .sort_values("lift", ascending=False).head(5))
        return pd.DataFrame({
            "Rank": range(1, 6),
            "Original Recommendation": list(before["Recommended"]) + [""] * (5 - len(before)),
            "Original Lift":           list(before["lift"].round(2)) + [np.nan] * (5 - len(before)),
            "Filtered (lift≥%.2f)" % min_lift: list(after["Recommended"]) + [""] * (5 - len(after)),
            "Filtered Lift":           list(after["lift"].round(2)) + [np.nan] * (5 - len(after)),
        })