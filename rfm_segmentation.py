"""Helpers for RFM segmentation used by the app."""
import pandas as pd

def segment_summary(rfm: pd.DataFrame) -> pd.DataFrame:
    summary = rfm.groupby("Segment").agg(
        Customers=("Customer ID", "count"),
        Avg_Recency=("Recency", "mean"),
        Avg_Frequency=("Frequency", "mean"),
        Avg_Monetary=("Monetary", "mean"),
        Total_Revenue=("Monetary", "sum"),
    ).round(2).reset_index()
    summary["Pct_Revenue"] = (summary["Total_Revenue"] / summary["Total_Revenue"].sum() * 100).round(1)
    return summary.sort_values("Total_Revenue", ascending=False)

def top_customers(rfm: pd.DataFrame, n=10) -> pd.DataFrame:
    return rfm.nlargest(n, "Monetary")[["Customer ID", "Recency", "Frequency", "Monetary", "Segment"]]