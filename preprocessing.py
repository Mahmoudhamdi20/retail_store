"""Data cleaning for UCI Online Retail II dataset."""
import pandas as pd
import numpy as np

def load_raw(path):
    """Load both sheets from Online Retail II (or a single sheet)."""
    try:
        xls = pd.ExcelFile(path)
        dfs = [pd.read_excel(path, sheet_name=s) for s in xls.sheet_names]
        df = pd.concat(dfs, ignore_index=True)
    except Exception:
        df = pd.read_csv(path)
    return df

def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full cleaning pipeline:
      - drop rows with missing Customer ID (needed for RFM)
      - remove cancellations (Invoice starting with 'C') and negative qty
      - remove non-positive prices
      - remove duplicates
      - compute Revenue = Quantity * Price
      - add Month, Country, StockCode, Description
    """
    df = df.copy()

    # Standardize column names
    df.columns = [c.strip() for c in df.columns]

    # Drop rows without customer ID (RFM needs it)
    df = df.dropna(subset=["Customer ID"])

    # Type fixes
    df["Customer ID"] = df["Customer ID"].astype(int).astype(str)
    df["Invoice"] = df["Invoice"].astype(str)
    df["StockCode"] = df["StockCode"].astype(str)
    df["Description"] = df["Description"].astype(str).str.strip()

    # Remove cancellations and bad values
    df = df[~df["Invoice"].str.startswith("C")]
    df = df[df["Quantity"] > 0]
    df = df[df["Price"] > 0]

    # Remove duplicates
    df = df.drop_duplicates()

    # Add derived columns
    df["Revenue"] = df["Quantity"] * df["Price"]
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["Month"] = df["InvoiceDate"].dt.to_period("M").astype(str)
    df["DayOfWeek"] = df["InvoiceDate"].dt.day_name()
    df["Hour"] = df["InvoiceDate"].dt.hour

    return df.reset_index(drop=True)

def build_rfm(df: pd.DataFrame) -> pd.DataFrame:
    """Compute RFM features per customer."""
    snapshot = df["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = df.groupby("Customer ID").agg(
        Recency=("InvoiceDate", lambda x: (snapshot - x.max()).days),
        Frequency=("Invoice", "nunique"),
        Monetary=("Revenue", "sum"),
    ).reset_index()
    rfm["Monetary"] = rfm["Monetary"].round(2)

    # Log transform (recommended for k-means)
    rfm["R_log"] = np.log1p(rfm["Recency"])
    rfm["F_log"] = np.log1p(rfm["Frequency"])
    rfm["M_log"] = np.log1p(rfm["Monetary"])
    return rfm