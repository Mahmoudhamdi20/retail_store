"""Rule-based product recommender."""
import pandas as pd

def recommend_products(rules_df: pd.DataFrame, product: str, top_n: int = 5) -> pd.DataFrame:
    """Return products associated with `product`, ranked by lift."""
    if product is None or rules_df is None or rules_df.empty:
        return pd.DataFrame()

    mask = rules_df["antecedents"].apply(lambda s: product in s)
    matches = rules_df[mask].copy()
    if matches.empty:
        return pd.DataFrame()

    matches["Recommended"] = matches["consequents"].apply(lambda s: next(iter(s)))
    matches = matches.sort_values("lift", ascending=False)
    return matches[["Recommended", "support", "confidence", "lift"]].head(top_n).reset_index(drop=True)

def rules_involving(rules_df: pd.DataFrame, product: str) -> pd.DataFrame:
    mask = rules_df["antecedents"].apply(lambda s: product in s) | \
           rules_df["consequents"].apply(lambda s: product in s)
    return rules_df[mask]