"""
AI Assistant: deterministic, evidence-based answers grounded in
the actual data, models, and rules. No API key required — the
assistant is a rule-based NL parser that queries the real artifacts.

Optional: if OPENAI_API_KEY is set, it will use an LLM with a
grounding system prompt — but the offline path works standalone.
"""
import os, re
import pandas as pd
import numpy as np

class RetailAssistant:
    def __init__(self, df: pd.DataFrame, rfm: pd.DataFrame, rules: pd.DataFrame):
        self.df = df
        self.rfm = rfm
        self.rules = rules
        self.customers = set(rfm["Customer ID"].astype(str))
        self.products = set(df["Description"].unique())
        self._llm = None
        if os.getenv("OPENAI_API_KEY"):
            try:
                from openai import OpenAI
                self._llm = OpenAI()
            except Exception:
                self._llm = None

    # ---------- Public API ----------
    def answer(self, question: str) -> dict:
        q = question.strip().lower()
        if not q:
            return {"answer": "Please type a question.", "evidence": None}

        # Route questions by intent
        if self._has_any(q, ["revenue", "sales", "total", "how much"]):
            return self._q_revenue(q)
        if self._has_any(q, ["how many customer", "number of customer", "customer count", "customers do we"]):
            return self._q_customers(q)
        if self._has_any(q, ["best seller", "top product", "best-selling", "most sold", "most popular"]):
            return self._q_top_products(q)
        if self._has_any(q, ["segment", "champion", "loyal", "at risk"]):
            return self._q_segments(q)
        if self._has_any(q, ["recommend", "suggest", "buy together", "also bought"]):
            return self._q_recommend(q)
        if "customer" in q and re.search(r"\d{4,}", q):
            return self._q_customer_detail(q)
        if self._has_any(q, ["country", "where"]):
            return self._q_country(q)
        if self._has_any(q, ["month", "trend", "season"]):
            return self._q_trend()
        if self._llm:
            return self._llm_answer(question)

        return {
            "answer": ("I can answer questions about revenue, customers, "
                       "top products, segments, country sales, monthly trends, "
                       "and product recommendations. Try: "
                       "“What is total revenue?”, “Who are the top segments?”, "
                       "“What products are recommended with <product>?”"),
            "evidence": None,
        }

    # ---------- Intent handlers ----------
    def _q_revenue(self, q):
        if re.search(r"\d{4}", q) and "month" not in q:
            year = re.search(r"(20\d{2})", q).group(1)
            sub = self.df[self.df["InvoiceDate"].dt.year == int(year)]
            val = sub["Revenue"].sum()
            return {"answer": f"Total revenue in {year}: **£{val:,.2f}**",
                    "evidence": f"Sum of Revenue for {len(sub):,} rows in {year}."}
        total = self.df["Revenue"].sum()
        return {"answer": f"Total revenue: **£{total:,.2f}** across {len(self.df):,} transactions.",
                "evidence": "Sum of Quantity × Price on cleaned transactions."}

    def _q_customers(self, q):
        n = self.rfm["Customer ID"].nunique()
        return {"answer": f"The dataset contains **{n:,} unique customers**.",
                "evidence": "Count of distinct Customer IDs in RFM table."}

    def _q_top_products(self, q, n=10):
        m = re.search(r"top\s*(\d+)", q)
        if m: n = int(m.group(1))
        top = (self.df.groupby("Description")["Revenue"].sum()
               .sort_values(ascending=False).head(n).reset_index())
        lines = "\n".join(f"{i+1}. **{r.Description}** — £{r.Revenue:,.0f}"
                          for i, r in top.iterrows())
        return {"answer": f"Top {n} products by revenue:\n\n{lines}",
                "evidence": "Grouped sum of Revenue by Description."}

    def _q_segments(self, q):
        s = self.rfm.groupby("Segment").agg(
            n=("Customer ID", "count"),
            rev=("Monetary", "sum"),
            avg_freq=("Frequency", "mean"),
        ).round(1).reset_index().sort_values("rev", ascending=False)
        lines = "\n".join(
            f"- **{r.Segment}**: {r.n} customers, £{r.rev:,.0f} total revenue, "
            f"avg {r.avg_freq:.1f} orders"
            for r in s.itertuples())
        return {"answer": f"Customer segments:\n\n{lines}",
                "evidence": "K-Means (k=4) on log-transformed RFM, labeled by business rules."}

    def _q_recommend(self, q):
        # Try to find a product mentioned in the question
        product = self._extract_product(q)
        if not product:
            return {"answer": "Which product? e.g. “What is recommended with WHITE HANGING HEART T-LIGHT HOLDER?”",
                    "evidence": None}
        from association_rules import recommend_products
        recs = recommend_products(self.rules, product, top_n=5)
        if recs.empty:
            return {"answer": f"No strong association rules found for **{product}**.",
                    "evidence": "No antecedent rows matched in rules table."}
        lines = "\n".join(
            f"- **{r.Recommended}** (lift={r.lift:.2f}, confidence={r.confidence:.2f})"
            for r in recs.itertuples())
        return {"answer": f"Customers who bought **{product}** also bought:\n\n{lines}",
                "evidence": "Association rules mined with Apriori (min_support=0.02, lift>1.2)."}

    def _q_customer_detail(self, q):
        cid = re.search(r"\d{4,}", q).group(0)
        row = self.rfm[self.rfm["Customer ID"].astype(str) == cid]
        if row.empty:
            return {"answer": f"Customer {cid} not found.", "evidence": None}
        r = row.iloc[0]
        return {"answer": (f"**Customer {cid}** — Segment: **{r.Segment}**\n\n"
                           f"- Recency: {r.Recency} days\n"
                           f"- Frequency: {int(r.Frequency)} orders\n"
                           f"- Monetary: £{r.Monetary:,.2f}"),
                "evidence": "RFM table + cluster assignment."}

    def _q_country(self, q):
        top = (self.df.groupby("Country")["Revenue"].sum()
               .sort_values(ascending=False).head(10).reset_index())
        lines = "\n".join(f"{i+1}. {r.Country} — £{r.Revenue:,.0f}"
                          for i, r in top.iterrows())
        return {"answer": f"Top 10 countries by revenue:\n\n{lines}",
                "evidence": "Grouped revenue by Country."}

    def _q_trend(self):
        m = (self.df.groupby("Month")["Revenue"].sum().reset_index())
        best = m.loc[m["Revenue"].idxmax()]
        worst = m.loc[m["Revenue"].idxmin()]
        return {"answer": (f"Best month: **{best.Month}** (£{best.Revenue:,.0f})  \n"
                           f"Worst month: **{worst.Month}** (£{worst.Revenue:,.0f})"),
                "evidence": "Aggregated revenue per calendar month."}

    # ---------- helpers ----------
    def _has_any(self, q, words): return any(w in q for w in words)

    def _extract_product(self, q):
        q_up = q.upper()
        # find the longest product name contained in the question
        candidates = [p for p in self.products if p.upper() in q_up]
        return max(candidates, key=len) if candidates else None

    def _llm_answer(self, question):
        """Optional LLM path — grounded with a compact data summary."""
        summary = (
            f"Total revenue: £{self.df['Revenue'].sum():,.0f}. "
            f"Customers: {self.rfm['Customer ID'].nunique()}. "
            f"Segments: {self.rfm['Segment'].value_counts().to_dict()}. "
            f"Top 3 products: "
            f"{self.df.groupby('Description')['Revenue'].sum().nlargest(3).to_dict()}."
        )
        try:
            r = self._llm.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system",
                     "content": "You are a retail analyst. Answer using ONLY this evidence: "
                                + summary + " If unknown, say so."},
                    {"role": "user", "content": question},
                ],
                temperature=0,
            )
            return {"answer": r.choices[0].message.content, "evidence": summary}
        except Exception as e:
            return {"answer": f"LLM unavailable ({e}). Try offline questions.",
                    "evidence": None}