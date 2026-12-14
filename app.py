"""Smart Retail & Customer Intelligence System — deployed app."""
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from rfm_segmentation import segment_summary, top_customers
from association_rules import recommend_products
from assistant import RetailAssistant
from what_if import WhatIfSimulator

# ---------------- Page config ----------------
st.set_page_config(page_title="Smart Retail System",
                   page_icon="🛒", layout="wide")

# ---------------- Load artifacts (cached) ----------------
@st.cache_resource
def load_everything():
    df       = pd.read_parquet("data/clean.parquet")
    rfm      = pd.read_parquet("data/rfm.parquet")
    rules    = joblib.load("models/rules.pkl")
    products = pd.read_parquet("data/top_products.parquet")
    km       = joblib.load("models/kmeans.pkl")
    scaler   = joblib.load("models/scaler.pkl")
    return df, rfm, rules, products, km, scaler

df, rfm, rules, top_prod, km, scaler = load_everything()
assistant = RetailAssistant(df, rfm, rules)
simulator = WhatIfSimulator(rfm, scaler, km)

# ---------------- Sidebar ----------------
st.sidebar.title("🛒 Smart Retail System")
page = st.sidebar.radio(
    "Navigate",
    ["📊 Dashboard", "👥 Customer Segments",
     "🔗 Product Recommendations", "🤖 AI Assistant (Bonus 1)",
     "🎛️ What-If Simulator (Bonus 2)"],
)

# =========================================================
# PAGE 1 — Dashboard
# =========================================================
if page == "📊 Dashboard":
    st.title("📊 Sales Analytics Dashboard")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Revenue",   f"£{df['Revenue'].sum():,.0f}")
    c2.metric("Customers",       f"{rfm['Customer ID'].nunique():,}")
    c3.metric("Transactions",    f"{df['Invoice'].nunique():,}")
    c4.metric("Countries",       f"{df['Country'].nunique()}")

    # Revenue by month
    monthly = df.groupby("Month")["Revenue"].sum().reset_index()
    st.plotly_chart(
        px.line(monthly, x="Month", y="Revenue", markers=True,
                title="Monthly Revenue Trend"),
        use_container_width=True,
    )

    col_a, col_b = st.columns(2)
    with col_a:
        top = (df.groupby("Description")["Revenue"].sum()
                 .nlargest(10).reset_index())
        st.plotly_chart(
            px.bar(top, x="Revenue", y="Description", orientation="h",
                   title="Top 10 Products by Revenue"),
            use_container_width=True,
        )
    with col_b:
        ctry = (df.groupby("Country")["Revenue"].sum()
                  .nlargest(10).reset_index())
        st.plotly_chart(
            px.bar(ctry, x="Revenue", y="Country", orientation="h",
                   title="Top 10 Countries by Revenue"),
            use_container_width=True,
        )

# =========================================================
# PAGE 2 — Segments
# =========================================================
elif page == "👥 Customer Segments":
    st.title("👥 Customer Segments (RFM + K-Means)")

    summary = segment_summary(rfm)
    st.dataframe(summary, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(
            px.pie(summary, names="Segment", values="Customers",
                   title="Customers per Segment"),
            use_container_width=True)
    with col2:
        st.plotly_chart(
            px.bar(summary, x="Segment", y="Pct_Revenue",
                   title="% of Revenue by Segment"),
            use_container_width=True)

    # 3D scatter of RFM
    st.subheader("RFM space")
    fig = px.scatter_3d(
        rfm.sample(min(2000, len(rfm))),
        x="R_log", y="F_log", z="M_log",
        color="Segment", opacity=0.6,
        title="Customer distribution in log-RFM space",
    )
    st.plotly_chart(fig, use_container_width=True)

# =========================================================
# PAGE 3 — Recommendations
# =========================================================
elif page == "🔗 Product Recommendations":
    st.title("🔗 Product Recommendations (Association Rules)")

    choices = sorted(top_prod["Description"].tolist())
    product = st.selectbox("Select a product", choices)

    if product:
        recs = recommend_products(rules, product, top_n=8)
        if recs.empty:
            st.warning("No strong association rules found for this product.")
        else:
            st.success(f"Products frequently bought with **{product}**")
            st.dataframe(recs, use_container_width=True)
            st.plotly_chart(
                px.bar(recs, x="lift", y="Recommended", orientation="h",
                       title="Recommended items by lift"),
                use_container_width=True)

# =========================================================
# PAGE 4 — AI Assistant (Bonus Task 1)
# =========================================================
elif page == "🤖 AI Assistant (Bonus 1)":
    st.title("🤖 Smart Data Mining Assistant")
    st.caption("Ask natural-language questions grounded in the real data & models.")

    examples = [
        "What is the total revenue?",
        "How many customers do we have?",
        "Who are the top segments by revenue?",
        "What are the top 5 best-selling products?",
        "Show top 10 countries by revenue",
        "What products are recommended with WHITE HANGING HEART T-LIGHT HOLDER?",
        "Tell me about customer 17850",
        "What is the best month by revenue?",
    ]
    st.write("**Try one of these:**", " · ".join(f"`{e}`" for e in examples))

    if "chat" not in st.session_state:
        st.session_state.chat = []

    q = st.chat_input("Ask a question about your retail data…")
    if q:
        st.session_state.chat.append(("user", q))
        ans = assistant.answer(q)
        st.session_state.chat.append(("assistant", ans))

    for role, msg in st.session_state.chat:
        with st.chat_message(role):
            if role == "user":
                st.write(msg)
            else:
                st.markdown(msg["answer"])
                if msg.get("evidence"):
                    with st.expander("📎 Evidence"):
                        st.caption(msg["evidence"])

# =========================================================
# PAGE 5 — What-If (Bonus Task 2)
# =========================================================
elif page == "🎛️ What-If Simulator (Bonus 2)":
    st.title("🎛️ What-If Analysis")
    tab1, tab2 = st.tabs(["Customer Segment Simulator",
                          "Recommendation Threshold Simulator"])

    # ---------- Tab 1: Customer RFM what-if ----------
    with tab1:
        st.subheader("Change a customer's RFM and see the resulting segment")
        col1, col2, col3 = st.columns(3)
        recency    = col1.slider("Recency (days since last purchase)", 0, 400, 60)
        frequency  = col2.slider("Frequency (number of orders)", 1, 200, 5)
        monetary   = col3.slider("Monetary (£ total spend)", 0, 50000, 1500, step=100)

        base = {"recency": recency, "frequency": frequency, "monetary": monetary}

        # Baseline comparison: a "reference" customer
        ref = {"recency": 200, "frequency": 2, "monetary": 300}
        result = simulator.compare_customers(ref, base)

        c1, c2, c3 = st.columns(3)
        c1.metric("Original Segment", result["original"]["segment"])
        c2.metric("New Segment",      result["modified"]["segment"])
        c3.metric("Changed?",         "✅ Yes" if result["changed"] else "❌ No")

        st.info(
            "**Interpretation:** the model re-runs K-Means on the log-scaled RFM "
            "features. If the new point lands in a different cluster it is "
            "re-labeled using the majority business label of that cluster. "
            "*This is a model prediction, not a causal claim.*"
        )

        # visualize position vs all customers
        sample = rfm.sample(min(1500, len(rfm)))
        fig = px.scatter(
            sample, x="F_log", y="M_log", color="Segment", opacity=0.35,
            title="Your point (star) vs all customers",
        )
        fig.add_scatter(
            x=[np.log1p(frequency)], y=[np.log1p(monetary)],
            mode="markers", marker=dict(size=20, symbol="star", color="red"),
            name="Your customer",
        )
        st.plotly_chart(fig, use_container_width=True)

    # ---------- Tab 2: Recommendation threshold ----------
    with tab2:
        st.subheader("How does min-lift filtering change recommendations?")
        prod = st.selectbox("Product", sorted(top_prod["Description"].tolist()),
                            key="whatif_prod")
        min_lift = st.slider("Minimum lift threshold", 1.0, 5.0, 1.5, 0.1)
        impact = simulator.recommendation_impact(rules, prod, min_lift)
        if impact.empty:
            st.warning("No rules for this product.")
        else:
            st.dataframe(impact, use_container_width=True)
            st.info(
                "Raising **min_lift** keeps only stronger associations, so the "
                "recommendation list becomes shorter but more reliable. "
                "Lowering it surfaces more, weaker rules."
            )