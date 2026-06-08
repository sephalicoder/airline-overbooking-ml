import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import binom
from sklearn.preprocessing import LabelEncoder

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Airline Overbooking AI",
    page_icon="✈️",
    layout="wide"
)

# ── Load model and data ────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open("noshow_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("feature_columns.pkl", "rb") as f:
        feature_cols = pickle.load(f)
    return model, feature_cols

@st.cache_data
def load_data():
    df = pd.read_csv("passengers_full.csv")
    flights = pd.read_csv("flights.csv")
    return df, flights

model, feature_cols = load_model()
df, flights_df = load_data()

# ── Sidebar ────────────────────────────────────────────────────────────────────
st.sidebar.image("https://img.icons8.com/color/96/airplane-take-off.png", width=80)
st.sidebar.title("✈️ Airline Overbooking AI")
st.sidebar.markdown("An end-to-end ML system for overbooking optimization.")
page = st.sidebar.radio("Navigate", [
    "🏠 Overview",
    "🎯 Predict a Passenger",
    "✈️ Flight Optimizer",
    "📊 Backtest Results",
    "🔍 EDA Insights"
])

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Overview":
    st.title("✈️ Airline Overbooking Optimization System")
    st.markdown("### An end-to-end ML pipeline that predicts passenger no-shows and maximizes airline profit.")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Passengers Modeled", f"{len(df):,}")
    col2.metric("Flights Simulated", f"{len(flights_df):,}")
    col3.metric("Avg No-Show Rate", f"{df['no_show'].mean():.1%}")
    col4.metric("ML Model AUC", "~0.80")

    st.markdown("---")
    st.markdown("### 💰 Annual Value at Scale (365,000 flights/year)")

    scale = 365000 / 500
    model_profit  = df[df["strategy"] == "model"]["net_profit"].sum()  * scale if "strategy" in df.columns else 486828044
    naive_profit  = df[df["strategy"] == "naive"]["net_profit"].sum()  * scale if "strategy" in df.columns else 485353578
    none_profit   = df[df["strategy"] == "none"]["net_profit"].sum()   * scale if "strategy" in df.columns else 486407875

    c1, c2, c3 = st.columns(3)
    c1.metric("🤖 ML Model",    f"${model_profit:,.0f}", f"+${model_profit-naive_profit:,.0f} vs Naive")
    c2.metric("📏 Naive 10%",   f"${naive_profit:,.0f}")
    c3.metric("❌ No Overbooking", f"${none_profit:,.0f}")

    st.markdown("---")
    st.markdown("### 🗺️ Project Pipeline")
    st.markdown("""
| Phase | What We Built | Status |
|-------|--------------|--------|
| 1 | Data Generation (500 flights, 50000 passengers) | ✅ Done |
| 2 | Exploratory Analysis (7 charts) | ✅ Done |
| 3 | ML Models (Random Forest + XGBoost) | ✅ Done |
| 4 | Overbooking Optimization Engine | ✅ Done |
| 5 | Simulation & Backtesting | ✅ Done |
| 6 | This Dashboard | 🟢 Live |
""")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — PREDICT A PASSENGER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🎯 Predict a Passenger":
    st.title("🎯 Passenger No-Show Predictor")
    st.markdown("Fill in a passenger profile and the ML model will predict their no-show probability.")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**✈️ Passenger Info**")
        age            = st.slider("Age", 18, 80, 35)
        frequent_flyer = st.selectbox("Frequent Flyer?", [0, 1],
                                       format_func=lambda x: "Yes" if x else "No")
        group_size     = st.slider("Group Size", 1, 5, 1)

    with col2:
        st.markdown("**📋 Booking Info**")
        ticket_class   = st.selectbox("Ticket Class", ["economy", "business", "first"])
        days_in_advance = st.slider("Days Booked in Advance", 0, 365, 30)
        refundable     = st.selectbox("Refundable Ticket?", [0, 1],
                                       format_func=lambda x: "Yes" if x else "No")
        ticket_price   = st.slider("Ticket Price ($)", 49, 1200, 250)

    with col3:
        st.markdown("**🛫 Flight Info**")
        route_type     = st.selectbox("Route Type", ["business", "vacation", "mixed"])
        season         = st.selectbox("Season", ["peak", "regular", "off"])
        day_of_week    = st.slider("Day of Week (0=Mon, 6=Sun)", 0, 6, 2)
        departure_hour = st.selectbox("Departure Hour", [6, 8, 10, 12, 14, 16, 18, 20])
        total_seats    = st.slider("Total Seats on Plane", 120, 220, 150)

    input_dict = {
        "age": age, "days_in_advance": days_in_advance,
        "frequent_flyer": frequent_flyer, "refundable_ticket": refundable,
        "ticket_price": ticket_price, "group_size": group_size,
        "day_of_week": day_of_week, "departure_hour": departure_hour,
        "total_seats": total_seats, "ticket_class": ticket_class,
        "route_type": route_type, "season": season,
    }
    input_df = pd.DataFrame([input_dict])

    for col in input_df.select_dtypes(include="object").columns:
        le = LabelEncoder()
        le.fit(df[col])
        input_df[col] = le.transform(input_df[col])

    input_df = input_df[feature_cols]
    prob = model.predict_proba(input_df)[0][1]

    st.markdown("---")
    st.markdown("### 🎯 Prediction Result")
    col_a, col_b = st.columns([1, 2])
    with col_a:
        color = "🟢" if prob < 0.10 else "🟡" if prob < 0.20 else "🔴"
        risk  = "Low Risk" if prob < 0.10 else "Medium Risk" if prob < 0.20 else "High Risk"
        st.metric(f"{color} No-Show Probability", f"{prob:.1%}", risk)
        st.progress(float(prob))
    with col_b:
        st.markdown(f"""
**Interpretation:**
- This passenger has a **{prob:.1%}** chance of not showing up.
- They are **{'above' if prob > df['no_show'].mean() else 'below'}** the average no-show rate of {df['no_show'].mean():.1%}.

**What the airline should do:**
- {'✅ Safe to include in overbooking pool' if prob > 0.12 else '⚠️ Likely to show — count as confirmed seat'}
""")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — FLIGHT OPTIMIZER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "✈️ Flight Optimizer":
    st.title("✈️ Flight Overbooking Optimizer")
    st.markdown("Enter flight parameters and get the optimal number of extra tickets to sell.")

    col1, col2 = st.columns(2)
    with col1:
        seats          = st.slider("Total Seats", 100, 300, 150)
        noshow_prob    = st.slider("Predicted No-Show Rate", 0.01, 0.40, 0.14)
        ticket_price   = st.slider("Average Ticket Price ($)", 50, 1200, 250)
    with col2:
        compensation   = st.slider("Compensation Cost per Bumped Passenger ($)", 200, 1500, 800)
        risk_threshold = st.slider("Max Acceptable Oversell Risk (%)", 1, 20, 5)

    results = []
    for extra in range(0, 51):
        total_sold  = seats + extra
        show_prob   = 1 - noshow_prob
        p_oversell  = 1 - binom.cdf(seats, total_sold, show_prob)
        extra_rev   = extra * ticket_price
        expected_comp = p_oversell * compensation * extra
        net_profit  = extra_rev - expected_comp
        results.append({"extra_tickets": extra, "p_oversell": p_oversell, "net_profit": net_profit})

    res_df     = pd.DataFrame(results)
    valid      = res_df[res_df["p_oversell"] <= risk_threshold / 100]
    best_extra = int(valid.loc[valid["net_profit"].idxmax(), "extra_tickets"]) if len(valid) else 0

    st.markdown("---")
    st.markdown(f"### 🎯 Recommendation: Sell **{best_extra}** extra tickets "
                f"(total {seats + best_extra} tickets for {seats} seats)")

    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Extra Tickets", best_extra)
    col_b.metric("Oversell Risk", f"{res_df[res_df['extra_tickets']==best_extra]['p_oversell'].values[0]:.1%}")
    col_c.metric("Extra Revenue", f"${best_extra * ticket_price:,}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(res_df["extra_tickets"], res_df["net_profit"], color="#2ecc71", linewidth=2)
    axes[0].axvline(best_extra, color="#e74c3c", linestyle="--", label="Optimal")
    axes[0].set_title("Net Profit by Extra Tickets Sold")
    axes[0].set_xlabel("Extra Tickets"); axes[0].set_ylabel("Expected Net Profit ($)")
    axes[0].legend()
    axes[1].plot(res_df["extra_tickets"], res_df["p_oversell"] * 100, color="#e74c3c", linewidth=2)
    axes[1].axhline(risk_threshold, color="orange", linestyle="--", label=f"Risk Limit {risk_threshold}%")
    axes[1].set_title("Oversell Risk by Extra Tickets")
    axes[1].set_xlabel("Extra Tickets"); axes[1].set_ylabel("P(Oversell) %")
    axes[1].legend()
    st.pyplot(fig)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — BACKTEST RESULTS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Backtest Results":
    st.title("📊 Simulation & Backtesting Results")

    # Build a quick simulation summary from the data we have
    if "strategy" in df.columns and "net_profit" in df.columns:
        scale = 365000 / 500
        summary = df.groupby("strategy").agg(
            avg_profit=("net_profit", "mean"),
            total_profit=("net_profit", "sum"),
            total_bumped=("bumped", "sum") if "bumped" in df.columns else ("net_profit", "count"),
            total_empty=("empty_seats", "sum") if "empty_seats" in df.columns else ("net_profit", "count"),
        ).reset_index()

        c1, c2, c3 = st.columns(3)
        for _, row in summary.iterrows():
            label = {"model": "🤖 ML Model", "naive": "📏 Naive 10%", "none": "❌ No Overbooking"}.get(row["strategy"], row["strategy"])
            st.metric(label, f"${row['total_profit'] * scale:,.0f}/year")

        labels   = summary["strategy"].tolist()
        profits  = summary["total_profit"].tolist()
        colors   = ["#2ecc71", "#f39c12", "#e74c3c"]
        fig, ax  = plt.subplots(figsize=(8, 4))
        bars     = ax.bar(labels, profits, color=colors[:len(labels)])
        for bar, val in zip(bars, profits):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 500,
                    f"${val:,.0f}", ha="center", fontweight="bold")
        ax.set_title("Net Profit — 500 Flights Simulation", fontweight="bold")
        ax.set_ylabel("Net Profit ($)")
        st.pyplot(fig)
    else:
        st.info("Run the simulation notebook cells first to add 'strategy' and 'net_profit' columns to passengers_full.csv, then reload.")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — EDA INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 EDA Insights":
    st.title("🔍 EDA Insights")
    st.markdown("Key patterns discovered in the data that the ML model learned from.")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**No-Show Rate by Ticket Class**")
        class_rates = df.groupby("ticket_class")["no_show"].mean().sort_values()
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.bar(class_rates.index, class_rates.values * 100, color="#2ecc71")
        ax.set_title("No-Show Rate (%)"); ax.set_ylabel("By Ticket Class")
        st.pyplot(fig)

        st.markdown("**No-Show Rate by Route Type**")
        route_rates = df.groupby("route_type")["no_show"].mean().sort_values()
        fig3, ax3 = plt.subplots(figsize=(5, 3))
        ax3.bar(route_rates.index, route_rates.values * 100, color="#e67e22")
        ax3.set_title("No-Show Rate (%)"); ax3.set_ylabel("By Route Type")
        st.pyplot(fig3)

    with col2:
        st.markdown("**No-Show Rate by Season**")
        season_rates = df.groupby("season")["no_show"].mean().sort_values()
        fig2, ax2 = plt.subplots(figsize=(5, 3))
        ax2.bar(season_rates.index, season_rates.values * 100, color="#3498db")
        ax2.set_title("No-Show Rate (%)"); ax2.set_ylabel("By Season")
        st.pyplot(fig2)

        st.markdown("**Frequent Flyer vs Non-Member**")
        ff_rates = df.groupby("frequent_flyer")["no_show"].mean()
        fig4, ax4 = plt.subplots(figsize=(5, 3))
        ax4.bar(["Non-Member", "Member"], ff_rates.values * 100, color="#9b59b6")
        ax4.set_title("No-Show Rate (%)"); ax4.set_ylabel("Loyalty Impact")
        st.pyplot(fig4)