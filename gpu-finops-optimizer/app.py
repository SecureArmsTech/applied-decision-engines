import os
import sys
import streamlit as st
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from study005_finops_capacity import (
    ClusterBaseline,
    WorkloadPortfolio,
    CommitmentStrategy,
    evaluate_static_finops,
    run_finops_monte_carlo,
)

st.set_page_config(page_title="GPU FinOps Capacity Optimizer", layout="wide")
st.title("GPU FinOps Capacity Optimizer")
st.caption("Illustrative node-capacity model. Set rates and workload mix to match your assumptions; outputs are scenario estimates, not provider quotes or SLA guarantees.")

# --- SIDEBAR: CLUSTER & PRICING INPUTS ---
st.sidebar.header("1. GPU Cluster & Pricing ($/hr)")
peak_nodes = st.sidebar.slider("Peak Cluster Nodes Required", 4, 64, 20, 2)
od_rate = st.sidebar.slider("On-Demand Rate ($/hr/node)", 10.0, 60.0, 32.0, 1.0)
ri_rate = st.sidebar.slider("1-Yr Reserved Rate ($/hr/node)", 5.0, 40.0, 19.5, 0.5)
spot_rate = st.sidebar.slider("Spot Instance Rate ($/hr/node)", 2.0, 25.0, 9.8, 0.2)
sla_pen = st.sidebar.slider("SLA Latency Breach Penalty ($/hr)", 0.0, 500.0, 150.0, 25.0)

# --- WORKLOAD PORTFOLIO ---
st.subheader("2. Workload Mix & SLA Criticality")
c1, c2, c3, c4 = st.columns(4)
with c1:
    t_batch = st.number_input("Batch Training %", 0, 100, 25)
    c_batch = st.slider("Batch Criticality", 0.5, 5.0, 1.5, 0.5)
with c2:
    t_rag = st.number_input("Real-Time Inference %", 0, 100, 45)
    c_rag = st.slider("Inference Criticality", 0.5, 5.0, 3.5, 0.5)
with c3:
    t_burst = st.number_input("Agentic Burst Spikes %", 0, 100, 20)
    c_burst = st.slider("Burst Criticality", 0.5, 5.0, 3.0, 0.5)
with c4:
    t_eval = st.number_input("Staging / Eval %", 0, 100, 10)
    c_eval = st.slider("Eval Criticality", 0.5, 5.0, 1.0, 0.5)

total_t = t_batch + t_rag + t_burst + t_eval
if total_t == 0:
    st.error("Set a nonzero workload mix before running the model.")
    st.stop()
cluster = ClusterBaseline("Illustrative GPU Cluster", peak_nodes, od_rate, ri_rate, spot_rate, sla_pen)
portfolio = WorkloadPortfolio(
    "Production AI Workload",
    [t_batch / total_t, t_rag / total_t, t_burst / total_t, t_eval / total_t],
    [c_batch, c_rag, c_burst, c_eval],
)

strategies = [
    CommitmentStrategy("1. 100% On-Demand Baseline", 0, 0, 0.85),
    CommitmentStrategy("2. Aggressive Spot (0 RI / 80% Spot)", 0, int(peak_nodes * 0.8), 0.35),
    CommitmentStrategy("3. Spot-Heavy Hybrid (20% RI / 60% Spot)", int(peak_nodes * 0.2), int(peak_nodes * 0.6), 0.55),
    CommitmentStrategy("4. Balanced Hybrid (40% RI / 40% Spot)", int(peak_nodes * 0.4), int(peak_nodes * 0.4), 0.75),
    CommitmentStrategy("5. SLA-Safe Hybrid (60% RI / 25% Spot)", int(peak_nodes * 0.6), int(peak_nodes * 0.25), 0.85),
    CommitmentStrategy("6. Heavy Reserved (80% RI / 20% Spot)", int(peak_nodes * 0.8), int(peak_nodes * 0.2), 0.90),
]

static_res = [evaluate_static_finops(cluster, s, portfolio) for s in strategies]
mc_res = run_finops_monte_carlo(cluster, strategies, portfolio, n_trials=10000)

# --- TOP METRICS ---
best_mc = max(mc_res, key=lambda r: r["win_rate_pct"])
od_mc = next(r for r in mc_res if "Baseline" in r["strategy"])
savings_hr = od_mc["expected_hourly_usd"] - best_mc["expected_hourly_usd"]

m1, m2, m3 = st.columns(3)
m1.metric("Most Frequent Objective Winner", best_mc["strategy"].split(". ")[1])
m2.metric("10,000-Trial Win Rate", f"{best_mc['win_rate_pct']:.1f}%", f"${savings_hr:,.2f}/hr saved vs On-Demand")
m3.metric("95th-Percentile Regret", f"{best_mc['p95_regret']:.4f}", help="Normalized objective gap from the best strategy in each simulated trial.")
st.caption("Win rate is the share of trials in which a strategy has the lowest modeled objective. Regret is a normalized model output, not a dollar amount.")

# --- CHARTS ---
col_l, col_r = st.columns(2)
with col_l:
    st.subheader("Expected Hourly Spend vs. 95th-Percentile Tail Spend")
    fig1, ax1 = plt.subplots(figsize=(6.5, 4.2))
    exp_spend = [r["expected_hourly_usd"] for r in mc_res]
    p95_spend = [r["p95_hourly_usd"] for r in mc_res]
    ax1.scatter(exp_spend, p95_spend, s=90, color="#1f77b4")
    for r in mc_res:
        tag = r["strategy"].split(".")[0]
        ax1.annotate(f"#{tag}", (r["expected_hourly_usd"], r["p95_hourly_usd"]), textcoords="offset points", xytext=(0, 8), ha="center", fontweight="bold")
    ax1.set_xlabel("Expected Hourly Spend ($/hr)")
    ax1.set_ylabel("95th-Percentile Tail Spend + SLA Risk ($/hr)")
    ax1.margins(0.15)
    ax1.grid(True, linestyle="--", alpha=0.5)
    st.pyplot(fig1)
    plt.close(fig1)

with col_r:
    st.subheader("10,000-Scenario Win Rate (%)")
    fig2, ax2 = plt.subplots(figsize=(6.5, 4.2))
    mc_sorted = sorted(mc_res, key=lambda r: r["win_rate_pct"])
    ax2.barh([r["strategy"] for r in mc_sorted], [r["win_rate_pct"] for r in mc_sorted], color="#2ca02c")
    ax2.set_xlabel("Win Rate Across 10,000 Traffic & Eviction Trials (%)")
    ax2.grid(True, axis="x", linestyle="--", alpha=0.5)
    st.pyplot(fig2)
    plt.close(fig2)

st.subheader("Stochastic Capacity Breakdown")
st.dataframe(mc_res, use_container_width=True)
