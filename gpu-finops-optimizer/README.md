# GPU FinOps Capacity Optimizer

Study-005 compares reserved, spot, and on-demand commitments for a node-based GPU infrastructure workload.

## Model

The vectorized simulation samples demand, spot reclamation, and workload mix; scores each commitment strategy with normalized hourly spend plus weighted waste, eviction, SLA, spillover, and provisioning-latency terms. For each trial, the strategy with the lowest objective is the winner. The summary reports win rate, expected hourly spend, p95 hourly spend including modeled penalties, and p95 normalized regret.

The fixed random seed makes the reference scenario reproducible. The Streamlit interface exposes peak-node scale, per-node rates, SLA penalty, workload shares, and criticality.

## Run

From the repository root:

~~~bash
python -m unittest discover -s tests -p 'test_study005.py' -v
streamlit run gpu-finops-optimizer/app.py
~~~

See EXECUTIVE_BRIEF.md for the reference scenario and its results.

## Assumptions and limits

The reference settings are illustrative, not provider price data. Demand uses a clipped lognormal multiplier; spot reclamation is modeled as an 18% event that removes 60% of the targeted spot pool; workload-mix variation uses a Dirichlet distribution. Risk weights and SLA penalties are modeling inputs, not empirically calibrated guarantees. The model compares node-equivalent hourly capacity; it does not model GPU throughput, memory bandwidth, network topology, provider-specific reservation terms, or regional failure behavior.

Win rate and p95 regret answer different questions. The default ranking is by scenario win rate; the strategy with the lowest p95 regret may differ. Choose based on the risk objective and assumptions that matter to the deployment.
