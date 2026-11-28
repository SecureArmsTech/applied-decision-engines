from dataclasses import dataclass
from typing import Dict, List
import numpy as np


@dataclass
class ClusterBaseline:
    name: str
    peak_nodes_required: int
    ondemand_rate_hr: float
    reserved_1yr_rate_hr: float
    spot_rate_hr: float
    sla_breach_penalty_hr: float


@dataclass
class WorkloadPortfolio:
    name: str
    time_splits: List[float]
    criticality: List[float]

    def compute_risk_weights(self) -> np.ndarray:
        k_workload = np.array([
            [0.80, 0.05, 0.05, 0.05, 0.05],  # Batch Training (cost-sensitive, eviction-tolerant)
            [0.10, 0.25, 0.45, 0.15, 0.05],  # Real-Time Inference (strict p99 SLA)
            [0.05, 0.20, 0.25, 0.40, 0.10],  # Agentic Burst Traffic (spillover-sensitive)
            [0.40, 0.30, 0.10, 0.10, 0.10],  # Staging / Eval
        ])
        raw = np.array(self.time_splits) * np.array(self.criticality)
        p_role = raw / np.sum(raw)
        return p_role @ k_workload


@dataclass
class CommitmentStrategy:
    name: str
    reserved_nodes: int
    spot_target_nodes: int
    provision_latency_score: float  # 0.0 (slow cold-start) to 1.0 (warm pool)


def evaluate_static_finops(
    cluster: ClusterBaseline,
    strategy: CommitmentStrategy,
    portfolio: WorkloadPortfolio,
    nominal_utilization: float = 0.65,
) -> Dict:
    w_waste, w_evict, w_sla, w_spill, w_lag = portfolio.compute_risk_weights()
    active_demand = cluster.peak_nodes_required * nominal_utilization

    fixed_cost_hr = strategy.reserved_nodes * cluster.reserved_1yr_rate_hr
    idle_nodes = max(0.0, strategy.reserved_nodes - active_demand)
    remaining_demand = max(0.0, active_demand - strategy.reserved_nodes)

    spot_used = min(remaining_demand, float(strategy.spot_target_nodes))
    ondemand_used = max(0.0, remaining_demand - spot_used)

    total_hourly_cost = (
        fixed_cost_hr
        + spot_used * cluster.spot_rate_hr
        + ondemand_used * cluster.ondemand_rate_hr
    )
    baseline_ondemand_cost = active_demand * cluster.ondemand_rate_hr

    cost_waste = w_waste * (idle_nodes / max(1.0, cluster.peak_nodes_required))
    cost_evict = w_evict * (spot_used / max(1.0, cluster.peak_nodes_required))
    cost_spill = w_spill * (ondemand_used / max(1.0, cluster.peak_nodes_required))
    cost_sla = w_sla * (1.0 - strategy.provision_latency_score) * (spot_used / max(1.0, cluster.peak_nodes_required))

    j_total = (total_hourly_cost / max(1.0, baseline_ondemand_cost)) + cost_waste + cost_evict + cost_spill + cost_sla - 0.10 * w_lag * strategy.provision_latency_score

    return {
        "strategy": strategy.name,
        "reserved_nodes": strategy.reserved_nodes,
        "spot_nodes": strategy.spot_target_nodes,
        "nominal_hourly_usd": round(total_hourly_cost, 2),
        "savings_vs_ondemand_pct": round((1.0 - total_hourly_cost / max(0.01, baseline_ondemand_cost)) * 100.0, 1),
        "J_total": round(j_total, 4),
    }


def run_finops_monte_carlo(
    cluster: ClusterBaseline,
    strategies: List[CommitmentStrategy],
    portfolio: WorkloadPortfolio,
    n_trials: int = 10000,
    seed: int = 42,
) -> List[Dict]:
    rng = np.random.default_rng(seed)

    # Stochastic demand multiplier (normal load + right-skewed agentic traffic spikes)
    demand_mult = np.clip(rng.lognormal(mean=-0.45, sigma=0.45, size=n_trials), 0.25, 2.2)
    active_demand = cluster.peak_nodes_required * demand_mult

    # Stochastic spot reclamation event (18% probability of 60% spot pool eviction)
    spot_reclaimed = rng.binomial(1, 0.18, size=n_trials)

    # Stochastic workload mix jitter
    base_raw = np.array(portfolio.time_splits) * np.array(portfolio.criticality)
    alpha = (base_raw / np.sum(base_raw)) * 25.0
    p_samples = rng.dirichlet(alpha, size=n_trials)
    k_workload = np.array([
        [0.80, 0.05, 0.05, 0.05, 0.05],
        [0.10, 0.25, 0.45, 0.15, 0.05],
        [0.05, 0.20, 0.25, 0.40, 0.10],
        [0.40, 0.30, 0.10, 0.10, 0.10],
    ])
    w_samples = p_samples @ k_workload

    costs = np.zeros((n_trials, len(strategies)))
    hourly_spend = np.zeros((n_trials, len(strategies)))

    for idx, strat in enumerate(strategies):
        fixed_hr = strat.reserved_nodes * cluster.reserved_1yr_rate_hr
        idle_nodes = np.maximum(0.0, strat.reserved_nodes - active_demand)
        rem_demand = np.maximum(0.0, active_demand - strat.reserved_nodes)

        available_spot = strat.spot_target_nodes * np.where(spot_reclaimed == 1, 0.4, 1.0)
        spot_used = np.minimum(rem_demand, available_spot)
        ondemand_used = np.maximum(0.0, rem_demand - spot_used)

        # SLA breach occurs if spot is reclaimed during high real-time demand on low-warmth pools
        sla_breach = (spot_reclaimed == 1) & (rem_demand > available_spot) & (strat.provision_latency_score < 0.7)
        penalty_hr = np.where(sla_breach, cluster.sla_breach_penalty_hr * (1.0 - strat.provision_latency_score), 0.0)

        spend = fixed_hr + spot_used * cluster.spot_rate_hr + ondemand_used * cluster.ondemand_rate_hr + penalty_hr
        hourly_spend[:, idx] = spend

        baseline_od = np.maximum(1.0, active_demand * cluster.ondemand_rate_hr)
        norm_spend = spend / baseline_od
        risk_term = (
            w_samples[:, 0] * (idle_nodes / cluster.peak_nodes_required)
            + w_samples[:, 1] * (spot_used / cluster.peak_nodes_required)
            + w_samples[:, 2] * np.where(sla_breach, 1.0, 0.0)
            + w_samples[:, 3] * (ondemand_used / cluster.peak_nodes_required)
            - 0.10 * w_samples[:, 4] * strat.provision_latency_score
        )
        costs[:, idx] = norm_spend + risk_term

    best_per_trial = np.min(costs, axis=1, keepdims=True)
    regret = costs - best_per_trial
    winners = np.argmin(costs, axis=1)

    summary = []
    for idx, strat in enumerate(strategies):
        summary.append({
            "strategy": strat.name,
            "win_rate_pct": round(float(np.mean(winners == idx) * 100.0), 1),
            "expected_hourly_usd": round(float(np.mean(hourly_spend[:, idx])), 2),
            "p95_hourly_usd": round(float(np.percentile(hourly_spend[:, idx], 95)), 2),
            "p95_regret": round(float(np.percentile(regret[:, idx], 95)), 4),
        })

    return sorted(summary, key=lambda x: (-x["win_rate_pct"], x["p95_regret"]))
