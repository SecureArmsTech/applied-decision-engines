import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gpu-finops-optimizer"))

from study005_finops_capacity import (
    ClusterBaseline,
    CommitmentStrategy,
    WorkloadPortfolio,
    evaluate_static_finops,
    run_finops_monte_carlo,
)


class TestGpuFinopsOptimizer(unittest.TestCase):
    def setUp(self):
        self.cluster = ClusterBaseline(
            "Illustrative GPU Cluster", 20, 32.0, 19.5, 9.8, 150.0
        )
        self.portfolio = WorkloadPortfolio(
            "Illustrative workload",
            [0.25, 0.45, 0.20, 0.10],
            [1.5, 3.5, 3.0, 1.0],
        )
        self.strategies = [
            CommitmentStrategy("On-demand baseline", 0, 0, 0.85),
            CommitmentStrategy("Aggressive spot", 0, 16, 0.35),
            CommitmentStrategy("Spot-heavy hybrid", 4, 12, 0.55),
            CommitmentStrategy("Balanced hybrid", 8, 8, 0.75),
            CommitmentStrategy("SLA-safe hybrid", 12, 5, 0.85),
            CommitmentStrategy("Heavy reserved", 16, 4, 0.90),
        ]

    def test_on_demand_baseline_has_zero_savings(self):
        result = evaluate_static_finops(
            self.cluster, self.strategies[0], self.portfolio
        )
        self.assertEqual(result["savings_vs_ondemand_pct"], 0.0)

    def test_workload_risk_weights_are_normalized(self):
        weights = self.portfolio.compute_risk_weights()
        self.assertEqual(weights.shape, (5,))
        self.assertTrue(np.all(np.isfinite(weights)))
        self.assertAlmostEqual(float(np.sum(weights)), 1.0, places=12)

    def test_monte_carlo_invariants_and_seed_reproducibility(self):
        first = run_finops_monte_carlo(
            self.cluster, self.strategies, self.portfolio, n_trials=1000, seed=42
        )
        second = run_finops_monte_carlo(
            self.cluster, self.strategies, self.portfolio, n_trials=1000, seed=42
        )
        self.assertEqual(first, second)
        self.assertAlmostEqual(
            sum(row["win_rate_pct"] for row in first), 100.0, places=1
        )
        for row in first:
            self.assertGreaterEqual(row["p95_regret"], 0.0)
            self.assertGreaterEqual(row["p95_hourly_usd"], 0.0)

    def test_published_reference_scenario(self):
        rows = run_finops_monte_carlo(
            self.cluster, self.strategies, self.portfolio, n_trials=10000, seed=42
        )
        by_name = {row["strategy"]: row for row in rows}
        self.assertEqual(
            by_name["Aggressive spot"],
            {
                "strategy": "Aggressive spot",
                "win_rate_pct": 66.8,
                "expected_hourly_usd": 218.11,
                "p95_hourly_usd": 612.71,
                "p95_regret": 0.7846,
            },
        )
        self.assertEqual(
            by_name["Balanced hybrid"]["p95_regret"],
            0.4598,
        )


if __name__ == "__main__":
    unittest.main()
