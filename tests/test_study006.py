import itertools
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "subsystem-knapsack-milp"))

from study006_milp_knapsack import SubsystemOption, solve_constrained_configuration


class TestSubsystemKnapsackMilp(unittest.TestCase):
    def setUp(self):
        self.catalog = [
            SubsystemOption("Compute", "Standard Compute Node", 60.0, 4000.0, 2.0, 450.0),
            SubsystemOption("Compute", "Mid-Tier Dual-GPU Node", 78.0, 7500.0, 3.0, 800.0),
            SubsystemOption("Compute", "High-Density 8xGPU Node", 95.0, 12000.0, 4.0, 1200.0),
            SubsystemOption("Network", "25GbE Dual-Port NIC", 50.0, 500.0, 1.0, 40.0),
            SubsystemOption("Network", "100GbE RoCEv2 NIC", 74.0, 1800.0, 1.0, 75.0),
            SubsystemOption("Network", "400GbE InfiniBand NDR", 92.0, 3500.0, 1.0, 110.0),
            SubsystemOption("Storage", "Enterprise SATA NVMe", 55.0, 800.0, 1.0, 35.0),
            SubsystemOption("Storage", "Dual-Port U.3 NVMe", 76.0, 1700.0, 1.0, 55.0),
            SubsystemOption("Storage", "Gen5 Parallel NVMe Array", 90.0, 2800.0, 2.0, 85.0),
        ]

    def _exhaustive_oracle(self, max_cost, max_rack, max_power):
        by_subsystem = {}
        for option in self.catalog:
            by_subsystem.setdefault(option.subsystem, []).append(option)
        feasible = []
        for choice in itertools.product(*by_subsystem.values()):
            total_cost = sum(item.cost_usd for item in choice)
            total_rack = sum(item.rack_units for item in choice)
            total_power = sum(item.power_watts for item in choice)
            if (
                total_cost <= max_cost
                and total_rack <= max_rack
                and total_power <= max_power
            ):
                feasible.append(sum(item.utility_score for item in choice))
        return round(max(feasible, default=0.0), 2)

    def test_milp_matches_exhaustive_enumeration(self):
        budgets = [
            (10000.0, 10.0, 2000.0),
            (13000.0, 6.0, 1100.0),
            (18500.0, 8.0, 1500.0),
            (6000.0, 4.0, 600.0),
        ]
        for max_cost, max_rack, max_power in budgets:
            with self.subTest(
                cost=max_cost, rack=max_rack, power=max_power
            ):
                solution = solve_constrained_configuration(
                    self.catalog, max_cost, max_rack, max_power
                )
                self.assertTrue(solution["feasible"])
                self.assertEqual(
                    solution["total_utility"],
                    self._exhaustive_oracle(max_cost, max_rack, max_power),
                )
                self.assertLessEqual(solution["total_cost_usd"], max_cost)
                self.assertLessEqual(solution["total_rack_units"], max_rack)
                self.assertLessEqual(solution["total_power_watts"], max_power)
                self.assertEqual(len(solution["selected"]), 3)

    def test_infeasible_budget_is_reported(self):
        solution = solve_constrained_configuration(
            self.catalog, 1000.0, 10.0, 2000.0
        )
        self.assertFalse(solution["feasible"])
        self.assertEqual(solution["selected"], [])

if __name__ == "__main__":
    unittest.main()
