from dataclasses import dataclass
from typing import Dict, List
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

@dataclass
class SubsystemOption:
    subsystem: str
    name: str
    utility_score: float
    cost_usd: float
    rack_units: float
    power_watts: float

def solve_constrained_configuration(options: List[SubsystemOption], max_cost_usd: float, max_rack_units: float, max_power_watts: float) -> Dict:
    subsystems = sorted(list({opt.subsystem for opt in options}))
    n = len(options)
    c = -np.array([opt.utility_score for opt in options], dtype=float)
    rows = [
        np.array([opt.cost_usd for opt in options], dtype=float),
        np.array([opt.rack_units for opt in options], dtype=float),
        np.array([opt.power_watts for opt in options], dtype=float),
    ]
    lb = [-np.inf, -np.inf, -np.inf]
    ub = [max_cost_usd, max_rack_units, max_power_watts]
    for sub in subsystems:
        rows.append(np.array([1.0 if opt.subsystem == sub else 0.0 for opt in options], dtype=float))
        lb.append(1.0)
        ub.append(1.0)
    res = milp(c=c, integrality=np.ones(n), bounds=Bounds(np.zeros(n), np.ones(n)), constraints=LinearConstraint(np.vstack(rows), lb, ub))
    if not res.success or res.x is None or res.status != 0:
        return {"feasible": False, "status": int(res.status), "selected": [], "total_utility": 0.0}
    chosen = [options[i] for i, val in enumerate(res.x) if round(val) == 1]
    return {
        "feasible": True, "status": int(res.status),
        "selected": [{"subsystem": o.subsystem, "name": o.name, "utility": o.utility_score} for o in chosen],
        "total_utility": round(sum(o.utility_score for o in chosen), 2),
        "total_cost_usd": round(sum(o.cost_usd for o in chosen), 2),
        "total_rack_units": round(sum(o.rack_units for o in chosen), 2),
        "total_power_watts": round(sum(o.power_watts for o in chosen), 2),
    }
