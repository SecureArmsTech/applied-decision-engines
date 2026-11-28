# Constrained Subsystem Configuration — Study-006

## Model

The solver selects exactly one option from each subsystem category (compute, network, and storage). A binary decision variable represents each option. The objective maximizes the sum of utility scores subject to three upper bounds: total cost, rack units, and power draw. The implementation uses scipy.optimize.milp.

## Verification

The unit suite compares the MILP objective with an independently enumerated feasible combination set for four budget configurations, then checks an infeasible budget case.

From the repository root:

~~~bash
python -m unittest discover -s tests -p 'test_study006.py' -v
~~~

## Assumptions and limits

Option costs, utility scores, rack units, and power values are illustrative inputs. Utility is additive, and the model requires exactly one selection per represented subsystem. The solver does not estimate real-world component performance, compatibility, lead times, or vendor pricing.
