# Applied Decision Engines

**Engineering portfolio by Keenan Schouten** · [LinkedIn](https://www.linkedin.com/in/keenan-schouten-81596a399/)

Decision models for infrastructure choices where cost, capacity, and service risk interact. This repository contains two standalone Python modules with reproducible assumptions, tests, and an interactive interface for the GPU capacity model.

## Modules

### GPU FinOps capacity optimizer — Study-005

Compares reserved, spot, and on-demand capacity under burst demand and spot reclamation. A vectorized 10,000-trial Monte Carlo model reports scenario win rate, expected hourly spend, p95 spend, and p95 regret. Includes a Streamlit interface.

### Constrained subsystem configuration — Study-006

Selects one compute, one network, and one storage option to maximize a utility score under budget, rack-space, and power limits. A SciPy mixed-integer linear program is checked against exhaustive enumeration in the test suite.

## Quick start

Python 3.12 is the tested runtime. Install the model and test dependencies, then run all tests:

~~~bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -v
~~~

To install the dashboard dependencies and launch the GPU model:

~~~bash
python -m pip install -r requirements-ui.txt
streamlit run gpu-finops-optimizer/app.py
~~~

## Scope

Outputs depend on illustrative inputs and modeled distributions. They are decision-support scenarios, not cloud-provider quotes, GPU performance benchmarks, or contractual SLA guarantees. Each module documents its assumptions and limits.
