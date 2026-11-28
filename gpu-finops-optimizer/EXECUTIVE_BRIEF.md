# Executive Brief: GPU Capacity and SLA Risk

## Decision problem

GPU infrastructure teams balance fixed reserved capacity, lower-priced spot capacity, and flexible on-demand capacity. Demand bursts and spot reclamation can turn nominal savings into idle spend, spillover cost, or SLA penalties. This model makes those tradeoffs explicit.

## Method

Study-005 evaluates six commitment strategies over 10,000 vectorized trials with a fixed seed. Each trial samples a clipped lognormal demand multiplier, an 18% spot-reclamation event that removes 60% of the targeted spot pool, and workload-mix variation from a Dirichlet distribution. The objective combines normalized hourly spend with weighted terms for idle reservations, spot exposure, modeled SLA breach, on-demand spillover, and provisioning latency.

For each trial, the strategy with the lowest modeled objective is the winner. Win rate is the share of trials won. P95 regret is the 95th percentile of the objective gap from that trial's winner; it is dimensionless and is not a dollar loss.

## Reference scenario

The following results use illustrative inputs, not a cloud-provider quote:

- Demand scale: 20 nodes
- Per-node hourly rates: $32.00 on-demand, $19.50 one-year reserved, $9.80 spot
- Modeled SLA penalty: $150 per hour
- Workload mix: 25% batch training, 45% real-time inference, 20% burst traffic, 10% staging/evaluation
- Criticality weights: 1.5, 3.5, 3.0, and 1.0, respectively
- Random seed: 42; trials: 10,000

| Commitment strategy | Win rate | Expected spend / hour | P95 spend / hour, including modeled penalty | P95 regret |
| --- | ---: | ---: | ---: | ---: |
| Aggressive spot (0 reserved / 16 spot) | 66.8% | $218.11 | $612.71 | 0.7846 |
| Heavy reserved (16 reserved / 4 spot) | 22.4% | $352.09 | $579.36 | 1.3482 |
| Balanced hybrid (8 reserved / 8 spot) | 4.5% | $266.30 | $606.60 | 0.4598 |
| SLA-safe hybrid (12 reserved / 5 spot) | 3.5% | $305.96 | $609.60 | 0.9028 |
| Spot-heavy hybrid (4 reserved / 12 spot) | 2.8% | $241.59 | $607.80 | 0.6501 |
| On-demand baseline | 0.0% | $449.84 | $854.66 | 0.6973 |

Under these inputs, aggressive spot wins the most trials and has the lowest expected spend. Balanced hybrid has the lowest p95 regret. The results show a cost-versus-tail-risk tradeoff; they do not establish one universally best policy.

## Validation

The unit suite checks the on-demand baseline, normalized workload weights, Monte Carlo invariants, and the reproducible reference table. The UI is a scenario explorer; it does not make provider API calls.

## Limits

Rates, risk weights, demand distribution, reclamation probability, penalty, and workload mix are user-defined assumptions. This model does not forecast actual provider prices, GPU throughput, memory capacity, network performance, or contractual SLA outcomes. Validate assumptions against measured workload and provider terms before making a deployment decision.
