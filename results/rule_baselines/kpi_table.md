# Rule baselines: every policy on test scenarios 9001-9020 (n=20), 101 days, mean over scenarios

Checks: model-based RL rerun vs results/compare_checkpoints/final r7, and ATCS 30/1.5 vs results/compare_policies atcs_best: max |HW2 tardiness difference| over seeds = 0.00e+00 and 0.00e+00 min.
Tuning grid: HW2's search values crossed (k1 10-90 by 10; k2 0.1 and 0.7-2.0 by 0.1; w[1] -0.40 to -0.10 by 0.02).
'test 9001-9020, hindsight': the one setting with the lowest mean tardiness over the 20 test scenarios themselves (the best a single fixed setting can do on this test; not a fair baseline).
Validation 8001-8005: the grid setting with the lowest mean tardy_all_hw2 on the validation scenarios, the rule the learned model's checkpoint was chosen by.
Max WIP: jobs in the shop (created, not finished), each scenario's maximum over days 2-101, mean over scenarios.

| Policy | Tuned on | Average tardiness (min/job) | Late share (%) | Maximum tardiness (h) | Mean flow time (h) | Setups per day | Throughput (jobs/day) | Max WIP (jobs) |
|---|---|---|---|---|---|---|---|---|
| Model-based RL (370k) | validation 8001-8005 | 20.2 | 18.8 | 11.3 | 19.41 | 44.9 | 28.65 | 31.1 |
| ATCS | validation 8001-8005 | 39.1 | 17.2 | 23.5 | 17.09 | 39.9 | 28.63 | 31.3 |
| ATCS | test 9001-9020, hindsight | 37.7 | 18.6 | 22.3 | 17.55 | 41.0 | 28.62 | 32.0 |
| Weighted sum | validation 8001-8005; the test-set hindsight pick is the same setting | 115.6 | 42.7 | 28.6 | 20.47 | 37.0 | 28.59 | 38.7 |

EDD, FIFO and Random (not in the table; they ignore setups): 5,900-17,732 min/job, 59-65 setups per day, max WIP 271-743 jobs (mean over scenarios).

Validation means of the HW2 picks vs the validation picks (tardy_all_hw2, min):

- ATCS: HW2 30,1.5 = 40.17; validation pick 30,1.5 = 40.17
- Weighted sum: HW2 -0.16 = 136.25; validation pick -0.18 = 127.34
