Gain over ATCS, seeds 9001-9020 (n=20), 101 days. Average tardiness is tardy (HW2 KPI, min/job).

Check: policy runs against results/compare_checkpoints r7_cont, max |tardy difference| per seed 0.0000.

## Station swap

| Runs | Average tardiness (min/job) | Share of the ATCS-to-policy gain | vs ATCS, 95% CI |
|---|---|---|---|
| policy | 20.17 | 100% | -18.95 [-24.53, -13.38] |
| atcs | 39.12 | 0% | +0.00 [+0.00, +0.00] |
| policy_at_S1 | 31.99 | 38% | -7.13 [-11.33, -2.93] |
| atcs_at_S1 | 23.83 | 81% | -15.29 [-18.87, -11.71] |
| policy_at_S2 | 47.07 | -42% | +7.95 [+5.40, +10.50] |
| atcs_at_S2 | 21.57 | 93% | -17.55 [-22.44, -12.67] |
| policy_at_S3 | 28.94 | 54% | -10.18 [-14.79, -5.58] |
| atcs_at_S3 | 28.31 | 57% | -10.81 [-16.23, -5.38] |
| policy_at_S4 | 31.69 | 39% | -7.44 [-11.63, -3.24] |
| atcs_at_S4 | 29.39 | 51% | -9.73 [-14.91, -4.56] |

## Decisions where the policy and ATCS differ

Decisions: 463022, same job and machine as ATCS: 59.4%.

| | S1 | S2 | S3 | S4 |
|---|---|---|---|---|
| decisions that differ | 36% | 44% | 38% | 44% |
| policy job has less slack | 48% | 41% | 48% | 62% |
| median slack difference, policy - ATCS (h) | +0.00 | +1.18 | +0.00 | -0.95 |
| policy step longer / shorter | 82% / 14% | 70% / 20% | 89% / 2% | 69% / 14% |
| needs a setup, policy / ATCS | 0% / 0% | 78% / 41% | 0% / 0% | 37% / 3% |
| job already past due, policy / ATCS | 2% / 0% | 1% / 0% | 3% / 1% | 2% / 1% |
| time waited at the station, policy / ATCS (h) | 2.88 / 1.73 | 2.08 / 1.77 | 1.82 / 1.20 | 2.38 / 1.75 |
| job type 1-4, policy | 13915 14989 6354 7087 | 9718 12397 14330 14563 | 7980 12117 4694 19580 | 9877 13280 14552 12681 |
| job type 1-4, ATCS | 4108 2507 16494 19236 | 21597 8436 10874 10101 | 11417 6665 24836 1453 | 18055 9560 4977 17798 |

