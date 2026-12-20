Behaviour against ATCS, seeds 9001-9020 (n=20), 101 days; mean over seeds. Same runs as scripts/compare_policies.py (max |tardy difference| per seed: {'r7': 0.0, 'atcs_best': 0.0}).

| | r7 best.pt | ATCS best |
|---|---|---|
| HW2 tardy (min/job) | 20.17 | 39.12 |
| late share | 18.8% | 17.2% |
| mean lateness of late jobs (h) | 1.62 | 3.63 |
| lateness of late jobs, median / 90th / 99th pct (h) | 0.99 / 4.00 / 8.05 | 2.31 / 8.76 / 18.35 |
| worst lateness (h) | 11.34 | 23.50 |
| mean flow time of finished jobs (h) | 19.41 | 17.09 |
| setups per day, all | 44.9 | 39.9 |
| ATCS agreement, same (sub-queue, machine) | 59.4% | 100% |
| ATCS agreement, same sub-queue | 60.3% | 100% |

By station (S1-S4, Station 1-4 of the HW2 handout): r7 / ATCS

| | S1 | S2 | S3 | S4 |
|---|---|---|---|---|
| decisions per run (r7) | 5807 | 5778 | 5797 | 5768 |
| ATCS agreement (r7), same pair / same sub-queue | 64% / 65% | 56% / 56% | 62% / 64% | 56% / 56% |
| setups per day | 0.0 / 0.0 | 32.4 / 28.5 | 0.0 / 0.0 | 12.5 / 11.4 |
| mean queue length (jobs) | 3.85 / 3.27 | 4.35 / 2.65 | 2.79 / 3.73 | 4.62 / 3.24 |
| machine time idle | 4.1% / 4.1% | 1.7% / 3.0% | 5.8% / 5.8% | 0.7% / 2.2% |
| machine time work | 91.9% / 91.9% | 87.0% / 87.1% | 90.9% / 90.9% | 82.0% / 82.0% |
| machine time setup | 0.0% / 0.0% | 11.3% / 9.9% | 0.0% / 0.0% | 17.3% / 15.8% |
| machine time repair | 4.0% / 4.0% | 0.0% / 0.0% | 3.3% / 3.3% | 0.0% / 0.0% |
| repairs per run | 27.2 / 27.2 | 0.0 / 0.0 | 30.5 / 30.4 | 0.0 / 0.0 |

By job type (1-4): r7 / ATCS

| | type 1 | type 2 | type 3 | type 4 |
|---|---|---|---|---|
| jobs per run | 728 / 727 | 710 / 709 | 717 / 716 | 734 / 732 |
| late share | 18.7% / 6.5% | 21.6% / 28.7% | 15.2% / 4.1% | 19.8% / 29.3% |
| mean lateness of late jobs (h) | 1.37 / 2.02 | 2.08 / 3.28 | 0.99 / 1.39 | 1.81 / 4.60 |

Paired r7 − ATCS over seeds: mean and 95% t interval, seeds where r7 is lower

| | r7 − ATCS | 95% CI | r7 lower on |
|---|---|---|---|
| setups per day | +4.99 | [+4.67, +5.31] | 0/20 |
| S2 mean queue (jobs) | +1.70 | [+1.58, +1.82] | 0/20 |
| S3 mean queue (jobs) | -0.94 | [-1.07, -0.81] | 20/20 |
| mean flow time (h) | +2.32 | [+2.10, +2.54] | 0/20 |
| 90th pct lateness of late jobs (h) | -4.76 | [-5.52, -4.01] | 20/20 |
| worst lateness (h) | -12.16 | [-15.28, -9.03] | 20/20 |
| late share, type 1 | +12.16 pp | [+9.80, +14.52] | 0/20 |
| late share, type 2 | -7.16 pp | [-9.71, -4.60] | 19/20 |
| late share, type 3 | +11.07 pp | [+8.94, +13.20] | 0/20 |
| late share, type 4 | -9.57 pp | [-12.91, -6.23] | 19/20 |
