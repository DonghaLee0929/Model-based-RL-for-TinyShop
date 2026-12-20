Behaviour against ATCS, seeds 9001-9020 (n=20), 101 days; mean over seeds. Same runs as scripts/compare_policies.py (max |tardy difference| per seed: {'r7': 0.0, 'atcs_best': 0.0}).

| | r7 best.pt | ATCS best |
|---|---|---|
| HW2 tardy (min/job) | 25.27 | 39.12 |
| late share | 21.4% | 17.2% |
| mean lateness of late jobs (h) | 1.78 | 3.63 |
| lateness of late jobs, median / 90th / 99th pct (h) | 1.11 / 4.26 / 9.55 | 2.31 / 8.76 / 18.35 |
| worst lateness (h) | 13.67 | 23.50 |
| mean flow time of finished jobs (h) | 18.65 | 17.09 |
| setups per day, all | 44.0 | 39.9 |
| ATCS agreement, same (sub-queue, machine) | 57.8% | 100% |
| ATCS agreement, same sub-queue | 58.8% | 100% |

By station (S1-S4, Station 1-4 of the HW2 handout): r7 / ATCS

| | S1 | S2 | S3 | S4 |
|---|---|---|---|---|
| decisions per run (r7) | 5809 | 5777 | 5799 | 5769 |
| ATCS agreement (r7), same pair / same sub-queue | 55% / 57% | 55% / 56% | 64% / 66% | 57% / 57% |
| setups per day | 0.0 / 0.0 | 31.7 / 28.5 | 0.0 / 0.0 | 12.3 / 11.4 |
| mean queue length (jobs) | 3.96 / 3.27 | 4.54 / 2.65 | 2.63 / 3.73 | 3.57 / 3.24 |
| machine time idle | 4.1% / 4.1% | 2.0% / 3.0% | 5.9% / 5.8% | 0.9% / 2.2% |
| machine time work | 91.9% / 91.9% | 87.0% / 87.1% | 90.9% / 90.9% | 82.0% / 82.0% |
| machine time setup | 0.0% / 0.0% | 11.0% / 9.9% | 0.0% / 0.0% | 17.1% / 15.8% |
| machine time repair | 4.0% / 4.0% | 0.0% / 0.0% | 3.3% / 3.3% | 0.0% / 0.0% |
| repairs per run | 27.2 / 27.2 | 0.0 / 0.0 | 30.4 / 30.4 | 0.0 / 0.0 |

By job type (1-4): r7 / ATCS

| | type 1 | type 2 | type 3 | type 4 |
|---|---|---|---|---|
| jobs per run | 727 / 727 | 709 / 709 | 716 / 716 | 733 / 732 |
| late share | 21.5% / 6.5% | 23.9% / 28.7% | 15.4% / 4.1% | 24.6% / 29.3% |
| mean lateness of late jobs (h) | 1.40 / 2.02 | 1.67 / 3.28 | 1.20 / 1.39 | 2.56 / 4.60 |

Paired r7 − ATCS over seeds: mean and 95% t interval, seeds where r7 is lower

| | r7 − ATCS | 95% CI | r7 lower on |
|---|---|---|---|
| setups per day | +4.12 | [+3.74, +4.50] | 0/20 |
| S2 mean queue (jobs) | +1.89 | [+1.72, +2.07] | 0/20 |
| S3 mean queue (jobs) | -1.10 | [-1.19, -1.00] | 20/20 |
| mean flow time (h) | +1.56 | [+1.34, +1.77] | 0/20 |
| 90th pct lateness of late jobs (h) | -4.50 | [-5.14, -3.86] | 20/20 |
| worst lateness (h) | -9.83 | [-12.46, -7.20] | 20/20 |
| late share, type 1 | +14.99 pp | [+11.54, +18.43] | 0/20 |
| late share, type 2 | -4.81 pp | [-7.83, -1.79] | 15/20 |
| late share, type 3 | +11.28 pp | [+8.26, +14.30] | 0/20 |
| late share, type 4 | -4.75 pp | [-8.04, -1.46] | 14/20 |
