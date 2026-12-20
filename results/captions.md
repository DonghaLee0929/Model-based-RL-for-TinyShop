# Figure captions

Captions for the poster and report, paper style: one or two sentences each. The figures hold only titles, axes and legends. The method of this project is model-based reinforcement learning: run r7_main continued to 420,000 updates as r7_cont, and the checkpoint at 370,000 updates, the lowest on the 5 validation scenarios, chosen before the 20 test scenarios were run. "DreamerV3" is the original algorithm on the same shop (run r6_main); it appears only in the ablation at equal training (F12 and supplementary F9), where the method after the same 250,000 updates (r7_main) is labelled "Ours". "ATCS" is the HW2-best rule, k₁ = 30, k₂ = 1.5; other parameter values are named with the rule.

All files are in `results/report/` (copied by `scripts/collect_report.py`; its README lists each source and the command that makes it). The poster that uses them is `results/report/poster/` (`scripts/make_poster.py`, on the MSS Lab template fitted to A4). The poster shows poster-size versions of the figures (`results/report/poster/figs/`, drawn by `viz/poster.py` at the size they take on the slide, so that all their text is 10 pt or more); some of them show fewer panels or labels than the full figures described here, and on slide 14 the panels of F12 follow those of F5 as (c) and (d): F12 (a) and (b).

## Main

**F10** `report/main/F10_shop_layout`. TinyShop after the HW2 handout, numbered as its Table 1: 4 stations of 2 machines and the route 1 → 2 → 4 → 3 → 2 → 1 → 3 → 4. Solid arrows: first pass, Steps 1–4; dashed: re-entrant pass, Steps 5–8. Stations 1 and 3 break down; Stations 2 and 4 need setups.

**F11** `report/main/F11_decision`. (a) One decision: the observation of 327 values (311 state values and the 16-entry mask), what it leaves out, and the 16 slot–machine pairs of the deciding station, here Station 2 with Machine 4 busy. (b) The reward over 90 minutes of a model-based reinforcement learning run on test scenario 17 from hour 768.5: one lane per job that is overdue at some time in the window (gray before its due time, purple while overdue, a dot when done), with the number of overdue unfinished jobs n(τ) below. The reward of the marked decision interval, r_t = −1.64 h, is minus the purple length inside it, which is the area under n(τ) there.

**F0** `report/main/F0_method`. Model-based reinforcement learning, drawn after DreamerV3. (a) The world model encodes each observation of 327 values (311 state values and the 16-entry mask) into h and z and decodes it back; three consecutive decisions of the F1 window. (b) The actor and critic learn from 15-decision rollouts imagined from replayed states, with rewards, times to the next decision, masks and machine events predicted by the model. (c) 16 PyDES processes collect with a copy of the policy while the learner replays 32 decisions per collected decision.

**EQ3** `report/main/EQ3_reward`. Equation (1), the tardiness reward of this work: the number of overdue unfinished jobs integrated from one decision to the next, in hours, with a minus sign. Summed over a run, the rewards are minus the total tardiness, unfinished jobs included.

**EQ1** `report/main/EQ1_world_model`. Equations (2)–(5), the world model: sequence model, posterior and prior, and its loss; the prediction terms include the machine events of the next decision given the action. They follow Hafner et al. (2025); the e, Δt and m terms are added in this work.

**EQ2** `report/main/EQ2_actor_critic`. Equations (6)–(8), following Hafner et al. (2025): the λ-return of the rewards and continuation the world model predicts in imagination, with a discount of 1 − 1/333 per decision, and the critic and actor losses.

**F8** `report/main/F8_experience`. (a) Experience used in training, 420,000 updates. (b) Time to produce the imagined decisions: the imagination share of training, against PyDES with the policy on the CPU (16 processes, measured). (c) Shares of the training wall time, summed over the training processes.

**E2** `report/main/E2_tardiness`. Average tardiness on the 20 test scenarios (101 days each). (a) Box: quartiles; dot: scenario; diamond: mean; Weighted sum with w₁ = −0.18, tuned on validation scenarios 8001–8005. (b) Each test scenario, model-based reinforcement learning against ATCS, sorted by ATCS.

**E4** `report/main/E4_late_jobs`. Tardy jobs under model-based reinforcement learning and ATCS on the 20 test scenarios. (a) Tardy jobs by job type; (b) average tardiness of tardy jobs by job type; (c) median, 90th and 99th percentile and maximum of the tardiness of tardy jobs. Dots: scenarios; diamonds: means.

**E6** `report/main/E6_why`. Why model-based reinforcement learning has lower average tardiness than ATCS, on the 20 test scenarios. (a) Tardy jobs by job type. (b) At the decisions where the policy dispatches another job than ATCS would from the same state, the processing time of the step each would start, by station. (c) Average tardiness with the policy at one station and ATCS at the other three, next to ATCS alone and the policy at all four. Dots: scenarios; diamonds: means.

**E5** `report/supp/E5_tradeoffs`. What the lower tardiness comes with, model-based reinforcement learning against ATCS on each of the 20 test scenarios, sorted by ATCS: (a) setups per day, (b) cycle time of the finished jobs (completion minus arrival), (c) jobs finished per day.

**F1** `report/main/F1_gantt_breakdown`. Machine states in the simulator (top) and in the world model (bottom). The model reads the run up to the cut (context; its last quarter of the time axis is shown), then predicts 15 decisions from the same actions (open-loop prediction) and anticipates the breakdown of Machine 5, one decision (6 min) late. Hatching marks intervals that are infeasible in the real shop. Over all breakdowns of the 101-day run, cut 1 to 15 decisions before each, 3.6% of 20 open-loop predictions per cut break the same machine, against 1.1% for machines that do not break.

**F6** `report/main/F6_open_loop_accuracy`. Open-loop prediction of each quantity against decisions ahead (1 decision ≈ 6.3 min), 512 cuts in a 101-day run of the learned policy (HW2 seed 42); from each cut the model gets only the real actions. Dashed: the run's average, for (a), (b), (d); dotted: no change after the cut, for (c), (e), (f). (f) Share of decisions with all 16 mask entries right. On the poster (slide 13): (a) R² over all observed values against no change; (b) R² of each part of the observation (the boxes of F11), 1 and 15 decisions ahead; (c) the reward summed over the 15 predicted decisions, simulator against world model, one dot per cut (R² = 0.97).

**F5** `report/main/F5_event_head`. Probability that a machine breaks down (a, b) or finishes its repair (d, e) before the next decision, by machine age or repair time elapsed: share in the simulator (95% interval) and the world model's prediction, on the 20 test scenarios. The shaded range lies below the shortest uptime or repair time of the simulator, which the model never reads. (c), (f) ROC curves of the same predictions; an area of 0.5 is chance.

**F12** `report/main/F12_ablation`. Ablation at equal training, 250,000 updates each: Ours against DreamerV3 with the same time to the next decision, mask, reward and observation but without the machine-event input. (a) Breakdowns per 1,000 windows of 15 decisions, from every decision after the first day of the 5 validation runs: Simulator is the real count (mean of the two runs), Ours and DreamerV3 are the counts in each model's decoded imagination; both models put them only on Stations 1 and 3. (b) Average tardiness on each test scenario. (c) Overdue hours in the day after a real breakdown minus the day before, 20 test scenarios; dot: scenario, diamond: mean with 95% interval; ATCS for reference.

## Supplementary (overlaps a main figure in part)

**E3** `report/supp/E3_learning_curve`. Training of model-based reinforcement learning, against ATCS. (a) Validation average tardiness and (b) validation tardy jobs on 5 validation scenarios × 101 days (band: scenario range; circle: the selected model). (c) Overdue hours per simulated day in the training simulators; ticks: episodes that reached the WIP limit.

**F9** `report/supp/F9_breakdown_response`. The shop around a machine breakdown, 20 test scenarios, Ours and DreamerV3 after 250,000 updates each, and ATCS; common random numbers put the breakdowns at the same times under every policy (1,143–1,144 per policy). (a) Overdue jobs in the shop, hour by hour, mean over scenarios with 95% interval. (b) Overdue hours in the day after a breakdown minus the day before; dot: scenario, diamond: mean with 95% interval. Ours and DreamerV3 do not differ here (5.6 vs 6.0 h, p = 0.56); both are below ATCS (9.8 h).

**F3** `report/supp/F3_cumulative`. Totals over 15 predicted decisions, simulator against world model; one dot per cut. Same cuts as F6.

**F4** `report/supp/F4_dream_band`. Twenty open-loop predictions from the window of F1 (band: range; line: median) against the simulator.

**F7** `report/supp/F7_speed`. Throughput against the number of shops simulated at once. PyDES runs ATCS without a network. Measured with the 240,000-update checkpoint; the selected model has the same network.

## Videos

**Video 1** `report/video/V1_factory.mp4`. The shop in the simulator and in the world model, driven by the same actions: the last 5 context decisions, then 15 open-loop predictions. Speech bubbles mark where the prediction differs and by how much. At the lower right, the prediction R² at each predicted decision, as in F6 but for this one window, and its change from the decision before: 0.96 at the first predicted decision, 0.34 at the fifteenth.
