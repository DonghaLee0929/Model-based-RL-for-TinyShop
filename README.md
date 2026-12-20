# Model-based RL for TinyShop

Dispatching in imagination: model-based reinforcement learning for the TinyShop job shop.

A world model learns how the shop evolves from simulator trajectories. The dispatching policy is then trained only
on decisions the world model imagines, many shops at a time on the GPU. The shop rules exist only in the PyDES
simulator. The agent holds no shop rules or dynamics, only learned networks and the layout of the observation.

The method follows DreamerV3 (Hafner et al., 2025) and is built on the PyTorch DreamerV3 code of
[r2dreamer](https://github.com/NM512/r2dreamer) (Morihira et al., 2026). This work adds four predictions to the world
model: the time to the next decision, the action mask, machine events (breakdowns and repair ends) and the reward
(tardiness accumulated until the next decision).

IE532 term project, KAIST. Dongha Lee.

## Results

20 test scenarios (seeds 9001–9020), each 101 simulated days, scored as in HW2 (first daily batch dropped).

ATCS and weighted sum decide like the learned policy: at the same decision points, among the same actions (the
head job of a sub-queue on an idle machine), from observed values only. Their parameters come in two tunings
(`TUNED` in [tinyshop/rules.py](tinyshop/rules.py)): picked on the validation scenarios 8001–8005, as the learned
policy's checkpoint was, and picked on the test scenarios themselves (hindsight).

| Policy | Tuned on | Mean tardiness (min/job) | Tardy jobs | Mean tardiness of a tardy job (h) |
|---|---|---|---|---|
| Model-based reinforcement learning | validation | 20.2 | 18.8% | 1.62 |
| ATCS (k₁ = 30, k₂ = 1.5) | validation | 39.1 | 17.2% | 3.63 |
| ATCS (k₁ = 20, k₂ = 1.6) | test, hindsight | 37.7 | 18.6% | 3.18 |
| Weighted sum (w₁ = −0.18) | validation; the hindsight pick is the same | 115.6 | 42.7% | 4.35 |

- Lower mean tardiness than ATCS tuned on validation in 20 of 20 scenarios: −19.0 min/job, 95% CI [−24.5, −13.4]
  (paired over scenarios). ATCS tuned on the test scenarios in hindsight: −17.6 [−23.3, −11.8], lower in 19 of 20.
- The share of tardy jobs does not differ significantly from ATCS (p = 0.14). Tardy jobs finish much closer to their due dates.
- World model, 15 decisions ahead: R² over the observation is 0.52, compared with −0.47 for predicting no change.
- 1,024 imagined shops run in parallel on one RTX 4090. Training generated 6B imagined decisions from 13M real ones.

Tables: [results/rule_baselines/kpi_table.md](results/rule_baselines/kpi_table.md) (more columns, EDD, FIFO and Random) and
[results/compare_checkpoints/final/summary.md](results/compare_checkpoints/final/summary.md). Figures and the factory video:
[results/report/](results/report/).

## Installation

Python 3.12 and a CUDA GPU for training (runs here used one RTX 4090). `requirements.txt` pins the versions of the
development PC.

```bash
git clone --recurse-submodules https://github.com/DonghaLee0929/Model-based-RL-for-TinyShop.git
cd Model-based-RL-for-TinyShop
python -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu126
.venv/bin/pip install -r requirements.txt
```

`pydes_v05/` (PyDES v0.5) and `third_party/r2dreamer/` are git submodules pinned to the commits in
[third_party/SOURCES.md](third_party/SOURCES.md). If the repository was cloned without them, run
`git submodule update --init`. PyDES imports PyQt5; on a machine without a display, set `QT_QPA_PLATFORM=offscreen`.

Checks:

```bash
QT_QPA_PLATFORM=offscreen .venv/bin/python scripts/check_port.py   # the PyDES port reproduces the HW2 numbers
.venv/bin/python scripts/check_env.py atcs_best                    # environment, reward and mask against the rule mode
.venv/bin/python scripts/check_model.py                            # one world-model and policy update, evaluation, restore
```

## Quick start

```bash
# train with 16 simulator processes (settings: configs/default.yaml, overrides as key=value)
./scripts/run_dreamerv3.sh results/run 16
./scripts/run_dreamerv3.sh results/run 16 --resume              # continue an interrupted run

# the same under a watchdog that restarts a stalled or crashed run
./scripts/run_watched.sh results/run

# evaluate best.pt on the HW2 run (seed 42) together with the four HW2 rules
./scripts/run_eval.sh results/run --ckpt best.pt --rules
```

## Runs

Each run writes one folder, `results/<run>/`. Tracked in git: `config.yaml`, `metrics.jsonl` (training, collection
and validation lines), `train.log`, evaluation json files and `figs/` (PNG). Not tracked: the checkpoints (`best.pt`,
`latest.pt`, `snapshots/update_*.pt`, about 0.5 GB each) and the collected episodes (`data/`, 1–2.5 GB per run).
`best.pt` is the checkpoint with the lowest mean tardiness on the validation scenarios 8001–8005, late jobs still
open at the end included.

| Run | Contents |
|---|---|
| `results/r7_cont/` | final model: `r7_main` continued to 420k updates (20.6 h in total); `best.pt` at 370k |
| `results/r7_main/` | model-based reinforcement learning, 250k updates |
| `results/r6_main/` | DreamerV3 settings (`shop.events=false shop.actor=mlp`), the equal-budget comparison |
| `results/r1_main/`, `r2_tardy/`, `r3_nodisc/`, `r4_main/`, `r5_main/` | earlier runs, kept with their logs |

## Evaluation and figures

```bash
python -m scripts.compare_policies                  # test scenarios 9001-9020: rules (CPU) and models (GPU)
python -m scripts.compare_checkpoints --model r7_cont=results/r7_cont:best.pt   # another checkpoint, paired with the above
python -m scripts.behaviour_vs_atcs                  # tardy jobs and lateness by job type, against ATCS
python -m scripts.rule_baselines --part rules --workers 8   # rule baselines on the tuning grid (CPU)
python -m scripts.rule_baselines --part ours      # the learned policy with the same KPIs (GPU)
python -m scripts.rule_baselines --report-only    # KPI table; checks rules.TUNED against the grid picks
python -m scripts.gain_over_atcs --logdir results/r7_cont --ckpt best.pt   # where the gain over ATCS comes from (GPU)
python -m viz.components --logdir results/r7_cont --replot     # world-model accuracy by prediction
python -m viz.factory_movie --logdir results/r7_cont --ckpt best.pt --window-cache results/r7_cont/video/factory_window.pkl
python -m scripts.collect_report                # copy the final figures and the factory video to results/report/
```

Most figure scripts take `--replot` to redraw from the stored json/npz without a checkpoint.
[results/report/README.md](results/report/README.md) lists every figure with the command that makes it.
Detailed run notes, settings and measurements (Korean): [README_run.md](README_run.md).

## Repository layout

```
tinyshop/       PyDES model of TinyShop, reset/step environment, dispatching rules (ATCS, weighted sum, ...)
agent/          world model and policy on r2dreamer, parallel collection, training loop, evaluation
configs/        default.yaml
scripts/        run scripts, checks, test-scenario evaluations, report collection
viz/            figures and the factory video
results/        logs, figures and tables per run; results/report/ holds the final figures and the factory video
pydes_v05/      PyDES v0.5 (submodule)
third_party/    r2dreamer (submodule) and SOURCES.md
```

## References

- Hafner, D., Pasukonis, J., Ba, J., Lillicrap, T. (2025). Mastering diverse control tasks through world models. Nature 640, 647–653.
- Morihira, N. et al. (2026). R2-Dreamer: redundancy-reduced world models without decoders or augmentation. ICLR. Code: [github.com/NM512/r2dreamer](https://github.com/NM512/r2dreamer).
- Kim, N., Barde, S., Bae, K., Shin, H. (2023). Learning per-machine linear dispatching rule for heterogeneous multi-machines control. IJPR 61(1), 162–182.
- Lee, Y. H., Bhaskaran, K., Pinedo, M. (1997). A heuristic to minimize the total weighted tardiness with sequence-dependent setups. IIE Transactions 29(1), 45–52.
- PyDES: [github.com/System-Analytics-Lab-KAIST/PyDES](https://github.com/System-Analytics-Lab-KAIST/PyDES).
