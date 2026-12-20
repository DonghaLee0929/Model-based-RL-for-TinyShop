# 보고서 그림·영상 (최종본)

`scripts/collect_report.py`가 만든 목록이다. 이 폴더의 파일은 복사본이므로 직접 고치지 않는다. 원본을 만드는 명령으로 다시 그린 뒤 `.venv/bin/python -m scripts.collect_report`를 돌리면 갱신된다. 이 프로젝트의 방법(model-based reinforcement learning)은 r7_cont `best.pt` (37만 회 갱신, 검증 시나리오로 선택)다. DreamerV3와 비교하는 같은 학습량 절제 실험(ablation, 보조 breakdown_response)에서만 이 방법을 Ours라 부르고, 그때는 r7_main `best.pt` (25만 회)와 DreamerV3 (r6_main `best.pt`, 25만 회)를 쓴다.

## 보고서 본문

| 파일 | 내용 | 원본 | 다시 만드는 명령 |
|---|---|---|---|
| `main/method.pdf`, `main/method.png` | 학습 과정 (DreamerV3 Fig. 3 형식): 실제 공장 → 복원, 상상 학습, 수집·학습 루프 | `results/r7_cont/figs/method` | `.venv/bin/python -m viz.method_diagram --logdir results/r7_cont   # --parts: 공장 장면·복원 이미지를 GPU로 다시 만듦` |
| `main/gantt_breakdown.pdf`, `main/gantt_breakdown.png` | 간트: 실제(위)와 상상(아래), 맥락 25% : 예측 75%, 기계 5 고장 예측 | `results/r7_cont/figs/gantt_breakdown` | `.venv/bin/python -m viz.gantt --logdir results/r7_cont --window breakdown --replot   # 창을 다시 고르려면 --ckpt best.pt --out results/r7_cont/figs/gantt_breakdown.pdf` |
| `main/event_head.pdf`, `main/event_head.png` | 고장·수리 종료 확률: 나이·수리 경과별 실제 대 모델 (a, b, d, e)와 ROC·AUC (c, f) | `results/r7_cont/figs/hazard` | `.venv/bin/python -m viz.hazard --logdir results/r7_cont --replot   # 다시 재려면 --ckpt best.pt (GPU, seed 20개)` |
| `main/open_loop_accuracy.pdf`, `main/open_loop_accuracy.png` | 예측 항목별 정확도, 1~15결정 앞: 결정 간격, 남은 가공 시간, 대기 작업, 지연, 기계 상태, 가능한 행동 (정책의 실행 하나, 기준선: 평균·변화 없음) | `results/r7_cont/figs/components` | `.venv/bin/python -m viz.components --logdir results/r7_cont --replot   # 다시 재려면 --ckpt best.pt (GPU, 약 3분)` |
| `main/experience.pdf`, `main/experience.png` | 경험량 (실제 1,344만 대 상상 64.5억 결정), 상상 시간 대 PyDES+CPU 정책, 학습 시간 비율 | `results/r7_cont/figs/experience` | `.venv/bin/python -m viz.experience --logdir results/r7_cont` |
| `main/shop_layout.pdf`, `main/shop_layout.png` | TinyShop 배치도 (HW2 2쪽 그림을 다시 그림, 번호는 HW2 Table 1과 경로 1→2→4→3→2→1→3→4) | `results/diagrams/shop_layout` | `.venv/bin/python -m viz.shop_layout` |
| `main/decision.pdf`, `main/decision.png` | 결정 하나: 관측 311값·마스크 16, Station 2의 슬롯×기계 행동 16개, 결정 사이의 지연 증가분 (보상) | `results/diagrams/decision` | `.venv/bin/python -m viz.decision_diagram` |
| `main/eq_reward.pdf`, `main/eq_reward.png` | 보상 식 (1): 다음 결정까지 늦은 미완료 작업 수를 적분한 값의 음수 (시간), 이 연구의 정의 | `results/diagrams/eq_reward` | `.venv/bin/python -m viz.equations` |
| `main/eq_world_model.pdf`, `main/eq_world_model.png` | 월드 모델 식 (2)–(5): RSSM과 손실 (예측 + 1.0 dynamics KL + 0.1 representation KL) | `results/diagrams/eq_world_model` | `.venv/bin/python -m viz.equations` |
| `main/eq_actor_critic.pdf`, `main/eq_actor_critic.png` | 행위자·비평가 식 (6)–(8): 예측 보상의 λ-return, critic 손실, actor 손실 | `results/diagrams/eq_actor_critic` | `.venv/bin/python -m viz.equations` |
| `main/ablation.pdf`, `main/ablation.png` | 같은 학습량 (25만 회) 절제 실험: 시뮬레이터와 두 모델의 상상 속 고장 빈도, 시험 시나리오 평균 지연, 실제 고장 하나의 비용 | `results/diagrams/ablation` | `.venv/bin/python -m viz.ablation_figure   # 원자료: viz.imag_breakdowns (GPU), viz.breakdown_response --model results/r7_main:best.pt --out results/breakdown_250k (GPU)` |
| `main/tardiness_by_policy.pdf`, `main/tardiness_by_policy.png` | 시험 시나리오 20개의 평균 지연: Model-based reinforcement learning, ATCS, Weighted sum (검증 시나리오로 고른 w₁ = −0.18), 시나리오별 ATCS 대 Model-based reinforcement learning | `results/compare_checkpoints/final/tardiness_by_policy` | `.venv/bin/python -m scripts.compare_checkpoints --model r7_cont=results/r7_cont:best.pt --report-only --final r7_cont` |
| `main/late_jobs.pdf`, `main/late_jobs.png` | Tardy jobs (%)와 tardy job의 평균 지연, 작업 유형별, Model-based reinforcement learning 대 ATCS | `results/compare_checkpoints/final/late_jobs` | `.venv/bin/python -m viz.late_jobs_figure --data results/compare_checkpoints/final/behaviour_per_seed.json --out results/compare_checkpoints/final/late_jobs` |
| `main/gain_over_atcs.pdf`, `main/gain_over_atcs.png` | ATCS보다 나은 이유: 작업 유형별 지연 작업 비율, ATCS와 다르게 고른 결정에서 시작한 공정의 가공시간, 한 스테이션에만 정책을 쓴 실행의 평균 지연 | `results/gain_over_atcs/gain_over_atcs` | `.venv/bin/python -m scripts.gain_over_atcs --logdir results/r7_cont --ckpt best.pt   # GPU, 그다음 .venv/bin/python -m viz.gain_over_atcs_figure` |

## 보조 (본문 그림과 일부 겹침: 부록)

| 파일 | 내용 | 원본 | 다시 만드는 명령 |
|---|---|---|---|
| `supp/tradeoffs.pdf`, `supp/tradeoffs.png` | 시나리오별 셋업 수, 사이클 타임, 하루 완료 작업 수, Model-based reinforcement learning 대 ATCS | `results/compare_checkpoints/final/tradeoffs` | `.venv/bin/python -m viz.tradeoff_figure --data results/compare_checkpoints/final/behaviour_per_seed.json --out results/compare_checkpoints/final/tradeoffs` |
| `supp/learning_curve.pdf`, `supp/learning_curve.png` | 학습 곡선: 검증 시나리오 5개의 평균 지연, tardy jobs, 학습 시뮬레이터 | `results/r7_cont/figs/learning_curve` | `.venv/bin/python -m viz.learning_curve --logdir results/r7_cont` |
| `supp/breakdown_response.pdf`, `supp/breakdown_response.png` | 고장 전후 24시간의 지연 작업과 늘어난 지연 시간, 같은 학습량 (25만 회): Ours, DreamerV3, ATCS; (b)는 ablation (c)와 같음 | `results/breakdown_250k/breakdown_response` | `.venv/bin/python -m viz.breakdown_response --model results/r7_main:best.pt --out results/breakdown_250k --replot` |
| `supp/cumulative.pdf`, `supp/cumulative.png` | 15결정 합계 (경과 시간, 지연 증가분) 실제 대 상상; open_loop_accuracy (a), (d)와 일부 겹침 | `results/r7_cont/figs/cumulative` | `.venv/bin/python -m viz.accuracy --logdir results/r7_cont --replot` |
| `supp/dream_band.pdf`, `supp/dream_band.png` | 간트와 같은 창을 20번 상상한 WIP·수리 중 기계 수의 범위 | `results/r7_cont/figs/dream_band` | `.venv/bin/python -m viz.dream_band --logdir results/r7_cont --ckpt best.pt` |
| `supp/speed.pdf`, `supp/speed.png` | 동시에 돌리는 공장 수별 처리 속도; experience (b)와 같은 비교 (240k로 측정, 같은 네트워크) | `results/r7_cont/figs/speed` | `.venv/bin/python -m viz.speed --logdir results/r7_cont --replot` |

## 영상

| 파일 | 내용 | 원본 | 다시 만드는 명령 |
|---|---|---|---|
| `video/factory.mp4`, `video/factory.png` | 실제 공장과 상상 공장을 같은 행동으로 나란히, 틀린 곳에 말풍선, 오른쪽 아래에 결정마다 예측 R² (간트와 같은 창) | `results/r7_cont/video/factory_breakdown` | `.venv/bin/python -m viz.factory_movie --logdir results/r7_cont --ckpt best.pt --window-cache results/r7_cont/video/factory_window.pkl` |
