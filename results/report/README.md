# 보고서 그림·영상 (최종본)

`scripts/collect_report.py`가 만든 목록이다. 이 폴더의 파일은 복사본이므로 직접 고치지 않는다. 원본을 만드는 명령으로 다시 그린 뒤 `.venv/bin/python -m scripts.collect_report`를 돌리면 갱신된다. 그림 설명은 `results/captions.md`에 있다. `poster/`는 복사본이 아니라 `scripts/make_poster.py`가 MSS Lab 템플릿(`templates/MSS_template.pptx`)을 A4 가로(29.7 × 21 cm)에 맞춰 만든 16장 포스터(pptx, PDF)다. 글꼴은 Arial이다 (템플릿의 나눔스퀘어는 압축된 일부 글자만 들어 있어 PDF로 내보낼 수 없다). 포스터의 그림 (`poster/figs/`)은 `viz/poster.py`가 슬라이드의 그림 칸 크기에 맞춰 다시 그린 판이다. 포스터에는 32, 30, 26, 16, 14, 12, 10 pt 글자만 쓰고 그림 속 글자도 10 pt 이상이어서, 패널이나 글자를 줄인 그림이 있다. 이 프로젝트의 방법(model-based reinforcement learning)은 r7_cont `best.pt` (37만 회 갱신, 검증 시나리오로 선택)다. DreamerV3와 비교하는 그림(F12, F9)에서만 이 방법을 Ours라 부른다. 그때의 Ours는 같은 학습량(25만 회)의 r7_main `best.pt`이고, DreamerV3는 원래 알고리즘(r6_main)이다. F12와 보조 F9만 같은 학습량 절제 실험이라 r7_main `best.pt` (25만 회)와 DreamerV3 (r6_main `best.pt`, 25만 회)를 쓴다.

합친 그림: 예전 F2 (1~15결정 앞 오차)는 F6에, 예전 F6 (g), (h) ROC는 F5에 들어갔다.

## 보고서 본문

| ID | 파일 | 내용 | 원본 | 다시 만드는 명령 |
|---|---|---|---|---|
| F0 | `main/F0_method.pdf`, `main/F0_method.png` | 학습 과정 (DreamerV3 Fig. 3 형식): 실제 공장 → 복원, 상상 학습, 수집·학습 루프 | `results/r7_cont/figs/f0_method` | `.venv/bin/python -m viz.method_diagram --logdir results/r7_cont   # --parts: 공장 장면·복원 이미지를 GPU로 다시 만듦` |
| F1 | `main/F1_gantt_breakdown.pdf`, `main/F1_gantt_breakdown.png` | 간트: 실제(위)와 상상(아래), 맥락 25% : 예측 75%, 기계 5 고장 예측 | `results/r7_cont/figs/gantt_breakdown` | `.venv/bin/python -m viz.gantt --logdir results/r7_cont --window breakdown --replot   # 창을 다시 고르려면 --ckpt best.pt --out results/r7_cont/figs/gantt_breakdown.pdf` |
| F5 | `main/F5_event_head.pdf`, `main/F5_event_head.png` | 고장·수리 종료 확률: 나이·수리 경과별 실제 대 모델 (a, b, d, e)와 ROC·AUC (c, f) | `results/r7_cont/figs/f5_hazard` | `.venv/bin/python -m viz.hazard --logdir results/r7_cont --replot   # 다시 재려면 --ckpt best.pt (GPU, seed 20개)` |
| F6 | `main/F6_open_loop_accuracy.pdf`, `main/F6_open_loop_accuracy.png` | 예측 항목별 정확도, 1~15결정 앞: 결정 간격, 남은 가공 시간, 대기 작업, 지연, 기계 상태, 가능한 행동 (정책의 실행 하나, 기준선: 평균·변화 없음) | `results/r7_cont/figs/f6_components` | `.venv/bin/python -m viz.components --logdir results/r7_cont --replot   # 다시 재려면 --ckpt best.pt (GPU, 약 3분)` |
| F8 | `main/F8_experience.pdf`, `main/F8_experience.png` | 경험량 (실제 1,344만 대 상상 64.5억 결정), 상상 시간 대 PyDES+CPU 정책, 학습 시간 비율 | `results/r7_cont/figs/f8_experience` | `.venv/bin/python -m viz.experience --logdir results/r7_cont` |
| F10 | `main/F10_shop_layout.pdf`, `main/F10_shop_layout.png` | TinyShop 배치도 (HW2 2쪽 그림을 다시 그림, 번호는 HW2 Table 1과 경로 1→2→4→3→2→1→3→4) | `results/diagrams/f10_shop_layout` | `.venv/bin/python -m viz.shop_layout` |
| F11 | `main/F11_decision.pdf`, `main/F11_decision.png` | 결정 하나: 관측 311값·마스크 16, Station 2의 슬롯×기계 행동 16개, 결정 사이에 쌓이는 지연 (보상) | `results/diagrams/f11_decision` | `.venv/bin/python -m viz.decision_diagram` |
| EQ3 | `main/EQ3_reward.pdf`, `main/EQ3_reward.png` | 보상 식 (1): 다음 결정까지 늦은 미완료 작업 수를 적분한 값의 음수 (시간), 이 연구의 정의 | `results/diagrams/eq_reward` | `.venv/bin/python -m viz.equations` |
| EQ1 | `main/EQ1_world_model.pdf`, `main/EQ1_world_model.png` | 월드 모델 식 (2)–(5): RSSM과 손실 (예측 + 1.0 dynamics KL + 0.1 representation KL) | `results/diagrams/eq_world_model` | `.venv/bin/python -m viz.equations` |
| EQ2 | `main/EQ2_actor_critic.pdf`, `main/EQ2_actor_critic.png` | 행위자·비평가 식 (6)–(8): 예측 보상의 λ-return, critic 손실, actor 손실 | `results/diagrams/eq_actor_critic` | `.venv/bin/python -m viz.equations` |
| F12 | `main/F12_ablation.pdf`, `main/F12_ablation.png` | 같은 학습량 (25만 회) 절제 실험: 시뮬레이터와 두 모델의 상상 속 고장 빈도, 시험 시나리오 평균 지연, 실제 고장 하나의 비용 | `results/diagrams/f12_ablation` | `.venv/bin/python -m viz.ablation_figure   # 원자료: viz.imag_breakdowns (GPU), viz.breakdown_response --model results/r7_main:best.pt --out results/breakdown_250k (GPU)` |
| E2 | `main/E2_tardiness.pdf`, `main/E2_tardiness.png` | 시험 시나리오 20개의 평균 지연: Model-based reinforcement learning, ATCS, Weighted sum (검증 시나리오로 고른 w₁ = −0.18), 시나리오별 ATCS 대 Model-based reinforcement learning | `results/e2_extra/final/e2_multiseed` | `.venv/bin/python -m scripts.compare_checkpoints --model r7_cont=results/r7_cont:best.pt --report-only --final r7_cont` |
| E4 | `main/E4_late_jobs.pdf`, `main/E4_late_jobs.png` | Tardy jobs (%)와 tardy job의 평균 지연, 작업 유형별, Model-based reinforcement learning 대 ATCS | `results/e2_extra/final/e4_behaviour` | `.venv/bin/python -m viz.late_jobs_figure --data results/e2_extra/final/e4_per_seed.json --out results/e2_extra/final/e4_behaviour` |
| E6 | `main/E6_why.pdf`, `main/E6_why.png` | ATCS보다 나은 이유: 작업 유형별 지연 작업 비율, ATCS와 다르게 고른 결정에서 시작한 공정의 가공시간, 한 스테이션에만 정책을 쓴 실행의 평균 지연 | `results/e6_why/e6_why` | `.venv/bin/python -m scripts.gain_over_atcs --logdir results/r7_cont --ckpt best.pt   # GPU, 그다음 .venv/bin/python -m viz.gain_over_atcs_figure` |

## 보조 (본문 그림과 일부 겹침: 부록이나 말로만)

| ID | 파일 | 내용 | 원본 | 다시 만드는 명령 |
|---|---|---|---|---|
| E5 | `supp/E5_tradeoffs.pdf`, `supp/E5_tradeoffs.png` | 시나리오별 셋업 수, 사이클 타임, 하루 완료 작업 수, Model-based reinforcement learning 대 ATCS (포스터에서 뺌) | `results/e2_extra/final/e5_tradeoffs` | `.venv/bin/python -m viz.tradeoff_figure --data results/e2_extra/final/e4_per_seed.json --out results/e2_extra/final/e5_tradeoffs` |
| E3 | `supp/E3_learning_curve.pdf`, `supp/E3_learning_curve.png` | 학습 곡선: 검증 시나리오 5개의 평균 지연, tardy jobs, 학습 시뮬레이터 (본문에서 뺌) | `results/r7_cont/figs/e3_learning_curve` | `.venv/bin/python -m viz.learning_curve --logdir results/r7_cont` |
| F9 | `supp/F9_breakdown_response.pdf`, `supp/F9_breakdown_response.png` | 고장 전후 24시간의 지연 작업과 늘어난 지연 시간, 같은 학습량 (25만 회): Ours, DreamerV3, ATCS; (b)는 F12 (c)와 같음 | `results/breakdown_250k/f9_breakdown_response` | `.venv/bin/python -m viz.breakdown_response --model results/r7_main:best.pt --out results/breakdown_250k --replot` |
| F3 | `supp/F3_cumulative.pdf`, `supp/F3_cumulative.png` | 15결정 합계 (경과 시간, 쌓인 지연) 실제 대 상상; F6 (a), (d)와 일부 겹침 | `results/r7_cont/figs/f3_cumulative` | `.venv/bin/python -m viz.accuracy --logdir results/r7_cont --replot` |
| F4 | `supp/F4_dream_band.pdf`, `supp/F4_dream_band.png` | F1과 같은 창을 20번 상상한 WIP·수리 중 기계 수의 범위; F1과 장면이 같음 | `results/r7_cont/figs/f4_dream_band` | `.venv/bin/python -m viz.dream_band --logdir results/r7_cont --ckpt best.pt` |
| F7 | `supp/F7_speed.pdf`, `supp/F7_speed.png` | 동시에 돌리는 공장 수별 처리 속도; F8 (b)와 같은 비교 (240k로 측정, 같은 네트워크) | `results/r7_cont/figs/f7_speed` | `.venv/bin/python -m viz.speed --logdir results/r7_cont --replot` |

## 영상

| ID | 파일 | 내용 | 원본 | 다시 만드는 명령 |
|---|---|---|---|---|
| V1 | `video/V1_factory.mp4`, `video/V1_factory.png` | 실제 공장과 상상 공장을 같은 행동으로 나란히, 틀린 곳에 말풍선, 오른쪽 아래에 결정마다 F6과 같은 R² (이 창 하나, F1과 같은 창) | `results/r7_cont/video/factory_breakdown` | `.venv/bin/python -m viz.factory_movie --logdir results/r7_cont --ckpt best.pt --window-cache results/r7_cont/video/factory_window.pkl` |
