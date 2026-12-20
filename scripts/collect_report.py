"""Gather the report's final figures and videos into results/report/ and write its README.

The figures are made by the viz/ and scripts/ commands listed in MANIFEST, each into its own
folder (mostly results/r7_cont/figs/). This script only copies the final set into one place,
so the report takes everything from results/report/, and lists for each item
where it comes from and the command that makes it again. Run it again after any figure is
redrawn; it overwrites the copies that differ from their source (others are left untouched, so
nobody reading them sees a file being rewritten) and fails if a source is missing.

  .venv/bin/python -m scripts.collect_report

Groups: main (in the report), supp (overlaps a main figure in part; appendix),
video (the factory video).
"""
import filecmp
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(RES, "report")
PY = ".venv/bin/python -m"
C = "results/r7_cont"

# group, source (results/ relative, no extension), extensions, file name in report/, content, command
MANIFEST = (
    ("main", "r7_cont/figs/method", ("pdf", "png"), "method",
     "학습 과정 (DreamerV3 Fig. 3 형식): 실제 공장 → 복원, 상상 학습, 수집·학습 루프",
     f"{PY} viz.method_diagram --logdir {C}   # --parts: 공장 장면·복원 이미지를 GPU로 다시 만듦"),
    ("main", "r7_cont/figs/gantt_breakdown", ("pdf", "png"), "gantt_breakdown",
     "간트: 실제(위)와 상상(아래), 맥락 25% : 예측 75%, 기계 5 고장 예측",
     f"{PY} viz.gantt --logdir {C} --window breakdown --replot   # 창을 다시 고르려면 --ckpt best.pt --out {C}/figs/gantt_breakdown.pdf"),
    ("main", "r7_cont/figs/hazard", ("pdf", "png"), "event_head",
     "고장·수리 종료 확률: 나이·수리 경과별 실제 대 모델 (a, b, d, e)와 ROC·AUC (c, f)",
     f"{PY} viz.hazard --logdir {C} --replot   # 다시 재려면 --ckpt best.pt (GPU, seed 20개)"),
    ("main", "r7_cont/figs/components", ("pdf", "png"), "open_loop_accuracy",
     "예측 항목별 정확도, 1~15결정 앞: 결정 간격, 남은 가공 시간, 대기 작업, 지연, 기계 상태, 가능한 행동 (정책의 실행 하나, 기준선: 평균·변화 없음)",
     f"{PY} viz.components --logdir {C} --replot   # 다시 재려면 --ckpt best.pt (GPU, 약 3분)"),
    ("main", "r7_cont/figs/experience", ("pdf", "png"), "experience",
     "경험량 (실제 1,344만 대 상상 64.5억 결정), 상상 시간 대 PyDES+CPU 정책, 학습 시간 비율",
     f"{PY} viz.experience --logdir {C}"),
    ("main", "diagrams/shop_layout", ("pdf", "png"), "shop_layout",
     "TinyShop 배치도 (HW2 2쪽 그림을 다시 그림, 번호는 HW2 Table 1과 경로 1→2→4→3→2→1→3→4)",
     f"{PY} viz.shop_layout"),
    ("main", "diagrams/decision", ("pdf", "png"), "decision",
     "결정 하나: 관측 311값·마스크 16, Station 2의 슬롯×기계 행동 16개, 결정 사이의 지연 증가분 (보상)",
     f"{PY} viz.decision_diagram"),
    ("main", "diagrams/eq_reward", ("pdf", "png"), "eq_reward",
     "보상 식 (1): 다음 결정까지 늦은 미완료 작업 수를 적분한 값의 음수 (시간), 이 연구의 정의",
     f"{PY} viz.equations"),
    ("main", "diagrams/eq_world_model", ("pdf", "png"), "eq_world_model",
     "월드 모델 식 (2)–(5): RSSM과 손실 (예측 + 1.0 dynamics KL + 0.1 representation KL)",
     f"{PY} viz.equations"),
    ("main", "diagrams/eq_actor_critic", ("pdf", "png"), "eq_actor_critic",
     "행위자·비평가 식 (6)–(8): 예측 보상의 λ-return, critic 손실, actor 손실",
     f"{PY} viz.equations"),
    ("main", "diagrams/ablation", ("pdf", "png"), "ablation",
     "같은 학습량 (25만 회) 절제 실험: 시뮬레이터와 두 모델의 상상 속 고장 빈도, 시험 시나리오 평균 지연, 실제 고장 하나의 비용",
     f"{PY} viz.ablation_figure   # 원자료: viz.imag_breakdowns (GPU), viz.breakdown_response --model results/r7_main:best.pt --out results/breakdown_250k (GPU)"),
    ("main", "compare_checkpoints/final/tardiness_by_policy", ("pdf", "png"), "tardiness_by_policy",
     "시험 시나리오 20개의 평균 지연: Model-based reinforcement learning, ATCS, Weighted sum (검증 시나리오로 고른 w₁ = −0.18), 시나리오별 ATCS 대 Model-based reinforcement learning",
     f"{PY} scripts.compare_checkpoints --model r7_cont={C}:best.pt --report-only --final r7_cont"),
    ("main", "compare_checkpoints/final/late_jobs", ("pdf", "png"), "late_jobs",
     "Tardy jobs (%)와 tardy job의 평균 지연, 작업 유형별, Model-based reinforcement learning 대 ATCS",
     f"{PY} viz.late_jobs_figure --data results/compare_checkpoints/final/behaviour_per_seed.json --out results/compare_checkpoints/final/late_jobs"),
    ("main", "gain_over_atcs/gain_over_atcs", ("pdf", "png"), "gain_over_atcs",
     "ATCS보다 나은 이유: 작업 유형별 지연 작업 비율, ATCS와 다르게 고른 결정에서 시작한 공정의 가공시간, 한 스테이션에만 정책을 쓴 실행의 평균 지연",
     f"{PY} scripts.gain_over_atcs --logdir results/r7_cont --ckpt best.pt   # GPU, 그다음 {PY} viz.gain_over_atcs_figure"),
    ("supp", "compare_checkpoints/final/tradeoffs", ("pdf", "png"), "tradeoffs",
     "시나리오별 셋업 수, 사이클 타임, 하루 완료 작업 수, Model-based reinforcement learning 대 ATCS",
     f"{PY} viz.tradeoff_figure --data results/compare_checkpoints/final/behaviour_per_seed.json --out results/compare_checkpoints/final/tradeoffs"),
    ("supp", "r7_cont/figs/learning_curve", ("pdf", "png"), "learning_curve",
     "학습 곡선: 검증 시나리오 5개의 평균 지연, tardy jobs, 학습 시뮬레이터",
     f"{PY} viz.learning_curve --logdir {C}"),
    ("supp", "breakdown_250k/breakdown_response", ("pdf", "png"), "breakdown_response",
     "고장 전후 24시간의 지연 작업과 늘어난 지연 시간, 같은 학습량 (25만 회): Ours, DreamerV3, ATCS; (b)는 ablation (c)와 같음",
     f"{PY} viz.breakdown_response --model results/r7_main:best.pt --out results/breakdown_250k --replot"),
    ("supp", "r7_cont/figs/cumulative", ("pdf", "png"), "cumulative",
     "15결정 합계 (경과 시간, 지연 증가분) 실제 대 상상; open_loop_accuracy (a), (d)와 일부 겹침",
     f"{PY} viz.accuracy --logdir {C} --replot"),
    ("supp", "r7_cont/figs/dream_band", ("pdf", "png"), "dream_band",
     "간트와 같은 창을 20번 상상한 WIP·수리 중 기계 수의 범위",
     f"{PY} viz.dream_band --logdir {C} --ckpt best.pt"),
    ("supp", "r7_cont/figs/speed", ("pdf", "png"), "speed",
     "동시에 돌리는 공장 수별 처리 속도; experience (b)와 같은 비교 (240k로 측정, 같은 네트워크)",
     f"{PY} viz.speed --logdir {C} --replot"),
    ("video", "r7_cont/video/factory_breakdown", ("mp4", "png"), "factory",
     "실제 공장과 상상 공장을 같은 행동으로 나란히, 틀린 곳에 말풍선, 오른쪽 아래에 결정마다 예측 R² (간트와 같은 창)",
     f"{PY} viz.factory_movie --logdir {C} --ckpt best.pt --window-cache {C}/video/factory_window.pkl"),
)
GROUPS = (("main", "보고서 본문"), ("supp", "보조 (본문 그림과 일부 겹침: 부록)"), ("video", "영상"))


def main():
    os.makedirs(OUT, exist_ok=True)
    copied = []
    for group, src, exts, name, _, _ in MANIFEST:
        for ext in exts:
            a = os.path.join(RES, f"{src}.{ext}")
            if not os.path.exists(a):
                raise SystemExit(f"{name}: missing {a}")
            sub = os.path.join(OUT, group)
            os.makedirs(sub, exist_ok=True)
            b = os.path.join(sub, f"{name}.{ext}")
            if not (os.path.exists(b) and filecmp.cmp(a, b, shallow=False)):
                shutil.copy2(a, b)
            copied.append(f"{group}/{name}.{ext}")
    listed = set(copied)
    for group, _ in GROUPS:                     # copies left from an older manifest
        sub = os.path.join(OUT, group)
        for f in sorted(os.listdir(sub)) if os.path.isdir(sub) else []:
            if f"{group}/{f}" not in listed:
                os.remove(os.path.join(sub, f))
                print("removed stale", f"{group}/{f}")
    lines = ["# 보고서 그림·영상 (최종본)", "",
             "`scripts/collect_report.py`가 만든 목록이다. 이 폴더의 파일은 복사본이므로 직접 고치지 않는다. "
             "원본을 만드는 명령으로 다시 그린 뒤 `.venv/bin/python -m scripts.collect_report`를 돌리면 갱신된다. "
             "이 프로젝트의 방법(model-based reinforcement learning)은 r7_cont `best.pt` (37만 회 갱신, 검증 시나리오로 선택)다. "
             "DreamerV3와 비교하는 같은 학습량 절제 실험(ablation, 보조 breakdown_response)에서만 이 방법을 Ours라 부르고, "
             "그때는 r7_main `best.pt` (25만 회)와 DreamerV3 (r6_main `best.pt`, 25만 회)를 쓴다.", ""]
    for group, title in GROUPS:
        lines += [f"## {title}", "", "| 파일 | 내용 | 원본 | 다시 만드는 명령 |", "|---|---|---|---|"]
        for g, src, exts, name, what, cmd in MANIFEST:
            if g == group:
                files = ", ".join(f"`{group}/{name}.{e}`" for e in exts)
                lines.append(f"| {files} | {what} | `results/{src}` | `{cmd}` |")
        lines.append("")
    with open(os.path.join(OUT, "README.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"{len(copied)} files -> {OUT}")


if __name__ == "__main__":
    main()
