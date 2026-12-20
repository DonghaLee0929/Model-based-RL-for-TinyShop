"""Gather the report's final figures and videos into results/report/ and write its README.

The figures are made by the viz/ and scripts/ commands listed in MANIFEST, each into its own
folder (mostly results/r7_cont/figs/). This script only copies the final set into one place,
so the report and the video take everything from results/report/, and lists for each item
where it comes from and the command that makes it again. Run it again after any figure is
redrawn; it overwrites the copies that differ from their source (others are left untouched, so
nobody reading them sees a file being rewritten) and fails if a source is missing.

  .venv/bin/python -m scripts.collect_report

Groups: main (in the report), supp (overlaps a main figure in part; appendix or spoken only),
video. The old F2 is part of F6 and the old F6 (g), (h) of F5; neither is listed.
"""
import filecmp
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(RES, "report")
PY = ".venv/bin/python -m"
C = "results/r7_cont"

# id, group, source (results/ relative, no extension), extensions, file name in report/, content, command
MANIFEST = (
    ("F0", "main", "r7_cont/figs/f0_method", ("pdf", "png"), "F0_method",
     "학습 과정 (DreamerV3 Fig. 3 형식): 실제 공장 → 복원, 상상 학습, 수집·학습 루프",
     f"{PY} viz.method_diagram --logdir {C}   # --parts: 공장 장면·복원 이미지를 GPU로 다시 만듦"),
    ("F1", "main", "r7_cont/figs/gantt_breakdown", ("pdf", "png"), "F1_gantt_breakdown",
     "간트: 실제(위)와 상상(아래), 맥락 25% : 예측 75%, 기계 5 고장 예측",
     f"{PY} viz.gantt --logdir {C} --window breakdown --replot   # 창을 다시 고르려면 --ckpt best.pt --out {C}/figs/gantt_breakdown.pdf"),
    ("F5", "main", "r7_cont/figs/f5_hazard", ("pdf", "png"), "F5_event_head",
     "고장·수리 종료 확률: 나이·수리 경과별 실제 대 모델 (a, b, d, e)와 ROC·AUC (c, f)",
     f"{PY} viz.hazard --logdir {C} --replot   # 다시 재려면 --ckpt best.pt (GPU, seed 20개)"),
    ("F6", "main", "r7_cont/figs/f6_components", ("pdf", "png"), "F6_open_loop_accuracy",
     "예측 항목별 정확도, 1~15결정 앞: 결정 간격, 남은 가공 시간, 대기 작업, 지연, 기계 상태, 가능한 행동 (정책의 실행 하나, 기준선: 평균·변화 없음)",
     f"{PY} viz.components --logdir {C} --replot   # 다시 재려면 --ckpt best.pt (GPU, 약 3분)"),
    ("F8", "main", "r7_cont/figs/f8_experience", ("pdf", "png"), "F8_experience",
     "경험량 (실제 1,344만 대 상상 64.5억 결정), 상상 시간 대 PyDES+CPU 정책, 학습 시간 비율",
     f"{PY} viz.experience --logdir {C}"),
    ("F10", "main", "diagrams/f10_shop_layout", ("pdf", "png"), "F10_shop_layout",
     "TinyShop 배치도 (HW2 2쪽 그림을 다시 그림, 번호는 HW2 Table 1과 경로 1→2→4→3→2→1→3→4)",
     f"{PY} viz.shop_layout"),
    ("F11", "main", "diagrams/f11_decision", ("pdf", "png"), "F11_decision",
     "결정 하나: 관측 311값·마스크 16, Station 2의 슬롯×기계 행동 16개, 결정 사이에 쌓이는 지연 (보상)",
     f"{PY} viz.decision_diagram"),
    ("EQ3", "main", "diagrams/eq_reward", ("pdf", "png"), "EQ3_reward",
     "보상 식 (1): 다음 결정까지 늦은 미완료 작업 수를 적분한 값의 음수 (시간), 이 연구의 정의",
     f"{PY} viz.equations"),
    ("EQ1", "main", "diagrams/eq_world_model", ("pdf", "png"), "EQ1_world_model",
     "월드 모델 식 (2)–(5): RSSM과 손실 (예측 + 1.0 dynamics KL + 0.1 representation KL)",
     f"{PY} viz.equations"),
    ("EQ2", "main", "diagrams/eq_actor_critic", ("pdf", "png"), "EQ2_actor_critic",
     "행위자·비평가 식 (6)–(8): 예측 보상의 λ-return, critic 손실, actor 손실",
     f"{PY} viz.equations"),
    ("F12", "main", "diagrams/f12_ablation", ("pdf", "png"), "F12_ablation",
     "같은 학습량 (25만 회) 절제 실험: 시뮬레이터와 두 모델의 상상 속 고장 빈도, 시험 시나리오 평균 지연, 실제 고장 하나의 비용",
     f"{PY} viz.ablation_figure   # 원자료: viz.imag_breakdowns (GPU), viz.breakdown_response --model results/r7_main:best.pt --out results/breakdown_250k (GPU)"),
    ("E2", "main", "e2_extra/final/e2_multiseed", ("pdf", "png"), "E2_tardiness",
     "시험 시나리오 20개의 평균 지연: Model-based reinforcement learning, ATCS, Weighted sum (검증 시나리오로 고른 w₁ = −0.18), 시나리오별 ATCS 대 Model-based reinforcement learning",
     f"{PY} scripts.compare_checkpoints --model r7_cont={C}:best.pt --report-only --final r7_cont"),
    ("E4", "main", "e2_extra/final/e4_behaviour", ("pdf", "png"), "E4_late_jobs",
     "Tardy jobs (%)와 tardy job의 평균 지연, 작업 유형별, Model-based reinforcement learning 대 ATCS",
     f"{PY} viz.late_jobs_figure --data results/e2_extra/final/e4_per_seed.json --out results/e2_extra/final/e4_behaviour"),
    ("E6", "main", "e6_why/e6_why", ("pdf", "png"), "E6_why",
     "ATCS보다 나은 이유: 작업 유형별 지연 작업 비율, ATCS와 다르게 고른 결정에서 시작한 공정의 가공시간, 한 스테이션에만 정책을 쓴 실행의 평균 지연",
     f"{PY} scripts.gain_over_atcs --logdir results/r7_cont --ckpt best.pt   # GPU, 그다음 {PY} viz.gain_over_atcs_figure"),
    ("E5", "supp", "e2_extra/final/e5_tradeoffs", ("pdf", "png"), "E5_tradeoffs",
     "시나리오별 셋업 수, 사이클 타임, 하루 완료 작업 수, Model-based reinforcement learning 대 ATCS (포스터에서 뺌)",
     f"{PY} viz.tradeoff_figure --data results/e2_extra/final/e4_per_seed.json --out results/e2_extra/final/e5_tradeoffs"),
    ("E3", "supp", "r7_cont/figs/e3_learning_curve", ("pdf", "png"), "E3_learning_curve",
     "학습 곡선: 검증 시나리오 5개의 평균 지연, tardy jobs, 학습 시뮬레이터 (본문에서 뺌)",
     f"{PY} viz.learning_curve --logdir {C}"),
    ("F9", "supp", "breakdown_250k/f9_breakdown_response", ("pdf", "png"), "F9_breakdown_response",
     "고장 전후 24시간의 지연 작업과 늘어난 지연 시간, 같은 학습량 (25만 회): Ours, DreamerV3, ATCS; (b)는 F12 (c)와 같음",
     f"{PY} viz.breakdown_response --model results/r7_main:best.pt --out results/breakdown_250k --replot"),
    ("F3", "supp", "r7_cont/figs/f3_cumulative", ("pdf", "png"), "F3_cumulative",
     "15결정 합계 (경과 시간, 쌓인 지연) 실제 대 상상; F6 (a), (d)와 일부 겹침",
     f"{PY} viz.accuracy --logdir {C} --replot"),
    ("F4", "supp", "r7_cont/figs/f4_dream_band", ("pdf", "png"), "F4_dream_band",
     "F1과 같은 창을 20번 상상한 WIP·수리 중 기계 수의 범위; F1과 장면이 같음",
     f"{PY} viz.dream_band --logdir {C} --ckpt best.pt"),
    ("F7", "supp", "r7_cont/figs/f7_speed", ("pdf", "png"), "F7_speed",
     "동시에 돌리는 공장 수별 처리 속도; F8 (b)와 같은 비교 (240k로 측정, 같은 네트워크)",
     f"{PY} viz.speed --logdir {C} --replot"),
    ("V1", "video", "r7_cont/video/factory_breakdown", ("mp4", "png"), "V1_factory",
     "실제 공장과 상상 공장을 같은 행동으로 나란히, 틀린 곳에 말풍선, 오른쪽 아래에 결정마다 F6과 같은 R² (이 창 하나, F1과 같은 창)",
     f"{PY} viz.factory_movie --logdir {C} --ckpt best.pt --window-cache {C}/video/factory_window.pkl"),
)
GROUPS = (("main", "보고서 본문"), ("supp", "보조 (본문 그림과 일부 겹침: 부록이나 말로만)"), ("video", "영상"))


def main():
    os.makedirs(OUT, exist_ok=True)
    copied = []
    for gid, group, src, exts, name, _, _ in MANIFEST:
        for ext in exts:
            a = os.path.join(RES, f"{src}.{ext}")
            if not os.path.exists(a):
                raise SystemExit(f"{gid}: missing {a}")
            sub = os.path.join(OUT, group)
            os.makedirs(sub, exist_ok=True)
            b = os.path.join(sub, f"{name}.{ext}")
            if not (os.path.exists(b) and filecmp.cmp(a, b, shallow=False)):
                shutil.copy2(a, b)
            copied.append(f"{group}/{name}.{ext}")
    listed = set(copied)
    for group, _ in [(g, t) for g, t in GROUPS]:                     # copies left from an older manifest
        sub = os.path.join(OUT, group)
        for f in sorted(os.listdir(sub)) if os.path.isdir(sub) else []:
            if f"{group}/{f}" not in listed:
                os.remove(os.path.join(sub, f))
                print("removed stale", f"{group}/{f}")
    lines = ["# 보고서 그림·영상 (최종본)", "",
             "`scripts/collect_report.py`가 만든 목록이다. 이 폴더의 파일은 복사본이므로 직접 고치지 않는다. "
             "원본을 만드는 명령으로 다시 그린 뒤 `.venv/bin/python -m scripts.collect_report`를 돌리면 갱신된다. "
             "그림 설명은 `results/captions.md`에 있다. `poster/`는 복사본이 아니라 `scripts/make_poster.py`가 MSS Lab 템플릿(`templates/MSS_template.pptx`)을 A4 가로(29.7 × 21 cm)에 맞춰 만든 16장 포스터(pptx, PDF)다. 글꼴은 Arial이다 (템플릿의 나눔스퀘어는 압축된 일부 글자만 들어 있어 PDF로 내보낼 수 없다). 포스터의 그림 (`poster/figs/`)은 `viz/poster.py`가 슬라이드의 그림 칸 크기에 맞춰 다시 그린 판이다. 포스터에는 32, 30, 26, 16, 14, 12, 10 pt 글자만 쓰고 그림 속 글자도 10 pt 이상이어서, 패널이나 글자를 줄인 그림이 있다. 이 프로젝트의 방법(model-based reinforcement learning)은 r7_cont `best.pt` (37만 회 갱신, 검증 시나리오로 선택)다. DreamerV3와 비교하는 그림(F12, F9)에서만 이 방법을 Ours라 부른다. 그때의 Ours는 같은 학습량(25만 회)의 r7_main `best.pt`이고, DreamerV3는 원래 알고리즘(r6_main)이다. "
             "F12와 보조 F9만 같은 학습량 절제 실험이라 r7_main `best.pt` (25만 회)와 DreamerV3 (r6_main `best.pt`, 25만 회)를 쓴다.", "",
             "합친 그림: 예전 F2 (1~15결정 앞 오차)는 F6에, 예전 F6 (g), (h) ROC는 F5에 들어갔다.", ""]
    for group, title in GROUPS:
        lines += [f"## {title}", "", "| ID | 파일 | 내용 | 원본 | 다시 만드는 명령 |", "|---|---|---|---|---|"]
        for gid, g, src, exts, name, what, cmd in MANIFEST:
            if g == group:
                files = ", ".join(f"`{group}/{name}.{e}`" for e in exts)
                lines.append(f"| {gid} | {files} | {what} | `results/{src}` | `{cmd}` |")
        lines.append("")
    with open(os.path.join(OUT, "README.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"{len(copied)} files -> {OUT}")


if __name__ == "__main__":
    main()
