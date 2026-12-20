# 외부 코드 출처

| 폴더 | 저장소 | 커밋 | 라이선스 | 수정 여부 |
|---|---|---|---|---|
| `pydes_v05/` | https://github.com/System-Analytics-Lab-KAIST/PyDES (v0.5) | dd61baccecb5374d90d65bdc1392efe704794cb5 | 폴더 안 LICENSE | 수정 없음 |
| `third_party/r2dreamer/` | https://github.com/NM512/r2dreamer | becf3387a495e5291d2fc7af94763bebc2f9afef | MIT (폴더 안 LICENSE) | 수정 없음 |

두 폴더는 위 커밋에 고정한 git submodule이다 (`.gitmodules`; 받기는 `git clone --recurse-submodules` 또는 `git submodule update --init`).

두 폴더의 파일은 고치지 않았다. 바꾼 동작은 모두 `tinyshop/`와 `agent/`에 있다.

- PyDES v0.5에 없는 동시 사건 순서 규칙 (완료 → 고장 → 기타 → 배치 → 종료)은 `tinyshop/shop.py`에서 `EvtMsg.__lt__`와 사건 큐 하위 클래스로 복원했다.
- r2dreamer에서 쓰는 것: `dreamer.py` (Dreamer 클래스), `rssm.py`, `networks.py`, `distributions.py`, `optim/`, `tools.py`, `configs/model/`. 버퍼, 학습 루프, 환경 병렬화 (`buffer.py`, `trainer.py`, `envs/`)는 쓰지 않고 `agent/collect.py`, `agent/train.py`로 대신했다 (torchrl, hydra 불필요).
