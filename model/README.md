# SISA-RoutineGuard — AI 이상탐지 모델 (`model/`)

개인 활동 이력(최근 30일, 90슬롯)과 당일 활동(3슬롯)을 비교하여 독거노인의 일상생활 이상을 탐지하는 PyTorch 모델 및 학습·평가 코드입니다.

## 주요 구성
- **최종 9.86M 순수 SISA 단일 모델** (`src/models/compact.py`, `src/models/tiers/hour_sisa_encoder.py`, `src/models/tiers/history_reader.py`):
  - 분 어댑터(`0.13M`) + 시간대 인코더 SISA×4(`3.50M`, `L=61`) + 이력 판독기 SISA×7(`6.13M`, `L=94`) + 출력 헤드(`0.10M`)
  - 통합 학습 스크립트: `personal_finetune_multi.py` (조기 저하 + 절대적 악화 + 건강한 변화 통합 학습)
  - 동일 규모 비교 백본: `src/models/tiers/seq_baselines.py` (Transformer Llama식, Mamba-2)
- **초기 4계층 모델 & 엣지 증분 추론 파이프라인** (`src/models/full_model.py`, `src/inference/edge_pipeline.py`, `scripts/benchmark_jetson.py`)
- **이력 절제 및 실제 워치 평가 스위트**: `eval_history_suite.py`, `watch_hard_benchmark.py`

## 의존성 및 실행
SISA 어텐션 및 공식 Triton 커널은 [`tlstngud/sisa`](https://github.com/tlstngud/sisa) 를 설치해 사용합니다.

```bash
pip install -e ".[dev]"
pytest tests/
```
