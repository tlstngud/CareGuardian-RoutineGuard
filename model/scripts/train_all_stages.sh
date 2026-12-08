#!/usr/bin/env bash
# Sequentially run all six training stages.
# Override DATA_ROOT / CKPT_DIR / PY via env.
set -euo pipefail
PY="${PY:-python}"
DATA_ROOT="${DATA_ROOT:-data}"
CKPT_DIR="${CKPT_DIR:-ckpt}"

mkdir -p "${CKPT_DIR}"

echo "[stage 1] PatchEncoder"
${PY} -m src.training.stage1_patch --data-root "${DATA_ROOT}/capture24" --ckpt-dir "${CKPT_DIR}"

echo "[stage 2] MinuteEncoder + FeatureAdapter"
${PY} -m src.training.stage2_minute --data-root "${DATA_ROOT}/capture24" --patch-ckpt "${CKPT_DIR}/stage1_patch.pt" --ckpt-dir "${CKPT_DIR}"

echo "[stage 3] HourSlotEncoder"
${PY} -m src.training.stage3_hourslot --adapter-ckpt "${CKPT_DIR}/stage2_adapter.pt" --normalizer "${CKPT_DIR}/normalizer.pkl" --ckpt-dir "${CKPT_DIR}"

echo "[stage 4] HistoryEncoder + QueryRefiner"
${PY} -m src.training.stage4_history --adapter-ckpt "${CKPT_DIR}/stage2_adapter.pt" --hourslot-ckpt "${CKPT_DIR}/stage3_hourslot.pt" --normalizer "${CKPT_DIR}/normalizer.pkl" --ckpt-dir "${CKPT_DIR}"

echo "[stage 5] Full model + synthetic anomaly"
${PY} -m src.training.stage5_synthetic --normalizer-path "${CKPT_DIR}/normalizer.pkl" --ckpt-dir "${CKPT_DIR}"

echo "[stage 6] VitalGuard"
${PY} -m src.training.stage6_vitalguard --ckpt-dir "${CKPT_DIR}"

echo "All stages complete. Run scripts/count_parameters.py + scripts/build_arwise_replay.py next."
