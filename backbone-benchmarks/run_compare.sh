#!/usr/bin/env bash
# Parallel SISA vs Transformer fall-detection comparison in the EXISTING docker image.
# SISA -> GPU1, Transformer -> GPU2, 3 seeds each, 50 epochs.
set -u
IMG=sisa-routineguard:latest
DATA=${DATA_ROOT:-./data}/new_datasets/sisfall_npz/sisfall_seq.npz
RES=/workspace/backbone_compare/results
HOSTRES=${WORKSPACE_DIR:-$(pwd)}/backbone_compare/results
mkdir -p "$HOSTRES"

run_backbone() {  # $1=backbone  $2=gpu
  docker run --rm --gpus "\"device=$2\"" \
    -v ${WORKSPACE_DIR:-$(pwd)}:/workspace \
    -v ${DATA_MOUNT:-./data}:${DATA_MOUNT:-./data} \
    -w /workspace -e PYTHONPATH=/workspace \
    "$IMG" bash -c '
      for s in 0 1 2; do
        echo "=== '"$1"' seed=$s ==="
        python -m backbone_compare.train_compare --backbone '"$1"' \
          --data '"$DATA"' --out '"$RES"'/'"$1"'_seed${s}.json \
          --seed $s --epochs 50 --batch 64 --patience 10
      done'
}

run_backbone sisa 1        > "$HOSTRES/sisa.log" 2>&1 &
PID_S=$!
run_backbone transformer 2 > "$HOSTRES/transformer.log" 2>&1 &
PID_T=$!
echo "launched sisa(pid=$PID_S, gpu1) + transformer(pid=$PID_T, gpu2)"
wait $PID_S; echo "sisa done (rc=$?)"
wait $PID_T; echo "transformer done (rc=$?)"
echo "ALL DONE"
