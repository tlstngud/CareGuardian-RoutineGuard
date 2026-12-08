#!/usr/bin/env bash
# SISA vs Transformer on the REAL task (personal routine-deviation), existing docker image.
# SISA -> GPU1, Transformer -> GPU2, 3 seeds each. --shm-size fixes DataLoader bus-error.
set -u
IMG=sisa-routineguard:latest
SR=${DATA_ROOT:-./data}/synth_routine
RES=/workspace/backbone_compare/results
HOSTRES=${WORKSPACE_DIR:-$(pwd)}/backbone_compare/results
mkdir -p "$HOSTRES"

run_backbone() {  # $1=backbone $2=gpu
  docker run --rm --gpus "\"device=$2\"" --shm-size=16g \
    -v ${WORKSPACE_DIR:-$(pwd)}:/workspace \
    -v ${DATA_MOUNT:-./data}:${DATA_MOUNT:-./data} \
    -w /workspace -e PYTHONPATH=/workspace "$IMG" bash -c '
      for s in 0 1 2; do
        echo "=== '"$1"' seed=$s ==="
        python -m backbone_compare.routine_compare --backbone '"$1"' \
          --states '"$SR"'/routine_states.npz --pools '"$SR"'/real_state_pools.npz \
          --out '"$RES"'/routine_'"$1"'_seed${s}.json \
          --seed $s --epochs 30 --steps 200 --batch 32 --patience 8
      done'
}

run_backbone sisa 1        > "$HOSTRES/routine_sisa.log" 2>&1 &
PS=$!
run_backbone transformer 2 > "$HOSTRES/routine_transformer.log" 2>&1 &
PT=$!
echo "launched sisa(pid=$PS,gpu1) transformer(pid=$PT,gpu2)"
wait $PS; echo "sisa rc=$?"
wait $PT; echo "transformer rc=$?"
echo "ALL DONE"
