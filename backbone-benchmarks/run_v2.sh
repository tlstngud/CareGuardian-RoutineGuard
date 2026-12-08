#!/usr/bin/env bash
# HARD v2: SISA vs Transformer on 100k elderly population (noisy normals + gradual decline + H1).
set -u
IMG=sisa-routineguard:latest
SR=${DATA_ROOT:-./data}/synth_routine
RES=/workspace/backbone_compare/results
HOSTRES=${WORKSPACE_DIR:-$(pwd)}/backbone_compare/results
mkdir -p "$HOSTRES"

run_backbone() {  # $1=backbone $2=gpu
  docker run --rm --gpus "\"device=$2\"" --shm-size=16g \
    -v ${WORKSPACE_DIR:-$(pwd)}:/workspace -v ${DATA_MOUNT:-./data}:${DATA_MOUNT:-./data} \
    -w /workspace -e PYTHONPATH=/workspace "$IMG" bash -c '
      for s in 0 1; do
        echo "=== '"$1"' seed=$s ==="
        python -m backbone_compare.routine_v2 --backbone '"$1"' \
          --pop '"$SR"'/population_v2.npz --arch '"$SR"'/archetypes_v2.json --pools '"$SR"'/real_state_pools.npz \
          --out '"$RES"'/v2_'"$1"'_seed${s}.json \
          --seed $s --epochs 25 --steps 250 --batch 32 --patience 6
      done'
}
run_backbone sisa 1        > "$HOSTRES/v2_sisa.log" 2>&1 &
PS=$!
run_backbone transformer 2 > "$HOSTRES/v2_transformer.log" 2>&1 &
PT=$!
echo "launched sisa(pid=$PS,gpu1) transformer(pid=$PT,gpu2)"
wait $PS; echo "sisa rc=$?"
wait $PT; echo "transformer rc=$?"
echo "ALL DONE"
