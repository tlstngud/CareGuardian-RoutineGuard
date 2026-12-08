#!/usr/bin/env bash
# FAIR v8 re-comparison at SISA-2's proper config (d=256, 6L, d_state=32, warmup=500).
# 3 backbones x 2 seeds, rhythm D=90. MAX 2 CONTAINERS (SISA-2 lane + Transformer/SISA-1 lane).
set -u
SR=${DATA_ROOT:-./data}/synth_routine
RES=/workspace/backbone_compare/results
HOSTRES=${WORKSPACE_DIR:-$(pwd)}/backbone_compare/results
GA=${GA:-1}; GB=${GB:-2}
CFG="--task rhythm --days 90 --amp 0.18 --noise 0.22 --period 7 --d 256 --n-layer 6 --d-ff 640 --d-state 32 \
     --warmup-steps 500 --epochs 40 --steps 150 --batch 64 --patience 15 --pools $SR/real_state_pools.npz"
run(){ python -m backbone_compare.routine_trend --backbone $1 --seed $2 $CFG --out $RES/v8b_$1_s$2.json 2>/dev/null; }

# Lane A (GPU $GA): SISA-2 only (slow)
docker run --rm --gpus "\"device=$GA\"" --shm-size=16g -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v ${WORKSPACE_DIR:-$(pwd)}:/workspace -v ${DATA_MOUNT:-./data}:${DATA_MOUNT:-./data} \
  -w /workspace -e PYTHONPATH=/workspace sisa-routineguard:latest bash -c "
  $(declare -f run); RES=$RES; CFG=\"$CFG\"
  for s in 0 1; do echo '=== sisa2 s'\$s; run sisa2 \$s; done; echo A_DONE" > "$HOSTRES/v8b_A.log" 2>&1 &
LA=$!
# Lane B (GPU $GB): Transformer + SISA-1 (fast)
docker run --rm --gpus "\"device=$GB\"" --shm-size=16g -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v ${WORKSPACE_DIR:-$(pwd)}:/workspace -v ${DATA_MOUNT:-./data}:${DATA_MOUNT:-./data} \
  -w /workspace -e PYTHONPATH=/workspace sisa-routineguard:latest bash -c "
  $(declare -f run); RES=$RES; CFG=\"$CFG\"
  for bb in transformer sisa; do for s in 0 1; do echo \"=== \$bb s\$s\"; run \$bb \$s; done; done; echo B_DONE" > "$HOSTRES/v8b_B.log" 2>&1 &
LB=$!
echo "2 containers: A=sisa2(gpu$GA) B=transformer+sisa(gpu$GB)"
wait $LA; wait $LB; echo "ALL DONE"
