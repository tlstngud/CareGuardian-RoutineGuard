#!/usr/bin/env bash
# Teach length-invariant counting: SINGLE container, sequential (backbone,mode) pairs, GPU>=18GB.
set -u
TAG=${TAG:-teach}
PAIRS=${PAIRS:-"sisa:baseline sisa:curriculum sisa:curriculum_aux transformer:curriculum_aux sisa2:curriculum_aux"}
SEED=${SEED:-0}
SR=${DATA_ROOT:-./data}/synth_routine
RES=/workspace/backbone_compare/results
HOSTRES=${WORKSPACE_DIR:-$(pwd)}/backbone_compare/results

G=${GPU:-}
[ -z "$G" ] && G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' '$2>18000{print $1; exit}')
[ -z "$G" ] && { echo "NO_FREE_GPU (>=18GB) — aborting"; exit 1; }
echo "using GPU=$G  pairs=[$PAIRS]"

docker run --rm --gpus "\"device=$G\"" --shm-size=16g -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v ${WORKSPACE_DIR:-$(pwd)}:/workspace -v ${DATA_MOUNT:-./data}:${DATA_MOUNT:-./data} \
  -w /workspace -e PYTHONPATH=/workspace sisa-routineguard:latest bash -c '
  for pm in '"$PAIRS"'; do
    bb=${pm%%:*}; mode=${pm##*:}
    echo "===== $bb / $mode ====="
    python -m backbone_compare.count_teach --backbone $bb --mode $mode --seed '"$SEED"' \
      --pools '"$SR"'/real_state_pools.npz \
      --out '"$RES"'/teach_'"$TAG"'_${bb}_${mode}.json
  done; echo ALL_DONE' > "$HOSTRES/$TAG.log" 2>&1
echo "exit=$?  log=$HOSTRES/$TAG.log"
