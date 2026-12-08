#!/usr/bin/env bash
# Retrieval (associative recall) axis. SINGLE container, sequential backbones, GPU override via $GPU.
set -u
TAG=${TAG:-rec}
BBS=${BBS:-"transformer sisa sisa2 mamba2"}
SEED=${SEED:-0}
EPOCHS=${EPOCHS:-18}; STEPS=${STEPS:-150}; K=${K:-6}
TRAINLS=${TRAINLS:-"32,48,64,96"}; TESTLS=${TESTLS:-"32,64,128,256"}
RES=/workspace/backbone_compare/results
HOSTRES=${WORKSPACE_DIR:-$(pwd)}/backbone_compare/results

G=${GPU:-}
[ -z "$G" ] && G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' '$2>18000{print $1; exit}')
[ -z "$G" ] && { echo "NO_FREE_GPU (>=18GB) — aborting"; exit 1; }
echo "using GPU=$G  bbs=[$BBS] seed=$SEED K=$K"

docker run --rm --gpus "\"device=$G\"" --shm-size=16g -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v ${WORKSPACE_DIR:-$(pwd)}:/workspace -v ${DATA_MOUNT:-./data}:${DATA_MOUNT:-./data} \
  -w /workspace -e PYTHONPATH=/workspace sisa-routineguard:latest bash -c '
  for bb in '"$BBS"'; do
    echo "===== $bb ====="
    python -m backbone_compare.recall --backbone $bb --seed '"$SEED"' --K '"$K"' \
      --train-Ls '"$TRAINLS"' --test-Ls '"$TESTLS"' \
      --epochs '"$EPOCHS"' --steps '"$STEPS"' --out '"$RES"'/recall_'"$TAG"'_${bb}_s'"$SEED"'.json
  done; echo ALL_DONE' > "$HOSTRES/$TAG.log" 2>&1
echo "exit=$?  log=$HOSTRES/$TAG.log"
