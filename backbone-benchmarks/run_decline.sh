#!/usr/bin/env bash
# HARDEST bench: sustained-decline change-point + LENGTH EXTRAPOLATION.
# SINGLE container (respects <=2 constraint), sequential backbones x seeds, on a GPU with >=18GB free.
set -u
TAG=${TAG:-pilot}
TASK=${TASK:-decline}; CVAL=${CVAL:-6}
BBS=${BBS:-"transformer sisa sisa2"}
SEEDS=${SEEDS:-"0"}
TRAINLEN=${TRAINLEN:-48}; TESTLENS=${TESTLENS:-"48,96,192,384"}; K=${K:-14}; NOISE=${NOISE:-0.15}
D=${D:-128}; NL=${NL:-4}; DFF=${DFF:-256}; DS=${DS:-32}
EPOCHS=${EPOCHS:-14}; STEPS=${STEPS:-120}; VALN=${VALN:-1600}; TESTN=${TESTN:-1600}
SR=${DATA_ROOT:-./data}/synth_routine
RES=/workspace/backbone_compare/results
HOSTRES=${WORKSPACE_DIR:-$(pwd)}/backbone_compare/results

G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' '$2>18000{print $1; exit}')
[ -z "$G" ] && { echo "NO_FREE_GPU (>=18GB) — aborting"; exit 1; }
echo "using GPU=$G  tag=$TAG  bbs=[$BBS] seeds=[$SEEDS] train_len=$TRAINLEN test=[$TESTLENS] K=$K d=$D nl=$NL"

docker run --rm --gpus "\"device=$G\"" --shm-size=16g -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v ${WORKSPACE_DIR:-$(pwd)}:/workspace -v ${DATA_MOUNT:-./data}:${DATA_MOUNT:-./data} \
  -w /workspace -e PYTHONPATH=/workspace sisa-routineguard:latest bash -c '
  for bb in '"$BBS"'; do for s in '"$SEEDS"'; do
    echo "===== bb=$bb seed=$s ====="
    python -m backbone_compare.decline_hard --backbone $bb --seed $s --task '"$TASK"' --C '"$CVAL"' \
      --train-len '"$TRAINLEN"' --test-lens '"$TESTLENS"' --K '"$K"' --noise '"$NOISE"' \
      --d '"$D"' --n-layer '"$NL"' --d-ff '"$DFF"' --d-state '"$DS"' \
      --epochs '"$EPOCHS"' --steps '"$STEPS"' --val-n '"$VALN"' --test-n '"$TESTN"' \
      --pools '"$SR"'/real_state_pools.npz \
      --out '"$RES"'/decline_'"$TAG"'_${bb}_s${s}.json
  done; done; echo ALL_DONE' > "$HOSTRES/decline_$TAG.log" 2>&1
echo "exit=$?  log=$HOSTRES/decline_$TAG.log"
