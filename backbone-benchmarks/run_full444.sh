#!/usr/bin/env bash
# FAITHFUL full-444M benchmark — single container on the FREEST GPU (only 1 GPU is free),
# sequential: SISA x2 seeds + Transformer x2 seeds. bs=6 (safe on 24GB for 444M).
set -u
RES=/workspace/backbone_compare/results
HOSTRES=${WORKSPACE_DIR:-$(pwd)}/backbone_compare/results
# pick a GPU with >=18GB free (444M bs=4 needs ~17GB); fail loudly if none
G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' '$2>18000{print $1; exit}')
[ -z "$G" ] && { echo "NO_FREE_GPU (>=18GB) — aborting"; exit 1; }
echo "using GPU=$G (>=18GB free)"
docker run --rm --gpus "\"device=$G\"" --shm-size=16g -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v ${WORKSPACE_DIR:-$(pwd)}:/workspace -v ${DATA_MOUNT:-./data}:${DATA_MOUNT:-./data} -v /data:/data \
  -w /workspace/sisa-routineguard -e PYTHONPATH=/workspace/sisa-routineguard sisa-routineguard:latest bash -c '
  for bb in sisa transformer; do
    for s in 0 1; do
      echo "=== RG_BACKBONE=$bb seed=$s ==="
      RG_BACKBONE=$bb python stage5_bench.py --synthetic-n 768 --batch 4 --epochs 10 --seed $s \
        --out '"$RES"'/full444_${bb}_s${s}.json
    done
  done; echo ALL_DONE' > "$HOSTRES/full444.log" 2>&1
