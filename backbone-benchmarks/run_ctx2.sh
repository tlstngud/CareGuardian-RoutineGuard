#!/usr/bin/env bash
# Context-length sweep v2 (clean): 1 CONTAINER on free GPU1, grad-ckpt + batch16 so 365 days fits,
# 22 epochs so long-context converges. Matched pairs per context length.
set -u
SR=${DATA_ROOT:-./data}/synth_routine
RES=/workspace/backbone_compare/results
docker run --rm --gpus "\"device=1\"" --shm-size=16g -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v ${WORKSPACE_DIR:-$(pwd)}:/workspace -v ${DATA_MOUNT:-./data}:${DATA_MOUNT:-./data} \
  -w /workspace -e PYTHONPATH=/workspace sisa-routineguard:latest bash -c '
  base="--d 128 --n-layer 2 --d-ff 256 --hard --grad-ckpt --batch 16 --epochs 22 --steps 160 --patience 8 \
        --val-n 700 --test-n 1200 --pop '"$SR"'/population_v2.npz --arch '"$SR"'/archetypes_v2.json --pools '"$SR"'/real_state_pools.npz"
  for dd in 30 90 180 365; do
    for bb in sisa transformer; do
      echo "=== $bb days=$dd ==="
      python -m backbone_compare.routine_scale --backbone $bb --days-back $dd $base \
        --tag c2$dd --out '"$RES"'/ctx2_${bb}_${dd}d.json
    done
  done
  echo CTX2_DONE' > ${WORKSPACE_DIR:-$(pwd)}/backbone_compare/results/ctx2.log 2>&1
