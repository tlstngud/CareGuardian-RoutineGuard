#!/usr/bin/env bash
# Context-length sweep: history 30/90/180/365 days (90..1095 slots), fixed small model d=128.
# Tests whether SISA's long-context advantage emerges as the history sequence grows.
# MAX 2 CONTAINERS: SISA->GPU1, Transformer->GPU2.
set -u
IMG=sisa-routineguard:latest
SR=${DATA_ROOT:-./data}/synth_routine
RES=/workspace/backbone_compare/results
HOSTRES=${WORKSPACE_DIR:-$(pwd)}/backbone_compare/results

run(){  # bb days gpu
  local bb=$1 dd=$2 gpu=$3
  echo ">>> $bb days=$dd"
  docker run --rm --gpus "\"device=$gpu\"" --shm-size=16g -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -v ${WORKSPACE_DIR:-$(pwd)}:/workspace -v ${DATA_MOUNT:-./data}:${DATA_MOUNT:-./data} \
    -w /workspace -e PYTHONPATH=/workspace "$IMG" \
    python -m backbone_compare.routine_scale --backbone $bb --d 128 --n-layer 2 --d-ff 256 --hard --days-back $dd \
      --batch 24 --epochs 18 --steps 150 --patience 6 --val-n 700 --test-n 1200 \
      --pop "$SR/population_v2.npz" --arch "$SR/archetypes_v2.json" --pools "$SR/real_state_pools.npz" \
      --tag ctx$dd --out "$RES/ctx_${bb}_${dd}d.json"
}

lane(){ for dd in 30 90 180 365; do run $1 $dd $2; done; }

lane sisa        1 > "$HOSTRES/ctx_lane_sisa.log" 2>&1 &
LS=$!
lane transformer 2 > "$HOSTRES/ctx_lane_tf.log" 2>&1 &
LT=$!
echo "2 containers: sisa(pid=$LS,gpu1) tf(pid=$LT,gpu2)"
wait $LS; echo "sisa done"; wait $LT; echo "tf done"; echo "ALL DONE"
