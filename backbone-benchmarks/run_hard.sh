#!/usr/bin/env bash
# HARD-mode size sweep, MAX 2 CONTAINERS: SISA->GPU1 lane, Transformer->GPU2 lane.
# Subtle relative anomalies -> reason_match has headroom -> can reveal backbone/size effects.
set -u
IMG=sisa-routineguard:latest
SR=${DATA_ROOT:-./data}/synth_routine
RES=/workspace/backbone_compare/results
HOSTRES=${WORKSPACE_DIR:-$(pwd)}/backbone_compare/results

run(){  # bb d nl dff batch epochs steps gpu gc
  local bb=$1 d=$2 nl=$3 dff=$4 bs=$5 ep=$6 st=$7 gpu=$8 gc=$9
  local gcf=""; [ "$gc" = 1 ] && gcf="--grad-ckpt"
  echo ">>> $bb d=$d"
  docker run --rm --gpus "\"device=$gpu\"" --shm-size=16g -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -v ${WORKSPACE_DIR:-$(pwd)}:/workspace -v ${DATA_MOUNT:-./data}:${DATA_MOUNT:-./data} \
    -w /workspace -e PYTHONPATH=/workspace "$IMG" \
    python -m backbone_compare.routine_scale --backbone $bb --d $d --n-layer $nl --d-ff $dff $gcf --hard \
      --batch $bs --epochs $ep --steps $st --patience 6 --val-n 800 --test-n 1500 \
      --pop "$SR/population_v2.npz" --arch "$SR/archetypes_v2.json" --pools "$SR/real_state_pools.npz" \
      --tag h$d --out "$RES/hard_${bb}_d${d}.json"
}

lane(){  # bb gpu
  run $1 128 2 256  32 15 200 $2 0
  run $1 256 3 640  32 15 200 $2 0
  run $1 512 4 1280 32 12 180 $2 0
  run $1 896 5 2304 16 12 150 $2 1
}

lane sisa        1 > "$HOSTRES/hard_lane_sisa.log" 2>&1 &
LS=$!
lane transformer 2 > "$HOSTRES/hard_lane_tf.log" 2>&1 &
LT=$!
echo "2 containers: sisa(pid=$LS,gpu1) transformer(pid=$LT,gpu2)"
wait $LS; echo "sisa lane done"
wait $LT; echo "tf lane done"
echo "ALL DONE"
