#!/usr/bin/env bash
# Size-scaling sweep: SISA vs Transformer matched sizes 0.8M -> 250M, 3-GPU distributed.
set -u
IMG=sisa-routineguard:latest
SR=${DATA_ROOT:-./data}/synth_routine
RES=/workspace/backbone_compare/results
HOSTRES=${WORKSPACE_DIR:-$(pwd)}/backbone_compare/results
mkdir -p "$HOSTRES"

run(){  # bb d nl dff batch epochs steps gpu gc(0/1)
  local bb=$1 d=$2 nl=$3 dff=$4 bs=$5 ep=$6 st=$7 gpu=$8 gc=$9
  local gcf=""; [ "$gc" = 1 ] && gcf="--grad-ckpt"
  echo ">>> $bb d=$d (gpu $gpu)"
  docker run --rm --gpus "\"device=$gpu\"" --shm-size=16g -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -v ${WORKSPACE_DIR:-$(pwd)}:/workspace -v ${DATA_MOUNT:-./data}:${DATA_MOUNT:-./data} \
    -w /workspace -e PYTHONPATH=/workspace "$IMG" \
    python -m backbone_compare.routine_scale --backbone $bb --d $d --n-layer $nl --d-ff $dff $gcf \
      --batch $bs --epochs $ep --steps $st --patience 4 \
      --pop "$SR/population_v2.npz" --arch "$SR/archetypes_v2.json" --pools "$SR/real_state_pools.npz" \
      --tag d$d --out "$RES/scale_${bb}_d${d}.json"
}

# Lane GPU0: SISA small/mid
( run sisa 128 2 256  32 14 200 0 0
  run sisa 256 3 640  32 12 200 0 0
  run sisa 512 4 1280 32 10 180 0 0
  run sisa 896 5 2304 16  8 150 0 1 ) > "$HOSTRES/scale_lane0.log" 2>&1 &
L0=$!
# Lane GPU1: Transformer small/mid
( run transformer 128 2 256  32 14 200 1 0
  run transformer 256 3 640  32 12 200 1 0
  run transformer 512 4 1280 32 10 180 1 0
  run transformer 896 5 2304 16  8 150 1 1 ) > "$HOSTRES/scale_lane1.log" 2>&1 &
L1=$!
# Lane GPU2: the slow 250M pair
( run sisa        1280 6 3328 8 6 120 2 1
  run transformer 1280 6 3328 8 6 120 2 1 ) > "$HOSTRES/scale_lane2.log" 2>&1 &
L2=$!
echo "lanes: $L0 $L1 $L2"
wait $L0; echo "lane0 done"
wait $L1; echo "lane1 done"
wait $L2; echo "lane2 done"
echo "ALL DONE"
