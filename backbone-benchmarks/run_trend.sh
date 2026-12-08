#!/usr/bin/env bash
# HARD long-range routine task (rhythm: matched-marginal, no local tell) — SISA vs Transformer
# across a 48x context-length range. MAX 2 CONTAINERS (SISA->GPU $GA, Transformer->GPU $GB).
set -u
AMP=${AMP:-0.24}; NOISE=${NOISE:-0.22}; PERIOD=${PERIOD:-7}
GA=${GA:-1}; GB=${GB:-2}
SR=${DATA_ROOT:-./data}/synth_routine
RES=/workspace/backbone_compare/results
HOSTRES=${WORKSPACE_DIR:-$(pwd)}/backbone_compare/results

run(){  # bb D gpu
  local bb=$1 D=$2 gpu=$3 gc=""
  [ "$D" -ge 365 ] && gc="--grad-ckpt"
  echo ">>> $bb D=$D"
  docker run --rm --gpus "\"device=$gpu\"" --shm-size=16g -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -v ${WORKSPACE_DIR:-$(pwd)}:/workspace -v ${DATA_MOUNT:-./data}:${DATA_MOUNT:-./data} \
    -w /workspace -e PYTHONPATH=/workspace sisa-routineguard:latest \
    python -m backbone_compare.routine_trend --backbone $bb --task rhythm --days $D \
      --amp $AMP --noise $NOISE --period $PERIOD $gc \
      --epochs 22 --steps 150 --batch 64 --patience 7 --pools "$SR/real_state_pools.npz" \
      --out "$RES/trend_${bb}_D${D}.json"
}
lane(){ for D in 30 90 180 365 730 1460; do run $1 $D $2; done; }

lane sisa        $GA > "$HOSTRES/trend_lane_sisa.log" 2>&1 &
LS=$!
lane transformer $GB > "$HOSTRES/trend_lane_tf.log" 2>&1 &
LT=$!
echo "2 containers: sisa(pid=$LS,gpu$GA) tf(pid=$LT,gpu$GB) amp=$AMP noise=$NOISE"
wait $LS; echo "sisa done"; wait $LT; echo "tf done"; echo "ALL DONE"
