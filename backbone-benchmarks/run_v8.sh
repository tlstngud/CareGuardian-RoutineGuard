#!/usr/bin/env bash
# v8 candidate: SISA-2 vs Transformer on the hard rhythm long-range task. MAX 2 CONTAINERS.
set -u
SR=${DATA_ROOT:-./data}/synth_routine
RES=/workspace/backbone_compare/results
HOSTRES=${WORKSPACE_DIR:-$(pwd)}/backbone_compare/results
GA=${GA:-1}; GB=${GB:-2}
lane(){  # bb gpu
  docker run --rm --gpus "\"device=$2\"" --shm-size=16g -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -v ${WORKSPACE_DIR:-$(pwd)}:/workspace -v ${DATA_MOUNT:-./data}:${DATA_MOUNT:-./data} \
    -w /workspace -e PYTHONPATH=/workspace sisa-routineguard:latest bash -c "
    for D in 30 90 180; do for s in 0 1 2; do
      python -m backbone_compare.routine_trend --backbone $1 --task rhythm --days \$D --amp 0.18 --noise 0.22 --period 7 \
        --seed \$s --epochs 35 --steps 150 --batch 64 --patience 10 --pools $SR/real_state_pools.npz \
        --out $RES/v8_$1_D\${D}_s\${s}.json 2>/dev/null
    done; done; echo $1 DONE"
}
lane sisa2       $GA > "$HOSTRES/v8_sisa2.log" 2>&1 &
LS=$!
lane transformer $GB > "$HOSTRES/v8_tf.log" 2>&1 &
LT=$!
echo "2 containers: sisa2(gpu$GA) transformer(gpu$GB)"
wait $LS; wait $LT; echo "ALL DONE"
