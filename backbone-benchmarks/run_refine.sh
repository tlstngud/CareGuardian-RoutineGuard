#!/usr/bin/env bash
# Refinement ablation: SISA vs Transformer x {raw, feat, coarse} x 3 seeds. MAX 2 CONTAINERS.
set -u
SR=${DATA_ROOT:-./data}/synth_routine
RES=/workspace/backbone_compare/results
HOSTRES=${WORKSPACE_DIR:-$(pwd)}/backbone_compare/results
GA=${GA:-1}; GB=${GB:-2}

lane(){  # bb gpu
  docker run --rm --gpus "\"device=$2\"" --shm-size=16g -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -v ${WORKSPACE_DIR:-$(pwd)}:/workspace -v ${DATA_MOUNT:-./data}:${DATA_MOUNT:-./data} \
    -w /workspace -e PYTHONPATH=/workspace sisa-routineguard:latest bash -c "
    for rep in coarse feat raw; do for s in 0 1 2; do
      python -m backbone_compare.sisfall_refine --backbone $1 --rep \$rep --seed \$s --epochs 60 \
        --data $SR/sisfall_refine.npz --out $RES/refine_$1_\${rep}_s\${s}.json 2>/dev/null
    done; done; echo $1 DONE"
}
lane sisa        $GA > "$HOSTRES/refine_sisa.log" 2>&1 &
LS=$!
lane transformer $GB > "$HOSTRES/refine_tf.log" 2>&1 &
LT=$!
echo "2 containers: sisa(gpu$GA) tf(gpu$GB)"
wait $LS; wait $LT; echo "ALL DONE"
