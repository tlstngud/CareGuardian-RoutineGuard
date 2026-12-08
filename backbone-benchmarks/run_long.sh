#!/usr/bin/env bash
# LONG-raw crossover: SISA vs Transformer at seq 512/1024/2048 (ds 4/2/1), 3 seeds. MAX 2 CONTAINERS.
set -u
SR=${DATA_ROOT:-./data}/synth_routine
RES=/workspace/backbone_compare/results
HOSTRES=${WORKSPACE_DIR:-$(pwd)}/backbone_compare/results
GA=${GA:-1}; GB=${GB:-2}
lane(){
  docker run --rm --gpus "\"device=$2\"" --shm-size=16g -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -v ${WORKSPACE_DIR:-$(pwd)}:/workspace -v ${DATA_MOUNT:-./data}:${DATA_MOUNT:-./data} \
    -w /workspace -e PYTHONPATH=/workspace sisa-routineguard:latest bash -c "
    for ds in 4 2 1; do for s in 0 1 2; do
      python -m backbone_compare.sisfall_refine --backbone $1 --rep raw --ds \$ds --batch 16 --epochs 60 --seed \$s \
        --data $SR/sisfall_long.npz --out $RES/long_$1_ds\${ds}_s\${s}.json 2>/dev/null
    done; done; echo $1 DONE"
}
lane sisa        $GA > "$HOSTRES/long_sisa.log" 2>&1 &
LS=$!
lane transformer $GB > "$HOSTRES/long_tf.log" 2>&1 &
LT=$!
echo "2 containers: sisa(gpu$GA) tf(gpu$GB)"
wait $LS; wait $LT; echo "ALL DONE"
