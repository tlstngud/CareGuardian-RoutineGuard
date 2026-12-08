#!/usr/bin/env bash
# Paper-2: v7 444M with the official SAC SISA history path vs the v7 path — pre-flight + sequential GPU queue.
#
#   scripts/run_p2sac.sh preflight      read-only checks (quarantine up, GPU free, disk, env, sisa sha256)
#   scripts/run_p2sac.sh smoke          S1 CPU tests, S2 verify_p2sac.py (V1-V9), S3 2-epoch decline smoke (both paths)
#                                       (+ torch vs triton_fused parity on the sisa_sac smoke checkpoint; warn only)
#   scripts/run_p2sac.sh gate           S4 decline gate (8 x 150, sisa_sac seed 0): no NaN, AUROC(real) >= .95, H1 > 0
#   scripts/run_p2sac.sh full           18 runs: 3 tasks x seeds x {sisa_sac, v7}, paired order
#   scripts/run_p2sac.sh eval           eval_history_suite.py per checkpoint + watch_hard_benchmark.py (decline)
#                                       + verify_p2sac.py --parity-ckpt on every sisa_sac checkpoint (plan risk 12;
#                                       deployment check, warn only -> results/parity_fused_vs_torch.json)
#   scripts/run_p2sac.sh aggregate      scripts/aggregate_p2sac.py -> results/aggregate.{md,json}
#   scripts/run_p2sac.sh all            preflight smoke gate full eval aggregate
#
# About 11 GPU-hours on one 4090 for "all". Needs the user's go-ahead first (plan §0: SAC citation timing and
# the not-frozen reading of "keep adapter/hourslot unchanged").
# One container per run, strictly sequential; the queue stops at the first non-zero exit (no retries).
# A run whose summary JSON and checkpoint both exist is skipped, so the queue can be resumed.
# Never stops or restarts anyone's container; never writes to /data (read-only) or to the repo (mounted :ro).
#
# Env overrides: P2SAC_GPU (default 0), P2SAC_SEEDS ("0 1 2"), P2SAC_MIN_FREE_MIB (22000), P2SAC_GRAD_ACCUM (1),
#                P2SAC_TASKS ("decline absolute person").
set -euo pipefail

REPO_HOST=${WORKSPACE_DIR:-$(pwd)}
SAC_HOST=${SISA_REPO_DIR:-../sisa}
BASE=${OUTPUT_ROOT:-./outputs}/p2sac
CKPT_DIR=$BASE/ckpt
RES=$BASE/results
LOGS=$BASE/logs
HOMEDIR=$BASE/home
CACHE=$BASE/cache
IMG=pytorch/pytorch:2.5.1-cuda11.8-cudnn9-devel
PY=${OUTPUT_ROOT:-./outputs}/envs/sisa_t37/bin/python
V7CKPT=${DATA_ROOT:-./data}/stage5_full_v7.pt
GPU=${P2SAC_GPU:-0}
SEEDS=${P2SAC_SEEDS:-"0 1 2"}
TASKS=${P2SAC_TASKS:-"decline absolute person"}
MIN_FREE_MIB=${P2SAC_MIN_FREE_MIB:-22000}
GRAD_ACCUM=${P2SAC_GRAD_ACCUM:-1}
MIN_DISK_GB=40

die() { echo "[p2sac] STOP: $*" >&2; exit 1; }
log() { echo "[p2sac $(date '+%F %T')] $*"; }

mkdir -p "$CKPT_DIR" "$RES" "$LOGS" "$HOMEDIR" "$CACHE/triton" "$CACHE/inductor"

sisa_sha() { cat "$SAC_HOST"/src/sisa/modeling.py "$SAC_HOST"/src/sisa/functional.py "$SAC_HOST"/src/sisa/config.py | sha256sum | cut -d' ' -f1; }

# ------------------------------------------------------------------------------------------------ pre-flight
gpu_checks() {
  if [ "$GPU" = "0" ]; then
    docker ps --filter name='^gpu0_quarantine$' --filter status=running --format '{{.Names}}' | grep -qx gpu0_quarantine \
      || die "gpu0_quarantine is not running: GPU0's bad VRAM page is not held (do NOT restart it while GPU0 is busy)"
  fi
  local free
  free=$(nvidia-smi --id="$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -dc '0-9')
  [ -n "$free" ] && [ "$free" -ge "$MIN_FREE_MIB" ] || die "GPU$GPU has ${free:-?} MiB free (< $MIN_FREE_MIB)"
  log "GPU$GPU free ${free} MiB"
}

preflight() {
  gpu_checks
  local avail
  avail=$(df -BG --output=avail ${DATA_MOUNT:-./data} | tail -1 | tr -dc '0-9')
  [ "$avail" -ge "$MIN_DISK_GB" ] || die "${DATA_MOUNT:-./data} has ${avail} GB free (< $MIN_DISK_GB)"
  [ -z "${RG_BACKBONE:-}" ] || die "RG_BACKBONE is set"
  [ -z "${SISA_REPO_PATH:-}" ] || die "SISA_REPO_PATH is set"
  [ -r "$V7CKPT" ] || die "v7 checkpoint missing: $V7CKPT"
  SISA_SHA=$(sisa_sha)
  local head dirty
  head=$(git -C "$SAC_HOST" rev-parse HEAD 2>/dev/null || echo "n/a")
  dirty=$(git -C "$SAC_HOST" status --porcelain -- src/sisa 2>/dev/null | wc -l || echo "n/a")
  echo "$(date '+%F %T') sisa_sha256=$SISA_SHA sac_head=$head sac_src_dirty_files=$dirty gpu=$GPU" >> "$BASE/preflight.log"
  log "disk ${avail} GB free; sisa sha256 $SISA_SHA (sac HEAD $head, dirty files in src/sisa: $dirty)"
}

# ------------------------------------------------------------------------------------------------ containers
COMMON_ENV=(-u 1003:1003 -e HOME="$HOMEDIR" -e USER=p2sac -e LOGNAME=p2sac -e PYTHONNOUSERSITE=1
            -e PYTHONDONTWRITEBYTECODE=1 -e TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
            -e TRITON_CACHE_DIR="$CACHE/triton" -e TORCHINDUCTOR_CACHE_DIR="$CACHE/inductor"
            -e OMP_NUM_THREADS=4 -e PYTHONPATH=/workspace/sisa-routineguard:/ext/sisa-sac/src
            -v "$REPO_HOST":/workspace:ro -v ${DATA_MOUNT:-./data}:${DATA_MOUNT:-./data} -v /data:/data:ro
            -v "$SAC_HOST":/ext/sisa-sac:ro -w /workspace/sisa-routineguard)

# drun NAME LOG python-args...   (GPU container)
drun() {
  local name=$1 logf=$2; shift 2
  docker run --rm --name "$name" --gpus "\"device=$GPU\"" --shm-size=16g \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "${COMMON_ENV[@]}" \
    "$IMG" "$PY" "$@" 2>&1 | tee "$logf"
  return "${PIPESTATUS[0]}"
}

# crun NAME LOG python-args...   (CPU-only container: no --gpus, no nvidia devices)
crun() {
  local name=$1 logf=$2; shift 2
  docker run --rm --name "$name" "${COMMON_ENV[@]}" "$IMG" "$PY" "$@" 2>&1 | tee "$logf"
  return "${PIPESTATUS[0]}"
}

task_cmd() {   # prints the trainer + the exact July flags of the task
  case "$1" in
    decline)  echo "personal_finetune_decline.py --reset-history --epochs 18 --steps 250 --lr 6e-5 --eval-batches 64" ;;
    absolute) echo "personal_finetune2.py --reset-history --epochs 6 --steps 150 --lr 6e-5 --eval-batches 48" ;;
    person)   echo "personal_finetune.py --reset-history --epochs 24 --steps 250 --lr 6e-5 --PS 1.0 --eval-batches 64" ;;
    *) die "unknown task $1" ;;
  esac
}

path_flags() {
  if [ "$1" = "sisa_sac" ]; then echo "--history-path sisa_sac --attn-impl triton_fused"; else echo "--history-path v7"; fi
}

# train_run TAG HP SEED trainer-args...
train_run() {
  local tag=$1 hp=$2 seed=$3; shift 3
  local summ=$RES/$tag.json ck=$CKPT_DIR/$tag.pt
  if [ -f "$summ" ] && [ -f "$ck" ]; then log "[skip] $tag (summary + checkpoint exist)"; return 0; fi
  gpu_checks
  log "train $tag"
  # shellcheck disable=SC2046
  drun "p2sac_$tag" "$LOGS/$tag.log" "$@" $(path_flags "$hp") --seed "$seed" --batch 4 --grad-accum "$GRAD_ACCUM" \
    --ckpt "$V7CKPT" --out-ckpt "$ck" --summary-json "$summ" || die "$tag exited non-zero (log: $LOGS/$tag.log)"
  check_finite "$summ"
}

check_finite() {   # no NaN loss / AUROC in a trainer summary
  python3 - "$1" <<'EOF' || die "non-finite values in $1 (on GPU0 treat as suspect hardware first)"
import json, math, sys
s = json.load(open(sys.argv[1]))
bad = [(e["epoch"], k) for e in s["epochs"] for k in ("loss", "auroc_real", "auroc_zeroed")
       if e.get(k) is None or (isinstance(e.get(k), float) and math.isnan(e[k]))]
sys.exit(1 if bad else 0)
EOF
}

# ------------------------------------------------------------------------------------------------ steps
smoke() {
  preflight
  log "S1 CPU tests"
  crun p2sac_s1_cpu "$LOGS/s1_cpu_tests.log" tests/test_history_reader.py || die "S1 CPU tests failed"
  gpu_checks
  log "S2 verify_p2sac.py (V1-V9)"
  drun p2sac_s2_verify "$LOGS/s2_verify.log" scripts/verify_p2sac.py --expect-sha "$SISA_SHA" \
    --json-out "$RES/verify_p2sac.json" || die "S2 verify failed"
  for hp in sisa_sac v7; do
    local tag=smoke_decline_${hp}_s0
    # shellcheck disable=SC2046
    train_run "$tag" "$hp" 0 personal_finetune_decline.py --reset-history --epochs 2 --steps 60 --lr 6e-5 --eval-batches 16
    gpu_checks
    drun "p2sac_${tag}_suite" "$LOGS/$tag.suite.log" eval_history_suite.py --task decline --eval-batches 16 \
      --ckpt "$CKPT_DIR/$tag.pt" --trainer-summary "$RES/$tag.json" --tag "$tag" --json-out "$RES/$tag.suite.json" \
      || die "S3 eval suite on $tag failed"
    python3 - "$RES/$tag.json" "$RES/$tag.suite.json" "$hp" <<'EOF' || die "S3 smoke criteria failed for $tag"
import json, sys
s, q, hp = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), sys.argv[3]
ep = s["epochs"]; ok = True
def chk(name, cond, detail=""):
    global ok; ok &= bool(cond); print(f"  [S3] {'PASS' if cond else 'FAIL'} {name} {detail}")
chk("loss ep1 < ep0", ep[-1]["loss"] < ep[0]["loss"], f"{ep[0]['loss']:.4f} -> {ep[-1]['loss']:.4f}")
if hp == "sisa_sac":
    chk("resolved attn impl == triton_fused", s["attn_impl_resolved"] == "triton_fused", s["attn_impl_resolved"])
gib = s.get("max_memory_allocated_gib") or 0
chk("max_memory_allocated <= 21 GiB (else use P2SAC_GRAD_ACCUM=2)", gib <= 21.0, f"{gib:.2f} GiB")
print(f"  [S3] info s/step = {s['s_per_step']:.3f}  wall = {s['wall_s']/60:.1f} min")
chk("load_for_eval(strict) reproduces last-epoch AUROCs within 1e-3", q.get("cross_check", {}).get("ok"),
    q.get("cross_check", {}).get("items"))
sys.exit(0 if ok else 1)
EOF
  done
  # plan risk 12 early look: the smoke reader has trained W_C != 0 (S2's V6 pass 2 is the blocking parity check)
  gpu_checks
  drun p2sac_s3_parity "$LOGS/s3_parity.log" scripts/verify_p2sac.py --expect-sha "$SISA_SHA" \
    --parity-ckpt "$CKPT_DIR/smoke_decline_sisa_sac_s0.pt" --json-out "$RES/parity_smoke.json" \
    || log "WARN: torch vs triton_fused parity failed on the smoke checkpoint (see $LOGS/s3_parity.log; deployment only)"
  log "smoke OK"
}

gate() {
  preflight
  local tag=gate_decline_sisa_sac_s0
  train_run "$tag" sisa_sac 0 personal_finetune_decline.py --reset-history --epochs 8 --steps 150 --lr 6e-5 --eval-batches 40
  python3 - "$RES/$tag.json" <<'EOF' || die "S4 gate failed (go/no-go only; not a model-selection step)"
import json, sys
f = json.load(open(sys.argv[1]))["final"]
ok = f["auroc_real"] >= 0.95 and f["h1_gap"] > 0
print(f"  [S4] {'PASS' if ok else 'FAIL'} AUROC(real)={f['auroc_real']:.4f} (>= .95) H1_gap={f['h1_gap']:+.4f} (> 0) "
      f"FAR_dip={f['far_dip']:.3f}  [July v7 decline_smoke: 0.9985 / 0.8106]")
sys.exit(0 if ok else 1)
EOF
  log "gate OK"
}

full() {
  preflight
  for task in $TASKS; do
    for seed in $SEEDS; do
      for hp in sisa_sac v7; do            # paired order: a partial queue is still a paired comparison
        # shellcheck disable=SC2046
        train_run "${task}_${hp}_s${seed}" "$hp" "$seed" $(task_cmd "$task")
      done
    done
  done
  log "full matrix done"
}

evaluate() {
  preflight
  local watch_args=(--ckpt "v7_init=$V7CKPT")
  local parity_args=()
  for task in $TASKS; do
    for seed in $SEEDS; do
      for hp in sisa_sac v7; do
        local tag=${task}_${hp}_s${seed}
        [ -f "$CKPT_DIR/$tag.pt" ] || { log "[eval] no checkpoint for $tag, skipped"; continue; }
        if [ ! -f "$RES/$tag.suite.json" ]; then
          gpu_checks
          drun "p2sac_${tag}_suite" "$LOGS/$tag.suite.log" eval_history_suite.py --task "$task" --ckpt "$CKPT_DIR/$tag.pt" \
            --trainer-summary "$RES/$tag.json" --tag "$tag" --json-out "$RES/$tag.suite.json" || die "eval suite $tag failed"
        fi
        if [ "$task" = decline ]; then watch_args+=(--ckpt "$tag=$CKPT_DIR/$tag.pt"); fi
        if [ "$hp" = sisa_sac ]; then parity_args+=(--parity-ckpt "$CKPT_DIR/$tag.pt"); fi
      done
    done
  done
  if [ ! -f "$RES/watch_hard.json" ]; then
    gpu_checks
    drun p2sac_watch_hard "$LOGS/watch_hard.log" watch_hard_benchmark.py "${watch_args[@]}" --json-out "$RES/watch_hard.json" \
      || die "watch_hard failed"
  fi
  if [ "${#parity_args[@]}" -gt 0 ] && [ ! -f "$RES/parity_fused_vs_torch.json" ]; then
    gpu_checks
    drun p2sac_parity "$LOGS/parity_fused_vs_torch.log" scripts/verify_p2sac.py --expect-sha "$SISA_SHA" \
      "${parity_args[@]}" --json-out "$RES/parity_fused_vs_torch.json" \
      || log "WARN: torch vs triton_fused parity failed on a trained checkpoint (plan risk 12, deployment only; see $LOGS/parity_fused_vs_torch.log)"
  fi
  log "eval done"
}

aggregate() {
  crun p2sac_aggregate "$LOGS/aggregate.log" scripts/aggregate_p2sac.py --results "$RES" \
    --json-out "$RES/aggregate.json" --md-out "$RES/aggregate.md" || die "aggregate failed"
}

# T2 ablation (pre-registered in the plan): today's 180 minute tokens instead of 3 slot CLS tokens.
# Tasks via P2SAC_TASKS (default decline absolute); tags *_sisa_sac_t2_s*; suite + watch_hard (decline) afterwards.
t2() {
  preflight
  local tasks=${P2SAC_TASKS_T2:-"decline absolute"} watch_args=(--ckpt "v7_init=$V7CKPT")
  for task in $tasks; do
    for seed in $SEEDS; do
      local tag=${task}_sisa_sac_t2_s${seed}
      # shellcheck disable=SC2046
      train_run "$tag" sisa_sac "$seed" $(task_cmd "$task") --reader-tokens T2
      if [ ! -f "$RES/$tag.suite.json" ]; then
        gpu_checks
        drun "p2sac_${tag}_suite" "$LOGS/$tag.suite.log" eval_history_suite.py --task "$task" --ckpt "$CKPT_DIR/$tag.pt" \
          --trainer-summary "$RES/$tag.json" --tag "$tag" --json-out "$RES/$tag.suite.json" || die "eval suite $tag failed"
      fi
      if [ "$task" = decline ]; then watch_args+=(--ckpt "$tag=$CKPT_DIR/$tag.pt"); fi
    done
  done
  if [ "${#watch_args[@]}" -gt 2 ] && [ ! -f "$RES/watch_hard_t2.json" ]; then
    gpu_checks
    drun p2sac_watch_hard_t2 "$LOGS/watch_hard_t2.log" watch_hard_benchmark.py "${watch_args[@]}" --json-out "$RES/watch_hard_t2.json" \
      || die "watch_hard t2 failed"
  fi
  log "t2 ablation done"
}

case "${1:-}" in
  t2) t2 ;;
  preflight) preflight ;;
  smoke) smoke ;;
  gate) gate ;;
  full) full ;;
  eval) evaluate ;;
  aggregate) aggregate ;;
  all) smoke; gate; full; evaluate; aggregate ;;
  *) sed -n '2,20p' "$0"; exit 2 ;;
esac
