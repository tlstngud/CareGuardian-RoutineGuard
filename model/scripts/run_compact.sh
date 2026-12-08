#!/usr/bin/env bash
# Paper-2 compact models (~5M / ~10M, trained from scratch): sisa family (HourSISAEncoder + HistorySISAReader, all SAC
# SISA) vs v7 family (v7 block types, scaled down). Pre-registered in compact_design.md (scratchpad), sections 1-4.
#
#   scripts/run_compact.sh preflight   read-only checks (gpu0_quarantine up, GPU0 free, disk, env, sisa sha256)
#   scripts/run_compact.sh smoke       CPU tests (test_compact + test_history_reader) + 2-epoch decline smoke per
#                                      size x family (+ S10 sisa T2), eval_history_suite cross-check, smoke criteria
#   scripts/run_compact.sh sweep       LR grid {3e-5,1e-4,3e-4,1e-3,3e-3} x family x size x task, sweep seed 100
#                                      (disjoint from the final seeds), --eval-split val; then the edge rule (a
#                                      base-grid edge choice adds 1e-5 / 1e-2 for both families of that size x task)
#   scripts/run_compact.sh select      scripts/select_lr_compact.py -> results/lr_choice.json ("ok": true only on success)
#   scripts/run_compact.sh full        seeds 0 1 2, test split, chosen LR: 2 families x 2 sizes x 3 tasks = 36 runs
#   scripts/run_compact.sh t2          ablation: sisa family, T2 reader tokens, decline + absolute, 3 seeds, T1 LR = 12 runs
#   scripts/run_compact.sh eval        eval_history_suite.py per final checkpoint + watch_hard_benchmark.py (decline)
#   scripts/run_compact.sh bench       scripts/bench_compact.py (GPU0 exclusive: no other p2small container running)
#   scripts/run_compact.sh aggregate   scripts/aggregate_compact.py -> results/aggregate.{md,json}
#   scripts/run_compact.sh all         preflight smoke sweep select full t2 eval bench aggregate
#
# GPU0 by default; P2SMALL_GPU=1 (user-approved 2026-10-27, tf / mamba queue) -- never GPU2 (another session's
# queue). Every GPU container gets --gpus '"device=$GPU"'; on GPU0 it is started only while gpu0_quarantine (holds
# GPU0's bad VRAM page) is running; this script never stops, restarts or
# removes any container. Worker pool: P2SMALL_WORKERS concurrent containers (default 4). Each job's own exit code
# is captured (docker's rc, not a later command's); a job fails if rc != 0, its summary / json is missing, the
# summary has non-finite loss/AUROC/bce_real, or (eval) the trainer cross-check mismatches. Exception (the
# pre-registered sweep rule): a sweep run that ends non-finite (or crashes with the SAC FloatingPointError) is
# "excluded" (status ok; a crash leaves a sweep_*.excluded.json marker) and select_lr_compact.py skips it. A stage
# stops launching new jobs at the first failure, waits for the running ones and lists every failed job. Jobs whose
# outputs exist are skipped (resume) only when the summary's argv and tracked-file sha256 match the run about to
# be launched; otherwise the job fails as "stale" (move the old outputs away to rerun). Outputs:
# ${OUTPUT_ROOT:-./outputs}/p2small/{results,ckpt,logs}.
#
# Env overrides: P2SMALL_WORKERS (4), P2SMALL_SEEDS ("0 1 2"), P2SMALL_TASKS ("decline absolute person"),
#                P2SMALL_SIZES ("S10 S5"), P2SMALL_FAMILIES ("sisa v7"), P2SMALL_LRS ("3e-5 1e-4 3e-4 1e-3 3e-3"),
#                P2SMALL_MIN_FREE_MIB (3000, per job launch), P2SMALL_BENCH_ITERS (50), P2SMALL_OMP (4, OMP_NUM_THREADS
#                per container; use 2 with 8 workers on the 20-core host), P2SMALL_GPU (0 | 1), P2SMALL_PREFIX (container
#                names, p2small), P2SMALL_REPO_HOST (the dir mounted at /workspace), P2SMALL_BASE (outputs).
#   tf / mamba queue (amendment 2): P2SMALL_GPU=1 P2SMALL_PREFIX=p2tm P2SMALL_FAMILIES="tf mamba"
#     P2SMALL_BASE=${OUTPUT_ROOT:-./outputs}/p2small_tm P2SMALL_REPO_HOST=${OUTPUT_ROOT:-./outputs}/p2small_tm/code
set -euo pipefail

REPO_HOST=${P2SMALL_REPO_HOST:-${WORKSPACE_DIR:-$(pwd)}}   # tf / mamba queue: the code copy under p2small_tm
SAC_HOST=${SISA_REPO_DIR:-../sisa}
BASE=${P2SMALL_BASE:-${OUTPUT_ROOT:-./outputs}/p2small}    # override only for mock tests of this script
CKPT_DIR=$BASE/ckpt
RES=$BASE/results
LOGS=$BASE/logs
HOMEDIR=$BASE/home
CACHE=$BASE/cache
IMG=pytorch/pytorch:2.5.1-cuda11.8-cudnn9-devel
PY=${OUTPUT_ROOT:-./outputs}/envs/sisa_t37/bin/python
GPU=${P2SMALL_GPU:-0}
case "$GPU" in
  0|1) ;;                                   # GPU1: user-approved 2026-10-27 for the tf / mamba queue
  *) echo "[p2small] STOP: GPU0 / GPU1 only (GPU2 is another session's queue)" >&2; exit 1 ;;
esac
PFX=${P2SMALL_PREFIX:-p2small}              # container-name prefix (tf / mamba queue: p2tm)
WORKERS=${P2SMALL_WORKERS:-4}
SEEDS=${P2SMALL_SEEDS:-"0 1 2"}
TASKS=${P2SMALL_TASKS:-"decline absolute person"}
SIZES=${P2SMALL_SIZES:-"S10 S5"}
FAMS=${P2SMALL_FAMILIES:-"sisa v7"}
LRS=${P2SMALL_LRS:-"3e-5 1e-4 3e-4 1e-3 3e-3"}       # = select_lr_compact.BASE_GRID
SWEEP_SEED=100                                        # = select_lr_compact.SWEEP_SEED (final runs: seeds 0 1 2)
MIN_FREE_MIB=${P2SMALL_MIN_FREE_MIB:-3000}
T2FAM=""; case " $FAMS " in *" sisa "*) T2FAM=sisa_t2 ;; esac   # the T2 ablation belongs to the sisa family
BENCH_MIN_FREE_MIB=22000
BENCH_ITERS=${P2SMALL_BENCH_ITERS:-50}
MIN_DISK_GB=20

die() { echo "[p2small] STOP: $*" >&2; exit 1; }
log() { echo "[p2small $(date '+%F %T')] $*"; }

mkdir -p "$CKPT_DIR" "$RES" "$LOGS" "$HOMEDIR" "$CACHE/triton" "$CACHE/inductor" "$BASE/status"

sisa_sha() { cat "$SAC_HOST"/src/sisa/modeling.py "$SAC_HOST"/src/sisa/functional.py "$SAC_HOST"/src/sisa/config.py | sha256sum | cut -d' ' -f1; }

# ------------------------------------------------------------------------------------------------ checks
quarantine_up() {
  docker ps --filter name='^gpu0_quarantine$' --filter status=running --format '{{.Names}}' | grep -qx gpu0_quarantine
}

gpu_free_mib() { nvidia-smi --id="$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -dc '0-9'; }

gpu_checks() {   # gpu_checks [MIN_MIB]
  local need=${1:-$MIN_FREE_MIB} free
  if [ "$GPU" = 0 ]; then
    quarantine_up || die "gpu0_quarantine is not running: GPU0's bad VRAM page is not held (do NOT restart it while GPU0 is busy)"
  fi
  free=$(gpu_free_mib)
  [ -n "$free" ] && [ "$free" -ge "$need" ] || die "GPU$GPU has ${free:-?} MiB free (< $need)"
}

preflight() {
  gpu_checks
  local avail
  avail=$(df -BG --output=avail ${DATA_MOUNT:-./data} | tail -1 | tr -dc '0-9')
  [ "$avail" -ge "$MIN_DISK_GB" ] || die "${DATA_MOUNT:-./data} has ${avail} GB free (< $MIN_DISK_GB)"
  [ -z "${RG_BACKBONE:-}" ] || die "RG_BACKBONE is set"
  [ -z "${SISA_REPO_PATH:-}" ] || die "SISA_REPO_PATH is set"
  SISA_SHA=$(sisa_sha)
  echo "$(date '+%F %T') sisa_sha256=$SISA_SHA gpu=$GPU workers=$WORKERS gpu_free_mib=$(gpu_free_mib)" >> "$BASE/preflight.log"
  log "GPU$GPU free $(gpu_free_mib) MiB; disk ${avail} GB free; sisa sha256 $SISA_SHA; workers $WORKERS"
}

# ------------------------------------------------------------------------------------------------ containers
COMMON_ENV=(-u 1003:1003 -e HOME="$HOMEDIR" -e USER=p2small -e LOGNAME=p2small -e PYTHONNOUSERSITE=1
            -e PYTHONDONTWRITEBYTECODE=1 -e TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
            -e TRITON_CACHE_DIR="$CACHE/triton" -e TORCHINDUCTOR_CACHE_DIR="$CACHE/inductor"
            -e OMP_NUM_THREADS="${P2SMALL_OMP:-4}" -e PYTHONPATH=/workspace/sisa-routineguard:/ext/sisa-sac/src
            -v "$REPO_HOST":/workspace:ro -v ${DATA_MOUNT:-./data}:${DATA_MOUNT:-./data} -v /data:/data:ro
            -v "$SAC_HOST":/ext/sisa-sac:ro -w /workspace/sisa-routineguard)

drun() {   # drun NAME LOG python-args...   (foreground GPU0 container)
  local name=$1 logf=$2; shift 2
  gpu_checks
  docker run --rm --name "$name" --gpus "\"device=$GPU\"" --shm-size=8g \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "${COMMON_ENV[@]}" \
    "$IMG" "$PY" "$@" 2>&1 | tee "$logf"
  return "${PIPESTATUS[0]}"
}

crun() {   # crun NAME LOG python-args...   (CPU-only container: no --gpus)
  local name=$1 logf=$2; shift 2
  docker run --rm --name "$name" "${COMMON_ENV[@]}" "$IMG" "$PY" "$@" 2>&1 | tee "$logf"
  return "${PIPESTATUS[0]}"
}

check_finite() {   # check_finite SUMMARY: every epoch has finite loss / AUROC real+zeroed / bce_real
  python3 - "$1" <<'EOF'
import json, math, sys
s = json.load(open(sys.argv[1]))
ok = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
bad = [(e.get("epoch"), k) for e in (s.get("epochs") or []) for k in ("loss", "auroc_real", "auroc_zeroed", "bce_real")
       if not ok(e.get(k))]
sys.exit(1 if (bad or not s.get("epochs")) else 0)
EOF
}

check_suite() {    # check_suite JSON: the eval suite ran and (if requested) its trainer cross-check passed
  python3 - "$1" <<'EOF'
import json, sys
s = json.load(open(sys.argv[1]))
x = s.get("cross_check")
sys.exit(0 if (x is None or x.get("ok")) else 1)
EOF
}

# check_args JSON python-args...: an existing summary / excluded marker was produced by exactly this command line
# and by the current tracked sources (files_sha256). Prints the first mismatch and returns 1 on a stale result.
check_args() {
  python3 - "$REPO_HOST/sisa-routineguard" "$@" <<'EOF'
import hashlib, json, os, sys
repo, path, want = sys.argv[1], sys.argv[2], sys.argv[3:]
s = json.load(open(path))
if s.get("argv") != want:
    got = s.get("argv") or []
    diff = [(i, a, b) for i, (a, b) in enumerate(zip(got, want)) if a != b][:3]
    print(f"argv differs (len {len(got)} vs {len(want)}; first diffs {diff})")
    sys.exit(1)
if not s.get("files_sha256"):
    print("no files_sha256 recorded")
    sys.exit(1)
for rel, h in s["files_sha256"].items():
    try:
        cur = hashlib.sha256(open(os.path.join(repo, rel), "rb").read()).hexdigest()
    except OSError:
        cur = None
    if cur != h:
        print(f"{rel} changed since this result was produced")
        sys.exit(1)
EOF
}

is_sweep() { case "$1" in sweep_*) return 0 ;; *) return 1 ;; esac; }

# write_excluded TAG MARKER LOG RC python-args...: marker for a sweep run that crashed on non-finite values
write_excluded() {
  python3 - "$REPO_HOST/sisa-routineguard" "$@" <<'EOF'
import hashlib, json, os, re, sys
repo, tag, marker, logf, rc, argv = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6:]
opt = lambda k: argv[argv.index(k) + 1] if k in argv else None
tracked = [argv[0], "ft_common.py", "src/models/full_model.py", "src/models/factory.py",
           "src/models/tiers/history_reader.py", "src/models/compact.py", "src/models/tiers/hour_sisa_encoder.py",
           "src/models/tiers/seq_baselines.py"]
shas = {rel: hashlib.sha256(open(os.path.join(repo, rel), "rb").read()).hexdigest() for rel in tracked}
last = [l for l in open(logf, errors="replace").read().splitlines() if "FloatingPointError" in l][-1:]
json.dump({"excluded": True, "tag": tag, "task": re.match(r"^sweep_([a-z]+)_", tag).group(1), "rc": rc,
           "reason": (last[0].strip() if last else "non-finite")[:300], "log": os.path.abspath(logf), "argv": argv,
           "files_sha256": shas, "eval_split": opt("--eval-split"),
           "args": {"lr": float(opt("--lr")), "seed": int(opt("--seed")), "model": opt("--model"),
                    "compact_preset": opt("--compact-preset"), "compact_family": opt("--compact-family"),
                    "eval_split": opt("--eval-split"), "reader_tokens": opt("--reader-tokens") or "T1"}},
          open(marker, "w"), indent=1)
EOF
}

# ------------------------------------------------------------------------------------------------ worker pool
STAT=""
pool_begin() { STAT="$BASE/status/$1_$(date +%Y%m%d_%H%M%S)_$$"; mkdir -p "$STAT"; log "stage $1 (status: $STAT, workers $WORKERS)"; }

stage_failed() {
  local f
  for f in "$STAT"/*.status; do
    [ -e "$f" ] || continue
    [ "$(cat "$f")" = ok ] || return 0
  done
  return 1
}

# job_exec KIND TAG LOG CHECKFILE python-args...    (runs in the background; writes TAG.rc and TAG.status)
job_exec() {
  local kind=$1 tag=$2 logf=$3 chk=$4; shift 4
  local rc verdict=ok
  set +e
  docker run --rm --name "${PFX}_$tag" --gpus "\"device=$GPU\"" --shm-size=8g \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "${COMMON_ENV[@]}" "$IMG" "$PY" "$@" > "$logf" 2>&1
  rc=$?                                    # docker's own exit code, captured before anything else runs
  set -e
  echo "$rc" > "$STAT/$tag.rc"
  if [ "$rc" -ne 0 ] && [ "$kind" = train ] && is_sweep "$tag" && grep -q FloatingPointError "$logf"; then
    write_excluded "$tag" "${chk%.json}.excluded.json" "$logf" "$rc" "$@"   # pre-registered: excluded, not failed
    echo excluded > "$STAT/$tag.excluded"
    log "$tag crashed on non-finite values (FloatingPointError): EXCLUDED from LR selection (on GPU0 also suspect hardware)"
  elif [ "$rc" -ne 0 ]; then
    verdict="rc=$rc"
  elif [ ! -s "$chk" ]; then
    verdict="output missing: $chk"
  elif [ "$kind" = train ] && ! check_finite "$chk"; then
    if is_sweep "$tag"; then
      echo excluded > "$STAT/$tag.excluded"
      log "$tag ended with non-finite values: EXCLUDED from LR selection (on GPU0 also suspect hardware)"
    else
      verdict="non-finite values in $chk (on GPU0 treat as suspect hardware first)"
    fi
  elif [ "$kind" = suite ] && ! check_suite "$chk"; then
    verdict="trainer cross-check mismatch in $chk"
  fi
  echo "$verdict" > "$STAT/$tag.status"
  log "done $tag: $verdict"
}

# submit KIND TAG LOG CHECKFILE python-args...   (blocks while WORKERS jobs run; no new job after a failure)
submit() {
  stage_failed && { log "[not started] $2 (stage has a failed job)"; echo "not started" > "$STAT/$2.skipped"; return 0; }
  while [ "$(jobs -rp | wc -l)" -ge "$WORKERS" ]; do wait -n || true; done
  stage_failed && { log "[not started] $2 (stage has a failed job)"; echo "not started" > "$STAT/$2.skipped"; return 0; }
  if docker ps -a --filter name="^${PFX}_$2\$" --format '{{.Names}}' | grep -qx "${PFX}_$2"; then
    echo "container ${PFX}_$2 already exists (still running from an earlier invocation?)" > "$STAT/$2.status"
    return 0
  fi
  # a failed GPU check must not exit this shell while earlier jobs still run: record it; pool_wait waits + stops
  if ! (gpu_checks); then echo "GPU check failed before launch (see the STOP line above)" > "$STAT/$2.status"; return 0; fi
  log "launch $2"
  job_exec "$@" &
  sleep 2                                  # stagger container start-up (CUDA context + Triton cache)
}

pool_wait() {   # pool_wait STAGE: wait for every job, then list failures and stop
  wait || true
  local failed=() f n_ok=0 n_skip n_excl
  for f in "$STAT"/*.status; do
    [ -e "$f" ] || continue
    if [ "$(cat "$f")" = ok ]; then n_ok=$((n_ok + 1)); else failed+=("$(basename "$f" .status): $(cat "$f")"); fi
  done
  n_skip=$(find "$STAT" -name '*.skipped' | wc -l)
  n_excl=$(find "$STAT" -name '*.excluded' | wc -l)
  log "stage $1: $n_ok ok ($n_excl of them excluded from LR selection: non-finite), ${#failed[@]} failed, $n_skip not started"
  if [ "${#failed[@]}" -gt 0 ]; then
    printf '  FAILED %s\n' "${failed[@]}" >&2
    die "stage $1 stopped (${#failed[@]} failed job(s); logs in $LOGS)"
  fi
}

# ------------------------------------------------------------------------------------------------ jobs
task_flags() {   # the trainer + the unchanged per-task flags (only the LR differs from the 444M recipe)
  case "$1" in
    decline)  echo "personal_finetune_decline.py --epochs 18 --steps 250 --eval-batches 64" ;;
    absolute) echo "personal_finetune2.py --epochs 6 --steps 150 --eval-batches 48" ;;
    person)   echo "personal_finetune.py --epochs 24 --steps 250 --PS 1.0 --eval-batches 64" ;;
    # one model on decline + absolute (2026-10-27): the two single-task data budgets mixed (4500 + 900 batches);
    # --views writes decline_* / absolute_* summary views + checkpoint links, which 'eval' (P2SMALL_TASKS="decline
    # absolute") and aggregate_compact.py read like single-task runs
    multi)    echo "personal_finetune_multi.py --epochs 18 --dec-steps 250 --abs-steps 50 --dec-eval-batches 64 --abs-eval-batches 48 --views" ;;
    *) die "unknown task $1" ;;
  esac
}

fam_flags() {
  case "$1" in
    sisa) echo "--model compact --compact-family sisa --attn-impl triton_fused" ;;
    v7|tf|mamba) echo "--model compact --compact-family $1" ;;
    *) die "unknown family $1" ;;
  esac
}

# train_job TAG FAMILY SIZE SEED LR SPLIT trainer-args...
train_job() {
  local tag=$1 fam=$2 size=$3 seed=$4 lr=$5 split=$6; shift 6
  local summ=$RES/$tag.json ck=$CKPT_DIR/$tag.pt excl=$RES/$tag.excluded.json why
  # shellcheck disable=SC2046
  local targs=("$@" $(fam_flags "$fam") --compact-preset "$size" --init scratch \
    --lr "$lr" --seed "$seed" --batch 4 --eval-split "$split" --out-ckpt "$ck" --summary-json "$summ")
  if is_sweep "$tag" && [ -f "$excl" ]; then
    if why=$(check_args "$excl" "${targs[@]}"); then
      log "[skip] $tag (excluded earlier: crashed on non-finite values)"; echo ok > "$STAT/$tag.status"
      echo excluded > "$STAT/$tag.excluded"
    else echo "stale excluded marker $excl: $why (move it away to rerun)" > "$STAT/$tag.status"; fi
    return 0
  fi
  if [ -f "$summ" ] && [ -f "$ck" ]; then
    if ! why=$(check_args "$summ" "${targs[@]}"); then
      echo "stale result $summ: $why (move $summ and $ck away to rerun)" > "$STAT/$tag.status"
    elif check_finite "$summ"; then log "[skip] $tag (summary + checkpoint exist)"; echo ok > "$STAT/$tag.status"
    elif is_sweep "$tag"; then
      log "[skip] $tag (non-finite: excluded from LR selection)"; echo ok > "$STAT/$tag.status"
      echo excluded > "$STAT/$tag.excluded"
    else echo "non-finite values in existing $summ" > "$STAT/$tag.status"; fi
    return 0
  fi
  submit train "$tag" "$LOGS/$tag.log" "$summ" "${targs[@]}"
}

# suite_job TAG TASK [extra suite args...]
suite_job() {
  local tag=$1 task=$2; shift 2
  local out=$RES/$tag.suite.json
  [ -f "$CKPT_DIR/$tag.pt" ] || { echo "checkpoint missing: $CKPT_DIR/$tag.pt" > "$STAT/${tag}_suite.status"; return 0; }
  if [ -f "$out" ]; then
    if [ "$CKPT_DIR/$tag.pt" -nt "$out" ]; then
      echo "stale suite $out (older than $CKPT_DIR/$tag.pt; move it away to rerun)" > "$STAT/${tag}_suite.status"
    elif check_suite "$out"; then log "[skip] ${tag}_suite"; echo ok > "$STAT/${tag}_suite.status"
    else echo "trainer cross-check mismatch in existing $out" > "$STAT/${tag}_suite.status"; fi
    return 0
  fi
  submit suite "${tag}_suite" "$LOGS/$tag.suite.log" "$out" eval_history_suite.py --task "$task" \
    --ckpt "$CKPT_DIR/$tag.pt" --trainer-summary "$RES/$tag.json" --tag "$tag" --json-out "$out" "$@"
}

lr_for() {   # lr_for FAMILY SIZE TASK  (from results/lr_choice.json; only a successful, complete selection)
  python3 - "$RES/lr_choice.json" "$1/$2/$3" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
if d.get("ok") is not True:
    sys.exit(f"{sys.argv[1]} is not ok (select failed or predates the ok flag): rerun 'select'")
c = d["choices"].get(sys.argv[2]) or {}
if c.get("lr") is None:
    sys.exit(f"no LR chosen for {sys.argv[2]}")
if (c.get("missing_grid") or not c.get("base_grid_complete", False)) and not d.get("allow_missing"):
    sys.exit(f"{sys.argv[2]}: grid incomplete (missing {c.get('missing_grid')})")
print(f"{c['lr']:g}")
EOF
}

# ------------------------------------------------------------------------------------------------ stages
smoke() {
  preflight
  log "S1 CPU tests"
  crun "${PFX}_s1_test_compact" "$LOGS/s1_test_compact.log" tests/test_compact.py || die "test_compact failed"
  if [ -f "$REPO_HOST/sisa-routineguard/tests/test_seq_baselines.py" ]; then
    crun "${PFX}_s1_test_seq" "$LOGS/s1_test_seq_baselines.log" tests/test_seq_baselines.py || die "test_seq_baselines failed"
  fi
  crun "${PFX}_s1_test_reader" "$LOGS/s1_test_history_reader.log" tests/test_history_reader.py || die "test_history_reader failed"
  pool_begin smoke_train
  local size fam tags=()
  for size in $SIZES; do
    for fam in $FAMS; do
      local tag=smoke_decline_${size}_${fam}_s0
      tags+=("$tag")
      # shellcheck disable=SC2046
      train_job "$tag" "$fam" "$size" 0 1e-3 val personal_finetune_decline.py --epochs 2 --steps 60 --eval-batches 16
    done
  done
  if [ -n "$T2FAM" ]; then
    tags+=(smoke_decline_S10_sisa_t2_s0)
    train_job smoke_decline_S10_sisa_t2_s0 sisa S10 0 1e-3 val personal_finetune_decline.py --epochs 2 --steps 60 \
      --eval-batches 16 --reader-tokens T2
  fi
  pool_wait smoke_train
  pool_begin smoke_suite
  local t
  for t in "${tags[@]}"; do suite_job "$t" decline --eval-batches 16; done
  pool_wait smoke_suite
  for t in "${tags[@]}"; do
    python3 - "$RES/$t.json" "$RES/$t.suite.json" <<'EOF' || die "smoke criteria failed for $t"
import json, sys
s, q = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
ep, fam = s["epochs"], s["args"]["compact_family"] + ("_t2" if s["args"].get("reader_tokens") == "T2" else ""); ok = True
def chk(name, cond, detail=""):
    global ok; ok &= bool(cond); print(f"  [smoke {s['args']['compact_preset']}/{fam}] {'PASS' if cond else 'FAIL'} {name} {detail}")
chk("loss ep1 < ep0", ep[-1]["loss"] < ep[0]["loss"], f"{ep[0]['loss']:.4f} -> {ep[-1]['loss']:.4f}")
if fam.startswith("sisa"):
    bym = s.get("attn_impl_resolved_by_module") or {}
    chk("attn impl triton_fused (hour encoder + reader)", s["attn_impl_resolved"] == "triton_fused"
        and set(bym) == {"hourslot_encoder", "history_reader"} and set(bym.values()) == {"triton_fused"}, bym)
chk("load_for_eval(strict) reproduces last-epoch AUROCs within 1e-3", q.get("cross_check", {}).get("ok"),
    q.get("cross_check", {}).get("items"))
print(f"  [smoke] info s/step = {s['s_per_step']:.4f} (ep1 {ep[-1]['s_per_step']:.4f})  peak = "
      f"{s['max_memory_allocated_gib']:.2f} GiB  params = {s['params_total']:,}")
sys.exit(0 if ok else 1)
EOF
  done
  log "smoke OK"
}

sweep() {
  preflight
  pool_begin sweep
  local task size fam lr
  for task in $TASKS; do
    for size in $SIZES; do
      for fam in $FAMS; do
        for lr in $LRS; do
          # shellcheck disable=SC2046
          train_job "sweep_${task}_${size}_${fam}_lr${lr}_s${SWEEP_SEED}" "$fam" "$size" "$SWEEP_SEED" "$lr" val \
            $(task_flags "$task")
        done
      done
    done
  done
  pool_wait sweep
  # edge rule (pre-registered, one round): base-grid edge choices add the next half-decade for both families
  local plan=$RES/sweep_extension_plan.txt
  python3 "$P2SMALL_SCRIPT_DIR/select_lr_compact.py" --results "$RES" --families "$FAMS" --plan-out "$plan" \
    || die "edge-rule plan failed (incomplete base grid or refused summaries; see above)"
  [ -s "$plan" ] || { log "edge rule: no extension needed"; return 0; }
  pool_begin sweep_ext
  while read -r task size fam lr; do
    # shellcheck disable=SC2046
    train_job "sweep_${task}_${size}_${fam}_lr${lr}_s${SWEEP_SEED}" "$fam" "$size" "$SWEEP_SEED" "$lr" val \
      $(task_flags "$task") < /dev/null
  done < "$plan"
  pool_wait sweep_ext
}

select_lr() {
  crun "${PFX}_select" "$LOGS/select_lr.log" scripts/select_lr_compact.py --results "$RES" --families "$FAMS" \
    --json-out "$RES/lr_choice.json" || die "LR selection failed (see $LOGS/select_lr.log)"
}

full() {
  preflight
  [ -f "$RES/lr_choice.json" ] || die "run 'select' first ($RES/lr_choice.json missing)"
  pool_begin full
  local task size fam seed lr
  for seed in $SEEDS; do
    for task in $TASKS; do
      for size in $SIZES; do
        for fam in $FAMS; do
          lr=$(lr_for "$fam" "$size" "$task") || die "no LR for $fam/$size/$task"
          # shellcheck disable=SC2046
          train_job "${task}_${size}_${fam}_s${seed}" "$fam" "$size" "$seed" "$lr" test $(task_flags "$task")
        done
      done
    done
  done
  pool_wait full
}

t2() {
  preflight
  [ -f "$RES/lr_choice.json" ] || die "run 'select' first ($RES/lr_choice.json missing)"
  pool_begin t2
  local task size seed lr
  for seed in $SEEDS; do
    for task in ${P2SMALL_TASKS_T2:-decline absolute}; do       # unquoted default: word-split into 2 tasks
      for size in $SIZES; do
        lr=$(lr_for sisa "$size" "$task") || die "no LR for sisa/$size/$task"
        # shellcheck disable=SC2046
        train_job "${task}_${size}_sisa_t2_s${seed}" sisa "$size" "$seed" "$lr" test $(task_flags "$task") --reader-tokens T2
      done
    done
  done
  pool_wait t2
}

evaluate() {
  preflight
  pool_begin eval
  local task size fam seed
  local t2tasks=" ${P2SMALL_TASKS_T2:-"decline absolute"} "
  for task in $TASKS; do
    for size in $SIZES; do
      for fam in $FAMS $T2FAM; do
        [ "$fam" = sisa_t2 ] && [[ "$t2tasks" != *" $task "* ]] && continue    # T2 ablation: decline + absolute
        for seed in $SEEDS; do
          local tag=${task}_${size}_${fam}_s${seed}
          if [ ! -f "$CKPT_DIR/$tag.pt" ]; then
            echo "final checkpoint missing: $CKPT_DIR/$tag.pt (run 'full' / 't2' first)" > "$STAT/${tag}_suite.status"
            continue
          fi
          suite_job "$tag" "$task"
        done
      done
    done
  done
  for size in $SIZES; do
    for fam in $FAMS $T2FAM; do
      local out=$RES/watch_hard_${size}_${fam}.json args=() cks=()
      for seed in $SEEDS; do
        local tag=decline_${size}_${fam}_s${seed}
        [ -f "$CKPT_DIR/$tag.pt" ] && { args+=(--ckpt "$tag=$CKPT_DIR/$tag.pt"); cks+=("$tag=$CKPT_DIR/$tag.pt"); }
      done
      [ "${#args[@]}" -gt 0 ] || continue
      if [ -f "$out" ]; then
        if python3 - "$out" "${cks[@]}" <<'EOF'
import json, os, sys
out, want = sys.argv[1], [w.split("=", 1) for w in sys.argv[2:]]
got = sorted((r.get("tag"), r.get("ckpt")) for r in json.load(open(out)).get("results", []))
fresh = all(os.path.getmtime(p) <= os.path.getmtime(out) for _, p in want)
sys.exit(0 if (got == sorted((t, os.path.abspath(p)) for t, p in want) and fresh) else 1)
EOF
        then log "[skip] watch_hard_${size}_${fam}"; echo ok > "$STAT/watch_hard_${size}_${fam}.status"
        else echo "stale $out (made from other checkpoints than now exist, or older than one; move it away to rerun)" \
               > "$STAT/watch_hard_${size}_${fam}.status"; fi
        continue
      fi
      submit watch "watch_hard_${size}_${fam}" "$LOGS/watch_hard_${size}_${fam}.log" "$out" \
        watch_hard_benchmark.py "${args[@]}" --json-out "$out"
    done
  done
  pool_wait eval
}

bench() {
  preflight
  local others
  others=$(docker ps --filter name="^${PFX}_" --format '{{.Names}}' | wc -l)
  [ "$others" -eq 0 ] || die "bench needs GPU$GPU to itself: $others $PFX container(s) running"
  gpu_checks "$BENCH_MIN_FREE_MIB"
  local args=() size
  for size in $SIZES; do
    [ -f "$CKPT_DIR/decline_${size}_sisa_s0.pt" ] \
      || die "bench section 4 (SAC kernel check) needs $CKPT_DIR/decline_${size}_sisa_s0.pt: run 'full' first"
    args+=(--ckpt "${size}_sisa=$CKPT_DIR/decline_${size}_sisa_s0.pt")
    [ -f "$CKPT_DIR/decline_${size}_sisa_t2_s0.pt" ] && args+=(--ckpt "${size}_sisa_t2=$CKPT_DIR/decline_${size}_sisa_t2_s0.pt")
  done
  drun "${PFX}_bench" "$LOGS/bench.log" scripts/bench_compact.py --iters "$BENCH_ITERS" "${args[@]}" \
    --json-out "$RES/bench.json" --md-out "$RES/bench.md" || die "bench failed"
}

aggregate() {
  crun "${PFX}_aggregate" "$LOGS/aggregate.log" scripts/aggregate_compact.py --results "$RES" \
    --json-out "$RES/aggregate.json" --md-out "$RES/aggregate.md" || die "aggregate failed"
}

P2SMALL_SCRIPT_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
[ "${P2SMALL_SOURCE_ONLY:-0}" = 1 ] && return 0        # mock tests (sourced): define the functions only

case "${1:-}" in
  preflight) preflight ;;
  smoke) smoke ;;
  sweep) sweep ;;
  select) select_lr ;;
  full) full ;;
  t2) t2 ;;
  eval) evaluate ;;
  bench) bench ;;
  aggregate) aggregate ;;
  all) preflight; smoke; sweep; select_lr; full; t2; evaluate; bench; aggregate ;;
  *) sed -n '2,33p' "$0"; exit 2 ;;
esac
