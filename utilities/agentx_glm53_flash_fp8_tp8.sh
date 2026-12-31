#!/usr/bin/env bash
# InferenceX AgentX run of GLM-5.3-Flash FP8 (zai-org/GLM-5.3-Flash, block-128 FP8) on
# MI355X (gfx950) at TP8 on 8 GPUs, with this integration branch's serving recipe. One
# concurrency per invocation, run to completion: preflight, server launch, readiness,
# the AgentX client, a summary, server stop and GPU release.
#
# The recipe (server flags and environment) is fixed below. A run differs from another
# only by what the command line says: the SGLang checkout (--src), --server-arg and
# --env. Everything is recorded in run_info.txt.
#
# The recipe leaves the quick all-reduce quantization at the serving default, as the TP8
# launch of run_glm53_flash.sh does.
#
# Pull requests applied on this branch (sgl-project/sglang, on main of 2026-12-09); the
# same list is written to run_info.txt and the run summary (STACK_PRS below):
#   #41615  Triton sparse attention for GLM-5.3 on gfx950 (with the prefill KV window)
#   #48806  FP8 E4M3 KV cache for Triton sparse attention
#   #53959  MTP-verify indexer logits balanced over real request lengths
#   #54755  EAGLE draft trees (topk > 1)
#   #55165  simulated acceptance length for EAGLE draft trees
#   #56111  rejection sampling for EAGLE draft trees
#   #51128  faster MoE router
#   #52764  k-pool DSA indexer split across attention TP ranks
#   #52765  lighter NextN draft step (its FP8 draft LM head stays off at TP8: bf16 head)
#   #57120  faster FP8 MoE GEMMs (row table and prefill down GEMM), with the TP8 rows and
#           the intermediate-256 down GEMM added on this branch
# Nothing else is applied.
#
# Run it INSIDE the serving container:
#
#   utilities/agentx_glm53_flash_fp8_tp8.sh --name <run> --conc 16|32|48 [options]
#
#   --src <dir>            SGLang checkout to serve (default: the checkout this script is in)
#   --gpus <ids>           default 0,1,2,3,4,5,6,7
#   --duration <s>         measured phase, default 3600
#   --out-root <dir>       default /data2/macui/glm53_fp8_stack; the run goes to <out-root>/<run>
#   --server-arg "<args>"  appended to the server command (repeatable)
#   --env K=V              exported before launch (repeatable)
#   --expect "<regex>=<n>" server.log must hold exactly n lines matching regex (repeatable)
#   --compare-to <run>     an earlier run under <out-root> this one will be compared with: the
#                          summary shows both runs' arrivals and the difference per 10-minute
#                          window (agentx_arrivals.py). Always pass it for an A/B.
#   --profile              capture torch-profiler decode traces (3 steps each) from +300 s to
#                          +900 s of the measured phase into <run>/torch_profile, then stop.
#                          A profile run produces traces, not an end-to-end result.
#   --dry-run              preflight, print the run record, launch nothing
#
# Detached, from the host:
#   docker exec -d <container> bash <checkout>/utilities/agentx_glm53_flash_fp8_tp8.sh --name <run> --conc 16 ...
#   then follow <out-root>/<run>/run.log; it ends with AGENTX-OK, AGENTX-PROFILE-OK or
#   AGENTX-INVALID.
#
# The client, corpus and result schema are InferenceX's (benchmarks/benchmark_lib.sh,
# scenario inferencex-agentx-mvp), from the checkout at $IX pinned to IX_REV.
set -uo pipefail

# ---- the recipe ------------------------------------------------------------------
MODEL_ID="zai-org/GLM-5.3-Flash"
MODEL_PATH="${MODEL_PATH:-/data2/hf_home/hub/models--zai-org--GLM-5.3-Flash/snapshots/03eb5366286afd40d2221b1d9c63a6dd1ba4832e}"
IMAGE="${IMAGE:-rocm/sgl-dev:v1.0.1-rocm724-mi35x-20261228}"
IX="${IX:-/sgl-workspace/InferenceX}"
IX_REV=bee3405c
TP=8
STACK_PRS="#48806 #53959 #51128 #57120 #62928 #63367 (on 2026-12-31 main; #41615 #52764 #52765 merged)"
MTP_STEPS=5
GOLDEN_AL=3.6            # InferenceX's committed GLM-5.3-Flash acceptance length for MTP5
MEM_FRACTION_STATIC=0.85
CHUNKED_PREFILL_SIZE=16384
MAMBA_FULL_MEMORY_RATIO=0.5
PORT_BASE=28900
PROFILE_KEY=agentx-profile   # admin key the server takes for /start_profile in --profile runs
PROFILE_START=300            # seconds into the measured phase
PROFILE_END=900

recipe_env() {
    export SGLANG_SIMULATE_ACC_LEN="$GOLDEN_AL"
    export SGLANG_SIMULATE_ACC_METHOD=match-expected
    export SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token
    export SGLANG_DSA_MQA_LOGITS_FREE_MEM_FRACTION=0.04
    export SGLANG_TIMEOUT_KEEP_ALIVE=900
    export AIPERF_HTTP_TCP_USER_TIMEOUT=900000
    export PYTHONNOUSERSITE=1
}

recipe_server_cmd() {
    SERVER_CMD=(
        python3 -m sglang.launch_server
        --model-path "$MODEL_PATH"
        --served-model-name "$MODEL_ID"
        --host 0.0.0.0
        --port "$PORT"
        --trust-remote-code
        --tp "$TP" --ep-size 1
        --kv-cache-dtype fp8_e4m3
        --mamba-ssm-dtype bfloat16
        --dsa-prefill-backend triton
        --dsa-decode-backend triton
        --moe-runner-backend aiter
        --mamba-radix-cache-strategy extra_buffer
        --tool-call-parser glm47
        --reasoning-parser glm45
        --chunked-prefill-size "$CHUNKED_PREFILL_SIZE"
        --mem-fraction-static "$MEM_FRACTION_STATIC"
        --max-running-requests "$((2 * CONC))"
        --cuda-graph-max-bs-decode "$((2 * CONC))"
        --cuda-graph-backend-prefill breakable
        --cuda-graph-max-bs-prefill 2560
        --model-loader-extra-config '{"enable_multithread_load": true, "num_threads": 32}'
        --mamba-full-memory-ratio "$MAMBA_FULL_MEMORY_RATIO"
        --hybrid-cache-checkpoints-level 3
        --speculative-algorithm EAGLE
        --speculative-num-steps "$MTP_STEPS"
        --speculative-eagle-topk 1
        --speculative-num-draft-tokens "$((MTP_STEPS + 1))"
        --enable-linear-replayssm-spec
        --watchdog-timeout 1800
        --enable-metrics
    )
    [ "$PROFILE" = 1 ] && SERVER_CMD+=(--admin-api-key "$PROFILE_KEY")
    local extra
    for extra in "${SERVER_ARGS[@]:-}"; do
        [ -n "$extra" ] || continue
        # shellcheck disable=SC2206
        local words=($extra)
        SERVER_CMD+=("${words[@]}")
    done
}

# Lines of server.log worth counting in every run: they show which paths are active.
ACTIVATION_LINES=(
    "Set DSA backends for fp8_e4m3 KV Cache: prefill=triton, decode=triton"
    "DSA q_a / q_b projections: FP8 block-128 -> bf16"
    "using 2stage default for"
    "moe down_prefill: gfx950 prefill down GEMM kernels active"
    "moe decode_i256: gfx950 decode MoE kernels active"
    "mhc_lamport_ar: gfx950 fused TP8 Lamport AR \+ mHC active"
    "mhc_prefill_2l: gfx950 two-launch prefill mHC kernels active"
)

# ---- arguments -------------------------------------------------------------------
HERE="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
NAME=""; CONC=""; SRC=""; GPUS="0,1,2,3,4,5,6,7"; DURATION=3600
OUT_ROOT="/data2/macui/glm53_fp8_stack"; DRY_RUN=0; PROFILE=0; COMPARE_TO=""
declare -a SERVER_ARGS=() EXTRA_ENV=() EXPECT=()

usage() { sed -n '2,48p' "$0"; exit 1; }
while [[ $# -gt 0 ]]; do
    case $1 in
        --name)       NAME="$2"; shift 2 ;;
        --conc)       CONC="$2"; shift 2 ;;
        --src)        SRC="$2"; shift 2 ;;
        --gpus)       GPUS="$2"; shift 2 ;;
        --duration)   DURATION="$2"; shift 2 ;;
        --out-root)   OUT_ROOT="$2"; shift 2 ;;
        --server-arg) SERVER_ARGS+=("$2"); shift 2 ;;
        --env)        EXTRA_ENV+=("$2"); shift 2 ;;
        --expect)     EXPECT+=("$2"); shift 2 ;;
        --compare-to) COMPARE_TO="$2"; shift 2 ;;
        --profile)    PROFILE=1; shift ;;
        --dry-run)    DRY_RUN=1; shift ;;
        -h|--help)    usage ;;
        *) echo "unknown option: $1" >&2; usage ;;
    esac
done

die() { echo "ABORT: $*" >&2; exit 1; }
now() { date -u +%H:%M:%SZ; }

[ -n "$NAME" ] || die "--name is required"
case "$CONC" in 1|2|4|8|16|32|48|64) ;; *) die "--conc must be 1, 2, 4, 8, 16, 32, 48 or 64" ;; esac
[[ "$DURATION" =~ ^[0-9]+$ ]] || die "--duration must be an integer"
[ -z "$COMPARE_TO" ] || [ -f "$OUT_ROOT/$COMPARE_TO/aiperf_artifacts/profile_export.jsonl" ] || die "--compare-to: no client records under $OUT_ROOT/$COMPARE_TO"
[ "$(echo "$GPUS" | tr ',' '\n' | grep -c .)" = "$TP" ] || die "--gpus must name $TP GPUs"
for kv in "${EXPECT[@]:-}"; do [ -z "$kv" ] || [[ "$kv" =~ =[0-9]+$ ]] || die "--expect must be <regex>=<n>, got '$kv'"; done

[ -n "$SRC" ] || SRC="$(git -C "$HERE" rev-parse --show-toplevel 2>/dev/null)" || die "cannot find the SGLang checkout; pass --src"
SRC="$(cd "$SRC" && pwd)" || die "--src does not exist"
PORT=$((PORT_BASE + CONC))
RUN_DIR="$OUT_ROOT/$NAME"
AIPERF_RUNTIME_DIR="${AIPERF_RUNTIME_DIR:-/sgl-workspace/agentx-runtime/aiperf-$PORT}"

# ---- preflight -------------------------------------------------------------------
checkout_state() {  # <dir> -> "<branch|HEAD> <sha10> dirty=<n>"
    echo "$(git -C "$1" rev-parse --abbrev-ref HEAD) $(git -C "$1" rev-parse --short=10 HEAD) dirty=$(git -C "$1" status --porcelain | wc -l)"
}
gpu_used_max_mib() {
    rocm-smi --showmeminfo vram --csv 2>/dev/null | awk -F, '/^card/ { if ($3 > m) m = $3 } END { printf "%d\n", m / 1048576 }'
}
servers_running() { pgrep -f -- "-m sglang\.launch_server" 2>/dev/null | wc -l; }

for tool in rocm-smi fuser python3 git curl; do command -v "$tool" >/dev/null 2>&1 || die "'$tool' is not on PATH (run this inside the serving container)"; done
for path in "$PWD" "$SRC"; do case "$path" in /data2|/data2/*) die "active source or working directory under /data2: $path" ;; esac; done
[ -d "$MODEL_PATH" ] || die "model not found at $MODEL_PATH"
[ -f "$IX/benchmarks/benchmark_lib.sh" ] || die "InferenceX checkout not found at $IX"
[ "$(git -C "$IX" rev-parse --short=8 HEAD)" = "$IX_REV" ] || die "InferenceX at $IX is $(git -C "$IX" rev-parse --short=8 HEAD), the recipe pins $IX_REV"
SRC_STATE="$(checkout_state "$SRC")"
[[ "$SRC_STATE" == *" dirty=0" ]] || die "SGLang checkout $SRC is not clean: $SRC_STATE"
[ "$(cat /proc/sys/kernel/numa_balancing 2>/dev/null)" = 0 ] || die "/proc/sys/kernel/numa_balancing is not 0"
cap_eff=$(awk '/^CapEff:/ {print $2}' /proc/self/status)
(( (0x$cap_eff >> 23) & 1 )) || die "CAP_SYS_NICE is not held; the TP workers would run without NUMA affinity"
[ -e "$RUN_DIR" ] && die "$RUN_DIR exists; pick a new --name"
[ "$(servers_running)" = 0 ] || die "an SGLang server is already running in this container"
[ -z "$(fuser "$PORT/tcp" 2>/dev/null)" ] || die "port $PORT is in use"
busy=$(gpu_used_max_mib)
[ "${busy:-0}" -le 4096 ] || die "a GPU on this host is in use (max ${busy} MiB); runs need the whole host idle"

export HIP_VISIBLE_DEVICES="$GPUS"
export PYTHONPATH="$SRC/python"
# TileLang's HIP stub (libstub_hip.so) answers hipGetDevicePropertiesR0600 with the legacy
# struct, so AITER reads the clock rate as the wave size and launches top-k with an invalid
# block. Preloading the real runtime makes it win symbol lookup over the stub.
HIP_RUNTIME="$(python3 -c 'import importlib.util, os; print(os.path.join(os.path.dirname(importlib.util.find_spec("torch").origin), "lib", "libamdhip64.so"))')"
[ -f "$HIP_RUNTIME" ] || die "HIP runtime not found at $HIP_RUNTIME"
export LD_PRELOAD="$HIP_RUNTIME"
recipe_env
for kv in "${EXTRA_ENV[@]:-}"; do [ -n "$kv" ] && export "${kv?}"; done
IMPORTS="$(cd / && python3 -c '
import os, sglang, aiter, torch
print(os.path.dirname(os.path.dirname(sglang.__file__)), aiter.__file__, torch.__version__)' 2>/dev/null | tail -1)"
read -r SGLANG_FROM AITER_FROM TORCH_VERSION <<< "$IMPORTS"
[ "$SGLANG_FROM" = "$SRC/python" ] || die "sglang imports from '$SGLANG_FROM', expected $SRC/python"
case "$AITER_FROM" in /data2/*) die "aiter imports from /data2: $AITER_FROM" ;; esac
AITER_DIR="$(dirname "$(dirname "$AITER_FROM")")"
AITER_STATE="$(git -C "$AITER_DIR" rev-parse --short=10 HEAD 2>/dev/null || echo unknown) dirty=$(git -C "$AITER_DIR" status --porcelain 2>/dev/null | wc -l)"
recipe_server_cmd

run_info() {
    echo "run: $NAME   $(date -u +%Y-%m-%dT%H:%M:%SZ)   host $(hostname)"
    echo "workload: InferenceX AgentX (scenario inferencex-agentx-mvp), concurrency $CONC, measured phase $DURATION s, InferenceX $IX_REV"
    [ "$PROFILE" = 1 ] && echo "mode: profile (decode traces from +${PROFILE_START} s to +${PROFILE_END} s of the measured phase, then stop)"
    echo "hardware: MI355X (gfx950), GPUs $GPUS, TP$TP"
    echo "image: $IMAGE"
    echo "model: $MODEL_ID  $MODEL_PATH"
    echo "sglang: $SRC  $SRC_STATE"
    echo "applied PRs (sgl-project/sglang): $STACK_PRS"
    echo "aiter: $AITER_DIR  $AITER_STATE"
    echo "torch: $TORCH_VERSION"
    echo "script: $(git -C "$HERE" log -1 --format=%h -- "$HERE/$(basename "$0")" 2>/dev/null) $(checkout_state "$(git -C "$HERE" rev-parse --show-toplevel)")"
    echo "expectations: ${EXPECT[*]:-none}"
    echo "environment:"
    env | grep -E '^(SGLANG_|AITER_|ROCM_|HIP_VISIBLE_DEVICES|PYTHONPATH|PYTHONNOUSERSITE|AIPERF_HTTP_TCP_USER_TIMEOUT)' | sort | sed 's/^/  /'
    echo "server command:"
    printf '  '; printf '%q ' "${SERVER_CMD[@]}"; echo
}

if [ "$DRY_RUN" = 1 ]; then run_info; echo "dry run: nothing launched"; exit 0; fi

# ---- run -------------------------------------------------------------------------
mkdir -p "$RUN_DIR" "$AIPERF_RUNTIME_DIR" || die "cannot create $RUN_DIR"
exec > >(tee -a "$RUN_DIR/run.log") 2>&1
run_info | tee "$RUN_DIR/run_info.txt"
printf '%q ' "${SERVER_CMD[@]}" > "$RUN_DIR/sglang_command.txt"; echo >> "$RUN_DIR/sglang_command.txt"
SERVER_LOG="$RUN_DIR/server.log"
SERVER_PID=""
HEARTBEAT_PID=""
CLIENT_PID=""
STOPPED=0
PROBLEMS=()

descendants() { local p; for p in $(pgrep -P "$1" 2>/dev/null); do descendants "$p"; echo "$p"; done; }
log_count() { grep -a -c -E "$1" "$SERVER_LOG" 2>/dev/null || true; }
requests_ok() { log_count 'POST /v1/chat/completions HTTP/1.1" 200'; }
requests_other() { grep -a 'POST /v1/' "$SERVER_LOG" 2>/dev/null | grep -a -v -c '" 200' || true; }

stop_heartbeat() {
    [ -n "$HEARTBEAT_PID" ] || return 0
    pkill -P "$HEARTBEAT_PID" 2>/dev/null
    kill "$HEARTBEAT_PID" 2>/dev/null
    HEARTBEAT_PID=""
}

kill_tree() {  # <pid>: the process and everything under it
    local pids i
    pids="$(descendants "$1") $1"
    # shellcheck disable=SC2086
    kill -TERM $pids 2>/dev/null
    for i in $(seq 1 15); do
        # shellcheck disable=SC2086
        kill -0 $pids 2>/dev/null || return 0
        sleep 2
    done
    # shellcheck disable=SC2086
    kill -9 $pids 2>/dev/null
}

profile_capture() {  # decode traces while the client runs; returns when the window is over
    local bl="$RUN_DIR/benchmark.log" traces="$RUN_DIR/torch_profile"
    local t_phase=0 t sent=0 bad=0 n_start n_done code i
    mkdir -p "$traces"
    while kill -0 "$CLIENT_PID" 2>/dev/null; do
        t=$(date +%s)
        if [ "$t_phase" = 0 ]; then
            if grep -a -q "Phase profiling (profiling) started" "$bl" 2>/dev/null; then
                t_phase=$t
                echo "$(now) measured phase started; decode captures from +${PROFILE_START} s to +${PROFILE_END} s"
            fi
            sleep 3; continue
        fi
        [ $((t - t_phase)) -lt "$PROFILE_START" ] && { sleep 2; continue; }
        [ $((t - t_phase)) -ge "$PROFILE_END" ] && break
        n_start=$(log_count 'Profiling starts'); n_done=$(log_count 'Profiling done')
        [ "$n_start" = "$n_done" ] || { sleep 0.3; continue; }
        sent=$((sent + 1))
        code=$(curl -s -m 20 -o /dev/null -w '%{http_code}' -X POST "http://127.0.0.1:$PORT/start_profile" \
            -H 'Content-Type: application/json' -H "Authorization: Bearer $PROFILE_KEY" \
            -d "{\"output_dir\": \"$traces\", \"activities\": [\"CPU\", \"GPU\"], \"profile_prefix\": \"r$sent\", \"num_steps\": 3, \"with_stack\": false, \"record_shapes\": false}")
        if [ "$code" != 200 ]; then
            bad=$((bad + 1))
            echo "$(now) capture $sent rejected, http $code"
            [ "$bad" -ge 5 ] && { PROBLEMS+=("5 profile captures rejected"); break; }
            sleep 2; continue
        fi
        # one "Profiling done" line per TP rank
        for i in $(seq 1 240); do [ "$(log_count 'Profiling done')" -ge $((n_done + TP)) ] && break; sleep 0.25; done
    done
    [ "$t_phase" != 0 ] || PROBLEMS+=("client exited before the measured phase")
    echo "$(now) profile window over: $sent captures sent, $bad rejected, $(ls "$traces" | grep -c 'TP-0') rank-0 traces, $(du -sh "$traces" | cut -f1)"
}

stop_server() {  # stops only the server this run started, then waits for its memory
    [ "$STOPPED" = 0 ] || return 0
    STOPPED=1
    stop_heartbeat
    [ -n "$CLIENT_PID" ] && kill_tree "$CLIENT_PID"
    if [ -n "$SERVER_PID" ]; then
        local pids i
        pids="$(descendants "$SERVER_PID") $SERVER_PID"
        # shellcheck disable=SC2086
        kill -TERM $pids 2>/dev/null
        for i in $(seq 1 30); do
            # shellcheck disable=SC2086
            kill -0 $pids 2>/dev/null || break
            sleep 2
        done
        # shellcheck disable=SC2086
        kill -9 $pids 2>/dev/null
        for i in $(seq 1 60); do [ "$(gpu_used_max_mib)" -le 4096 ] && break; sleep 5; done
        echo "$(now) server stopped; servers still running here: $(servers_running); max GPU memory in use: $(gpu_used_max_mib) MiB"
    fi
}
trap stop_server EXIT
trap 'echo "$(now) interrupted"; exit 130' INT
trap 'echo "$(now) terminated"; exit 143' TERM

# InferenceX's environment contract for one single-node agentic point. Its library is
# written without `set -u`.
set +u
# shellcheck source=/dev/null
source "$IX/benchmarks/runtime_settings.sh"
export INFMAX_CONTAINER_WORKSPACE="$IX" AIPERF_RUNTIME_DIR
export HF_HUB_CACHE="${HF_HUB_CACHE:-/data2/huggingface/hub}"
export MODEL="$MODEL_ID" MODEL_PATH MODEL_PREFIX=glm5.3flash PRECISION=fp8 FRAMEWORK=sglang
export RUNNER_TYPE=mi355x IMAGE SCENARIO_TYPE=agentic-coding THINKING_MODE=thinking_on
export SPEC_DECODING=mtp SPEC_NUM_STEPS="$MTP_STEPS" SPEC_NUM_DRAFT_TOKENS=$((MTP_STEPS + 1))
export ACC_MODE=golden GOLDEN_AL DISAGG=false IS_MULTINODE=false EVAL_ONLY=false
export TP EP_SIZE=1 PP_SIZE=1 DCP_SIZE=1 PCP_SIZE=1 DP_ATTENTION=false
export REQUIRE_POWER=0 ENABLE_AGENTX_POWER=0 AIPERF_EXPERIMENTAL_FAST=0 GPU_MONITOR_INTERVAL=1
export MEM_FRACTION_STATIC CHUNKED_PREFILL_SIZE MAMBA_FULL_MEMORY_RATIO DSA_BACKEND=triton REPLAYSSM=1
export KV_OFFLOADING=none KV_OFFLOAD_BACKEND="" KV_OFFLOAD_BACKEND_METADATA="" TOTAL_CPU_DRAM_GB=0
export MAX_MODEL_LEN=0 CONC PORT DURATION
export EXP_NAME="glm5.3flash_tp${TP}_conc${CONC}_kvnone_spec-mtp"
export RESULT_FILENAME="${EXP_NAME}_fp8_sglang_tp${TP}-pp1-dcp1-pcp1-ep1-dpafalse_disagg-false_spec-mtp_conc${CONC}_local-mi355x"
export RESULT_DIR="$RUN_DIR" AGENTIC_OUTPUT_DIR="$RUN_DIR"
export GPU_METRICS_CSV="$RUN_DIR/gpu_metrics.csv" SGLANG_TORCH_PROFILER_DIR="$RUN_DIR"
# shellcheck source=/dev/null
source "$IX/benchmarks/benchmark_lib.sh"
set +e +x

fail() { echo "$(now) FAILED: $*"; echo "AGENTX-INVALID: $*"; exit 1; }

resolve_trace_source || fail "could not resolve the AgentX trace corpus"
install_agentic_deps || fail "could not install the AgentX client"

# A server killed mid-build leaves aiter's JIT lock behind and the next boot waits on it
# forever. No server runs in this container (checked above), so any lock is stale.
find "${AITER_JIT_DIR:-$AITER_DIR/aiter/jit}/build" -maxdepth 1 -name 'lock_*' -delete 2>/dev/null

{
    echo "=== SGLANG_SIMULATE_ACC_* at launch ==="
    env | grep -E '^SGLANG_SIMULATE_ACC_' | sort
    echo "======================================="
} > "$SERVER_LOG"
(cd / && exec "${SERVER_CMD[@]}") >> "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
echo "$(now) server launched, pid $SERVER_PID"
wait_for_server_ready --port "$PORT" --server-log "$SERVER_LOG" --server-pid "$SERVER_PID" \
    || fail "server did not become ready; see $SERVER_LOG"
set +e +x
echo "$(now) server ready"
grep -a -hoE 'KV Cache is allocated.*|max_mamba_cache_size=[0-9]+|Memory pool end.*|Set DSA backends.*' "$SERVER_LOG" | sort -u | sed 's/^/  /'
for line in "${ACTIVATION_LINES[@]}"; do echo "  at ready: $(log_count "$line") lines of: $line"; done

(
    while sleep 600; do
        echo "$(now) running: 200 OK $(requests_ok), other status $(requests_other), decode lines $(log_count 'Decode batch'), scheduler exceptions $(log_count 'Scheduler hit an exception'), load $(cut -d' ' -f1-3 /proc/loadavg)"
    done
) &
HEARTBEAT_PID=$!

build_replay_cmd "$RUN_DIR" || fail "could not build the AgentX client command"
REPLAY_CMD+=" --server-metrics http://localhost:$PORT/metrics"
echo "$(now) AgentX client starting"
if [ "$PROFILE" = 1 ]; then
    run_agentic_replay_and_write_outputs "$RUN_DIR" > "$RUN_DIR/client.log" 2>&1 &
    CLIENT_PID=$!
    profile_capture
    kill_tree "$CLIENT_PID"; CLIENT_PID=""
    CLIENT_RC=0
    stop_heartbeat
    echo "$(now) AgentX client stopped after the profile window"
else
    run_agentic_replay_and_write_outputs "$RUN_DIR" > "$RUN_DIR/client.log" 2>&1
    CLIENT_RC=$?
    set +e +x
    stop_heartbeat
    echo "$(now) AgentX client finished, exit $CLIENT_RC"
fi

# ---- summary (read before the server is stopped: teardown logs its own exceptions) --
EXCEPTIONS=$(log_count 'Scheduler hit an exception')
[ "$CLIENT_RC" = 0 ] || PROBLEMS+=("client exit $CLIENT_RC")
[ "$EXCEPTIONS" = 0 ] || PROBLEMS+=("$EXCEPTIONS scheduler exceptions")
{
    echo "run: $NAME   concurrency $CONC   sglang $SRC_STATE"
    echo "applied PRs (sgl-project/sglang): $STACK_PRS"
    echo "requests: 200 OK $(requests_ok), other status $(requests_other), scheduler exceptions $EXCEPTIONS"
    echo "decode lines $(log_count 'Decode batch'), prefill lines $(log_count 'Prefill batch'), mean accept length $(grep -a 'Decode batch' "$SERVER_LOG" | grep -o 'accept len: [0-9.]*' | awk '{s += $3; n++} END {if (n) printf "%.2f", s / n}')"
    for line in "${ACTIVATION_LINES[@]}"; do echo "activation: $(log_count "$line") lines of: $line"; done
    if [ "$PROFILE" = 1 ]; then
        echo "profile: $(ls "$RUN_DIR/torch_profile" 2>/dev/null | grep -c 'trace.json') trace files in $RUN_DIR/torch_profile"
    else
    python3 - "$RUN_DIR/$RESULT_FILENAME.json" <<'EOF'
import json, sys
try:
    blob = json.load(open(sys.argv[1]))
    lat = blob["request_metrics"]["latency"]
    tput = blob["request_metrics"]["throughput"]["per_gpu"]["total_tput_tps"]
except (OSError, KeyError, ValueError) as err:
    print(f"result: MISSING ({type(err).__name__}: {err})")
    sys.exit(3)
print(f"result: P90 interactivity {lat['intvty']['p90']:.1f} | P50 interactivity {lat['intvty']['p50']:.1f} | "
      f"ITL p50 {lat['itl']['p50'] * 1000:.2f} ms | ITL p90 {lat['itl']['p90'] * 1000:.2f} ms | "
      f"TTFT mean {lat['ttft']['mean']:.3f} s | TTFT p90 {lat['ttft']['p90']:.2f} s | "
      f"per-GPU {tput:,.0f} tok/s | profiled requests {blob['num_requests_successful']:,} of {blob['num_requests_total']:,}")
EOF
    fi
} | tee "$RUN_DIR/summary.txt"
if [ "$PROFILE" = 1 ]; then
    grep -q '^profile: [1-9]' "$RUN_DIR/summary.txt" || PROBLEMS+=("no profile traces")
else
    grep -q '^result: P90' "$RUN_DIR/summary.txt" || PROBLEMS+=("no result JSON")
fi
if [ "$PROFILE" != 1 ]; then
    # A closed-loop replay's arrivals depend on the server's speed: record them, next
    # to the reference run's with --compare-to (agentx_arrivals.py).
    if [ -n "$COMPARE_TO" ]; then
        python3 "$HERE/agentx_arrivals.py" "$RUN_DIR" "$OUT_ROOT/$COMPARE_TO" | tee -a "$RUN_DIR/summary.txt"
    else
        python3 "$HERE/agentx_arrivals.py" "$RUN_DIR" | tee -a "$RUN_DIR/summary.txt"
    fi
fi
for kv in "${EXPECT[@]:-}"; do
    [ -n "$kv" ] || continue
    regex="${kv%=*}"; want="${kv##*=}"; got=$(log_count "$regex")
    echo "expect: '$regex' wanted $want, got $got" | tee -a "$RUN_DIR/summary.txt"
    [ "$got" = "$want" ] || PROBLEMS+=("expected $want lines of '$regex', got $got")
done

stop_server
if [ ${#PROBLEMS[@]} -eq 0 ]; then
    if [ "$PROFILE" = 1 ]; then echo "AGENTX-PROFILE-OK $(now)"; else echo "AGENTX-OK $(now)"; fi | tee -a "$RUN_DIR/summary.txt"
else
    echo "AGENTX-INVALID: $(IFS=';'; echo "${PROBLEMS[*]}")" | tee -a "$RUN_DIR/summary.txt"
    exit 1
fi
