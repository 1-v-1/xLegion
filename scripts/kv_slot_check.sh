#!/usr/bin/env bash
# The KV slot cache's acceptance runs (docs/kv-slot-cache.md §5), for the Linux box.
#
#   scripts/kv_slot_check.sh test     cargo test --lib qsa_slot + slot_cache
#   scripts/kv_slot_check.sh test-all cargo test --lib (the whole suite: the feature changed
#                                     KvPool::new_tiered's signature and the engine's stats)
#   scripts/kv_slot_check.sh build    scripts/build.sh ac922 (nvcc's first run over the kernels)
#   scripts/kv_slot_check.sh log      serve with the cache on; print the startup log's
#                                     slot-cache / host-tier lines (the VRAM accounting)
#   scripts/kv_slot_check.sh greedy   determinism.py runs, cache off vs on, byte-compared
#   scripts/kv_slot_check.sh ab       the acceptance matrix per arm (docs §12 item 4):
#                                     20K and 120K prompts at C=1 and C=4 (override with
#                                     KV_SLOT_AB_CTX / KV_SLOT_AB_CONC), decode tok/s and
#                                     the server's kv_slot counters, off vs on
#
# Environment: KV_SLOT_MODEL / KV_SLOT_DRAFT (the GGUFs; defaulted to the unsloth snapshot
# layout), KV_SLOT_PORT (8090), KV_SLOT_TOKENS (98304), KV_SLOT_GREEDY (the determinism.py
# steps, default "chat long:20000:64").
set -euo pipefail
cd "$(dirname "$0")/.."

# The system gcc on the AC922-class boxes is too old for third_party/ggml's CPU sources
# (AltiVec intrinsics in powerpc/quants.c, an LRA ICE in ops.cpp); build.sh switches the
# release build to gcc-toolset-12, and the test stages compile the same ggml, so they take
# the same toolchain when it is there.
toolset=/opt/rh/gcc-toolset-12/enable
[ -r "$toolset" ] && . "$toolset"

BIN=target/release/legion
snap="$HOME/.cache/huggingface/hub/models--unsloth--Qwen3.8-Flash-Next-GGUF/snapshots"
MODEL=${KV_SLOT_MODEL:-$(ls -d "$snap"/*/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf 2>/dev/null | head -1)}
DRAFT=${KV_SLOT_DRAFT:-$(ls -d "$snap"/*/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf 2>/dev/null | head -1)}
PORT=${KV_SLOT_PORT:-8090}
SLOTS=${KV_SLOT_TOKENS:-98304}
GREEDY=${KV_SLOT_GREEDY:-"chat long:20000:64"}

need_model() {
    [ -n "$MODEL" ] && [ -n "$DRAFT" ] || {
        echo "set KV_SLOT_MODEL and KV_SLOT_DRAFT (the GGUFs)" >&2
        exit 2
    }
}

# The run that motivated the feature (6 V100s, layer split, MTP, long dataflow), minus the
# knob under test and --deterministic (a greedy-run-only flag).
GPUS=${KV_SLOT_GPUS:-6}
# Memory shapes: the host box's production values by default; a smaller box overrides
# (on AC922 the host tier takes device-addressable memory, so 4194304 tokens are
# device-side bytes and do not fit a 2-card container next to the weights).
CACHE_TOKENS=${KV_SLOT_CACHE_TOKENS:-131072}
HOST_TOKENS=${KV_SLOT_HOST_TOKENS:-4194304}
flags=(--model "$MODEL" --port "$PORT" --device cuda --gpus "$GPUS"
    --max-seqs 16 --ctx-size 1000000
    --spec mtp --spec-draft "$DRAFT" --spec-k 2
    --qsa-attn-chain --qsa-scores-tc --ple-ops
    --long-dataflow --weights-fp16 load --weights-fp16-gates
    --long-pipeline-micro 3072 --hc-fuse --long-dataflow-peer
    --kv-cache-tokens "$CACHE_TOKENS" --speed-projection on --kv-admission on-demand
    --kv-host-tokens "$HOST_TOKENS"
    --cache-type-k q8_0 --cache-type-v q8_0 --mtp-window 32768)

serve_up() { # serve_up <log> <arm> <prefix flags...>: start and wait; a dead on-arm
             # server retries at half the slots (the region competes with weight staging
             # for VRAM on tight boxes; the floor is the slot cache's own 65536 minimum)
    local log=$1 arm=$2; shift 2
    # NOT named `flags`: bash locals are dynamically scoped, and serve_bg reads the
    # global `flags` base array by that name — a local shadow here would pass every
    # prefix flag twice (clap: "cannot be used multiple times").
    local slots=$SLOTS pid attempt=0 sflags
    while :; do
        sflags=("$@")
        if [ "$arm" = on ]; then sflags+=(--kv-slot-cache="$slots"); else sflags+=(--kv-slot-cache=0); fi
        pid=$(serve_bg "$log" "${sflags[@]}")
        wait_port "$pid" "$log" && { echo "$pid"; return 0; }
        [ "$arm" = on ] && [ $attempt -lt 2 ] || return 1
        attempt=$((attempt + 1))
        slots=$((slots / 2))
        [ "$slots" -ge 65536 ] || return 1
        echo "on-arm server died at startup; retrying with --kv-slot-cache=$slots" >&2
    done
}

wait_port() { # wait_port <pid> <log>: the port comes up, the server dies, or thirty minutes pass
    local pid=$1 log=$2 waited=0 state
    for _ in $(seq 1 900); do
        (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null && return 0
        # A reaped-but-unwaited child stays a zombie, and `kill -0` still succeeds on one:
        # read the process state where /proc exists.
        state=alive
        if [ -r "/proc/$pid/stat" ]; then
            state=$(cut -d' ' -f3 "/proc/$pid/stat" 2>/dev/null || echo alive)
        fi
        if ! kill -0 "$pid" 2>/dev/null || [ "$state" = Z ]; then
            echo "the server exited before coming up; its log:" >&2
            tail -40 "$log" >&2
            return 1
        fi
        waited=$((waited + 2))
        [ $waited -eq 20 ] &&
            echo "waiting for the server on :$PORT (log: $log — tail -f it)" >&2
        sleep 2
    done
    echo "the server did not come up on :$PORT in 30 minutes; its log:" >&2
    tail -40 "$log" >&2
    return 1
}

# serve_bg <log> <arm flags...>: the server in the background, its pid on stdout.
serve_bg() {
    local log=$1
    shift
    "$BIN" serve "${flags[@]}" "$@" >"$log" 2>&1 &
    echo $!
}

stop() {
    kill "$1" 2>/dev/null || true
    wait "$1" 2>/dev/null || true
}

case "${1:-help}" in
test)
    cargo test --lib qsa_slot
    cargo test --lib slot_cache
    ;;
test-all)
    cargo test --lib
    ;;
build)
    scripts/build.sh ac922
    ;;
log)
    need_model
    "$BIN" serve "${flags[@]}" --kv-slot-cache "$SLOTS" >/tmp/kv_slot_log.txt 2>&1 &
    pid=$!
    for _ in $(seq 1 900); do
        grep -qE "KV slot cache|cache fitted|host tier" /tmp/kv_slot_log.txt && break
        sleep 2
    done
    sleep 5
    stop "$pid"
    grep -E "KV slot cache|host tier|cache fitted|slot_cache" /tmp/kv_slot_log.txt ||
        tail -30 /tmp/kv_slot_log.txt
    ;;
greedy)
    need_model
    for arm in off on; do
        log=/tmp/kv_slot_greedy_$arm.log
        # `--deterministic` requires prefix caching off (and the draft temperature at 0, which
        # is the default); `--spec-fixed` per determinism.py's note for runs with drafts.
        pid=$(serve_up "$log" "$arm" --deterministic --prefix-cache-states 0 --spec-fixed)
        # shellcheck disable=SC2086  # the steps are words on purpose
        python3 scripts/determinism.py run "http://127.0.0.1:$PORT" \
            /tmp/kv_slot_greedy_$arm.json $GREEDY
        stop "$pid"
    done
    python3 scripts/determinism.py compare \
        /tmp/kv_slot_greedy_off.json /tmp/kv_slot_greedy_on.json
    ;;
ab)
    need_model
    for arm in off on; do
        log=/tmp/kv_slot_ab_$arm.log
        pid=$(serve_up "$log" "$arm")
        # The acceptance matrix (docs §12 item 4): the 20K arm is the post-gate parity
        # check, the 120K arm the streaming+guard winning window; C=1 and C=4 because
        # the decode low-utilisation story is per-concurrency. Prompt tokens and
        # concurrency are bench parameters — one serve per arm carries the whole grid.
        for ctx in ${KV_SLOT_AB_CTX:-20000 120000}; do
            for conc in ${KV_SLOT_AB_CONC:-1 4}; do
                echo "== $arm ctx=$ctx conc=$conc =="
                "$BIN" bench --workload bandwidth --prompt-tokens "$ctx" --concurrency "$conc" \
                    --gen-tokens 256 --url "http://127.0.0.1:$PORT"
            done
        done
        # The server stats line carries the counters (docs §4.9).
        grep -o "kv_slot_[a-z]*=[0-9]*" "$log" | tail -8 || true
        stop "$pid"
    done
    ;;
*)
    sed -n '2,15p' "$0"
    ;;
esac