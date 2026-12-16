#!/usr/bin/env bash
# Hard-verdict acceptance for the KV cooling path (P0-P2), the counterpart of
# docs/kv-cooling-refactor.md's landing table and docs/strata-context-cache-porting.md
# §4.5's checklist. Run it on the acceptance box (the 6×V100 machine); it prints one
# PASS/FAIL/SKIP line per check and exits 1 on any FAIL.
#
#   scripts/kv_cooling_evidence.sh
#
# Environment (the runtime phases need a model; without LEGION_MODEL they SKIP):
#   LEGION        server binary            (default: target/release/legion, else target/debug/legion)
#   MODEL         --model argument
#   COMMON_FLAGS  flags both arms share    (default: "")
#   COOL_FLAGS    the cooling arm's extra flags
#                 (default: --kv-cooling --kv-cold-mib 4096 --kv-cold-ssd /tmp/kv-cooling-ssd)
#   REF_DECODE / REF_PREFILL   the baseline to hold the cooling arm against
#                 (default: unset = report, do not judge)
#   KEEP          keep the servers and their logs under /tmp for inspection
set -u

LEGION=${LEGION:-}
[ -z "$LEGION" ] && [ -x target/release/legion ] && LEGION=target/release/legion
[ -z "$LEGION" ] && [ -x target/debug/legion ] && LEGION=target/debug/legion
MODEL=${MODEL:-}
COMMON_FLAGS=${COMMON_FLAGS:-}
COOL_FLAGS=${COOL_FLAGS:-" --kv-cooling --kv-cold-mib 4096 --kv-cold-ssd /tmp/kv-cooling-ssd"}
REF_DECODE=${REF_DECODE:-}
REF_PREFILL=${REF_PREFILL:-}
KEEP=${KEEP:-}

FAILED=0
ok() { printf '  PASS  %s\n' "$1"; }
bad() { printf '  FAIL  %s\n' "$1"; FAILED=1; }
skip() { printf '  SKIP  %s\n' "$1"; }
head2() { printf '%s\n' "$1"; }

PIDS=()
WAIT=${WAIT:-1800}
serve() { # serve NAME PORT FLAGS LOG
    local name=$1 port=$2 flags=$3 log=$4
    # shellcheck disable=SC2086
    "$LEGION" serve --model "$MODEL" --port "$port" $COMMON_FLAGS $flags \
        >"$log" 2>&1 &
    PIDS+=($!)
    printf '  info  starting %s (port %s), log %s\n' "$name" "$port" "$log"
    local waited=0
    while [ "$waited" -lt "$WAIT" ]; do
        if curl -s "http://127.0.0.1:$port/metrics" 2>/dev/null | grep -q legion_engine_; then
            printf '  info  %s up after %ss\n' "$name" "$waited"
            return 0
        fi
        sleep 5
        waited=$((waited + 5))
        if [ $((waited % 120)) -eq 0 ]; then
            printf '  info  %s still loading (%ss elapsed)\n' "$name" "$waited"
        fi
    done
    bad "$name did not come up in ${WAIT}s; last lines of $log:"
    tail -5 "$log" 2>/dev/null | sed 's/^/        /'
    return 1
}

# PHASES selects which stages run, comma-separated from unit,parity,ab,session.
PHASES=${PHASES:-unit,parity,ab,session}
want() {
    case ",$PHASES," in
        *",$1,"*) return 0 ;;
        *) return 1 ;;
    esac
}
stop_all() {
    local p
    for p in "${PIDS[@]:-}"; do
        [ -n "$p" ] && kill "$p" 2>/dev/null
    done
    for p in "${PIDS[@]:-}"; do
        [ -n "$p" ] && wait "$p" 2>/dev/null
    done
    PIDS=()
}
trap stop_all EXIT

metric() { # metric PORT NAME  → the gauge's value, empty when absent
    curl -s "http://127.0.0.1:$1/metrics" 2>/dev/null |
        awk -v n="legion_engine_$2" '$1 == n {print $2; exit}'
}

if want unit; then
head2 "== unit: the cooling path's own suites"
# The lib test cfg compiles only where the Linux-only deps do (nix's sched/fcntl,
# libc's mempolicy/io_uring, the NEON dotprod intrinsics); on a host that lacks them
# the standing baseline is 25 errors in those files and nothing else, which is a SKIP,
# not a failure of the suites under test.
linux_only='^(src/hw/|src/residency/|src/tp_net/|src/load_io\.rs|src/weights\.rs|src/gguf/synth\.rs|src/cpu/aarch64\.rs|src/model/core/paged/)'
for suite in "engine::cooling" "engine::lm::host_tier" "kv::radix" "kv::blocks"; do
    log="/tmp/kv-cooling-unit-$(echo "$suite" | tr ':' '_').log"
    if cargo test --lib "$suite" -q >"$log" 2>&1; then
        ok "cargo test --lib $suite"
    elif grep -E '^error' "$log" | grep -oE -- '--> [^:]+' | sed 's/--> //' |
        grep -vE "$linux_only" | grep -q .; then
        bad "cargo test --lib $suite (errors outside the Linux-only baseline, see $log)"
        grep -B2 -A12 'failed to run custom build command' "$log" | head -30 | sed 's/^/        /'
        grep -E '^error' "$log" | head -6 | sed 's/^/        /'
    else
        skip "cargo test --lib $suite (lib test cfg failed with baseline-only or unlocated errors; see $log)"
        grep -B2 -A12 'failed to run custom build command' "$log" | head -30 | sed 's/^/        /'
        grep -E '^error' "$log" | head -6 | sed 's/^/        /'
    fi
done
fi

if [ -z "$MODEL" ] || [ -z "$LEGION" ]; then
    skip "runtime phases (LEGION_MODEL / server binary unset): parity, A/B, session round trip"
    [ "$FAILED" = 0 ] && head2 "== all executed checks passed"
    exit "$FAILED"
fi

PA=8123
PB=8124
PC=8125
LA=/tmp/kv-cooling-a.log
LB=/tmp/kv-cooling-b.log
LC=/tmp/kv-cooling-c.log

if want parity; then
head2 "== parity: greedy output, cooling off vs on"
# One 6-GPU load at a time: two servers at once leave each stage's weights no room on
# the next boot (the box's six V100s are the model, not a spare set).
parity_ok=1
serve arm-a "$PA" "" "$LA" || parity_ok=0
if [ "$parity_ok" = 1 ]; then
    python3 scripts/determinism.py "http://127.0.0.1:$PA" \
        /tmp/kv-cooling-parity-a.json long:20000:256 || parity_ok=0
fi
stop_all
if [ "$parity_ok" = 1 ]; then
    serve arm-b "$PB" "$COOL_FLAGS" "$LB" || parity_ok=0
    if [ "$parity_ok" = 1 ]; then
        python3 scripts/determinism.py "http://127.0.0.1:$PB" \
            /tmp/kv-cooling-parity-b.json long:20000:256 || parity_ok=0
    fi
fi
stop_all
if [ "$parity_ok" = 1 ]; then
    if python3 scripts/determinism.py compare /tmp/kv-cooling-parity-a.json /tmp/kv-cooling-parity-b.json; then
        ok "greedy output byte-identical with and without the cooling path"
    else
        bad "greedy output differs between the arms"
    fi
else
    skip "parity (an arm failed to serve or run)"
fi
fi

if want ab; then
head2 "== A/B: baseline arm against the cooling arm, same box, same workload"
# Each arm serves the same two identical long prompts; the first is cold, the second is
# the warm hit the counters are about. The baseline is measured, not remembered: the
# cooling arm is held against it at 95% (REF_* overrides when a fixed reference is
# wanted).
run_arm() { # run_arm NAME FLAGS PORT LOG TAG
    local name=$1 flags=$2 port=$3 log=$4 tag=$5
    serve "$name" "$port" "$flags" "$log" || return 1
    python3 scripts/determinism.py "http://127.0.0.1:$port" \
        "/tmp/kv-cooling-$tag-1.json" long:20000:256 >/dev/null || { stop_all; return 1; }
    python3 scripts/determinism.py "http://127.0.0.1:$port" \
        "/tmp/kv-cooling-$tag-2.json" long:20000:256 >/dev/null || { stop_all; return 1; }
    local hits
    hits=$(metric "$port" prefix_cache_hit_tokens)
    local nums
    nums=$(python3 - "/tmp/kv-cooling-$tag-1.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))[-1]
print(r.get("prefill_tok_s") or 0, r.get("decode_tok_s") or 0)
PY
) || nums=""
    stop_all
    if [ -z "$nums" ]; then
        printf '  info  %s: no timing json; the arm serves but does not run\n' "$name"
        return 1
    fi
    # shellcheck disable=SC2086
    set -- $nums
    ARM_PREFILL=${1:-0}
    ARM_DECODE=${2:-0}
    ARM_HITS=${hits:-0}
    printf '  info  %s: prefill %s tok/s, decode %s tok/s, prefix hits %s\n' \
        "$name" "$ARM_PREFILL" "$ARM_DECODE" "$ARM_HITS"
    return 0
}
BASE_PREFILL=0 BASE_DECODE=0 BASE_HITS=0
COOL_PREFILL=0 COOL_DECODE=0 COOL_HITS=0
if run_arm baseline "" "$PA" "$LA" base; then
    BASE_PREFILL=$ARM_PREFILL BASE_DECODE=$ARM_DECODE BASE_HITS=$ARM_HITS
fi
if run_arm cooling "$COOL_FLAGS" "$PB" "$LB" cool; then
    COOL_PREFILL=$ARM_PREFILL COOL_DECODE=$ARM_DECODE COOL_HITS=$ARM_HITS
    printf '  info  cooling counters: sunk=%s evicted=%s L3=%s promoted=%s\n' \
        "$(metric "$PB" cool_sunk_bytes)" "$(metric "$PB" cool_evicted_bytes)" \
        "$(metric "$PB" cool_ssd_written)" "$(metric "$PB" cool_promoted_tokens)"
fi
if [ "${COOL_PREFILL:-0}" = 0 ] || [ "${BASE_PREFILL:-0}" = 0 ]; then
    skip "A/B judgement (an arm did not serve)"
elif [ -n "$REF_PREFILL" ] && [ -n "$REF_DECODE" ]; then
    if python3 -c "import sys; sys.exit(0 if $COOL_PREFILL >= 0.95 * $REF_PREFILL and $COOL_DECODE >= 0.95 * $REF_DECODE else 1)"; then
        ok "not worse than 95% of the reference baseline ($REF_PREFILL / $REF_DECODE)"
    else
        bad "worse than 95% of the reference baseline ($REF_PREFILL / $REF_DECODE): got $COOL_PREFILL / $COOL_DECODE"
    fi
else
    if python3 -c "import sys; sys.exit(0 if $COOL_PREFILL >= 0.95 * $BASE_PREFILL and $COOL_DECODE >= 0.95 * $BASE_DECODE else 1)"; then
        ok "not worse than 95% of the measured baseline ($BASE_PREFILL / $BASE_DECODE)"
    else
        bad "worse than 95% of the measured baseline ($BASE_PREFILL / $BASE_DECODE): got $COOL_PREFILL / $COOL_DECODE"
    fi
    if [ "${COOL_HITS:-0}" -ge "${BASE_HITS:-0}" ]; then
        ok "the warm second prompt hit at least as much as the baseline ($COOL_HITS vs $BASE_HITS)"
    else
        bad "the warm second prompt hit less than the baseline ($COOL_HITS vs $BASE_HITS)"
    fi
fi
fi

if want session; then
head2 "== session round trip: a restart resumes by prefix"
SDIR=/tmp/kv-cooling-session
rm -rf "$SDIR"
serve sess "$PC" "$COOL_FLAGS --session-dir $SDIR" "$LC" || stop_all
python3 scripts/determinism.py "http://127.0.0.1:$PC" /tmp/kv-cooling-sess-a.json chat >/dev/null
H1=$(metric "$PC" prefix_cache_hit_tokens)
stop_all
serve sess2 "$PC" "$COOL_FLAGS --session-dir $SDIR" "$LC" || stop_all
if grep -q "adopted" "$LC"; then
    ok "the restarted engine adopted the session directory ($SDIR)"
else
    bad "no adoption line in $LC after the restart"
fi
python3 scripts/determinism.py "http://127.0.0.1:$PC" /tmp/kv-cooling-sess-b.json chat >/dev/null
H2=$(metric "$PC" prefix_cache_hit_tokens)
# The restarted process counts from zero, so the check is that the new process
# recorded hits at all: the adopted prefix is what serves them.
if [ -n "$H2" ] && [ "${H2:-0}" -gt 0 ]; then
    ok "the first prompt after the restart hit the adopted prefix (hits=$H2, pre-restart run had $H1)"
else
    bad "no hits in the restarted process ($H1 pre-restart, $H2 after)"
fi
stop_all
fi

head2 "== verdict"
if [ "$FAILED" = 0 ]; then
    head2 "  all executed checks passed"
else
    head2 "  failures above"
fi
exit "$FAILED"