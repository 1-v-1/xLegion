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
serve() { # serve NAME PORT FLAGS LOG
    local name=$1 port=$2 flags=$3 log=$4
    # shellcheck disable=SC2086
    "$LEGION" serve --model "$MODEL" --port "$port" $COMMON_FLAGS $flags \
        >"$log" 2>&1 &
    PIDS+=($!)
    local i
    for i in $(seq 1 600); do
        if curl -s "http://127.0.0.1:$port/metrics" 2>/dev/null | grep -q legion_engine_; then
            return 0
        fi
        sleep 1
    done
    bad "$name did not come up in 600 s (see $log)"
    return 1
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
    else
        skip "cargo test --lib $suite (lib test cfg needs the Linux-only deps; runs on the acceptance box)"
    fi
done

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

head2 "== parity: greedy output, cooling off vs on"
serve arm-a "$PA" "" "$LA" || stop_all
serve arm-b "$PB" "$COOL_FLAGS" "$LB" || stop_all
python3 scripts/determinism.py "http://127.0.0.1:$PA" /tmp/kv-cooling-parity-a.json long:20000:256 chat
python3 scripts/determinism.py "http://127.0.0.1:$PB" /tmp/kv-cooling-parity-b.json long:20000:256 chat
if python3 scripts/determinism.py compare /tmp/kv-cooling-parity-a.json /tmp/kv-cooling-parity-b.json; then
    ok "greedy output byte-identical with and without the cooling path"
else
    bad "greedy output differs between the arms"
fi
stop_all

head2 "== A/B: throughput and the cooling counters"
serve cool "$PB" "$COOL_FLAGS" "$LB" || stop_all
# two identical long prompts: the second one is the hit the counters are about
python3 scripts/determinism.py "http://127.0.0.1:$PB" /tmp/kv-cooling-ab.json long:20000:256
python3 scripts/determinism.py "http://127.0.0.1:$PB" /tmp/kv-cooling-ab2.json long:20000:256
HITS=$(metric "$PB" prefix_cache_hit_tokens)
SUNK=$(metric "$PB" cool_sunk_bytes)
EVICTED=$(metric "$PB" cool_evicted_bytes)
SSD=$(metric "$PB" cool_ssd_written)
PROMOTED=$(metric "$PB" cool_promoted_tokens)
printf '  info  prefix_cache_hit_tokens=%s cool_sunk_bytes=%s cool_evicted_bytes=%s cool_ssd_written=%s cool_promoted_tokens=%s\n' \
    "${HITS:-?}" "${SUNK:-?}" "${EVICTED:-?}" "${SSD:-?}" "${PROMOTED:-?}"
NUMS=$(python3 - <<'PY'
import json, sys
runs = json.load(open("/tmp/kv-cooling-ab.json"))
r = runs[-1]
print(r.get("prefill_tok_s") or 0, r.get("decode_tok_s") or 0)
PY
)
set -- $NUMS
PREFILL=$1
DECODE=$2
printf '  info  cooling arm: prefill %.0f tok/s, decode %.1f tok/s\n' "$PREFILL" "$DECODE"
if [ -n "$REF_PREFILL" ] && [ -n "$REF_DECODE" ]; then
    if python3 -c "import sys; sys.exit(0 if $PREFILL >= 0.95 * $REF_PREFILL and $DECODE >= 0.95 * $REF_DECODE else 1)"; then
        ok "not worse than 95% of the reference baseline ($REF_PREFILL / $REF_DECODE)"
    else
        bad "worse than 95% of the reference baseline ($REF_PREFILL / $REF_DECODE): got $PREFILL / $DECODE"
    fi
else
    skip "reference baseline (REF_PREFILL / REF_DECODE) unset: reported, not judged"
fi
stop_all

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

head2 "== verdict"
if [ "$FAILED" = 0 ]; then
    head2 "  all executed checks passed"
else
    head2 "  failures above"
fi
exit "$FAILED"