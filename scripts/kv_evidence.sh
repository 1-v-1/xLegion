#!/usr/bin/env bash
# The refactor's readouts, one command per cell: scripts/kv_evidence.sh CELLS BIN MODEL
#
# CELLS: a file of one command line per cell (the bench invocation, with $BIN and $MODEL
# expanding inside). For each cell: run it, print the lines that carry the refactor's
# evidence - the load-time census, every ledger transition, the clamp warnings, the
# prefill/decode phase lines - and judge the invariants the readouts can judge:
#
#   G1  kind=6 lines must be zero (a stale slot copy; the mirror missed)
#   G4  slots_idle_gib on every ledger line must stay under KV_IDLE_GIB (default 2.0)
#       while the cache is live and serving nothing
# G2 and G3 are printed, not judged: every tok/s line (the phase numbers the matrix is
# read from) and every pinned/host line (G3's home: the overflow lives in pinned, mapped
# RAM). A weak cell shows up as a phase line below its neighbours, by eye or by grep.
#
# Exit status 1 if any cell fails either check; warnings for a missing census line.
set -u
CELLS=${1:?cells file} BIN=${2:?bin} MODEL=${3:?model}
IDLE_GIB=${KV_IDLE_GIB:-2.0}
fails=0
expect=""
base=""
while IFS= read -r line; do
    case $line in
      '# expect '*) expect=${line#'# expect '}; continue ;;
      '# base '*) base=${line#'# base '}; continue ;;
      ''|'#'*) continue ;;
    esac
    # A cell line is the subcommand and its own flags; `$BIN` and the shared
    # `# base` flags (the long serve/bench preamble) are prepended here. A line
    # that still carries `$BIN` is honoured too, for copy-paste from a shell.
    cmd=${line//\$BIN/$BIN}
    case $cmd in
      "$BIN "*) cmd=${cmd#"$BIN "} ;;
    esac
    if [ -n "$base" ]; then cmd="$BIN $base $cmd"; else cmd="$BIN $cmd"; fi
    cmd=${cmd//\$MODEL/$MODEL}
    echo "== $line"
    out=$({ eval "$cmd" ; } 2>&1)
    echo "$out" | grep -E "kv slot cache:|kind=6|prefill:|decode:|tok/s|pinned|host" | sed 's/^/   /'
    n6=$(echo "$out" | grep -c "kind=6" || true)
    nc=$(echo "$out" | grep -c "census" || true)
    nl=$(echo "$out" | grep -c "kv slot cache:" || true)
    verdict="ok"
    if [ "$n6" -gt 0 ]; then verdict="FAIL(G1 kind6=$n6)"; fails=$((fails+1)); fi
    worst=$(echo "$out" | grep -o "slots_idle_gib=[0-9.]*" | cut -d= -f2 | sort -g | tail -1)
    if [ -n "$worst" ] && awk -v w="$worst" -v t="$IDLE_GIB" 'BEGIN{exit !(w>t)}'; then
        verdict="$verdict FAIL(G4 idle=${worst}Gib>${IDLE_GIB})"; fails=$((fails+1))
    fi
    if [ "$nc" -eq 0 ]; then verdict="$verdict WARN(no census line)"; fi
    # G2's weak-cell check, when the cell declares its floor: `# expect decode>=2800`.
    for rule in $expect; do
        name=${rule%%[<>=]*}
        op=${rule#"$name"}
        op=${op%%[0-9]*}
        num=${rule#*"$op"}
        case $name in
          decode) got=$(echo "$out" | sed -n 's/.*then \([0-9.]*\) tok\/s.*/\1/p' | head -1) ;;
          # G3's home, read from the load-time census: the host tier's tokens.
          host)   got=$(echo "$out" | sed -n 's/.*host=\([0-9]*\).*/\1/p' | head -1) ;;
          *) got="" ;;
        esac
        # The invariant a rule judges is named by the field it reads.
        case $name in
          host) inv=G3 ;;
          *) inv=G2 ;;
        esac
        if [ -n "$got" ] && awk -v g="$got" -v w="$num" -v o="$op" 'BEGIN{
            if (o ~ />=/) exit !(g >= w)
            if (o ~ />/)  exit !(g > w)
            if (o ~ /<=/) exit !(g <= w)
            if (o ~ /</)  exit !(g < w)
            exit 0 }'; then
            :
        else
            verdict="$verdict FAIL($inv $name=${got:-none} $op $num)"
            fails=$((fails+1))
        fi
    done
    expect=""
    echo "   summary: kind6=$n6 census_lines=$nc ledger_lines=$nl worst_idle_gib=${worst:-none} -> $verdict"
done < "$CELLS"
if [ "$fails" -gt 0 ]; then
    echo "kv evidence: $fails cell(s) failed"
    exit 1
fi
echo "kv evidence: all cells clean"
