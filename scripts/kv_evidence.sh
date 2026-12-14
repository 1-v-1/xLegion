#!/usr/bin/env bash
# The refactor's readouts, one command per cell: scripts/kv_evidence.sh CELLS BIN MODEL
#
# CELLS: a file of one command line per cell (the bench invocation, with $BIN and $MODEL
# expanding inside). For each cell: run it, then print under a header the lines that carry
# the refactor's evidence - the load-time census, every ledger transition, the clamp
# warnings, the prefill/decode phase lines - and the count of kind=6 lines (G1's verdict).
# Standard library of bash only; it reads what the run already says and invents nothing.
set -u
CELLS=${1:?cells file} BIN=${2:?bin} MODEL=${3:?model}
while IFS= read -r line; do
    case $line in ''|'#'*) continue ;; esac
    cmd=${line//\$BIN/$BIN}
    cmd=${cmd//\$MODEL/$MODEL}
    echo "== $line"
    out=$({ eval "$cmd" ; } 2>&1)
    echo "$out" | grep -E "kv slot cache:|kind=6|prefill:|decode:" | sed 's/^/   /'
    n6=$(echo "$out" | grep -c "kind=6" || true)
    nc=$(echo "$out" | grep -c "census" || true)
    nl=$(echo "$out" | grep -c "kv slot cache:" || true)
    echo "   summary: kind6=$n6 census_lines=$nc ledger_lines=$nl"
done < "$CELLS"
