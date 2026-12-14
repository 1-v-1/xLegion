#!/usr/bin/env bash
# Cross-check the refactor design book against the repo: every commit hash it cites must
# exist on the branch, every porting-notes section it cites must exist. Exit 1 on any gap.
set -u
cd "$(dirname "$0")/.."
python3 - <<'PY'
import io,re,subprocess,sys
doc=io.open('docs/kv-slot-refactor-strata.md',encoding='utf-8').read()
notes=io.open('docs/kv-streaming-porting-notes.md',encoding='utf-8').read()
log=subprocess.run(['git','log','--oneline','origin/feat/kv-slot-cache-opt'],capture_output=True,text=True).stdout
hashes=set(l.split()[0] for l in log.splitlines())
bad=[h for h in set(re.findall(r'\b([0-9a-f]{8})\b', doc))
     if h not in hashes and not any(h in x for x in hashes)]
secs=sorted(set(re.findall(r'§(4\.10\.\d+)', doc)) - set(re.findall(r'^### (4\.10\.\d+)', notes, re.M)))
if bad or secs:
    print('kv docs check: missing hashes', bad, 'missing sections', secs)
    sys.exit(1)
print('kv docs check: all cited commits and sections resolve')
PY
