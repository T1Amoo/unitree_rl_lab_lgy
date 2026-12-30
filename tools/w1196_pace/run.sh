#!/usr/bin/env bash
set -euo pipefail
repository=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
manager="${BIPED_CONDA_EXE:-conda}"
cd "$repository"
if [[ ${1:-} == convert ]]; then
  shift
  exec "$manager" run --no-capture-output -n biped python tools/w1196_pace/dataset.py "$@"
fi
output=''
arguments=("$@")
for ((index=0; index<${#arguments[@]}; index++)); do
  if [[ ${arguments[index]} == --output ]]; then output="${arguments[index+1]:-}"; fi
  if [[ ${arguments[index]} == --output=* ]]; then output="${arguments[index]#--output=}"; fi
done
"$manager" run --no-capture-output -n biped python -u tools/w1196_pace/isaac_fit.py "$@"
# Kit fast shutdown can exit 0 while unwinding an exception. Require the explicit
# completion artifact too; the simulator writes failure.json before shutting down.
if [[ -n "$output" ]]; then
  /usr/bin/python3 - "$output" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
if (p/'failure.json').exists() or not (p/'result.json').is_file():
    raise SystemExit('PACE did not complete; inspect failure.json and simulator log')
json.loads((p/'result.json').read_text())
PY
fi
