#!/usr/bin/env bash
set -euo pipefail
repository=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
manager="${BIPED_CONDA_EXE:-conda}"
cd "$repository"
exec "$manager" run --no-capture-output -n biped python tools/w1196_v1/sim2sim.py "$@"
