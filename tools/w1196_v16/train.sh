#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y
exec "${BIPED_PYTHON:-python3}" -u tools/w1196_v16/train.py --headless "$@"
