#!/usr/bin/env bash
set -euo pipefail
directory=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
test -f /opt/ros/humble/setup.bash
# Humble hosts already provide python3-pip; this also works without ensurepip.
/usr/bin/python3 -m venv --without-pip --system-site-packages "$directory/.venv"
"$directory/.venv/bin/python" -m pip install -r "$directory/requirements-ros.txt"
