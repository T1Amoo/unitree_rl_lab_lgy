#!/usr/bin/env bash
set -e
DEPLOY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec /usr/bin/python3 "$DEPLOY_DIR/stop_nodes.py"
