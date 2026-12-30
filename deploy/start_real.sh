#!/usr/bin/env bash
set -e
export ROS_LOCALHOST_ONLY=1
DEPLOY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/humble/setup.bash
for workspace in imu_ws control_ws rl_real_py; do
  if [[ ! -f "$DEPLOY_DIR/$workspace/install/setup.bash" ]]; then
    echo "Missing build: deploy/$workspace; run colcon build there" >&2
    exit 1
  fi
  source "$DEPLOY_DIR/$workspace/install/setup.bash"
done
if [[ ! -x "$DEPLOY_DIR/.venv/bin/python" ]]; then
  echo "Missing ROS Python runtime: see deploy/README_W1196.txt" >&2
  exit 1
fi
exec "$DEPLOY_DIR/.venv/bin/python" "$DEPLOY_DIR/launch_real.py" "$@"
