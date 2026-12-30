#!/usr/bin/env bash
set -euo pipefail
directory=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export ROS_LOCALHOST_ONLY=1
set +u
source /opt/ros/humble/setup.bash
for workspace in imu_ws control_ws rl_real_py; do
  source "$directory/$workspace/install/setup.bash"
done
set -u
exec "$directory/.venv/bin/python" "$directory/launch_pace.py" "$@"
