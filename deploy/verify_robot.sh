#!/usr/bin/env bash
set -e
directory=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source /opt/ros/humble/setup.bash
for workspace in imu_ws control_ws rl_real_py; do
  source "$directory/$workspace/install/setup.bash"
done
# The observation session is local to this computer and isolated from live control.
export ROS_LOCALHOST_ONLY=1
: "${ROS_DOMAIN_ID:?Set the reviewed runtime domain before using this utility}"
[[ "$ROS_DOMAIN_ID" =~ ^(0|[1-9][0-9]{0,2})$ ]] || exit 2
[[ "$ROS_DOMAIN_ID" != "61" ]] || { echo "The verification domain must be isolated." >&2; exit 2; }
export ROS_DOMAIN_ID=61
exec "$directory/.venv/bin/python" "$directory/verify_robot.py" "$@"
