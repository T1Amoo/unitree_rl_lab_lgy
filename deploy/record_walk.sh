#!/usr/bin/env bash
set -e
directory=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source /opt/ros/humble/setup.bash
source "$directory/control_ws/install/setup.bash"
export ROS_LOCALHOST_ONLY=1
: "${ROS_DOMAIN_ID:?Set the reviewed runtime domain before using this utility}"
[[ "$ROS_DOMAIN_ID" =~ ^(0|[1-9][0-9]{0,2})$ ]] || exit 2
export ROS_DOMAIN_ID
exec "$directory/.venv/bin/python" "$directory/record_walk.py" "$@"
