#!/usr/bin/env bash
set -euo pipefail
directory=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
joint=$(basename -- "$directory")
case "$joint" in [LR][1-6]) ;; *) echo 'Install this entry inside an L1..L6 or R1..R6 folder.' >&2; exit 2;; esac
repository=$(cd -- "$directory/../../unitree_rl_lab_biped" && pwd)
mode=${1:-help}
if (( $# )); then shift; fi
usage() {
  cat <<EOF
$joint PACE single-joint pilot
  ./test.sh check                 Offline check; no devices or motor enable.
  ./test.sh read                  Read feedback for 10s; no motor enable or position commands.
  ./test.sh start LOWER UPPER     Inspected absolute angle limits in rad; enables motors.
  ./test.sh stop                  Support the robot first; stop this PACE session.

Pilot: +/-0.03 rad, 0.1 -> 1 Hz, 2s hold + 20s chirp + 2s hold.
Training pose per leg: [-0.1, 0, 0, 0.2, -0.1, 0] rad.
Inspect ALL joint paths for preparation, plus the selected joint chirp window.
LB+START smoothly prepares ALL joints (target speed <= 0.2 rad/s; 5x previous speed).
When ready: release LB/START, then START alone starts ONE recording.
Manual waiting has no automatic timeout; feedback/joystick guards remain active during control.
Other 11 joints hold training pose. B aborts and holds the last target.
Normal completion returns to training pose and keeps holding.
SSH disconnection does not stop tmux. Reattach: tmux attach -t w1196_pace
Output: $directory/YYYYmmdd_HHMMSS_readonly or _chirp
EOF
}
case "$mode" in
  check)
    [[ $# == 0 ]] || { usage; exit 2; }
    exec "$repository/deploy/start_pace.sh" --check-only --joint "$joint" --pose training
    ;;
  read)
    [[ $# == 0 ]] || { usage; exit 2; }
    output="$directory/$(date +%Y%m%d_%H%M%S)_readonly"
    echo "Read-only output: $output"
    exec "$repository/deploy/verify_robot.sh" --feedback-only --duration 10 --output "$output"
    ;;
  start)
    [[ $# == 2 ]] || { usage; exit 2; }
    output="$directory/$(date +%Y%m%d_%H%M%S)_chirp"
    echo "Recording output: $output"
    exec "$repository/deploy/start_pace.sh" --execute --pose training --joint "$joint" --lower "$1" --upper "$2" \
      --amplitude 0.03 --f0 0.1 --f1 1 --duration 20 --before 2 --after 2 --taper 2 --output "$output"
    ;;
  stop)
    [[ $# == 0 ]] || { usage; exit 2; }
    exec "$repository/deploy/stop_pace.sh"
    ;;
  help|-h|--help) usage;;
  *) usage; exit 2;;
esac
