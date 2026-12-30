#!/usr/bin/env bash
set -euo pipefail
directory=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repository=$(cd -- "$directory/../../unitree_rl_lab_biped" && pwd)
mode=${1:-help}
if (( $# )); then shift; fi
case "$mode" in
  check) [[ $# == 0 ]] || exit 2
    exec "$repository/deploy/start_pace.sh" --check-only --joint L1 --pose training --sequence paired_hips ;;
  start) [[ $# == 2 ]] || { echo 'Usage: ./paired_hips.sh start LOWER UPPER (both hips inspected)' >&2; exit 2; }
    output="$directory/$(date +%Y%m%d_%H%M%S)_suspended_opposed"
    exec "$repository/deploy/start_pace.sh" --execute --joint L1 --pose training --sequence paired_hips \
      --lower "$1" --upper "$2" --output "$output" ;;
  stop) [[ $# == 0 ]] || exit 2; exec "$repository/deploy/stop_pace.sh" ;;
  resume) [[ $# == 3 ]] || { echo 'Usage: ./paired_hips.sh resume SOURCE LOWER UPPER' >&2; exit 2; }
    output="$directory/$(date +%Y%m%d_%H%M%S)_suspended_opposed_resume"
    exec "$repository/deploy/start_pace.sh" --execute --joint L1 --pose training --sequence paired_hips \
      --resume-source "$1" --lower "$2" --upper "$3" --output "$output" ;;
  *) echo 'Usage: ./paired_hips.sh check | start LOWER UPPER | resume SOURCE LOWER UPPER | stop'
     echo 'L1/R1 opposite. LB+START: 4-second preparation, both joint 2 at zero. START: seven groups. B: abort both.' ;;
esac
