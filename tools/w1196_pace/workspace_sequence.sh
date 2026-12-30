#!/usr/bin/env bash
set -euo pipefail
directory=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
joint=$(basename -- "$directory")
case "$joint" in [LR][1-6]) ;; *) echo 'Use inside an L1..L6 or R1..R6 folder.' >&2; exit 2;; esac
repository=$(cd -- "$directory/../../unitree_rl_lab_biped" && pwd)
mode=${1:-help}
if (( $# )); then shift; fi
case "$mode" in
  check)
    [[ $# == 0 ]] || exit 2
    exec "$repository/deploy/start_pace.sh" --check-only --joint "$joint" --pose training --sequence baseline7
    ;;
  start)
    [[ $# == 2 ]] || { echo 'Usage: ./sequence.sh start LOWER UPPER (inspected joint-space window in rad)' >&2; exit 2; }
    output="$directory/$(date +%Y%m%d_%H%M%S)_baseline7"
    exec "$repository/deploy/start_pace.sh" --execute --joint "$joint" --pose training --sequence baseline7 \
      --lower "$1" --upper "$2" --output "$output"
    ;;
  stop)
    [[ $# == 0 ]] || exit 2
    exec "$repository/deploy/stop_pace.sh"
    ;;
  *)
    echo 'Usage: ./sequence.sh check | start LOWER UPPER | stop'
    echo 'LB+START prepares the default pose. Release both, then START runs all seven groups.'
    echo 'B aborts all remaining groups and holds target. Each recording is saved separately.'
    echo 'Approx. 3m16s plus initial preparation; no automatic restart after completion/abort.'
    ;;
esac
