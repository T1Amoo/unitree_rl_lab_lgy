#!/usr/bin/env bash
set -euo pipefail
directory=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
joint=$(basename -- "$directory")
case "$joint" in L4|L6|R4|R6) ;; *) echo 'Use inside L4/L6/R4/R6 directory.' >&2; exit 2;; esac
repository=$(cd -- "$directory/../../unitree_rl_lab_biped" && pwd)
mode=${1:-help}
if (( $# )); then shift; fi
case "$mode" in
  check)
    [[ $# == 0 ]] || exit 2
    exec "$repository/deploy/start_pace.sh" --check-only --joint "$joint" --pose training --sequence highspeed_retest
    ;;
  start)
    [[ $# == 2 ]] || { echo 'Usage: ./highspeed.sh start LOWER UPPER (inspected joint-space window)' >&2; exit 2; }
    output="$directory/$(date +%Y%m%d_%H%M%S)_highspeed_retest"
    exec "$repository/deploy/start_pace.sh" --execute --joint "$joint" --pose training --sequence highspeed_retest \
      --lower "$1" --upper "$2" --output "$output"
    ;;
  stop) [[ $# == 0 ]] || exit 2; exec "$repository/deploy/stop_pace.sh" ;;
  *) echo 'Usage: ./highspeed.sh check | start LOWER UPPER | stop'
     echo 'LB+START prepares the mirrored fixture pose; START starts this joint; B aborts and holds.' ;;
esac
