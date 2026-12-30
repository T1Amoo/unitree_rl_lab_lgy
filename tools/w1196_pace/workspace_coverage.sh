#!/usr/bin/env bash
set -euo pipefail
directory=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
joint=$(basename -- "$directory")
case "$joint" in [LR][1-6]) ;; *) echo 'Use inside a joint directory L1..L6/R1..R6.' >&2; exit 2;; esac
repository=$(cd -- "$directory/../../unitree_rl_lab_biped" && pwd)
mode=${1:-help}
if (( $# )); then shift; fi
case "$mode" in
  check)
    [[ $# == 0 ]] || exit 2
    exec "$repository/deploy/start_pace.sh" --check-only --joint "$joint" --pose training --sequence coverage_v8
    ;;
  start)
    [[ $# == 2 ]] || { echo 'Usage: ./coverage_v8.sh start LOWER UPPER (inspected joint-space window)' >&2; exit 2; }
    output="$directory/$(date +%Y%m%d_%H%M%S)_coverage_v8"
    exec "$repository/deploy/start_pace.sh" --execute --joint "$joint" --pose training --sequence coverage_v8 \
      --lower "$1" --upper "$2" --output "$output"
    ;;
  stop) [[ $# == 0 ]] || exit 2; exec "$repository/deploy/stop_pace.sh" ;;
  resume)
    [[ $# == 3 ]] || { echo 'Usage: ./coverage_v8.sh resume SOURCE LOWER UPPER' >&2; exit 2; }
    output="$directory/$(date +%Y%m%d_%H%M%S)_coverage_v8_resume"
    exec "$repository/deploy/start_pace.sh" --execute --joint "$joint" --pose training --sequence coverage_v8 \
      --resume-source "$1" --lower "$2" --upper "$3" --output "$output"
    ;;
  *) echo 'Usage: ./coverage_v8.sh check | start LOWER UPPER | resume SOURCE LOWER UPPER | stop'
     echo 'LB+START: 4-second return. START: all seven groups for this joint. B: abort and hold.' ;;
esac
