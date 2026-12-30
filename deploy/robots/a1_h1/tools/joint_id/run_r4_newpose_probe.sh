#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
A1_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
UNITREE_REPO="$(cd "$A1_ROOT/../../.." && pwd)"
WORKSPACE_ROOT="$(cd "$UNITREE_REPO/.." && pwd)"

: "${ROBOT_IP:?Set ROBOT_IP to the wired robot address}"
ROBOT_ROUTE_DEV="${ROBOT_ROUTE_DEV:-enp8s0}"
: "${ROBOT_ROUTE_SRC:?Set ROBOT_ROUTE_SRC to the local wired address}"
CYCLONEDDS_CONFIG="/tmp/cyclonedds_a1_backhand.xml"
ACTIVE_ENV="/tmp/a1_r4_newpose_probe_active.env"

DEFAULT_Q="1.369 -0.651 1.656 -1.767 0.145 0.684 -2.153"
REAL_KP="300 300 300 120 120 120 60"
REAL_KD="3.5 3.5 3.5 1 1 1 0.5"

JOINT_INDEX=4

configure_profile() {
  PROFILE="$1"
  case "$PROFILE" in
    probe)
      PROFILE_TAG="a002_f0p2_2p0"
      CHIRP_START_HZ=0.2
      CHIRP_END_HZ=2.0
      AMPLITUDE_RAD=0.02
      DURATION_S=16.0
      ;;
    mid)
      PROFILE_TAG="a005_f0p2_3p0"
      CHIRP_START_HZ=0.2
      CHIRP_END_HZ=3.0
      AMPLITUDE_RAD=0.05
      DURATION_S=20.0
      ;;
    *)
      echo "Unknown r4 profile '$PROFILE'; expected probe or mid." >&2
      exit 2
      ;;
  esac
  WARMUP_S=2.0
  POST_HOLD_S=2.0
  RAMP_S=1.0
}

FSM_BIN="$A1_ROOT/install/sim2real_bridge_cpp/lib/sim2real_bridge_cpp/a1_tt_fsm_supervisor"
RECORDER="$SCRIPT_DIR/record_fsm_test.py"

load_ros() {
  # ROS-generated setup files legitimately probe optional variables, so nounset
  # must be suspended only while sourcing them.
  set +u
  # shellcheck disable=SC1091
  source /opt/ros/humble/setup.bash
  # shellcheck disable=SC1091
  source "$A1_ROOT/install/setup.bash"
  set -u
  export ROS_DOMAIN_ID=0
  export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
  export CYCLONEDDS_URI="file://$CYCLONEDDS_CONFIG"
}

read_active_env() {
  if [[ ! -f "$ACTIVE_ENV" ]]; then
    echo "No active r4 probe metadata at $ACTIVE_ENV"
    return 1
  fi
  # This file is generated below with shell-escaped values only.
  # shellcheck disable=SC1090
  source "$ACTIVE_ENV"
}

status_run() {
  read_active_env
  printf 'RUN_ID=%s\nFSM_PID=%s\nRECORDER_PID=%s\nCSV=%s\nFSM_LOG=%s\nRECORDER_LOG=%s\n' \
    "$RUN_ID" "$FSM_PID" "$RECORDER_PID" "$CSV_PATH" "$FSM_LOG" "$RECORDER_LOG"
  kill -0 "$FSM_PID" 2>/dev/null && echo "FSM=RUNNING" || echo "FSM=STOPPED"
  kill -0 "$RECORDER_PID" 2>/dev/null && echo "RECORDER=RUNNING" || echo "RECORDER=STOPPED"
}

stop_run() {
  read_active_env
  for pid in "$RECORDER_PID" "$FSM_PID"; do
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid"
    fi
  done
  echo "Sent SIGTERM only to recorded r4 probe PIDs: $RECORDER_PID $FSM_PID"
}

preflight() {
  [[ -x "$FSM_BIN" ]] || { echo "Missing FSM binary: $FSM_BIN" >&2; exit 1; }
  [[ -f "$RECORDER" ]] || { echo "Missing recorder: $RECORDER" >&2; exit 1; }
  [[ -f "$CYCLONEDDS_CONFIG" ]] || { echo "Missing DDS config: $CYCLONEDDS_CONFIG" >&2; exit 1; }

  local route
  route="$(ip route get "$ROBOT_IP")"
  [[ " $route " == *" dev $ROBOT_ROUTE_DEV "* ]] || {
    echo "Unsafe route to $ROBOT_IP: $route" >&2
    exit 1
  }
  [[ " $route " == *" src $ROBOT_ROUTE_SRC "* ]] || {
    echo "Unexpected wired source for $ROBOT_IP: $route" >&2
    exit 1
  }

  if pgrep -f '/sim2real_bridge_cpp/a1_tt_fsm_supervisor' >/dev/null; then
    echo "Another a1_tt_fsm_supervisor is already running; stop it safely first." >&2
    exit 1
  fi
  if pgrep -f 'record_fsm_test.py' >/dev/null; then
    echo "Another record_fsm_test.py is already running; stop it safely first." >&2
    exit 1
  fi

  load_ros
  local joint_probe
  joint_probe="$(mktemp)"
  if ! timeout 8 ros2 topic echo /right_joint_states --once >"$joint_probe" 2>&1; then
    cat "$joint_probe" >&2
    rm -f "$joint_probe"
    echo "No fresh /right_joint_states; refusing to arm the experiment." >&2
    exit 1
  fi
  rm -f "$joint_probe"
}

start_run() {
  preflight

  local date_tag run_tag run_root real_dir log_dir
  date_tag="$(date +%Y%m%d)"
  run_tag="$(date +%Y%m%d_%H%M%S)"
  run_root="$WORKSPACE_ROOT/系统辨识/joint4/$date_tag/kp120_kd1/r4_newpose_$PROFILE"
  real_dir="$run_root/real"
  log_dir="$run_root/logs"
  mkdir -p "$real_dir" "$log_dir"

  RUN_ID="r4_newpose_${PROFILE}_${run_tag}"
  CSV_PATH="$real_dir/r4_newpose_${PROFILE_TAG}_${run_tag}.csv"
  FSM_LOG="$log_dir/fsm_${RUN_ID}.log"
  RECORDER_LOG="$log_dir/recorder_${RUN_ID}.log"

  setsid "$FSM_BIN" --ros-args \
    -r __node:=a1_tt_r4_newpose_joint_id_fsm \
    -p fixstand_use_movej:=true \
    -p test_enabled:=true \
    -p require_ready_for_test:=true \
    -p test_joint_index:=$JOINT_INDEX \
    -p test_signal_type:=chirp \
    -p test_chirp_start_hz:=$CHIRP_START_HZ \
    -p test_chirp_end_hz:=$CHIRP_END_HZ \
    -p test_freq_hz:=$CHIRP_START_HZ \
    -p test_amplitude_rad:=$AMPLITUDE_RAD \
    -p test_duration_s:=$DURATION_S \
    -p test_warmup_s:=$WARMUP_S \
    -p test_post_hold_s:=$POST_HOLD_S \
    -p test_ramp_s:=$RAMP_S \
    -p default_q:="[$(tr ' ' ',' <<<"$DEFAULT_Q")]" \
    >"$FSM_LOG" 2>&1 < /dev/null &
  FSM_PID=$!

  sleep 2
  if ! kill -0 "$FSM_PID" 2>/dev/null; then
    tail -n 120 "$FSM_LOG" >&2
    echo "FSM failed during startup." >&2
    exit 1
  fi
  if ! grep -q 'test_enabled=true' "$FSM_LOG"; then
    tail -n 120 "$FSM_LOG" >&2
    kill "$FSM_PID" 2>/dev/null || true
    echo "FSM did not confirm TEST mode." >&2
    exit 1
  fi

  setsid /usr/bin/python3 "$RECORDER" \
    --joint "$JOINT_INDEX" \
    --signal-type chirp \
    --freq "$CHIRP_START_HZ" \
    --chirp-start-hz "$CHIRP_START_HZ" \
    --chirp-end-hz "$CHIRP_END_HZ" \
    --amplitude "$AMPLITUDE_RAD" \
    --duration-s "$DURATION_S" \
    --warmup-s "$WARMUP_S" \
    --post-hold-s "$POST_HOLD_S" \
    --ramp-s "$RAMP_S" \
    --rate-hz 50.0 \
    --output "$CSV_PATH" \
    --run-id "$RUN_ID" \
    --param-tag "kp120_kd1_newpose_$PROFILE" \
    --real-kp "$REAL_KP" \
    --real-kd "$REAL_KD" \
    --center-q "$DEFAULT_Q" \
    --wait-timeout-s 600 \
    --spin-drain 16 \
    --check-route-ip "$ROBOT_IP" \
    --expected-route-dev "$ROBOT_ROUTE_DEV" \
    >"$RECORDER_LOG" 2>&1 < /dev/null &
  RECORDER_PID=$!

  sleep 2
  if ! kill -0 "$RECORDER_PID" 2>/dev/null; then
    tail -n 120 "$RECORDER_LOG" >&2
    kill "$FSM_PID" 2>/dev/null || true
    echo "Recorder failed during startup." >&2
    exit 1
  fi
  if ! grep -q 'waiting for FSM TEST' "$RECORDER_LOG"; then
    tail -n 120 "$RECORDER_LOG" >&2
    kill "$RECORDER_PID" "$FSM_PID" 2>/dev/null || true
    echo "Recorder did not enter TEST wait state." >&2
    exit 1
  fi

  {
    printf 'RUN_ID=%q\n' "$RUN_ID"
    printf 'PROFILE=%q\n' "$PROFILE"
    printf 'CHIRP_START_HZ=%q\n' "$CHIRP_START_HZ"
    printf 'CHIRP_END_HZ=%q\n' "$CHIRP_END_HZ"
    printf 'AMPLITUDE_RAD=%q\n' "$AMPLITUDE_RAD"
    printf 'FSM_PID=%q\n' "$FSM_PID"
    printf 'RECORDER_PID=%q\n' "$RECORDER_PID"
    printf 'CSV_PATH=%q\n' "$CSV_PATH"
    printf 'FSM_LOG=%q\n' "$FSM_LOG"
    printf 'RECORDER_LOG=%q\n' "$RECORDER_LOG"
  } >"$ACTIVE_ENV"

  status_run
}

case "${1:-start}" in
  start) configure_profile "${2:-probe}"; start_run ;;
  status) status_run ;;
  stop) stop_run ;;
  *) echo "Usage: $0 start [probe|mid] | status | stop" >&2; exit 2 ;;
esac
