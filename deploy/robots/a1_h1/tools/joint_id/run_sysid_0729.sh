#!/usr/bin/env bash
set -euo pipefail

# A1 right-arm motor system-ID driver for the 2026-07-29 forehand/backhand
# default-pose campaign. Launches a1_tt_fsm_supervisor in TEST mode (holding the
# selected default pose, sweeping ONE joint) plus the q_des recorder. One
# invocation = one recording = one operator L2/Test press.
#
# Usage:
#   POSE=forehand JOINT=1 TEST=chirp bash run_sysid_0729.sh
#   POSE=forehand JOINT=1 TEST=step  bash run_sysid_0729.sh
#   POSE=backhand JOINT=3 TEST=chirp bash run_sysid_0729.sh
#
# Data lands in  系统辨识/0729/{forehand,backhand}/j{JOINT}/ .

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
A1_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"                    # .../deploy/robots/a1_h1
LGY_ROOT="$(cd "$A1_ROOT/../../../.." && pwd)"                # repo container (has 系统辨识/)

ROS_SETUP="${ROS_SETUP:-/opt/ros/humble/setup.bash}"
BRIDGE_SETUP="${BRIDGE_SETUP:-$A1_ROOT/install/setup.bash}"
FSM_BIN="${FSM_BIN:-$A1_ROOT/install/sim2real_bridge_cpp/lib/sim2real_bridge_cpp/a1_tt_fsm_supervisor}"

POSE="${POSE:?set POSE=forehand or POSE=backhand}"
JOINT="${JOINT:?set JOINT=1..7}"
TEST="${TEST:-chirp}"                                        # chirp | step

# ---- default hold poses (right arm r1..r7) ---------------------------------
# forehand = a1_tt_v10 training default pose.
FOREHAND_Q="-0.505 -1.13 1.13 1.02 -0.7 0.0 -1.3"
# backhand default pose (right arm r1..r7), provided 2026-07-29.
BACKHAND_Q="${BACKHAND_Q:-1.769 -0.762 -1.863 1.445 0.206 -0.827 1.043}"

case "$POSE" in
  forehand) DEFAULT_Q="${DEFAULT_Q:-$FOREHAND_Q}";;
  backhand)
    DEFAULT_Q="${DEFAULT_Q:-$BACKHAND_Q}"
    if [[ -z "$DEFAULT_Q" ]]; then
      echo "ERROR: backhand default pose unknown. Pass DEFAULT_Q=\"r1 .. r7\"." >&2
      exit 2
    fi;;
  *) echo "ERROR: POSE must be forehand or backhand" >&2; exit 2;;
esac

# ---- control / sampling ----------------------------------------------------
CONTROL_HZ="${CONTROL_HZ:-100.0}"    # command publish rate (ROS2 double), matched to 100 Hz motor loop
RATE_HZ="${RATE_HZ:-100}"            # recorder logging rate
WAIT_TIMEOUT_S="${WAIT_TIMEOUT_S:-600}"   # how long the recorder waits for the operator to press R2/Test
WARMUP_S="${WARMUP_S:-2.0}"
POST_HOLD_S="${POST_HOLD_S:-1.0}"

# ---- per-test signal presets ----------------------------------------------
if [[ "$TEST" == "chirp" ]]; then
  SIGNAL_TYPE="chirp"
  CHIRP_START_HZ="${CHIRP_START_HZ:-0.1}"
  # proximal r1-r4 to 5 Hz, wrist r5-r7 to 6 Hz (gentle: resonance ~5Hz covered, delay from step)
  if (( JOINT >= 5 )); then CHIRP_END_HZ="${CHIRP_END_HZ:-6.0}"; else CHIRP_END_HZ="${CHIRP_END_HZ:-5.0}"; fi
  FREQ_HZ="${FREQ_HZ:-0.1}"
  AMPLITUDE_RAD="${AMPLITUDE_RAD:-0.06}"
  DURATION_S="${DURATION_S:-50.0}"
  RAMP_S="${RAMP_S:-0.5}"
elif [[ "$TEST" == "step" ]]; then
  SIGNAL_TYPE="step"                 # square wave: sharp edges expose the transport delay
  FREQ_HZ="${FREQ_HZ:-0.4}"          # 2.5 s period -> 1.25 s hold each side
  CHIRP_START_HZ="0.1"; CHIRP_END_HZ="0.1"
  AMPLITUDE_RAD="${AMPLITUDE_RAD:-0.08}"   # gentle: sharp edge keeps delay measurable, halves peak velocity
  DURATION_S="${DURATION_S:-20.0}"   # ~8 steps
  RAMP_S="${RAMP_S:-0.0}"            # keep first edge sharp
else
  echo "ERROR: TEST must be chirp or step" >&2; exit 2
fi

REAL_KP="${REAL_KP:-300 300 300 120 120 120 60}"
REAL_KD="${REAL_KD:-3.5 3.5 3.5 1.0 1.0 1.0 0.5}"
: "${ROUTE_IP:?Set ROUTE_IP to the wired robot address}"
ROUTE_DEV="${ROUTE_DEV:-enp8s0}"

RUN_ID="$(date +%Y%m%d_%H%M%S)"
CASE_DIR="$LGY_ROOT/系统辨识/0729/${POSE}/j${JOINT}"
mkdir -p "$CASE_DIR/real" "$CASE_DIR/logs"
LABEL="j${JOINT}_${POSE}_${TEST}_$( [[ $TEST == chirp ]] && echo "${CHIRP_START_HZ}-${CHIRP_END_HZ}hz" || echo "${FREQ_HZ}hz" )_amp${AMPLITUDE_RAD}_${RUN_ID}"
RECORDER_CSV="$CASE_DIR/real/${LABEL}.csv"
FSM_LOG="$CASE_DIR/logs/fsm_${LABEL}.log"
RECORDER_LOG="$CASE_DIR/logs/record_${LABEL}.log"

for f in "$ROS_SETUP" "$BRIDGE_SETUP"; do
  [[ -f "$f" ]] || { echo "ERROR: missing $f" >&2; exit 2; }
done
[[ -x "$FSM_BIN" ]] || { echo "ERROR: missing FSM binary $FSM_BIN (build first)" >&2; exit 2; }
if [[ -n "$ROUTE_IP" ]]; then
  route="$(ip route get "$ROUTE_IP" || true)"
  [[ "$route" == *" dev ${ROUTE_DEV} "* ]] || { echo "ERROR: route to $ROUTE_IP not on $ROUTE_DEV: $route" >&2; exit 2; }
fi

# ---- CycloneDDS unicast setup (matches MANUAL section 11.1) ----------------
# Deploy uses rmw_cyclonedds with a per-interface XML (local iface addr + robot
# peer). Without this, ROS defaults to FastDDS and never discovers the robot.
LOCAL_IP="${LOCAL_IP:-$(ip -4 -o addr show "$ROUTE_DEV" | awk '{print $4}' | cut -d/ -f1 | head -1)}"
DDS_XML="${DDS_XML:-/tmp/cyclonedds_a1sysid.xml}"
cat > "$DDS_XML" <<XML
<?xml version="1.0" encoding="UTF-8"?>
<CycloneDDS>
  <Domain>
    <General>
      <NetworkInterfaceAddress>${LOCAL_IP}</NetworkInterfaceAddress>
    </General>
    <Discovery>
      <Peers>
        <Peer address="${ROUTE_IP}"/>
      </Peers>
      <ParticipantIndex>auto</ParticipantIndex>
    </Discovery>
  </Domain>
</CycloneDDS>
XML

# Purge conda (pollutes PATH/PYTHONPATH -> rmw/rclpy crash) and pin CycloneDDS
# in THIS shell; the bash -c children below inherit the cleaned, exported env.
export PATH="$(echo "$PATH" | tr ':' '\n' | grep -vE 'anaconda3|miniconda|/conda' | paste -sd:)"
unset PYTHONPATH PYTHONHOME
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file://${DDS_XML}"

setsid bash -c "source '$ROS_SETUP' && source '$BRIDGE_SETUP' && exec '$FSM_BIN' --ros-args \
  -p fixstand_use_movej:=true \
  -p start_policy_bridge:=false \
  -p control_hz:=${CONTROL_HZ} \
  -p default_q:=[$(echo "$DEFAULT_Q" | tr ' ' ',')] \
  -p test_enabled:=true \
  -p test_joint_index:=${JOINT} \
  -p test_signal_type:=${SIGNAL_TYPE} \
  -p test_chirp_start_hz:=${CHIRP_START_HZ} \
  -p test_chirp_end_hz:=${CHIRP_END_HZ} \
  -p test_freq_hz:=${FREQ_HZ} \
  -p test_amplitude_rad:=${AMPLITUDE_RAD} \
  -p test_duration_s:=${DURATION_S} \
  -p test_warmup_s:=${WARMUP_S} \
  -p test_post_hold_s:=${POST_HOLD_S} \
  -p test_ramp_s:=${RAMP_S}" \
  > "$FSM_LOG" 2>&1 < /dev/null &
FSM_PID=$!
echo "$FSM_PID" > "$CASE_DIR/logs/fsm_${LABEL}.pid"

setsid bash -c "source '$ROS_SETUP' && cd '$SCRIPT_DIR' && exec python3 record_fsm_test.py \
  --joint '${JOINT}' \
  --signal-type '${SIGNAL_TYPE}' \
  --freq '${FREQ_HZ}' \
  --chirp-start-hz '${CHIRP_START_HZ}' \
  --chirp-end-hz '${CHIRP_END_HZ}' \
  --amplitude '${AMPLITUDE_RAD}' \
  --duration-s '${DURATION_S}' \
  --warmup-s '${WARMUP_S}' \
  --post-hold-s '${POST_HOLD_S}' \
  --ramp-s '${RAMP_S}' \
  --rate-hz '${RATE_HZ}' \
  --output '$RECORDER_CSV' \
  --run-id '${RUN_ID}' \
  --param-tag '${POSE}_${TEST}' \
  --real-kp '${REAL_KP}' \
  --real-kd '${REAL_KD}' \
  --wait-timeout-s '${WAIT_TIMEOUT_S}' \
  --check-route-ip '${ROUTE_IP}' \
  --expected-route-dev '${ROUTE_DEV}' \
  --spin-drain 16" \
  > "$RECORDER_LOG" 2>&1 < /dev/null &
RECORDER_PID=$!
echo "$RECORDER_PID" > "$CASE_DIR/logs/record_${LABEL}.pid"

cat <<EOF
Started A1 sysid  |  POSE=$POSE  JOINT=J$JOINT  TEST=$TEST
  hold pose:    [$DEFAULT_Q]
  signal:       $SIGNAL_TYPE  $( [[ $TEST == chirp ]] && echo "${CHIRP_START_HZ}->${CHIRP_END_HZ} Hz" || echo "square ${FREQ_HZ} Hz" )  amp=${AMPLITUDE_RAD} rad  dur=${DURATION_S}s
  control/log:  ${CONTROL_HZ} Hz / ${RATE_HZ} Hz
  csv:          $RECORDER_CSV
  FSM PID:      $FSM_PID   recorder PID: $RECORDER_PID

Operator: 1) FixStand -> wait READY   2) press R2/Test   3) damping when done.
EOF
