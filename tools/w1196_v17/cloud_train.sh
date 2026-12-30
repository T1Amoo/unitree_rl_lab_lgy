#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
repo=$(pwd)
source tools/w1196_v17/cloud_env.sh
parent="$repo/logs/rsl_rl/w1196_v14_marching/20261129_0808Z_from44500_directional_bias1/model_51000.pt"
fit="$repo/reports/w1196_v14_paired_fit_20261126"
extra=()
if [[ ${2:-} == millisecond ]]; then extra+=(--v17-millisecond); fi
if [[ ${2:-} == align_feet ]]; then
    parent="$repo/logs/rsl_rl/w1196_v17_marching/20261202_ms_ankle_from51000/model_54500.pt"
    extra+=(--v17-millisecond --v17-align-feet)
fi
if [[ ${2:-} == heading_gain ]]; then
    parent=${3:?aligned V17 parent checkpoint}
    extra+=(--v17-millisecond --v17-align-feet --v17-heading-gain "${4:?heading gain}")
fi
exec python -u tools/w1196_v8/train.py --v17 "${extra[@]}" --v14-resume --v14-marching --v14-heading-command \
    --v14-j6-only-zero-bias --v14-delay-profile per_joint --v14-walking-reward-profile directional_clearance_lateral025_ramp3to2 \
    --parameters "$fit/pace_parameters.json" --validation "$fit/pace_replay_validation.json" --selection "$fit/pace_selection.json" \
    --flat-only --num_envs 4096 --seed 42 --max_iterations 200001 --headless --device cuda:0 --checkpoint "$parent" --output "${1:?run path}" \
    --kit_args="--portable-root $V17_ROOT/kit --ext-folder $V17_ROOT/install/kit-exts"
