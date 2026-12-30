#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y
fit_dir="$repo_root/reports/w1196_v14_paired_fit_20261126"
run_type=scratch
experiment=w1196_v14_flat_walk
default_envs=2048
default_mode=(--v14-scratch)
for arg in "$@"; do
    case "$arg" in
        --v14-marching) experiment=w1196_v14_marching; default_envs=4096 ;;
        --v14-resume) run_type=resume; default_mode=() ;;
        --v14-scratch) default_mode=() ;;
    esac
done
run_dir="$repo_root/logs/rsl_rl/${experiment}/$(date +%F_%H-%M-%S)_${run_type}_paired"
exec "${BIPED_PYTHON:-python3}" -u tools/w1196_v8/train.py \
    --parameters "$fit_dir/pace_parameters.json" --validation "$fit_dir/pace_replay_validation.json" \
    --selection "$fit_dir/pace_selection.json" "${default_mode[@]}" --flat-only --num_envs "$default_envs" \
    --seed 42 --max_iterations 200001 --output "$run_dir" --headless "$@"
