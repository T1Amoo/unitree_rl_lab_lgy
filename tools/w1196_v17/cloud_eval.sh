#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
repo=$(pwd)
source tools/w1196_v17/cloud_env.sh
run=${1:?run directory}
report=${2:?report directory}
parent="$repo/logs/rsl_rl/w1196_v14_marching/20261129_0808Z_from44500_directional_bias1/model_51000.pt"
after=51000
reference="$repo/reports/w1196_v14_heading_from51000_20261201/reference_51000.json"
if [[ ${4:-} == align_feet ]]; then
    after=54500
    parent="$repo/logs/rsl_rl/w1196_v17_marching/20261202_ms_ankle_from51000/model_54500.pt"
    reference="$repo/reports/w1196_v17_ms_ankle_from51000/supervision/evaluations/model_54500.json"
fi
reference_args=(--reference-report "$reference")
if [[ ${4:-} == heading_gain ]]; then
    parent=${5:?aligned V17 parent checkpoint}
    label=$(basename "$parent" .pt)
    after=${label#model_}
    reference_args=()
fi
mkdir -p "$report/pairs"
if [[ "${3:-}" == pairs || "${3:-}" == ankle_ms || ${3:-} == alignment ]]; then
    kind=$3
    evaluator=tools/w1196_v17/evaluate_pairs.py
    if [[ $kind == alignment ]]; then evaluator=tools/w1196_v17/evaluate_foot_alignment.py; fi
    flags=()
    if [[ $kind == ankle_ms ]]; then flags+=(--millisecond); fi
    mkdir -p "$report/$kind"
    if [[ ! -s "$report/$kind/model_${after}.json" ]]; then
        nice -n 12 python "$evaluator" "$parent" "$report/$kind/model_${after}.json" "${flags[@]}"
    fi
    for ((n=(after/500+1)*500; n<=200000; n+=500)); do
        while [[ ! -s "$run/model_$n.pt" ]]; do sleep 20; done
        if [[ ! -s "$report/$kind/model_$n.json" ]]; then
            sleep 2
            nice -n 12 python "$evaluator" "$run/model_$n.pt" "$report/$kind/model_$n.json" "${flags[@]}"
        fi
    done
else
    exec nice -n 12 python tools/w1196_v14/supervise_continuation.py --run "$run" --output "$report/supervision" \
        --reference "$parent" "${reference_args[@]}" \
        --after "$after" --every 500 --lateral-gap3-diagnostics-at-025 --reference-sha256 "$(sha256sum "$parent" | cut -d' ' -f1)"
fi
