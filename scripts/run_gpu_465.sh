#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd "${script_dir}/.." && pwd)"
solver_bin="${E2_GPU_SOLVER_BIN:-${project_dir}/build/e2_gpu_solver}"
campaign_dir="${E2_GPU_CAMPAIGN_DIR:-${project_dir}/campaign_gpu_465}"
campaign_seed="${E2_GPU_SEED:-465001}"
tail_threads="${E2_GPU_TAIL_THREADS:-64}"
prefix_depth="${E2_GPU_PREFIX_DEPTH:-248}"
first_headroom="${E2_GPU_FIRST_HEADROOM:-2}"
ring_args=()

if [[ "${E2_GPU_ALLOW_RING_BREAKS:-0}" == 1 ]]; then
    ring_args+=(--allow-ring-breaks)
fi
if [[ "${E2_GPU_ALLOW_CLUE_BREAKS:-0}" == 1 ]]; then
    ring_args+=(--allow-clue-breaks)
fi

mkdir -p "${campaign_dir}"

exec "${solver_bin}" \
    "${project_dir}/data/256pieces.txt" \
    "${project_dir}/data/hints.txt" \
    --seconds 0 \
    --seed "${campaign_seed}" \
    --launch-steps 100000 \
    --node-cap "${E2_GPU_NODE_CAP:-10000000}" \
    --prune "${E2_GPU_PRUNE:-150000000:205}" \
    --double-breaks \
    "${ring_args[@]}" \
    --breaks "${E2_GPU_BREAKS:-192,197,201,206,211,216,221,225,229,233,237,239,241,244,246,250,254}" \
    --heur-scale 0.97 \
    --min-save 464 \
    --stop-score 465 \
    --cpu-tail-threads "${tail_threads}" \
    --prefix-depth "${prefix_depth}" \
    --prefix-capacity 4096 \
    --tail-queue 4096 \
    --tail-min-depth "${prefix_depth}" \
    --tail-first-headroom "${first_headroom}" \
    --tail-early-headroom 2 \
    --tail-target-score 465 \
    --tail-nodes 1000000 \
    --tail-early-nodes 100000000 \
    --tail-adaptive \
    --save-dir "${campaign_dir}"
