#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd "${script_dir}/.." && pwd)"
solver_bin="${E2_CPU_SOLVER_BIN:-${project_dir}/build/e2_cpu_solver}"
cpu_threads="${E2_CPU_THREADS:-$(getconf _NPROCESSORS_ONLN)}"
campaign_seed="${E2_CPU_SEED:-509136}"
campaign_dir="${E2_CPU_CAMPAIGN_DIR:-${project_dir}/campaign_cpu_465}"

mkdir -p "${campaign_dir}"

exec "${solver_bin}" \
    "${project_dir}/data/256pieces.txt" \
    "${project_dir}/data/hints.txt" \
    --threads "${cpu_threads}" \
    --seconds 0 \
    --seed "${campaign_seed}" \
    --node-cap 2000000000 \
    --min-save 464 \
    --save-dir "${campaign_dir}" \
    --prune 150000000:205 \
    --heur-scale 0.97 \
    --double-breaks \
    --tail-mrv 248:1000000 \
    --tail-target-score 465 \
    --tail-adaptive \
    --breaks "192,197,201,206,211,216,221,225,229,233,237,239,241,244,246,250,254"
