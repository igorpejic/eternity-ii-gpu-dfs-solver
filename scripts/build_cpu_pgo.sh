#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd "${script_dir}/.." && pwd)"
build_dir="${E2_PGO_BUILD_DIR:-${project_dir}/build-pgo}"
clangxx="${E2_CLANGXX:-clang++}"
profdata="${E2_LLVM_PROFDATA:-llvm-profdata}"
train_threads="${E2_PGO_THREADS:-$(getconf _NPROCESSORS_ONLN)}"
profile_dir="$(mktemp -d "${TMPDIR:-/tmp}/e2-pgo.XXXXXX")"

mkdir -p "${build_dir}/train-clued" "${build_dir}/train-center"
trap 'printf "PGO profiles retained at %s\n" "${profile_dir}"' EXIT

common_flags=(-O3 -march=native -std=c++17 -pthread)
instrumented="${build_dir}/e2_cpu_solver_instrumented"
merged_profile="${build_dir}/e2_cpu_solver.profdata"
output="${build_dir}/e2_cpu_solver_pgo"

"${clangxx}" "${common_flags[@]}" \
    -fprofile-instr-generate="${profile_dir}/cpu-%p.profraw" \
    "${project_dir}/src/cpu_solver.cpp" -o "${instrumented}"

"${instrumented}" "${project_dir}/data/256pieces.txt" \
    "${project_dir}/data/hints.txt" \
    --threads "${train_threads}" --seconds 20 --seed 509136 \
    --node-cap 2000000000 --min-save 481 \
    --save-dir "${build_dir}/train-clued" --prune 150000000:205 \
    --heur-scale 0.97 --double-breaks --tail-mrv 248:1000000 \
    --tail-target-score 465 --tail-adaptive \
    --breaks "192,197,201,206,211,216,221,225,229,233,237,239,241,244,246,250,254"

"${instrumented}" "${project_dir}/data/256pieces.txt" \
    "${project_dir}/data/hints_center.txt" \
    --threads "${train_threads}" --seconds 10 --seed 509137 \
    --node-cap 2000000000 --min-save 481 \
    --save-dir "${build_dir}/train-center"

"${profdata}" merge -output="${merged_profile}" "${profile_dir}"/*.profraw
"${clangxx}" "${common_flags[@]}" \
    -fprofile-instr-use="${merged_profile}" \
    "${project_dir}/src/cpu_solver.cpp" -o "${output}"

printf 'PGO solver: %s\n' "${output}"
