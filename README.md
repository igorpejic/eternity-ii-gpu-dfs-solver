Note: this project was generated with heavy LLM usage to explore their limits.

# Eternity II hybrid searcher with GPU

## What found the included 464

The board in `result/board_464_1784481819_t57.txt` was found on 2026-07-19 by
the PGO-built **CPU Blackwood lane** (`src/cpu_solver.cpp`), running alongside
the CUDA campaign on the RTX 5090 host. The CUDA solver did not claim this
particular board. It is included because it was an important complementary
lane: GPU DFS generates deep prefixes at high throughput and host exact/adaptive
tails try to close the promising prefixes.

## Build and verify

Requirements are CMake 3.24+, a C++17 compiler, and pthreads. CUDA is optional;
CMake builds `e2_gpu_solver` when `nvcc` is available.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

To verify only the included result using the host verifier:

```bash
./build/e2_verify_board \
  data/256pieces.txt data/hints.txt \
  result/board_464_1784481819_t57.txt 464
sha256sum -c result/SHA256SUMS
```

The verifier recomputes uniqueness, rotations, the entire frame, all clues, and
all 480 internal seams from the raw piece geometry. It does not trust the score
or break metadata emitted by either search engine.

## Reproduce the finder configuration

The production CPU lane used Clang 16 profile-guided optimization. A portable
equivalent training/build script is provided:

```bash
E2_CLANGXX=clang++-16 E2_LLVM_PROFDATA=llvm-profdata-16 \
  ./scripts/build_cpu_pgo.sh

E2_CPU_SOLVER_BIN="$PWD/build-pgo/e2_cpu_solver_pgo" \
E2_CPU_THREADS=192 ./scripts/run_cpu_465.sh
```

The standard CMake binary can be used instead:

```bash
E2_CPU_THREADS="$(nproc)" ./scripts/run_cpu_465.sh
```

The launch script preserves the finder campaign's seed and search settings:
17 scheduled generator breaks, saves at 464+, a separate 465 target for exact
tails, adaptive MRV rewinds, double-break placements, and the production prune
threshold. Search is unbounded (`--seconds 0`); stop it with `SIGINT` or
`SIGTERM`. Results and `bw.log` go to `campaign_cpu_465/` by default.

## Run the CUDA companion

On a CUDA host:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build -j
E2_GPU_TAIL_THREADS=64 ./scripts/run_gpu_465.sh
```

Useful environment controls include `E2_GPU_NODE_CAP`, `E2_GPU_PREFIX_DEPTH`,
`E2_GPU_FIRST_HEADROOM`, `E2_GPU_ALLOW_RING_BREAKS=1`, and
`E2_GPU_ALLOW_CLUE_BREAKS=1`. Results go to `campaign_gpu_465/`.

The CUDA design assigns one independent restart DFS to each GPU thread. Compact
candidate buckets and lookup tables are built and validated on the host, then
uploaded once. The kernel periodically emits promising depth-248+ prefixes into
a bounded queue. CPU tail workers prioritize break headroom, deduplicate without
discarding useful shallow closes, and use exact/adaptive MRV completion. Any
saved board is rechecked by the independent host verifier.

## Layout

```text
src/cpu_solver.cpp       CPU Blackwood-derived finder (found the 464)
src/gpu_solver.cu        CUDA restart DFS and host campaign coordinator
src/core.{hpp,cpp}       puzzle tables, packing, independent verifier
src/hybrid_tail.{hpp,cpp} exact/adaptive CPU tail implementation
src/tail_bench.cpp       focused tail benchmark/fixture runner
src/verify_board.cpp     standalone saved-board verifier
tests/                   host table, widening, scoring, and tail tests
data/                    exact puzzle and clue inputs used by the campaign
scripts/                 PGO build and CPU/GPU production launchers
result/                  the unique verified 464 and provenance metadata
```

## License and provenance

`src/cpu_solver.cpp` is derived from Joshua Blackwood's public Eternity II
solver and retains the attribution in its source header; this campaign added
five-clue enforcement, restart orchestration, configurable breaks, independent
verification, and exact/adaptive tails. The CUDA path is the GPU-oriented
implementation developed in this repository.

The source code and scripts in this handoff are licensed under the **GNU General
Public License version 3 only** (`GPL-3.0-only`). See `LICENSE` for the complete
terms and `NOTICE` for upstream attribution, the modification notice, and the
scope of the license grant.

GPL-3.0-only is required because the CPU finder is a modified port of the
GPL-3.0 upstream solver. A permissive whole-project license such as MIT, BSD, or
Apache-2.0 cannot replace that license without separate relicensing permission
from the upstream copyright holder.
