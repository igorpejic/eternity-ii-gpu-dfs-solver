// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "core.hpp"

#include <array>
#include <atomic>
#include <cstdint>

namespace e2gpu {

// A snapshot emitted by the CUDA prefix generator. Placements [0, depth) are
// fixed; later entries may be invalid. The host tail farm may solve that suffix
// directly or rewind to a shallower fixedDepth for an adaptive exact pass.
struct TailTask {
    std::array<uint32_t, kCells> placements{};
    int depth = 0;
    int worker = -1;
    uint64_t attempt = 0;
    // Filled by the host queue from the packed placement metadata. Keeping
    // both values lets scheduling account for the direct suffix and for the
    // wider adaptive rewind independently.
    int sourceBreaks = -1;
    int adaptiveDepth = 0;
    int adaptiveBreaks = -1;
    uint64_t adaptiveNodeCap = 0;
};

struct TailResult {
    std::array<uint32_t, kCells> placements{};
    int score = -1;
    uint64_t nodes = 0;
    bool capped = false;
};

// Solve all cells [fixedDepth, 256) with official-score mismatch accounting
// and a most-constrained-cell order. Unlike the hot Blackwood tables, this
// exact finisher permits a mismatch involving a ring colour when the global
// target budget still allows it.
TailResult solveTailMrv(const Problem& problem, const TailTask& task,
                        int fixedDepth, uint64_t nodeCap, bool trueMrv = false,
                        int targetScore = -1,
                        const std::atomic<bool>* stop = nullptr);

} // namespace e2gpu
