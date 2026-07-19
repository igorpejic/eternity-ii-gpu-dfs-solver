// SPDX-License-Identifier: GPL-3.0-only

#include "core.hpp"
#include "hybrid_tail.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <csignal>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int kThreadsPerBlock = 256;
constexpr int kWarpsPerBlock = kThreadsPerBlock / 32;
constexpr int kScalarThreadsPerBlock = 256;
constexpr unsigned kFullWarp = 0xffffffffu;

__constant__ uint16_t cSeqCell[e2gpu::kCells];
__constant__ uint16_t cFillIndex[e2gpu::kCells];
__constant__ uint16_t cCellTable[e2gpu::kCells];
__constant__ uint8_t cBreakBudget[e2gpu::kCells];
__constant__ uint8_t cHeuristicMin[e2gpu::kCells];

struct WarpState {
    unsigned long long attempt;
    unsigned long long attemptSteps;
    unsigned long long lastDepthStep;
    unsigned long long orderSeed;
    uint16_t depth;
    uint16_t maxDepth;
    uint8_t cumulativeBreaks;
    uint8_t cumulativeHsc;
    uint8_t initialized;
    uint8_t padding;
    unsigned long long topLo;
    unsigned long long rightLo;
    uint32_t topHi;
    uint32_t rightHi;
};

struct DeviceStats {
    unsigned long long searchSteps;
    unsigned long long candidateTests;
    unsigned long long placements;
    unsigned long long restarts;
    unsigned long long completions;
    unsigned long long funnel[6];
    unsigned int maxDepth;
};

struct DeviceResult {
    int lock;
    int bestScore;
    int boardScore;
    int winningWorker;
    unsigned long long attempt;
    unsigned long long version;
    uint32_t placements[e2gpu::kCells];
};

struct DevicePrefix {
    int depth;
    int worker;
    unsigned long long attempt;
    uint32_t placements[e2gpu::kCells];
};

struct DeviceStorage {
    uint32_t* candidates = nullptr;
    uint32_t* bucketOffsets = nullptr;
    uint16_t* bucketMasks = nullptr;
    uint32_t* placements = nullptr;
    uint16_t* cursors = nullptr;
    uint32_t* scalarMeta = nullptr;
    uint32_t* used = nullptr;
    WarpState* states = nullptr;
    DeviceStats* stats = nullptr;
    DeviceResult* result = nullptr;
    DevicePrefix* prefixes = nullptr;
    uint32_t* prefixCount = nullptr;
    uint32_t* prefixDropped = nullptr;
};

struct Config {
    std::string piecesPath;
    std::string hintsPath;
    std::string saveDir = "gpu_campaign";
    int device = 0;
    int seconds = 60;
    std::string engine = "thread";
    int searches = 0;
    int warps = 0;
    int blocksPerSm = 0;
    uint64_t seed = 1;
    uint64_t launchSteps = 100000;
    uint64_t nodeCap = 50000000000ULL;
    uint64_t pruneNodes = 0;
    int pruneDepth = 0;
    int minSave = -1;
    int stopScore = 0;
    int prefixDepth = 248;
    int prefixCapacity = 4096;
    int cpuTailThreads = 0;
    int cpuTailQueue = 4096;
    int tailMinDepth = 248;
    int tailFirstMinHeadroom = 0;
    int tailEarlyMinHeadroom = 0;
    int tailTargetScore = -1;
    uint64_t tailNodeCap = 1000000;
    uint64_t tailEarlyNodeCap = 100000000;
    bool tailAdaptive = false;
    bool prepareOnly = false;
    bool detailedStats = false;
    e2gpu::BuildOptions build;
};

volatile std::sig_atomic_t gStop = 0;

#define CUDA_CHECK(call) do {                                                   \
    cudaError_t cuda_status_ = (call);                                          \
    if (cuda_status_ != cudaSuccess)                                            \
        throw std::runtime_error(std::string(#call) + ": " +                   \
                                 cudaGetErrorString(cuda_status_));             \
} while (false)

__device__ __forceinline__ uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ uint32_t bucketRotation(uint64_t orderSeed, int depth,
                                                   int table, int key, int bucket,
                                                   uint32_t count) {
    const uint32_t salt = static_cast<uint32_t>(depth) * 0x9e3779b9u ^
                          static_cast<uint32_t>(table) * 0x85ebca6bu ^
                          static_cast<uint32_t>(key * 17 + bucket);
    uint32_t random = static_cast<uint32_t>(orderSeed) ^
                      static_cast<uint32_t>(orderSeed >> 32) ^ salt;
    random ^= random >> 16;
    random *= 0x7feb352du;
    random ^= random >> 15;
    return __umulhi(random, count);
}

__device__ __forceinline__ int pPiece(uint32_t p) { return static_cast<int>(p & 0xffu); }
__device__ __forceinline__ int pNorth(uint32_t p) { return static_cast<int>((p >> 10) & 31u); }
__device__ __forceinline__ int pEast(uint32_t p) { return static_cast<int>((p >> 15) & 31u); }
__device__ __forceinline__ int pBreaks(uint32_t p) { return static_cast<int>((p >> 20) & 3u); }
__device__ __forceinline__ int pHsc(uint32_t p) { return static_cast<int>((p >> 22) & 7u); }

__device__ __forceinline__ size_t offsetBase(int table, int key) {
    return (static_cast<size_t>(table) * e2gpu::kKeys + key) * e2gpu::kBucketOffsets;
}

__device__ __forceinline__ uint32_t candidateCount(const uint32_t* offsets,
                                                    int table, int key,
                                                    int allowedBreaks, int minHsc) {
    if (allowedBreaks < 0 || minHsc > 4) return 0;
    if (allowedBreaks > 2) allowedBreaks = 2;
    if (minHsc < 0) minHsc = 0;
    const size_t base = offsetBase(table, key);
    uint32_t total = 0;
#pragma unroll
    for (int bucket = 0; bucket < e2gpu::kBuckets; ++bucket) {
        const int breakCount = bucket / e2gpu::kHscValues;
        const int hsc = 4 - (bucket % e2gpu::kHscValues);
        if (breakCount <= allowedBreaks && hsc >= minHsc)
            total += __ldg(offsets + base + bucket + 1) -
                     __ldg(offsets + base + bucket);
    }
    return total;
}

__device__ __forceinline__ uint32_t candidateAt(const uint32_t* candidates,
                                                const uint32_t* offsets,
                                                int table, int key,
                                                int allowedBreaks, int minHsc,
                                                uint32_t ordinal, uint64_t orderSeed,
                                                int depth) {
    const size_t base = offsetBase(table, key);
#pragma unroll
    for (int bucket = 0; bucket < e2gpu::kBuckets; ++bucket) {
        const int breakCount = bucket / e2gpu::kHscValues;
        const int hsc = 4 - (bucket % e2gpu::kHscValues);
        if (breakCount > allowedBreaks || hsc < minHsc) continue;
        const uint32_t lo = __ldg(offsets + base + bucket);
        const uint32_t hi = __ldg(offsets + base + bucket + 1);
        const uint32_t count = hi - lo;
        if (ordinal < count) {
            const uint32_t rotation = bucketRotation(orderSeed, depth, table, key,
                                                     bucket, count);
            uint32_t index = ordinal + rotation;
            if (index >= count) index -= count;
            return __ldg(candidates + lo + index);
        }
        ordinal -= count;
    }
    return e2gpu::kInvalidPlacement;
}

__device__ __forceinline__ void beginAttempt(
    int lane, int warpId, uint64_t baseSeed,
    uint32_t* placement, uint16_t* cursor, uint32_t& usedWord,
    const uint32_t* candidates, const uint32_t* offsets,
    uint64_t& attempt, uint64_t& attemptSteps, uint64_t& orderSeed,
    int& depth, int& maxDepth, int& cumulativeBreaks, int& cumulativeHsc) {
    for (int i = lane; i < e2gpu::kCells; i += 32) {
        placement[i] = e2gpu::kInvalidPlacement;
        cursor[i] = 0;
    }
    usedWord = 0;
    __syncwarp(kFullWarp);

    ++attempt;
    attemptSteps = 0;
    orderSeed = mix64(baseSeed ^ (static_cast<uint64_t>(warpId) << 32) ^ attempt);
    uint32_t seedPlacement = e2gpu::kInvalidPlacement;
    if (lane == 0) {
        const int table = cCellTable[0];
        const uint32_t count = candidateCount(offsets, table, 0, 0, 0);
        if (count)
            seedPlacement = candidateAt(candidates, offsets, table, 0, 0, 0,
                                            0, orderSeed, 0);
        placement[0] = seedPlacement;
    }
    seedPlacement = __shfl_sync(kFullWarp, seedPlacement, 0);
    const int piece = pPiece(seedPlacement);
    if (lane == (piece >> 5)) usedWord |= 1u << (piece & 31);
    depth = 1;
    maxDepth = 1;
    cumulativeBreaks = 0;
    cumulativeHsc = pHsc(seedPlacement);
}

__device__ __forceinline__ void countFunnel(int maxDepth,
                                            unsigned long long funnel[6]) {
    constexpr int thresholds[6] = {240, 244, 248, 250, 252, 254};
#pragma unroll
    for (int i = 0; i < 6; ++i)
        if (maxDepth >= thresholds[i]) ++funnel[i];
}

__global__ void searchKernel(const uint32_t* candidates, const uint32_t* offsets,
                             uint32_t* globalPlacement, uint16_t* globalCursor,
                             uint32_t* globalUsed, WarpState* states,
                             DeviceStats* stats, DeviceResult* result,
                             int activeWarps, uint64_t baseSeed,
                             uint64_t quantumSteps, uint64_t attemptNodeCap,
                             int minSave) {
    __shared__ uint32_t sPlacement[kWarpsPerBlock][e2gpu::kCells];
    __shared__ uint16_t sCursor[kWarpsPerBlock][e2gpu::kCells];

    const int lane = threadIdx.x & 31;
    const int blockWarp = threadIdx.x >> 5;
    const int warpId = blockIdx.x * kWarpsPerBlock + blockWarp;
    if (warpId >= activeWarps) return;

    uint32_t* placement = sPlacement[blockWarp];
    uint16_t* cursor = sCursor[blockWarp];
    const size_t stackBase = static_cast<size_t>(warpId) * e2gpu::kCells;
    for (int i = lane; i < e2gpu::kCells; i += 32) {
        placement[i] = globalPlacement[stackBase + i];
        cursor[i] = globalCursor[stackBase + i];
    }
    uint32_t usedWord = lane < 8 ? globalUsed[static_cast<size_t>(warpId) * 8 + lane] : 0;
    __syncwarp(kFullWarp);

    WarpState loaded{};
    if (lane == 0) loaded = states[warpId];
    uint64_t attempt = __shfl_sync(kFullWarp, loaded.attempt, 0);
    uint64_t attemptSteps = __shfl_sync(kFullWarp, loaded.attemptSteps, 0);
    uint64_t orderSeed = __shfl_sync(kFullWarp, loaded.orderSeed, 0);
    int depth = __shfl_sync(kFullWarp, static_cast<int>(loaded.depth), 0);
    int maxDepth = __shfl_sync(kFullWarp, static_cast<int>(loaded.maxDepth), 0);
    int cumulativeBreaks = __shfl_sync(kFullWarp,
                                       static_cast<int>(loaded.cumulativeBreaks), 0);
    int cumulativeHsc = __shfl_sync(kFullWarp,
                                    static_cast<int>(loaded.cumulativeHsc), 0);
    int initialized = __shfl_sync(kFullWarp, static_cast<int>(loaded.initialized), 0);

    unsigned long long localCandidateTests = 0;
    unsigned long long localPlacements = 0;
    unsigned long long localRestarts = 0;
    unsigned long long localCompletions = 0;
    unsigned long long localFunnel[6] = {};
    unsigned int localMaxDepth = maxDepth;
    uint64_t workDone = 0;

    if (!initialized) {
        beginAttempt(lane, warpId, baseSeed, placement, cursor, usedWord,
                     candidates, offsets, attempt, attemptSteps, orderSeed,
                     depth, maxDepth, cumulativeBreaks, cumulativeHsc);
        initialized = 1;
    }

    while (workDone < quantumSteps) {
        if (attemptSteps >= attemptNodeCap || depth <= 0) {
            if (lane == 0) {
                ++localRestarts;
                countFunnel(maxDepth, localFunnel);
            }
            beginAttempt(lane, warpId, baseSeed, placement, cursor, usedWord,
                         candidates, offsets, attempt, attemptSteps, orderSeed,
                         depth, maxDepth, cumulativeBreaks, cumulativeHsc);
            continue;
        }

        if (depth == e2gpu::kCells) {
            int saveWinner = 0;
            if (lane == 0) {
                ++localCompletions;
                ++localRestarts;
                countFunnel(maxDepth, localFunnel);
                const int score = 480 - cumulativeBreaks;
                const int previous = atomicMax(&result->bestScore, score);
                if (score >= minSave && score >= previous) {
                    while (atomicCAS(&result->lock, 0, 1) != 0) {}
                    if (score >= result->boardScore) {
                        saveWinner = 1;
                    } else {
                        atomicExch(&result->lock, 0);
                    }
                }
            }
            saveWinner = __shfl_sync(kFullWarp, saveWinner, 0);
            if (saveWinner) {
                // Copy cooperatively before beginAttempt is allowed to clear the
                // shared stack. Independent thread scheduling otherwise lets
                // lanes 1..31 erase entries while lane 0 is serializing them.
                for (int i = lane; i < e2gpu::kCells; i += 32)
                    result->placements[i] = placement[i];
                __syncwarp(kFullWarp);
                if (lane == 0) {
                    result->winningWorker = warpId;
                    result->attempt = attempt;
                    result->boardScore = 480 - cumulativeBreaks;
                    ++result->version;
                    __threadfence();
                    atomicExch(&result->lock, 0);
                }
                __syncwarp(kFullWarp);
            }
            beginAttempt(lane, warpId, baseSeed, placement, cursor, usedWord,
                         candidates, offsets, attempt, attemptSteps, orderSeed,
                         depth, maxDepth, cumulativeBreaks, cumulativeHsc);
            continue;
        }

        uint32_t oldPlacement = e2gpu::kInvalidPlacement;
        if (lane == 0) oldPlacement = placement[depth];
        oldPlacement = __shfl_sync(kFullWarp, oldPlacement, 0);
        if (oldPlacement != e2gpu::kInvalidPlacement) {
            const int oldPiece = pPiece(oldPlacement);
            if (lane == (oldPiece >> 5)) usedWord &= ~(1u << (oldPiece & 31));
            if (lane == 0) {
                cumulativeBreaks -= pBreaks(oldPlacement);
                cumulativeHsc -= pHsc(oldPlacement);
                placement[depth] = e2gpu::kInvalidPlacement;
            }
        }
        cumulativeBreaks = __shfl_sync(kFullWarp, cumulativeBreaks, 0);
        cumulativeHsc = __shfl_sync(kFullWarp, cumulativeHsc, 0);

        int table = 0, key = 0, startOrdinal = 0;
        int allowedBreaks = -1, minHsc = 0;
        if (lane == 0) {
            const int cell = cSeqCell[depth];
            const int row = cell >> 4;
            const int col = cell & 15;
            const int left = col ? pEast(placement[cFillIndex[cell - 1]]) : 0;
            const int bottom = row ? pNorth(placement[cFillIndex[cell - 16]]) : 0;
            table = cCellTable[cell];
            key = left * e2gpu::kColors + bottom;
            startOrdinal = cursor[depth];
            allowedBreaks = static_cast<int>(cBreakBudget[depth]) - cumulativeBreaks;
            minHsc = depth <= e2gpu::kMaxHeurDepth
                ? static_cast<int>(cHeuristicMin[depth]) - cumulativeHsc : 0;
            if (minHsc < 0) minHsc = 0;
        }
        table = __shfl_sync(kFullWarp, table, 0);
        key = __shfl_sync(kFullWarp, key, 0);
        startOrdinal = __shfl_sync(kFullWarp, startOrdinal, 0);
        allowedBreaks = __shfl_sync(kFullWarp, allowedBreaks, 0);
        minHsc = __shfl_sync(kFullWarp, minHsc, 0);

        const uint32_t total = candidateCount(offsets, table, key, allowedBreaks, minHsc);
        const uint32_t ordinal = static_cast<uint32_t>(startOrdinal + lane);
        uint32_t candidate = e2gpu::kInvalidPlacement;
        if (ordinal < total) {
            candidate = candidateAt(candidates, offsets, table, key, allowedBreaks,
                                    minHsc, ordinal, orderSeed, depth);
        }
        // Every lane must execute the shuffle with the full-warp mask. Calling it
        // only in the ordinal<total branch deadlocks when a slice has <32 entries.
        const int piece = pPiece(candidate);
        const uint32_t ownerWord = __shfl_sync(kFullWarp, usedWord, piece >> 5);
        const bool eligible = ordinal < total &&
                              (ownerWord & (1u << (piece & 31))) == 0;
        const unsigned eligibleMask = __ballot_sync(kFullWarp, eligible);
        const int chosenLane = __ffs(static_cast<int>(eligibleMask)) - 1;
        const uint32_t chosen = __shfl_sync(kFullWarp, candidate,
                                            chosenLane >= 0 ? chosenLane : 0);

        ++workDone;
        ++attemptSteps;
        if (lane == 0) {
            const uint32_t remaining = total > static_cast<uint32_t>(startOrdinal)
                ? total - static_cast<uint32_t>(startOrdinal) : 0;
            localCandidateTests += remaining < 32 ? remaining : 32;
        }

        if (chosenLane >= 0) {
            const int piece = pPiece(chosen);
            if (lane == (piece >> 5)) usedWord |= 1u << (piece & 31);
            if (lane == 0) {
                cursor[depth] = static_cast<uint16_t>(startOrdinal + chosenLane + 1);
                placement[depth] = chosen;
                cumulativeBreaks += pBreaks(chosen);
                cumulativeHsc += pHsc(chosen);
                ++depth;
                if (depth < e2gpu::kCells) {
                    cursor[depth] = 0;
                    placement[depth] = e2gpu::kInvalidPlacement;
                }
                if (depth > maxDepth) maxDepth = depth;
                if (static_cast<unsigned int>(depth) > localMaxDepth)
                    localMaxDepth = static_cast<unsigned int>(depth);
                ++localPlacements;
            }
        } else if (lane == 0) {
            const uint32_t next = static_cast<uint32_t>(startOrdinal) + 32;
            if (next < total) {
                cursor[depth] = static_cast<uint16_t>(next);
            } else {
                cursor[depth] = 0;
                --depth;
            }
        }
        depth = __shfl_sync(kFullWarp, depth, 0);
        maxDepth = __shfl_sync(kFullWarp, maxDepth, 0);
        cumulativeBreaks = __shfl_sync(kFullWarp, cumulativeBreaks, 0);
        cumulativeHsc = __shfl_sync(kFullWarp, cumulativeHsc, 0);
    }

    __syncwarp(kFullWarp);
    for (int i = lane; i < e2gpu::kCells; i += 32) {
        globalPlacement[stackBase + i] = placement[i];
        globalCursor[stackBase + i] = cursor[i];
    }
    if (lane < 8) globalUsed[static_cast<size_t>(warpId) * 8 + lane] = usedWord;
    if (lane == 0) {
        WarpState out{};
        out.attempt = attempt;
        out.attemptSteps = attemptSteps;
        out.orderSeed = orderSeed;
        out.depth = static_cast<uint16_t>(depth);
        out.maxDepth = static_cast<uint16_t>(maxDepth);
        out.cumulativeBreaks = static_cast<uint8_t>(cumulativeBreaks);
        out.cumulativeHsc = static_cast<uint8_t>(cumulativeHsc);
        out.initialized = 1;
        states[warpId] = out;

        atomicAdd(&stats->searchSteps, static_cast<unsigned long long>(workDone));
        atomicAdd(&stats->candidateTests, localCandidateTests);
        atomicAdd(&stats->placements, localPlacements);
        atomicAdd(&stats->restarts, localRestarts);
        atomicAdd(&stats->completions, localCompletions);
#pragma unroll
        for (int i = 0; i < 6; ++i) atomicAdd(&stats->funnel[i], localFunnel[i]);
        atomicMax(&stats->maxDepth, localMaxDepth);
    }
}

// The scalar engine intentionally assigns one DFS to each CUDA thread. EII's
// measured candidate fan-out is usually tiny, so this uses the GPU's large
// thread count more effectively than dedicating 32 lanes to a single node.
struct UsedSet {
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;

    __device__ __forceinline__ void clearAll() {
        w0 = w1 = w2 = w3 = w4 = w5 = w6 = w7 = 0;
    }
    __device__ __forceinline__ uint32_t word(int index) const {
        switch (index) {
            case 0: return w0; case 1: return w1; case 2: return w2; case 3: return w3;
            case 4: return w4; case 5: return w5; case 6: return w6; default: return w7;
        }
    }
    __device__ __forceinline__ bool test(int piece) const {
        return (word(piece >> 5) & (1u << (piece & 31))) != 0;
    }
    __device__ __forceinline__ void set(int piece) {
        const uint32_t bit = 1u << (piece & 31);
        switch (piece >> 5) {
            case 0: w0 |= bit; break; case 1: w1 |= bit; break;
            case 2: w2 |= bit; break; case 3: w3 |= bit; break;
            case 4: w4 |= bit; break; case 5: w5 |= bit; break;
            case 6: w6 |= bit; break; default: w7 |= bit; break;
        }
    }
    __device__ __forceinline__ void reset(int piece) {
        const uint32_t mask = ~(1u << (piece & 31));
        switch (piece >> 5) {
            case 0: w0 &= mask; break; case 1: w1 &= mask; break;
            case 2: w2 &= mask; break; case 3: w3 &= mask; break;
            case 4: w4 &= mask; break; case 5: w5 &= mask; break;
            case 6: w6 &= mask; break; default: w7 &= mask; break;
        }
    }
};

struct FrontierColors {
    uint64_t topLo, rightLo; // columns/rows 0..11, five bits each
    uint32_t topHi, rightHi; // columns/rows 12..15

    __device__ __forceinline__ void clearAll() {
        topLo = rightLo = 0;
        topHi = rightHi = 0;
    }
    __device__ __forceinline__ int top(int column) const {
        return column < 12 ? static_cast<int>((topLo >> (column * 5)) & 31u)
                           : static_cast<int>((topHi >> ((column - 12) * 5)) & 31u);
    }
    __device__ __forceinline__ int right(int row) const {
        return row < 12 ? static_cast<int>((rightLo >> (row * 5)) & 31u)
                        : static_cast<int>((rightHi >> ((row - 12) * 5)) & 31u);
    }
    __device__ __forceinline__ void setTop(int column, int color) {
        if (column < 12) {
            const int shift = column * 5;
            topLo = (topLo & ~(31ULL << shift)) | (static_cast<uint64_t>(color) << shift);
        } else {
            const int shift = (column - 12) * 5;
            topHi = (topHi & ~(31u << shift)) | (static_cast<uint32_t>(color) << shift);
        }
    }
    __device__ __forceinline__ void setRight(int row, int color) {
        if (row < 12) {
            const int shift = row * 5;
            rightLo = (rightLo & ~(31ULL << shift)) | (static_cast<uint64_t>(color) << shift);
        } else {
            const int shift = (row - 12) * 5;
            rightHi = (rightHi & ~(31u << shift)) | (static_cast<uint32_t>(color) << shift);
        }
    }
};

__device__ __forceinline__ void beginThreadAttempt(
    int searchId, int searchCount, uint64_t baseSeed,
    uint32_t* placement, uint32_t* meta, UsedSet& used, FrontierColors& frontier,
    const uint32_t* candidates, const uint32_t* offsets,
    uint64_t& attempt, uint64_t& attemptSteps, uint64_t& lastDepthStep,
    uint64_t& orderSeed,
    int& depth, int& maxDepth, int& cumulativeBreaks, int& cumulativeHsc) {
    ++attempt;
    attemptSteps = 0;
    lastDepthStep = 0;
    orderSeed = mix64(baseSeed ^ (static_cast<uint64_t>(searchId) << 32) ^ attempt);
    used.clearAll();
    frontier.clearAll();
    const int table = cCellTable[0];
    const uint32_t count = candidateCount(offsets, table, 0, 0, 0);
    const uint32_t seedPlacement = candidateAt(candidates, offsets, table, 0, 0, 0,
                                                0, orderSeed, 0);
    placement[searchId] = seedPlacement;
    meta[searchId] = 0;
    meta[static_cast<size_t>(searchCount) + searchId] = 0;
    used.set(pPiece(seedPlacement));
    frontier.setTop(0, pNorth(seedPlacement));
    frontier.setRight(0, pEast(seedPlacement));
    depth = 1;
    maxDepth = 1;
    cumulativeBreaks = 0;
    cumulativeHsc = pHsc(seedPlacement);
    (void)count; // validated non-zero by the host table checks
}

__device__ __forceinline__ unsigned long long warpSum(unsigned long long value) {
#pragma unroll
    for (int delta = 16; delta; delta >>= 1)
        value += __shfl_down_sync(kFullWarp, value, delta);
    return value;
}

__device__ __forceinline__ unsigned int warpMax(unsigned int value) {
#pragma unroll
    for (int delta = 16; delta; delta >>= 1) {
        const unsigned int other = __shfl_down_sync(kFullWarp, value, delta);
        if (other > value) value = other;
    }
    return value;
}

__device__ __forceinline__ void recordThreadAttempt(DeviceStats* stats,
                                                    int maxDepth,
                                                    bool completion) {
    atomicAdd(&stats->restarts, 1ULL);
    if (completion) atomicAdd(&stats->completions, 1ULL);
    constexpr int thresholds[6] = {240, 244, 248, 250, 252, 254};
#pragma unroll
    for (int i = 0; i < 6; ++i)
        if (maxDepth >= thresholds[i]) atomicAdd(&stats->funnel[i], 1ULL);
}

__device__ __noinline__ void captureDeepPrefix(
    DevicePrefix* prefixes, uint32_t* prefixCount, uint32_t* prefixDropped,
    int prefixCapacity, const uint32_t* placement, int searchCount,
    int searchId, int depth, uint64_t attempt) {
    const uint32_t slot = atomicAdd(prefixCount, 1u);
    if (slot >= static_cast<uint32_t>(prefixCapacity)) {
        atomicAdd(prefixDropped, 1u);
        return;
    }
    DevicePrefix& output = prefixes[slot];
    output.depth = depth;
    output.worker = searchId;
    output.attempt = attempt;
    for (int d = 0; d < depth; ++d)
        output.placements[d] = placement[static_cast<size_t>(d) * searchCount + searchId];
    for (int d = depth; d < e2gpu::kCells; ++d)
        output.placements[d] = e2gpu::kInvalidPlacement;
    __threadfence_system();
}

template <bool DetailedStats>
__global__ __launch_bounds__(kScalarThreadsPerBlock, 4) void threadSearchKernel(
    const uint32_t* candidates, const uint32_t* offsets, const uint16_t* bucketMasks,
    uint32_t* placement, uint32_t* meta, uint32_t* globalUsed,
    WarpState* states, DeviceStats* stats, DeviceResult* result,
    DevicePrefix* prefixes, uint32_t* prefixCount, uint32_t* prefixDropped,
    int prefixCapacity, int prefixDepth,
    int searchCount, uint64_t baseSeed, uint64_t quantumSteps,
    uint64_t attemptNodeCap, uint64_t pruneNodes, int pruneDepth, int minSave) {
    const int searchId = blockIdx.x * blockDim.x + threadIdx.x;
    // Host rounds searchCount to a whole block so every statistics reduction has
    // a full active-warp mask.
    if (searchId >= searchCount) return;

    WarpState state = states[searchId];
    uint64_t attempt = state.attempt;
    uint64_t attemptSteps = state.attemptSteps;
    uint64_t lastDepthStep = state.lastDepthStep;
    uint64_t orderSeed = state.orderSeed;
    int depth = state.depth;
    int maxDepth = state.maxDepth;
    int cumulativeBreaks = state.cumulativeBreaks;
    int cumulativeHsc = state.cumulativeHsc;
    UsedSet used{
        globalUsed[searchId],
        globalUsed[static_cast<size_t>(searchCount) + searchId],
        globalUsed[static_cast<size_t>(searchCount) * 2 + searchId],
        globalUsed[static_cast<size_t>(searchCount) * 3 + searchId],
        globalUsed[static_cast<size_t>(searchCount) * 4 + searchId],
        globalUsed[static_cast<size_t>(searchCount) * 5 + searchId],
        globalUsed[static_cast<size_t>(searchCount) * 6 + searchId],
        globalUsed[static_cast<size_t>(searchCount) * 7 + searchId]};
    FrontierColors frontier{state.topLo, state.rightLo, state.topHi, state.rightHi};

    uint32_t localCandidateTests = 0;
    uint32_t localPlacements = 0;
    unsigned int localMaxDepth = maxDepth;
    uint64_t workDone = 0;

    if (!state.initialized) {
        beginThreadAttempt(searchId, searchCount, baseSeed, placement, meta, used, frontier,
                           candidates, offsets, attempt, attemptSteps, lastDepthStep,
                           orderSeed,
                           depth, maxDepth, cumulativeBreaks, cumulativeHsc);
    }

    while (workDone < quantumSteps) {
        const bool stalledShallow = pruneNodes != 0 && maxDepth < pruneDepth &&
            attemptSteps - lastDepthStep > pruneNodes;
        if (attemptSteps >= attemptNodeCap || depth <= 0 || stalledShallow) {
            recordThreadAttempt(stats, maxDepth, false);
            beginThreadAttempt(searchId, searchCount, baseSeed, placement, meta, used, frontier,
                               candidates, offsets, attempt, attemptSteps, lastDepthStep,
                               orderSeed,
                               depth, maxDepth, cumulativeBreaks, cumulativeHsc);
            continue;
        }

        if (depth == e2gpu::kCells) {
            recordThreadAttempt(stats, maxDepth, true);
            const int score = 480 - cumulativeBreaks;
            const int previous = atomicMax(&result->bestScore, score);
            if (score >= minSave && score >= previous) {
                while (atomicCAS(&result->lock, 0, 1) != 0) {}
                if (score >= result->boardScore) {
                    for (int d = 0; d < e2gpu::kCells; ++d)
                        result->placements[d] = placement[static_cast<size_t>(d) *
                                                          searchCount + searchId];
                    result->winningWorker = searchId;
                    result->attempt = attempt;
                    result->boardScore = score;
                    ++result->version;
                    __threadfence();
                }
                atomicExch(&result->lock, 0);
            }
            beginThreadAttempt(searchId, searchCount, baseSeed, placement, meta, used, frontier,
                               candidates, offsets, attempt, attemptSteps, lastDepthStep,
                               orderSeed,
                               depth, maxDepth, cumulativeBreaks, cumulativeHsc);
            continue;
        }

        const size_t stackIndex = static_cast<size_t>(depth) * searchCount + searchId;
        const uint32_t stackMeta = meta[stackIndex];
        const uint32_t encodedCursor = stackMeta & 0x3fffu;
        // cursor==0 marks a freshly entered depth. Any placed candidate always
        // leaves a non-zero continuation cursor, so no separate empty-placement
        // store/load is needed on the hot path.
        if (encodedCursor != 0) {
            const uint32_t oldPlacement = placement[stackIndex];
            used.reset(pPiece(oldPlacement));
            cumulativeBreaks -= pBreaks(oldPlacement);
            cumulativeHsc -= pHsc(oldPlacement);
        }

        const int cell = cSeqCell[depth];
        const int row = cell >> 4;
        const int col = cell & 15;
        int left = frontier.right(row);
        int bottom = frontier.top(col);
        if (encodedCursor != 0) {
            bottom = static_cast<int>((stackMeta >> 14) & 31u);
            left = static_cast<int>((stackMeta >> 19) & 31u);
            frontier.setTop(col, bottom);
            frontier.setRight(row, left);
        }
        const int table = cCellTable[cell];
        const int key = left * e2gpu::kColors + bottom;
        int allowedBreaks = static_cast<int>(cBreakBudget[depth]) - cumulativeBreaks;
        if (allowedBreaks > 2) allowedBreaks = 2;
        int minHsc = depth <= e2gpu::kMaxHeurDepth
            ? static_cast<int>(cHeuristicMin[depth]) - cumulativeHsc : 0;
        if (minHsc < 0) minHsc = 0;

        int startBucket = encodedCursor >> 10;
        uint32_t withinBucket = encodedCursor & 0x03ffu;
        uint32_t chosen = e2gpu::kInvalidPlacement;
        uint16_t nextCursor = 0;
        if (allowedBreaks >= 0 && minHsc <= 4) {
            const size_t base = offsetBase(table, key);
            const int variant = allowedBreaks * e2gpu::kHscValues + minHsc;
            uint32_t mask = __ldg(bucketMasks +
                (static_cast<size_t>(table) * e2gpu::kKeys + key) *
                    e2gpu::kBreakValues * e2gpu::kHscValues + variant);
            mask &= 0x7fffu << startBucket;
            while (mask) {
                const int bucket = __ffs(static_cast<int>(mask)) - 1;
                if (bucket != startBucket) withinBucket = 0;
                const uint32_t lo = __ldg(offsets + base + bucket);
                const uint32_t hi = __ldg(offsets + base + bucket + 1);
                const uint32_t count = hi - lo;
                const uint32_t rotation = count
                    ? bucketRotation(orderSeed, depth, table, key, bucket, count) : 0;
                for (uint32_t offset = withinBucket; offset < count; ++offset) {
                    uint32_t candidateIndex = offset + rotation;
                    if (candidateIndex >= count) candidateIndex -= count;
                    const uint32_t candidate = __ldg(
                        candidates + lo + candidateIndex);
                    if constexpr (DetailedStats) ++localCandidateTests;
                    if (used.test(pPiece(candidate))) continue;
                    chosen = candidate;
                    nextCursor = offset + 1 < count
                        ? static_cast<uint16_t>((bucket << 10) | (offset + 1))
                        : static_cast<uint16_t>((bucket + 1) << 10);
                    break;
                }
                if (chosen != e2gpu::kInvalidPlacement) break;
                withinBucket = 0;
                mask &= mask - 1;
            }
        }

        ++workDone;
        ++attemptSteps;
        if (chosen != e2gpu::kInvalidPlacement) {
            meta[stackIndex] = static_cast<uint32_t>(nextCursor) |
                               (static_cast<uint32_t>(bottom) << 14) |
                               (static_cast<uint32_t>(left) << 19);
            placement[stackIndex] = chosen;
            used.set(pPiece(chosen));
            cumulativeBreaks += pBreaks(chosen);
            cumulativeHsc += pHsc(chosen);
            frontier.setTop(col, pNorth(chosen));
            frontier.setRight(row, pEast(chosen));
            ++depth;
            if (depth < e2gpu::kCells) {
                const size_t child = static_cast<size_t>(depth) * searchCount + searchId;
                meta[child] = 0;
            }
            if (depth > maxDepth) {
                maxDepth = depth;
                lastDepthStep = attemptSteps;
                const bool captureDepth = depth == prefixDepth || depth == 248 ||
                                          depth == 250 ||
                                          depth == 252 || depth >= 253;
                if (prefixes && depth >= prefixDepth && captureDepth)
                    captureDeepPrefix(prefixes, prefixCount, prefixDropped,
                                      prefixCapacity, placement, searchCount,
                                      searchId, depth, attempt);
            }
            if (static_cast<unsigned int>(depth) > localMaxDepth)
                localMaxDepth = depth;
            if constexpr (DetailedStats) ++localPlacements;
        } else {
            meta[stackIndex] = 0;
            --depth;
        }
    }

    state.attempt = attempt;
    state.attemptSteps = attemptSteps;
    state.lastDepthStep = lastDepthStep;
    state.orderSeed = orderSeed;
    state.depth = static_cast<uint16_t>(depth);
    state.maxDepth = static_cast<uint16_t>(maxDepth);
    state.cumulativeBreaks = static_cast<uint8_t>(cumulativeBreaks);
    state.cumulativeHsc = static_cast<uint8_t>(cumulativeHsc);
    state.initialized = 1;
    state.topLo = frontier.topLo;
    state.rightLo = frontier.rightLo;
    state.topHi = frontier.topHi;
    state.rightHi = frontier.rightHi;
    states[searchId] = state;
    globalUsed[searchId] = used.w0;
    globalUsed[static_cast<size_t>(searchCount) + searchId] = used.w1;
    globalUsed[static_cast<size_t>(searchCount) * 2 + searchId] = used.w2;
    globalUsed[static_cast<size_t>(searchCount) * 3 + searchId] = used.w3;
    globalUsed[static_cast<size_t>(searchCount) * 4 + searchId] = used.w4;
    globalUsed[static_cast<size_t>(searchCount) * 5 + searchId] = used.w5;
    globalUsed[static_cast<size_t>(searchCount) * 6 + searchId] = used.w6;
    globalUsed[static_cast<size_t>(searchCount) * 7 + searchId] = used.w7;

    const int lane = threadIdx.x & 31;
    const unsigned long long sumSteps = warpSum(workDone);
    const unsigned int maximumDepth = warpMax(localMaxDepth);
    if (lane == 0) {
        atomicAdd(&stats->searchSteps, sumSteps);
        atomicMax(&stats->maxDepth, maximumDepth);
    }
    if constexpr (DetailedStats) {
        const unsigned long long sumCandidates = warpSum(localCandidateTests);
        const unsigned long long sumPlacements = warpSum(localPlacements);
        if (lane == 0) {
            atomicAdd(&stats->candidateTests, sumCandidates);
            atomicAdd(&stats->placements, sumPlacements);
        }
    }
}

template <typename T>
void deviceAllocCopy(T*& destination, const T* source, size_t count) {
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&destination), sizeof(T) * count));
    if (source) CUDA_CHECK(cudaMemcpy(destination, source, sizeof(T) * count,
                                      cudaMemcpyHostToDevice));
}

uint64_t parseCount(const std::string& text) {
    char* end = nullptr;
    const double value = std::strtod(text.c_str(), &end);
    if (!end || *end != '\0' || value < 0.0)
        throw std::runtime_error("invalid non-negative count: " + text);
    return static_cast<uint64_t>(value);
}

std::vector<int> parseColors(std::string text) {
    for (char& ch : text) if (ch == ',') ch = ' ';
    std::istringstream input(text);
    std::vector<int> colors;
    int color = 0;
    while (input >> color) colors.push_back(color);
    if (!input.eof() || colors.empty()) throw std::runtime_error("invalid heuristic colors");
    return colors;
}

Config parseArgs(int argc, char** argv) {
    if (argc < 3) {
        std::ostringstream usage;
        usage << "usage: " << argv[0] << " <pieces.txt> <hints.txt> [options]\n"
              << "  --device N             CUDA device (default 0)\n"
              << "  --seconds S            run time, 0 until signal (default 60)\n"
              << "  --engine thread|warp   DFS mapping (default thread)\n"
              << "  --searches N           scalar DFS threads (default 1024 per SM)\n"
              << "  --warps N              warp-engine DFS warps\n"
              << "  --blocks-per-sm N      resident blocks/SM (engine-tuned default)\n"
              << "  --launch-steps N       work per DFS/kernel launch (default 100000)\n"
              << "  --node-cap N           candidate batches per restart\n"
              << "  --prune N:D            restart after N nodes stalled below depth D\n"
              << "  --seed N               base seed\n"
              << "  --breaks \"a,b,...\"    Blackwood break schedule; empty = exact\n"
              << "  --double-breaks        permit two mismatches at one placement\n"
              << "  --allow-ring-breaks    permit mismatches on Blackwood ring colors\n"
              << "  --allow-clue-breaks    permit budgeted W/S mismatches at late clues\n"
              << "  --heur-scale F         heuristic ramp scale\n"
              << "  --heur-colors LIST     exhaustion colors (default 13,16,10)\n"
              << "  --min-save SCORE       minimum verified score to save\n"
              << "  --stop-score SCORE     exit cleanly after verifying this score\n"
              << "  --cpu-tail-threads N   host MRV workers consuming GPU prefixes\n"
              << "  --prefix-depth N       first depth copied to host (default 248)\n"
              << "  --prefix-capacity N    device prefix buffer entries (default 4096)\n"
              << "  --tail-queue N         bounded host prefix queue (default 4096)\n"
              << "  --tail-min-depth N     only queue prefixes at least this deep\n"
              << "  --tail-first-headroom N require N free breaks below depth 248\n"
              << "  --tail-early-headroom N require N free breaks below depth 250\n"
              << "  --tail-target-score N  exact CPU-tail score target (default min-save)\n"
              << "  --tail-nodes N         direct MRV node cap (default 1000000)\n"
              << "  --tail-early-nodes N   depth-248 MRV cap (default 100000000)\n"
              << "  --tail-adaptive        rewind fertile prefixes for wider MRV passes\n"
              << "  --save-dir DIR         output directory\n"
              << "  --detailed-stats       count candidates and placements (slower)\n"
              << "  --prepare-only         validate/build tables without using CUDA\n";
        throw std::runtime_error(usage.str());
    }
    Config cfg;
    cfg.piecesPath = argv[1];
    cfg.hintsPath = argv[2];
    for (int i = 3; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (++i >= argc) throw std::runtime_error("missing value for " + arg);
            return argv[i];
        };
        if (arg == "--device") cfg.device = std::stoi(next());
        else if (arg == "--seconds") cfg.seconds = std::stoi(next());
        else if (arg == "--engine") cfg.engine = next();
        else if (arg == "--searches") cfg.searches = std::stoi(next());
        else if (arg == "--warps") cfg.warps = std::stoi(next());
        else if (arg == "--blocks-per-sm") cfg.blocksPerSm = std::stoi(next());
        else if (arg == "--launch-steps") cfg.launchSteps = parseCount(next());
        else if (arg == "--node-cap") cfg.nodeCap = parseCount(next());
        else if (arg == "--prune") {
            const std::string value = next();
            const size_t colon = value.find(':');
            if (colon == std::string::npos || value.find(':', colon + 1) != std::string::npos)
                throw std::runtime_error("--prune wants NODES:DEPTH");
            cfg.pruneNodes = parseCount(value.substr(0, colon));
            cfg.pruneDepth = std::stoi(value.substr(colon + 1));
        }
        else if (arg == "--seed") cfg.seed = parseCount(next());
        else if (arg == "--breaks") {
            cfg.build.breakSchedule = next();
            cfg.build.scheduleExplicit = true;
        } else if (arg == "--double-breaks") cfg.build.maxCellBreaks = 2;
        else if (arg == "--allow-ring-breaks") cfg.build.allowRingBreaks = true;
        else if (arg == "--allow-clue-breaks") cfg.build.allowClueBreaks = true;
        else if (arg == "--heur-scale") cfg.build.heuristicScale = std::stod(next());
        else if (arg == "--heur-colors") cfg.build.heuristicColors = parseColors(next());
        else if (arg == "--min-save") cfg.minSave = std::stoi(next());
        else if (arg == "--stop-score") cfg.stopScore = std::stoi(next());
        else if (arg == "--cpu-tail-threads") cfg.cpuTailThreads = std::stoi(next());
        else if (arg == "--prefix-depth") cfg.prefixDepth = std::stoi(next());
        else if (arg == "--prefix-capacity") cfg.prefixCapacity = std::stoi(next());
        else if (arg == "--tail-queue") cfg.cpuTailQueue = std::stoi(next());
        else if (arg == "--tail-min-depth") cfg.tailMinDepth = std::stoi(next());
        else if (arg == "--tail-first-headroom")
            cfg.tailFirstMinHeadroom = std::stoi(next());
        else if (arg == "--tail-early-headroom")
            cfg.tailEarlyMinHeadroom = std::stoi(next());
        else if (arg == "--tail-target-score") cfg.tailTargetScore = std::stoi(next());
        else if (arg == "--tail-nodes") cfg.tailNodeCap = parseCount(next());
        else if (arg == "--tail-early-nodes") cfg.tailEarlyNodeCap = parseCount(next());
        else if (arg == "--tail-adaptive") cfg.tailAdaptive = true;
        else if (arg == "--save-dir") cfg.saveDir = next();
        else if (arg == "--detailed-stats") cfg.detailedStats = true;
        else if (arg == "--prepare-only") cfg.prepareOnly = true;
        else throw std::runtime_error("unknown option: " + arg);
    }
    if (cfg.engine != "thread" && cfg.engine != "warp")
        throw std::runtime_error("--engine must be thread or warp");
    if (cfg.device < 0 || cfg.seconds < 0 || cfg.searches < 0 || cfg.warps < 0 ||
        cfg.blocksPerSm < 0 || cfg.stopScore < 0 || cfg.stopScore > 480 ||
        cfg.minSave < -1 || cfg.minSave > 480 || cfg.tailTargetScore < -1 ||
        cfg.tailTargetScore > 480 || cfg.pruneDepth < 0 ||
        cfg.cpuTailThreads < 0 || cfg.prefixCapacity <= 0 || cfg.cpuTailQueue <= 0 ||
        cfg.tailMinDepth < 0 || cfg.tailMinDepth > e2gpu::kCells ||
        cfg.tailFirstMinHeadroom < 0 || cfg.tailFirstMinHeadroom > 480 ||
        cfg.tailEarlyMinHeadroom < 0 || cfg.tailEarlyMinHeadroom > 480 ||
        cfg.pruneDepth > e2gpu::kCells ||
        cfg.launchSteps == 0 || cfg.nodeCap == 0 || cfg.tailNodeCap == 0 ||
        cfg.tailEarlyNodeCap == 0)
        throw std::runtime_error("numeric CUDA/search options must be positive");
    if (cfg.pruneNodes != 0 && cfg.pruneDepth == 0)
        throw std::runtime_error("--prune depth must be positive");
    if (cfg.engine == "warp" && cfg.pruneNodes != 0)
        throw std::runtime_error("--prune is supported by the production thread engine only");
    if (cfg.cpuTailThreads > 0 && cfg.engine != "thread")
        throw std::runtime_error("CPU tail workers require the production thread engine");
    if (cfg.cpuTailThreads > 0 &&
        (cfg.prefixDepth < 230 || cfg.prefixDepth >= e2gpu::kCells))
        throw std::runtime_error("--prefix-depth must be in 230..255");
    if (cfg.cpuTailThreads > 0 && cfg.tailMinDepth < cfg.prefixDepth)
        throw std::runtime_error("--tail-min-depth cannot be shallower than --prefix-depth");
    if (cfg.tailAdaptive && cfg.cpuTailThreads == 0)
        throw std::runtime_error("--tail-adaptive requires --cpu-tail-threads");
    return cfg;
}

int readBestScore(const std::filesystem::path& directory) {
    std::ifstream input(directory / "best_score.txt");
    int score = 0;
    if (input) input >> score;
    return score;
}

void saveVerifiedResult(const e2gpu::Problem& problem, const DeviceResult& result,
                        const std::filesystem::path& directory) {
    std::array<uint32_t, e2gpu::kCells> board{};
    std::copy(std::begin(result.placements), std::end(result.placements), board.begin());
    std::string error;
    const int verified = e2gpu::verifyBoard(problem, board, &error);
    if (verified != result.boardScore) {
        throw std::runtime_error("GPU result rejected: kernel score " +
                                 std::to_string(result.boardScore) + ", verifier " +
                                 std::to_string(verified) + " (" + error + ")");
    }

    const auto stamp = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    const std::string base = "board_" + std::to_string(verified) + "_" +
                             std::to_string(stamp) + "_w" +
                             std::to_string(result.winningWorker) + "_a" +
                             std::to_string(result.attempt) + ".txt";
    const std::filesystem::path finalPath = directory / base;
    const std::filesystem::path tempPath = directory / (base + ".tmp");
    e2gpu::saveBoard(problem, board, tempPath.string());
    std::filesystem::rename(tempPath, finalPath);
    {
        std::ofstream scoreFile(directory / "best_score.txt.tmp");
        scoreFile << verified << '\n';
    }
    std::filesystem::rename(directory / "best_score.txt.tmp", directory / "best_score.txt");
    std::cout << "VERIFIED RESULT " << verified << "/480 saved to "
              << finalPath.string() << " (worker " << result.winningWorker
              << ", attempt " << result.attempt << ")\n";
}

struct TailCompletion {
    e2gpu::TailResult result;
    e2gpu::TailTask source;
    int fixedDepth = 0;
    bool adaptive = false;
};

class CpuTailFarm {
public:
    CpuTailFarm(const e2gpu::Problem& problem, int threadCount, size_t queueCapacity,
                int minimumDepth, int firstMinHeadroom, int earlyMinHeadroom,
                int targetScore,
                uint64_t directNodeCap, uint64_t earlyDirectNodeCap, bool adaptive)
        : problem_(problem), queueCapacity_(queueCapacity),
          minimumDepth_(minimumDepth), earlyMinHeadroom_(earlyMinHeadroom),
          firstMinHeadroom_(firstMinHeadroom),
          targetScore_(targetScore),
          targetBreakBudget_(480 - targetScore), directNodeCap_(directNodeCap),
          earlyDirectNodeCap_(earlyDirectNodeCap),
          adaptive_(adaptive), adaptiveLimit_(adaptive
              ? std::max(1, threadCount * 3 / 4) : 0) {
        workers_.reserve(threadCount);
        for (int i = 0; i < threadCount; ++i)
            workers_.emplace_back([this] { workerLoop(); });
    }

    CpuTailFarm(const CpuTailFarm&) = delete;
    CpuTailFarm& operator=(const CpuTailFarm&) = delete;

    ~CpuTailFarm() { stop(); }

    bool enqueue(e2gpu::TailTask task) {
        if (task.depth < minimumDepth_) {
            ++filtered_;
            return false;
        }
        annotate(task);
        if (task.depth < 248 &&
            targetBreakBudget_ - task.sourceBreaks < firstMinHeadroom_) {
            ++filteredFirstHeadroom_;
            return false;
        }
        if (task.depth < 250 &&
            targetBreakBudget_ - task.sourceBreaks < earlyMinHeadroom_) {
            ++filteredHeadroom_;
            return false;
        }
        std::lock_guard<std::mutex> lock(queueMutex_);
        if (stopping_) return false;
        ++submitted_;

        // A source already beyond the target budget has no direct subtree.
        // Preserve it only as a fertility signal for a shallower adaptive
        // rewind, whose independently counted prefix may have ample headroom.
        if (task.sourceBreaks > targetBreakBudget_) {
            ++infeasibleDirect_;
            return queueAdaptiveLocked(std::move(task));
        }

        for (e2gpu::TailTask& queued : directTasks_) {
            if (queued.worker == task.worker && queued.attempt == task.attempt &&
                queued.depth == task.depth) {
                if (betterDirect(task, queued)) {
                    queued = std::move(task);
                    ++dropped_;
                    queueCv_.notify_one();
                    return true;
                }
                ++dropped_;
                return false;
            }
        }
        if (queuedCountLocked() >= queueCapacity_) {
            auto worst = std::max_element(
                directTasks_.begin(), directTasks_.end(), betterDirect);
            if (worst == directTasks_.end() || !betterDirect(task, *worst)) {
                ++dropped_;
                return false;
            }
            *worst = std::move(task);
            ++dropped_;
        } else {
            directTasks_.push_back(std::move(task));
        }
        queueCv_.notify_one();
        return true;
    }

    bool tryPop(TailCompletion& completion) {
        std::lock_guard<std::mutex> lock(completionMutex_);
        if (completions_.empty()) return false;
        completion = std::move(completions_.front());
        completions_.pop_front();
        return true;
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(queueMutex_);
            if (stopping_) return;
            stopping_ = true;
            stopRequested_.store(true, std::memory_order_relaxed);
            directTasks_.clear();
            adaptiveTasks_.clear();
        }
        queueCv_.notify_all();
        for (std::thread& worker : workers_)
            if (worker.joinable()) worker.join();
    }

    uint64_t submitted() const { return submitted_.load(); }
    uint64_t filtered() const { return filtered_.load(); }
    uint64_t filteredHeadroom() const { return filteredHeadroom_.load(); }
    uint64_t filteredFirstHeadroom() const { return filteredFirstHeadroom_.load(); }
    uint64_t infeasibleDirect() const { return infeasibleDirect_.load(); }
    uint64_t filteredAdaptive() const { return filteredAdaptive_.load(); }
    uint64_t adaptiveQueued() const { return adaptiveQueued_.load(); }
    uint64_t dropped() const { return dropped_.load(); }
    uint64_t calls() const { return calls_.load(); }
    uint64_t nodes() const { return nodes_.load(); }
    uint64_t directCapped() const { return directCapped_.load(); }
    uint64_t adaptiveCapped() const { return adaptiveCapped_.load(); }
    uint64_t solved() const { return solved_.load(); }
    uint64_t active() const { return active_.load(); }
    int adaptiveActive() {
        std::lock_guard<std::mutex> lock(queueMutex_);
        return adaptiveActive_;
    }
    int adaptiveLimit() const { return adaptiveLimit_; }
    size_t directPending() {
        std::lock_guard<std::mutex> lock(queueMutex_);
        return directTasks_.size();
    }
    size_t adaptivePending() {
        std::lock_guard<std::mutex> lock(queueMutex_);
        return adaptiveTasks_.size();
    }

private:
    static bool betterDirect(const e2gpu::TailTask& a,
                             const e2gpu::TailTask& b) {
        if (a.sourceBreaks != b.sourceBreaks)
            return a.sourceBreaks < b.sourceBreaks;
        return a.depth > b.depth;
    }

    static bool betterAdaptive(const e2gpu::TailTask& a,
                               const e2gpu::TailTask& b) {
        if (a.adaptiveBreaks != b.adaptiveBreaks)
            return a.adaptiveBreaks < b.adaptiveBreaks;
        return a.depth > b.depth;
    }

    void annotate(e2gpu::TailTask& task) const {
        if (task.depth >= 253) {
            task.adaptiveDepth = 230;
            task.adaptiveNodeCap = 1000000000ULL;
        } else if (task.depth >= 252) {
            task.adaptiveDepth = 232;
            task.adaptiveNodeCap = 50000000ULL;
        } else if (task.depth >= 250) {
            task.adaptiveDepth = 234;
            task.adaptiveNodeCap = 5000000ULL;
        } else if (task.depth >= 248) {
            task.adaptiveDepth = 235;
            task.adaptiveNodeCap = 2000000ULL;
        }
        int running = 0;
        for (int depth = 0; depth < task.depth; ++depth) {
            if (task.placements[depth] == e2gpu::kInvalidPlacement) {
                task.sourceBreaks = targetBreakBudget_ + 1;
                task.adaptiveBreaks = targetBreakBudget_ + 1;
                return;
            }
            running += e2gpu::placementBreaks(task.placements[depth]);
            if (depth + 1 == task.adaptiveDepth) task.adaptiveBreaks = running;
        }
        task.sourceBreaks = running;
        if (task.adaptiveDepth == 0) task.adaptiveBreaks = running;
    }

    size_t queuedCountLocked() const {
        return directTasks_.size() + adaptiveTasks_.size();
    }

    bool queueAdaptiveLocked(e2gpu::TailTask task) {
        if (!adaptive_ || task.adaptiveDepth <= 0 ||
            task.adaptiveBreaks > targetBreakBudget_) {
            ++filteredAdaptive_;
            return false;
        }
        for (e2gpu::TailTask& queued : adaptiveTasks_) {
            if (queued.worker == task.worker && queued.attempt == task.attempt &&
                queued.depth == task.depth) {
                if (betterAdaptive(task, queued)) queued = std::move(task);
                ++dropped_;
                queueCv_.notify_all();
                return true;
            }
        }
        if (queuedCountLocked() >= queueCapacity_) {
            auto worst = std::max_element(
                adaptiveTasks_.begin(), adaptiveTasks_.end(), betterAdaptive);
            if (worst == adaptiveTasks_.end() || !betterAdaptive(task, *worst)) {
                ++dropped_;
                return false;
            }
            *worst = std::move(task);
            ++dropped_;
        } else {
            adaptiveTasks_.push_back(std::move(task));
        }
        ++adaptiveQueued_;
        queueCv_.notify_all();
        return true;
    }

    void runOne(const e2gpu::TailTask& task, int fixedDepth, uint64_t nodeCap,
                bool adaptiveCall, TailCompletion& completion, bool& found) {
        ++calls_;
        e2gpu::TailResult result = e2gpu::solveTailMrv(
            problem_, task, fixedDepth, nodeCap,
            e2gpu::kCells - fixedDepth <= 10, targetScore_, &stopRequested_);
        nodes_.fetch_add(result.nodes);
        if (result.capped) {
            if (adaptiveCall) ++adaptiveCapped_;
            else ++directCapped_;
        }
        if (result.score >= 0) {
            ++solved_;
            completion = TailCompletion{std::move(result), task, fixedDepth, adaptiveCall};
            found = true;
        }
    }

    void workerLoop() {
        for (;;) {
            e2gpu::TailTask task;
            bool adaptiveCall = false;
            {
                std::unique_lock<std::mutex> lock(queueMutex_);
                queueCv_.wait(lock, [this] {
                    return stopping_ || !directTasks_.empty() ||
                           (!adaptiveTasks_.empty() && adaptiveActive_ < adaptiveLimit_);
                });
                if (stopping_ && directTasks_.empty() && adaptiveTasks_.empty()) return;
                if (!directTasks_.empty()) {
                    auto best = std::min_element(
                        directTasks_.begin(), directTasks_.end(), betterDirect);
                    task = std::move(*best);
                    directTasks_.erase(best);
                } else if (!adaptiveTasks_.empty() && adaptiveActive_ < adaptiveLimit_) {
                    auto best = std::min_element(
                        adaptiveTasks_.begin(), adaptiveTasks_.end(), betterAdaptive);
                    task = std::move(*best);
                    adaptiveTasks_.erase(best);
                    ++adaptiveActive_;
                    adaptiveCall = true;
                } else {
                    continue;
                }
            }
            ++active_;
            TailCompletion completion;
            bool found = false;
            if (adaptiveCall) {
                runOne(task, task.adaptiveDepth, task.adaptiveNodeCap,
                       true, completion, found);
            } else {
                const uint64_t cap = task.depth < 250
                    ? earlyDirectNodeCap_ : directNodeCap_;
                runOne(task, task.depth, cap, false, completion, found);
                if (!found) {
                    std::lock_guard<std::mutex> lock(queueMutex_);
                    if (!stopping_) queueAdaptiveLocked(std::move(task));
                }
            }
            if (found) {
                std::lock_guard<std::mutex> lock(completionMutex_);
                completions_.push_back(std::move(completion));
            }
            if (adaptiveCall) {
                std::lock_guard<std::mutex> lock(queueMutex_);
                --adaptiveActive_;
                queueCv_.notify_all();
            }
            --active_;
        }
    }

    const e2gpu::Problem& problem_;
    size_t queueCapacity_;
    int minimumDepth_;
    int earlyMinHeadroom_;
    int firstMinHeadroom_;
    int targetScore_;
    int targetBreakBudget_;
    uint64_t directNodeCap_;
    uint64_t earlyDirectNodeCap_;
    bool adaptive_;
    int adaptiveLimit_;
    std::vector<std::thread> workers_;
    std::deque<e2gpu::TailTask> directTasks_;
    std::deque<e2gpu::TailTask> adaptiveTasks_;
    std::deque<TailCompletion> completions_;
    std::mutex queueMutex_;
    std::mutex completionMutex_;
    std::condition_variable queueCv_;
    bool stopping_ = false;
    int adaptiveActive_ = 0;
    std::atomic<uint64_t> submitted_{0};
    std::atomic<uint64_t> filtered_{0};
    std::atomic<uint64_t> filteredHeadroom_{0};
    std::atomic<uint64_t> filteredFirstHeadroom_{0};
    std::atomic<uint64_t> infeasibleDirect_{0};
    std::atomic<uint64_t> filteredAdaptive_{0};
    std::atomic<uint64_t> adaptiveQueued_{0};
    std::atomic<uint64_t> dropped_{0};
    std::atomic<uint64_t> calls_{0};
    std::atomic<uint64_t> nodes_{0};
    std::atomic<uint64_t> directCapped_{0};
    std::atomic<uint64_t> adaptiveCapped_{0};
    std::atomic<uint64_t> solved_{0};
    std::atomic<uint64_t> active_{0};
    std::atomic<bool> stopRequested_{false};
};

void freeStorage(DeviceStorage& d) {
    cudaFree(d.candidates);
    cudaFree(d.bucketOffsets);
    cudaFree(d.bucketMasks);
    cudaFree(d.placements);
    cudaFree(d.cursors);
    cudaFree(d.scalarMeta);
    cudaFree(d.used);
    cudaFree(d.states);
    cudaFree(d.stats);
    cudaFree(d.result);
    cudaFree(d.prefixes);
    cudaFree(d.prefixCount);
    cudaFree(d.prefixDropped);
    d = {};
}

} // namespace

int main(int argc, char** argv) {
    DeviceStorage device;
    try {
        // Supervisor and tee make stdout a pipe. Flush each complete status line
        // so a remote campaign log remains live without relying on TTY buffering.
        std::cout.setf(std::ios::unitbuf);
        Config cfg = parseArgs(argc, argv);
        const e2gpu::Problem problem = e2gpu::buildProblem(
            cfg.piecesPath, cfg.hintsPath, cfg.build);
        std::cout << "prepared " << problem.tableCount << " candidate tables, "
                  << problem.candidates.size() << " packed candidates ("
                  << std::fixed << std::setprecision(1)
                  << problem.candidates.size() * sizeof(uint32_t) / (1024.0 * 1024.0)
                  << " MiB), target " << problem.targetScore << "/480, "
                  << (problem.centerOnly ? "center-only" : "five-clue") << " mode, "
                  << (problem.allowRingBreaks ? "ring breaks enabled"
                                              : "Blackwood ring restriction")
                  << (problem.allowClueBreaks ? ", late-clue breaks enabled"
                                              : ", clue seams exact")
                  << '\n';
        if (cfg.prepareOnly) return 0;

        CUDA_CHECK(cudaSetDevice(cfg.device));
        cudaDeviceProp properties{};
        CUDA_CHECK(cudaGetDeviceProperties(&properties, cfg.device));
        if (properties.warpSize != 32)
            throw std::runtime_error("this solver requires CUDA warp size 32");
        int workers = 0;
        int blocks = 0;
        if (cfg.engine == "thread") {
            if (cfg.blocksPerSm == 0) cfg.blocksPerSm = 4;
            if (cfg.searches == 0)
                cfg.searches = properties.multiProcessorCount * cfg.blocksPerSm *
                               kScalarThreadsPerBlock;
            blocks = (cfg.searches + kScalarThreadsPerBlock - 1) /
                     kScalarThreadsPerBlock;
            // Full blocks keep the end-of-quantum warp reductions safe and make
            // the state arrays' coalesced stride a multiple of the warp size.
            cfg.searches = blocks * kScalarThreadsPerBlock;
            workers = cfg.searches;
        } else {
            if (cfg.blocksPerSm == 0) cfg.blocksPerSm = 2;
            if (cfg.warps == 0) cfg.warps = properties.multiProcessorCount *
                                             cfg.blocksPerSm * kWarpsPerBlock;
            blocks = (cfg.warps + kWarpsPerBlock - 1) / kWarpsPerBlock;
            workers = cfg.warps;
        }
        if (cfg.minSave < 0) cfg.minSave = problem.targetScore;
        if (cfg.tailTargetScore < 0) cfg.tailTargetScore = cfg.minSave;
        std::filesystem::create_directories(cfg.saveDir);
        const int resumeBest = readBestScore(cfg.saveDir);

        std::cout << "device " << cfg.device << ": " << properties.name << ", "
                  << properties.multiProcessorCount << " SMs; " << cfg.engine
                  << " engine launching " << workers << " DFS "
                  << (cfg.engine == "thread" ? "threads" : "warps") << " in "
                  << blocks << " blocks; resume best "
                  << resumeBest << ", min-save " << cfg.minSave << '\n';
        if (cfg.stopScore > 0 && resumeBest >= cfg.stopScore) {
            std::cout << "stop score " << cfg.stopScore
                      << " already satisfied by saved score " << resumeBest << '\n';
            return 0;
        }

        CUDA_CHECK(cudaMemcpyToSymbol(cSeqCell, problem.seqCell.data(),
                                      sizeof(problem.seqCell)));
        CUDA_CHECK(cudaMemcpyToSymbol(cFillIndex, problem.fillIndex.data(),
                                      sizeof(problem.fillIndex)));
        CUDA_CHECK(cudaMemcpyToSymbol(cCellTable, problem.cellTable.data(),
                                      sizeof(problem.cellTable)));
        CUDA_CHECK(cudaMemcpyToSymbol(cBreakBudget, problem.breakBudget.data(),
                                      sizeof(problem.breakBudget)));
        CUDA_CHECK(cudaMemcpyToSymbol(cHeuristicMin, problem.heuristicMin.data(),
                                      sizeof(problem.heuristicMin)));

        deviceAllocCopy(device.candidates, problem.candidates.data(),
                        problem.candidates.size());
        deviceAllocCopy(device.bucketOffsets, problem.bucketOffsets.data(),
                        problem.bucketOffsets.size());
        deviceAllocCopy(device.bucketMasks, problem.bucketMasks.data(),
                        problem.bucketMasks.size());
        deviceAllocCopy(device.placements, static_cast<const uint32_t*>(nullptr),
                        static_cast<size_t>(workers) * e2gpu::kCells);
        if (cfg.engine == "thread") {
            deviceAllocCopy(device.scalarMeta, static_cast<const uint32_t*>(nullptr),
                            static_cast<size_t>(workers) * e2gpu::kCells);
        } else {
            deviceAllocCopy(device.cursors, static_cast<const uint16_t*>(nullptr),
                            static_cast<size_t>(workers) * e2gpu::kCells);
        }
        deviceAllocCopy(device.used, static_cast<const uint32_t*>(nullptr),
                        static_cast<size_t>(workers) * 8);
        deviceAllocCopy(device.states, static_cast<const WarpState*>(nullptr), workers);
        deviceAllocCopy(device.stats, static_cast<const DeviceStats*>(nullptr), 1);
        deviceAllocCopy(device.result, static_cast<const DeviceResult*>(nullptr), 1);
        if (cfg.cpuTailThreads > 0) {
            deviceAllocCopy(device.prefixes, static_cast<const DevicePrefix*>(nullptr),
                            cfg.prefixCapacity);
            deviceAllocCopy(device.prefixCount, static_cast<const uint32_t*>(nullptr), 1);
            deviceAllocCopy(device.prefixDropped, static_cast<const uint32_t*>(nullptr), 1);
            CUDA_CHECK(cudaMemset(device.prefixCount, 0, sizeof(uint32_t)));
            CUDA_CHECK(cudaMemset(device.prefixDropped, 0, sizeof(uint32_t)));
        }
        CUDA_CHECK(cudaMemset(device.placements, 0xff,
                              sizeof(uint32_t) * static_cast<size_t>(workers) * e2gpu::kCells));
        if (cfg.engine == "thread") {
            CUDA_CHECK(cudaMemset(device.scalarMeta, 0,
                                  sizeof(uint32_t) * static_cast<size_t>(workers) *
                                      e2gpu::kCells));
        } else {
            CUDA_CHECK(cudaMemset(device.cursors, 0,
                                  sizeof(uint16_t) * static_cast<size_t>(workers) *
                                      e2gpu::kCells));
        }
        CUDA_CHECK(cudaMemset(device.used, 0,
                              sizeof(uint32_t) * static_cast<size_t>(workers) * 8));
        CUDA_CHECK(cudaMemset(device.states, 0, sizeof(WarpState) * workers));
        CUDA_CHECK(cudaMemset(device.stats, 0, sizeof(DeviceStats)));
        DeviceResult initialResult{};
        initialResult.bestScore = resumeBest;
        initialResult.boardScore = 0;
        CUDA_CHECK(cudaMemcpy(device.result, &initialResult, sizeof(initialResult),
                              cudaMemcpyHostToDevice));

        std::unique_ptr<CpuTailFarm> tailFarm;
        if (cfg.cpuTailThreads > 0) {
            tailFarm = std::make_unique<CpuTailFarm>(
                problem, cfg.cpuTailThreads, static_cast<size_t>(cfg.cpuTailQueue),
                cfg.tailMinDepth, cfg.tailFirstMinHeadroom,
                cfg.tailEarlyMinHeadroom, cfg.tailTargetScore,
                cfg.tailNodeCap, cfg.tailEarlyNodeCap, cfg.tailAdaptive);
            std::cout << "hybrid tail farm: " << cfg.cpuTailThreads
                      << " CPU threads, GPU prefixes at depth " << cfg.prefixDepth
                      << ", queue admission depth " << cfg.tailMinDepth << "+"
                      << ", first-tier headroom " << cfg.tailFirstMinHeadroom
                      << ", early headroom " << cfg.tailEarlyMinHeadroom
                      << ", exact target " << cfg.tailTargetScore << "/480"
                      << ", direct cap " << cfg.tailNodeCap
                      << ", depth-248 cap " << cfg.tailEarlyNodeCap
                      << (cfg.tailAdaptive ? ", adaptive rewind enabled" : "") << '\n';
        }

        std::signal(SIGINT, [](int) { gStop = 1; });
        std::signal(SIGTERM, [](int) { gStop = 1; });
        const auto started = std::chrono::steady_clock::now();
        auto lastReport = started;
        DeviceStats previous{};
        int lastSavedScore = resumeBest;
        uint64_t lastSeenResultVersion = 0;
        uint64_t devicePrefixDropped = 0;

        while (!gStop) {
            const auto beforeLaunch = std::chrono::steady_clock::now();
            if (cfg.seconds > 0 &&
                std::chrono::duration<double>(beforeLaunch - started).count() >= cfg.seconds)
                break;
            if (cfg.engine == "thread") {
                if (cfg.detailedStats) {
                    threadSearchKernel<true><<<blocks, kScalarThreadsPerBlock>>>(
                        device.candidates, device.bucketOffsets, device.bucketMasks,
                        device.placements,
                        device.scalarMeta, device.used, device.states, device.stats,
                        device.result, device.prefixes, device.prefixCount,
                        device.prefixDropped, cfg.prefixCapacity, cfg.prefixDepth,
                        cfg.searches, cfg.seed, cfg.launchSteps,
                        cfg.nodeCap, cfg.pruneNodes, cfg.pruneDepth, cfg.minSave);
                } else {
                    threadSearchKernel<false><<<blocks, kScalarThreadsPerBlock>>>(
                        device.candidates, device.bucketOffsets, device.bucketMasks,
                        device.placements,
                        device.scalarMeta, device.used, device.states, device.stats,
                        device.result, device.prefixes, device.prefixCount,
                        device.prefixDropped, cfg.prefixCapacity, cfg.prefixDepth,
                        cfg.searches, cfg.seed, cfg.launchSteps,
                        cfg.nodeCap, cfg.pruneNodes, cfg.pruneDepth, cfg.minSave);
                }
            } else {
                searchKernel<<<blocks, kThreadsPerBlock>>>(
                    device.candidates, device.bucketOffsets, device.placements,
                    device.cursors, device.used, device.states, device.stats,
                    device.result, cfg.warps, cfg.seed, cfg.launchSteps,
                    cfg.nodeCap, cfg.minSave);
            }
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());

            DeviceResult result{};
            CUDA_CHECK(cudaMemcpy(&result, device.result, sizeof(result),
                                  cudaMemcpyDeviceToHost));
            if (tailFarm) {
                uint32_t prefixCount = 0;
                uint32_t prefixDropped = 0;
                CUDA_CHECK(cudaMemcpy(&prefixCount, device.prefixCount, sizeof(prefixCount),
                                      cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&prefixDropped, device.prefixDropped,
                                      sizeof(prefixDropped), cudaMemcpyDeviceToHost));
                const uint32_t available = std::min(
                    prefixCount, static_cast<uint32_t>(cfg.prefixCapacity));
                if (available > 0) {
                    std::vector<DevicePrefix> prefixes(available);
                    CUDA_CHECK(cudaMemcpy(prefixes.data(), device.prefixes,
                                          sizeof(DevicePrefix) * available,
                                          cudaMemcpyDeviceToHost));
                    for (const DevicePrefix& prefix : prefixes) {
                        e2gpu::TailTask task;
                        std::copy(std::begin(prefix.placements),
                                  std::end(prefix.placements), task.placements.begin());
                        task.depth = prefix.depth;
                        task.worker = prefix.worker;
                        task.attempt = prefix.attempt;
                        tailFarm->enqueue(std::move(task));
                    }
                }
                devicePrefixDropped += prefixDropped;
                CUDA_CHECK(cudaMemset(device.prefixCount, 0, sizeof(uint32_t)));
                CUDA_CHECK(cudaMemset(device.prefixDropped, 0, sizeof(uint32_t)));

                TailCompletion completion;
                while (tailFarm->tryPop(completion)) {
                    DeviceResult tailResult{};
                    tailResult.bestScore = completion.result.score;
                    tailResult.boardScore = completion.result.score;
                    tailResult.winningWorker = completion.source.worker;
                    tailResult.attempt = completion.source.attempt;
                    std::copy(completion.result.placements.begin(),
                              completion.result.placements.end(),
                              std::begin(tailResult.placements));
                    if (tailResult.boardScore > lastSavedScore) {
                        std::cout << "CPU "
                                  << (completion.adaptive ? "ADAPTIVE" : "DIRECT")
                                  << " TAIL completion from GPU depth "
                                  << completion.source.depth << " (fixed "
                                  << completion.fixedDepth << ", "
                                  << completion.result.nodes << " tail nodes)\n";
                        saveVerifiedResult(problem, tailResult, cfg.saveDir);
                        lastSavedScore = tailResult.boardScore;
                    }
                    if (tailResult.bestScore > result.bestScore) {
                        result.bestScore = tailResult.bestScore;
                        void* bestAddress = reinterpret_cast<char*>(device.result) +
                                            offsetof(DeviceResult, bestScore);
                        CUDA_CHECK(cudaMemcpy(bestAddress, &result.bestScore,
                                              sizeof(result.bestScore),
                                              cudaMemcpyHostToDevice));
                    }
                }
            }
            if (result.version != lastSeenResultVersion &&
                result.boardScore >= cfg.minSave) {
                saveVerifiedResult(problem, result, cfg.saveDir);
                lastSeenResultVersion = result.version;
                lastSavedScore = std::max(lastSavedScore, result.boardScore);
            }
            if (cfg.stopScore > 0 && result.bestScore >= cfg.stopScore) {
                std::cout << "stop score " << cfg.stopScore
                          << " reached; ending campaign\n";
                break;
            }

            const auto now = std::chrono::steady_clock::now();
            if (std::chrono::duration<double>(now - lastReport).count() >= 10.0) {
                DeviceStats current{};
                CUDA_CHECK(cudaMemcpy(&current, device.stats, sizeof(current),
                                      cudaMemcpyDeviceToHost));
                const double dt = std::chrono::duration<double>(now - lastReport).count();
                std::cout << "steps " << std::fixed << std::setprecision(2)
                          << current.searchSteps / 1e9 << "B ("
                          << (current.searchSteps - previous.searchSteps) / dt / 1e6
                          << "M/s)";
                if (cfg.engine == "warp" || cfg.detailedStats)
                    std::cout << ", candidates " << current.candidateTests / 1e9
                              << "B (" << (current.candidateTests -
                                             previous.candidateTests) / dt / 1e9
                              << "G/s), placements " << current.placements / 1e9 << "B";
                std::cout << ", restarts " << current.restarts << ", completions "
                          << current.completions << ", maxDepth " << current.maxDepth
                          << ", best " << result.bestScore << ", funnel "
                          << current.funnel[0] << '/' << current.funnel[1] << '/'
                          << current.funnel[2] << '/' << current.funnel[3] << '/'
                          << current.funnel[4] << '/' << current.funnel[5] << '\n';
                if (tailFarm)
                    std::cout << "tail submitted " << tailFarm->submitted()
                              << ", filtered " << tailFarm->filtered()
                              << ", headroom-filtered "
                              << tailFarm->filteredHeadroom()
                              << ", first-headroom-filtered "
                              << tailFarm->filteredFirstHeadroom()
                              << ", direct-over-budget "
                              << tailFarm->infeasibleDirect()
                              << ", pending d/a " << tailFarm->directPending()
                              << '/' << tailFarm->adaptivePending()
                              << ", active " << tailFarm->active()
                              << " (adaptive " << tailFarm->adaptiveActive()
                              << '/' << tailFarm->adaptiveLimit() << ')'
                              << ", adaptive-queued " << tailFarm->adaptiveQueued()
                              << ", adaptive-filtered "
                              << tailFarm->filteredAdaptive()
                              << ", calls " << tailFarm->calls()
                              << ", nodes " << tailFarm->nodes() / 1e6 << "M"
                              << ", solved " << tailFarm->solved()
                              << ", capped d/a " << tailFarm->directCapped()
                              << '/' << tailFarm->adaptiveCapped()
                              << ", dropped "
                              << (tailFarm->dropped() + devicePrefixDropped) << '\n';
                previous = current;
                lastReport = now;
            }
        }

        if (tailFarm) tailFarm->stop();

        DeviceStats finalStats{};
        DeviceResult finalResult{};
        CUDA_CHECK(cudaMemcpy(&finalStats, device.stats, sizeof(finalStats),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&finalResult, device.result, sizeof(finalResult),
                              cudaMemcpyDeviceToHost));
        if (finalResult.version != lastSeenResultVersion &&
            finalResult.boardScore >= cfg.minSave)
            saveVerifiedResult(problem, finalResult, cfg.saveDir);
        const double elapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - started).count();
        std::cout << "FINAL after " << std::fixed << std::setprecision(1) << elapsed
                  << "s: " << finalStats.searchSteps / 1e9 << "B steps";
        if (cfg.engine == "warp" || cfg.detailedStats)
            std::cout << ", " << finalStats.candidateTests / 1e9
                      << "B candidate tests";
        std::cout << ", " << finalStats.restarts << " restarts, "
                  << finalStats.completions
                  << " completions, maxDepth " << finalStats.maxDepth << ", best "
                  << finalResult.bestScore << '\n';
        freeStorage(device);
        return 0;
    } catch (const std::exception& error) {
        freeStorage(device);
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
