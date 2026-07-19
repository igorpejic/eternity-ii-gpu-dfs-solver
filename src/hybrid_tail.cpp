// SPDX-License-Identifier: GPL-3.0-only

#include "hybrid_tail.hpp"

#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <vector>

namespace e2gpu {
namespace {

constexpr int kDirections = 4;
constexpr int kDr[kDirections] = {1, 0, -1, 0};
constexpr int kDc[kDirections] = {0, 1, 0, -1};

struct Candidate {
    uint32_t placement = kInvalidPlacement;
    uint8_t addedBreaks = 0;
};

struct TailState {
    const Problem& problem;
    std::array<uint32_t, kCells> byDepth;
    std::array<uint32_t, kCells> byCell;
    std::array<bool, kCells> used{};
    std::array<bool, kCells> isCluePiece{};
    std::array<int16_t, kCells> cluePiece{};
    std::array<int8_t, kCells> clueRotation{};
    std::vector<int> cells;
    uint64_t nodes = 0;
    uint64_t nodeCap = 0;
    int budget = 0;
    int solvedScore = -1;
    bool capped = false;
    bool trueMrv = false;
    const std::atomic<bool>* stop = nullptr;

    explicit TailState(const Problem& p) : problem(p) {
        byDepth.fill(kInvalidPlacement);
        byCell.fill(kInvalidPlacement);
        cluePiece.fill(-1);
        clueRotation.fill(-1);
    }
};

int face(const Problem& problem, uint32_t placement, int direction) {
    return sideAfterRotation(problem.pieces[placementPieceIndex(placement)],
                             placementRotation(placement), direction);
}

bool frameOk(const Problem& problem, int cell, int piece, int rotation) {
    const int row = cell >> 4;
    const int col = cell & 15;
    const bool north = sideAfterRotation(problem.pieces[piece], rotation, 0) == 0;
    const bool east = sideAfterRotation(problem.pieces[piece], rotation, 1) == 0;
    const bool south = sideAfterRotation(problem.pieces[piece], rotation, 2) == 0;
    const bool west = sideAfterRotation(problem.pieces[piece], rotation, 3) == 0;
    return north == (row == 15) && east == (col == 15) &&
           south == (row == 0) && west == (col == 0);
}

int addedBreaks(const TailState& state, int cell, uint32_t placement) {
    const int row = cell >> 4;
    const int col = cell & 15;
    int added = 0;
    for (int direction = 0; direction < kDirections; ++direction) {
        const int rr = row + kDr[direction];
        const int cc = col + kDc[direction];
        if (rr < 0 || rr >= kBoardSide || cc < 0 || cc >= kBoardSide) continue;
        const uint32_t other = state.byCell[rr * kBoardSide + cc];
        if (other != kInvalidPlacement &&
            face(state.problem, placement, direction) !=
                face(state.problem, other, (direction + 2) & 3))
            ++added;
    }
    return added;
}

bool candidateAllowed(const TailState& state, int cell, int piece, int rotation,
                      int running, Candidate* candidate) {
    if (state.used[piece]) return false;
    const int requiredPiece = state.cluePiece[cell];
    if (requiredPiece >= 0 && requiredPiece != piece) return false;
    if (state.isCluePiece[piece] && requiredPiece != piece) return false;
    if (requiredPiece >= 0 && state.clueRotation[cell] != rotation) return false;
    if (!frameOk(state.problem, cell, piece, rotation)) return false;

    const int north = sideAfterRotation(state.problem.pieces[piece], rotation, 0);
    const int east = sideAfterRotation(state.problem.pieces[piece], rotation, 1);
    const uint32_t placement = packPlacement(piece, rotation, north, east, 0,
                                             state.problem.pieceHsc[piece]);
    const int added = addedBreaks(state, cell, placement);
    if (running + added > state.budget) return false;
    if (candidate) {
        candidate->placement = placement;
        candidate->addedBreaks = static_cast<uint8_t>(added);
    }
    return true;
}

int determinedNeighbours(const TailState& state, int cell) {
    const int row = cell >> 4;
    const int col = cell & 15;
    int determined = 0;
    for (int direction = 0; direction < kDirections; ++direction) {
        const int rr = row + kDr[direction];
        const int cc = col + kDc[direction];
        if (rr < 0 || rr >= kBoardSide || cc < 0 || cc >= kBoardSide ||
            state.byCell[rr * kBoardSide + cc] != kInvalidPlacement)
            ++determined;
    }
    return determined;
}

int domainSize(const TailState& state, int cell, int running) {
    int domain = 0;
    for (int piece = 0; piece < kCells; ++piece) {
        if (state.used[piece]) continue;
        for (int rotation = 0; rotation < 4; ++rotation)
            domain += candidateAllowed(state, cell, piece, rotation, running, nullptr);
    }
    return domain;
}

bool tailDfs(TailState& state, int level, int running) {
    if (running > state.budget) return false;
    if (state.stop && state.stop->load(std::memory_order_relaxed)) return false;
    if (state.nodes >= state.nodeCap) {
        state.capped = true;
        return false;
    }
    ++state.nodes;
    if (level == static_cast<int>(state.cells.size())) {
        std::string error;
        const int score = verifyBoard(state.problem, state.byDepth, &error);
        if (score >= 480 - state.budget) {
            state.solvedScore = score;
            return true;
        }
        return false;
    }

    int selectedCell = -1;
    int bestDomain = INT_MAX;
    int bestDetermined = -1;
    for (const int cell : state.cells) {
        if (state.byCell[cell] != kInvalidPlacement) continue;
        const int determined = determinedNeighbours(state, cell);
        int domain = INT_MAX;
        if (state.trueMrv) {
            domain = domainSize(state, cell, running);
            if (domain == 0) return false;
        }
        if ((!state.trueMrv && determined > bestDetermined) ||
            (state.trueMrv &&
             (domain < bestDomain ||
              (domain == bestDomain && determined > bestDetermined)))) {
            selectedCell = cell;
            bestDomain = domain;
            bestDetermined = determined;
        }
    }
    if (selectedCell < 0) return false;

    std::array<Candidate, kCells * 4> candidates{};
    int candidateCount = 0;
    for (int piece = 0; piece < kCells; ++piece) {
        if (state.used[piece]) continue;
        for (int rotation = 0; rotation < 4; ++rotation) {
            Candidate candidate;
            if (candidateAllowed(state, selectedCell, piece, rotation, running,
                                 &candidate))
                candidates[candidateCount++] = candidate;
        }
    }
    std::stable_sort(candidates.begin(), candidates.begin() + candidateCount,
                     [](const Candidate& a, const Candidate& b) {
                         return a.addedBreaks < b.addedBreaks;
                     });

    const int solveDepth = state.problem.fillIndex[selectedCell];
    for (int i = 0; i < candidateCount; ++i) {
        const Candidate candidate = candidates[i];
        const int piece = placementPieceIndex(candidate.placement);
        state.byCell[selectedCell] = candidate.placement;
        state.byDepth[solveDepth] = candidate.placement;
        state.used[piece] = true;
        if (tailDfs(state, level + 1, running + candidate.addedBreaks)) return true;
        state.used[piece] = false;
        state.byDepth[solveDepth] = kInvalidPlacement;
        state.byCell[selectedCell] = kInvalidPlacement;
        if (state.capped) return false;
    }
    return false;
}

int fixedBreaks(const TailState& state, int fixedDepth) {
    int breaks = 0;
    for (int depth = 0; depth < fixedDepth; ++depth) {
        const int cell = state.problem.seqCell[depth];
        const int row = cell >> 4;
        const int col = cell & 15;
        const uint32_t placement = state.byCell[cell];
        if (col > 0) {
            const uint32_t west = state.byCell[cell - 1];
            if (west != kInvalidPlacement &&
                face(state.problem, placement, 3) != face(state.problem, west, 1))
                ++breaks;
        }
        if (row > 0) {
            const uint32_t south = state.byCell[cell - 16];
            if (south != kInvalidPlacement &&
                face(state.problem, placement, 2) != face(state.problem, south, 0))
                ++breaks;
        }
    }
    return breaks;
}

} // namespace

TailResult solveTailMrv(const Problem& problem, const TailTask& task,
                        int fixedDepth, uint64_t nodeCap, bool trueMrv,
                        int targetScore,
                        const std::atomic<bool>* stop) {
    TailResult result;
    result.placements = task.placements;
    if (fixedDepth < 1 || fixedDepth > task.depth || task.depth > kCells || nodeCap == 0)
        return result;

    TailState state(problem);
    state.byDepth = task.placements;
    state.nodeCap = nodeCap;
    if (targetScore < 0) targetScore = problem.targetScore;
    if (targetScore < 0 || targetScore > 480) return result;
    state.budget = 480 - targetScore;
    state.trueMrv = trueMrv;
    state.stop = stop;
    for (const Hint& hint : problem.hints) {
        const int cell = (15 - hint.tdRow) * kBoardSide + hint.tdCol;
        state.cluePiece[cell] = static_cast<int16_t>(hint.piece - 1);
        state.clueRotation[cell] = static_cast<int8_t>(hint.rotation);
        state.isCluePiece[hint.piece - 1] = true;
    }
    for (int depth = 0; depth < fixedDepth; ++depth) {
        const uint32_t placement = task.placements[depth];
        if (placement == kInvalidPlacement) return result;
        const int piece = placementPieceIndex(placement);
        if (piece < 0 || piece >= kCells || state.used[piece]) return result;
        state.used[piece] = true;
        state.byCell[problem.seqCell[depth]] = placement;
    }
    for (int depth = fixedDepth; depth < kCells; ++depth) {
        state.byDepth[depth] = kInvalidPlacement;
        state.cells.push_back(problem.seqCell[depth]);
    }

    const int running = fixedBreaks(state, fixedDepth);
    if (running <= state.budget) tailDfs(state, 0, running);
    result.placements = state.byDepth;
    result.score = state.solvedScore;
    result.nodes = state.nodes;
    result.capped = state.capped;
    return result;
}

} // namespace e2gpu
