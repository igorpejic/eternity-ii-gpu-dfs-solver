// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace e2gpu {

constexpr int kBoardSide = 16;
constexpr int kCells = 256;
constexpr int kColors = 23;
constexpr int kKeys = kColors * kColors;
constexpr int kHscValues = 5;
constexpr int kBreakValues = 3;
constexpr int kBuckets = kHscValues * kBreakValues;
constexpr int kBucketOffsets = kBuckets + 1;
constexpr int kMaxHeurDepth = 160;
constexpr uint32_t kInvalidPlacement = 0xffffffffu;

struct Piece {
    uint8_t n = 0;
    uint8_t e = 0;
    uint8_t s = 0;
    uint8_t w = 0;
};

struct Hint {
    int piece = 0;       // 1-based
    int tdRow = 0;
    int tdCol = 0;
    int rotation = 0;
};

struct BuildOptions {
    int maxCellBreaks = 1;
    double heuristicScale = -1.0;  // negative selects the Blackwood mode default
    std::vector<int> heuristicColors = {13, 16, 10};
    std::string breakSchedule;     // empty + scheduleExplicit means exact mode
    bool scheduleExplicit = false;
    bool allowRingBreaks = false;  // widen beyond Blackwood's ring-color rule
    bool allowClueBreaks = false;  // permit budgeted W/S mismatches at late clues
};

// All vectors are directly uploadable to CUDA. Candidate buckets are laid out as
// break count ascending, then heuristic-side count descending.
struct Problem {
    std::array<Piece, kCells> pieces{};
    std::vector<Hint> hints;
    std::array<uint8_t, kCells> pieceClass{}; // 0 middle, 1 side, 2 corner
    std::array<uint8_t, kCells> pieceHsc{};
    std::array<uint16_t, kCells> seqCell{};   // solve depth -> bottom-up cell
    std::array<uint16_t, kCells> fillIndex{}; // bottom-up cell -> solve depth
    std::array<uint16_t, kCells> cellTable{};
    std::array<uint8_t, kCells> breakBudget{};
    std::array<uint8_t, kCells> heuristicMin{};
    std::vector<uint32_t> candidates;
    std::vector<uint32_t> bucketOffsets;
    // Non-empty eligible bucket bits for every table/key/(break limit,min HSC).
    std::vector<uint16_t> bucketMasks;
    int tableCount = 0;
    int firstBreakDepth = kCells;
    int targetScore = 480;
    bool centerOnly = false;
    bool allowRingBreaks = false;
    bool allowClueBreaks = false;
    double heuristicScale = 1.0;
};

uint8_t sideAfterRotation(const Piece& piece, int rotation, int face);

// Placement bit layout: piece index [0,7], rotation [8,9], north [10,14],
// east [15,19], local break count [20,21], HSC [22,24].
uint32_t packPlacement(int pieceIndex, int rotation, int north, int east,
                       int breakCount, int hsc);
int placementPieceIndex(uint32_t placement);
int placementRotation(uint32_t placement);
int placementNorth(uint32_t placement);
int placementEast(uint32_t placement);
int placementBreaks(uint32_t placement);
int placementHsc(uint32_t placement);

std::array<Piece, kCells> loadPieces(const std::string& path);
std::vector<Hint> loadHints(const std::string& path);
Problem buildProblem(const std::string& piecesPath, const std::string& hintsPath,
                     const BuildOptions& options);

// Throws on malformed tables. This is intentionally independent from the CUDA
// kernel and is used by the host-only test target.
void validateProblem(const Problem& problem);

// `placementsByDepth` is the kernel's solve-order stack. Returns -1 when the
// board is structurally invalid, otherwise the number of matched internal seams.
int verifyBoard(const Problem& problem,
                const std::array<uint32_t, kCells>& placementsByDepth,
                std::string* error = nullptr);

void saveBoard(const Problem& problem,
               const std::array<uint32_t, kCells>& placementsByDepth,
               const std::string& path);

} // namespace e2gpu
