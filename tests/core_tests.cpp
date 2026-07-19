// SPDX-License-Identifier: GPL-3.0-only

#include "core.hpp"
#include "hybrid_tail.hpp"

#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error("test failed: " + message);
}

int hintDepth(const e2gpu::Problem& problem, int piece) {
    for (const e2gpu::Hint& hint : problem.hints) {
        if (hint.piece == piece) {
            const int cell = (15 - hint.tdRow) * 16 + hint.tdCol;
            return problem.fillIndex[cell];
        }
    }
    return -1;
}

uint32_t cellKeyCandidates(const e2gpu::Problem& problem, int cell, int key) {
    const int table = problem.cellTable[cell];
    const size_t base = (static_cast<size_t>(table) * e2gpu::kKeys + key) *
                        e2gpu::kBucketOffsets;
    return problem.bucketOffsets[base + e2gpu::kBuckets] -
           problem.bucketOffsets[base];
}

std::array<uint32_t, e2gpu::kCells> loadBoard(const e2gpu::Problem& problem,
                                               const std::string& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot open tail fixture: " + path);
    std::array<uint32_t, e2gpu::kCells> placements{};
    placements.fill(e2gpu::kInvalidPlacement);
    for (int topDownRow = 0; topDownRow < e2gpu::kBoardSide; ++topDownRow) {
        for (int col = 0; col < e2gpu::kBoardSide; ++col) {
            int piece = 0, rotation = 0;
            char slash = 0;
            if (!(input >> piece >> slash >> rotation) || slash != '/')
                throw std::runtime_error("malformed tail fixture");
            const int cell = (15 - topDownRow) * 16 + col;
            const int pi = piece - 1;
            const int north = e2gpu::sideAfterRotation(problem.pieces[pi], rotation, 0);
            const int east = e2gpu::sideAfterRotation(problem.pieces[pi], rotation, 1);
            placements[problem.fillIndex[cell]] = e2gpu::packPlacement(
                pi, rotation, north, east, 0, problem.pieceHsc[pi]);
        }
    }
    return placements;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 5) {
            std::cerr << "usage: " << argv[0]
                      << " <256pieces.txt> <five-hints.txt> <center-hint.txt>"
                         " <clued-board.txt>\n";
            return 2;
        }

        const e2gpu::Piece asymmetric{1, 2, 3, 4};
        require(e2gpu::sideAfterRotation(asymmetric, 1, 0) == 4,
                "clockwise rotation maps west to north");
        const uint32_t packed = e2gpu::packPlacement(255, 3, 22, 17, 2, 4);
        require(e2gpu::placementPieceIndex(packed) == 255, "packed piece index");
        require(e2gpu::placementRotation(packed) == 3, "packed rotation");
        require(e2gpu::placementNorth(packed) == 22, "packed north");
        require(e2gpu::placementEast(packed) == 17, "packed east");
        require(e2gpu::placementBreaks(packed) == 2, "packed break count");
        require(e2gpu::placementHsc(packed) == 4, "packed HSC");

        e2gpu::BuildOptions fullOptions;
        const e2gpu::Problem full = e2gpu::buildProblem(argv[1], argv[2], fullOptions);
        require(!full.centerOnly, "five hints select clued mode");
        require(full.tableCount == 23, "five hints create 8 generic + 15 special tables");
        require(full.targetScore == 461, "default clued break schedule targets 461");
        require(full.firstBreakDepth == 177, "default clued first break");
        require(hintDepth(full, 181) == 8, "corner clue is exposed at depth 8");
        require(hintDepth(full, 249) == 45, "piece 249 clue depth");
        require(hintDepth(full, 139) == 119, "center clue depth");
        require(hintDepth(full, 208) == 188, "piece 208 clue depth");
        require(hintDepth(full, 255) == 247, "piece 255 clue depth");

        e2gpu::BuildOptions ringOptions;
        ringOptions.allowRingBreaks = true;
        const e2gpu::Problem ringWide =
            e2gpu::buildProblem(argv[1], argv[2], ringOptions);
        require(ringWide.allowRingBreaks, "ring-break widening is recorded");
        require(ringWide.candidates.size() > full.candidates.size(),
                "allowing ring breaks strictly widens the candidate space");

        e2gpu::BuildOptions clueOptions;
        clueOptions.allowRingBreaks = true;
        clueOptions.allowClueBreaks = true;
        const e2gpu::Problem clueWide =
            e2gpu::buildProblem(argv[1], argv[2], clueOptions);
        require(clueWide.allowClueBreaks, "late-clue widening is recorded");
        const int clueCell = (15 - 2) * 16 + 13;
        const e2gpu::Piece& cluePiece = clueWide.pieces[254];
        const int clueWest = e2gpu::sideAfterRotation(cluePiece, 3, 3);
        const int clueSouth = e2gpu::sideAfterRotation(cluePiece, 3, 2);
        const int mismatchedKey = ((clueWest + 1) % e2gpu::kColors) *
                                  e2gpu::kColors + clueSouth;
        require(cellKeyCandidates(ringWide, clueCell, mismatchedKey) == 0,
                "strict clue table rejects a mismatched west seam");
        require(cellKeyCandidates(clueWide, clueCell, mismatchedKey) == 1,
                "late-clue table admits its fixed piece with one mismatch");

        e2gpu::BuildOptions centerOptions;
        const e2gpu::Problem center = e2gpu::buildProblem(argv[1], argv[3], centerOptions);
        require(center.centerOnly, "single mandatory hint selects center mode");
        require(center.tableCount == 11, "one hint creates 8 generic + 3 special tables");
        require(center.targetScore == 470, "default center break schedule targets 470");
        require(center.firstBreakDepth == 201, "default center first break");
        require(hintDepth(center, 139) == 119, "raster center clue depth");

        e2gpu::BuildOptions tailOptions;
        tailOptions.scheduleExplicit = true;
        tailOptions.maxCellBreaks = 2;
        tailOptions.heuristicScale = 0.97;
        tailOptions.breakSchedule =
            "192,197,201,206,211,216,221,225,229,233,237,239,241,244,246,250,254";
        const e2gpu::Problem tailProblem =
            e2gpu::buildProblem(argv[1], argv[2], tailOptions);
        e2gpu::TailTask tailTask;
        tailTask.placements = loadBoard(tailProblem, argv[4]);
        tailTask.depth = 252;
        require(e2gpu::verifyBoard(tailProblem, tailTask.placements) == 463,
                "tail fixture is a valid five-clue 463 board");
        const e2gpu::TailResult tail =
            e2gpu::solveTailMrv(tailProblem, tailTask, 252, 100000);
        require(tail.score >= 463, "exact MRV tail completes a known clued prefix");
        require(e2gpu::verifyBoard(tailProblem, tail.placements) == tail.score,
                "exact MRV tail result passes the independent verifier");
        e2gpu::TailTask completedTask = tailTask;
        completedTask.depth = e2gpu::kCells;
        const e2gpu::TailResult rejected463 = e2gpu::solveTailMrv(
            tailProblem, completedTask, e2gpu::kCells, 1, false, 465);
        require(rejected463.score < 0,
                "a 465-target tail rejects a complete verified 463 board");

        e2gpu::BuildOptions exactOptions;
        exactOptions.scheduleExplicit = true;
        exactOptions.breakSchedule.clear();
        exactOptions.maxCellBreaks = 2;
        const e2gpu::Problem exact = e2gpu::buildProblem(argv[1], argv[3], exactOptions);
        require(exact.targetScore == 480, "empty explicit schedule selects exact mode");
        require(exact.firstBreakDepth == 256, "exact mode has no break depth");

        std::cout << "core tests passed: full=" << full.candidates.size()
                  << " candidates, center=" << center.candidates.size()
                  << ", exact=" << exact.candidates.size() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
