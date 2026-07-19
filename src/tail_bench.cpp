// SPDX-License-Identifier: GPL-3.0-only

#include "core.hpp"
#include "hybrid_tail.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

e2gpu::TailTask loadPrefix(const e2gpu::Problem& problem, const std::string& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot open prefix: " + path);
    for (;;) {
        input >> std::ws;
        if (input.peek() != '#') break;
        std::string comment;
        std::getline(input, comment);
    }
    e2gpu::TailTask task;
    task.placements.fill(e2gpu::kInvalidPlacement);
    std::array<bool, e2gpu::kCells> present{};
    for (int topDownRow = 0; topDownRow < e2gpu::kBoardSide; ++topDownRow) {
        for (int col = 0; col < e2gpu::kBoardSide; ++col) {
            int piece = 0, rotation = 0;
            char slash = 0;
            if (!(input >> piece >> slash >> rotation) || slash != '/')
                throw std::runtime_error("malformed prefix board");
            if (piece == 0) continue;
            if (piece < 1 || piece > e2gpu::kCells || rotation < 0 || rotation > 3)
                throw std::runtime_error("invalid piece or rotation in prefix");
            const int cell = (15 - topDownRow) * e2gpu::kBoardSide + col;
            const int depth = problem.fillIndex[cell];
            const int pieceIndex = piece - 1;
            const int north = e2gpu::sideAfterRotation(
                problem.pieces[pieceIndex], rotation, 0);
            const int east = e2gpu::sideAfterRotation(
                problem.pieces[pieceIndex], rotation, 1);
            task.placements[depth] = e2gpu::packPlacement(
                pieceIndex, rotation, north, east, 0, problem.pieceHsc[pieceIndex]);
            present[depth] = true;
        }
    }
    while (task.depth < e2gpu::kCells && present[task.depth]) ++task.depth;
    for (int depth = task.depth; depth < e2gpu::kCells; ++depth)
        if (present[depth])
            throw std::runtime_error("prefix is not contiguous in solver fill order");
    return task;
}

void run(const e2gpu::Problem& problem, const e2gpu::TailTask& task,
         int fixedDepth, uint64_t nodeCap, int targetScore, bool trueMrv,
         const std::string& outputPath) {
    const auto started = std::chrono::steady_clock::now();
    const e2gpu::TailResult result = e2gpu::solveTailMrv(
        problem, task, fixedDepth, nodeCap, trueMrv, targetScore);
    const double elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count();
    std::cout << (trueMrv ? "true-mrv" : "neighbor-priority")
              << ": source depth " << task.depth << ", fixed " << fixedDepth
              << ", nodes " << result.nodes
              << ", seconds " << std::fixed << std::setprecision(6) << elapsed
              << ", nodes/s " << std::setprecision(2)
              << (elapsed > 0.0 ? result.nodes / elapsed : 0.0)
              << ", capped " << result.capped << ", score " << result.score << '\n';
    if (result.score >= targetScore && !outputPath.empty()) {
        std::string error;
        const int verified = e2gpu::verifyBoard(problem, result.placements, &error);
        if (verified != result.score)
            throw std::runtime_error("tail result failed verification: " + error);
        e2gpu::saveBoard(problem, result.placements, outputPath);
        std::cout << "verified " << verified << "/480 saved to " << outputPath << '\n';
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 8 && argc != 9) {
            std::cerr << "usage: " << argv[0]
                      << " PIECES HINTS PREFIX FIXED_DEPTH TARGET_SCORE NODE_CAP"
                         " neighbor|true|both [OUTPUT_BOARD]\n";
            return 2;
        }
        e2gpu::BuildOptions options;
        options.scheduleExplicit = true;
        options.maxCellBreaks = 2;
        options.heuristicScale = 0.97;
        options.breakSchedule =
            "192,197,201,206,211,216,221,225,229,233,237,239,241,244,246,250,254";
        const e2gpu::Problem problem = e2gpu::buildProblem(argv[1], argv[2], options);
        const e2gpu::TailTask task = loadPrefix(problem, argv[3]);
        const int fixedDepth = std::stoi(argv[4]);
        const int targetScore = std::stoi(argv[5]);
        const uint64_t nodeCap = std::stoull(argv[6]);
        const std::string mode = argv[7];
        const std::string outputPath = argc == 9 ? argv[8] : "";
        if (mode == "both" && !outputPath.empty())
            throw std::runtime_error("OUTPUT_BOARD requires neighbor or true mode");
        if (mode == "neighbor" || mode == "both")
            run(problem, task, fixedDepth, nodeCap, targetScore, false, outputPath);
        if (mode == "true" || mode == "both")
            run(problem, task, fixedDepth, nodeCap, targetScore, true, outputPath);
        if (mode != "neighbor" && mode != "true" && mode != "both")
            throw std::runtime_error("mode must be neighbor, true, or both");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
