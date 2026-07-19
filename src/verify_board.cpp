// SPDX-License-Identifier: GPL-3.0-only

#include "core.hpp"

#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

std::array<uint32_t, e2gpu::kCells> loadBoard(
    const e2gpu::Problem& problem, const std::string& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot open board: " + path);

    std::array<uint32_t, e2gpu::kCells> placements{};
    placements.fill(e2gpu::kInvalidPlacement);
    for (int topDownRow = 0; topDownRow < e2gpu::kBoardSide; ++topDownRow) {
        for (int col = 0; col < e2gpu::kBoardSide; ++col) {
            int piece = 0;
            int rotation = 0;
            char slash = 0;
            if (!(input >> piece >> slash >> rotation) || slash != '/')
                throw std::runtime_error("malformed board at row " +
                                         std::to_string(topDownRow));
            if (piece < 1 || piece > e2gpu::kCells ||
                rotation < 0 || rotation > 3)
                throw std::runtime_error("piece or rotation is out of range");

            const int pieceIndex = piece - 1;
            const int cell = (15 - topDownRow) * e2gpu::kBoardSide + col;
            const int depth = problem.fillIndex[cell];
            const int north = e2gpu::sideAfterRotation(
                problem.pieces[pieceIndex], rotation, 0);
            const int east = e2gpu::sideAfterRotation(
                problem.pieces[pieceIndex], rotation, 1);
            placements[depth] = e2gpu::packPlacement(
                pieceIndex, rotation, north, east, 0,
                problem.pieceHsc[pieceIndex]);
        }
    }

    std::string trailing;
    if (input >> trailing)
        throw std::runtime_error("board contains data after the 16x16 grid");
    return placements;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 4 && argc != 5) {
            std::cerr << "usage: " << argv[0]
                      << " PIECES HINTS BOARD [EXPECTED_SCORE]\n";
            return 2;
        }

        e2gpu::BuildOptions options;
        const e2gpu::Problem problem = e2gpu::buildProblem(argv[1], argv[2], options);
        const auto placements = loadBoard(problem, argv[3]);
        std::string error;
        const int score = e2gpu::verifyBoard(problem, placements, &error);
        if (score < 0) {
            std::cerr << "invalid board: " << error << '\n';
            return 1;
        }
        if (argc == 5 && score != std::stoi(argv[4])) {
            std::cerr << "score mismatch: expected " << argv[4]
                      << ", independently computed " << score << "/480\n";
            return 1;
        }

        std::cout << "verified " << score << "/480 (" << 480 - score
                  << " mismatched internal seams), frame and clues valid\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
