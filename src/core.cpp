// SPDX-License-Identifier: GPL-3.0-only

#include "core.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace e2gpu {
namespace {

constexpr const char* kDefaultFullBreaks =
    "177,182,187,192,197,201,206,211,216,221,225,229,233,237,239,241,244,250,253";
constexpr const char* kDefaultCenterBreaks =
    "201,206,211,216,221,225,229,233,237,239";

constexpr bool kRingColor[kColors] = {
    false, true, false, false, false, true, false, false, false, true,
    false, false, false, true, false, false, false, true, false, false,
    false, false, false};

// Rows are top-down physical rows and values are solve depths. The GPU uses the
// resulting depth -> bottom-up cell mapping, exactly as blackwood/bw.cpp does.
constexpr int kOrderClued[kBoardSide][kBoardSide] = {
    {196,197,198,199,200,205,210,215,220,225,230,235,243,249,254,255},
    {191,192,193,194,195,204,209,214,219,224,229,234,242,248,252,253},
    {186,187,188,189,190,203,208,213,218,223,228,233,241,247,250,251},
    {181,182,183,184,185,202,207,212,217,222,227,232,240,244,245,246},
    {176,177,178,179,180,201,206,211,216,221,226,231,236,237,238,239},
    {160,161,162,163,164,165,166,167,168,169,170,171,172,173,174,175},
    {144,145,146,147,148,149,150,151,152,153,154,155,156,157,158,159},
    {128,129,130,131,132,133,134,135,136,137,138,139,140,141,142,143},
    {112,113,114,115,116,117,118,119,120,121,122,123,124,125,126,127},
    { 96, 97, 98, 99,100,101,102,103,104,105,106,107,108,109,110,111},
    { 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95},
    { 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79},
    { 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63},
    {  6,  7,  8, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47},
    {  3,  4,  5, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34},
    {  0,  1,  2,  9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21}};

constexpr int kOrderRaster[kBoardSide][kBoardSide] = {
    {196,197,198,199,200,205,210,215,220,225,230,235,243,249,254,255},
    {191,192,193,194,195,204,209,214,219,224,229,234,242,248,252,253},
    {186,187,188,189,190,203,208,213,218,223,228,233,241,247,250,251},
    {181,182,183,184,185,202,207,212,217,222,227,232,240,244,245,246},
    {176,177,178,179,180,201,206,211,216,221,226,231,236,237,238,239},
    {160,161,162,163,164,165,166,167,168,169,170,171,172,173,174,175},
    {144,145,146,147,148,149,150,151,152,153,154,155,156,157,158,159},
    {128,129,130,131,132,133,134,135,136,137,138,139,140,141,142,143},
    {112,113,114,115,116,117,118,119,120,121,122,123,124,125,126,127},
    { 96, 97, 98, 99,100,101,102,103,104,105,106,107,108,109,110,111},
    { 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95},
    { 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79},
    { 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63},
    { 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47},
    { 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31},
    {  0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15}};

struct HostTable {
    std::array<std::vector<uint32_t>, kKeys * kBuckets> bucket;
};

uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

int bucketFor(int breakCount, int hsc) {
    return breakCount * kHscValues + (4 - hsc);
}

std::vector<int> parseBreaks(const std::string& text) {
    std::string copy = text;
    std::replace(copy.begin(), copy.end(), ',', ' ');
    std::istringstream input(copy);
    std::vector<int> result;
    int value = 0;
    while (input >> value) result.push_back(value);
    if (!input.eof()) throw std::runtime_error("invalid break schedule: " + text);
    return result;
}

void enumeratePiece(HostTable& table, const Problem& p, int pieceIndex,
                    int rotationFilter, int maxBreaks, int requiredNorth = -1,
                    int requiredEast = -1) {
    const Piece& piece = p.pieces[pieceIndex];
    for (int rotation = 0; rotation < 4; ++rotation) {
        if (rotationFilter >= 0 && rotation != rotationFilter) continue;
        const int north = sideAfterRotation(piece, rotation, 0);
        const int east = sideAfterRotation(piece, rotation, 1);
        const int south = sideAfterRotation(piece, rotation, 2);
        const int west = sideAfterRotation(piece, rotation, 3);
        if (requiredNorth >= 0 && north != requiredNorth) continue;
        if (requiredEast >= 0 && east != requiredEast) continue;

        for (int wantedWest = 0; wantedWest < kColors; ++wantedWest) {
            for (int wantedSouth = 0; wantedSouth < kColors; ++wantedSouth) {
                int breaks = 0;
                bool ringBreak = false;
                if (west != wantedWest) {
                    ++breaks;
                    ringBreak = ringBreak || kRingColor[west];
                }
                if (south != wantedSouth) {
                    ++breaks;
                    ringBreak = ringBreak || kRingColor[south];
                }
                if (breaks > maxBreaks || (ringBreak && !p.allowRingBreaks)) continue;
                const int key = wantedWest * kColors + wantedSouth;
                const int hsc = p.pieceHsc[pieceIndex];
                table.bucket[key * kBuckets + bucketFor(breaks, hsc)].push_back(
                    packPlacement(pieceIndex, rotation, north, east, breaks, hsc));
            }
        }
    }
}

void setError(std::string* error, const std::string& message) {
    if (error) *error = message;
}

} // namespace

uint8_t sideAfterRotation(const Piece& piece, int rotation, int face) {
    const uint8_t canonical[4] = {piece.n, piece.e, piece.s, piece.w};
    return canonical[(face - rotation + 8) & 3];
}

uint32_t packPlacement(int pieceIndex, int rotation, int north, int east,
                       int breakCount, int hsc) {
    return static_cast<uint32_t>(pieceIndex) |
           (static_cast<uint32_t>(rotation) << 8) |
           (static_cast<uint32_t>(north) << 10) |
           (static_cast<uint32_t>(east) << 15) |
           (static_cast<uint32_t>(breakCount) << 20) |
           (static_cast<uint32_t>(hsc) << 22);
}

int placementPieceIndex(uint32_t p) { return static_cast<int>(p & 0xffu); }
int placementRotation(uint32_t p) { return static_cast<int>((p >> 8) & 3u); }
int placementNorth(uint32_t p) { return static_cast<int>((p >> 10) & 31u); }
int placementEast(uint32_t p) { return static_cast<int>((p >> 15) & 31u); }
int placementBreaks(uint32_t p) { return static_cast<int>((p >> 20) & 3u); }
int placementHsc(uint32_t p) { return static_cast<int>((p >> 22) & 7u); }

std::array<Piece, kCells> loadPieces(const std::string& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot open pieces file: " + path);
    std::array<Piece, kCells> pieces{};
    int top = 0, bottom = 0, left = 0, right = 0;
    int count = 0;
    while (input >> top >> bottom >> left >> right) {
        if (count >= kCells) throw std::runtime_error("pieces file has more than 256 rows");
        for (int color : {top, bottom, left, right})
            if (color < 0 || color >= kColors)
                throw std::runtime_error("piece color is outside 0..22");
        pieces[count++] = Piece{static_cast<uint8_t>(top), static_cast<uint8_t>(right),
                                static_cast<uint8_t>(bottom), static_cast<uint8_t>(left)};
    }
    if (count != kCells)
        throw std::runtime_error("expected 256 pieces, got " + std::to_string(count));
    return pieces;
}

std::vector<Hint> loadHints(const std::string& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot open hints file: " + path);
    std::vector<Hint> hints;
    std::string line;
    while (std::getline(input, line)) {
        const auto first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos || line[first] == '#') continue;
        Hint hint;
        std::istringstream row(line);
        if (!(row >> hint.piece >> hint.tdRow >> hint.tdCol >> hint.rotation))
            throw std::runtime_error("malformed hint line: " + line);
        std::string extra;
        if (row >> extra) throw std::runtime_error("extra text on hint line: " + line);
        hints.push_back(hint);
    }
    if (hints.empty() || hints.size() > 5)
        throw std::runtime_error("expected 1..5 hints, got " + std::to_string(hints.size()));
    return hints;
}

Problem buildProblem(const std::string& piecesPath, const std::string& hintsPath,
                     const BuildOptions& options) {
    if (options.maxCellBreaks < 1 || options.maxCellBreaks > 2)
        throw std::runtime_error("maxCellBreaks must be 1 or 2");
    if (options.heuristicColors.empty())
        throw std::runtime_error("at least one heuristic color is required");
    std::array<bool, kColors> seenHeuristicColor{};
    for (int color : options.heuristicColors) {
        if (color <= 0 || color >= kColors)
            throw std::runtime_error("heuristic colors must be in 1..22");
        if (seenHeuristicColor[color])
            throw std::runtime_error("duplicate heuristic colors are not allowed");
        seenHeuristicColor[color] = true;
    }

    Problem p;
    p.allowRingBreaks = options.allowRingBreaks;
    p.allowClueBreaks = options.allowClueBreaks;
    p.pieces = loadPieces(piecesPath);
    p.hints = loadHints(hintsPath);

    int classCounts[3] = {};
    for (int i = 0; i < kCells; ++i) {
        const Piece& piece = p.pieces[i];
        const int greys = (piece.n == 0) + (piece.e == 0) +
                          (piece.s == 0) + (piece.w == 0);
        if (greys > 2) throw std::runtime_error("piece has more than two frame edges");
        p.pieceClass[i] = static_cast<uint8_t>(greys == 2 ? 2 : greys == 1 ? 1 : 0);
        ++classCounts[p.pieceClass[i]];
    }
    if (classCounts[0] != 196 || classCounts[1] != 56 || classCounts[2] != 4)
        throw std::runtime_error("expected 196 middle, 56 side, and 4 corner pieces");

    std::array<bool, kCells> isClue{};
    bool haveMandatoryCenter = false;
    for (const Hint& hint : p.hints) {
        if (hint.piece < 1 || hint.piece > kCells || hint.tdRow < 0 ||
            hint.tdRow >= kBoardSide || hint.tdCol < 0 || hint.tdCol >= kBoardSide ||
            hint.rotation < 0 || hint.rotation > 3)
            throw std::runtime_error("hint value outside its valid range");
        const int pi = hint.piece - 1;
        if (p.pieceClass[pi] != 0) throw std::runtime_error("hint piece is not interior");
        if (isClue[pi]) throw std::runtime_error("duplicate hint piece");
        isClue[pi] = true;
        haveMandatoryCenter = haveMandatoryCenter || (hint.tdRow == 8 && hint.tdCol == 7);
    }
    p.centerOnly = p.hints.size() == 1;
    if (p.centerOnly && !haveMandatoryCenter)
        throw std::runtime_error("one-clue mode requires the mandatory hint at td(8,7)");

    double selectedEdges = 0.0;
    double blackwoodEdges = 0.0;
    for (int i = 0; i < kCells; ++i) {
        int hsc = 0;
        for (int color : options.heuristicColors) {
            const Piece& q = p.pieces[i];
            hsc += (q.n == color) + (q.e == color) + (q.s == color) + (q.w == color);
        }
        p.pieceHsc[i] = static_cast<uint8_t>(hsc);
        selectedEdges += hsc;
        for (int color : {13, 16, 10}) {
            const Piece& q = p.pieces[i];
            blackwoodEdges += (q.n == color) + (q.e == color) +
                              (q.s == color) + (q.w == color);
        }
    }
    p.heuristicScale = options.heuristicScale < 0.0
        ? (p.centerOnly ? 1.0 : 0.97) : options.heuristicScale;
    if (p.heuristicScale <= 0.0) throw std::runtime_error("heuristicScale must be positive");

    const int (*order)[kBoardSide] = p.centerOnly ? kOrderRaster : kOrderClued;
    std::array<bool, kCells> seenDepth{};
    for (int tdRow = 0; tdRow < kBoardSide; ++tdRow) {
        for (int col = 0; col < kBoardSide; ++col) {
            const int depth = order[tdRow][col];
            if (depth < 0 || depth >= kCells || seenDepth[depth])
                throw std::runtime_error("fill order is not a permutation");
            seenDepth[depth] = true;
            const int buRow = 15 - tdRow;
            const int cell = buRow * kBoardSide + col;
            p.seqCell[depth] = static_cast<uint16_t>(cell);
            p.fillIndex[cell] = static_cast<uint16_t>(depth);
        }
    }
    for (int depth = 0; depth < kCells; ++depth) {
        const int cell = p.seqCell[depth];
        const int row = cell >> 4;
        const int col = cell & 15;
        if (col && p.fillIndex[cell - 1] >= depth)
            throw std::runtime_error("fill order does not place west first");
        if (row && p.fillIndex[cell - 16] >= depth)
            throw std::runtime_error("fill order does not place south first");
    }

    const std::string schedule = options.scheduleExplicit
        ? options.breakSchedule
        : (p.centerOnly ? kDefaultCenterBreaks : kDefaultFullBreaks);
    std::vector<int> breaks = parseBreaks(schedule);
    std::sort(breaks.begin(), breaks.end());
    if (std::adjacent_find(breaks.begin(), breaks.end()) != breaks.end())
        throw std::runtime_error("duplicate break depths are not allowed");
    p.firstBreakDepth = breaks.empty() ? kCells : breaks.front();
    if (p.firstBreakDepth <= kMaxHeurDepth)
        throw std::runtime_error("first break must be after heuristic depth 160");
    int cumulative = 0;
    size_t nextBreak = 0;
    for (int depth = 0; depth < kCells; ++depth) {
        if (nextBreak < breaks.size() && breaks[nextBreak] == depth) {
            ++cumulative;
            ++nextBreak;
        }
        p.breakBudget[depth] = static_cast<uint8_t>(cumulative);
    }
    if (nextBreak != breaks.size()) throw std::runtime_error("break depth outside 0..255");
    for (int depth : breaks) {
        const int cell = p.seqCell[depth];
        const int row = cell >> 4;
        const int col = cell & 15;
        if (row == 0 || col == 0 || (row == 15 && (col == 0 || col == 15)))
            throw std::runtime_error("break depth targets a no-break frame cell");
        for (const Hint& hint : p.hints) {
            const int hintCell = (15 - hint.tdRow) * 16 + hint.tdCol;
            if (cell == hintCell) throw std::runtime_error("break depth targets a hint cell");
        }
    }
    p.targetScore = 480 - static_cast<int>(breaks.size());

    for (int depth = 0; depth < kCells; ++depth) {
        double v = 0.0;
        if (depth <= 16) v = 0.0;
        else if (depth <= 26) v = (depth - 16) * 2.8;
        else if (depth <= 56) v = (depth - 26) * 1.43333 + 28.0;
        else if (depth <= 76) v = (depth - 56) * 0.9 + 71.0;
        else if (depth <= 102) v = (depth - 76) * 0.6538 + 89.0;
        else if (depth <= kMaxHeurDepth) v = (depth - 102) / 4.4615 + 106.0;
        p.heuristicMin[depth] = static_cast<uint8_t>(
            v * p.heuristicScale * (selectedEdges / blackwoodEdges));
    }

    std::vector<HostTable> tables(8);
    enum GenericTable { Corners, Left, Bottom, Top, RightExact, RightBreak,
                        MiddleExact, MiddleBreak };
    for (int pieceIndex = 0; pieceIndex < kCells; ++pieceIndex) {
        if (p.pieceClass[pieceIndex] == 2) {
            enumeratePiece(tables[Corners], p, pieceIndex, -1, 0);
        } else if (p.pieceClass[pieceIndex] == 1) {
            for (int rotation = 0; rotation < 4; ++rotation) {
                const Piece& q = p.pieces[pieceIndex];
                if (sideAfterRotation(q, rotation, 2) == 0)
                    enumeratePiece(tables[Bottom], p, pieceIndex, rotation, 0);
                if (sideAfterRotation(q, rotation, 3) == 0)
                    enumeratePiece(tables[Left], p, pieceIndex, rotation, 0);
                if (sideAfterRotation(q, rotation, 0) == 0)
                    enumeratePiece(tables[Top], p, pieceIndex, rotation, options.maxCellBreaks);
                if (sideAfterRotation(q, rotation, 1) == 0) {
                    enumeratePiece(tables[RightExact], p, pieceIndex, rotation, 0);
                    enumeratePiece(tables[RightBreak], p, pieceIndex, rotation,
                                   options.maxCellBreaks);
                }
            }
        } else if (!isClue[pieceIndex]) {
            enumeratePiece(tables[MiddleExact], p, pieceIndex, -1, 0);
            enumeratePiece(tables[MiddleBreak], p, pieceIndex, -1,
                           options.maxCellBreaks);
        }
    }

    for (int cell = 0; cell < kCells; ++cell) {
        const int row = cell >> 4;
        const int col = cell & 15;
        const bool late = p.fillIndex[cell] >= p.firstBreakDepth;
        int table = MiddleExact;
        // Unlike bw.cpp, the GPU initializes depth zero through this same lookup
        // table instead of a separate T.corners access.
        if (row == 0) table = (col == 0 || col == 15) ? Corners : Bottom;
        else if (row == 15) table = (col == 0 || col == 15) ? Corners : Top;
        else if (col == 0) table = Left;
        else if (col == 15) table = late ? RightBreak : RightExact;
        else table = late ? MiddleBreak : MiddleExact;
        p.cellTable[cell] = static_cast<uint16_t>(table);
    }

    tables.reserve(8 + p.hints.size() * 3);
    for (const Hint& hint : p.hints) {
        const int pieceIndex = hint.piece - 1;
        const int cell = (15 - hint.tdRow) * 16 + hint.tdCol;
        const Piece& clue = p.pieces[pieceIndex];
        const int clueW = sideAfterRotation(clue, hint.rotation, 3);
        const int clueS = sideAfterRotation(clue, hint.rotation, 2);
        const bool clueBreaks = p.allowClueBreaks &&
                                p.fillIndex[cell] >= p.firstBreakDepth;

        tables.emplace_back();
        enumeratePiece(tables.back(), p, pieceIndex, hint.rotation,
                       clueBreaks ? options.maxCellBreaks : 0);
        p.cellTable[cell] = static_cast<uint16_t>(tables.size() - 1);

        if (!clueBreaks) {
            const int westCell = cell - 1;
            const bool westLate = p.fillIndex[westCell] >= p.firstBreakDepth;
            tables.emplace_back();
            for (int pi = 0; pi < kCells; ++pi)
                if (p.pieceClass[pi] == 0 && !isClue[pi])
                    enumeratePiece(tables.back(), p, pi, -1,
                                   westLate ? options.maxCellBreaks : 0, -1, clueW);
            p.cellTable[westCell] = static_cast<uint16_t>(tables.size() - 1);

            const int southCell = cell - 16;
            const bool southLate = p.fillIndex[southCell] >= p.firstBreakDepth;
            tables.emplace_back();
            for (int pi = 0; pi < kCells; ++pi)
                if (p.pieceClass[pi] == 0 && !isClue[pi])
                    enumeratePiece(tables.back(), p, pi, -1,
                                   southLate ? options.maxCellBreaks : 0, clueS, -1);
            p.cellTable[southCell] = static_cast<uint16_t>(tables.size() - 1);
        }
    }

    p.tableCount = static_cast<int>(tables.size());
    p.bucketOffsets.reserve(static_cast<size_t>(p.tableCount) * kKeys * kBucketOffsets);
    for (int table = 0; table < p.tableCount; ++table) {
        for (int key = 0; key < kKeys; ++key) {
            for (int bucket = 0; bucket < kBuckets; ++bucket) {
                p.bucketOffsets.push_back(static_cast<uint32_t>(p.candidates.size()));
                auto& values = tables[table].bucket[key * kBuckets + bucket];
                std::sort(values.begin(), values.end(), [=](uint32_t a, uint32_t b) {
                    return mix64(a ^ (static_cast<uint64_t>(table) << 40) ^
                                 (static_cast<uint64_t>(key) << 20) ^ bucket) <
                           mix64(b ^ (static_cast<uint64_t>(table) << 40) ^
                                 (static_cast<uint64_t>(key) << 20) ^ bucket);
                });
                p.candidates.insert(p.candidates.end(), values.begin(), values.end());
            }
            p.bucketOffsets.push_back(static_cast<uint32_t>(p.candidates.size()));
        }
    }

    p.bucketMasks.reserve(static_cast<size_t>(p.tableCount) * kKeys *
                          kBreakValues * kHscValues);
    for (int table = 0; table < p.tableCount; ++table) {
        for (int key = 0; key < kKeys; ++key) {
            const size_t base = (static_cast<size_t>(table) * kKeys + key) *
                                kBucketOffsets;
            for (int allowed = 0; allowed < kBreakValues; ++allowed) {
                for (int minHsc = 0; minHsc < kHscValues; ++minHsc) {
                    uint16_t mask = 0;
                    for (int bucket = 0; bucket < kBuckets; ++bucket) {
                        const int breakCount = bucket / kHscValues;
                        const int hsc = 4 - (bucket % kHscValues);
                        if (breakCount <= allowed && hsc >= minHsc &&
                            p.bucketOffsets[base + bucket] !=
                                p.bucketOffsets[base + bucket + 1])
                            mask |= static_cast<uint16_t>(1u << bucket);
                    }
                    p.bucketMasks.push_back(mask);
                }
            }
        }
    }

    validateProblem(p);
    return p;
}

void validateProblem(const Problem& p) {
    if (p.tableCount <= 0) throw std::runtime_error("problem has no candidate tables");
    const size_t expectedOffsets = static_cast<size_t>(p.tableCount) * kKeys * kBucketOffsets;
    if (p.bucketOffsets.size() != expectedOffsets)
        throw std::runtime_error("candidate offset table has the wrong size");
    if (!p.bucketOffsets.empty() && p.bucketOffsets.back() != p.candidates.size())
        throw std::runtime_error("candidate offsets do not cover the candidate pool");
    const size_t expectedMasks = static_cast<size_t>(p.tableCount) * kKeys *
                                 kBreakValues * kHscValues;
    if (p.bucketMasks.size() != expectedMasks)
        throw std::runtime_error("candidate bucket-mask table has the wrong size");
    for (int table = 0; table < p.tableCount; ++table) {
        for (int key = 0; key < kKeys; ++key) {
            const size_t base = (static_cast<size_t>(table) * kKeys + key) * kBucketOffsets;
            for (int bucket = 0; bucket < kBuckets; ++bucket) {
                const uint32_t lo = p.bucketOffsets[base + bucket];
                const uint32_t hi = p.bucketOffsets[base + bucket + 1];
                if (lo > hi || hi > p.candidates.size())
                    throw std::runtime_error("candidate bucket offsets are not monotonic");
                if (hi - lo > 1023)
                    throw std::runtime_error("candidate bucket exceeds GPU cursor capacity");
                const int expectedBreaks = bucket / kHscValues;
                const int expectedHsc = 4 - (bucket % kHscValues);
                for (uint32_t i = lo; i < hi; ++i) {
                    const uint32_t candidate = p.candidates[i];
                    const int pieceIndex = placementPieceIndex(candidate);
                    const int rotation = placementRotation(candidate);
                    if (pieceIndex < 0 || pieceIndex >= kCells ||
                        placementBreaks(candidate) != expectedBreaks ||
                        placementHsc(candidate) != expectedHsc)
                        throw std::runtime_error("candidate is in the wrong bucket");
                    const Piece& piece = p.pieces[pieceIndex];
                    const int north = sideAfterRotation(piece, rotation, 0);
                    const int east = sideAfterRotation(piece, rotation, 1);
                    const int south = sideAfterRotation(piece, rotation, 2);
                    const int west = sideAfterRotation(piece, rotation, 3);
                    const int wantedWest = key / kColors;
                    const int wantedSouth = key % kColors;
                    const int actualBreaks = (west != wantedWest) + (south != wantedSouth);
                    const bool ringBreak = (west != wantedWest && kRingColor[west]) ||
                                           (south != wantedSouth && kRingColor[south]);
                    if (placementNorth(candidate) != north ||
                        placementEast(candidate) != east ||
                        placementHsc(candidate) != p.pieceHsc[pieceIndex] ||
                        actualBreaks != expectedBreaks ||
                        (ringBreak && !p.allowRingBreaks))
                        throw std::runtime_error("candidate contents do not match its key");
                }
            }
        }
    }
    for (int cell = 0; cell < kCells; ++cell)
        if (p.cellTable[cell] >= p.tableCount)
            throw std::runtime_error("cell refers to an invalid table");

    for (const Hint& hint : p.hints) {
        const int cell = (15 - hint.tdRow) * 16 + hint.tdCol;
        const Piece& piece = p.pieces[hint.piece - 1];
        const int key = sideAfterRotation(piece, hint.rotation, 3) * kColors +
                        sideAfterRotation(piece, hint.rotation, 2);
        const int table = p.cellTable[cell];
        const size_t base = (static_cast<size_t>(table) * kKeys + key) * kBucketOffsets;
        uint32_t count = 0;
        for (int bucket = 0; bucket < kBuckets; ++bucket)
            count += p.bucketOffsets[base + bucket + 1] - p.bucketOffsets[base + bucket];
        if (count != 1) throw std::runtime_error("hint table is not a singleton at its key");
    }
}

int verifyBoard(const Problem& p,
                const std::array<uint32_t, kCells>& placementsByDepth,
                std::string* error) {
    std::array<uint32_t, kCells> board{};
    std::array<bool, kCells> used{};
    for (int depth = 0; depth < kCells; ++depth) {
        const uint32_t placement = placementsByDepth[depth];
        if (placement == kInvalidPlacement) {
            setError(error, "board contains an empty placement at solve depth " +
                            std::to_string(depth));
            return -1;
        }
        const int pi = placementPieceIndex(placement);
        if (pi < 0 || pi >= kCells || used[pi]) {
            setError(error, "board reuses a piece");
            return -1;
        }
        used[pi] = true;
        board[p.seqCell[depth]] = placement;
    }

    auto face = [&](uint32_t placement, int direction) {
        return static_cast<int>(sideAfterRotation(
            p.pieces[placementPieceIndex(placement)], placementRotation(placement), direction));
    };
    for (int row = 0; row < kBoardSide; ++row) {
        for (int col = 0; col < kBoardSide; ++col) {
            const uint32_t placement = board[row * 16 + col];
            if ((row == 0 && face(placement, 2) != 0) ||
                (row == 15 && face(placement, 0) != 0) ||
                (col == 0 && face(placement, 3) != 0) ||
                (col == 15 && face(placement, 1) != 0)) {
                setError(error, "board has an invalid frame edge");
                return -1;
            }
        }
    }
    for (const Hint& hint : p.hints) {
        const uint32_t placement = board[(15 - hint.tdRow) * 16 + hint.tdCol];
        if (placementPieceIndex(placement) != hint.piece - 1 ||
            placementRotation(placement) != hint.rotation) {
            setError(error, "board moves or rotates a required hint");
            return -1;
        }
    }

    int score = 0;
    for (int row = 0; row < kBoardSide; ++row) {
        for (int col = 0; col < kBoardSide; ++col) {
            const int cell = row * 16 + col;
            if (col < 15 && face(board[cell], 1) == face(board[cell + 1], 3)) ++score;
            if (row < 15 && face(board[cell], 0) == face(board[cell + 16], 2)) ++score;
        }
    }
    return score;
}

void saveBoard(const Problem& p,
               const std::array<uint32_t, kCells>& placementsByDepth,
               const std::string& path) {
    std::array<uint32_t, kCells> board{};
    for (int depth = 0; depth < kCells; ++depth)
        board[p.seqCell[depth]] = placementsByDepth[depth];
    std::ofstream output(path);
    if (!output) throw std::runtime_error("cannot create board file: " + path);
    for (int tdRow = 0; tdRow < kBoardSide; ++tdRow) {
        const int buRow = 15 - tdRow;
        for (int col = 0; col < kBoardSide; ++col) {
            const uint32_t placement = board[buRow * 16 + col];
            if (col) output << ' ';
            output << placementPieceIndex(placement) + 1 << '/'
                   << placementRotation(placement);
        }
        output << '\n';
    }
    if (!output) throw std::runtime_error("failed while writing board file: " + path);
}

} // namespace e2gpu
