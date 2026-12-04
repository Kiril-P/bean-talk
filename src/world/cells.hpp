// The cell grid (parallel.sensing = grid, docs/IMPLEMENTATION.md sections 9 and 20.3).
//
// Every cell of the W x W map lists the items standing on it, sorted by index (a counting
// sort that keeps index order). Sensing then looks only at the cells within reach instead of
// every bean, tree and predator on the map. It must give exactly the same inputs as the
// naive all-pairs scan (test T3): the same candidates, sorted the same way, with the same
// lottery draws.
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

namespace bt {

struct CellIndex {
    int W = 0;
    std::vector<int> start;  // [W * W + 1] offsets into items
    std::vector<int> items;  // item indices, sorted by (cell, index)

    // Items 0 .. n-1 at (x[i], y[i]); those with alive[i] == 0 are left out (alive may be
    // null: everything counts).
    void build(int width, int n, const int32_t* x, const int32_t* y, const uint8_t* alive) {
        W = width;
        const size_t cells = size_t(W) * size_t(W);
        start.assign(cells + 1, 0);
        for (int i = 0; i < n; ++i)
            if (!alive || alive[i]) ++start[size_t(y[i]) * size_t(W) + size_t(x[i]) + 1];
        for (size_t k = 0; k < cells; ++k) start[k + 1] += start[k];
        items.resize(size_t(start[cells]));
        std::vector<int> fill(start.begin(), start.end() - 1);
        for (int i = 0; i < n; ++i)
            if (!alive || alive[i])
                items[size_t(fill[size_t(y[i]) * size_t(W) + size_t(x[i])]++)] = i;
    }

    const int* begin(int x, int y) const {
        return items.data() + start[size_t(y) * size_t(W) + size_t(x)];
    }
    const int* end(int x, int y) const {
        return items.data() + start[size_t(y) * size_t(W) + size_t(x) + 1];
    }
    int count(int x, int y) const {
        const size_t k = size_t(y) * size_t(W) + size_t(x);
        return start[k + 1] - start[k];
    }
};

// What grid sensing reads, rebuilt from S_t every tick (trees once: they never move).
struct SenseGrid {
    CellIndex beans, predators;
    std::vector<int> tree_at;  // [W * W]: the tree on that cell, or -1
};

}  // namespace bt
