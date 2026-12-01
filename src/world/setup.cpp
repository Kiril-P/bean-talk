#include "world/setup.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>

#include "world/grid.hpp"

namespace bt {

void refill_trees(const Config& c, const Rng& layout_rng, int day, Snapshot& s) {
    std::fill(s.fruit.begin(), s.fruit.end(), c.fruit_per_tree);
    std::fill(s.emptied.begin(), s.emptied.end(), 0);
    if (!c.uneven_fruit || c.fruit_per_tree == 1 || c.tree_count == 1) return;

    std::vector<int> order(s.fruit.size());
    std::iota(order.begin(), order.end(), 0);
    layout_rng.shuffle(order, WORLD, uint32_t(day), TREE_FRUIT_REFILL);
    for (size_t i = 0; i + 1 < order.size(); i += 2) {
        s.fruit[order[i]] = 1;
        s.fruit[order[i + 1]] = tree_capacity(c);
    }
}

void place_trees(const Config& c, const Rng& rng, Snapshot& s, int day) {
    const int W = c.width, city = W / 2;
    // Every cell that could hold a tree; a guard so an impossible config fails instead of
    // looping forever.
    long eligible = 0;
    for (int y = 1; y <= W - 2; ++y)
        for (int x = 1; x <= W - 2; ++x)
            if (cheb(x, y, city, city) >= c.tree_min_city_distance) ++eligible;
    if (eligible < c.tree_count)
        throw std::runtime_error("cannot place " + std::to_string(c.tree_count) +
                                 " trees: only " + std::to_string(eligible) + " cells qualify");

    std::vector<uint8_t> taken(size_t(W) * size_t(W), 0);
    std::vector<std::pair<int, int>> cells;  // (y, x) so a plain sort is row-major
    uint32_t attempt = 0;
    while (int(cells.size()) < c.tree_count) {
        const int x = int(rng.uniform(WORLD, 0, TREE_PLACEMENT, 2 * attempt) * W);
        const int y = int(rng.uniform(WORLD, 0, TREE_PLACEMENT, 2 * attempt + 1) * W);
        ++attempt;
        if (x < 1 || y < 1 || x > W - 2 || y > W - 2) continue;
        if (cheb(x, y, city, city) < c.tree_min_city_distance) continue;
        uint8_t& t = taken[size_t(y) * size_t(W) + size_t(x)];
        if (t) continue;
        t = 1;
        cells.push_back(std::make_pair(y, x));
    }
    std::sort(cells.begin(), cells.end());
    for (size_t i = 0; i < cells.size(); ++i) {
        s.ty[i] = cells[i].first;
        s.tx[i] = cells[i].second;
    }
    refill_trees(c, rng, day, s);
}

std::vector<std::pair<int, int>> lair_cells(const Config& c) {
    const int W = c.width;
    // The edge walk: top (x = 0 .. W-1, y = 0), down the right side, back along the
    // bottom, up the left side: 4(W - 1) cells.
    std::vector<std::pair<int, int>> edge;
    for (int x = 0; x <= W - 1; ++x) edge.push_back(std::make_pair(x, 0));
    for (int y = 1; y <= W - 1; ++y) edge.push_back(std::make_pair(W - 1, y));
    for (int x = W - 2; x >= 0; --x) edge.push_back(std::make_pair(x, W - 1));
    for (int y = W - 2; y >= 1; --y) edge.push_back(std::make_pair(0, y));
    const long n = long(edge.size());  // 4(W - 1)
    std::vector<std::pair<int, int>> lairs;
    for (int i = 0; i < c.lair_count; ++i) {
        // floor((i + 0.5) x 4(W - 1) / L), in exact integer arithmetic:
        // (2i + 1) x n / (2L).
        const long pos = (2L * i + 1) * n / (2L * c.lair_count);
        lairs.push_back(edge[size_t(pos)]);
    }
    return lairs;
}

void place_predators(const Config& c, Snapshot& s) {
    const std::vector<std::pair<int, int>> lairs = lair_cells(c);
    for (int j = 0; j < c.pred_start_count; ++j) {
        const std::pair<int, int>& l = lairs[size_t(j % c.lair_count)];
        s.px[size_t(j)] = l.first;
        s.py[size_t(j)] = l.second;
        s.eating[size_t(j)] = 0;
        s.patrol_tree[size_t(j)] = -1;
        s.patrol_left[size_t(j)] = 0;
        s.ring_index[size_t(j)] = -1;
        s.patrol_k[size_t(j)] = 0;
    }
}

}  // namespace bt
