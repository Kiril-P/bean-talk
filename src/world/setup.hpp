// World set-up (docs/IMPLEMENTATION.md section 6): trees, lairs and predators.
#pragma once
#include <vector>

#include "core/config.hpp"
#include "core/rng.hpp"
#include "world/state.hpp"

namespace bt {

// Place T trees by rejection with TREE_PLACEMENT draws (global tick 0), sort them
// row-major (by y, then x), assign indices and refill for the requested morning.
void place_trees(const Config& c, const Rng& layout_rng, Snapshot& s, int day = 0);

// Restore the whole daily stock. Stock depends only on the layout seed and morning.
void refill_trees(const Config& c, const Rng& layout_rng, int day, Snapshot& s);

inline int tree_capacity(const Config& c) {
    return c.uneven_fruit && c.tree_count > 1 ? c.fruit_per_tree + (c.fruit_per_tree - 1)
                                              : c.fruit_per_tree;
}

// The lair cells: L evenly spaced positions on the clockwise edge walk from (0, 0).
std::vector<std::pair<int, int>> lair_cells(const Config& c);

// Predator j starts at lair j mod L, not eating, with no patrol tree.
void place_predators(const Config& c, Snapshot& s);

}  // namespace bt
