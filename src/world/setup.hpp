// World set-up (docs/IMPLEMENTATION.md section 6): trees, lairs and predators.
#pragma once
#include <vector>

#include "core/config.hpp"
#include "core/rng.hpp"
#include "world/state.hpp"

namespace bt {

// Place T trees by rejection with TREE_PLACEMENT draws (global tick 0), sort them
// row-major (by y, then x), assign indices, and fill each with F fruit.
void place_trees(const Config& c, const Rng& rng, Snapshot& s);

// The lair cells: L evenly spaced positions on the clockwise edge walk from (0, 0).
std::vector<std::pair<int, int>> lair_cells(const Config& c);

// Predator j starts at lair j mod L, not eating, with no patrol tree.
void place_predators(const Config& c, Snapshot& s);

}  // namespace bt
