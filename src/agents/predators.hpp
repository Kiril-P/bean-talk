// Predators (docs/IMPLEMENTATION.md section 15): a fixed, deterministic behaviour tree
// (eat, chase the loneliest visible bean, patrol a tree) and the catch rules.
#pragma once
#include <cstdint>
#include <vector>

#include "core/config.hpp"
#include "core/rng.hpp"
#include "world/cells.hpp"
#include "world/state.hpp"

namespace bt {

// Decide (from S) and move predator q, writing its new position and state into N.
// Returns this tick's chase target (a bean index), or -1. With `beans` (the cell grid of
// S's alive beans) only nearby cells are read; the result is identical.
int predator_step(const Config& c, const Snapshot& S, Snapshot& N, int q, uint32_t gtick,
                  const Rng& rng, const CellIndex* beans = nullptr);

// The patrol ring of a tree: cells at Chebyshev distance exactly r, inside the map and
// not the City, clockwise from the top-left corner (x - r, y - r), top edge first.
void patrol_ring(const Config& c, int tx, int ty, int city,
                 std::vector<std::pair<int, int>>& ring);

// Catches (tick step 7) on the new positions in N. Returns the caught beans' indices
// (sorted). Sets the caught beans dead in N and the winners' eating counters.
// With `moved` (the cell grid of N's alive beans after the move) only nearby cells are
// read; each predator's choice is independent, so they run on `threads` threads.
std::vector<int> resolve_catches(const Config& c, const Snapshot& S, Snapshot& N,
                                 const std::vector<int>& chase, uint32_t gtick, const Rng& rng,
                                 const CellIndex* moved = nullptr, int threads = 1);

}  // namespace bt
