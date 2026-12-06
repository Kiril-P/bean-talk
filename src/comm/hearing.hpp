// The hearing rule (docs/IMPLEMENTATION.md section 9), one rule everywhere: the nearest
// N other alive beans within talk range R, ties at the cut-off filled by Pick m with
// LISTEN_DRAW draws (entity = the listener).
#pragma once
#include <vector>

#include "core/config.hpp"
#include "core/rng.hpp"
#include "world/cells.hpp"
#include "world/state.hpp"

namespace bt {

// Writes up to c.heard_beans bean indices into `out`, in input-slot order: by distance,
// beans at the same distance by index, and beans tied at the cut-off in draw order.
// Returns how many were written. `work` is per-thread scratch.
int hear_naive(const Snapshot& s, const Config& c, int listener, uint32_t gtick,
               const Rng& rng, int* out, std::vector<std::pair<int, int>>& work,
               std::vector<int>& tied);

// Per-thread scratch for hear_grid.
struct HearScratch {
    std::vector<std::pair<const int*, const int*>> spans;
    std::vector<int> ring, near, tied;
    std::vector<std::pair<int, int>> touched;
};

// The same rule as hear_naive, reading only the cells within talk range: counts beans ring
// by ring (Chebyshev distance 0, 1, ...) to find the cut-off distance, and draws the tied
// places with the same Pick m draws. A crowd at the cut-off (every bean in the City at
// dawn) is never copied out: the drawn positions are looked up in the cells' sorted lists.
int hear_grid(const Snapshot& s, const Config& c, const CellIndex& cells, int listener,
              uint32_t gtick, const Rng& rng, int* out, HearScratch& hs);

}  // namespace bt
