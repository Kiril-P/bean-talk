// The hearing rule (docs/IMPLEMENTATION.md section 9), one rule everywhere: the nearest
// N other alive beans within talk range R, ties at the cut-off filled by Pick m with
// LISTEN_DRAW draws (entity = the listener).
#pragma once
#include <vector>

#include "core/config.hpp"
#include "core/rng.hpp"
#include "world/state.hpp"

namespace bt {

// Writes up to c.heard_beans bean indices into `out`, in input-slot order: by distance,
// beans at the same distance by index, and beans tied at the cut-off in draw order.
// Returns how many were written. `work` is per-thread scratch.
int hear_naive(const Snapshot& s, const Config& c, int listener, uint32_t gtick,
               const Rng& rng, int* out, std::vector<std::pair<int, int>>& work,
               std::vector<int>& tied);

}  // namespace bt
