// Beans: sensing and input encoding (sections 9, 10), action sampling and decoding
// (section 12), movement (section 13). Everything reads the snapshot S_t.
#pragma once
#include <cstdint>
#include <vector>

#include "core/config.hpp"
#include "core/ids.hpp"
#include "comm/hearing.hpp"
#include "core/rng.hpp"
#include "world/cells.hpp"
#include "world/state.hpp"

namespace bt {

// What a bean sensed this tick, kept for the communication log.
struct SenseInfo {
    int nearest_tree = -1;  // tree index of the first tree slot, -1 if none
    int nearest_tree_fruit = 0;
    int predators_seen = 0;
    int heard_count = 0;
    std::vector<int> heard;  // bean indices, in slot order (size heard_beans)
};

// Per-thread scratch for sensing.
struct SenseScratch {
    std::vector<std::pair<int, int>> work;
    std::vector<int> tied;
    HearScratch hear;
};

// Build bean b's input vector x (length c.input_size) from S_t. With a grid
// (parallel.sensing = grid) only the cells within reach are read; the result is identical.
void sense_bean(const Snapshot& s, const Config& c, const IdSpace& ids, int b, uint32_t gtick,
                const Rng& rng, float* x, SenseInfo& info, SenseScratch& scratch,
                const SenseGrid* grid = nullptr);

// A bean's decision for one tick.
struct Decision {
    uint8_t type = 1;          // ActionType
    uint32_t target_id = 0;    // the sampled target bits as a value
    int target_kind = -1;      // 0 tree, 1 bean, -1 invalid / not "go to"
    int target_index = -1;
    bool target_valid = false;
};

// Sample type, all target bits and all signal bits (section 12) and decode the target.
// tgt_bits (T bytes) and sig_bits (B bytes) receive the sampled bits.
void sample_decision(const Config& c, const IdSpace& ids, const Snapshot& s, int b,
                     uint32_t gtick, const Rng& rng, const float* type_p, const float* target_p,
                     const float* signal_p, uint8_t* tgt_bits, uint8_t* sig_bits, Decision& d);

// Move bean b from its S_t position according to its decision; writes (nx, ny).
void move_bean(const Config& c, const Snapshot& s, int b, const Decision& d, int& nx, int& ny);

}  // namespace bt
