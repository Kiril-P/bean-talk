// The public world state (docs/IMPLEMENTATION.md section 7). A Snapshot is what every
// decision in a tick reads; the tick writes the next Snapshot (double buffer).
#pragma once
#include <cstdint>
#include <vector>

#include "core/config.hpp"

namespace bt {

struct Snapshot {
    // Beans, indexed by bean index (0 .. max_beans - 1).
    std::vector<uint8_t> alive, carrying;
    std::vector<int32_t> bx, by;
    std::vector<uint8_t> msg;  // max_beans x B bits, one byte per bit, MSB first

    // Trees, indexed by tree index.
    std::vector<int32_t> tx, ty, fruit;
    std::vector<uint8_t> emptied;

    // Predators, indexed by predator index.
    std::vector<int32_t> px, py, eating, patrol_tree, patrol_left, ring_index;
    std::vector<uint32_t> patrol_k;

    int message_bits = 0;
    int city = 0;  // the City cell is (city, city)

    void allocate(const Config& c) {
        const size_t nb = size_t(c.max_beans), nt = size_t(c.tree_count),
                     np = size_t(c.pred_start_count);
        alive.assign(nb, 0);
        carrying.assign(nb, 0);
        bx.assign(nb, 0);
        by.assign(nb, 0);
        msg.assign(nb * size_t(c.message_bits), 0);
        tx.assign(nt, 0);
        ty.assign(nt, 0);
        fruit.assign(nt, 0);
        emptied.assign(nt, 0);
        px.assign(np, 0);
        py.assign(np, 0);
        eating.assign(np, 0);
        patrol_tree.assign(np, -1);
        patrol_left.assign(np, 0);
        ring_index.assign(np, -1);
        patrol_k.assign(np, 0);
        message_bits = c.message_bits;
        city = c.width / 2;
    }

    bool in_city(int b) const { return bx[size_t(b)] == city && by[size_t(b)] == city; }
    const uint8_t* message(int b) const { return &msg[size_t(b) * size_t(message_bits)]; }
    uint8_t* message(int b) { return &msg[size_t(b) * size_t(message_bits)]; }
};

}  // namespace bt
