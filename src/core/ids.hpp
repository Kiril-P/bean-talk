// IDs as the beans see and say them (docs/IMPLEMENTATION.md section 4).
// Bits are always written most significant bit first.
#pragma once
#include <cstdint>

#include "core/config.hpp"

namespace bt {

enum class IdKind { Tree, Bean };

struct IdSpace {
    bool type_bit = true;
    int id_bits = 0, index_bits = 0, trees = 0, max_beans = 0;

    static IdSpace from(const Config& c) {
        IdSpace s;
        s.type_bit = c.type_bit;
        s.id_bits = c.id_bits;
        s.index_bits = c.index_bits;
        s.trees = c.tree_count;
        s.max_beans = c.max_beans;
        return s;
    }

    uint32_t tree_id(int tree) const { return uint32_t(tree); }  // type 0 | index

    uint32_t bean_id(int bean) const {
        return type_bit ? ((uint32_t(1) << index_bits) | uint32_t(bean)) : uint32_t(trees + bean);
    }

    // Decode an ID value into (kind, index). The index is not range-checked here.
    void decode(uint32_t value, IdKind& kind, int& index) const {
        if (type_bit) {
            kind = (value >> index_bits) & 1u ? IdKind::Bean : IdKind::Tree;
            index = int(value & ((uint32_t(1) << index_bits) - 1));
        } else if (value < uint32_t(trees)) {
            kind = IdKind::Tree;
            index = int(value);
        } else {
            kind = IdKind::Bean;
            index = int(value - uint32_t(trees));
        }
    }
};

// Write the low `nbits` of `value` as 0.0 / 1.0 floats, most significant bit first.
inline void write_bits(uint32_t value, int nbits, float* out) {
    for (int b = 0; b < nbits; ++b) out[b] = ((value >> (nbits - 1 - b)) & 1u) ? 1.0f : 0.0f;
}

// Read bits (one byte per bit, MSB first) into a value.
inline uint32_t read_bits(const uint8_t* bits, int nbits) {
    uint32_t v = 0;
    for (int b = 0; b < nbits; ++b) v = (v << 1) | (bits[b] & 1u);
    return v;
}

}  // namespace bt
