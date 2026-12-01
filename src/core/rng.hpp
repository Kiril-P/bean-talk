// Counter-based random numbers (docs/IMPLEMENTATION.md section 5).
// Every draw is Philox4x32-10 keyed on run.seed with the counter
// (entity, global_tick, purpose, draw_index), so no draw depends on thread, rank or
// loop order. Nothing else in the code may produce random numbers.
#pragma once
#include <cstdint>
#include <vector>

namespace bt {

// Purpose codes: a fixed enum. Add new ones only at the end.
enum Purpose : uint32_t {
    INIT_WEIGHTS = 1,
    TREE_PLACEMENT = 2,
    ACTION_TYPE = 3,
    TARGET_BITS = 4,
    SIGNAL_BITS = 5,
    LISTEN_DRAW = 6,
    PRED_TARGET_TIE = 7,
    PRED_PATROL = 8,
    PICK_LOTTERY = 9,
    CATCH_PICK = 10,
    CATCH_CONFLICT = 11,
    RANKING = 12,
    SCRAMBLE = 13,
    INSTINCT_TREE = 14,
    TREE_FRUIT_REFILL = 15,
};

const uint32_t WORLD = 0xFFFFFFFFu;  // entity for world-level draws

class Rng {
public:
    explicit Rng(uint64_t seed) : key_lo_(uint32_t(seed)), key_hi_(uint32_t(seed >> 32)) {}

    // One Philox call: four 32-bit words.
    void raw(uint32_t entity, uint32_t gtick, uint32_t purpose, uint32_t draw,
             uint32_t out[4]) const;

    // Uniform double in [0, 1) from words 0 and 1: ((w0 << 32 | w1) >> 11) x 2^-53.
    double uniform(uint32_t entity, uint32_t gtick, uint32_t purpose, uint32_t draw) const;

    // Bernoulli(p): 1 if u < p.
    bool bernoulli(double p, uint32_t entity, uint32_t gtick, uint32_t purpose,
                   uint32_t draw) const {
        return uniform(entity, gtick, purpose, draw) < p;
    }

    // Categorical over p[0..k): first index whose cumulative sum (double, index order)
    // exceeds u; the last index if rounding leaves u above the total.
    int categorical(const double* p, int k, uint32_t entity, uint32_t gtick, uint32_t purpose,
                    uint32_t draw) const;

    // Pick m: `items` must be sorted by index. A partial Fisher-Yates with draw_index = i
    // leaves the picks in items[0..m) in pick order. m is clamped to items.size().
    void pick_m(std::vector<int>& items, int m, uint32_t entity, uint32_t gtick,
                uint32_t purpose) const;

    // Shuffle: `items` sorted by index; full Fisher-Yates from the end, draw_index = i.
    void shuffle(std::vector<int>& items, uint32_t entity, uint32_t gtick,
                 uint32_t purpose) const;

private:
    uint32_t key_lo_, key_hi_;
};

}  // namespace bt
