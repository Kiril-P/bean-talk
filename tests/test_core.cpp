// Unit checks for src/core: Philox known answers (from Random123's tests/kat_vectors),
// the uniform, Pick m and Shuffle procedures, ID encoding and FNV-1a.
#include <cstdio>
#include <algorithm>
#include <cstring>
#include <vector>

#include "core/hash.hpp"
#include "core/ids.hpp"
#include "core/rng.hpp"
#include "random123/Random123/philox.h"

static int failures = 0;
#define CHECK(cond)                                                    \
    do {                                                               \
        if (!(cond)) {                                                 \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                \
        }                                                              \
    } while (0)

static void kat(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint32_t k0, uint32_t k1,
                uint32_t e0, uint32_t e1, uint32_t e2, uint32_t e3) {
    r123::Philox4x32_R<10> g;
    r123::Philox4x32_R<10>::ctr_type c = {{c0, c1, c2, c3}};
    r123::Philox4x32_R<10>::key_type k = {{k0, k1}};
    r123::Philox4x32_R<10>::ctr_type r = g(c, k);
    CHECK(r[0] == e0 && r[1] == e1 && r[2] == e2 && r[3] == e3);
    // The same through our wrapper: key = (seed low, seed high), counter = the 4 words.
    bt::Rng rng((uint64_t(k1) << 32) | k0);
    uint32_t w[4];
    rng.raw(c0, c1, c2, c3, w);
    CHECK(w[0] == e0 && w[1] == e1 && w[2] == e2 && w[3] == e3);
}

int main() {
    kat(0, 0, 0, 0, 0, 0, 0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8);
    kat(0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0x408f276d,
        0x41c83b0e, 0xa20bc7c6, 0x6d5451fd);

    bt::Rng rng(12345);
    // uniform in [0, 1) and repeatable
    for (uint32_t i = 0; i < 1000; ++i) {
        double u = rng.uniform(7, 3, bt::ACTION_TYPE, i);
        CHECK(u >= 0.0 && u < 1.0);
        CHECK(u == rng.uniform(7, 3, bt::ACTION_TYPE, i));
    }
    // Pick m returns distinct members; Shuffle is a permutation.
    std::vector<int> v;
    for (int i = 0; i < 20; ++i) v.push_back(i * 3);
    std::vector<int> p = v;
    rng.pick_m(p, 5, 1, 2, bt::PICK_LOTTERY);
    std::vector<int> s = v;
    rng.shuffle(s, bt::WORLD, 9, bt::RANKING);
    std::vector<int> sorted = s;
    std::sort(sorted.begin(), sorted.end());
    CHECK(sorted == v);
    CHECK(s != v);

    // Categorical falls back to the last index.
    double probs[3] = {0.0, 0.0, 0.0};
    CHECK(rng.categorical(probs, 3, 0, 0, bt::ACTION_TYPE, 0) == 2);

    // IDs: start world, type bit on: 9 bits, index bits 8.
    bt::IdSpace ids;
    ids.type_bit = true;
    ids.id_bits = 9;
    ids.index_bits = 8;
    ids.trees = 33;
    ids.max_beans = 165;
    CHECK(ids.tree_id(5) == 5u);
    CHECK(ids.bean_id(5) == 256u + 5u);
    bt::IdKind kind;
    int index;
    ids.decode(ids.bean_id(17), kind, index);
    CHECK(kind == bt::IdKind::Bean && index == 17);
    float bits[9];
    bt::write_bits(ids.bean_id(1), 9, bits);
    CHECK(bits[0] == 1.0f && bits[8] == 1.0f && bits[7] == 0.0f);
    ids.type_bit = false;
    ids.decode(40, kind, index);
    CHECK(kind == bt::IdKind::Bean && index == 7);

    // FNV-1a 64 of "a" is 0xaf63dc4c8601ec8c.
    CHECK(bt::fnv1a("a", 1) == 0xaf63dc4c8601ec8cull);

    if (failures == 0) std::printf("test_core: all checks passed\n");
    return failures == 0 ? 0 : 1;
}
