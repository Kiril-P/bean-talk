#include "core/rng.hpp"

#include <utility>

#include "random123/Random123/philox.h"

namespace bt {

void Rng::raw(uint32_t entity, uint32_t gtick, uint32_t purpose, uint32_t draw,
              uint32_t out[4]) const {
    r123::Philox4x32_R<10> gen;
    r123::Philox4x32_R<10>::ctr_type ctr = {{entity, gtick, purpose, draw}};
    r123::Philox4x32_R<10>::key_type key = {{key_lo_, key_hi_}};
    r123::Philox4x32_R<10>::ctr_type r = gen(ctr, key);
    for (int i = 0; i < 4; ++i) out[i] = r[i];
}

double Rng::uniform(uint32_t entity, uint32_t gtick, uint32_t purpose, uint32_t draw) const {
    uint32_t w[4];
    raw(entity, gtick, purpose, draw, w);
    const uint64_t bits = ((uint64_t(w[0]) << 32) | uint64_t(w[1])) >> 11;
    return double(bits) * (1.0 / 9007199254740992.0);  // 2^-53
}

int Rng::categorical(const double* p, int k, uint32_t entity, uint32_t gtick,
                     uint32_t purpose, uint32_t draw) const {
    const double u = uniform(entity, gtick, purpose, draw);
    double cum = 0.0;
    for (int i = 0; i < k; ++i) {
        cum += p[i];
        if (u < cum) return i;
    }
    return k - 1;
}

void Rng::pick_m(std::vector<int>& items, int m, uint32_t entity, uint32_t gtick,
                 uint32_t purpose) const {
    const int n = static_cast<int>(items.size());
    if (m > n) m = n;
    for (int i = 0; i < m; ++i) {
        const double u = uniform(entity, gtick, purpose, uint32_t(i));
        const int j = i + static_cast<int>(u * double(n - i));
        std::swap(items[i], items[j]);
    }
}

void Rng::shuffle(std::vector<int>& items, uint32_t entity, uint32_t gtick,
                  uint32_t purpose) const {
    for (int i = static_cast<int>(items.size()) - 1; i >= 1; --i) {
        const double u = uniform(entity, gtick, purpose, uint32_t(i));
        const int j = static_cast<int>(u * double(i + 1));
        std::swap(items[i], items[j]);
    }
}

}  // namespace bt
