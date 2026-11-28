// FNV-1a 64 hashing for the weights hash (docs/IMPLEMENTATION.md section 21).
#pragma once
#include <cstddef>
#include <cstdint>

namespace bt {

const uint64_t FNV_OFFSET = 14695981039346656037ull;
const uint64_t FNV_PRIME = 1099511628211ull;

inline uint64_t fnv1a(const void* data, size_t n, uint64_t h = FNV_OFFSET) {
    const unsigned char* p = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= FNV_PRIME;
    }
    return h;
}

// Hash a uint64 as its 8 little-endian bytes, independent of the host byte order.
inline uint64_t fnv1a_u64(uint64_t v, uint64_t h) {
    unsigned char b[8];
    for (int i = 0; i < 8; ++i) b[i] = static_cast<unsigned char>(v >> (8 * i));
    return fnv1a(b, 8, h);
}

// One bean: FNV-1a 64 over its parameters as float32 bytes in flat order.
// (Every machine we run on is little-endian, so these are the little-endian bytes.)
inline uint64_t bean_hash(const float* w, size_t n) { return fnv1a(w, n * sizeof(float)); }

}  // namespace bt
