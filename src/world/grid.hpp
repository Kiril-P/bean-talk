// Grid geometry (docs/IMPLEMENTATION.md section 2): Chebyshev distance, king steps,
// no wrap-around, the City at (W/2, W/2).
#pragma once
#include <cstdlib>

namespace bt {

inline int cheb(int ax, int ay, int bx, int by) {
    const int dx = std::abs(ax - bx), dy = std::abs(ay - by);
    return dx > dy ? dx : dy;
}

inline int sgn(int v) { return (v > 0) - (v < 0); }

// One king step from (x, y) toward (tx, ty): (x + sign(tx - x), y + sign(ty - y)).
// A step toward a cell on the map never leaves the map, so no clamping is needed.
inline void king_step(int& x, int& y, int tx, int ty) {
    x += sgn(tx - x);
    y += sgn(ty - y);
}

}  // namespace bt
