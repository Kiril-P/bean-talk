#include "agents/predators.hpp"

#include <algorithm>

#include "world/grid.hpp"

namespace bt {

namespace {

// The 8 king-step directions clockwise as seen on the map (y grows downward), from north.
const int DIRS[8][2] = {{0, -1}, {1, -1}, {1, 0}, {1, 1}, {0, 1}, {-1, 1}, {-1, 0}, {-1, -1}};

// Up to max_move king steps toward (tx, ty); stops on the target cell. Predators never
// enter the City cell (IMPLEMENTATION.md section 13): if the step toward the target would
// land on it, the predator turns that step 45 degrees clockwise, or else 45 degrees
// anticlockwise, skipping a turned step that leaves the map; with neither left it ends
// its move. (A bare "skip and stop" froze predators whose path crossed the City.)
void predator_walk(const Config& c, int city, int& x, int& y, int tx, int ty) {
    for (int step = 0; step < c.pred_max_move; ++step) {
        if (x == tx && y == ty) break;
        int nx = x, ny = y;
        king_step(nx, ny, tx, ty);
        if (nx == city && ny == city) {
            int d = 0;
            while (DIRS[d][0] != nx - x || DIRS[d][1] != ny - y) ++d;
            bool moved = false;
            for (int turn : {1, 7}) {  // clockwise, then anticlockwise
                const int ax = x + DIRS[(d + turn) % 8][0], ay = y + DIRS[(d + turn) % 8][1];
                if (ax < 0 || ay < 0 || ax >= c.width || ay >= c.width) continue;
                nx = ax;
                ny = ay;
                moved = true;
                break;
            }
            if (!moved) break;
        }
        x = nx;
        y = ny;
    }
}

}  // namespace

void patrol_ring(const Config& c, int tx, int ty, int city,
                 std::vector<std::pair<int, int>>& ring) {
    ring.clear();
    const int r = c.patrol_radius, W = c.width;
    std::vector<std::pair<int, int>> all;
    if (r == 0) {
        all.push_back(std::make_pair(tx, ty));
    } else {
        for (int x = tx - r; x <= tx + r; ++x) all.push_back(std::make_pair(x, ty - r));      // top
        for (int y = ty - r + 1; y <= ty + r; ++y) all.push_back(std::make_pair(tx + r, y));  // right
        for (int x = tx + r - 1; x >= tx - r; --x) all.push_back(std::make_pair(x, ty + r));  // bottom
        for (int y = ty + r - 1; y >= ty - r + 1; --y) all.push_back(std::make_pair(tx - r, y));  // left
    }
    for (const std::pair<int, int>& p : all) {
        if (p.first < 0 || p.second < 0 || p.first >= W || p.second >= W) continue;
        if (p.first == city && p.second == city) continue;
        ring.push_back(p);
    }
}

namespace {

// Beans of the grid within Chebyshev distance r of (x, y), not in the City, in index order.
void near_beans(const CellIndex& g, const Snapshot& S, int x, int y, int r, std::vector<int>& out) {
    out.clear();
    const int x0 = std::max(0, x - r), x1 = std::min(g.W - 1, x + r);
    const int y0 = std::max(0, y - r), y1 = std::min(g.W - 1, y + r);
    for (int cy = y0; cy <= y1; ++cy)
        for (int cx = x0; cx <= x1; ++cx) {
            if (cx == S.city && cy == S.city) continue;
            out.insert(out.end(), g.begin(cx, cy), g.end(cx, cy));
        }
    std::sort(out.begin(), out.end());
}

// Alive beans outside the City within distance r of (x, y), other than `self`.
int count_near(const CellIndex& g, const Snapshot& S, int x, int y, int r, int self) {
    int n = 0;
    const int x0 = std::max(0, x - r), x1 = std::min(g.W - 1, x + r);
    const int y0 = std::max(0, y - r), y1 = std::min(g.W - 1, y + r);
    for (int cy = y0; cy <= y1; ++cy)
        for (int cx = x0; cx <= x1; ++cx) {
            if (cx == S.city && cy == S.city) continue;
            n += g.count(cx, cy);
            if (cx == S.bx[size_t(self)] && cy == S.by[size_t(self)]) --n;
        }
    return n;
}

}  // namespace

int predator_step(const Config& c, const Snapshot& S, Snapshot& N, int q, uint32_t gtick,
                  const Rng& rng, const CellIndex* beans) {
    const size_t qi = size_t(q);
    int x = S.px[qi], y = S.py[qi];

    // 1. Eating: count down and stay.
    if (S.eating[qi] > 0) {
        N.eating[qi] = S.eating[qi] - 1;
        N.px[qi] = x;
        N.py[qi] = y;
        return -1;
    }

    // 2. Chase the loneliest visible bean outside the City.
    std::vector<int> cands;
    if (beans) {
        near_beans(*beans, S, x, y, c.pred_sight, cands);
    } else {
        for (int b = 0; b < c.max_beans; ++b) {
            if (!S.alive[size_t(b)] || S.in_city(b)) continue;
            if (cheb(x, y, S.bx[size_t(b)], S.by[size_t(b)]) <= c.pred_sight) cands.push_back(b);
        }
    }
    if (!cands.empty()) {
        int best_lonely = -1, best_dist = -1;
        std::vector<int> tie;
        for (int b : cands) {
            int lonely = 0;
            if (beans) {
                lonely = count_near(*beans, S, S.bx[size_t(b)], S.by[size_t(b)],
                                    c.loneliness_radius, b);
            } else {
                for (int o = 0; o < c.max_beans; ++o) {
                    if (o == b || !S.alive[size_t(o)] || S.in_city(o)) continue;
                    if (cheb(S.bx[size_t(b)], S.by[size_t(b)], S.bx[size_t(o)],
                             S.by[size_t(o)]) <= c.loneliness_radius)
                        ++lonely;
                }
            }
            const int dist = cheb(x, y, S.bx[size_t(b)], S.by[size_t(b)]);
            if (tie.empty() || lonely < best_lonely ||
                (lonely == best_lonely && dist < best_dist)) {
                tie.assign(1, b);
                best_lonely = lonely;
                best_dist = dist;
            } else if (lonely == best_lonely && dist == best_dist) {
                tie.push_back(b);  // cands are in index order, so tie stays sorted
            }
        }
        if (tie.size() > 1) rng.pick_m(tie, 1, uint32_t(q), gtick, PRED_TARGET_TIE);
        const int target = tie[0];
        predator_walk(c, S.city, x, y, S.bx[size_t(target)], S.by[size_t(target)]);
        N.px[qi] = x;
        N.py[qi] = y;
        N.ring_index[qi] = -1;  // circling restarts from the nearest ring cell
        return target;
    }

    // 3. Patrol.
    int tree = S.patrol_tree[qi], left = S.patrol_left[qi], ring_index = S.ring_index[qi];
    uint32_t k = S.patrol_k[qi];
    if (tree < 0 || S.emptied[size_t(tree)] || left == 0) {
        std::vector<int> avail;
        for (int t = 0; t < c.tree_count; ++t)
            if (!S.emptied[size_t(t)]) avail.push_back(t);
        if (avail.empty()) {  // no tree left: stay
            N.px[qi] = x;
            N.py[qi] = y;
            return -1;
        }
        const double u = rng.uniform(uint32_t(q), gtick, PRED_PATROL, k);
        k += 1;
        tree = avail[size_t(u * double(avail.size()))];
        left = c.patrol_ticks;
        ring_index = -1;  // the next circling tick is the first for this tree
    }
    const int tx = S.tx[size_t(tree)], ty = S.ty[size_t(tree)];
    if (cheb(x, y, tx, ty) > c.patrol_radius) {
        predator_walk(c, S.city, x, y, tx, ty);
        ring_index = -1;  // circling restarts from the nearest ring cell
    } else {
        std::vector<std::pair<int, int>> ring;
        patrol_ring(c, tx, ty, S.city, ring);
        if (!ring.empty()) {
            const int n = int(ring.size());
            if (ring_index < 0) {  // first circling tick (new tree, chase or walk): nearest ring cell
                int best = 0, best_d = cheb(x, y, ring[0].first, ring[0].second);
                for (int i = 1; i < n; ++i) {
                    const int d = cheb(x, y, ring[size_t(i)].first, ring[size_t(i)].second);
                    if (d < best_d) {
                        best = i;
                        best_d = d;
                    }
                }
                ring_index = best;
            }
            ring_index = (ring_index + c.pred_max_move) % n;
            x = ring[size_t(ring_index)].first;
            y = ring[size_t(ring_index)].second;
            left -= 1;
        }
    }
    N.px[qi] = x;
    N.py[qi] = y;
    N.patrol_tree[qi] = tree;
    N.patrol_left[qi] = left;
    N.ring_index[qi] = ring_index;
    N.patrol_k[qi] = k;
    return -1;
}

std::vector<int> resolve_catches(const Config& c, const Snapshot& S, Snapshot& N,
                                 const std::vector<int>& chase, uint32_t gtick,
                                 const Rng& rng, const CellIndex* moved, int threads) {
    const int P = c.pred_start_count;
    std::vector<int> choice(size_t(P), -1);
    (void)threads;
#ifdef BT_OPENMP
#pragma omp parallel for num_threads(threads) schedule(dynamic, 8)
#endif
    for (int q = 0; q < P; ++q) {
        if (S.eating[size_t(q)] > 0) continue;  // eating predators don't catch
        std::vector<int> reach;
        if (moved) {
            near_beans(*moved, N, N.px[size_t(q)], N.py[size_t(q)], c.catch_radius, reach);
        } else {
            for (int b = 0; b < c.max_beans; ++b) {
                if (!N.alive[size_t(b)] || N.in_city(b)) continue;
                if (cheb(N.px[size_t(q)], N.py[size_t(q)], N.bx[size_t(b)], N.by[size_t(b)]) <=
                    c.catch_radius)
                    reach.push_back(b);
            }
        }
        if (reach.empty()) continue;
        const int target = chase[size_t(q)];
        if (target >= 0 && std::find(reach.begin(), reach.end(), target) != reach.end()) {
            choice[size_t(q)] = target;
        } else {
            rng.pick_m(reach, 1, uint32_t(q), gtick, CATCH_PICK);
            choice[size_t(q)] = reach[0];
        }
    }
    // Conflicts: per bean, a lottery over the predators that chose it.
    std::vector<int> caught;
    std::vector<int> choosers;
    std::vector<int> beans_chosen;
    for (int q = 0; q < P; ++q)
        if (choice[size_t(q)] >= 0) beans_chosen.push_back(choice[size_t(q)]);
    std::sort(beans_chosen.begin(), beans_chosen.end());
    beans_chosen.erase(std::unique(beans_chosen.begin(), beans_chosen.end()), beans_chosen.end());
    for (int b : beans_chosen) {
        choosers.clear();
        for (int q = 0; q < P; ++q)
            if (choice[size_t(q)] == b) choosers.push_back(q);
        if (choosers.size() > 1) rng.pick_m(choosers, 1, uint32_t(b), gtick, CATCH_CONFLICT);
        const int winner = choosers[0];
        N.alive[size_t(b)] = 0;
        N.carrying[size_t(b)] = 0;  // any fruit it holds is lost
        N.eating[size_t(winner)] = c.eat_ticks;
        caught.push_back(b);
    }
    return caught;
}

}  // namespace bt
