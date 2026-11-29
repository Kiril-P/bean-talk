// Unit and invariant checks for the world: set-up (section 6), the patrol ring and
// catches (15), the hearing rule (9), movement (13), and a few days of the full loop.
// Run from the repo root (it reads data/default.ini and data/debug.ini).
#include <algorithm>
#include <cstdio>
#include <set>
#include <vector>

#include "agents/beans.hpp"
#include "agents/predators.hpp"
#include "comm/hearing.hpp"
#include "core/config.hpp"
#include "world/grid.hpp"
#include "world/setup.hpp"
#include "world/sim.hpp"

static int failures = 0;
#define CHECK(cond)                                                    \
    do {                                                               \
        if (!(cond)) {                                                 \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                \
        }                                                              \
    } while (0)

static bt::Config debug_config(const char* extra = nullptr) {
    bt::RawConfig raw;
    raw.load_file("data/default.ini");
    raw.load_file("data/debug.ini");
    // The day loop's invariants don't need a sharp instinct (T8 tests that); a short one
    // keeps this test quick while still running the instinct's code path.
    raw.set("instinct.steps=50");
    if (extra) raw.set(extra);
    return bt::resolve(raw);
}

static void test_setup(const bt::Config& c) {
    bt::Rng rng(c.seed);
    bt::Snapshot s;
    s.allocate(c);
    bt::place_trees(c, rng, s);
    std::set<std::pair<int, int>> cells;
    for (int t = 0; t < c.tree_count; ++t) {
        const int x = s.tx[size_t(t)], y = s.ty[size_t(t)];
        CHECK(x >= 1 && y >= 1 && x <= c.width - 2 && y <= c.width - 2);
        CHECK(bt::cheb(x, y, s.city, s.city) >= c.tree_min_city_distance);
        CHECK(s.fruit[size_t(t)] == c.fruit_per_tree);
        cells.insert(std::make_pair(y, x));
        if (t > 0)  // row-major: by y, then x
            CHECK(std::make_pair(s.ty[size_t(t - 1)], s.tx[size_t(t - 1)]) <
                  std::make_pair(y, x));
    }
    CHECK(int(cells.size()) == c.tree_count);

    // Lairs on a 64-wide map with 4 lairs: edge positions 31, 94, 157, 220 of 252.
    const std::vector<std::pair<int, int>> lairs = bt::lair_cells(c);
    CHECK(lairs.size() == 4);
    CHECK(lairs[0] == std::make_pair(31, 0));
    CHECK(lairs[1] == std::make_pair(63, 31));
    CHECK(lairs[2] == std::make_pair(32, 63));
    CHECK(lairs[3] == std::make_pair(0, 32));
}

static void test_ring(const bt::Config& c) {
    std::vector<std::pair<int, int>> ring;
    bt::patrol_ring(c, 10, 10, c.width / 2, ring);
    CHECK(ring.size() == 24);  // 8 r cells for r = 3
    CHECK(ring[0] == std::make_pair(7, 7));    // top-left corner first
    CHECK(ring[6] == std::make_pair(13, 7));   // then along the top
    CHECK(ring[7] == std::make_pair(13, 8));   // then down the right side
    CHECK(ring[23] == std::make_pair(7, 8));   // and back up the left side
    for (const std::pair<int, int>& p : ring) CHECK(bt::cheb(p.first, p.second, 10, 10) == 3);
    bt::patrol_ring(c, 1, 1, c.width / 2, ring);  // near the corner: clipped to the map
    for (const std::pair<int, int>& p : ring) CHECK(p.first >= 0 && p.second >= 0);
}

static void test_hearing(const bt::Config& c) {
    bt::Rng rng(c.seed);
    bt::Snapshot s;
    s.allocate(c);
    // Listener 0 at (20, 20); beans 1..6 at distances 1, 2, 2, 2, 2, 20.
    const int pos[7][2] = {{20, 20}, {21, 20}, {22, 20}, {18, 18}, {20, 22}, {22, 22}, {40, 20}};
    for (int b = 0; b < 7; ++b) {
        s.alive[size_t(b)] = 1;
        s.bx[size_t(b)] = pos[b][0];
        s.by[size_t(b)] = pos[b][1];
    }
    std::vector<std::pair<int, int>> work;
    std::vector<int> tied;
    int out[3], out2[3];
    const int n = bt::hear_naive(s, c, 0, 5, rng, out, work, tied);
    CHECK(n == 3);
    CHECK(out[0] == 1);  // the nearest is always in, first
    std::set<int> picked(out + 1, out + 3);
    for (int b : picked) CHECK(b >= 2 && b <= 5);  // two of the four tied at distance 2
    CHECK(picked.size() == 2);
    bt::hear_naive(s, c, 0, 5, rng, out2, work, tied);  // repeatable
    CHECK(std::equal(out, out + 3, out2));
    // Out of range beans are never heard.
    s.alive[1] = s.alive[2] = s.alive[3] = s.alive[4] = s.alive[5] = 0;
    CHECK(bt::hear_naive(s, c, 0, 5, rng, out, work, tied) == 0);
}

static void test_movement(const bt::Config& c) {
    bt::Snapshot s;
    s.allocate(c);
    s.alive[0] = 1;
    s.bx[0] = 2;
    s.by[0] = 10;
    bt::Decision d;
    d.type = bt::GO_HOME;
    int nx, ny;
    bt::move_bean(c, s, 0, d, nx, ny);
    CHECK(nx == 2 + c.bean_max_move && ny == 10 + c.bean_max_move);
    s.bx[0] = s.city - 2;
    s.by[0] = s.city;
    bt::move_bean(c, s, 0, d, nx, ny);  // stops on the City cell
    CHECK(nx == s.city && ny == s.city);
    d.type = bt::GO_TO;
    d.target_valid = false;
    bt::move_bean(c, s, 0, d, nx, ny);  // an invalid target means stay
    CHECK(nx == s.city - 2 && ny == s.city);
}

static void test_catches(const bt::Config& c) {
    bt::Rng rng(c.seed);
    bt::Snapshot S, N;
    S.allocate(c);
    // Two predators next to the same two beans: each bean caught by at most one predator,
    // each predator catches at most one bean.
    for (int q = 0; q < 2; ++q) {
        S.px[size_t(q)] = 10;
        S.py[size_t(q)] = 10 + q;
    }
    for (int b = 0; b < 2; ++b) {
        S.alive[size_t(b)] = 1;
        S.bx[size_t(b)] = 11;
        S.by[size_t(b)] = 10;
    }
    N = S;
    std::vector<int> chase(size_t(c.pred_start_count), -1);
    chase[0] = 0;
    chase[1] = 0;
    const std::vector<int> caught = bt::resolve_catches(c, S, N, chase, 0, rng);
    CHECK(caught.size() == 1);  // both chose bean 0; only one may take it
    CHECK(caught[0] == 0 && !N.alive[0] && N.alive[1]);
    CHECK((N.eating[0] == c.eat_ticks) != (N.eating[1] == c.eat_ticks));
}

// A predator patrolling with no bean in sight, from (x, y), walking to tree 0 at (tx, ty).
static void patrol_one_tick(const bt::Config& c, int x, int y, int tx, int ty, int& nx, int& ny) {
    bt::Rng rng(c.seed);
    bt::Snapshot S;
    S.allocate(c);
    S.tx[0] = tx;
    S.ty[0] = ty;
    S.fruit[0] = c.fruit_per_tree;
    S.px[0] = x;
    S.py[0] = y;
    S.patrol_tree[0] = 0;
    S.patrol_left[0] = c.patrol_ticks;
    bt::Snapshot N = S;
    bt::predator_step(c, S, N, 0, 0, rng);
    nx = N.px[0];
    ny = N.py[0];
}

// PR #4 review: a predator whose path runs through the City side-steps it instead of
// freezing next to it (IMPLEMENTATION.md section 13).
static void test_predator_city(const bt::Config& c) {
    const int city = c.width / 2;  // (32, 32)
    int x, y;
    // Straight down x = 32: 4 steps, the 5th would land on the City, so it turns 45 deg
    // clockwise (south -> south-west) to (31, 32), then walks on to (32, 33).
    patrol_one_tick(c, city, city - 5, city, city + 13, x, y);
    CHECK(x == city && y == city + 1);
    // Diagonal through the City: south-east is blocked, so it turns to south, (31, 32).
    patrol_one_tick(c, city - 3, city - 3, city + 8, city + 8, x, y);
    CHECK(x == city + 2 && y == city + 3);
    // And from right next to the City it never stays stuck.
    patrol_one_tick(c, city, city - 1, city, city + 13, x, y);
    CHECK(!(x == city && y == city) && !(x == city && y == city - 1));
}

// PR #4 review: after a chase the predator restarts circling from the ring cell nearest to
// it, so a circling move is never longer than max_move (here max_move = 4 < 2 x radius).
static void test_ring_after_chase() {
    const bt::Config c = debug_config("predators.max_move=4");
    bt::Rng rng(c.seed);
    bt::Snapshot S;
    S.allocate(c);
    S.tx[0] = 10;
    S.ty[0] = 10;
    S.fruit[0] = c.fruit_per_tree;
    S.px[0] = 10;
    S.py[0] = 13;  // on the ring, where it had been circling
    S.patrol_tree[0] = 0;
    S.patrol_left[0] = 5;
    S.ring_index[0] = 0;  // its old place on the ring, (7, 7)
    S.alive[0] = 1;       // a bean right next to it: chase
    S.bx[0] = 10;
    S.by[0] = 12;
    bt::Snapshot N = S;
    CHECK(bt::predator_step(c, S, N, 0, 0, rng) == 0);
    S = N;
    S.alive[0] = 0;  // the bean is gone: back to circling
    N = S;
    bt::predator_step(c, S, N, 0, 1, rng);
    CHECK(bt::cheb(S.px[0], S.py[0], N.px[0], N.py[0]) <= c.pred_max_move);
    CHECK(bt::cheb(N.px[0], N.py[0], 10, 10) == c.patrol_radius);
}

static void test_full_loop() {
    const bt::Config c = debug_config("run.seed=2");  // a seed whose colony lasts > 1 day
    bt::Sim sim(c);
    sim.setup();
    CHECK(sim.alive_count() == c.bean_start_count);
    for (int d = 0; d < 3; ++d) {
        bt::Timers timers;
        const bt::DayStats st = sim.run_day(timers);
        const bt::Snapshot& s = sim.snapshot();
        CHECK(st.beans_end <= c.max_beans);
        CHECK(st.fed + st.starved + st.caught == st.beans_start);
        CHECK(st.fruit_delivered <= st.fruit_picked);
        CHECK(st.beans_end == st.fed + st.births);
        for (int q = 0; q < c.pred_start_count; ++q)
            CHECK(!(s.px[size_t(q)] == s.city && s.py[size_t(q)] == s.city));
        for (int b = 0; b < c.max_beans; ++b)
            if (s.alive[size_t(b)]) CHECK(s.in_city(b) && !s.carrying[size_t(b)]);
        if (st.extinct) break;
    }
}

int main() {
    const bt::Config c = debug_config();
    test_setup(c);
    test_ring(c);
    test_hearing(c);
    test_movement(c);
    test_catches(c);
    test_predator_city(c);
    test_ring_after_chase();
    test_full_loop();
    if (failures == 0) std::printf("test_world: all checks passed\n");
    return failures == 0 ? 0 : 1;
}
