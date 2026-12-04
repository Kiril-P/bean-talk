#include "agents/beans.hpp"

#include <algorithm>

#include "comm/hearing.hpp"
#include "nn/net.hpp"
#include "world/grid.hpp"

namespace bt {

void sense_bean(const Snapshot& s, const Config& c, const IdSpace& ids, int b, uint32_t gtick,
                const Rng& rng, float* x, SenseInfo& info, SenseScratch& scratch,
                const SenseGrid* grid) {
    const int bx = s.bx[size_t(b)], by = s.by[size_t(b)];
    const float V = float(c.bean_sight), R = float(c.talk_range);
    const int T = ids.id_bits, B = c.message_bits;
    std::fill(x, x + c.input_size, 0.0f);
    float* p = x;

    // Trees: not emptied, within sight, by (distance, index).
    std::vector<std::pair<int, int>>& work = scratch.work;
    work.clear();
    const int W = c.width, Vi = c.bean_sight;
    const int x0 = std::max(0, bx - Vi), x1 = std::min(W - 1, bx + Vi);
    const int y0 = std::max(0, by - Vi), y1 = std::min(W - 1, by + Vi);
    if (grid) {
        for (int y = y0; y <= y1; ++y)
            for (int x = x0; x <= x1; ++x) {
                const int t = grid->tree_at[size_t(y) * size_t(W) + size_t(x)];
                if (t >= 0 && !s.emptied[size_t(t)]) work.push_back(std::make_pair(cheb(bx, by, x, y), t));
            }
    } else {
        for (int t = 0; t < c.tree_count; ++t) {
            if (s.emptied[size_t(t)]) continue;
            const int d = cheb(bx, by, s.tx[size_t(t)], s.ty[size_t(t)]);
            if (d <= c.bean_sight) work.push_back(std::make_pair(d, t));
        }
    }
    std::sort(work.begin(), work.end());
    info.nearest_tree = work.empty() ? -1 : work[0].second;
    info.nearest_tree_fruit = work.empty() ? 0 : s.fruit[size_t(work[0].second)];
    for (int slot = 0; slot < c.visible_trees; ++slot) {
        if (slot < int(work.size())) {
            const int t = work[size_t(slot)].second;
            const int dx = s.tx[size_t(t)] - bx, dy = s.ty[size_t(t)] - by;
            p[0] = 1.0f;
            write_bits(ids.tree_id(t), T, p + 1);
            p[1 + T] = float(dx) / V;
            p[2 + T] = float(dy) / V;
            p[3 + T] = float(work[size_t(slot)].first) / V;
            p[4 + T] = float(s.fruit[size_t(t)]) / float(c.fruit_per_tree);
        }
        p += 5 + T;
    }

    // Predators: within sight, by (distance, index). Beans in the City still see them.
    work.clear();
    if (grid) {
        for (int y = y0; y <= y1; ++y)
            for (int x = x0; x <= x1; ++x)
                for (const int* q = grid->predators.begin(x, y); q != grid->predators.end(x, y); ++q)
                    work.push_back(std::make_pair(cheb(bx, by, x, y), *q));
    } else {
        for (int q = 0; q < c.pred_start_count; ++q) {
            const int d = cheb(bx, by, s.px[size_t(q)], s.py[size_t(q)]);
            if (d <= c.bean_sight) work.push_back(std::make_pair(d, q));
        }
    }
    std::sort(work.begin(), work.end());
    info.predators_seen = int(work.size());
    for (int slot = 0; slot < c.visible_predators; ++slot) {
        if (slot < int(work.size())) {
            const int q = work[size_t(slot)].second;
            p[0] = 1.0f;
            p[1] = float(s.px[size_t(q)] - bx) / V;
            p[2] = float(s.py[size_t(q)] - by) / V;
            p[3] = float(work[size_t(slot)].first) / V;
            p[4] = s.eating[size_t(q)] > 0 ? 1.0f : 0.0f;
        }
        p += 5;
    }

    // Heard beans with their current messages: one rule everywhere.
    info.heard.resize(size_t(c.heard_beans));
    info.heard_count =
        grid ? hear_grid(s, c, grid->beans, b, gtick, rng, info.heard.data(), scratch.hear)
             : hear_naive(s, c, b, gtick, rng, info.heard.data(), scratch.work, scratch.tied);
    for (int slot = 0; slot < c.heard_beans; ++slot) {
        if (slot < info.heard_count) {
            const int o = info.heard[size_t(slot)];
            const int dx = s.bx[size_t(o)] - bx, dy = s.by[size_t(o)] - by;
            p[0] = 1.0f;
            write_bits(ids.bean_id(o), T, p + 1);
            p[1 + T] = float(dx) / R;
            p[2 + T] = float(dy) / R;
            p[3 + T] = float(std::max(std::abs(dx), std::abs(dy))) / R;
            const uint8_t* m = s.message(o);
            for (int k = 0; k < B; ++k) p[4 + T + k] = m[k] ? 1.0f : 0.0f;
        }
        p += 4 + T + B;
    }

    // Own state: carrying, in the City, distance to the City / (W / 2).
    p[0] = s.carrying[size_t(b)] ? 1.0f : 0.0f;
    p[1] = s.in_city(b) ? 1.0f : 0.0f;
    p[2] = float(cheb(bx, by, s.city, s.city)) / (float(c.width) / 2.0f);
}

void sample_decision(const Config& c, const IdSpace& ids, const Snapshot& s, int b,
                     uint32_t gtick, const Rng& rng, const float* type_p, const float* target_p,
                     const float* signal_p, uint8_t* tgt_bits, uint8_t* sig_bits, Decision& d) {
    const uint32_t e = uint32_t(b);
    const int T = ids.id_bits, B = c.message_bits;
    if (c.sample_actions) {
        double p[ACTION_TYPES];
        for (int a = 0; a < ACTION_TYPES; ++a) p[a] = double(type_p[a]);
        d.type = uint8_t(rng.categorical(p, ACTION_TYPES, e, gtick, ACTION_TYPE, 0));
        for (int k = 0; k < T; ++k)
            tgt_bits[k] = rng.bernoulli(double(target_p[k]), e, gtick, TARGET_BITS, uint32_t(k));
        for (int k = 0; k < B; ++k)
            sig_bits[k] = rng.bernoulli(double(signal_p[k]), e, gtick, SIGNAL_BITS, uint32_t(k));
    } else {
        int best = 0;  // arg-max, lowest index on ties
        for (int a = 1; a < ACTION_TYPES; ++a)
            if (type_p[a] > type_p[best]) best = a;
        d.type = uint8_t(best);
        for (int k = 0; k < T; ++k) tgt_bits[k] = target_p[k] >= 0.5f;
        for (int k = 0; k < B; ++k) sig_bits[k] = signal_p[k] >= 0.5f;
    }

    d.target_id = read_bits(tgt_bits, T);
    d.target_kind = -1;
    d.target_index = -1;
    d.target_valid = false;
    if (d.type != GO_TO) return;
    IdKind kind;
    int index;
    ids.decode(d.target_id, kind, index);
    if (kind == IdKind::Tree) {
        // A tree that emptied today is still a valid target.
        d.target_valid = index < c.tree_count;
    } else {
        d.target_valid = index < c.max_beans && s.alive[size_t(index)] && index != b;
    }
    if (d.target_valid) {
        d.target_kind = kind == IdKind::Tree ? 0 : 1;
        d.target_index = index;
    }
}

void move_bean(const Config& c, const Snapshot& s, int b, const Decision& d, int& nx, int& ny) {
    nx = s.bx[size_t(b)];
    ny = s.by[size_t(b)];
    if (d.type == STAY || (d.type == GO_TO && !d.target_valid)) return;  // invalid = stay
    int tx, ty;
    bool tree = false;
    if (d.type == GO_HOME) {
        tx = ty = s.city;
    } else if (d.target_kind == 0) {
        tx = s.tx[size_t(d.target_index)];
        ty = s.ty[size_t(d.target_index)];
        tree = true;
    } else {
        tx = s.bx[size_t(d.target_index)];  // the followed bean's S_t cell
        ty = s.by[size_t(d.target_index)];
    }
    for (int step = 0; step < c.bean_max_move; ++step) {
        if (tree ? cheb(nx, ny, tx, ty) <= c.pick_radius : (nx == tx && ny == ty)) break;
        king_step(nx, ny, tx, ty);
    }
}

}  // namespace bt
