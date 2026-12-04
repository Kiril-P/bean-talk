#include "comm/hearing.hpp"

#include <algorithm>

#include "world/grid.hpp"

namespace bt {

int hear_naive(const Snapshot& s, const Config& c, int listener, uint32_t gtick,
               const Rng& rng, int* out, std::vector<std::pair<int, int>>& work,
               std::vector<int>& tied) {
    const int N = c.heard_beans, R = c.talk_range;
    if (N <= 0) return 0;  // nothing to hear (and work[N - 1] below would be out of range)
    const int lx = s.bx[size_t(listener)], ly = s.by[size_t(listener)];
    work.clear();
    for (int b = 0; b < c.max_beans; ++b) {
        if (b == listener || !s.alive[size_t(b)]) continue;
        const int d = cheb(lx, ly, s.bx[size_t(b)], s.by[size_t(b)]);
        if (d <= R) work.push_back(std::make_pair(d, b));
    }
    std::sort(work.begin(), work.end());  // (distance, index)
    const int n = int(work.size());
    if (n <= N) {
        for (int i = 0; i < n; ++i) out[i] = work[size_t(i)].second;
        return n;
    }
    // More candidates than places: everything nearer than the cut-off distance is in;
    // the beans at the cut-off share the places left by Pick m.
    const int cutoff = work[size_t(N - 1)].first;
    int k = 0;
    while (k < n && work[size_t(k)].first < cutoff) {
        out[k] = work[size_t(k)].second;
        ++k;
    }
    tied.clear();
    for (int i = k; i < n && work[size_t(i)].first == cutoff; ++i)
        tied.push_back(work[size_t(i)].second);  // already sorted by index
    const int places = N - k;
    if (int(tied.size()) > places) rng.pick_m(tied, places, uint32_t(listener), gtick, LISTEN_DRAW);
    for (int i = 0; i < places; ++i) out[k + i] = tied[size_t(i)];
    return N;
}

namespace {

// The cells at Chebyshev distance exactly d from (x, y), clipped to the map.
void ring_spans(const CellIndex& g, int x, int y, int d,
                std::vector<std::pair<const int*, const int*>>& spans) {
    spans.clear();
    const int W = g.W;
    auto add = [&](int cx, int cy) {
        if (cx < 0 || cy < 0 || cx >= W || cy >= W) return;
        if (g.count(cx, cy) > 0) spans.emplace_back(g.begin(cx, cy), g.end(cx, cy));
    };
    if (d == 0) {
        add(x, y);
        return;
    }
    for (int cx = x - d; cx <= x + d; ++cx) {
        add(cx, y - d);
        add(cx, y + d);
    }
    for (int cy = y - d + 1; cy <= y + d - 1; ++cy) {
        add(x - d, cy);
        add(x + d, cy);
    }
}

// Every bean in the spans except the listener, sorted by index, appended to v.
void gather_sorted(const std::vector<std::pair<const int*, const int*>>& spans, int listener,
                   std::vector<int>& v) {
    const size_t from = v.size();
    for (const auto& sp : spans)
        for (const int* p = sp.first; p != sp.second; ++p)
            if (*p != listener) v.push_back(*p);
    std::sort(v.begin() + long(from), v.end());
}

}  // namespace

int hear_grid(const Snapshot& s, const Config& c, const CellIndex& cells, int listener,
              uint32_t gtick, const Rng& rng, int* out, HearScratch& hs) {
    const int N = c.heard_beans, R = c.talk_range;
    if (N <= 0) return 0;
    const int lx = s.bx[size_t(listener)], ly = s.by[size_t(listener)];

    // Beans at each distance, nearest ring first, until N are reached.
    hs.ring.assign(size_t(R + 1), 0);
    int cum = 0, cutoff = -1;
    for (int d = 0; d <= R; ++d) {
        ring_spans(cells, lx, ly, d, hs.spans);
        int n = 0;
        for (const auto& sp : hs.spans) n += int(sp.second - sp.first);
        if (d == 0) n -= 1;  // the listener itself
        hs.ring[size_t(d)] = n;
        cum += n;
        if (cum >= N) {
            cutoff = d;
            break;
        }
    }

    // Everything nearer than the cut-off (fewer than N beans), by distance then index.
    const int last = cutoff < 0 ? R : cutoff - 1;
    int k = 0;
    for (int d = 0; d <= last; ++d) {
        if (hs.ring[size_t(d)] == 0) continue;
        ring_spans(cells, lx, ly, d, hs.spans);
        hs.near.clear();
        gather_sorted(hs.spans, listener, hs.near);
        for (int b : hs.near) out[k++] = b;
    }
    if (cutoff < 0) return k;  // n <= N: everyone in range

    // The cut-off ring: all of it if it fits, else Pick m over it in index order.
    const int places = N - k, n_t = hs.ring[size_t(cutoff)];
    ring_spans(cells, lx, ly, cutoff, hs.spans);
    if (n_t <= places || n_t <= 4096) {
        hs.tied.clear();
        gather_sorted(hs.spans, listener, hs.tied);
        if (n_t > places) rng.pick_m(hs.tied, places, uint32_t(listener), gtick, LISTEN_DRAW);
        const int take = std::min(places, n_t);
        for (int i = 0; i < take; ++i) out[k + i] = hs.tied[size_t(i)];
        return k + take;
    }

    // A crowd: the position-th smallest index in the ring (listener excluded), found by a
    // binary search on the index over the ring's sorted cell lists.
    auto select = [&](int position) {
        int lo = 0, hi = c.max_beans - 1;
        while (lo < hi) {
            const int mid = lo + (hi - lo) / 2;
            long long le = 0;
            for (const auto& sp : hs.spans)
                le += std::upper_bound(sp.first, sp.second, mid) - sp.first;
            if (cutoff == 0 && listener <= mid) --le;
            if (le >= position + 1) hi = mid; else lo = mid + 1;
        }
        return lo;
    };
    // Pick m (core/rng.cpp) on the virtual list: only the touched positions are stored.
    hs.touched.clear();
    auto get = [&](int position) {
        for (const auto& t : hs.touched)
            if (t.first == position) return t.second;
        return select(position);
    };
    auto set = [&](int position, int value) {
        for (auto& t : hs.touched)
            if (t.first == position) {
                t.second = value;
                return;
            }
        hs.touched.emplace_back(position, value);
    };
    for (int i = 0; i < places; ++i) {
        const double u = rng.uniform(uint32_t(listener), gtick, LISTEN_DRAW, uint32_t(i));
        const int j = i + static_cast<int>(u * double(n_t - i));
        const int vi = get(i), vj = get(j);
        set(i, vj);
        set(j, vi);
    }
    for (int i = 0; i < places; ++i) out[k + i] = get(i);
    return N;
}

}  // namespace bt
