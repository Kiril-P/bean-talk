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

}  // namespace bt
