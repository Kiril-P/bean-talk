// T5 Chunk independence (docs/IMPLEMENTATION.md sections 18 and 22): a bean's trained
// weights must be bit-identical whether it trains alone (chunk size 1), in a full chunk of
// 32, or in the padded last chunk. Run from the repo root. The same is checked with
// ppo.history_days = 3 over 4 nights (each bean trains on its last 3 days).
#include <cstdio>
#include <cstring>
#include <vector>

#include "core/config.hpp"
#include "core/rng.hpp"
#include "nn/net.hpp"
#include "nn/train.hpp"

namespace {

struct World {
    bt::Config c;
    bt::NetShape s;
    std::vector<float> weights, x;
    std::vector<uint8_t> type, tgt, sig;
    std::vector<double> r;
    std::vector<int> len;
    bt::DayLogView logs;
};

// 40 beans with their own Philox weights and a made-up but deterministic day log.
void make_world(World& w, int chunk, int history) {
    bt::RawConfig raw;
    raw.load_file("data/default.ini");
    raw.set("ppo.train_chunk=" + std::to_string(chunk));
    raw.set("ppo.history_days=" + std::to_string(history));
    w.c = bt::resolve(raw);
    const bt::Config& c = w.c;
    w.s = bt::NetShape::make(c.input_size, c.hidden_units, c.memory_units, c.id_bits,
                             c.message_bits);
    const int D = c.ticks_per_day, nb = c.max_beans;
    const bt::Rng rng(7);
    w.weights.assign(size_t(nb) * w.s.total, 0.0f);
    for (int b = 0; b < 40; ++b) bt::init_weights(w.s, &w.weights[size_t(b) * w.s.total], b, rng);
    w.x.assign(size_t(nb) * size_t(D) * size_t(c.input_size), 0.0f);
    w.type.assign(size_t(nb) * size_t(D), 0);
    w.tgt.assign(size_t(nb) * size_t(D) * size_t(c.id_bits), 0);
    w.sig.assign(size_t(nb) * size_t(D) * size_t(c.message_bits), 0);
    w.r.assign(size_t(nb) * size_t(D), 0.0);
    w.len.assign(size_t(nb), 0);
    for (int b = 0; b < 40; ++b) {
        w.len[size_t(b)] = D;
        for (int t = 0; t < D; ++t) {
            const size_t e = size_t(b) * size_t(D) + size_t(t);
            const uint32_t g = uint32_t(t);
            for (int k = 0; k < c.input_size; ++k)
                w.x[e * size_t(c.input_size) + size_t(k)] =
                    float(rng.uniform(uint32_t(b), g, 100, uint32_t(k)) * 2 - 1);
            w.type[e] = uint8_t(rng.uniform(uint32_t(b), g, 101, 0) * 3);
            for (int k = 0; k < c.id_bits; ++k)
                w.tgt[e * size_t(c.id_bits) + size_t(k)] = rng.bernoulli(0.5, uint32_t(b), g, 102, uint32_t(k));
            for (int k = 0; k < c.message_bits; ++k)
                w.sig[e * size_t(c.message_bits) + size_t(k)] = rng.bernoulli(0.5, uint32_t(b), g, 103, uint32_t(k));
            w.r[e] = 0.25 * int(rng.uniform(uint32_t(b), g, 104, 0) * 3);
        }
    }
    w.logs.D = D;
    w.logs.I = c.input_size;
    w.logs.T = c.id_bits;
    w.logs.B = c.message_bits;
    w.logs.x = w.x.data();
    w.logs.type = w.type.data();
    w.logs.tgt = w.tgt.data();
    w.logs.sig = w.sig.data();
    w.logs.r = w.r.data();
    w.logs.len = w.len.data();
}

// Train `nights` nights. Night k > 0 uses the same logs with the rewards shifted, so every
// day in a bean's history is different.
std::vector<float> trained(int chunk, const std::vector<int>& fed, int bean, int history = 1,
                           int nights = 1) {
    World w;
    make_world(w, chunk, history);
    std::unique_ptr<bt::Trainer> t = bt::make_trainer(w.c, w.s);
    for (int night = 0; night < nights; ++night) {
        if (night > 0)
            for (size_t e = 0; e < w.r.size(); ++e) w.r[e] = 0.5 - w.r[e] + 0.125 * night;
        t->train(fed, w.weights, w.logs);
    }
    return std::vector<float>(w.weights.begin() + long(size_t(bean) * w.s.total),
                              w.weights.begin() + long(size_t(bean + 1) * w.s.total));
}

bool same(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

}  // namespace

int main() {
    std::vector<int> first32, all40;
    for (int b = 0; b < 40; ++b) {
        if (b < 32) first32.push_back(b);
        all40.push_back(b);
    }
    const std::vector<float> alone5 = trained(1, {5}, 5);
    const std::vector<float> chunk5 = trained(32, first32, 5);
    const std::vector<float> alone35 = trained(1, {35}, 35);
    const std::vector<float> padded35 = trained(32, all40, 35);  // last chunk: 8 beans + 24 dummies
    const bool a = same(alone5, chunk5), b = same(alone35, padded35);
    std::printf("T5: alone == in a chunk of 32: %s; alone == in the padded last chunk: %s\n",
                a ? "yes" : "NO", b ? "yes" : "NO");
    if (!(a && b)) std::printf("=> train with ppo.train_chunk = 1 until this passes\n");

    // ppo.history_days = 3, 4 nights (the 4th drops the oldest day).
    const std::vector<float> h_alone5 = trained(1, {5}, 5, 3, 4);
    const std::vector<float> h_chunk5 = trained(32, first32, 5, 3, 4);
    const std::vector<float> h_alone35 = trained(1, {35}, 35, 3, 4);
    const std::vector<float> h_padded35 = trained(32, all40, 35, 3, 4);
    const std::vector<float> one_day5 = trained(1, {5}, 5, 1, 4);
    const bool c = same(h_alone5, h_chunk5), d = same(h_alone35, h_padded35),
               e = !same(h_alone5, one_day5);
    std::printf("T5 (history_days = 3): alone == in a chunk of 32: %s; alone == padded: %s; "
                "differs from history_days = 1: %s\n",
                c ? "yes" : "NO", d ? "yes" : "NO", e ? "yes" : "NO");
    return a && b && c && d && e ? 0 : 1;
}
