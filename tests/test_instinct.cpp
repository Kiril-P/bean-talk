// T8 Instinct (docs/IMPLEMENTATION.md sections 11.1 and 22). Run from the repo root.
//  1. The scripted forager delivers fruit on every practice day.
//  2. A bean's imitated weights are bit-identical whether it trains alone (chunk 1), in a
//     full chunk of 32 or in a padded last chunk (chunk 7: 50 beans = 7 x 7 + 1).
//  3. With the instinct, day 0 of the start world delivers more fruit than without it.
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "core/config.hpp"
#include "world/sim.hpp"

static int failures = 0;
#define CHECK(cond)                                                    \
    do {                                                               \
        if (!(cond)) {                                                 \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                \
        }                                                              \
    } while (0)

static bt::Config config(const std::vector<std::string>& sets) {
    bt::RawConfig raw;
    raw.load_file("data/default.ini");
    for (const std::string& s : sets) raw.set(s);
    return bt::resolve(raw);
}

static void test_chunks() {
    std::vector<float> ref;
    for (int chunk : {1, 32, 7}) {
        const bt::Config c = config({"instinct.days=2", "instinct.steps=3",
                                     "ppo.train_chunk=" + std::to_string(chunk)});
        bt::Sim sim(c);
        sim.setup();
        CHECK(sim.practice_deliveries().size() == 2);
        for (int d : sim.practice_deliveries()) CHECK(d > 0);
        const size_t n = size_t(c.bean_start_count) * sim.shape().total;
        const std::vector<float> w(sim.weights().begin(), sim.weights().begin() + long(n));
        if (ref.empty()) {
            ref = w;
        } else {
            const bool same = std::memcmp(ref.data(), w.data(), n * sizeof(float)) == 0;
            std::printf("chunk %d vs chunk 1: %s\n", chunk, same ? "identical" : "DIFFERENT");
            CHECK(same);
        }
    }
}

static int day0_delivered(const std::vector<std::string>& sets) {
    const bt::Config c = config(sets);
    bt::Sim sim(c);
    sim.setup();
    bt::Timers timers;
    return sim.run_day(timers).fruit_delivered;
}

static void test_day0() {
    const int with = day0_delivered({});
    const int without = day0_delivered({"instinct.days=0"});
    std::printf("day 0 fruit delivered: %d with the instinct, %d without\n", with, without);
    CHECK(with > without);
}

int main() {
    test_chunks();
    test_day0();
    if (failures == 0) std::printf("test_instinct: all checks passed\n");
    return failures == 0 ? 0 : 1;
}
