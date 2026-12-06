// Experimental multi-day PPO: ordinary lineage, independent worker schedule and terminal masking.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include "world/sim.hpp"

static void require(bool passes, const char* why) {
    if (!passes) throw std::runtime_error(why);
}

static void same_day(const bt::DayStats& a, const bt::DayStats& b) {
    require(a.day == b.day && a.fruit_picked == b.fruit_picked && a.fruit_delivered == b.fruit_delivered &&
            a.fruit_lost_day_end == b.fruit_lost_day_end && a.caught == b.caught && a.fed == b.fed &&
            a.starved == b.starved && a.births == b.births && a.beans_end == b.beans_end &&
            a.reward_mean == b.reward_mean && a.message_ones_frac == b.message_ones_frac &&
            a.extinct == b.extinct, "canonical lineage/day mismatch");
}

// Repeat the same two valid ticks twice within padded four-tick slots. A sample mask,
// terminal bootstrap, GRU reset or normalisation bug would change the gradient.
static void masked_returns(const bt::Config& cfg, const bt::Sim& initial) {
    const bt::NetShape shape = initial.shape();
    auto baseline = initial.weights(), masked = baseline;
    auto first = bt::make_trainer(cfg, shape), second = bt::make_trainer(cfg, shape);
    const int D = 2, padded = 8;
    std::vector<float> x(padded * shape.I, -12.f);
    std::vector<uint8_t> sig(padded * shape.B, 1), tgt(padded * shape.T, 1),
                         types(padded, bt::STAY), valid(padded);
    std::vector<double> reward(padded, 100.0);
    for (int repeat : {0, 4}) {
        for (int t = 0; t < D; ++t) {
            const int i = repeat + t;
            valid[i] = 1;
            reward[i] = t ? 0.75 : 0.;
            types[i] = t ? bt::GO_TO : bt::GO_HOME;
            for (int j = 0; j < shape.I; ++j) x[i * shape.I + j] = float((j + t) % 7) / 7;
        }
    }
    int two = 2, four = 4;
    bt::DayLogView short_log{D, shape.I, shape.T, shape.B, x.data(), types.data(),
                             tgt.data(), sig.data(), reward.data(), &two};
    bt::DayLogView long_log{padded, shape.I, shape.T, shape.B, x.data(), types.data(),
                            tgt.data(), sig.data(), reward.data(), &four, nullptr, 4, valid.data()};
    first->train({0}, baseline, short_log);
    second->train({0}, masked, long_log);
    double error = 0;
    for (size_t i = 0; i < shape.total; ++i)
        error = std::max(error, std::abs(double(baseline[i]) - masked[i]));
    std::printf("masked terminal reset vs unpadded gradient: %.9g\n", error);
    require(error <= 1e-5, "masked batch disagrees with independent short episode");
}

int main() {
    try {
        bt::RawConfig raw;
        raw.load_file("data/default.ini");
        raw.set("run.seed=11");
        raw.set("balance.trees_per_predator=12");
        raw.set("instinct.steps=40");
        raw.set("ppo.epochs=2");
        const bt::Config cfg = bt::resolve(raw);
        bt::Sim initial(cfg);
        initial.setup();
        masked_returns(cfg, initial);
        auto control = initial.fork_initial(), one = initial.fork_initial();
        auto serial = initial.fork_initial(), parallel = initial.fork_initial();
        auto sixteen = initial.fork_initial();
        int partials = 0, samples = 0;
        for (int day = 0; day < 3; ++day) {
            bt::Timers timings;
            bt::MultiDayStats ma, mb, mc;
            if (control->alive_count()) {
                const auto ordinary = control->run_day(timings);
                const auto a = one->run_multi_day(1, 2, timings, ma);
                same_day(a, ordinary);
                require(control->weights_hash() == one->weights_hash(), "one-copy weights differ");
                require(ma.trained_ticks == uint64_t(a.fed) * cfg.ticks_per_day &&
                        ma.truncated_episodes == 0 && ma.trained_episodes == a.fed,
                        "one-copy exposure incorrect");
            }
            if (!serial->alive_count()) break;
            const auto b = serial->run_multi_day(4, 1, timings, mb);
            const auto c = parallel->run_multi_day(4, 3, timings, mc);
            same_day(b, c);
            require(serial->weights_hash() == parallel->weights_hash(), "worker-dependent weights");
            require(mb.trained_episodes == b.fed * 4 && mb.trained_ticks == mc.trained_ticks &&
                    mb.truncated_episodes == mc.truncated_episodes &&
                    mb.trained_ticks <= uint64_t(b.fed) * 4 * cfg.ticks_per_day,
                    "invalid multi-copy sample counts");
            if (day == 0 && b.fed) {
                bt::MultiDayStats max_stats;
                const auto max_day = sixteen->run_multi_day(16, 8, timings, max_stats);
                same_day(b, max_day);
                require(max_stats.trained_episodes == 16 * b.fed &&
                        max_stats.trained_ticks > mb.trained_ticks &&
                        max_stats.truncated_episodes >= mb.truncated_episodes &&
                        sixteen->weights_hash() != serial->weights_hash(),
                        "16-copy treatment did not use its additional samples");
                require(control->weights_hash() != serial->weights_hash(), "extra copies had no effect");
                require(control->snapshot().alive == serial->snapshot().alive &&
                        control->snapshot().px == serial->snapshot().px, "auxiliary colony continued");
            }
            partials += mb.truncated_episodes;
            samples += int(mb.trained_ticks);
        }
        std::printf("auxiliary catch-truncated episodes: %d, total valid training ticks: %d\n", partials, samples);
        require(samples > 0 && partials > 0, "fixture did not exercise partial auxiliary episodes");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
