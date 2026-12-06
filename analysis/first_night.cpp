#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include "core/config.hpp"
#include "world/sim.hpp"

namespace {

bt::Config config(const std::string& seed) {
    bt::RawConfig raw;
    raw.load_file("data/default.ini");
    raw.load_file("data/exp/a_no_comm.ini");
    raw.set("run.seed=" + seed);
    raw.set("predators.start_count=0");
    return bt::resolve(raw);
}

// Every tick has the same observation. The only way to earn a reward is GO_HOME.
// Draw fresh actions from the current recurrent policy before each night.
int positive_control() {
    bt::Config c = config("1");
    c.max_beans = 1;
    c.train_chunk = 1;
    const bt::NetShape s = bt::NetShape::make(c.input_size, c.hidden_units, c.memory_units,
                                             c.id_bits, c.message_bits);
    const bt::Rng rng(c.seed);
    auto trainer = bt::make_trainer(c, s);
    std::vector<float> weights(s.total);
    bt::init_weights(s, weights.data(), 0, rng);
    const int ticks = c.ticks_per_day;
    std::vector<float> x(size_t(ticks) * size_t(s.I));
    std::vector<uint8_t> types(ticks), targets(size_t(ticks) * size_t(s.T)),
        signals(size_t(ticks) * size_t(s.B));
    std::vector<double> rewards(ticks);
    bt::DayLogView logs{ticks, s.I, s.T, s.B, x.data(), types.data(), targets.data(),
                         signals.data(), rewards.data(), &ticks};
    bt::ForwardScratch scratch(s);
    const int nights = 64;
    double first = 0, last = 0;
    for (int day = 0; day <= nights; ++day) {
        std::vector<float> memory(size_t(s.M)), next_memory(size_t(s.M)),
            target(size_t(s.T)), signal(size_t(s.B));
        double mean = 0.0;
        for (int t = 0; t < ticks; ++t) {
            float action[bt::ACTION_TYPES], value;
            bt::forward(s, weights.data(), x.data() + size_t(t) * size_t(s.I),
                        memory.data(), next_memory.data(), action, target.data(), signal.data(),
                        &value, scratch);
            memory.swap(next_memory);
            mean += action[bt::GO_HOME] / double(ticks);
            const uint32_t tick = uint32_t(day * ticks + t);
            double probabilities[bt::ACTION_TYPES]{action[0], action[1], action[2]};
            types[t] = uint8_t(rng.categorical(probabilities, bt::ACTION_TYPES, 0, tick,
                                               bt::ACTION_TYPE, 0));
            rewards[t] = types[t] == bt::GO_HOME ? 1.0 : 0.0;
            for (int j = 0; j < s.T; ++j)
                targets[size_t(t) * size_t(s.T) + size_t(j)] =
                    rng.bernoulli(target[j], 0, tick, bt::TARGET_BITS, uint32_t(j));
        }
        if (day == 0) first = mean;
        if (day == nights) {
            last = mean;
            break;
        }
        trainer->train({0}, weights, logs);
    }
    std::printf("rewarded action probability %.5f -> %.5f over %d updates\n", first, last, nights);
    return last >= first + 0.10 ? 0 : 1;
}

std::vector<uint64_t> evaluation_seeds() {
    std::vector<uint64_t> seeds;
    for (uint64_t s = 10001; s <= 10020; ++s) seeds.push_back(s);
    return seeds;
}

void print_trial(const char* name, const bt::ForagingTrial& trial) {
    std::printf("%s,%d,%d,%d,%d,%d\n", name, trial.day.beans_start, trial.day.fruit_picked,
                trial.day.fruit_delivered, trial.go_to, trial.invalid_target);
}

int evaluate(const std::string& seed) {
    const bt::Config c = config(seed);
    bt::Sim sim(c);
    sim.setup();
    const bt::FirstNightResult result = sim.probe_first_night(evaluation_seeds());
    const bt::TrainingProbe& probe = result.training;
    if (probe.beans != result.training_day.fed || probe.beans == 0) {
        std::fprintf(stderr, "Expected diagnostics for every fed bean\n");
        return 1;
    }
    std::fprintf(stderr,
                 "training_seed=%s beans=%d ticks=%d fed=%d training_deliveries=%d "
                 "max_logp_error=%.9g raw_adv_std=%.9g approx_kl=%.9g clip_fraction=%.9g\n",
                 seed.c_str(), result.training_day.beans_start, c.ticks_per_day, probe.beans,
                 result.training_day.fruit_delivered, probe.max_logp_error,
                 probe.advantage_std_sum / probe.beans, probe.kl_sum / probe.beans,
                 probe.clip_fraction_sum / probe.beans);
    std::puts("training_seed,evaluation_seed,condition,beans,pickups,deliveries,go_to,invalid_target");
    for (const bt::FirstNightTrial& pair : result.evaluation) {
        auto row = [&](const char* name, const bt::ForagingTrial& trial) {
            std::printf("%s,%llu,", seed.c_str(), static_cast<unsigned long long>(pair.seed));
            print_trial(name, trial);
        };
        row("before", pair.before);
        row("after", pair.after);
    }
    return probe.max_logp_error <= 1e-4 ? 0 : 1;
}

int evaluate_batches(const std::string& seed) {
    bt::Sim sim(config(seed));
    sim.setup();
    const auto results = sim.probe_rollout_batches(evaluation_seeds());
    std::puts("training_seed,evaluation_seed,updates,condition,beans,pickups,deliveries,go_to,invalid_target");
    for (const bt::RolloutBatchTrial& trial : results) {
        auto row = [&](const char* name, const bt::ForagingTrial& evaluation) {
            std::printf("%s,%llu,%d,", seed.c_str(), static_cast<unsigned long long>(trial.seed),
                        trial.updates);
            print_trial(name, evaluation);
        };
        row("frozen", trial.frozen);
        row("one_day", trial.one_day);
        row("five_days", trial.five_days);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2) {
            const std::string arg = argv[1];
            return arg == "--positive-control" ? positive_control() : evaluate(arg);
        }
        if (argc == 3 && std::string(argv[1]) == "--compare-batches")
            return evaluate_batches(argv[2]);
        std::fprintf(stderr, "usage: first_night <training seed | --positive-control | --compare-batches training_seed>\n");
        return 2;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
