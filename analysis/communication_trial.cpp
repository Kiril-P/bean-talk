// Paired interventions on copies of the same morning. The training colony is never muted.
#include <algorithm>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>
#include "world/sim.hpp"

namespace bt {
class CommunicationTrial {
    // Morning resets memory and daily counts. Training begins with fresh optimizer state
    // in both arms, immediately after the same message-free practice.
    static void copy_morning(const Sim& from, Sim& to) {
        to.S_ = from.S_;
        to.weights_ = from.weights_;
        to.h_ = from.h_;
        to.birth_ = from.birth_;
        to.next_birth_ = from.next_birth_;
        to.day_ = from.day_;
    }

    struct Choice {
        int bean, x, y;
        bool heard;
    };

    static void evaluate(const Sim& training, int trials) {
        for (int trial = 1; trial <= trials; ++trial) {
            std::vector<Choice> reference;
            for (const char* mode : {"none", "silence", "scramble"}) {
                Config cfg = training.c_;
                cfg.seed = 1000000 + training.c_.seed * 100 + trial;
                cfg.ablation = mode;
                cfg.ablation_from_day = 0;
                Sim evaluation(cfg);
                copy_morning(training, evaluation);
                DayStats stats;
                stats.beans_start = training.alive_count();
                Timers timers;
                int changed = 0, listeners = 0;
                for (int tick = 0; tick < evaluation.D_; ++tick) {
                    evaluation.tick(tick, stats, timers);
                    // Tick zero has silent inputs in every arm. At tick one positions,
                    // neighbours, weights and RNG draws still match across the three arms.
                    if (tick != 1) continue;
                    size_t index = 0;
                    for (int b : evaluation.alive_) {
                        int x, y;
                        // After tick's swap, N_ holds the identical pre-decision snapshot.
                        move_bean(cfg, evaluation.N_, b, evaluation.dec_[b], x, y);
                        const bool heard = evaluation.info_[b].heard_count > 0;
                        listeners += heard;
                        if (cfg.ablation == "none") {
                            reference.push_back({b, x, y, heard});
                        } else {
                            const auto& original = reference.at(index);
                            if (b != original.bean || heard != original.heard)
                                throw std::runtime_error("unpaired listener");
                            changed += heard && (x != original.x || y != original.y);
                        }
                        ++index;
                    }
                    if (index != reference.size()) throw std::runtime_error("unpaired cohort");
                }
                evaluation.day_end(stats);
                std::printf("%llu,%.1f,%d,%d,%s,%d,%d,%d,%d,%d\n",
                            (unsigned long long)training.c_.seed, cfg.teamwork_weight,
                            training.day_, trial, mode, stats.beans_start, stats.fruit_delivered,
                            stats.caught, changed, listeners);
            }
        }
        std::fflush(stdout);
    }

public:
    static void run(const std::string& seed, int trials, int nights, char** overrides, int count) {
        RawConfig raw;
        raw.load_file("data/default.ini");
        raw.set("run.seed=" + seed);
        raw.set("balance.trees_per_predator=12");
        for (int i = 0; i < count; ++i) raw.set(overrides[i]);
        Config cfg = resolve(raw);
        std::fprintf(stderr, "map=%s learning_rate=%.6g discount=%.6g predators=%d\n",
                     seed.c_str(), cfg.learning_rate, cfg.discount, cfg.pred_start_count);
        Sim initial(cfg);
        initial.setup();
        std::puts("map,team_weight,nights,trial,channel,beans,deliveries,caught,changed_moves,listeners");
        for (double weight : {0.5, 0.9}) {
            cfg.teamwork_weight = weight;
            Sim colony(cfg);
            copy_morning(initial, colony);
            Timers timers;
            for (int day = 0; day <= nights; ++day) {
                if (day == 0 || day == 10 || day == nights) evaluate(colony, trials);
                if (day == nights) break;
                const DayStats stats = colony.run_day(timers);
                if (stats.extinct) {
                    std::fprintf(stderr, "extinct map=%s weight=%.1f after %d nights\n",
                                 seed.c_str(), weight, day + 1);
                    break;
                }
            }
        }
    }
};
}

int main(int argc, char** argv) {
    try {
        if (argc < 4) throw std::runtime_error("usage: communication_trial MAP TRIALS NIGHTS [key=value ...]");
        int trials = std::stoi(argv[2]), nights = std::stoi(argv[3]);
        if (trials < 1 || trials > 99 || nights < 1) throw std::runtime_error("invalid trial count or horizon");
        bt::CommunicationTrial::run(argv[1], trials, nights, argv + 4, argc - 4);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
