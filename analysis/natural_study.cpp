#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include "core/util.hpp"
#include "io/output.hpp"
#include "io/training_trace.hpp"
#include "natural_checkpoint.hpp"
#include "natural_evaluation.hpp"

namespace fs = std::filesystem;
using namespace bt;
namespace {
using Clock = std::chrono::steady_clock;

std::ofstream output(const fs::path& p) {
    std::ofstream stream(p);
    stream.exceptions(std::ios::badbit | std::ios::failbit);
    stream.precision(17);
    return stream;
}

void write_midday(std::ostream& out, uint64_t map, int day, const MiddayStats& u) {
    auto update = [&out](const PolicyUpdateStats& counts) {
        out << ',' << counts.learners << ',' << counts.epochs << ',' << counts.samples
            << ',' << counts.presentations << ',' << counts.adam_steps
            << ',' << fmt_hex64(counts.weights_before) << ',' << fmt_hex64(counts.weights_after);
    };
    out << map << ",1," << day << ',' << u.split_tick;
    update(u.midday);
    out << ',' << u.bootstrap_min << ',' << u.bootstrap_max;
    update(u.night);
    out << ',' << u.night_reward_sum << ',' << u.night_second_half_reward_sum << std::endl;
}

enum class Training { rollout_scale, long_run, midday, food };

std::ofstream food_diagnostics(const fs::path& dir, bool automatic_return) {
    auto food = output(dir / "food-opportunities.csv");
    food << "map,copies,nights,layout,layout_seed,trial,roll_seed,opportunities";
    if (automatic_return) food << ",channel,hidden_tree_pickups";
    food << '\n';
    return food;
}

struct Study {
    RawConfig raw;
    Config c;
    uint64_t identity = FNV_OFFSET;
    const int workers, trials;

    Study(char** args, int count, int overrides_begin = 4, bool food_study = false)
        : workers(std::stoi(args[2])), trials(std::stoi(args[3])) {
        raw.load_file("data/default.ini");
        if (food_study) raw.load_file("data/food_communication.ini");
        for (int i = overrides_begin; i < count; ++i) raw.set(args[i]);
        raw.set("run.seed=" + std::string(args[0]));
        raw.set("run.days=" + std::string(args[1]));
        raw.set("balance.trees_per_predator=12");
        c = resolve(raw);
        if (workers < 1 || workers > 16 || trials < 1 || trials > 99 ||
            c.days < 1 || !c.beans_talk || c.ablation != "none" || !c.sample_actions ||
            c.ppo_epochs < 1 || (food_study ? c.pred_start_count != 0 : c.pred_start_count < 1))
            throw std::runtime_error("invalid natural study settings");
        for (const auto& check : balance_checks(c))
            if (!check.passed) throw std::runtime_error(check.name + ": " + check.detail);
        for (const auto& kv : resolved_entries(raw, c)) {
            const auto line = kv.first + "=" + kv.second + "\n";
            identity = fnv1a(line.data(), line.size(), identity);
        }
    }

    void initialize(const fs::path& file) const {
        Sim initial(c);
        if (!initial.trainer().trains()) throw std::runtime_error("training unavailable");
        initial.setup();
        NaturalCheckpoint::save(initial, file, identity);
        std::cout << "initial map=" << c.seed << " hash=" << fmt_hex64(initial.weights_hash())
                  << " practice_seconds=" << initial.instinct_seconds() << std::endl;
    }

    void train(const fs::path& file, const fs::path& dir, Training mode,
               bool muted = false, bool automatic_return = false) const {
        const bool long_study = mode != Training::rollout_scale;
        const bool midday = mode == Training::midday;
        const bool food_study = mode == Training::food;
        if (midday && (c.ppo_epochs != 4 || c.ticks_per_day < 2 || c.ticks_per_day % 2))
            throw std::invalid_argument("train-midday needs an even day and four control epochs");
        fs::create_directories(dir / "checkpoints");
        std::ofstream ledger;
        if (midday) {
            ledger = output(dir / "midday-updates.csv");
            ledger << "map,copies,day,split_tick,midday_learners,midday_epochs,midday_samples,"
                      "midday_presentations,midday_adam_steps,midday_weights_before,midday_weights_after,"
                      "midday_bootstrap_min,midday_bootstrap_max,night_learners,night_epochs,night_samples,"
                      "night_presentations,night_adam_steps,night_weights_before,night_weights_after,"
                      "night_reward_sum,night_second_half_reward_sum\n";
        }
        auto days = output(dir / "days.csv"), arms = output(dir / "arms.csv");
        auto checkpoints = output(dir / "checkpoints.csv"), eval = output(dir / "evaluations.csv");
        auto events = output(dir / "events.csv");
        auto params = output(dir / "resolved.txt");
        for (const auto& kv : resolved_entries(raw, c)) params << kv.first << " = " << kv.second << '\n';
        params.close();
        days << "map,copies,day,beans_start,caught,fruit_picked,fruit_delivered,fruit_lost_day_end,fed,starved,births,beans_end,trained_ticks,trained_episodes,truncated_episodes,rollout_seconds,training_seconds,weights_hash\n";
        arms << "map,copies,days_run,beans_end,weights_hash\n";
        checkpoints << "map,copies,nights,weights_hash,bytes,filename\n";
        NaturalEvaluation::headers(eval, events);
        std::ofstream food;
        if (food_study) food = food_diagnostics(dir, automatic_return);
        Config training = c;
        training.automatic_return = automatic_return;
        if (muted) {
            training.ablation = "silence";
            training.ablation_from_day = 0;
        }
        const std::vector<int> arms_to_run = long_study ? std::vector<int>{1} : std::vector<int>{1, 4, 16};
        for (int copies : arms_to_run) {
            Sim colony(training); // pristine canonical optimizer, same pre-trained weights in all arms
            NaturalCheckpoint::load(colony, file, identity);
            if (colony.day() != 0) throw std::runtime_error("training must start at sunrise zero");
            std::unique_ptr<TrainingTrace> trace;
            if (long_study) {
                trace = std::make_unique<TrainingTrace>(dir / "trajectory.bin.gz", training,
                    git_sha() + std::string(" config=") + fmt_hex64(identity) +
                    (midday ? " mode=midday" : (muted ? " mode=muted" : "")) +
                    (automatic_return ? " automatic_return=1" : ""));
                colony.set_training_trace(trace.get());
            }
            for (;;) {
                const int n = colony.day();
                const bool checkpoint = food_study ? (n == 0 || n == c.days || n == 100 ||
                                                       n == 500 || n == 1000)
                                                   : (n == 0 || n == 10 || n == 30 || n == c.days ||
                                                      (long_study && (n == 100 || n == 200)));
                if (checkpoint) {
                    auto rel = fs::path("checkpoints") / ("day-" + std::to_string(n) +
                                     "-copies-" + std::to_string(copies) + ".bin");
                    if (!n) fs::create_hard_link(file, dir / rel);
                    else NaturalCheckpoint::save(colony, dir / rel, identity);
                    checkpoints << c.seed << ',' << copies << ',' << n << ','
                                << fmt_hex64(colony.weights_hash()) << ',' << fs::file_size(dir/rel)
                                << ',' << rel.generic_string() << std::endl;
                    Config evaluation = c;
                    evaluation.automatic_return = automatic_return;
                    Sim restored(evaluation);
                    NaturalCheckpoint::load(restored, dir / rel, identity);
                    if (restored.day() != n || restored.weights_hash() != colony.weights_hash())
                        throw std::runtime_error("on-disk checkpoint disagrees with training colony");
                    NaturalEvaluation::run(restored, copies, trials, eval, events, food_study ? &food : nullptr, muted);
                    eval.flush();
                    events.flush();
                }
                if (n == c.days) break;
                Timers t;
                MultiDayStats m;
                MiddayStats updates;
                DayStats d = midday ? colony.run_midday(t, m, updates) : colony.run_multi_day(copies, workers, t, m);
                if (midday) write_midday(ledger, c.seed, d.day, updates);
                days << c.seed << ',' << copies << ',' << d.day << ',' << d.beans_start << ','
                     << d.caught << ',' << d.fruit_picked << ',' << d.fruit_delivered << ','
                     << d.fruit_lost_day_end << ',' << d.fed << ',' << d.starved << ',' << d.births
                     << ',' << d.beans_end << ',' << m.trained_ticks << ',' << m.trained_episodes
                     << ',' << m.truncated_episodes << ',' << m.rollout_seconds << ','
                     << m.training_seconds << ',' << fmt_hex64(colony.weights_hash()) << std::endl;
                if (d.extinct) break;
            }
            if (trace) {
                colony.set_training_trace(nullptr);
                trace->close();
            }
            arms << c.seed << ',' << copies << ',' << colony.day() << ',' << colony.alive_count()
                 << ',' << fmt_hex64(colony.weights_hash()) << std::endl;
            std::cout << "map=" << c.seed << " copies=" << copies << " nights=" << colony.day()
                      << " alive=" << colony.alive_count() << std::endl;
        }
        days.close(); arms.close(); checkpoints.close(); eval.close(); events.close();
        if (midday) ledger.close();
        if (food_study) food.close();
    }

    void benchmark(const fs::path& file, const fs::path& path) const {
        Sim colony(c);
        NaturalCheckpoint::load(colony, file, identity);
        auto start = Clock::now();
        int nights = 0;
        while (nights < std::min(2,c.days) && colony.alive_count()) {
            Timers t;
            MultiDayStats m;
            colony.run_multi_day(16, workers, t, m);
            ++nights;
        }
        auto out = output(path);
        out << "workers,nights,seconds,weights_hash,beans\n" << workers << ',' << nights << ','
            << std::chrono::duration<double>(Clock::now()-start).count() << ','
            << fmt_hex64(colony.weights_hash()) << ',' << colony.alive_count() << '\n';
        out.close();
    }
};

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "version") {
            std::cout << git_sha() << ' ' << (git_dirty() ? "dirty" : "clean") << '\n';
            return 0;
        }
        if (argc < 8) throw std::runtime_error(
            "usage: natural_study init|train|train-long|train-midday|benchmark|replay|replay-trace|food-init|food-train|food-muted|food-replay|food-train-home|food-muted-home|food-replay-home COPIED_MORNING OUTPUT MAP NIGHTS WORKERS TRIALS [key=value ...]");
        std::string op = argv[1];
        const bool single_trace = op == "replay-trace";
        if (single_trace && argc < 11)
            throw std::invalid_argument("replay-trace requires layout, trial and channel after TRIALS");
        const bool automatic_return = op == "food-train-home" || op == "food-muted-home" ||
                                      op == "food-replay-home";
        const bool food_study = op == "food-init" || op == "food-train" || op == "food-muted" ||
                                op == "food-replay" || automatic_return;
        Study study(argv + 4, argc - 4, single_trace ? 7 : 4, food_study);
        if (op == "init" || op == "food-init") study.initialize(argv[2]);
        else if (op == "food-train" || op == "food-muted" || op == "food-train-home" || op == "food-muted-home")
            study.train(argv[2], argv[3], Training::food,
                        op == "food-muted" || op == "food-muted-home", automatic_return);
        else if (op == "train") study.train(argv[2], argv[3], Training::rollout_scale);
        else if (op == "train-long") study.train(argv[2], argv[3], Training::long_run);
        else if (op == "train-midday") study.train(argv[2], argv[3], Training::midday);
        else if (op == "benchmark") study.benchmark(argv[2], argv[3]);
        else if (op == "replay" || op == "food-replay" || op == "food-replay-home" || single_trace) {
            study.c.automatic_return = automatic_return;
            Sim colony(study.c);
            NaturalCheckpoint::load(colony, argv[2], study.identity);
            auto name = fs::path(argv[2]).stem().string();
            auto pos = name.find("-copies-");
            if (pos == name.npos) throw std::runtime_error("invalid checkpoint filename");
            const int copies = std::stoi(name.substr(pos+8));
            if (single_trace) {
                std::string layout = argv[8], channel = argv[10];
                const int trial = std::stoi(argv[9]);
                if ((layout != "home" && layout != "heldout") || trial < 1 || trial > study.trials ||
                    (channel != "intact" && channel != "mute" && channel != "shuffle"))
                    throw std::invalid_argument("invalid layout, trial or channel");
                if (fs::exists(argv[3])) throw std::runtime_error("trace output already exists");
                std::string provenance = std::string(git_sha()) + " config=" + fmt_hex64(study.identity) +
                    " checkpoint=" + name + " layout=" + layout + " trial=" + std::to_string(trial) +
                    " channel=" + channel;
                TrainingTrace trace(argv[3], study.c, provenance);
                NaturalEvaluation::replay_trace(colony, copies, layout == "heldout", trial, channel, trace);
                trace.close();
            } else {
                fs::create_directories(argv[3]);
                auto eval = output(fs::path(argv[3])/"evaluations.csv");
                auto events = output(fs::path(argv[3])/"events.csv");
                NaturalEvaluation::headers(eval, events);
                std::ofstream food;
                if (food_study) food = food_diagnostics(argv[3], automatic_return);
                NaturalEvaluation::run(colony, copies, study.trials, eval, events,
                                       food_study ? &food : nullptr);
                eval.close(); events.close();
                if (food_study) food.close();
            }
        } else throw std::runtime_error("unknown operation");
    } catch (const std::exception& error) {
        std::cerr << "natural_study: " << error.what() << '\n';
        return 1;
    }
}
