// Frozen, paired daylight tests of a colony's learned messages. Never makes a night update.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "world/grid.hpp"
#include "world/setup.hpp"
#include "world/sim.hpp"

namespace bt {

class NaturalEvaluation {
    enum class Mode { intact, mute, shuffle };
    enum class Kind { warning, food };
    static constexpr int sample_limit = 16;

    struct Episode {
        uint64_t map, layout_seed, roll_seed, donor_seed;
        int copies, nights, trial;
        bool heldout;
        void identify(std::ostream& out) const {
            out << map << ',' << copies << ',' << nights << ',' << (heldout ? "heldout" : "home") << ','
                << layout_seed << ',' << trial << ',' << roll_seed;
        }
    };

    // Conditions actually observable to a sender at emission time. Messages only enter
    // the bank if that sender lived to broadcast them in the next snapshot.
    struct Emission {
        int tick, x, y, group, predator, tree, predator_x, predator_y;
        std::vector<uint8_t> message;
    };
    using Bank = std::vector<std::vector<Emission>>;
    struct Spot {
        int x, y;
    };
    struct Counts {
        int eligible = 0, matched = 0, changed = 0, better = 0, worse = 0;
        std::vector<std::string> sample;
        void write(std::ostream& s) const {
            s << ',' << eligible << ',' << matched << ',' << changed << ',' << better << ',' << worse;
        }
    };
    struct Trial {
        DayStats stats;
        Counts warning, food;
        int listening = 0, shuffled = 0, candidates = 0, food_opportunities = 0;
        int hidden_tree_pickups = 0;
    };

    static int group(const Snapshot& s, int b) { return 2 * int(s.in_city(b)) + int(s.carrying[b]); }
    static std::string bits(const std::vector<uint8_t>& message) {
        std::string result;
        for (uint8_t bit : message)
            result.push_back(bit ? '1' : '0');
        return result;
    }
    // Separate deterministic key spaces for fresh geometry, action rolls and donors.
    // The training map fits in 32 bits; the top bit stays clear (reserved for training copies).
    static uint64_t seed(uint64_t map, int trial, unsigned tag) {
        if (map > UINT32_MAX || trial < 1 || trial > 65535)
            throw std::invalid_argument("evaluation map or trial outside distinct seed domains");
        return (uint64_t(tag) << 48) | (uint64_t(trial) << 32) | map;
    }
    static std::unique_ptr<Sim> start(const Sim& morning, const Episode& e, uint64_t rolls) {
        Config cfg = morning.c_;
        cfg.seed = rolls;
        cfg.ablation = "none";
        auto sim = morning.fork_daylight(cfg);
        if (e.heldout) {
            place_trees(cfg, Rng(e.layout_seed), sim->S_, morning.day_);
            place_predators(cfg, sim->S_);
        }
        return sim;
    }

    static int visible_predator(const Sim& s, int b) {
        if (s.c_.visible_predators == 0)
            return -1;
        const auto& before = s.N_; // tick swaps buffers; this is the pre-action state
        int nearest = -1, distance = s.c_.bean_sight + 1;
        for (int q = 0; q < s.c_.pred_start_count; ++q) {
            const int d = cheb(before.bx[b], before.by[b], before.px[q], before.py[q]);
            if (d < distance) {
                nearest = q;
                distance = d;
            }
        }
        return nearest;
    }

    static Emission emission(const Sim& sim, int sender, int tick) {
        const Snapshot& before = sim.N_;
        const auto& info = sim.info_[sender];
        const uint8_t* m = sim.S_.message(sender);
        const int tree = sim.c_.visible_trees && info.nearest_tree_fruit > 0 ? info.nearest_tree : -1;
        const int predator = visible_predator(sim, sender);
        return {tick,
                before.bx[sender],
                before.by[sender],
                group(before, sender),
                predator,
                tree,
                predator >= 0 ? before.px[predator] : -1,
                predator >= 0 ? before.py[predator] : -1,
                {m, m + sim.c_.message_bits}};
    }

    static Bank collect_donors(const Sim& morning, const Episode& e) {
        auto donor = start(morning, e, e.donor_seed);
        Bank bank(size_t(morning.c_.max_beans));
        Timers timers;
        DayStats stats;
        for (int t = 0; t < donor->D_ - 1; ++t) {
            donor->tick(t, stats, timers);
            for (int b : donor->alive_)
                if (donor->S_.alive[b])
                    bank[b].push_back(emission(*donor, b, t));
        }
        return bank;
    }

    // Same frozen sender and same carried-fruit/City status, in an independent replay
    // of this identical morning/layout. Match other available cue and nearest time.
    static const Emission* match(const Bank& bank, int sender, const Emission& observed, Kind kind) {
        const Emission* best = nullptr;
        for (const Emission& other : bank[sender]) {
            if (other.group != observed.group)
                continue;
            if (kind == Kind::warning) {
                if (other.predator >= 0 || (other.tree >= 0) != (observed.tree >= 0))
                    continue;
            } else {
                if (other.tree >= 0 || (other.predator >= 0) != (observed.predator >= 0))
                    continue;
            }
            if (!best || std::abs(other.tick - observed.tick) < std::abs(best->tick - observed.tick))
                best = &other;
        }
        return best;
    }

    static Spot move(const Sim& s, int b, const Decision& d) {
        Spot spot{};
        move_bean(s.c_, s.N_, b, d, spot.x, spot.y);
        return spot;
    }

    static Decision replace_message(const Sim& s, int t, int b, int slot, const std::vector<float>& memory,
                                    const std::vector<uint8_t>& message) {
        const Config& c = s.c_;
        const auto& shape = s.shape_;
        const float* saved = &s.log_x_[s.entry(b, t) * size_t(shape.I)];
        std::vector<float> x(saved, saved + shape.I);
        const size_t base = c.visible_trees * (5 + shape.T) + c.visible_predators * 5 +
                            slot * (4 + shape.T + shape.B) + 4 + shape.T;
        for (int j = 0; j < shape.B; ++j)
            x.at(base + j) = message[j];
        std::vector<float> hidden(shape.M), target(shape.T), signal(shape.B);
        std::vector<uint8_t> tb(shape.T), sb(shape.B);
        float action[ACTION_TYPES], value;
        ForwardScratch scratch(shape);
        forward(shape, &s.weights_[size_t(b) * shape.total], x.data(), &memory[size_t(b) * shape.M],
                hidden.data(), action, target.data(), signal.data(), &value, scratch);
        Decision d;
        sample_decision(c, s.ids_, s.N_, b, uint32_t(s.day_ * s.D_ + t), s.rng_, action, target.data(),
                        signal.data(), tb.data(), sb.data(), d);
        return d;
    }

    // Direction is measured against the target's location at the decision, before it
    // (or the listener) moves. These are one-step potential moves, not survival claims.
    static void encounter(const Sim& s, const Episode& e, int t, int receiver, int slot, Kind kind,
                          const Emission& signal, const Bank& bank, const std::vector<float>& memory,
                          Counts& cnt) {
        const int sender = s.info_[receiver].heard[slot];
        const Snapshot& before = s.N_;
        const int target = kind == Kind::warning ? signal.predator : signal.tree;
        const Spot cue = kind == Kind::warning ? Spot{before.px[target], before.py[target]}
                                               : Spot{before.tx[target], before.ty[target]};
        const Spot from{before.bx[receiver], before.by[receiver]};
        const Spot actual = move(s, receiver, s.dec_[receiver]);
        const auto distance = [&](Spot p) { return cheb(p.x, p.y, cue.x, cue.y); };
        const Emission* donor = match(bank, sender, signal, kind);
        ++cnt.eligible;
        Spot alternate{-1, -1};
        Decision changed_decision;
        if (donor) {
            ++cnt.matched;
            changed_decision = replace_message(s, t, receiver, slot, memory, donor->message);
            alternate = move(s, receiver, changed_decision);
            const bool changed = actual.x != alternate.x || actual.y != alternate.y;
            cnt.changed += changed;
            const int score = (distance(actual) - distance(alternate)) * (kind == Kind::warning ? 1 : -1);
            cnt.better += score > 0;
            cnt.worse += score < 0;
            if (donor->message == signal.message &&
                (changed || changed_decision.type != s.dec_[receiver].type ||
                 changed_decision.target_id != s.dec_[receiver].target_id))
                throw std::logic_error("unchanged message failed identical-state decision replay");
        }

        // Deterministic uniform reservoir. Aggregate counts above include ALL encounters.
        const Rng sampler(e.roll_seed ^ 0x1900000000000000ULL);
        const int index = cnt.eligible <= sample_limit
                              ? cnt.eligible - 1
                              : int(sampler.uniform(uint32_t(receiver), uint32_t(s.day_ * s.D_ + t), SCRAMBLE,
                                                    kind == Kind::warning ? 0u : 1u) *
                                    cnt.eligible);
        if (index >= sample_limit)
            return;
        const auto muted =
            replace_message(s, t, receiver, slot, memory, std::vector<uint8_t>(size_t(s.c_.message_bits), 0));
        const Spot muted_move = move(s, receiver, muted);
        std::ostringstream row;
        e.identify(row);
        row << ',' << t << ',' << (kind == Kind::warning ? "warning" : "food") << ',' << sender << ','
            << receiver << ',' << slot << ',' << s.birth_[sender] << ',' << s.birth_[receiver] << ','
            << signal.tick << ',' << signal.x << ',' << signal.y << ',' << signal.group << ','
            << before.bx[sender] << ',' << before.by[sender] << ',' << from.x << ',' << from.y << ','
            << target << ',' << cue.x << ',' << cue.y << ',' << bits(signal.message) << ',' << e.donor_seed
            << ',' << (donor ? donor->tick : -1) << ',' << (donor ? bits(donor->message) : "") << ','
            << (donor ? donor->x : -1) << ',' << (donor ? donor->y : -1) << ',' << (donor ? donor->group : -1)
            << ',' << (donor ? donor->predator : -1) << ',' << (donor ? donor->tree : -1) << ','
            << int(s.dec_[receiver].type) << ',' << s.dec_[receiver].target_id << ',' << actual.x << ','
            << actual.y << ',' << (donor ? int(changed_decision.type) : -1) << ','
            << (donor ? int64_t(changed_decision.target_id) : -1) << ',' << alternate.x << ',' << alternate.y
            << ',' << int(muted.type) << ',' << muted.target_id << ',' << muted_move.x << ',' << muted_move.y
            << ',' << (!s.S_.alive[receiver]) << ',' << signal.predator << ',' << signal.predator_x << ','
            << signal.predator_y << ',' << signal.tree << ',' << s.info_[receiver].predators_seen << ','
            << s.info_[receiver].nearest_tree << ',' << s.info_[receiver].nearest_tree_fruit << ',';
        const auto& heard = s.info_[receiver];
        for (int i = 0; i < heard.heard_count; ++i) {
            if (i)
                row << ';';
            row << heard.heard[i] << '=';
            const uint8_t* m = before.message(heard.heard[i]);
            for (int j = 0; j < s.c_.message_bits; ++j)
                row << (m[j] ? '1' : '0');
        }
        row << '\n';
        if (index == int(cnt.sample.size()))
            cnt.sample.push_back(row.str());
        else
            cnt.sample.at(size_t(index)) = row.str();
    }

    static void inspect(const Sim& s, const Episode& e, int t, const std::vector<Emission>& previous,
                        const Bank& bank, const std::vector<float>& memory, Trial& result) {
        const Snapshot& before = s.N_;
        for (int receiver : s.alive_) {
            const auto& info = s.info_[receiver];
            bool warned = false, fed = false;
            for (int slot = 0; slot < info.heard_count; ++slot) {
                const int sender = info.heard[slot];
                const Emission& sent = previous[sender];
                if (sent.tick != t - 1 ||
                    !std::equal(sent.message.begin(), sent.message.end(), before.message(sender)))
                    throw std::logic_error("message provenance does not match the input tick");
                if (!warned && info.predators_seen == 0 && sent.predator >= 0) {
                    encounter(s, e, t, receiver, slot, Kind::warning, sent, bank, memory, result.warning);
                    warned = true;
                }
                if (!fed && !before.carrying[receiver] && sent.tree >= 0 && !before.emptied[sent.tree] &&
                    cheb(before.bx[receiver], before.by[receiver], before.tx[sent.tree],
                         before.ty[sent.tree]) > s.c_.bean_sight) {
                    encounter(s, e, t, receiver, slot, Kind::food, sent, bank, memory, result.food);
                    fed = true;
                }
            }
        }
    }

    struct FoodDiscovery {
        size_t tree_count;
        std::vector<uint8_t> seen, referred;
        explicit FoodDiscovery(const Config& cfg, bool enabled)
            : tree_count(size_t(cfg.tree_count)),
              seen(enabled ? size_t(cfg.max_beans) * tree_count : 0), referred(seen.size()) {}
        size_t index(int bean, int tree) const {
            return size_t(bean) * tree_count + size_t(tree);
        }
    };

    static int food_opportunities(const Sim& s, const std::vector<std::vector<int>>& previous,
                                  FoodDiscovery& discovery) {
        const Snapshot& before = s.N_;
        int count = 0;
        for (int receiver : s.alive_) {
            if (before.carrying[receiver]) continue;
            const auto& info = s.info_[receiver];
            bool opportunity = false;
            for (int slot = 0; slot < info.heard_count; ++slot) {
                for (int tree : previous[info.heard[slot]]) {
                    if (before.fruit[tree] > s.c_.fruit_per_tree &&
                        cheb(before.bx[receiver], before.by[receiver], before.tx[tree], before.ty[tree]) >
                            s.c_.bean_sight) {
                        opportunity = true;
                        if (!discovery.seen.empty()) {
                            const size_t key = discovery.index(receiver, tree);
                            if (!discovery.seen[key]) discovery.referred[key] = 1;
                        }
                    }
                }
            }
            count += opportunity;
        }
        return count;
    }

    static int observed_pickups(const Sim& s, FoodDiscovery& discovery) {
        const Snapshot& before = s.N_;
        int pickups = 0;
        for (int b : s.alive_) {
            for (int tree = 0; tree < s.c_.tree_count; ++tree) {
                if (cheb(before.bx[b], before.by[b], before.tx[tree], before.ty[tree]) <= s.c_.bean_sight)
                    discovery.seen[discovery.index(b, tree)] = 1;
            }
            const auto& d = s.dec_[b];
            if (!before.carrying[b] && s.S_.carrying[b] && d.target_kind == 0) {
                auto& referred = discovery.referred[discovery.index(b, d.target_index)];
                pickups += referred;
                referred = 0;
            }
        }
        return pickups;
    }

    static void remember_rich_trees(const Sim& s, std::vector<std::vector<int>>& previous) {
        const Snapshot& before = s.N_;
        std::vector<std::pair<int, int>> visible;
        for (int sender : s.alive_) {
            previous[sender].clear();
            if (!s.S_.alive[sender]) continue;
            visible.clear();
            for (int tree = 0; tree < s.c_.tree_count; ++tree) {
                const int distance = cheb(before.bx[sender], before.by[sender], before.tx[tree], before.ty[tree]);
                if (!before.emptied[tree] && distance <= s.c_.bean_sight)
                    visible.emplace_back(distance, tree);
            }
            std::sort(visible.begin(), visible.end());
            for (int i = 0; i < std::min(int(visible.size()), s.c_.visible_trees); ++i) {
                const int tree = visible[i].second;
                if (before.fruit[tree] > s.c_.fruit_per_tree) previous[sender].push_back(tree);
            }
        }
    }

    // Preserve all non-message inputs and the empirical bit strings within each stratum.
    // A random single cycle is a derangement for group size >1; identical strings can remain.
    static void shuffle(Sim& s, const Episode& e, int tick, Trial& r) {
        std::array<std::vector<int>, 4> groups;
        const auto messages = s.S_.msg;
        const int B = s.c_.message_bits;
        for (int b : s.alive_)
            if (s.S_.alive[b])
                groups[group(s.N_, b)].push_back(b);
        Rng rng(e.roll_seed ^ 0x1800000000000000ULL);
        for (int g = 0; g < 4; ++g) {
            auto& order = groups[g];
            if (order.size() < 2)
                continue;
            rng.shuffle(order, uint32_t(g), uint32_t(s.day_ * s.D_ + tick), SCRAMBLE);
            r.candidates += int(order.size());
            for (size_t i = 0; i < order.size(); ++i) {
                const uint8_t* source = &messages[size_t(order[(i + 1) % order.size()]) * B];
                uint8_t* dest = s.S_.message(order[i]);
                r.shuffled += !std::equal(source, source + B, dest);
                std::copy_n(source, B, dest);
            }
        }
    }

    static Trial play(Sim& s, const Episode& e, Mode mode, const Bank& bank, bool count_food = false, bool track_pickups = false) {
        Trial r;
        Timers timers;
        r.stats.beans_start = s.alive_count();
        std::vector<Emission> previous(size_t(s.c_.max_beans));
        std::vector<float> memory;
        std::vector<std::vector<int>> rich_trees(count_food ? size_t(s.c_.max_beans) : 0);
        FoodDiscovery discovery(s.c_, track_pickups);
        for (int t = 0; t < s.D_; ++t) {
            if (mode == Mode::intact)
                memory = s.h_;
            s.tick(t, r.stats, timers, nullptr); // frozen: no midpoint trainer or behavior log
            if (t > 0) {
                if (count_food) r.food_opportunities += food_opportunities(s, rich_trees, discovery);
                for (int b : s.alive_)
                    r.listening += s.info_[b].heard_count > 0;
                if (mode == Mode::intact)
                    inspect(s, e, t, previous, bank, memory, r);
            }
            if (track_pickups) r.hidden_tree_pickups += observed_pickups(s, discovery);
            if (t + 1 == s.D_)
                continue;
            if (count_food) remember_rich_trees(s, rich_trees);
            if (mode == Mode::intact) {
                for (int b : s.alive_)
                    if (s.S_.alive[b])
                        previous[b] = emission(s, b, t);
            } else if (mode == Mode::mute) {
                std::fill(s.S_.msg.begin(), s.S_.msg.end(), 0);
            } else {
                shuffle(s, e, t, r);
            }
            if (s.training_trace_ && mode != Mode::intact) s.training_trace_->record_wire(s, t);
        }
        s.day_end(r.stats);
        return r;
    }

    static Episode episode(const Sim& morning, int copies, bool heldout, int trial) {
        const auto map = morning.c_.seed;
        return {map, heldout ? seed(map, trial, 0x1100) : map,
                seed(map, trial, heldout ? 0x1201 : 0x1200),
                seed(map, trial, heldout ? 0x1301 : 0x1300), copies, morning.day_, trial, heldout};
    }
public:
    static void replay_trace(const Sim& morning, int copies, bool heldout, int trial,
                             const std::string& channel, TrainingTraceSink& trace) {
        if (!morning.alive_count()) throw std::invalid_argument("extinct checkpoint has no evaluation");
        Mode mode;
        if (channel == "intact") mode = Mode::intact;
        else if (channel == "mute") mode = Mode::mute;
        else if (channel == "shuffle") mode = Mode::shuffle;
        else throw std::invalid_argument("unknown evaluation channel " + channel);
        const auto e = episode(morning, copies, heldout, trial);
        auto sim = start(morning, e, e.roll_seed);
        sim->set_training_trace(&trace);
        const auto frozen_weights = sim->weights_; // include every slot, even if a bean is later caught
        play(*sim, e, mode, mode == Mode::intact ? collect_donors(morning, e) : Bank{});
        if (std::memcmp(sim->weights_.data(), frozen_weights.data(), frozen_weights.size() * sizeof(float)) != 0)
            throw std::logic_error("frozen weights changed during replay");
    }

    static void headers(std::ostream& eval, std::ostream& events) {
        eval << "map,copies,nights,layout,layout_seed,trial,roll_seed,channel,beans,deliveries,caught,"
                "pickups,fruit_lost,"
                "listening_decisions,eligible_warnings,matched_warnings,changed_warning_moves,intact_farther,"
                "control_farther,"
                "eligible_food,matched_food,changed_food_moves,intact_closer_food,control_closer_food,"
                "warning_samples,food_samples,shuffled_messages,shuffle_candidates\n";
        events
            << "map,copies,nights,layout,layout_seed,trial,roll_seed,tick,kind,sender,receiver,slot,sender_"
               "birth,"
               "receiver_birth,send_tick,send_x,send_y,send_group,sender_now_x,sender_now_y,receiver_x,"
               "receiver_y,"
               "target,target_x,target_y,message,donor_roll_seed,donor_tick,donor_message,donor_x,donor_y,"
               "donor_group,"
               "donor_predator,donor_tree,action,target_id,move_x,move_y,control_action,control_target_id,"
               "control_x,control_y,"
               "mute_action,mute_target_id,mute_x,mute_y,caught_this_tick,source_predator,source_predator_x,"
               "source_predator_y,source_tree,receiver_predators_seen,receiver_nearest_tree,receiver_nearest_"
               "fruit,heard_messages\n";
    }

    static void run(const Sim& morning, int copies, int trials, std::ostream& eval, std::ostream& events,
                    std::ostream* food = nullptr, bool only_mute = false) {
        if (!morning.alive_count() || !morning.c_.beans_talk || trials < 1)
            throw std::invalid_argument(
                "frozen evaluation needs a live talking colony and at least one trial");
        for (bool heldout : {false, true}) {
            for (int trial = 1; trial <= trials; ++trial) {
                const auto e = episode(morning, copies, heldout, trial);
                const Bank bank = only_mute ? Bank{} : collect_donors(morning, e);
                for (Mode mode : {Mode::intact, Mode::mute, Mode::shuffle}) {
                    if (only_mute && mode != Mode::mute) continue;
                    auto sim = start(morning, e, e.roll_seed);
                    const bool track_pickups = food && morning.c_.automatic_return;
                    const bool count_food = food && (track_pickups ||
                                                    mode == (only_mute ? Mode::mute : Mode::intact));
                    Trial r = play(*sim, e, mode, bank, count_food, track_pickups);
                    const char* channel = mode == Mode::intact ? "intact" :
                                          (mode == Mode::mute ? "mute" : "shuffle");
                    if (count_food) {
                        e.identify(*food);
                        *food << ',' << r.food_opportunities;
                        if (track_pickups) *food << ',' << channel << ',' << r.hidden_tree_pickups;
                        *food << '\n';
                    }
                    e.identify(eval);
                    eval << ',' << channel
                         << ',' << r.stats.beans_start << ',' << r.stats.fruit_delivered << ','
                         << r.stats.caught << ',' << r.stats.fruit_picked << ',' << r.stats.fruit_lost_day_end
                         << ',' << r.listening;
                    r.warning.write(eval);
                    r.food.write(eval);
                    eval << ',' << r.warning.sample.size() << ',' << r.food.sample.size() << ',' << r.shuffled
                         << ',' << r.candidates << '\n';
                    for (const auto& sample : r.warning.sample)
                        events << sample;
                    for (const auto& sample : r.food.sample)
                        events << sample;
                }
            }
        }
        eval.flush();
        events.flush();
        if (!eval || !events)
            throw std::runtime_error("failed to write frozen evaluations or encounters");
    }
};

} // namespace bt
