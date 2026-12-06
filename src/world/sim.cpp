#include "world/sim.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

#include "agents/predators.hpp"
#include "core/hash.hpp"
#include "core/parallel.hpp"
#include "nn/rollout_workers.hpp"
#include "world/grid.hpp"
#include "world/setup.hpp"

namespace bt {

const char* const PHASE_NAMES[PH_COUNT] = {"sense",     "decide",   "move",  "allgather",
                                           "resolve",   "predators", "rank_feed", "train",
                                           "births",    "io"};

namespace {

typedef std::chrono::steady_clock Clock;

double since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

}  // namespace

Sim::Sim(const Config& c, bool practice) : Sim(c, practice, false) {}

Sim::Sim(const Config& c, bool practice, bool daylight_only)
    : c_(c),
      rng_(c.seed),
      ids_(IdSpace::from(c)),
      shape_(NetShape::make(c.input_size, c.hidden_units, c.memory_units, c.id_bits,
                            c.message_bits)),
      D_(c.ticks_per_day),
      trainer_(practice || daylight_only ? nullptr : make_trainer(c, shape_, group_comm().size)),
      auxiliary_day_(daylight_only),
      practice_(practice),
      gtick_base_(practice ? PRACTICE_TICK0 : 0) {
    const size_t nb = size_t(c.max_beans), D = size_t(D_);
    comm_ = group_comm();
#ifdef BT_MPI
    comm_.pending.clear();
#endif
    use_grid_ = c.sensing == "grid";
    const size_t ns = size_t(slot_count(c.max_beans, comm_.size));  // this rank's beans
    sig_now_.assign(nb * size_t(c.message_bits), 0);
    S_.allocate(c);
    N_.allocate(c);
    weights_.assign(ns * shape_.total, 0.0f);
    h_.assign(nb * size_t(c.memory_units), 0.0f);
    birth_.assign(nb, 0);
    deliveries_today_.assign(nb, 0);
    talk_ticks_today_.assign(nb, 0);
    log_x_.assign(ns * D * size_t(c.input_size), 0.0f);
    log_type_.assign(nb * D, 0);
    log_tgt_.assign(ns * D * size_t(c.id_bits), 0);
    log_sig_.assign(ns * D * size_t(c.message_bits), 0);
    log_r_.assign(nb * D, 0.0);
    log_len_.assign(nb, 0);
    dec_.assign(nb, Decision());
    info_.assign(nb, SenseInfo());
    own_.assign(nb, 0.0);
    chase_.assign(size_t(c.pred_start_count), -1);
    type_p_.assign(nb * ACTION_TYPES, 0.0f);
    tgt_p_.assign(nb * size_t(c.id_bits), 0.0f);
    sig_p_.assign(nb * size_t(c.message_bits), 0.0f);
    value_.assign(nb, 0.0f);
    h_new_.assign(nb * size_t(c.memory_units), 0.0f);
}

void Sim::setup() {
    place_trees(c_, rng_, S_);
    place_predators(c_, S_);
    for (int b = 0; b < c_.bean_start_count; ++b) {
        S_.alive[size_t(b)] = 1;
        S_.bx[size_t(b)] = S_.city;
        S_.by[size_t(b)] = S_.city;
        S_.carrying[size_t(b)] = 0;
        if (comm_.owns(b)) init_weights(shape_, &weights_[slot(b) * shape_.total], b, rng_);
        birth_[size_t(b)] = next_birth_++;
    }
    std::fill(S_.msg.begin(), S_.msg.end(), 0);
    std::fill(h_.begin(), h_.end(), 0.0f);
    day_ = 0;
    if (!practice_ && c_.instinct_days > 0 && c_.bean_start_count > 0) learn_instinct();
}

// Section 11.1. A copy of the world with the same trees and starting beans but no predators
// and no messages runs instinct.days practice days, every starting bean driven by the
// scripted forager. Then every starting bean learns to copy its own practice actions. The
// real world is untouched: day 0 starts exactly as section 6 sets it up.
void Sim::learn_instinct() {
    const Clock::time_point t0 = Clock::now();
    Config pc = c_;
    pc.uneven_fruit = false;  // All study ecologies start from the same foraging instinct.
    pc.pred_start_count = 0;
    pc.beans_talk = false;
    pc.ablation = "none";
    pc.instinct_days = 0;
    pc.comm_log_every = 0;
    Sim p(pc, /*practice=*/true);
    p.setup();

    // Favourite trees: the tree indices shuffled with INSTINCT_TREE draws; bean b gets
    // position b mod T, so every tree is the favourite of one or two starting beans.
    std::vector<int> perm(size_t(c_.tree_count));
    for (int X = 0; X < c_.tree_count; ++X) perm[size_t(X)] = X;
    rng_.shuffle(perm, WORLD, PRACTICE_TICK0, INSTINCT_TREE);
    p.favourite_.assign(size_t(c_.max_beans), -1);
    for (int b = 0; b < c_.bean_start_count; ++b)
        p.favourite_[size_t(b)] = perm[size_t(b % c_.tree_count)];

    const int K = c_.instinct_days;
    const size_t nk = static_cast<size_t>(K);
    std::vector<std::vector<float>> xs(nk);
    std::vector<std::vector<uint8_t>> types(nk), tgts(nk), sigs(nk);
    std::vector<std::vector<double>> rews(nk);
    std::vector<std::vector<int>> lens(nk);
    practice_deliveries_.clear();
    for (int k = 0; k < K; ++k) {
        const DayStats st = p.run_practice_day();
        practice_deliveries_.push_back(st.fruit_delivered);
        xs[size_t(k)] = p.log_x_;
        types[size_t(k)] = p.log_type_;
        tgts[size_t(k)] = p.log_tgt_;
        sigs[size_t(k)] = p.log_sig_;
        rews[size_t(k)] = p.log_r_;
        lens[size_t(k)] = p.log_len_;
        p.morning_reset();
    }
    std::vector<DayLogView> days(nk);
    for (int k = 0; k < K; ++k) {
        DayLogView& L = days[size_t(k)];
        L.D = D_;
        L.I = c_.input_size;
        L.T = c_.id_bits;
        L.B = c_.message_bits;
        L.x = xs[size_t(k)].data();
        L.type = types[size_t(k)].data();
        L.tgt = tgts[size_t(k)].data();
        L.sig = sigs[size_t(k)].data();
        L.r = rews[size_t(k)].data();  // the critic's targets (instinct.train_value)
        L.len = lens[size_t(k)].data();
    }
    std::vector<int> beans;  // this rank's starting beans (section 20.4)
    for (int b = 0; b < c_.bean_start_count; ++b)
        if (comm_.owns(b)) beans.push_back(b);
    trainer_->imitate(beans, weights_, days);
    instinct_seconds_ = since(t0);
}

DayStats Sim::run_practice_day() {
    DayStats stats;
    Timers timers;
    stats.day = day_;
    stats.beans_start = alive_count();
    std::fill(deliveries_today_.begin(), deliveries_today_.end(), 0);
    std::fill(talk_ticks_today_.begin(), talk_ticks_today_.end(), 0);
    std::fill(log_len_.begin(), log_len_.end(), 0);
    for (int t = 0; t < D_; ++t) tick(t, stats, timers);
    day_end(stats);
    return stats;
}

// The scripted forager (section 11.1), from what bean b sensed this tick: carrying, go home;
// else go to the nearest visible tree (the first tree slot); else go to its favourite tree.
// It never stays and never signals.
void Sim::teacher_decision(int b, int t) {
    const size_t bi = size_t(b);
    const int T = c_.id_bits, B = c_.message_bits;
    Decision& d = dec_[bi];
    d = Decision();
    uint8_t* tb = log_tgt(b, t);
    std::fill(tb, tb + T, 0);
    std::fill(log_sig(b, t), log_sig(b, t) + B, 0);
    if (S_.carrying[bi]) {
        d.type = GO_HOME;
    } else {
        int X = info_[bi].nearest_tree;
        if (X < 0 && informed_teacher_) {  // perfect information: nearest tree with fruit
            int best = -1;
            for (int Y = 0; Y < c_.tree_count; ++Y) {
                if (S_.emptied[size_t(Y)]) continue;
                const int d = cheb(S_.bx[bi], S_.by[bi], S_.tx[size_t(Y)], S_.ty[size_t(Y)]);
                if (best < 0 || d < best) {
                    best = d;
                    X = Y;
                }
            }
        }
        if (X < 0) X = favourite_[bi];
        d.type = GO_TO;
        d.target_id = ids_.tree_id(X);
        d.target_kind = 0;
        d.target_index = X;
        d.target_valid = true;
        for (int j = 0; j < T; ++j) tb[j] = uint8_t((d.target_id >> (T - 1 - j)) & 1u);
    }
    log_type_[entry(b, t)] = d.type;
}

// The study modes copy weights and logs by bean index, so they run with one rank per map
// (where a bean's slot is its index).
void Sim::one_rank_only() const {
    if (comm_.size > 1) throw std::logic_error("the study modes need one rank per map");
}

int Sim::alive_count() const {
    int n = 0;
    for (int b = 0; b < c_.max_beans; ++b) n += S_.alive[size_t(b)];
    return n;
}

uint64_t Sim::weights_hash() const {
    // Per-bean hashes from each bean's owner, gathered, then combined in bean-index order
    // (section 20.4), so the hash is the same on any number of ranks.
    std::vector<uint64_t> per_bean(size_t(c_.max_beans), 0);
    for (int b = 0; b < c_.max_beans; ++b)
        if (S_.alive[size_t(b)] && comm_.owns(b))
            per_bean[size_t(b)] = bean_hash(&weights_[slot(b) * shape_.total], shape_.total);
    comm_.sum_u64(per_bean);
    uint64_t h = FNV_OFFSET;
    for (int b = 0; b < c_.max_beans; ++b) {
        if (!S_.alive[size_t(b)]) continue;
        h = fnv1a_u64(uint64_t(b), h);
        h = fnv1a_u64(per_bean[size_t(b)], h);
    }
    return h;
}

DayStats Sim::run_day(Timers& timers) {
    DayStats stats = run_daylight(timers);
    night(stats, timers);
    return stats;
}

void Sim::copy_morning_to(Sim& target) const {
    target.S_ = S_;
    target.weights_ = weights_;
    target.h_ = h_;
    target.birth_ = birth_;
    target.next_birth_ = next_birth_;
    target.day_ = day_;
}

std::unique_ptr<Sim> Sim::fork_initial() const {
    one_rank_only();
    if (day_ != 0 || practice_ || auxiliary_day_) throw std::logic_error("expected a training colony at day zero");
    auto target = std::make_unique<Sim>(c_);
    copy_morning_to(*target);
    return target;
}

std::unique_ptr<Sim> Sim::fork_daylight(const Config& cfg) const {
    one_rank_only();
    if (cfg.max_beans != c_.max_beans || cfg.tree_count != c_.tree_count ||
        cfg.pred_start_count != c_.pred_start_count || cfg.ticks_per_day != D_ ||
        cfg.input_size != c_.input_size || cfg.hidden_units != c_.hidden_units ||
        cfg.memory_units != c_.memory_units || cfg.message_bits != c_.message_bits ||
        cfg.id_bits != c_.id_bits) throw std::invalid_argument("different replay world or neural shape");
    std::unique_ptr<Sim> target(new Sim(cfg, false, true));
    copy_morning_to(*target);
    return target;
}

DayStats Sim::run_multi_day(int copies, int workers, Timers& timers, MultiDayStats& multi) {
    one_rank_only();
    if (copies < 1 || copies > 16 || workers < 1 || !trainer_ || !trainer_->trains() ||
        c_.ppo_epochs < 1)
        throw std::invalid_argument("multi-day training needs 1..16 copies and a live PPO trainer");
    multi = {};
    // Make all morning copies before advancing the canonical colony. The top bit tags
    // auxiliary RNG streams; the map seed is kept in the low 32 bits. Global tick already
    // includes the night. Copies 1..3 therefore use the same streams in the 4 and 16 arms.
    if (c_.seed > UINT32_MAX) throw std::invalid_argument("multi-day map seed must fit 32 bits");
    const auto rollout_start = Clock::now();
    std::vector<std::unique_ptr<Sim>> auxiliary;
    for (int k = 1; k < copies; ++k) {
        Config cfg = c_;
        cfg.seed = (uint64_t(1) << 63) | (uint64_t(k) << 32) | c_.seed;
        auxiliary.push_back(fork_daylight(cfg));
    }
    DayStats stats;
    run_rollout_workers(copies, workers, [&](int k) {
        if (k == 0) stats = run_daylight(timers);
        else {
            Timers local;
            auxiliary[size_t(k - 1)]->run_daylight(local);
        }
    });
    multi.rollout_seconds = since(rollout_start);
    const auto train_before = timers.seconds[PH_TRAIN];
    night(stats, timers, nullptr, &auxiliary, workers, &multi);
    multi.training_seconds = timers.seconds[PH_TRAIN] - train_before;
    return stats;
}

DayStats Sim::run_midday(Timers& timers, MultiDayStats& multi, MiddayStats& updates) {
    one_rank_only();
    if (practice_ || auxiliary_day_ || !trainer_ || !trainer_->trains() ||
        c_.ppo_epochs != 4 || D_ < 2 || D_ % 2)
        throw std::invalid_argument("midday study requires an even real day and a four-epoch PPO control");
    multi = {};
    updates = {};
    updates.split_tick = D_ / 2;
    const size_t size = size_t(c_.max_beans) * D_;
    MiddayLog log{std::vector<float>(size), std::vector<float>(size), updates};
    const auto start = Clock::now();
    const double train_before = timers.seconds[PH_TRAIN];
    DayStats stats = run_daylight(timers, nullptr, &log);
    const double prefix_seconds = timers.seconds[PH_TRAIN] - train_before;
    multi.rollout_seconds = since(start) - prefix_seconds;
    night(stats, timers, nullptr, nullptr, 1, &multi, &log);
    multi.training_seconds = timers.seconds[PH_TRAIN] - train_before;
    // Keep days.csv compatible: these are fed full-day trajectories used at night.
    // The separate update ledger includes all additional midday learners and exposures.
    multi.trained_ticks = updates.night.samples;
    multi.trained_episodes = updates.night.learners;
    return stats;
}

void Sim::prefix_update(MiddayLog& log) {
    const int split = log.updates.split_tick;
    const uint32_t next_tick = uint32_t(day_) * uint32_t(D_) + uint32_t(split);
    // Evaluate V(s_split) under the original policy, with its uninterrupted
    // recurrent state. All scratch is private, and sensing uses a counter RNG:
    // neither the bootstrap nor training advances the actual next decision.
    SenseScratch sense_scratch;
    SenseInfo info;
    ForwardScratch neural_scratch(shape_);
    std::vector<float> x(shape_.I), next_memory(shape_.M), action(ACTION_TYPES),
                       target(shape_.T), signal(shape_.B), bootstrap(c_.max_beans);
    std::vector<int> living;
    for (int b = 0; b < c_.max_beans; ++b) {
        if (!S_.alive[b]) continue;
        sense_bean(S_, c_, ids_, b, next_tick, rng_, x.data(), info, sense_scratch);
        forward(shape_, &weights_[slot(b) * shape_.total], x.data(), &h_[size_t(b) * shape_.M],
                next_memory.data(), action.data(), target.data(), signal.data(), &bootstrap[b], neural_scratch);
        if (!std::isfinite(bootstrap[b])) throw std::runtime_error("nonfinite prefix bootstrap");
        if (living.empty()) log.updates.bootstrap_min = log.updates.bootstrap_max = bootstrap[b];
        else {
            log.updates.bootstrap_min = std::min(log.updates.bootstrap_min, bootstrap[b]);
            log.updates.bootstrap_max = std::max(log.updates.bootstrap_max, bootstrap[b]);
        }
        living.push_back(b);
    }
    update_policy(living, log, split, 2, bootstrap.data(), log.updates.midday);
}

void Sim::update_policy(const std::vector<int>& beans, MiddayLog& log, int ticks, int epochs,
                        const float* bootstrap, PolicyUpdateStats& counts) {
    auto view = day_log();
    view.update_ticks = ticks;
    view.epochs = epochs;
    view.behavior_logp = log.behavior_logp.data();
    view.behavior_value = log.behavior_value.data();
    view.bootstrap = bootstrap;
    counts.weights_before = weights_hash();
    counts.learners = int(beans.size());
    counts.epochs = epochs;
    for (int b : beans) {
        if (log_len_[size_t(b)] != ticks) throw std::logic_error("incomplete midday study trajectory");
        counts.samples += ticks;
    }
    if (!beans.empty()) trainer_->train(beans, weights_, view);
    counts.presentations = counts.samples * epochs;
    counts.adam_steps = uint64_t(beans.size()) * epochs;
    for (int b : beans) {
        const auto first = weights_.begin() + long(slot(b) * shape_.total);
        if (!std::all_of(first, first + shape_.total, [](float v) { return std::isfinite(v); }))
            throw std::runtime_error("nonfinite midday study weights");
    }
    counts.weights_after = weights_hash();
}

void Sim::train_multi(const std::vector<int>& fed, const std::vector<std::unique_ptr<Sim>>& auxiliary,
                      int workers, MultiDayStats& multi) {
    if (auxiliary.empty()) {
        // Numerical control: the original batch, optimiser, chunking, padding and ordering.
        trainer_->train(fed, weights_, day_log());
        multi.trained_ticks = uint64_t(fed.size()) * D_;
        multi.trained_episodes = int(fed.size());
    } else {
        // Pack only valid prefixes. All copies use morning slot IDs, before canonical births.
        const int copies = int(auxiliary.size()) + 1, ticks = copies * D_;
        const size_t entries = size_t(fed.back() + 1) * ticks;
        std::vector<float> x(entries * shape_.I);
        std::vector<uint8_t> type(entries), target(entries * shape_.T), signal(entries * shape_.B),
                             valid(entries);
        std::vector<double> rewards(entries);
        std::vector<int> lengths(size_t(fed.back() + 1));
        for (int b : fed) {
            for (int k = 0; k < copies; ++k) {
                const Sim& copy = k == 0 ? *this : *auxiliary[size_t(k - 1)];
                const int len = copy.log_len_[size_t(b)];
                if (len < 1 || len > D_ || (k == 0 && len != D_))
                    throw std::logic_error("missing or invalid rollout prefix for a fed bean");
                const size_t src = size_t(b) * D_, dest = size_t(b) * ticks + size_t(k) * D_;
                std::copy_n(copy.log_x_.data() + src * shape_.I, size_t(len) * shape_.I,
                            x.data() + dest * shape_.I);
                std::copy_n(copy.log_type_.data() + src, len, type.data() + dest);
                std::copy_n(copy.log_tgt_.data() + src * shape_.T, size_t(len) * shape_.T,
                            target.data() + dest * shape_.T);
                std::copy_n(copy.log_sig_.data() + src * shape_.B, size_t(len) * shape_.B,
                            signal.data() + dest * shape_.B);
                std::copy_n(copy.log_r_.data() + src, len, rewards.data() + dest);
                std::fill_n(valid.data() + dest, len, uint8_t(1));
                lengths[size_t(b)] += len;
                multi.trained_ticks += len;
                ++multi.trained_episodes;
                multi.truncated_episodes += len < D_;
            }
        }
        DayLogView batch{ticks, shape_.I, shape_.T, shape_.B, x.data(), type.data(), target.data(),
                         signal.data(), rewards.data(), lengths.data(), nullptr, D_, valid.data(), workers};
        trainer_->train(fed, weights_, batch);
    }
    for (int b : fed) {
        const auto begin = weights_.begin() + long(slot(b) * shape_.total);
        if (!std::all_of(begin, begin + shape_.total, [](float w) { return std::isfinite(w); }))
            throw std::runtime_error("nonfinite trained weights");
    }
}

FirstNightResult Sim::probe_first_night(const std::vector<uint64_t>& seeds) {
    one_rank_only();
    if (practice_ || day_ != 0 || c_.pred_start_count != 0 || c_.beans_talk ||
        alive_count() != c_.bean_start_count || c_.bean_start_count <= 0 ||
        !trainer_->trains() || c_.ppo_epochs <= 0 || seeds.empty())
        throw std::runtime_error("first-night probe requires a fresh predator-free, silent PPO run");

    const Snapshot morning = S_;
    const std::vector<float> before = weights_;
    FirstNightResult result;
    Timers timers;
    result.training_day = run_daylight(timers);
    night(result.training_day, timers, &result.training);

    // With no catches, either all original slots survive and births fill unused slots,
    // or some original slots starve and no births occur. Restore the original cohort
    // for both evaluations. Starved beans keep their original weights.
    for (uint64_t seed : seeds)
        result.evaluation.push_back({seed, evaluate_morning(morning, before, seed),
                                     evaluate_morning(morning, weights_, seed)});
    return result;
}

ForagingTrial Sim::evaluate_morning(const Snapshot& morning, const std::vector<float>& weights,
                                    uint64_t seed) const {
    Config eval_config = c_;
    eval_config.seed = seed;
    Sim eval(eval_config);
    eval.S_ = morning;
    eval.weights_ = weights;
    Timers timers;
    ForagingTrial trial;
    trial.day = eval.run_daylight(timers, &trial);
    return trial;
}

std::vector<RolloutBatchTrial> Sim::probe_rollout_batches(const std::vector<uint64_t>& seeds) {
    one_rank_only();
    const int beans = c_.bean_start_count;
    if (practice_ || day_ != 0 || c_.pred_start_count != 0 || c_.beans_talk ||
        alive_count() != beans || beans <= 0 || !trainer_->trains() || c_.ppo_epochs <= 0 ||
        seeds.empty())
        throw std::runtime_error("rollout batch probe requires a fresh predator-free, silent PPO run");

    // Both arms keep the cohort fixed so differences reflect PPO rather than reproduction.
    Sim one(c_), five(c_);
    one.S_ = five.S_ = S_;
    one.weights_ = five.weights_ = weights_;
    std::vector<int> cohort;
    for (int bean = 0; bean < beans; ++bean) cohort.push_back(bean);
    const int days_per_update = 5;
    const int batch_ticks = D_ * days_per_update;
    const size_t entries = size_t(beans) * size_t(batch_ticks);
    std::vector<float> x(entries * size_t(shape_.I));
    std::vector<uint8_t> types(entries), targets(entries * size_t(shape_.T)),
        signals(entries * size_t(shape_.B));
    std::vector<double> rewards(entries);
    std::vector<int> lengths(size_t(beans), batch_ticks);
    DayLogView batch{batch_ticks, shape_.I, shape_.T, shape_.B, x.data(), types.data(),
                    targets.data(), signals.data(), rewards.data(), lengths.data(), nullptr, D_};
    std::vector<ForagingTrial> frozen;
    for (uint64_t seed : seeds) frozen.push_back(evaluate_morning(S_, weights_, seed));

    std::vector<RolloutBatchTrial> results;
    const int update_count = 10;
    for (int update = 1; update <= update_count; ++update) {
        for (int day = 0; day < days_per_update; ++day) {
            Timers one_timers, five_timers;
            const DayStats one_day = one.run_daylight(one_timers);
            const DayStats five_day = five.run_daylight(five_timers);
            if (one_day.fruit_delivered < beans || five_day.fruit_delivered < beans)
                throw std::runtime_error("fixed cohort would not all be fed on a rollout day");
            auto store = [&](const auto& source, auto& destination, int stride) {
                for (int bean = 0; bean < beans; ++bean) {
                    const size_t begin = size_t(bean) * size_t(D_) * size_t(stride);
                    const size_t dest = (size_t(bean) * size_t(batch_ticks) +
                                         size_t(day) * size_t(D_)) * size_t(stride);
                    std::copy_n(source.data() + begin, size_t(D_) * size_t(stride),
                                destination.data() + dest);
                }
            };
            store(five.log_x_, x, shape_.I);
            store(five.log_type_, types, 1);
            store(five.log_tgt_, targets, shape_.T);
            store(five.log_sig_, signals, shape_.B);
            store(five.log_r_, rewards, 1);
            if (day + 1 == days_per_update) {
                one.trainer_->train(cohort, one.weights_, one.day_log());
                five.trainer_->train(cohort, five.weights_, batch);
            }
            one.morning_reset();
            five.morning_reset();
        }
        if (update != 1 && update != update_count) continue;
        for (size_t i = 0; i < seeds.size(); ++i) {
            const uint64_t seed = seeds[i];
            results.push_back({update, seed, frozen[i],
                               evaluate_morning(S_, one.weights_, seed),
                               evaluate_morning(S_, five.weights_, seed)});
        }
    }
    return results;
}

DayLogView Sim::day_log(TrainingProbe* probe) const {
    return {D_, c_.input_size, c_.id_bits, c_.message_bits, log_x_.data(), log_type_.data(),
            log_tgt_.data(), log_sig_.data(), log_r_.data(), log_len_.data(), probe};
}

DayStats Sim::run_daylight(Timers& timers, ForagingTrial* trial, MiddayLog* log) {
    DayStats stats;
    stats.day = day_;
    stats.beans_start = alive_count();
    std::fill(deliveries_today_.begin(), deliveries_today_.end(), 0);
    std::fill(talk_ticks_today_.begin(), talk_ticks_today_.end(), 0);
    std::fill(log_len_.begin(), log_len_.end(), 0);
    long long ones = 0, bits = 0;
    for (int t = 0; t < D_; ++t) {
        tick(t, stats, timers, log);
        if (log && t + 1 == log->updates.split_tick) {
            const auto update_start = Clock::now();
            prefix_update(*log);
            timers.seconds[PH_TRAIN] += since(update_start);
        }
        if (trial) {
            for (int b : alive_) {
                const Decision& decision = dec_[size_t(b)];
                if (decision.type == GO_TO) {
                    ++trial->go_to;
                    trial->invalid_target += !decision.target_valid;
                }
            }
        }
        // message_ones_frac: ones among the messages set this tick (integer counts).
        for (int b = 0; b < c_.max_beans; ++b) {
            if (!S_.alive[size_t(b)]) continue;
            const uint8_t* m = S_.message(b);
            for (int k = 0; k < c_.message_bits; ++k) ones += m[k];
            bits += c_.message_bits;
        }
    }
    stats.message_ones_frac = bits > 0 ? double(ones) / double(bits) : 0.0;
    day_end(stats);
    return stats;
}

void Sim::tick(int t, DayStats& stats, Timers& timers, MiddayLog* log) {
    const uint32_t gtick = gtick_base_ + uint32_t(day_) * uint32_t(D_) + uint32_t(t);
    const int M = c_.memory_units, T = c_.id_bits, B = c_.message_bits;
    N_ = S_;  // S_{t+1} starts as a copy; every write below goes to N_

    alive_.clear();
    mine_.clear();
    for (int b = 0; b < c_.max_beans; ++b)
        if (S_.alive[size_t(b)]) {
            alive_.push_back(b);
            if (comm_.owns(b)) mine_.push_back(b);
        }
    const int n_alive = int(alive_.size()), n_mine = int(mine_.size());
    if (comm_.size > 1 && (log || training_trace_ || comm_log_))
        throw std::runtime_error("the study modes, traces and comm.csv need one rank per map");
    const int threads = omp_threads();
    (void)threads;

    // 1. Sense (this rank's beans), from S_t. Each iteration writes only its own bean's
    // slots (section 20.3), so the beans run in parallel.
    Clock::time_point t0 = Clock::now();
    if (use_grid_) {
        const int W = c_.width;
        if (grid_.tree_at.size() != size_t(W) * size_t(W)) {
            grid_.tree_at.assign(size_t(W) * size_t(W), -1);
            for (int X = 0; X < c_.tree_count; ++X)
                grid_.tree_at[size_t(S_.ty[size_t(X)]) * size_t(W) + size_t(S_.tx[size_t(X)])] = X;
        }
        grid_.beans.build(W, c_.max_beans, S_.bx.data(), S_.by.data(), S_.alive.data());
        grid_.predators.build(W, c_.pred_start_count, S_.px.data(), S_.py.data(), nullptr);
    }
    const SenseGrid* grid = use_grid_ ? &grid_ : nullptr;
#ifdef BT_OPENMP
#pragma omp parallel num_threads(threads)
#endif
    {
        SenseScratch scratch;
#ifdef BT_OPENMP
#pragma omp for schedule(dynamic, 16)
#endif
        for (int i = 0; i < n_mine; ++i) {
            const int b = mine_[size_t(i)];
            sense_bean(S_, c_, ids_, b, gtick, rng_, log_x(b, t), info_[size_t(b)], scratch, grid);
        }
    }
    timers.seconds[PH_SENSE] += since(t0);

    // 2. Decide (this rank's beans): forward one step, update memory, sample.
    t0 = Clock::now();
#ifdef BT_OPENMP
#pragma omp parallel num_threads(threads)
#endif
    {
        ForwardScratch scratch(shape_);
#ifdef BT_OPENMP
#pragma omp for schedule(static)
#endif
        for (int i = 0; i < n_mine; ++i) {
            const int b = mine_[size_t(i)];
            const size_t bi = size_t(b);
            if (practice_) {  // section 11.1: the scripted forager decides
                teacher_decision(b, t);
                continue;
            }
            float* h = &h_[bi * size_t(M)];
            float* hn = &h_new_[bi * size_t(M)];
            forward(shape_, &weights_[slot(b) * shape_.total], log_x(b, t), h, hn,
                    &type_p_[bi * ACTION_TYPES], &tgt_p_[bi * size_t(T)],
                    &sig_p_[bi * size_t(B)], &value_[bi], scratch);
            std::copy(hn, hn + M, h);
            sample_decision(c_, ids_, S_, b, gtick, rng_, &type_p_[bi * ACTION_TYPES],
                            &tgt_p_[bi * size_t(T)], &sig_p_[bi * size_t(B)], log_tgt(b, t),
                            log_sig(b, t), dec_[bi]);
            if (c_.automatic_return && S_.carrying[bi]) {
                dec_[bi] = Decision{};
                dec_[bi].type = GO_HOME;
                std::fill_n(log_tgt(b, t), T, uint8_t(0));
            }
            log_type_[entry(b, t)] = dec_[bi].type;
            if (log) {
                log->behavior_value[entry(b, t)] = value_[bi];
                log->behavior_logp[entry(b, t)] = sampled_logp(shape_, c_.beans_talk, dec_[bi].type,
                        log_tgt(b, t), log_sig(b, t), &type_p_[bi * ACTION_TYPES],
                        &tgt_p_[bi * size_t(T)], &sig_p_[bi * size_t(B)]);
            }
        }
    }
    timers.seconds[PH_DECIDE] += since(t0);

    // 3. Decide (predators) and their part of 4. Move, from S_t, replicated on every rank.
    // Each predator writes only its own slots of N_.
    t0 = Clock::now();
#ifdef BT_OPENMP
#pragma omp parallel for num_threads(threads) schedule(dynamic, 4)
#endif
    for (int q = 0; q < c_.pred_start_count; ++q)
        chase_[size_t(q)] = predator_step(c_, S_, N_, q, gtick, rng_,
                                          use_grid_ ? &grid_.beans : nullptr);
    timers.seconds[PH_PREDATORS] += since(t0);

    // 4. Move (this rank's beans) from their S_t positions.
    t0 = Clock::now();
    rec_mine_.resize(size_t(n_mine));
#ifdef BT_OPENMP
#pragma omp parallel for num_threads(threads) schedule(static)
#endif
    for (int i = 0; i < n_mine; ++i) {
        const int b = mine_[size_t(i)];
        const Decision& d = dec_[size_t(b)];
        DecisionRecord& r = rec_mine_[size_t(i)];
        int nx, ny;
        move_bean(c_, S_, b, d, nx, ny);
        r.bean = b;
        r.nx = nx;
        r.ny = ny;
        r.target_id = d.target_id;
        r.target_index = d.target_index;
        r.type = int8_t(d.type);
        r.target_kind = int8_t(d.target_kind);
        r.target_valid = int8_t(d.target_valid);
        r.pad = 0;
        uint32_t sig = 0;
        const uint8_t* sb = log_sig(b, t);
        for (int k = 0; k < B; ++k) sig |= uint32_t(sb[k] & 1u) << k;
        r.signal = sig;
    }
    timers.seconds[PH_MOVE] += since(t0);

    // Section 20.4 step 2: every rank gets every bean's decision, new cell and signal.
    t0 = Clock::now();
    comm_.allgather(rec_mine_, rec_all_);
    for (const DecisionRecord& r : rec_all_) {
        const size_t bi = size_t(r.bean);
        Decision& d = dec_[bi];
        d.type = uint8_t(r.type);
        d.target_id = r.target_id;
        d.target_kind = r.target_kind;
        d.target_index = r.target_index;
        d.target_valid = r.target_valid != 0;
        N_.bx[bi] = r.nx;
        N_.by[bi] = r.ny;
        uint8_t* sn = &sig_now_[bi * size_t(B)];
        for (int k = 0; k < B; ++k) sn[k] = uint8_t((r.signal >> k) & 1u);
    }
    timers.seconds[PH_ALLGATHER] += since(t0);

    // Steps 5 to 11: resolution.
    t0 = Clock::now();
    for (int i = 0; i < n_alive; ++i) own_[size_t(alive_[size_t(i)])] = 0.0;

    // 5. City deliveries.
    int deliveries_tick = 0;
    for (int i = 0; i < n_alive; ++i) {
        const int b = alive_[size_t(i)];
        if (N_.in_city(b) && S_.carrying[size_t(b)]) {
            N_.carrying[size_t(b)] = 0;
            ++deliveries_tick;
            own_[size_t(b)] += c_.reward_delivery;
            ++deliveries_today_[size_t(b)];
        }
    }
    stats.fruit_delivered += deliveries_tick;

    if (training_trace_) trace_picked_.assign(size_t(c_.max_beans), 0);
    // 6. Pickups: claimants on each tree, a lottery when they exceed its fruit.
    {
        std::vector<std::vector<int>> claims(size_t(c_.tree_count));
        for (int i = 0; i < n_alive; ++i) {
            const int b = alive_[size_t(i)];
            const Decision& d = dec_[size_t(b)];
            if (d.type != GO_TO || d.target_kind != 0) continue;
            const int X = d.target_index;
            if (S_.emptied[size_t(X)] || N_.carrying[size_t(b)]) continue;
            if (cheb(N_.bx[size_t(b)], N_.by[size_t(b)], S_.tx[size_t(X)], S_.ty[size_t(X)]) >
                c_.pick_radius)
                continue;
            claims[size_t(X)].push_back(b);  // in index order
        }
        for (int X = 0; X < c_.tree_count; ++X) {
            std::vector<int>& cl = claims[size_t(X)];
            if (cl.empty()) continue;
            const int fruit = S_.fruit[size_t(X)];
            int winners = int(cl.size());
            if (winners > fruit) {
                rng_.pick_m(cl, fruit, uint32_t(X), gtick, PICK_LOTTERY);
                winners = fruit;
            }
            for (int k = 0; k < winners; ++k) {
                const int b = cl[size_t(k)];
                N_.carrying[size_t(b)] = 1;
                own_[size_t(b)] += c_.reward_pickup;
                if (training_trace_) trace_picked_[size_t(b)] = 1;
            }
            N_.fruit[size_t(X)] -= winners;
            stats.fruit_picked += winners;
        }
    }

    // 7. Catches, on the new positions.
    if (use_grid_) moved_.build(c_.width, c_.max_beans, N_.bx.data(), N_.by.data(), N_.alive.data());
    const std::vector<int> caught =
        resolve_catches(c_, S_, N_, chase_, gtick, rng_, use_grid_ ? &moved_ : nullptr, threads);
    for (int b : caught) {
        // Counterfactual deaths are observations for the same bean still alive in the
        // primary colony. No reward is awarded on a catch tick. Include the sampled action.
        log_len_[size_t(b)] = auxiliary_day_ ? t + 1 : 0;
        if (auxiliary_day_) log_r_[entry(b, t)] = 0;
    }
    stats.caught += int(caught.size());

    // 8. Trees: fruit 0 means emptied until night.
    for (int X = 0; X < c_.tree_count; ++X)
        if (N_.fruit[size_t(X)] == 0) N_.emptied[size_t(X)] = 1;

    // 9. Messages: the sampled signal becomes the message in S_{t+1}.
    const bool ablate = c_.ablation != "none" && day_ >= c_.ablation_from_day;
    for (int b = 0; b < c_.max_beans; ++b) {
        uint8_t* m = N_.message(b);
        if (!N_.alive[size_t(b)] || !c_.beans_talk || (ablate && c_.ablation == "silence")) {
            std::fill(m, m + B, 0);
        } else if (ablate && c_.ablation == "scramble") {
            for (int k = 0; k < B; ++k)
                m[k] = rng_.bernoulli(0.5, uint32_t(b), gtick, SCRAMBLE, uint32_t(k));
        } else {
            const uint8_t* sig = &sig_now_[size_t(b) * size_t(B)];
            std::copy(sig, sig + B, m);
        }
        if (N_.alive[size_t(b)]) {
            bool nonzero = false;
            for (int k = 0; k < B; ++k) nonzero = nonzero || m[k];
            if (nonzero) ++talk_ticks_today_[size_t(b)];
        }
    }

    // 10. Rewards and 11. the day log, for every bean alive at the end of the tick.
    const double w = c_.teamwork_weight;
    const double colony = n_alive > 0 ? double(deliveries_tick) / double(n_alive) : 0.0;
    for (int i = 0; i < n_alive; ++i) {
        const int b = alive_[size_t(i)];
        if (!N_.alive[size_t(b)]) continue;
        log_r_[entry(b, t)] = (1.0 - w) * own_[size_t(b)] + w * colony;
        log_len_[size_t(b)] = t + 1;
    }
    timers.seconds[PH_RESOLVE] += since(t0);

    // The communication log is written before the swap, so every column of a row is one
    // moment: the bean's state in S_t, what it sensed from S_t and what it decided at t.
    t0 = Clock::now();
    if (comm_log_ && c_.comm_log_every > 0 && gtick % uint32_t(c_.comm_log_every) == 0)
        write_comm_rows(t);
    timers.seconds[PH_IO] += since(t0);

    if (training_trace_) training_trace_->record_tick(*this, t, trace_picked_);

    // 12. S_{t+1} becomes the snapshot.
    std::swap(S_, N_);
}

// One row per bean alive in S_t: x, y, carrying, in_city and message_hex are its S_t state
// (the message is what other beans heard this tick), nearest_tree, predators_seen and
// heard_ids come from its sensing of S_t, and action_type and target_* are its decision.
void Sim::write_comm_rows(int t) {
    const int B = c_.message_bits;
    for (int b : alive_) {
        const Decision& d = dec_[size_t(b)];
        const SenseInfo& info = info_[size_t(b)];
        // Message as hex, MSB first, padded at the front to whole nibbles.
        std::string hex;
        const uint8_t* m = S_.message(b);
        const int pad = (4 - B % 4) % 4;
        int nib = 0, nbits = pad;
        for (int k = 0; k < B; ++k) {
            nib = (nib << 1) | m[k];
            if (++nbits == 4) {
                hex += "0123456789abcdef"[nib];
                nib = 0;
                nbits = 0;
            }
        }
        std::string heard;
        for (int k = 0; k < info.heard_count; ++k) {
            if (k) heard += ";";
            heard += std::to_string(info.heard[size_t(k)]);
        }
        std::fprintf(comm_log_, "%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%u,%d,%s,%s\n", day_, t, b,
                     S_.bx[size_t(b)], S_.by[size_t(b)], int(S_.carrying[size_t(b)]),
                     int(S_.in_city(b)), info.nearest_tree, info.nearest_tree_fruit,
                     info.predators_seen, int(d.type), unsigned(d.target_id),
                     int(d.target_valid), hex.c_str(), heard.c_str());
    }
}

void Sim::day_end(DayStats& stats) {
    const double w = c_.teamwork_weight;
    for (int b = 0; b < c_.max_beans; ++b) {
        if (!S_.alive[size_t(b)] || S_.in_city(b)) continue;
        if (S_.carrying[size_t(b)]) {
            log_r_[entry(b, D_ - 1)] += (1.0 - w) * c_.reward_lost_at_day_end;
            S_.carrying[size_t(b)] = 0;
            ++stats.fruit_lost_day_end;
        }
        S_.bx[size_t(b)] = S_.city;
        S_.by[size_t(b)] = S_.city;
    }
    if (training_trace_) training_trace_->record_dusk(*this, stats);
}

void Sim::night(DayStats& stats, Timers& timers, TrainingProbe* probe,
                const std::vector<std::unique_ptr<Sim>>* auxiliary, int workers, MultiDayStats* multi, MiddayLog* log) {
    const uint32_t gtick = uint32_t(day_ + 1) * uint32_t(D_) - 1;  // "the last tick of the day"

    // Mean reward over the survivors' day logs, summed in bean-index order.
    {
        double sum = 0.0;
        long long n = 0;
        for (int b = 0; b < c_.max_beans; ++b) {
            if (!S_.alive[size_t(b)]) continue;
            for (int t = 0; t < log_len_[size_t(b)]; ++t) sum += log_r_[entry(b, t)];
            n += log_len_[size_t(b)];
        }
        stats.reward_mean = n > 0 ? sum / double(n) : 0.0;
    }
    stats.trips_mean =
        stats.beans_start > 0 ? double(stats.fruit_delivered) / double(stats.beans_start) : 0.0;

    // 1. Store: fruit delivered today. 2. Rank. 3. Feed. 4. Free IDs.
    Clock::time_point t0 = Clock::now();
    int store = stats.fruit_delivered;
    std::vector<int> order;
    for (int b = 0; b < c_.max_beans; ++b)
        if (S_.alive[size_t(b)]) order.push_back(b);
    rng_.shuffle(order, WORLD, gtick, RANKING);
    if (c_.ranking_method == "food") {
        std::stable_sort(order.begin(), order.end(), [this](int a, int b) {
            return deliveries_today_[size_t(a)] > deliveries_today_[size_t(b)];
        });
    } else if (c_.ranking_method == "talk") {
        std::stable_sort(order.begin(), order.end(), [this](int a, int b) {
            return talk_ticks_today_[size_t(a)] > talk_ticks_today_[size_t(b)];
        });
    } else if (c_.ranking_method != "random") {
        throw std::runtime_error("ranking.method " + c_.ranking_method + " is not implemented");
    }
    const int n = int(order.size());
    const int n_fed = std::min(store, n);
    std::vector<int> fed_rank(order.begin(), order.begin() + n_fed);  // in ranking order
    for (int i = n_fed; i < n; ++i) {
        S_.alive[size_t(order[size_t(i)])] = 0;  // starved
        log_len_[size_t(order[size_t(i)])] = 0;
    }
    if (training_trace_) training_trace_->record_night(*this, order, n_fed);
    store -= n_fed;
    stats.fed = n_fed;
    stats.starved = n - n_fed;
    std::vector<int> free_ids;  // every index not alive, lowest first
    for (int b = 0; b < c_.max_beans; ++b)
        if (!S_.alive[size_t(b)]) free_ids.push_back(b);
    timers.seconds[PH_RANK_FEED] += since(t0);

    // 5. Train: every fed bean on its own day log.
    t0 = Clock::now();
    std::vector<int> fed_sorted = fed_rank;
    std::sort(fed_sorted.begin(), fed_sorted.end());
    if (log) {
        for (int b : fed_sorted) {
            for (int t = 0; t < D_; ++t) {
                const double r = log_r_[entry(b, t)];
                log->updates.night_reward_sum += r;
                if (t >= log->updates.split_tick) log->updates.night_second_half_reward_sum += r;
            }
        }
        update_policy(fed_sorted, *log, D_, 3, nullptr, log->updates.night);
    } else if (!fed_sorted.empty()) {
        if (auxiliary) {
            train_multi(fed_sorted, *auxiliary, workers, *multi);
        } else {
            std::vector<int> mine;  // section 20.4: each rank trains its own fed beans
            for (int b : fed_sorted)
                if (comm_.owns(b)) mine.push_back(b);
            if (!mine.empty()) trainer_->train(mine, weights_, day_log(probe));
        }
    }
    timers.seconds[PH_TRAIN] += since(t0);

    // 6. Births: down the fed beans in ranking order, cycling, one kid per leftover food.
    t0 = Clock::now();
    if (n_fed == 0) {
        stats.extinct = true;
    } else {
        size_t next_free = 0;
        for (int i = 0; store > 0; ++i, --store) {
            const int parent = fed_rank[size_t(i % n_fed)];
            if (next_free >= free_ids.size())
                throw std::runtime_error("internal: no free bean index for a birth");
            const int kid = free_ids[next_free++];
            // The kid's owner needs the parent's just-trained weights (section 20.4):
            // a copy on one rank, else a point-to-point message posted in birth order.
            // Weights live only on their owner, at the bean's slot.
            const int from = comm_.owner(parent), to = comm_.owner(kid);
            if (comm_.rank == from || comm_.rank == to) {
                const float* src = &weights_[slot(parent) * shape_.total];
                float* dst = &weights_[slot(kid) * shape_.total];
                if (from == to) std::copy(src, src + shape_.total, dst);
                else if (comm_.rank == from) comm_.send_floats(src, shape_.total, to);
                else comm_.recv_floats(dst, shape_.total, from);
            }
            if (comm_.owns(kid)) trainer_->reset_optimizer(kid);  // its Adam state is there too
            birth_[size_t(kid)] = next_birth_++;
            S_.alive[size_t(kid)] = 1;
            if (training_trace_) training_trace_->record_birth(*this, parent, kid);
            ++stats.births;
        }
        comm_.wait_all();
    }
    timers.seconds[PH_BIRTHS] += since(t0);

    // 7. Reset for the morning.
    morning_reset();
    stats.beans_end = alive_count();
    if (c_.checksum_every_day) {
        stats.has_hash = true;
        stats.weights_hash = weights_hash();
    }
}

void Sim::morning_reset() {
    refill_trees(c_, rng_, day_ + 1, S_);
    for (int b = 0; b < c_.max_beans; ++b) {
        S_.bx[size_t(b)] = S_.city;
        S_.by[size_t(b)] = S_.city;
        S_.carrying[size_t(b)] = 0;
    }
    std::fill(h_.begin(), h_.end(), 0.0f);
    std::fill(S_.msg.begin(), S_.msg.end(), 0);
    for (int q = 0; q < c_.pred_start_count; ++q) S_.eating[size_t(q)] = 0;
    std::fill(log_len_.begin(), log_len_.end(), 0);
    ++day_;
}

}  // namespace bt
