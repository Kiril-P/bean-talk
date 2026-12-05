// The tick driver and the night (docs/IMPLEMENTATION.md sections 6, 8, 16, 17).
#pragma once
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

#include "agents/beans.hpp"
#include "core/config.hpp"
#include "core/ids.hpp"
#include "core/rng.hpp"
#include "mpi/comm.hpp"
#include "nn/net.hpp"
#include "world/cells.hpp"
#include "nn/train.hpp"
#include "world/state.hpp"

namespace bt {

enum Phase {
    PH_SENSE,
    PH_DECIDE,
    PH_MOVE,
    PH_ALLGATHER,
    PH_RESOLVE,
    PH_PREDATORS,
    PH_RANK_FEED,
    PH_TRAIN,
    PH_BIRTHS,
    PH_IO,
    PH_COUNT
};
extern const char* const PHASE_NAMES[PH_COUNT];

struct Timers {
    double seconds[PH_COUNT];
    Timers() { reset(); }
    void reset() {
        for (int i = 0; i < PH_COUNT; ++i) seconds[i] = 0.0;
    }
};

// One row of days.csv.
struct DayStats {
    int day = 0, beans_start = 0, caught = 0, fruit_picked = 0, fruit_delivered = 0,
        fruit_lost_day_end = 0, fed = 0, starved = 0, births = 0, beans_end = 0;
    double trips_mean = 0, reward_mean = 0, message_ones_frac = 0;
    bool has_hash = false;
    uint64_t weights_hash = 0;
    bool extinct = false;
};

struct MultiDayStats {
    uint64_t trained_ticks = 0;
    int trained_episodes = 0, truncated_episodes = 0;
    double rollout_seconds = 0, training_seconds = 0;
};

// Counts refer to distinct bean-ticks and per-bean Adam steps. Both hashes in
// one update cover exactly its participating cohort, before any births.
struct PolicyUpdateStats {
    int learners = 0, epochs = 0;
    uint64_t samples = 0, presentations = 0, adam_steps = 0;
    uint64_t weights_before = 0, weights_after = 0;
};

struct MiddayStats {
    int split_tick = 0;
    PolicyUpdateStats midday, night;
    float bootstrap_min = 0, bootstrap_max = 0;
    double night_reward_sum = 0, night_second_half_reward_sum = 0;
};

struct ForagingTrial {
    DayStats day;
    int go_to = 0, invalid_target = 0;
};

struct FirstNightTrial {
    uint64_t seed = 0;
    ForagingTrial before, after;
};

struct FirstNightResult {
    DayStats training_day;
    TrainingProbe training;
    std::vector<FirstNightTrial> evaluation;
};

struct RolloutBatchTrial {
    int updates = 0;
    uint64_t seed = 0;
    ForagingTrial frozen, one_day, five_days;
};

// The global tick of practice tick t on practice day k is PRACTICE_TICK0 + k x D + t
// (section 11.1), far above any real tick, so practice draws never reuse a real counter.
const uint32_t PRACTICE_TICK0 = 0x80000000u;

class Sim;

// Non-owning observer of completed simulation steps. Forks start with no observer.
class TrainingTraceSink {
public:
    virtual ~TrainingTraceSink() = default;
    virtual void record_tick(const Sim&, int t, const std::vector<uint8_t>& picked) = 0;
    virtual void record_dusk(const Sim&, const DayStats&) = 0;
    virtual void record_night(const Sim&, const std::vector<int>& ranked, int n_fed) = 0;
    virtual void record_birth(const Sim&, int parent, int child) = 0;
    virtual void record_wire(const Sim&, int t) = 0;
};

class Sim {
public:
    // practice = true builds the scripted practice world of section 11.1 (no trainer).
    explicit Sim(const Config& c, bool practice = false);

    // World set-up (section 6). Call once.
    void setup();

    // Run one whole day: D ticks, the day-end step and the night. After an extinction
    // (no bean fed) the returned stats have extinct = true and the run must end.
    DayStats run_day(Timers& timers);
    // Independent counterfactual days contribute gradients to fed primary survivors.
    // Only the primary day determines the next colony.
    DayStats run_multi_day(int copies, int workers, Timers& timers, MultiDayStats& multi);
    DayStats run_midday(Timers& timers, MultiDayStats& multi, MiddayStats& updates);
    std::unique_ptr<Sim> fork_initial() const;
    std::unique_ptr<Sim> fork_daylight(const Config& evaluation_config) const;
    // Train one normal night and compare the original cohort in fresh, paired day rolls.
    FirstNightResult probe_first_night(const std::vector<uint64_t>& seeds);
    std::vector<RolloutBatchTrial> probe_rollout_batches(const std::vector<uint64_t>& seeds);

    uint64_t weights_hash() const;
    // Wall-clock seconds the starting beans' instinct took in setup() (0 when off).
    double instinct_seconds() const { return instinct_seconds_; }
    // Fruit delivered on each practice day (section 11.1), for logs and tests.
    const std::vector<int>& practice_deliveries() const { return practice_deliveries_; }
    int day() const { return day_; }
    int alive_count() const;
    const NetShape& shape() const { return shape_; }
    const Trainer& trainer() const { return *trainer_; }

    // Rows go to this file every output.comm_log_every ticks (nullptr = off).
    void set_training_trace(TrainingTraceSink* trace) { training_trace_ = trace; }
    void set_comm_log(std::FILE* f) { comm_log_ = f; }

    // Read access for tests.
    const Snapshot& snapshot() const { return S_; }
    // This rank's weights, [slots][P] (with one rank: [max_beans][P], bean b at row b).
    const std::vector<float>& weights() const { return weights_; }

private:
    friend class TrainingTrace;
    friend class NaturalCheckpoint;
    friend class NaturalEvaluation;
    Sim(const Config& c, bool practice, bool daylight_only);
    void copy_morning_to(Sim& target) const;

    friend class CommunicationTrial;
    friend class InfoValue;  // analysis/info_value.cpp
    // Section 11.1: practice days with the scripted forager, then behaviour cloning.
    void learn_instinct();
    // One practice day: D ticks driven by the scripted forager and the day-end step.
    // The day log is left in place for the caller; call morning_reset() afterwards.
    DayStats run_practice_day();
    void teacher_decision(int b, int t);
    // Night step 7 (reset for the morning), then day += 1.
    void morning_reset();
    ForagingTrial evaluate_morning(const Snapshot& morning, const std::vector<float>& weights,
                                   uint64_t seed) const;
    DayLogView day_log(TrainingProbe* probe = nullptr) const;
    struct MiddayLog {
        std::vector<float> behavior_logp, behavior_value;
        MiddayStats& updates;
    };
    void prefix_update(MiddayLog& log);
    void update_policy(const std::vector<int>& beans, MiddayLog& log, int ticks, int epochs,
                       const float* bootstrap, PolicyUpdateStats& counts);
    DayStats run_daylight(Timers& timers, ForagingTrial* trial = nullptr, MiddayLog* log = nullptr);
    void tick(int t, DayStats& stats, Timers& timers, MiddayLog* log = nullptr);
    void day_end(DayStats& stats);
    void night(DayStats& stats, Timers& timers, TrainingProbe* probe = nullptr,
               const std::vector<std::unique_ptr<Sim>>* auxiliary = nullptr,
               int workers = 1, MultiDayStats* multi = nullptr, MiddayLog* log = nullptr);
    void train_multi(const std::vector<int>& fed, const std::vector<std::unique_ptr<Sim>>& auxiliary,
                     int workers, MultiDayStats& multi);
    void write_comm_rows(int t);

    // Section 20.4: a rank stores the weights and the big logs only for the beans it owns;
    // bean b (owned when b mod ranks = rank) is at slot b / ranks. One rank: slot = bean.
    size_t slot(int b) const { return size_t(b / comm_.size); }
    void one_rank_only() const;
    float* log_x(int b, int t) {
        return &log_x_[(slot(b) * size_t(D_) + size_t(t)) * size_t(c_.input_size)];
    }
    uint8_t* log_tgt(int b, int t) {
        return &log_tgt_[(slot(b) * size_t(D_) + size_t(t)) * size_t(c_.id_bits)];
    }
    uint8_t* log_sig(int b, int t) {
        return &log_sig_[(slot(b) * size_t(D_) + size_t(t)) * size_t(c_.message_bits)];
    }
    size_t entry(int b, int t) const { return size_t(b) * size_t(D_) + size_t(t); }

    const Config c_;
    const Rng rng_;
    const IdSpace ids_;
    const NetShape shape_;
    const int D_;
    std::unique_ptr<Trainer> trainer_;

    Snapshot S_, N_;  // the snapshot S_t and the next one S_{t+1}
    int day_ = 0;

    // Private per-bean state (not part of the snapshot).
    std::vector<float> weights_;   // [slots][P]: this rank's beans, bean b at slot(b)
    std::vector<float> h_;         // [max_beans][M] memory
    std::vector<uint64_t> birth_;  // birth numbers
    uint64_t next_birth_ = 0;
    std::vector<int> deliveries_today_, talk_ticks_today_;

    // Day logs. log_x_, log_tgt_ and log_sig_ are [slots][D][...] (this rank's beans);
    // log_type_, log_r_ and log_len_ are [max_beans][...], computed on every rank.
    std::vector<float> log_x_;
    std::vector<uint8_t> log_type_, log_tgt_, log_sig_;
    std::vector<double> log_r_;
    std::vector<int> log_len_;

    // Parallel layer (section 20): this rank's group, its beans, the grid.
    Comm comm_;
    bool use_grid_ = false;
    SenseGrid grid_;
    CellIndex moved_;  // N_'s beans after the move, for catches
    std::vector<int> mine_;              // alive beans this rank owns, by index
    std::vector<uint8_t> sig_now_;       // [max_beans][B] this tick's sampled signal bits
    std::vector<DecisionRecord> rec_mine_, rec_all_;

    // Per-tick scratch.
    std::vector<int> alive_;  // beans alive in S_t, by index
    std::vector<Decision> dec_;
    std::vector<SenseInfo> info_;
    std::vector<double> own_;
    std::vector<int> chase_;
    std::vector<float> type_p_, tgt_p_, sig_p_, value_, h_new_;

    TrainingTraceSink* training_trace_ = nullptr;
    std::vector<uint8_t> trace_picked_;
    std::FILE* comm_log_ = nullptr;

    // Practice world (section 11.1).
    const bool auxiliary_day_; // retain the terminal decision on a counterfactual catch
    const bool practice_;
    const uint32_t gtick_base_;   // PRACTICE_TICK0 in the practice world, else 0
    std::vector<int> favourite_;  // per bean: its favourite tree (practice world only)
    // analysis/info_value.cpp only: with no tree in sight, the scripted forager is told the
    // nearest tree that still has fruit (perfect information) instead of using its favourite.
    bool informed_teacher_ = false;
    double instinct_seconds_ = 0;
    std::vector<int> practice_deliveries_;
};

}  // namespace bt
