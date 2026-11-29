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
#include "nn/net.hpp"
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

class Sim {
public:
    explicit Sim(const Config& c);

    // World set-up (section 6). Call once.
    void setup();

    // Run one whole day: D ticks, the day-end step and the night. After an extinction
    // (no bean fed) the returned stats have extinct = true and the run must end.
    DayStats run_day(Timers& timers);

    uint64_t weights_hash() const;
    int day() const { return day_; }
    int alive_count() const;
    const NetShape& shape() const { return shape_; }
    const Trainer& trainer() const { return *trainer_; }

    // Rows go to this file every output.comm_log_every ticks (nullptr = off).
    void set_comm_log(std::FILE* f) { comm_log_ = f; }

    // Read access for tests.
    const Snapshot& snapshot() const { return S_; }
    const std::vector<float>& weights() const { return weights_; }

private:
    void tick(int t, DayStats& stats, Timers& timers);
    void day_end(DayStats& stats);
    void night(DayStats& stats, Timers& timers);
    void write_comm_rows(int t);

    float* log_x(int b, int t) {
        return &log_x_[(size_t(b) * size_t(D_) + size_t(t)) * size_t(c_.input_size)];
    }
    uint8_t* log_tgt(int b, int t) {
        return &log_tgt_[(size_t(b) * size_t(D_) + size_t(t)) * size_t(c_.id_bits)];
    }
    uint8_t* log_sig(int b, int t) {
        return &log_sig_[(size_t(b) * size_t(D_) + size_t(t)) * size_t(c_.message_bits)];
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
    std::vector<float> weights_;   // [max_beans][P]
    std::vector<float> h_;         // [max_beans][M] memory
    std::vector<uint64_t> birth_;  // birth numbers
    uint64_t next_birth_ = 0;
    std::vector<int> deliveries_today_, talk_ticks_today_;

    // Day logs.
    std::vector<float> log_x_;
    std::vector<uint8_t> log_type_, log_tgt_, log_sig_;
    std::vector<double> log_r_;
    std::vector<int> log_len_;

    // Per-tick scratch.
    std::vector<int> alive_;  // beans alive in S_t, by index
    std::vector<Decision> dec_;
    std::vector<SenseInfo> info_;
    std::vector<double> own_;
    std::vector<int> chase_;
    std::vector<float> type_p_, tgt_p_, sig_p_, value_, h_new_;

    std::FILE* comm_log_ = nullptr;
};

}  // namespace bt
