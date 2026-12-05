// Night training interface (docs/IMPLEMENTATION.md section 18).
// The real trainer is LibTorch PPO (built with BT_TORCH). Without BT_TORCH a stub is
// linked that trains nothing; run.json and stderr say so, so such a run is never
// mistaken for a learning run.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/config.hpp"
#include "nn/net.hpp"

namespace bt {

struct TrainingProbe {
    double max_logp_error = 0.0;
    double advantage_std_sum = 0.0;
    double kl_sum = 0.0;
    double clip_fraction_sum = 0.0;
    int beans = 0;
};

// Read-only view of every bean's day log. Entry (bean, t) of type, r, valid and the behaviour
// arrays is at bean * D + t. x, tgt and sig hold only the beans this rank owns (section 20.4):
// their entry is at slot * D + t with slot = bean / slot_div (the Trainer's), so with one
// rank the slot is the bean.
struct DayLogView {
    int D = 0, I = 0, T = 0, B = 0;
    const float* x = nullptr;      // [slots][D][I] inputs
    const uint8_t* type = nullptr; // [max_beans][D] sampled action type
    const uint8_t* tgt = nullptr;  // [slots][D][T] sampled target bits
    const uint8_t* sig = nullptr;  // [slots][D][B] sampled signal bits
    const double* r = nullptr;     // [max_beans][D] rewards
    const int* len = nullptr;      // [max_beans] entries in the log
    TrainingProbe* probe = nullptr; // optional first-night diagnostic
    int episode_ticks = 0; // zero for one episode, otherwise the length of each fresh episode
    const uint8_t* valid = nullptr; // optional per-entry mask for trajectories ending in a catch
    int workers = 1; // parallel independent PPO chunks, reduced per bean
    // Midday study only. D remains the array stride even when only a prefix is fit.
    int update_ticks = 0; // 0 uses all D entries
    int epochs = 0;       // 0 uses the configured nightly number of passes
    const float* behavior_logp = nullptr;  // [bean][D], sampled joint log-probability at acting time
    const float* behavior_value = nullptr; // [bean][D], value predicted at acting time
    const float* bootstrap = nullptr;      // [bean], value of the next observation before a prefix update
};

class Trainer {
public:
    virtual ~Trainer() {}
    // "none" or the LibTorch version, for run.json.
    virtual std::string name() const = 0;
    virtual bool trains() const = 0;
    // Train every bean in `fed` (sorted by index) on its own day log, in place in
    // `weights` ([slots][P], bean b at slot b / slot_div), each with its own Adam state.
    virtual void train(const std::vector<int>& fed, std::vector<float>& weights,
                       const DayLogView& logs) = 0;
    // A kid starts with zero Adam state and step count.
    virtual void reset_optimizer(int bean) = 0;
    // The starting beans' instinct (section 11.1): every bean in `beans` (sorted by index)
    // learns to copy the scripted forager's actions in its own practice-day logs, by
    // instinct.steps steps of behaviour cloning (step s uses practice day s mod K). Uses a
    // separate, temporary Adam state; the bean's PPO Adam state stays zero.
    virtual void imitate(const std::vector<int>& beans, std::vector<float>& weights,
                         const std::vector<DayLogView>& days) = 0;
};

// slot_div = the ranks of this map's group: the trainer stores weights, Adam state and the
// big logs of bean b at slot b / slot_div, so a rank holds only its own beans (b mod
// slot_div is the rank). 1 = every bean at its own index.
std::unique_ptr<Trainer> make_trainer(const Config& c, const NetShape& shape, int slot_div = 1);
// Slots a rank needs for max_beans beans split over slot_div ranks.
inline int slot_count(int max_beans, int slot_div) { return (max_beans + slot_div - 1) / slot_div; }

}  // namespace bt
