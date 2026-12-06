// Config loading, layering and "auto" resolution (docs/IMPLEMENTATION.md section 3).
// The derived values use exactly the formulas in docs/BALANCING.md, written in the same
// order as analysis/balance.py so that both give the same numbers (test T1).
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace bt {

struct RawEntry {
    std::string section, key, value;
};

// The raw, layered key/value store. The first file loaded (data/default.ini) defines
// the set of keys; overlays and --set may only replace existing keys, so a typo fails.
class RawConfig {
public:
    void load_file(const std::string& path);
    void set(const std::string& assignment);  // "section.key=value"
    const std::string& get(const std::string& section, const std::string& key) const;
    const std::vector<RawEntry>& entries() const { return entries_; }

private:
    void put(const std::string& section, const std::string& key, const std::string& value,
             const std::string& where);
    std::vector<RawEntry> entries_;
};

// The fully resolved config. Every number the simulation uses comes from here.
struct Config {
    // [run]
    std::string run_name;
    uint64_t seed = 0;
    int days = 0;
    bool allow_unbalanced = false;
    // [balance]
    double trips_per_day = 0, tree_spacing = 0, talk_over_sight = 0, start_fraction = 0,
           trees_per_predator = 0;
    // [world]
    int width_config = 0;  // world.width as written
    int width = 0;         // effective width: world.width x sqrt(world.scale)
    int tree_count = 0, fruit_per_tree = 0, tree_min_city_distance = 0, lair_count = 0;
    bool uneven_fruit = false;
    double scale = 1;
    // [time]
    int ticks_per_day = 0;
    // [ids]
    bool type_bit = true;
    int extra_bits = 0;
    // [beans]
    int bean_start_count = 0, bean_max_move = 0, bean_sight = 0, pick_radius = 0,
        carry_capacity = 0, kids_per_bean_cap = 0, visible_trees = 0, visible_predators = 0,
        heard_beans = 0;
    // [brain]
    int hidden_units = 0, memory_units = 0;
    bool sample_actions = true;
    bool automatic_return = false;  // Opt-in predator-free foraging study.
    std::string forward;
    // [ppo]
    int ppo_epochs = 0, train_chunk = 0;
    double ppo_clip = 0, learning_rate = 0, adam_beta1 = 0, adam_beta2 = 0, adam_eps = 0,
           discount = 0, gae_lambda = 0, value_coef = 0, entropy_coef = 0, max_grad_norm = 0;
    // [instinct]
    int instinct_days = 0, instinct_steps = 0;
    double instinct_learning_rate = 0;
    bool instinct_train_value = false;
    // [reward]
    double teamwork_weight = 0, reward_pickup = 0, reward_delivery = 0,
           reward_lost_at_day_end = 0;
    // [predators]
    int pred_start_count = 0, pred_max_move = 0, pred_sight = 0, catch_radius = 0,
        eat_ticks = 0, loneliness_radius = 0, patrol_radius = 0, patrol_ticks = 0;
    // [comm]
    bool beans_talk = true;
    int talk_range = 0, message_bits = 0, ablation_from_day = 0;
    std::string ablation;
    // [ranking]
    std::string ranking_method;
    double chain_gamma = 0;
    int chain_depth = 0;
    // [parallel]
    std::string decomposition, sensing;
    int maps = 1;  // the many-maps layer: independent maps per MPI job (seed run.seed + map)
    // [output]
    std::string output_dir;
    int comm_log_every = 0;
    bool checksum_every_day = false;

    // Derived (BALANCING.md, IMPLEMENTATION.md sections 4 and 10)
    int max_beans = 0;    // T x F
    int id_bits = 0;      // bits in an ID as beans see it
    int index_bits = 0;   // id_bits - 1 with the type bit, else id_bits
    int input_size = 0;   // I, section 10
    double d_avg = 0, d_max = 0, trips = 0, spacing = 0;
    int max_strip_ranks = 0;
};

struct Check {
    std::string name;
    bool passed;
    std::string detail;
};

// Resolve every value and every "auto". Throws std::runtime_error on a bad config.
Config resolve(const RawConfig& raw);

// The balance checks of docs/BALANCING.md, in the same order as analysis/balance.py.
std::vector<Check> balance_checks(const Config& c);

// --print-config: every key with every "auto" resolved, then the derived values.
void print_config(const RawConfig& raw, const Config& c, std::FILE* out);

// The resolved config as "section.key" -> printed value pairs (used by --print-config
// and run.json).
std::vector<std::pair<std::string, std::string>> resolved_entries(const RawConfig& raw,
                                                                   const Config& c);

}  // namespace bt
