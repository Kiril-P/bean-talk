#include "core/config.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <initializer_list>
#include <cstdlib>
#include <fstream>
#include <stdexcept>

#include "core/util.hpp"

namespace bt {

namespace {

std::string trim(const std::string& s) {
    std::string::size_type a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    std::string::size_type b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

std::string lower(std::string s) {
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

// Python's round(): round half to even. nearbyint does this in the default rounding mode.
double py_round(double v) { return std::nearbyint(v); }

}  // namespace

// ---------------------------------------------------------------------------------------
// RawConfig

void RawConfig::put(const std::string& section, const std::string& key,
                    const std::string& value, const std::string& where) {
    for (RawEntry& e : entries_) {
        if (e.section == section && e.key == key) {
            e.value = value;
            return;
        }
    }
    if (!entries_.empty())
        throw std::runtime_error(where + ": unknown key " + section + "." + key +
                                 " (every key must exist in the first config file)");
    entries_.push_back(RawEntry{section, key, value});
}

void RawConfig::load_file(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read " + path);
    const bool first = entries_.empty();
    std::vector<RawEntry> fresh;
    std::vector<std::string> sections_seen, keys_seen;  // per file, for duplicate errors
    std::string line, section;
    int lineno = 0;
    // The same rules as Python's configparser, which analysis/balance.py uses
    // (ConfigParser(inline_comment_prefixes=(";",)), strict by default):
    // - a line whose first non-blank character is '#' or ';' is a comment;
    // - an inline comment is a ';' preceded by whitespace ("name = run;b" keeps "run;b");
    // - keys are case-insensitive (lowercased), section names are case-sensitive;
    // - '=' or ':' separates key and value, whichever comes first;
    // - a section or key repeated within one file is an error.
    while (std::getline(in, line)) {
        ++lineno;
        const std::string where = path + ":" + std::to_string(lineno);
        std::string t = trim(line);
        if (t.empty() || t[0] == '#' || t[0] == ';') continue;
        // configparser would read an indented line after a key as part of that key's value.
        if (line.find_first_not_of(" \t") != 0 && !keys_seen.empty())
            throw std::runtime_error(where + ": indented line (multi-line values are not supported)");
        for (std::string::size_type i = 1; i < t.size(); ++i) {
            if (t[i] == ';' && std::isspace(static_cast<unsigned char>(t[i - 1]))) {
                t = trim(t.substr(0, i));
                break;
            }
        }
        if (t[0] == '[') {
            if (t.back() != ']') throw std::runtime_error(where + ": bad section line");
            section = t.substr(1, t.size() - 2);
            if (std::find(sections_seen.begin(), sections_seen.end(), section) != sections_seen.end())
                throw std::runtime_error(where + ": section [" + section + "] appears twice");
            sections_seen.push_back(section);
            continue;
        }
        const std::string::size_type eq = t.find_first_of("=:");
        if (eq == std::string::npos) throw std::runtime_error(where + ": expected key = value");
        if (section.empty()) throw std::runtime_error(where + ": key outside a section");
        std::string key = lower(trim(t.substr(0, eq)));
        std::string value = trim(t.substr(eq + 1));
        if (key.empty()) throw std::runtime_error(where + ": empty key");
        const std::string full = section + "." + key;
        if (std::find(keys_seen.begin(), keys_seen.end(), full) != keys_seen.end())
            throw std::runtime_error(where + ": key " + full + " appears twice in this file");
        keys_seen.push_back(full);
        if (first)
            fresh.push_back(RawEntry{section, key, value});
        else
            put(section, key, value, where);
    }
    if (first) entries_ = fresh;
}

void RawConfig::set(const std::string& assignment) {
    std::string::size_type eq = assignment.find('=');
    std::string::size_type dot = assignment.find('.');
    if (eq == std::string::npos || dot == std::string::npos || dot > eq)
        throw std::runtime_error("--set expects section.key=value, got " + assignment);
    put(trim(assignment.substr(0, dot)), lower(trim(assignment.substr(dot + 1, eq - dot - 1))),
        trim(assignment.substr(eq + 1)), "--set " + assignment);
}

const std::string& RawConfig::get(const std::string& section, const std::string& key) const {
    for (const RawEntry& e : entries_)
        if (e.section == section && e.key == key) return e.value;
    throw std::runtime_error("missing config key " + section + "." + key);
}

// ---------------------------------------------------------------------------------------
// Typed access

namespace {

struct Reader {
    const RawConfig& raw;

    std::string name(const char* s, const char* k) const { return std::string(s) + "." + k; }

    bool is_auto(const char* s, const char* k) const { return trim(raw.get(s, k)) == "auto"; }

    double number(const char* s, const char* k) const {
        const std::string& v = raw.get(s, k);
        if (v == "auto") throw std::runtime_error(name(s, k) + " may not be auto");
        char* end = nullptr;
        double d = std::strtod(v.c_str(), &end);
        if (end == v.c_str() || *end != '\0')
            throw std::runtime_error(name(s, k) + ": not a number: " + v);
        return d;
    }

    int integer(const char* s, const char* k) const { return to_int(number(s, k), name(s, k)); }

    static int to_int(double d, const std::string& what) {
        if (d != std::floor(d) || std::fabs(d) > 2147483647.0)
            throw std::runtime_error(what + " must be an integer, got " + fmt_double(d));
        return static_cast<int>(d);
    }

    uint64_t u64(const char* s, const char* k) const {
        const std::string& v = raw.get(s, k);
        char* end = nullptr;
        unsigned long long x = std::strtoull(v.c_str(), &end, 10);
        if (end == v.c_str() || *end != '\0' || v[0] == '-')
            throw std::runtime_error(name(s, k) + ": not an unsigned integer: " + v);
        return static_cast<uint64_t>(x);
    }

    // The same words configparser.getboolean accepts.
    bool boolean(const char* s, const char* k) const {
        std::string v = lower(raw.get(s, k));
        if (v == "1" || v == "yes" || v == "true" || v == "on") return true;
        if (v == "0" || v == "no" || v == "false" || v == "off") return false;
        throw std::runtime_error(name(s, k) + ": not a boolean: " + v);
    }

    std::string text(const char* s, const char* k) const { return raw.get(s, k); }

    std::string choice(const char* s, const char* k, std::initializer_list<const char*> ok) const {
        std::string v = raw.get(s, k);
        for (const char* o : ok)
            if (v == o) return v;
        std::string list;
        for (const char* o : ok) list += std::string(list.empty() ? "" : " | ") + o;
        throw std::runtime_error(name(s, k) + " must be one of " + list + ", got " + v);
    }
};

}  // namespace

Config resolve(const RawConfig& raw) {
    Reader r{raw};
    Config c;

    c.run_name = r.text("run", "name");
    c.seed = r.u64("run", "seed");
    c.days = r.integer("run", "days");
    c.allow_unbalanced = r.boolean("run", "allow_unbalanced");

    c.trips_per_day = r.number("balance", "trips_per_day");
    c.tree_spacing = r.number("balance", "tree_spacing");
    c.talk_over_sight = r.number("balance", "talk_over_sight");
    c.start_fraction = r.number("balance", "start_fraction");
    c.trees_per_predator = r.number("balance", "trees_per_predator");

    c.width_config = r.integer("world", "width");
    c.fruit_per_tree = r.integer("world", "fruit_per_tree");
    // A standalone config written before fruit_distribution existed used uniform stock.
    for (const auto& entry : raw.entries())
        if (entry.section == "world" && entry.key == "fruit_distribution")
            c.uneven_fruit = r.choice("world", "fruit_distribution", {"uniform", "uneven"}) == "uneven";
    c.tree_min_city_distance = r.integer("world", "tree_min_city_distance");
    c.lair_count = r.integer("world", "lair_count");
    c.scale = r.number("world", "scale");

    c.type_bit = r.boolean("ids", "type_bit");
    c.extra_bits = r.integer("ids", "extra_bits");

    c.bean_max_move = r.integer("beans", "max_move");
    c.bean_sight = r.integer("beans", "sight_radius");
    c.pick_radius = r.integer("beans", "pick_radius");
    c.carry_capacity = r.integer("beans", "carry_capacity");
    c.kids_per_bean_cap = r.integer("beans", "kids_per_bean_cap");
    c.visible_trees = r.integer("beans", "visible_trees");
    c.visible_predators = r.integer("beans", "visible_predators");
    c.heard_beans = r.integer("beans", "heard_beans");

    c.hidden_units = r.integer("brain", "hidden_units");
    c.memory_units = r.integer("brain", "memory_units");
    c.sample_actions = r.boolean("brain", "sample_actions");
    c.forward = r.choice("brain", "forward", {"cpu", "cuda"});

    c.ppo_epochs = r.integer("ppo", "epochs");
    c.ppo_clip = r.number("ppo", "clip");
    c.learning_rate = r.number("ppo", "learning_rate");
    c.adam_beta1 = r.number("ppo", "adam_beta1");
    c.adam_beta2 = r.number("ppo", "adam_beta2");
    c.adam_eps = r.number("ppo", "adam_eps");
    c.discount = r.number("ppo", "discount");
    c.gae_lambda = r.number("ppo", "gae_lambda");
    c.value_coef = r.number("ppo", "value_coef");
    c.entropy_coef = r.number("ppo", "entropy_coef");
    c.max_grad_norm = r.number("ppo", "max_grad_norm");
    c.train_chunk = r.integer("ppo", "train_chunk");

    c.instinct_days = r.integer("instinct", "days");
    c.instinct_steps = r.integer("instinct", "steps");
    c.instinct_learning_rate = r.number("instinct", "learning_rate");
    c.instinct_train_value = r.boolean("instinct", "train_value");

    c.teamwork_weight = r.number("reward", "teamwork_weight");
    c.reward_pickup = r.number("reward", "pickup");
    c.reward_delivery = r.number("reward", "delivery");
    c.reward_lost_at_day_end = r.number("reward", "lost_at_day_end");

    c.pred_sight = r.integer("predators", "sight_radius");
    c.catch_radius = r.integer("predators", "catch_radius");
    c.loneliness_radius = r.integer("predators", "loneliness_radius");
    c.patrol_radius = r.integer("predators", "patrol_radius");
    c.patrol_ticks = r.integer("predators", "patrol_ticks");

    c.beans_talk = r.boolean("comm", "beans_talk");
    c.ablation = r.choice("comm", "ablation", {"none", "silence", "scramble"});
    c.ablation_from_day = r.integer("comm", "ablation_from_day");

    c.ranking_method = r.choice("ranking", "method", {"random", "food", "talk", "chain"});
    c.chain_gamma = r.number("ranking", "chain_gamma");
    c.chain_depth = r.integer("ranking", "chain_depth");

    c.decomposition = r.choice("parallel", "decomposition", {"agents", "strips"});
    c.sensing = r.choice("parallel", "sensing", {"naive", "grid"});
    c.maps = r.integer("parallel", "maps");

    c.output_dir = r.text("output", "dir");
    c.comm_log_every = r.integer("output", "comm_log_every");
    c.checksum_every_day = r.boolean("output", "checksum_every_day");

    // ---- Derived values: the same formulas, in the same order, as analysis/balance.py ----
    const double scale = 1.0 * c.scale;
    const double w = c.width_config * std::sqrt(scale);
    const double speed = c.bean_max_move;
    const double sight = c.bean_sight;
    const double fruit = c.fruit_per_tree;

    if (w != std::floor(w))
        throw std::runtime_error("world.width x sqrt(world.scale) = " + fmt_double(w) +
                                 " is not a whole number of cells; pick a scale such as 1, 4, "
                                 "16, 64 or 256");
    c.width = static_cast<int>(w);

    c.d_avg = (1.0 / 3.0) * w;
    c.d_max = (1.0 / 2.0) * w;

    double trees = r.is_auto("world", "tree_count")
                       ? py_round(std::pow(w / (c.tree_spacing * sight), 2.0))
                       : r.number("world", "tree_count") * scale;
    c.tree_count = Reader::to_int(trees, "world.tree_count (resolved)");

    double ticks = r.is_auto("time", "ticks_per_day")
                       ? std::ceil(c.trips_per_day * 2 * c.d_avg / speed)
                       : r.number("time", "ticks_per_day");
    c.ticks_per_day = Reader::to_int(ticks, "time.ticks_per_day (resolved)");

    double talk = r.is_auto("comm", "range") ? std::ceil(c.talk_over_sight * sight)
                                             : r.number("comm", "range");
    c.talk_range = Reader::to_int(talk, "comm.range (resolved)");

    double eat = r.is_auto("predators", "eat_ticks") ? std::ceil(sight / speed)
                                                     : r.number("predators", "eat_ticks");
    c.eat_ticks = Reader::to_int(eat, "predators.eat_ticks (resolved)");

    double pred_speed = r.is_auto("predators", "max_move") ? speed + 1
                                                           : r.number("predators", "max_move");
    c.pred_max_move = Reader::to_int(pred_speed, "predators.max_move (resolved)");

    double max_beans = trees * fruit;
    c.max_beans = Reader::to_int(max_beans, "max beans (T x F)");

    double start = r.is_auto("beans", "start_count")
                       ? py_round(c.start_fraction * max_beans)
                       : r.number("beans", "start_count") * scale;
    c.bean_start_count = Reader::to_int(start, "beans.start_count (resolved)");

    double preds = r.is_auto("predators", "start_count")
                       ? std::max(1.0, py_round(trees / c.trees_per_predator))
                       : r.number("predators", "start_count") * scale;
    c.pred_start_count = Reader::to_int(preds, "predators.start_count (resolved)");

    if (c.type_bit) {
        c.index_bits = ceil_log2(static_cast<uint64_t>(std::max(c.tree_count, c.max_beans)));
        c.id_bits = 1 + c.index_bits;
    } else {
        c.index_bits = ceil_log2(static_cast<uint64_t>(c.tree_count) + c.max_beans);
        c.id_bits = c.index_bits;
    }
    c.message_bits = r.is_auto("comm", "message_bits") ? c.id_bits + c.extra_bits
                                                        : r.integer("comm", "message_bits");

    c.trips = ticks * speed / (2 * c.d_avg);
    c.spacing = w / std::sqrt(trees);
    const double halo = std::max(sight, std::max(talk, pred_speed));
    c.max_strip_ranks = static_cast<int>(std::floor(w / halo));

    c.input_size = c.visible_trees * (5 + c.id_bits) + c.visible_predators * 5 +
                   c.heard_beans * (4 + c.id_bits + c.message_bits) + 3;

    // ---- Sanity: values the code can't run with ----
    auto require = [](bool ok, const std::string& msg) {
        if (!ok) throw std::runtime_error(msg);
    };
    require(c.days >= 0, "run.days must be >= 0");
    require(c.width >= 3, "world.width must be at least 3");
    require(c.tree_count >= 1, "world.tree_count must be at least 1");
    require(c.fruit_per_tree >= 1, "world.fruit_per_tree must be at least 1");
    require(c.lair_count >= 1, "world.lair_count must be at least 1");
    require(c.ticks_per_day >= 1, "time.ticks_per_day must be at least 1");
    require(c.bean_start_count >= 0 && c.bean_start_count <= c.max_beans,
            "beans.start_count must be between 0 and T x F");
    require(c.pred_start_count >= 0, "predators.start_count must be >= 0");
    require(c.instinct_days >= 0 && c.instinct_steps >= 0,
            "instinct.days and instinct.steps must be >= 0");
    require(c.instinct_days == 0 || c.instinct_steps >= 1,
            "instinct.steps must be at least 1 when instinct.days > 0");
    require(c.id_bits <= 31, "id_bits above 31 is not supported");
    require(c.message_bits >= 0 && c.message_bits <= 32, "comm.message_bits must be 0 to 32");
    require(c.maps >= 1, "parallel.maps must be at least 1");
    require(c.visible_trees >= 0 && c.visible_predators >= 0 && c.heard_beans >= 0,
            "beans.visible_trees, visible_predators and heard_beans must be >= 0");
    require(c.hidden_units >= 1 && c.memory_units >= 1, "brain sizes must be >= 1");
    // LOCKED rules that are code, not numbers (IMPLEMENTATION.md section 3).
    require(c.carry_capacity == 1, "beans.carry_capacity is LOCKED at 1");
    require(c.kids_per_bean_cap == 0, "beans.kids_per_bean_cap is LOCKED at 0 (no cap)");
    return c;
}

// ---------------------------------------------------------------------------------------
// Balance checks: the same rules, order and wording as analysis/balance.py checks().

std::vector<Check> balance_checks(const Config& c) {
    const double reach = std::ceil(2 * c.d_max / c.bean_max_move);
    const double ticks = c.ticks_per_day, speed = c.bean_max_move, sight = c.bean_sight;
    std::vector<Check> out;
    out.push_back({"Reach: the farthest tree and back fits in a day", ticks >= reach,
                   "ticks " + fmt_number(ticks) + " >= " + fmt_number(reach)});
    out.push_back({"Trips: a bean can feed itself and a kid, but food isn't trivial (2 to 4)",
                   2 <= c.trips && c.trips <= 4, "trips per day " + fmt_double(c.trips)});
    out.push_back({"Sightings: trees are usually out of sight (spacing 1 to 2 sight radii)",
                   sight <= c.spacing && c.spacing <= 2 * sight,
                   "spacing " + fmt_double(c.spacing) + " vs sight " + fmt_number(sight)});
    out.push_back({"Group tension: one tree feeds about one group (3 to 6 fruit)",
                   3 <= c.fruit_per_tree && c.fruit_per_tree <= 6,
                   "fruit per tree " + fmt_number(c.fruit_per_tree)});
    out.push_back({"Warnings: talk range is longer than sight", c.talk_range > sight,
                   "talk " + fmt_number(c.talk_range) + " vs sight " + fmt_number(sight)});
    out.push_back({"Chase: predators are faster than beans", c.pred_max_move > speed,
                   fmt_number(c.pred_max_move) + " vs " + fmt_number(speed)});
    out.push_back({"Escape: while a predator eats, a bean that runs at once gets out of sight",
                   c.eat_ticks * speed >= sight,
                   fmt_number(c.eat_ticks) + " ticks x " + fmt_number(speed) + " = " +
                       fmt_number(c.eat_ticks * speed) + " >= " + fmt_number(sight)});
    out.push_back({"Growth: the colony starts below its ceiling",
                   c.bean_start_count < c.max_beans,
                   "start " + fmt_number(c.bean_start_count) + " < ceiling " +
                       fmt_number(c.max_beans)});
    return out;
}

// ---------------------------------------------------------------------------------------
// Printing

std::vector<std::pair<std::string, std::string>> resolved_entries(const RawConfig& raw,
                                                                   const Config& c) {
    // Keys whose resolved value differs from the raw text (auto, or scaled by world.scale).
    struct Resolved {
        const char* name;
        double value;
    };
    const Resolved resolved[] = {
        {"world.tree_count", double(c.tree_count)},
        {"time.ticks_per_day", double(c.ticks_per_day)},
        {"beans.start_count", double(c.bean_start_count)},
        {"predators.start_count", double(c.pred_start_count)},
        {"predators.max_move", double(c.pred_max_move)},
        {"predators.eat_ticks", double(c.eat_ticks)},
        {"comm.range", double(c.talk_range)},
        {"comm.message_bits", double(c.message_bits)},
    };
    std::vector<std::pair<std::string, std::string>> out;
    for (const RawEntry& e : raw.entries()) {
        std::string name = e.section + "." + e.key;
        std::string value = e.value;
        for (const Resolved& r : resolved)
            if (name == r.name) value = fmt_number(r.value);
        out.push_back({name, value});
    }
    out.push_back({"derived.width", fmt_number(c.width)});
    out.push_back({"derived.max_beans", fmt_number(c.max_beans)});
    out.push_back({"derived.id_bits", fmt_number(c.id_bits)});
    out.push_back({"derived.index_bits", fmt_number(c.index_bits)});
    out.push_back({"derived.input_size", fmt_number(c.input_size)});
    out.push_back({"derived.d_avg", fmt_double(c.d_avg)});
    out.push_back({"derived.d_max", fmt_double(c.d_max)});
    out.push_back({"derived.trips", fmt_double(c.trips)});
    out.push_back({"derived.spacing", fmt_double(c.spacing)});
    out.push_back({"derived.max_strip_ranks", fmt_number(c.max_strip_ranks)});
    return out;
}

void print_config(const RawConfig& raw, const Config& c, std::FILE* out) {
    for (const auto& kv : resolved_entries(raw, c))
        std::fprintf(out, "%s = %s\n", kv.first.c_str(), kv.second.c_str());
    for (const Check& ch : balance_checks(c))
        std::fprintf(out, "check.%s = %s ; %s\n",
                     ch.name.substr(0, ch.name.find(':')).c_str(), ch.passed ? "ok" : "FAIL",
                     ch.detail.c_str());
}

}  // namespace bt
