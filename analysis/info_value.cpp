// How much could perfect communication about trees be worth in this world?
//
// The scripted forager (section 11.1) runs on fresh maps twice from the same morning:
//   sight     - it knows only the trees in its own sight, else walks to its favourite tree;
//   informed  - when no tree is in sight it is told the nearest tree that still has fruit,
//               as if a perfect message reached every bean every tick.
// Same beans, same trees, same draws; nothing learns. The gap in fruit delivered is an upper
// bound on what tree messages could add for a colony that forages this way. Predators are
// on unless the config turns them off; the forager ignores them in both arms.
//
//   info_value --config data/default.ini [--set k=v ...] --seeds 30 --days 5
// prints CSV: seed,arm,day,beans_start,picked,delivered,lost_day_end,caught
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "core/config.hpp"
#include "world/sim.hpp"

namespace bt {

class InfoValue {
public:
    static void run(const Config& c, bool informed, int days, const char* arm) {
        Config pc = c;
        pc.instinct_days = 0;
        pc.comm_log_every = 0;
        pc.beans_talk = false;
        Sim p(pc, /*practice=*/true);
        p.setup();
        std::vector<int> perm(size_t(c.tree_count));
        for (int X = 0; X < c.tree_count; ++X) perm[size_t(X)] = X;
        p.rng_.shuffle(perm, WORLD, PRACTICE_TICK0, INSTINCT_TREE);
        p.favourite_.assign(size_t(c.max_beans), -1);
        for (int b = 0; b < c.bean_start_count; ++b)
            p.favourite_[size_t(b)] = perm[size_t(b % c.tree_count)];
        p.informed_teacher_ = informed;
        for (int k = 0; k < days; ++k) {
            const DayStats st = p.run_practice_day();
            std::printf("%llu,%s,%d,%d,%d,%d,%d,%d\n", (unsigned long long)c.seed, arm, k,
                        st.beans_start, st.fruit_picked, st.fruit_delivered,
                        st.fruit_lost_day_end, st.caught);
            p.morning_reset();
        }
    }
};

}  // namespace bt

int main(int argc, char** argv) {
    std::vector<std::string> configs, sets;
    int seeds = 30, days = 5;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i], v = argv[i + 1];
        if (a == "--config") configs.push_back(v);
        else if (a == "--set") sets.push_back(v);
        else if (a == "--seeds") seeds = std::atoi(v.c_str());
        else if (a == "--days") days = std::atoi(v.c_str());
    }
    std::printf("seed,arm,day,beans_start,picked,delivered,lost_day_end,caught\n");
    for (int s = 1; s <= seeds; ++s) {
        bt::RawConfig raw;
        for (const std::string& f : configs) raw.load_file(f);
        for (const std::string& kv : sets) raw.set(kv);
        raw.set("run.seed=" + std::to_string(s));
        raw.set("run.allow_unbalanced=true");
        const bt::Config c = bt::resolve(raw);
        bt::InfoValue::run(c, false, days, "sight");
        bt::InfoValue::run(c, true, days, "informed");
    }
    return 0;
}
