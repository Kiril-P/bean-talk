// Bean Talk entry point (docs/IMPLEMENTATION.md sections 1, 3 and 21).
//   bean_talk --config <file> [--config <file> ...] [--set section.key=value ...]
//             [--out <dir>] [--print-config]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <vector>

#include "core/config.hpp"
#include "core/parallel.hpp"
#include "core/util.hpp"
#include "io/output.hpp"
#include "mpi/comm.hpp"
#include "world/sim.hpp"
#ifdef BT_MPI
#include <mpi.h>
#endif

namespace {

void usage() {
    std::fprintf(stderr,
                 "usage: bean_talk --config <file> [--config <file> ...] "
                 "[--set section.key=value ...] [--out <dir>] [--print-config]\n");
}

// Settings this build can't run yet; refuse rather than run something else.
std::string unsupported(const bt::Config& c) {
    if (c.decomposition != "agents")
        return "parallel.decomposition = " + c.decomposition + " (phase 2)";
    if (c.forward != "cpu") return "brain.forward = " + c.forward + " (the CUDA milestone)";
    if (c.ranking_method == "chain") return "ranking.method = chain";
    return "";
}

}  // namespace

// MPI: one process group per map (parallel.maps); within a group, beans are split by
// index (section 20.4). Without BT_MPI the program is one rank running one map.
// MPI starts only when a launcher (srun with PMIx, mpirun, or PMI) started this process.
// A plain run of an MPI build (the tests, --print-config inside a batch script) stays one
// process: Open MPI's singleton start can hang inside a Slurm job.
bool launched_by_mpi() {
    for (const char* v : {"OMPI_COMM_WORLD_SIZE", "PMIX_RANK", "PMI_RANK", "PMI_SIZE"})
        if (std::getenv(v)) return true;
    return false;
}

struct MpiSession {
    bool on = false;
    MpiSession(int& argc, char**& argv) {
#ifdef BT_MPI
        if (!launched_by_mpi()) return;
        int provided = 0;
        MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
        on = true;
#else
        (void)argc;
        (void)argv;
#endif
    }
    ~MpiSession() {
#ifdef BT_MPI
        if (!on) return;
        bt::Comm& g = bt::group_comm();
        if (g.comm != MPI_COMM_SELF && g.comm != MPI_COMM_WORLD) MPI_Comm_free(&g.comm);
        MPI_Finalize();
#endif
    }
};

// Split the job's ranks into parallel.maps equal groups. Returns false (after a message)
// when the rank count doesn't divide.
bool join_group(int maps, bool mpi_on) {
    bt::Comm& g = bt::group_comm();
#ifdef BT_MPI
    if (!mpi_on) {
        if (maps != 1) {
            std::fprintf(stderr, "bean_talk: parallel.maps > 1 needs srun or mpirun\n");
            return false;
        }
        return true;
    }
    MPI_Comm_rank(MPI_COMM_WORLD, &g.world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &g.world_size);
    if (g.world_size % maps != 0) {
        if (g.world_rank == 0)
            std::fprintf(stderr, "bean_talk: %d ranks can't be split into %d maps\n",
                         g.world_size, maps);
        return false;
    }
    const int per = g.world_size / maps;
    g.map = g.world_rank / per;
    g.maps = maps;
    MPI_Comm_split(MPI_COMM_WORLD, g.map, g.world_rank, &g.comm);
    MPI_Comm_rank(g.comm, &g.rank);
    MPI_Comm_size(g.comm, &g.size);
#else
    if (maps != 1) {
        std::fprintf(stderr, "bean_talk: parallel.maps > 1 needs an MPI build\n");
        return false;
    }
#endif
    return true;
}

int main(int argc, char** argv) {
    MpiSession mpi(argc, argv);
    (void)bt::omp_threads();  // read before LibTorch exists
    std::vector<std::string> configs, sets;
    std::string out_dir;
    bool print = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if ((a == "--config" || a == "--set" || a == "--out") && i + 1 < argc) {
            const std::string v = argv[++i];
            if (a == "--config")
                configs.push_back(v);
            else if (a == "--set")
                sets.push_back(v);
            else
                out_dir = v;
        } else if (a == "--print-config") {
            print = true;
        } else if (a == "--help" || a == "-h") {
            usage();
            return 0;
        } else {
            std::fprintf(stderr, "bean_talk: unknown or incomplete argument %s\n", a.c_str());
            usage();
            return 2;
        }
    }
    if (configs.empty()) {
        std::fprintf(stderr, "bean_talk: give at least --config data/default.ini\n");
        usage();
        return 2;
    }

    try {
        bt::RawConfig raw;
        for (const std::string& f : configs) raw.load_file(f);
        for (const std::string& s : sets) raw.set(s);
        bt::Config c0 = bt::resolve(raw);
        if (!print && !join_group(c0.maps, mpi.on)) return 2;
        const bt::Comm& grp = bt::group_comm();
        if (grp.maps > 1) {  // map g: its own seed (and so its own world)
            raw.set("run.seed=" + std::to_string(c0.seed + uint64_t(grp.map)));
            c0 = bt::resolve(raw);
        }
        const bt::Config c = c0;
        const bool writer = grp.rank == 0;  // rank 0 of each group writes its map's files

        if (print) {
            bt::print_config(raw, c, stdout);
            return 0;
        }

        const std::vector<bt::Check> checks = bt::balance_checks(c);
        bool balanced = true;
        for (const bt::Check& ch : checks) {
            if (!ch.passed) {
                balanced = false;
                if (grp.world_rank == 0)
                    std::fprintf(stderr, "balance check failed: %s: %s\n", ch.name.c_str(),
                                 ch.detail.c_str());
            }
        }
        if (!balanced && !c.allow_unbalanced) {
            std::fprintf(stderr,
                         "bean_talk: refusing to start an unbalanced config "
                         "(see docs/BALANCING.md; --set run.allow_unbalanced=true overrides)\n");
            return 3;
        }
        const std::string missing = unsupported(c);
        if (!missing.empty()) {
            std::fprintf(stderr, "bean_talk: not implemented yet: %s\n", missing.c_str());
            return 4;
        }

        bt::Sim sim(c);
        if (!sim.trainer().trains() && writer)
            std::fprintf(stderr,
                         "bean_talk: WARNING: built without BT_TORCH, so beans do not train. "
                         "Use this binary for testing the day loop only.\n");
        sim.setup();

        std::unique_ptr<bt::RunOutput> outp;
        if (writer) outp.reset(new bt::RunOutput(c, out_dir.empty() ? c.output_dir : out_dir));
        if (writer && grp.size == 1) sim.set_comm_log(outp->comm_file());
        bt::RunInfo info;
        info.config = bt::resolved_entries(raw, c);
        info.checks = checks;
        info.libtorch = sim.trainer().name();
        info.threads = bt::omp_threads();
        info.ranks = grp.size;
        info.hosts = grp.hosts(bt::host_name());
        info.allow_unbalanced = c.allow_unbalanced;
        info.start_time = bt::utc_now();
        info.instinct_seconds = sim.instinct_seconds();
        info.practice_deliveries = sim.practice_deliveries();
        if (c.instinct_days > 0 && writer)
            std::fprintf(stderr,
                         "bean_talk: instinct: %d practice days, %d imitation steps, %.1f s\n",
                         c.instinct_days, c.instinct_steps, info.instinct_seconds);
        if (writer) outp->write_run_json(info);

        for (int d = 0; d < c.days; ++d) {
            bt::Timers timers;
            const bt::DayStats s = sim.run_day(timers);
            // Each phase's time is the slowest rank's: that's what the group waits for.
            grp.max_f64(timers.seconds, bt::PH_COUNT);
            if (writer) {
                outp->write_day(s);
                outp->write_timings(s.day, timers);
            }
            info.days_run = d + 1;
            if (s.extinct) {
                info.extinct_day = s.day;
                if (writer) std::fprintf(stderr, "bean_talk: extinction on day %d (no bean was fed)\n",
                             s.day);
                break;
            }
        }
        const uint64_t hash = sim.weights_hash();
        if (!writer) return 0;
        outp->write_final_hash(hash);
        info.final_hash = bt::fmt_hex64(hash);
        info.end_time = bt::utc_now();
        outp->write_run_json(info);
        std::printf("bean_talk: %d days, %d beans alive, weights hash %s -> %s\n",
                    info.days_run, sim.alive_count(), info.final_hash.c_str(),
                    outp->path().c_str());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "bean_talk: %s\n", e.what());
        return 1;
    }
}
