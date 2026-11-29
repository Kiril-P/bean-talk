// Run outputs (docs/IMPLEMENTATION.md section 21): the run folder, run.json, days.csv,
// comm.csv, timings.csv and final_weights_hash.txt.
#pragma once
#include <cstdio>
#include <string>
#include <vector>

#include "core/config.hpp"
#include "world/sim.hpp"

namespace bt {

struct RunInfo {
    std::vector<std::pair<std::string, std::string>> config;  // resolved section.key = value
    std::vector<Check> checks;
    std::string libtorch;
    int ranks = 1, threads = 1;
    std::vector<std::string> hosts;
    bool allow_unbalanced = false;
    std::string start_time, end_time;
    int days_run = 0;
    int extinct_day = -1;  // -1 = no extinction
    std::string final_hash;
    double instinct_seconds = 0;           // section 11.1 (0 when off)
    std::vector<int> practice_deliveries;  // fruit delivered per practice day
};

const char* git_sha();
bool git_dirty();
std::string utc_now();
std::string host_name();

class RunOutput {
public:
    // Creates <dir>/<run.name>-s<seed>-<git short sha>-<SLURM_JOB_ID or "local">/ and
    // opens the CSV files with their headers.
    RunOutput(const Config& c, const std::string& dir);
    ~RunOutput();

    const std::string& path() const { return path_; }
    std::FILE* comm_file() const { return comm_; }

    void write_run_json(const RunInfo& info) const;
    void write_day(const DayStats& s);
    void write_timings(int day, const Timers& t);
    void write_final_hash(uint64_t hash) const;

private:
    std::string path_;
    std::FILE* days_ = nullptr;
    std::FILE* comm_ = nullptr;
    std::FILE* timings_ = nullptr;
};

}  // namespace bt
