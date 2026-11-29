#include "io/output.hpp"

#include <cstdlib>
#include <cstring>
#include <ctime>
#include <stdexcept>

#include "core/util.hpp"
#include "git_info.hpp"
#ifndef _WIN32
#include <unistd.h>
#endif

namespace bt {

const char* git_sha() { return BT_GIT_SHA; }
bool git_dirty() { return BT_GIT_DIRTY; }

std::string utc_now() {
    std::time_t t = std::time(nullptr);
    char buf[32];
    std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&t));
    return buf;
}

std::string host_name() {
#ifdef _WIN32
    const char* h = std::getenv("COMPUTERNAME");
    return h ? h : "unknown";
#else
    char buf[256] = {0};
    if (gethostname(buf, sizeof buf - 1) == 0) return buf;
    return "unknown";
#endif
}

namespace {

std::string json_string(const std::string& s) {
    std::string out = "\"";
    for (char ch : s) {
        if (ch == '"' || ch == '\\') {
            out += '\\';
            out += ch;
        } else if (static_cast<unsigned char>(ch) < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof buf, "\\u%04x", ch);
            out += buf;
        } else {
            out += ch;
        }
    }
    return out + "\"";
}

// True if v matches the JSON number grammar -?(0|[1-9]\d*)(\.\d+)?([eE][+-]?\d+)?
// (strtod also takes ".0003", "1.", "+1", "0x10", "NAN" and "007", which JSON doesn't).
bool is_json_number(const std::string& v) {
    size_t i = 0;
    const size_t n = v.size();
    auto digits = [&]() {
        const size_t start = i;
        while (i < n && v[i] >= '0' && v[i] <= '9') ++i;
        return i > start;
    };
    if (i < n && v[i] == '-') ++i;
    if (i < n && v[i] == '0') {
        ++i;
    } else if (i < n && v[i] >= '1' && v[i] <= '9') {
        digits();
    } else {
        return false;
    }
    if (i < n && v[i] == '.') {
        ++i;
        if (!digits()) return false;
    }
    if (i < n && (v[i] == 'e' || v[i] == 'E')) {
        ++i;
        if (i < n && (v[i] == '+' || v[i] == '-')) ++i;
        if (!digits()) return false;
    }
    return i == n;
}

// A config value as JSON: JSON numbers and true/false unquoted, everything else a string.
std::string json_value(const std::string& v) {
    if (v == "true" || v == "false" || is_json_number(v)) return v;
    return json_string(v);
}

std::FILE* open_or_throw(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "w");
    if (!f) throw std::runtime_error("cannot write " + path);
    return f;
}

}  // namespace

RunOutput::RunOutput(const Config& c, const std::string& dir) {
    const char* job = std::getenv("SLURM_JOB_ID");
    path_ = dir + "/" + c.run_name + "-s" + fmt_u64(c.seed) + "-" + git_sha() + "-" +
            (job && *job ? job : "local");
    make_dirs(path_);
    days_ = open_or_throw(path_ + "/days.csv");
    std::fprintf(days_,
                 "day,beans_start,caught,fruit_picked,fruit_delivered,fruit_lost_day_end,fed,"
                 "starved,births,beans_end,trips_mean,reward_mean,message_ones_frac,"
                 "weights_hash\n");
    if (c.comm_log_every > 0) {
        comm_ = open_or_throw(path_ + "/comm.csv");
        std::fprintf(comm_,
                     "day,tick,bean,x,y,carrying,in_city,nearest_tree,nearest_tree_fruit,"
                     "predators_seen,action_type,target_id,target_valid,message_hex,"
                     "heard_ids\n");
    }
    timings_ = open_or_throw(path_ + "/timings.csv");
    std::fprintf(timings_, "day,phase,seconds\n");
}

RunOutput::~RunOutput() {
    if (days_) std::fclose(days_);
    if (comm_) std::fclose(comm_);
    if (timings_) std::fclose(timings_);
}

void RunOutput::write_run_json(const RunInfo& info) const {
    std::FILE* f = open_or_throw(path_ + "/run.json");
    std::fprintf(f, "{\n");
    std::fprintf(f, "  \"git_sha\": %s,\n", json_string(git_sha()).c_str());
    std::fprintf(f, "  \"git_dirty\": %s,\n", git_dirty() ? "true" : "false");
    std::fprintf(f, "  \"ranks\": %d,\n  \"threads\": %d,\n", info.ranks, info.threads);
    std::fprintf(f, "  \"hosts\": [");
    for (size_t i = 0; i < info.hosts.size(); ++i)
        std::fprintf(f, "%s%s", i ? ", " : "", json_string(info.hosts[i]).c_str());
    std::fprintf(f, "],\n");
    std::fprintf(f, "  \"libtorch\": %s,\n", json_string(info.libtorch).c_str());
    std::fprintf(f, "  \"start_time\": %s,\n", json_string(info.start_time).c_str());
    std::fprintf(f, "  \"end_time\": %s,\n", json_string(info.end_time).c_str());
    std::fprintf(f, "  \"allow_unbalanced\": %s,\n", info.allow_unbalanced ? "true" : "false");
    std::fprintf(f, "  \"days_run\": %d,\n", info.days_run);
    if (info.extinct_day >= 0)
        std::fprintf(f, "  \"extinct_on_day\": %d,\n", info.extinct_day);
    else
        std::fprintf(f, "  \"extinct_on_day\": null,\n");
    std::fprintf(f, "  \"final_weights_hash\": %s,\n", json_string(info.final_hash).c_str());
    std::fprintf(f, "  \"instinct\": {\"seconds\": %s, \"practice_deliveries\": [",
                 fmt_double(info.instinct_seconds).c_str());
    for (size_t i = 0; i < info.practice_deliveries.size(); ++i)
        std::fprintf(f, "%s%d", i ? ", " : "", info.practice_deliveries[i]);
    std::fprintf(f, "]},\n");
    std::fprintf(f, "  \"balance_checks\": {\n");
    for (size_t i = 0; i < info.checks.size(); ++i)
        std::fprintf(f, "    %s: %s%s\n", json_string(info.checks[i].name).c_str(),
                     info.checks[i].passed ? "true" : "false",
                     i + 1 < info.checks.size() ? "," : "");
    std::fprintf(f, "  },\n");
    std::fprintf(f, "  \"config\": {\n");
    for (size_t i = 0; i < info.config.size(); ++i)
        std::fprintf(f, "    %s: %s%s\n", json_string(info.config[i].first).c_str(),
                     json_value(info.config[i].second).c_str(),
                     i + 1 < info.config.size() ? "," : "");
    std::fprintf(f, "  }\n}\n");
    std::fclose(f);
}

void RunOutput::write_day(const DayStats& s) {
    std::fprintf(days_, "%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%s,%s,%s,%s\n", s.day, s.beans_start,
                 s.caught, s.fruit_picked, s.fruit_delivered, s.fruit_lost_day_end, s.fed,
                 s.starved, s.births, s.beans_end, fmt_double(s.trips_mean).c_str(),
                 fmt_double(s.reward_mean).c_str(), fmt_double(s.message_ones_frac).c_str(),
                 s.has_hash ? fmt_hex64(s.weights_hash).c_str() : "");
    std::fflush(days_);
}

void RunOutput::write_timings(int day, const Timers& t) {
    for (int p = 0; p < PH_COUNT; ++p)
        std::fprintf(timings_, "%d,%s,%.9f\n", day, PHASE_NAMES[p], t.seconds[p]);
    std::fflush(timings_);
}

void RunOutput::write_final_hash(uint64_t hash) const {
    std::FILE* f = open_or_throw(path_ + "/final_weights_hash.txt");
    std::fprintf(f, "%s\n", fmt_hex64(hash).c_str());
    std::fclose(f);
}

}  // namespace bt
