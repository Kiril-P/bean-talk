// Bounded workers. Each indexed operation owns its writes; joining propagates errors.
#pragma once
#include <algorithm>
#include <future>
#include <vector>

namespace bt {
template <typename Function>
void run_rollout_workers(int count, int workers, Function operation) {
    workers = std::min(count, workers);
    if (workers < 1) return;
    auto run_lane = [&](int lane) {
        for (int i = lane; i < count; i += workers) operation(i);
    };
    std::vector<std::future<void>> jobs;
    for (int lane = 1; lane < workers; ++lane)
        jobs.emplace_back(std::async(std::launch::async, run_lane, lane));
    run_lane(0);
    for (auto& job : jobs) job.get();
}
} // namespace bt
