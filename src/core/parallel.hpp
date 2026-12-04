// Threads for our own OpenMP loops (docs/IMPLEMENTATION.md section 20.3).
//
// LibTorch is told to use one internal thread (torch::set_num_threads(1)), and with some
// LibTorch builds that also lowers the OpenMP default thread count. So the count is read
// once, before the trainer exists, and every parallel region names it explicitly.
#pragma once
#include <exception>
#ifdef BT_OPENMP
#include <omp.h>
#endif

namespace bt {

inline int omp_threads() {
#ifdef BT_OPENMP
    static const int n = omp_get_max_threads();
    return n;
#else
    return 1;
#endif
}

// Run fn(0) .. fn(count - 1) on omp_threads() threads, one index at a time (dynamic, 1).
// Each index must write only its own data. The first exception is rethrown afterwards.
template <typename Fn>
void parallel_chunks(int count, Fn fn) {
    std::exception_ptr error;
#ifdef BT_OPENMP
#pragma omp parallel for num_threads(omp_threads()) schedule(dynamic, 1)
#endif
    for (int i = 0; i < count; ++i) {
        try {
            fn(i);
        } catch (...) {
#ifdef BT_OPENMP
#pragma omp critical(bt_parallel_chunks)
#endif
            if (!error) error = std::current_exception();
        }
    }
    if (error) std::rethrow_exception(error);
}

}  // namespace bt
