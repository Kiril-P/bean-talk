// MPI by bean (docs/IMPLEMENTATION.md section 20.4) and the many-maps layer.
//
// One Comm is the group of ranks that runs one map. Bean b belongs to rank b mod size.
// Everything else (the snapshot, trees, predators, the store and the ranking) is replicated
// and computed identically on every rank of the group. Without BT_MPI, or with one rank,
// every call here is a no-op and the simulation is the serial one.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#ifdef BT_MPI
#include <mpi.h>
#endif

namespace bt {

// One bean's decision this tick, as every rank needs it (section 20.4 step 2).
struct DecisionRecord {
    int32_t bean, nx, ny;
    uint32_t target_id;
    int32_t target_index;
    int8_t type, target_kind, target_valid, pad;
    uint32_t signal;  // signal bit k at bit k (message_bits <= 32)
};

struct Comm {
    int rank = 0, size = 1;
    // The many-maps layer: which map this group runs and how many groups there are.
    int map = 0, maps = 1, world_rank = 0, world_size = 1;
#ifdef BT_MPI
    MPI_Comm comm = MPI_COMM_SELF;
#endif

    bool owns(int bean) const { return size == 1 || bean % size == rank; }
    int owner(int bean) const { return size == 1 ? 0 : bean % size; }

    // Every rank's records, concatenated in rank order.
    void allgather(const std::vector<DecisionRecord>& mine,
                   std::vector<DecisionRecord>& all) const;
    // Element-wise sum over the group (exact for integers; each slot written by one rank).
    void sum_u64(std::vector<uint64_t>& v) const;
    // Element-wise max over the group.
    void max_f64(double* v, int n) const;
    // Integer sum of one value over the group.
    long long sum_ll(long long v) const;
    // Weights for births across ranks: start a send or a receive of n floats.
    void send_floats(const float* p, size_t n, int to);
    void recv_floats(float* p, size_t n, int from);
    void wait_all();
    // Host names of every rank in the group, in rank order (rank 0 gets them all).
    std::vector<std::string> hosts(const std::string& mine) const;
    void barrier() const;

#ifdef BT_MPI
    std::vector<MPI_Request> pending;
#endif
};

// The group this process belongs to. main() sets it; tests and one-process runs keep the
// default (one rank, one map).
Comm& group_comm();

}  // namespace bt
