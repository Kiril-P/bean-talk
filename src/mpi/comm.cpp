#include "mpi/comm.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace bt {

Comm& group_comm() {
    static Comm c;
    return c;
}

#ifdef BT_MPI

namespace {
void check(int err, const char* what) {
    if (err != MPI_SUCCESS) throw std::runtime_error(std::string("MPI error in ") + what);
}
}  // namespace

void Comm::allgather(const std::vector<DecisionRecord>& mine,
                     std::vector<DecisionRecord>& all) const {
    if (size == 1) {
        all = mine;
        return;
    }
    const int bytes = int(mine.size() * sizeof(DecisionRecord));
    std::vector<int> counts(static_cast<size_t>(size)), displs(static_cast<size_t>(size));
    check(MPI_Allgather(&bytes, 1, MPI_INT, counts.data(), 1, MPI_INT, comm), "Allgather");
    long long total = 0;
    for (int r = 0; r < size; ++r) {
        displs[size_t(r)] = int(total);
        total += counts[size_t(r)];
    }
    all.resize(size_t(total) / sizeof(DecisionRecord));
    check(MPI_Allgatherv(mine.data(), bytes, MPI_BYTE, all.data(), counts.data(), displs.data(),
                         MPI_BYTE, comm),
          "Allgatherv");
}

void Comm::sum_u64(std::vector<uint64_t>& v) const {
    if (size == 1 || v.empty()) return;
    check(MPI_Allreduce(MPI_IN_PLACE, v.data(), int(v.size()), MPI_UINT64_T, MPI_SUM, comm),
          "Allreduce");
}

void Comm::max_f64(double* v, int n) const {
    if (size == 1 || n == 0) return;
    check(MPI_Allreduce(MPI_IN_PLACE, v, n, MPI_DOUBLE, MPI_MAX, comm), "Allreduce");
}

long long Comm::sum_ll(long long v) const {
    if (size == 1) return v;
    long long out = 0;
    check(MPI_Allreduce(&v, &out, 1, MPI_LONG_LONG, MPI_SUM, comm), "Allreduce");
    return out;
}

// Births: every rank walks the births in the same order and posts its sends and receives
// in that order with one tag, so MPI's non-overtaking rule matches each kid to its parent.
void Comm::send_floats(const float* p, size_t n, int to) {
    pending.emplace_back();
    check(MPI_Isend(p, int(n), MPI_FLOAT, to, 7, comm, &pending.back()), "Isend");
}

void Comm::recv_floats(float* p, size_t n, int from) {
    pending.emplace_back();
    check(MPI_Irecv(p, int(n), MPI_FLOAT, from, 7, comm, &pending.back()), "Irecv");
}

void Comm::wait_all() {
    if (pending.empty()) return;
    check(MPI_Waitall(int(pending.size()), pending.data(), MPI_STATUSES_IGNORE), "Waitall");
    pending.clear();
}

std::vector<std::string> Comm::hosts(const std::string& mine) const {
    if (size == 1) return {mine};
    const int L = 64;
    char buf[L] = {0};
    std::strncpy(buf, mine.c_str(), L - 1);
    std::vector<char> all(size_t(L) * size_t(size));
    check(MPI_Allgather(buf, L, MPI_CHAR, all.data(), L, MPI_CHAR, comm), "Allgather");
    std::vector<std::string> out;
    for (int r = 0; r < size; ++r) out.push_back(std::string(&all[size_t(r) * L]));
    return out;
}

void Comm::barrier() const {
    if (size > 1) MPI_Barrier(comm);
}

#else  // one process

void Comm::allgather(const std::vector<DecisionRecord>& mine,
                     std::vector<DecisionRecord>& all) const {
    all = mine;
}
void Comm::sum_u64(std::vector<uint64_t>&) const {}
void Comm::max_f64(double*, int) const {}
long long Comm::sum_ll(long long v) const { return v; }
void Comm::send_floats(const float*, size_t, int) {
    throw std::runtime_error("internal: a cross-rank birth without MPI");
}
void Comm::recv_floats(float*, size_t, int) {
    throw std::runtime_error("internal: a cross-rank birth without MPI");
}
void Comm::wait_all() {}
std::vector<std::string> Comm::hosts(const std::string& mine) const { return {mine}; }
void Comm::barrier() const {}

#endif

}  // namespace bt
