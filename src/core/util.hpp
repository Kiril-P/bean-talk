// Small helpers shared by every module: number formatting and directories.
#pragma once
#include <cstdint>
#include <string>

namespace bt {

// Shortest decimal text that reads back to exactly the same double (like Python's repr),
// with the exponent written the same way on every platform ("1e-08", not "1e-008").
std::string fmt_double(double v);

// An integer-valued double as an integer ("26", not "26.0"); otherwise fmt_double.
std::string fmt_number(double v);

std::string fmt_u64(uint64_t v);
std::string fmt_hex64(uint64_t v);

// mkdir -p. Throws std::runtime_error on failure.
void make_dirs(const std::string& path);

// Ceil(log2(n)) for n >= 1, exactly, in integers.
int ceil_log2(uint64_t n);

}  // namespace bt
