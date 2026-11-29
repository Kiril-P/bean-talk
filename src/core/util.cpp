#include "core/util.hpp"

#include <cerrno>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <sys/stat.h>
#include <sys/types.h>
#ifdef _WIN32
#include <direct.h>
#endif

namespace bt {

std::string fmt_double(double v) {
    if (std::isnan(v)) return "nan";
    if (std::isinf(v)) return v > 0 ? "inf" : "-inf";
    char buf[64];
    for (int prec = 1; prec <= 17; ++prec) {
        std::snprintf(buf, sizeof buf, "%.*g", prec, v);
        if (std::strtod(buf, nullptr) == v) break;
    }
    // Normalise the exponent: drop a '+' and leading zeros beyond two digits.
    std::string s(buf);
    std::string::size_type e = s.find('e');
    if (e == std::string::npos) return s;
    std::string mant = s.substr(0, e);
    std::string exp = s.substr(e + 1);
    char sign = '+';
    if (!exp.empty() && (exp[0] == '+' || exp[0] == '-')) {
        sign = exp[0];
        exp = exp.substr(1);
    }
    while (exp.size() > 2 && exp[0] == '0') exp = exp.substr(1);
    return mant + "e" + (sign == '-' ? "-" : "+") + exp;
}

std::string fmt_number(double v) {
    if (std::isfinite(v) && v == std::floor(v) && std::fabs(v) < 1e15) {
        char buf[32];
        std::snprintf(buf, sizeof buf, "%" PRId64, static_cast<int64_t>(v));
        return buf;
    }
    return fmt_double(v);
}

std::string fmt_u64(uint64_t v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%" PRIu64, v);
    return buf;
}

std::string fmt_hex64(uint64_t v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%016" PRIx64, v);
    return buf;
}

static bool make_one_dir(const std::string& p) {
#ifdef _WIN32
    int rc = _mkdir(p.c_str());
#else
    int rc = mkdir(p.c_str(), 0755);
#endif
    return rc == 0 || errno == EEXIST;
}

void make_dirs(const std::string& path) {
    for (std::string::size_type i = 1; i <= path.size(); ++i) {
        if (i == path.size() || path[i] == '/' || path[i] == '\\') {
            std::string part = path.substr(0, i);
            if (part.empty() || part.back() == ':') continue;
            if (!make_one_dir(part)) throw std::runtime_error("cannot create directory " + part);
        }
    }
}

int ceil_log2(uint64_t n) {
    int b = 0;
    while ((uint64_t(1) << b) < n) ++b;
    return b;
}

}  // namespace bt
