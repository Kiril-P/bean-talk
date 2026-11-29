// T4 Forward (docs/IMPLEMENTATION.md section 22): our C++ forward pass against the PyTorch
// prototype's vectors (tests/vectors/forward.txt from prototype/make_vectors.py), over a
// whole day per bean, memory carried tick to tick. Max absolute difference must be <= 1e-5.
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "nn/net.hpp"

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: test_forward tests/vectors/forward.txt\n");
        return 2;
    }
    std::ifstream in(argv[1]);
    if (!in) {
        std::fprintf(stderr, "cannot read %s (run prototype/make_vectors.py)\n", argv[1]);
        return 2;
    }
    std::map<std::string, std::vector<double>> arrays;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        std::string name;
        size_t n = 0;
        ss >> name >> n;
        std::vector<double> v(n);
        for (size_t i = 0; i < n; ++i) ss >> v[i];
        if (!ss) {
            std::fprintf(stderr, "bad array %s\n", name.c_str());
            return 2;
        }
        arrays[name] = v;
    }
    const std::vector<double>& dims = arrays["dims"];
    const int I = int(dims[0]), H = int(dims[1]), M = int(dims[2]), T = int(dims[3]),
              B = int(dims[4]), D = int(dims[5]), N = int(dims[6]);
    const bt::NetShape s = bt::NetShape::make(I, H, M, T, B);
    if (arrays["weights"].size() != size_t(N) * s.total) {
        std::fprintf(stderr, "weights: %lu values, expected %d x %lu\n",
                     (unsigned long)arrays["weights"].size(),
                     N, (unsigned long)s.total);
        return 1;
    }
    std::vector<float> w(arrays["weights"].begin(), arrays["weights"].end());
    std::vector<float> x(arrays["inputs"].begin(), arrays["inputs"].end());
    bt::ForwardScratch scratch(s);
    std::vector<float> h(static_cast<size_t>(M)), hn(static_cast<size_t>(M)), type(3),
        tgt(static_cast<size_t>(T)), sig(static_cast<size_t>(B));
    float value = 0;
    double worst = 0;
    const char* worst_name = "";
    auto cmp = [&](const char* name, const float* got, const std::vector<double>& want,
                   size_t offset, int n) {
        for (int k = 0; k < n; ++k) {
            const double d = std::fabs(double(got[k]) - want[offset + size_t(k)]);
            if (d > worst) {
                worst = d;
                worst_name = name;
            }
        }
    };
    for (int b = 0; b < N; ++b) {
        std::fill(h.begin(), h.end(), 0.0f);
        for (int t = 0; t < D; ++t) {
            const size_t bt_ = size_t(b) * size_t(D) + size_t(t);
            bt::forward(s, &w[size_t(b) * s.total], &x[bt_ * size_t(I)], h.data(), hn.data(),
                        type.data(), tgt.data(), sig.data(), &value, scratch);
            h = hn;
            cmp("h", h.data(), arrays["h"], bt_ * size_t(M), M);
            cmp("type", type.data(), arrays["type"], bt_ * 3, 3);
            cmp("target", tgt.data(), arrays["target"], bt_ * size_t(T), T);
            cmp("signal", sig.data(), arrays["signal"], bt_ * size_t(B), B);
            cmp("value", &value, arrays["value"], bt_, 1);
        }
    }
    const bool ok = worst <= 1e-5;
    std::printf("T4: %d beans x %d ticks, %lu parameters each: max abs difference %.3g (%s) -> %s\n",
                N, D, (unsigned long)s.total, worst, worst_name, ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}
