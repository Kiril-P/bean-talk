// T6 Training (docs/IMPLEMENTATION.md section 22): one LibTorch PPO night on the prototype
// vectors (tests/vectors/ppo_night.txt from prototype/make_vectors.py). The trained
// weights must be within 1e-5 of PyTorch's. Adam starts from zero, as in the vectors.
// Run from the repo root (it reads data/default.ini for the PPO settings).
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "core/config.hpp"
#include "nn/net.hpp"
#include "nn/train.hpp"

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: test_train tests/vectors/ppo_night.txt\n");
        return 2;
    }
    std::ifstream in(argv[1]);
    if (!in) {
        std::fprintf(stderr, "cannot read %s\n", argv[1]);
        return 2;
    }
    std::map<std::string, std::vector<double>> a;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        std::string name;
        size_t n = 0;
        ss >> name >> n;
        std::vector<double> v(n);
        for (size_t i = 0; i < n; ++i) ss >> v[i];
        a[name] = v;
    }
    const std::vector<double>& d = a["dims"];
    const int I = int(d[0]), H = int(d[1]), M = int(d[2]), T = int(d[3]), B = int(d[4]),
              D = int(d[5]), N = int(d[6]);

    bt::RawConfig raw;
    raw.load_file("data/default.ini");
    bt::Config c = bt::resolve(raw);
    if (c.input_size != I || c.hidden_units != H || c.memory_units != M || c.id_bits != T ||
        c.message_bits != B || c.ticks_per_day != D) {
        std::fprintf(stderr, "vectors don't match data/default.ini: rerun make_vectors.py\n");
        return 1;
    }
    const bt::NetShape s = bt::NetShape::make(I, H, M, T, B);
    std::vector<float> weights(size_t(c.max_beans) * s.total, 0.0f);
    std::copy(a["weights_before"].begin(), a["weights_before"].end(), weights.begin());

    std::vector<float> x(a["inputs"].begin(), a["inputs"].end());
    std::vector<uint8_t> type(a["action_type"].begin(), a["action_type"].end());
    std::vector<uint8_t> tgt(a["target_bits"].begin(), a["target_bits"].end());
    std::vector<uint8_t> sig(a["signal_bits"].begin(), a["signal_bits"].end());
    std::vector<double> r(a["rewards"].begin(), a["rewards"].end());
    std::vector<int> len(size_t(c.max_beans), 0);
    std::vector<int> fed;
    for (int b = 0; b < N; ++b) {
        len[size_t(b)] = D;
        fed.push_back(b);
    }
    bt::DayLogView logs;
    logs.D = D;
    logs.I = I;
    logs.T = T;
    logs.B = B;
    logs.x = x.data();
    logs.type = type.data();
    logs.tgt = tgt.data();
    logs.sig = sig.data();
    logs.r = r.data();
    logs.len = len.data();

    std::unique_ptr<bt::Trainer> trainer = bt::make_trainer(c, s);
    trainer->train(fed, weights, logs);

    const std::vector<double>& want = a["weights_after"];
    const std::vector<double>& before = a["weights_before"];
    double worst = 0, moved = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        worst = std::max(worst, std::fabs(double(weights[i]) - want[i]));
        moved = std::max(moved, std::fabs(want[i] - before[i]));
    }
    const bool ok = worst <= 1e-5;
    std::printf("T6: %s, %d beans x %d ticks, %d epochs: PyTorch moved weights up to %.3g; "
                "max abs difference %.3g -> %s\n",
                trainer->name().c_str(), N, D, c.ppo_epochs, moved, worst, ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}
