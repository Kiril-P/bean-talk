// Night-training benchmark (not a test): seconds to train N fed beans for one night with
// the start-world network and day, for a given chunk size. Used to choose between the
// ways of meeting T5 (docs/IMPLEMENTATION.md section 18) and for the HPC profiling.
//   bench_train <beans> <chunk>        (run from the repo root, OMP_NUM_THREADS=1)
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "core/config.hpp"
#include "core/rng.hpp"
#include "nn/net.hpp"
#include "nn/train.hpp"

int main(int argc, char** argv) {
    const int beans = argc > 1 ? std::atoi(argv[1]) : 64;
    const int chunk = argc > 2 ? std::atoi(argv[2]) : 32;
    bt::RawConfig raw;
    raw.load_file("data/default.ini");
    raw.set("ppo.train_chunk=" + std::to_string(chunk));
    const bt::Config c = bt::resolve(raw);
    if (beans > c.max_beans) {
        std::fprintf(stderr, "at most %d beans\n", c.max_beans);
        return 2;
    }
    const bt::NetShape s =
        bt::NetShape::make(c.input_size, c.hidden_units, c.memory_units, c.id_bits, c.message_bits);
    const int D = c.ticks_per_day, nb = c.max_beans;
    const bt::Rng rng(3);
    std::vector<float> w(size_t(nb) * s.total), x(size_t(nb) * size_t(D) * size_t(c.input_size));
    std::vector<uint8_t> type(size_t(nb) * size_t(D)), tgt(size_t(nb) * size_t(D) * size_t(c.id_bits)),
        sig(size_t(nb) * size_t(D) * size_t(c.message_bits));
    std::vector<double> r(size_t(nb) * size_t(D));
    std::vector<int> len(size_t(nb), 0), fed;
    for (int b = 0; b < beans; ++b) {
        bt::init_weights(s, &w[size_t(b) * s.total], b, rng);
        len[size_t(b)] = D;
        fed.push_back(b);
        for (size_t e = size_t(b) * size_t(D) * size_t(c.input_size);
             e < size_t(b + 1) * size_t(D) * size_t(c.input_size); ++e)
            x[e] = float(rng.uniform(uint32_t(b), 0, 100, uint32_t(e)) * 2 - 1);
        for (int t = 0; t < D; ++t) {
            type[size_t(b) * size_t(D) + size_t(t)] = uint8_t(t % 3);
            r[size_t(b) * size_t(D) + size_t(t)] = 0.25 * (t % 3);
        }
    }
    bt::DayLogView L;
    L.D = D;
    L.I = c.input_size;
    L.T = c.id_bits;
    L.B = c.message_bits;
    L.x = x.data();
    L.type = type.data();
    L.tgt = tgt.data();
    L.sig = sig.data();
    L.r = r.data();
    L.len = len.data();
    std::unique_ptr<bt::Trainer> t = bt::make_trainer(c, s);
    const auto t0 = std::chrono::steady_clock::now();
    t->train(fed, w, L);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const char* cap = std::getenv("ATEN_CPU_CAPABILITY");
    std::printf("beans %d chunk %d capability %s: %.3f s, %.1f ms per bean\n", beans, chunk,
                cap ? cap : "(auto)", sec, 1000.0 * sec / beans);
    return 0;
}
