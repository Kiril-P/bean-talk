// LibTorch probe for SciTech (milestone M0, slurm/01_libtorch_probe.sbatch).
// Answers, on a compute node:
//   1. Does LibTorch build and run here? Which version?
//   2. With torch::set_num_threads(1), is a batched GRU-style forward + backward
//      repeatable bit for bit?
//   3. The T5 question (docs/IMPLEMENTATION.md section 18): is a bean's gradient
//      bit-identical when it is computed alone, inside a chunk of 32, and as the last bean
//      of a padded chunk? If not, training must use ppo.train_chunk = 1.
// This program is a probe, not part of the simulation, so it may use LibTorch's RNG.
#include <torch/torch.h>

#include <cstdio>
#include <cstring>

namespace {

const int64_t IN = 138, H = 64, M = 64, TICKS = 26;

// A day of a GRU-like recurrent net for a batch of beans, one loss per bean summed.
torch::Tensor day_loss(const torch::Tensor& W_enc, const torch::Tensor& W_ih,
                       const torch::Tensor& W_hh, const torch::Tensor& x,
                       const torch::Tensor& mask) {
    const int64_t n = W_enc.size(0);
    torch::Tensor h = torch::zeros({n, M, 1});
    torch::Tensor loss = torch::zeros({n});
    for (int64_t t = 0; t < TICKS; ++t) {
        torch::Tensor e = torch::tanh(torch::bmm(W_enc, x.select(1, t).unsqueeze(2)));
        torch::Tensor gi = torch::bmm(W_ih, e), gh = torch::bmm(W_hh, h);
        torch::Tensor r = torch::sigmoid(gi.narrow(1, 0, M) + gh.narrow(1, 0, M));
        torch::Tensor z = torch::sigmoid(gi.narrow(1, M, M) + gh.narrow(1, M, M));
        torch::Tensor c = torch::tanh(gi.narrow(1, 2 * M, M) + r * gh.narrow(1, 2 * M, M));
        h = (1 - z) * c + z * h;
        loss = loss + h.pow(2).sum({1, 2}) / double(TICKS);
    }
    return (loss * mask).sum();
}

struct Grads {
    torch::Tensor enc, ih, hh;
};

Grads grads_for(const torch::Tensor& W_enc0, const torch::Tensor& W_ih0,
                const torch::Tensor& W_hh0, const torch::Tensor& x, const torch::Tensor& mask) {
    torch::Tensor W_enc = W_enc0.clone().requires_grad_(true);
    torch::Tensor W_ih = W_ih0.clone().requires_grad_(true);
    torch::Tensor W_hh = W_hh0.clone().requires_grad_(true);
    day_loss(W_enc, W_ih, W_hh, x, mask).backward();
    return Grads{W_enc.grad(), W_ih.grad(), W_hh.grad()};
}

bool bit_equal(const torch::Tensor& a, const torch::Tensor& b) {
    torch::Tensor ca = a.contiguous(), cb = b.contiguous();
    return ca.sizes() == cb.sizes() &&
           std::memcmp(ca.data_ptr<float>(), cb.data_ptr<float>(),
                       size_t(ca.numel()) * sizeof(float)) == 0;
}

bool same_bean(const Grads& a, int64_t ia, const Grads& b, int64_t ib) {
    return bit_equal(a.enc[ia], b.enc[ib]) && bit_equal(a.ih[ia], b.ih[ib]) &&
           bit_equal(a.hh[ia], b.hh[ib]);
}

}  // namespace

int main() {
    torch::set_num_threads(1);
    torch::manual_seed(1);
    std::printf("LibTorch %s, intra-op threads %d\n", TORCH_VERSION, torch::get_num_threads());

    const int64_t chunk = 32, last = 20;  // a padded last chunk holds 20 real beans
    torch::Tensor W_enc = torch::randn({chunk, H, IN}) * 0.1;
    torch::Tensor W_ih = torch::randn({chunk, 3 * M, H}) * 0.1;
    torch::Tensor W_hh = torch::randn({chunk, 3 * M, M}) * 0.1;
    torch::Tensor x = torch::randn({chunk, TICKS, IN});
    torch::Tensor full_mask = torch::ones({chunk});
    torch::Tensor pad_mask = torch::cat({torch::ones({last}), torch::zeros({chunk - last})});

    const Grads full = grads_for(W_enc, W_ih, W_hh, x, full_mask);
    const Grads again = grads_for(W_enc, W_ih, W_hh, x, full_mask);
    bool repeat = true;
    for (int64_t i = 0; i < chunk; ++i) repeat = repeat && same_bean(full, i, again, i);
    std::printf("repeatable (same chunk twice): %s\n", repeat ? "yes" : "NO");

    // Bean 5 alone vs in the chunk of 32; bean 19 as the last real bean of a padded chunk.
    const Grads alone5 = grads_for(W_enc.narrow(0, 5, 1), W_ih.narrow(0, 5, 1),
                                   W_hh.narrow(0, 5, 1), x.narrow(0, 5, 1), torch::ones({1}));
    const Grads alone19 = grads_for(W_enc.narrow(0, 19, 1), W_ih.narrow(0, 19, 1),
                                    W_hh.narrow(0, 19, 1), x.narrow(0, 19, 1), torch::ones({1}));
    const Grads padded = grads_for(W_enc, W_ih, W_hh, x, pad_mask);
    const bool t5_chunk = same_bean(alone5, 0, full, 5);
    const bool t5_pad = same_bean(alone19, 0, padded, 19);
    std::printf("T5 alone == in chunk of %lld: %s\n", (long long)chunk, t5_chunk ? "yes" : "NO");
    std::printf("T5 alone == in padded last chunk: %s\n", t5_pad ? "yes" : "NO");
    if (!(repeat && t5_chunk && t5_pad))
        std::printf("=> use ppo.train_chunk = 1 until this passes (IMPLEMENTATION.md 18)\n");
    std::printf("probe done\n");
    return repeat ? 0 : 1;
}
