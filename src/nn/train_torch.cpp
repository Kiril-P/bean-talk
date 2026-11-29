// Night training with LibTorch: PPO per bean (docs/IMPLEMENTATION.md section 18).
// A line-for-line port of prototype/bean_net.py, which is the reference (test T6).
//
// - LibTorch runs with 1 internal thread; our OpenMP threads and MPI ranks give the
//   parallelism.
// - Fed beans (sorted by index) are cut into chunks of ppo.train_chunk. A chunk stacks its
//   beans' weights as [chunk, out, in] (batched products); the last chunk is padded with masked
//   dummy beans whose loss is zero.
// - Each bean's loss is reduced over its own ticks only; the chunk backward runs on the
//   sum, so a bean's gradient depends only on its own loss (test T5).
// - Gradient clipping and Adam are ours, per bean, with per-bean step counts.
#include <torch/torch.h>

#include <cmath>
#include <cstdlib>
#include <stdexcept>

#include "nn/train.hpp"

namespace bt {

namespace {

using torch::Tensor;
namespace F = torch::nn::functional;

struct Params {
    Tensor W_enc, b_enc, W_ih, W_hh, b_ih, b_hh, W_type, b_type, W_tgt, b_tgt, W_sig, b_sig,
        W_val, b_val;
};

// Views of flat [C, P] in the pinned flat order: matrices [C, rows, cols], biases [C, rows].
Params unflatten(const NetShape& s, const Tensor& flat) {
    const int64_t C = flat.size(0);
    auto mat = [&](size_t off, int rows, int cols) {
        return flat.narrow(1, int64_t(off), int64_t(rows) * cols).reshape({C, rows, cols});
    };
    auto vec = [&](size_t off, int rows) { return flat.narrow(1, int64_t(off), rows); };
    const int A = ACTION_TYPES;
    Params p;
    p.W_enc = mat(s.W_enc, s.H, s.I);
    p.b_enc = vec(s.b_enc, s.H);
    p.W_ih = mat(s.W_ih, 3 * s.M, s.H);
    p.W_hh = mat(s.W_hh, 3 * s.M, s.M);
    p.b_ih = vec(s.b_ih, 3 * s.M);
    p.b_hh = vec(s.b_hh, 3 * s.M);
    p.W_type = mat(s.W_type, A, s.M);
    p.b_type = vec(s.b_type, A);
    p.W_tgt = mat(s.W_tgt, s.T, s.M);
    p.b_tgt = vec(s.b_tgt, s.T);
    p.W_sig = mat(s.W_sig, s.B, s.M);
    p.b_sig = vec(s.b_sig, s.B);
    p.W_val = mat(s.W_val, 1, s.M);
    p.b_val = vec(s.b_val, 1);
    return p;
}

// y = W x + b per bean, as a broadcast multiply and a sum over the input dimension rather
// than bmm: bmm picks its kernel by batch size, so a bean's result would depend on how many
// beans share its chunk (test T5). Same maths as the prototype's bmm, within float rounding.
Tensor affine(const Tensor& W, const Tensor& b, const Tensor& x) {
    return (W * x.unsqueeze(1)).sum(2) + b;
}

struct DayOut {
    Tensor type_logits, tgt_logits, sig_logits, value;  // [C, D, ...]
};

// Rerun a whole day from zero memory (backpropagation through time when grads are on).
DayOut run_day(const NetShape& s, const Tensor& flat, const Tensor& x) {
    const Params p = unflatten(s, flat);
    const int64_t C = x.size(0), D = x.size(1), M = s.M;
    Tensor h = torch::zeros({C, M}, flat.options().requires_grad(false));
    std::vector<Tensor> a, b, c, v;
    for (int64_t t = 0; t < D; ++t) {
        const Tensor xt = x.select(1, t);
        const Tensor e = torch::tanh(affine(p.W_enc, p.b_enc, xt));
        const Tensor gi = affine(p.W_ih, p.b_ih, e);
        const Tensor gh = affine(p.W_hh, p.b_hh, h);
        const Tensor r = torch::sigmoid(gi.narrow(1, 0, M) + gh.narrow(1, 0, M));
        const Tensor z = torch::sigmoid(gi.narrow(1, M, M) + gh.narrow(1, M, M));
        const Tensor n = torch::tanh(gi.narrow(1, 2 * M, M) + r * gh.narrow(1, 2 * M, M));
        h = (1 - z) * n + z * h;
        a.push_back(affine(p.W_type, p.b_type, h));
        b.push_back(affine(p.W_tgt, p.b_tgt, h));
        c.push_back(affine(p.W_sig, p.b_sig, h));
        v.push_back(affine(p.W_val, p.b_val, h).squeeze(1));
    }
    return DayOut{torch::stack(a, 1), torch::stack(b, 1), torch::stack(c, 1), torch::stack(v, 1)};
}

Tensor bernoulli_logp(const Tensor& logits, const Tensor& bits) {
    return -(F::softplus(-logits) * bits + F::softplus(logits) * (1 - bits));
}

Tensor bernoulli_entropy(const Tensor& logits) {
    return F::softplus(logits) - torch::sigmoid(logits) * logits;
}

// Section 18: log-probability of what the bean did, and the entropy, per tick.
void logp_entropy(const DayOut& o, const Tensor& act_type, const Tensor& tgt_bits,
                  const Tensor& sig_bits, bool beans_talk, Tensor& lp, Tensor& ent) {
    const Tensor logp_type = torch::log_softmax(o.type_logits, -1);
    lp = logp_type.gather(-1, act_type.unsqueeze(-1)).squeeze(-1);
    const Tensor go_to = (act_type == GO_TO).to(lp.dtype());
    lp = lp + go_to * bernoulli_logp(o.tgt_logits, tgt_bits).sum(-1);
    ent = -(logp_type.exp() * logp_type).sum(-1) + bernoulli_entropy(o.tgt_logits).sum(-1);
    if (beans_talk) {
        lp = lp + bernoulli_logp(o.sig_logits, sig_bits).sum(-1);
        ent = ent + bernoulli_entropy(o.sig_logits).sum(-1);
    }
}

class TorchTrainer : public Trainer {
public:
    TorchTrainer(const Config& c, const NetShape& s)
        : c_(c),
          s_(s),
          m_(size_t(c.max_beans) * s.total, 0.0f),
          v_(size_t(c.max_beans) * s.total, 0.0f),
          steps_(size_t(c.max_beans), 0),
          hist_n_(size_t(c.max_beans), 0) {
        torch::set_num_threads(1);
        if (c.train_chunk < 1) throw std::runtime_error("ppo.train_chunk must be >= 1");
        if (c.history_days > 1) {
            const size_t days = size_t(c.max_beans) * size_t(c.history_days) * size_t(c.ticks_per_day);
            hist_x_.assign(days * size_t(s.I), 0.0f);
            hist_type_.assign(days, 0);
            hist_tgt_.assign(days * size_t(s.T), 0);
            hist_sig_.assign(days * size_t(s.B), 0);
            hist_r_.assign(days, 0.0);
        }
    }

    std::string name() const override {
        const char* cap = std::getenv("ATEN_CPU_CAPABILITY");
        return std::string("LibTorch ") + TORCH_VERSION + " (ATen CPU capability " +
               (cap ? cap : "auto") + ", 1 thread)";
    }
    bool trains() const override { return true; }

    void reset_optimizer(int bean) override {
        const size_t o = size_t(bean) * s_.total;
        std::fill(m_.begin() + long(o), m_.begin() + long(o + s_.total), 0.0f);
        std::fill(v_.begin() + long(o), v_.begin() + long(o + s_.total), 0.0f);
        steps_[size_t(bean)] = 0;
        hist_n_[size_t(bean)] = 0;
    }

    void train(const std::vector<int>& fed, std::vector<float>& weights,
               const DayLogView& logs) override {
        for (int b : fed)
            if (logs.len[size_t(b)] != logs.D)
                throw std::runtime_error("internal: a fed bean's day log is not a whole day");
        const size_t chunk = size_t(c_.train_chunk);
        if (c_.history_days > 1) {
            for (int b : fed) push_day(b, logs);
            for (size_t start = 0; start < fed.size(); start += chunk) {
                const size_t n = std::min(chunk, fed.size() - start);
                train_chunk_history(
                    std::vector<int>(fed.begin() + long(start), fed.begin() + long(start + n)),
                    weights);
            }
            return;
        }
        for (size_t start = 0; start < fed.size(); start += chunk) {
            const size_t n = std::min(chunk, fed.size() - start);
            train_chunk(std::vector<int>(fed.begin() + long(start), fed.begin() + long(start + n)),
                        weights, logs);
        }
    }

    void imitate(const std::vector<int>& beans, std::vector<float>& weights,
                 const std::vector<DayLogView>& days) override {
        if (days.empty() || c_.instinct_steps < 1) return;
        for (const DayLogView& L : days)
            for (int b : beans)
                if (L.len[size_t(b)] != L.D)
                    throw std::runtime_error("internal: a practice log is not a whole day");
        const size_t chunk = size_t(c_.train_chunk);
        for (size_t start = 0; start < beans.size(); start += chunk) {
            const size_t n = std::min(chunk, beans.size() - start);
            imitate_chunk(
                std::vector<int>(beans.begin() + long(start), beans.begin() + long(start + n)),
                weights, days);
        }
    }

private:
    void train_chunk(const std::vector<int>& beans, std::vector<float>& weights,
                     const DayLogView& L) {
        torch::NoGradGuard outer_no_grad;  // grads are switched on only where needed
        const int64_t C = c_.train_chunk, n = int64_t(beans.size()), D = L.D, P = int64_t(s_.total);
        const auto f32 = torch::TensorOptions().dtype(torch::kFloat32);

        // Stack the chunk; padded dummy slots copy the first bean's weights, zero logs.
        Tensor flat = torch::empty({C, P}, f32), m = torch::zeros({C, P}, f32),
               v = torch::zeros({C, P}, f32);
        Tensor x = torch::zeros({C, D, L.I}, f32), tgt = torch::zeros({C, D, L.T}, f32),
               sig = torch::zeros({C, D, L.B}, f32), rew = torch::zeros({C, D}, f32);
        Tensor act = torch::zeros({C, D}, torch::TensorOptions().dtype(torch::kInt64));
        Tensor mask = torch::zeros({C}, f32), steps = torch::zeros({C, 1}, torch::kFloat64);
        float* pf = flat.data_ptr<float>();
        float* pm = m.data_ptr<float>();
        float* pv = v.data_ptr<float>();
        float* px = x.data_ptr<float>();
        float* pt = tgt.data_ptr<float>();
        float* ps = sig.data_ptr<float>();
        float* pr = rew.data_ptr<float>();
        int64_t* pa = act.data_ptr<int64_t>();
        for (int64_t k = 0; k < C; ++k) {
            const int b = beans[size_t(k < n ? k : 0)];
            const size_t wo = size_t(b) * s_.total;
            std::copy(&weights[wo], &weights[wo] + s_.total, pf + k * P);
            if (k >= n) continue;  // a dummy: zero Adam state, zero log, mask 0
            std::copy(&m_[wo], &m_[wo] + s_.total, pm + k * P);
            std::copy(&v_[wo], &v_[wo] + s_.total, pv + k * P);
            mask.data_ptr<float>()[k] = 1.0f;
            steps.data_ptr<double>()[k] = double(steps_[size_t(b)]);
            for (int64_t t = 0; t < D; ++t) {
                const size_t e = size_t(b) * size_t(D) + size_t(t);
                std::copy(L.x + e * size_t(L.I), L.x + (e + 1) * size_t(L.I), px + (k * D + t) * L.I);
                for (int j = 0; j < L.T; ++j) pt[(k * D + t) * L.T + j] = L.tgt[e * size_t(L.T) + size_t(j)];
                for (int j = 0; j < L.B; ++j) ps[(k * D + t) * L.B + j] = L.sig[e * size_t(L.B) + size_t(j)];
                pr[k * D + t] = float(L.r[e]);
                pa[k * D + t] = L.type[e];
            }
        }

        // Old values with the weights before training, grads off.
        Tensor logp_old, ent_unused, adv, returns;
        {
            const DayOut o = run_day(s_, flat, x);
            logp_entropy(o, act, tgt, sig, c_.beans_talk, logp_old, ent_unused);
            gae(rew, o.value, adv, returns);
        }

        for (int epoch = 0; epoch < c_.ppo_epochs; ++epoch) {
            Tensor w = flat.detach().clone();
            {
                torch::AutoGradMode grads_on(true);
                w.requires_grad_(true);
                const DayOut o = run_day(s_, w, x);
                Tensor lp, ent;
                logp_entropy(o, act, tgt, sig, c_.beans_talk, lp, ent);
                const Tensor ratio = torch::exp(lp - logp_old);
                const Tensor l_clip =
                    -torch::min(ratio * adv, ratio.clamp(1 - c_.ppo_clip, 1 + c_.ppo_clip) * adv)
                         .mean(1);
                const Tensor l_v = (o.value - returns).pow(2).mean(1);
                const Tensor l_h = -ent.mean(1);
                const Tensor loss = l_clip + c_.value_coef * l_v + c_.entropy_coef * l_h;
                (loss * mask).sum().backward();
            }
            clip_and_adam(w.grad().detach(), c_.learning_rate, flat, m, v, steps);
        }

        // Copy the real beans back into our own arrays.
        flat = flat.contiguous();
        pf = flat.data_ptr<float>();
        pm = m.data_ptr<float>();
        pv = v.data_ptr<float>();
        for (int64_t k = 0; k < n; ++k) {
            const int b = beans[size_t(k)];
            const size_t wo = size_t(b) * s_.total;
            std::copy(pf + k * P, pf + (k + 1) * P, &weights[wo]);
            std::copy(pm + k * P, pm + (k + 1) * P, &m_[wo]);
            std::copy(pv + k * P, pv + (k + 1) * P, &v_[wo]);
            steps_[size_t(b)] += c_.ppo_epochs;
        }
    }

    // Clip each bean's gradient to global norm max_grad_norm, its own parameters only, then
    // our Adam, per bean: m-hat / (sqrt(v-hat) + eps), bias correction from each bean's own
    // step count.
    void clip_and_adam(Tensor grad, double lr, Tensor& flat, Tensor& m, Tensor& v,
                       Tensor& steps) const {
        const Tensor norm = grad.norm(2, {1}, true);
        grad = grad * (c_.max_grad_norm / (norm + 1e-6)).clamp_max(1.0);
        steps = steps + 1;
        m.mul_(c_.adam_beta1).add_((1 - c_.adam_beta1) * grad);
        v.mul_(c_.adam_beta2).add_((1 - c_.adam_beta2) * grad * grad);
        const Tensor bc1 = (1 - torch::pow(c_.adam_beta1, steps)).to(torch::kFloat32);
        const Tensor bc2 = (1 - torch::pow(c_.adam_beta2, steps)).to(torch::kFloat32);
        const Tensor m_hat = m / bc1, v_hat = v / bc2;
        flat = flat - lr * m_hat / (v_hat.sqrt() + c_.adam_eps);
    }

    // Behaviour cloning for one chunk (section 11.1). Same chunking, masking, per-bean loss,
    // clipping and Adam as PPO, so a bean's result does not depend on its chunk either.
    // Loss per bean = -mean over the day's ticks of log pi(type) + [go to] x log p(target
    // bits). The signal bits are left out: the instinct teaches nothing about talking.
    // With instinct.train_value, + ppo.value_coef x mean (V_t - G_t)^2, where G_t is the
    // practice day's discounted return from tick t (gamma = ppo.discount, nothing after the
    // last tick): the critic starts out predicting what a forager earns.
    void imitate_chunk(const std::vector<int>& beans, std::vector<float>& weights,
                       const std::vector<DayLogView>& days) {
        torch::NoGradGuard outer_no_grad;
        const int64_t C = c_.train_chunk, n = int64_t(beans.size()), K = int64_t(days.size());
        const int64_t D = days[0].D, I = days[0].I, T = days[0].T, P = int64_t(s_.total);
        const auto f32 = torch::TensorOptions().dtype(torch::kFloat32);
        Tensor flat = torch::empty({C, P}, f32), m = torch::zeros({C, P}, f32),
               v = torch::zeros({C, P}, f32), mask = torch::zeros({C}, f32),
               steps = torch::zeros({C, 1}, torch::kFloat64);
        float* pf = flat.data_ptr<float>();
        for (int64_t k = 0; k < C; ++k) {
            const size_t wo = size_t(beans[size_t(k < n ? k : 0)]) * s_.total;
            std::copy(&weights[wo], &weights[wo] + s_.total, pf + k * P);
            if (k < n) mask.data_ptr<float>()[k] = 1.0f;
        }
        std::vector<Tensor> xs, acts, tgts, rets;
        for (int64_t d = 0; d < K; ++d) {
            const DayLogView& L = days[size_t(d)];
            Tensor x = torch::zeros({C, D, I}, f32), tgt = torch::zeros({C, D, T}, f32);
            Tensor act = torch::zeros({C, D}, torch::TensorOptions().dtype(torch::kInt64));
            Tensor ret = torch::zeros({C, D}, f32);
            float* px = x.data_ptr<float>();
            float* pt = tgt.data_ptr<float>();
            float* pg = ret.data_ptr<float>();
            int64_t* pa = act.data_ptr<int64_t>();
            for (int64_t k = 0; k < n; ++k) {
                const int b = beans[size_t(k)];
                for (int64_t t = 0; t < D; ++t) {
                    const size_t e = size_t(b) * size_t(D) + size_t(t);
                    std::copy(L.x + e * size_t(I), L.x + (e + 1) * size_t(I), px + (k * D + t) * I);
                    for (int64_t j = 0; j < T; ++j) pt[(k * D + t) * T + j] = L.tgt[e * size_t(T) + size_t(j)];
                    pa[k * D + t] = L.type[e];
                }
                if (c_.instinct_train_value) {  // discounted returns, in double, last tick first
                    double g = 0.0;
                    for (int64_t t = D - 1; t >= 0; --t) {
                        g = L.r[size_t(b) * size_t(D) + size_t(t)] + c_.discount * g;
                        pg[k * D + t] = float(g);
                    }
                }
            }
            xs.push_back(x);
            acts.push_back(act);
            tgts.push_back(tgt);
            rets.push_back(ret);
        }
        const Tensor no_sig = torch::zeros({C, D, int64_t(s_.B)}, f32);
        for (int step = 0; step < c_.instinct_steps; ++step) {
            const size_t d = size_t(step % K);
            Tensor w = flat.detach().clone();
            {
                torch::AutoGradMode grads_on(true);
                w.requires_grad_(true);
                const DayOut o = run_day(s_, w, xs[d]);
                Tensor lp, ent;
                logp_entropy(o, acts[d], tgts[d], no_sig, /*beans_talk=*/false, lp, ent);
                Tensor loss = -lp.mean(1);
                if (c_.instinct_train_value)
                    loss = loss + c_.value_coef * (o.value - rets[d]).pow(2).mean(1);
                (loss * mask).sum().backward();
            }
            clip_and_adam(w.grad().detach(), c_.instinct_learning_rate, flat, m, v, steps);
        }
        flat = flat.contiguous();
        pf = flat.data_ptr<float>();
        for (int64_t k = 0; k < n; ++k) {
            const size_t wo = size_t(beans[size_t(k)]) * s_.total;
            std::copy(pf + k * P, pf + (k + 1) * P, &weights[wo]);
        }
    }

    // GAE with V = 0 after the last tick; advantages normalised over each bean's day.
    void gae(const Tensor& rewards, const Tensor& values, Tensor& adv, Tensor& returns) const {
        gae_raw(rewards, values, adv, returns);
        const Tensor mean = adv.mean(1, true);
        const Tensor std = adv.std(1, /*unbiased=*/false, /*keepdim=*/true);
        adv = (adv - mean) / (std + 1e-8);
    }

    // GAE per row (one row = one day, its own episode), not normalised.
    void gae_raw(const Tensor& rewards, const Tensor& values, Tensor& adv, Tensor& returns) const {
        const int64_t C = rewards.size(0), D = rewards.size(1);
        adv = torch::zeros_like(rewards);
        Tensor last = torch::zeros({C}, rewards.options());
        for (int64_t t = D - 1; t >= 0; --t) {
            const Tensor v_next =
                t + 1 < D ? values.select(1, t + 1) : torch::zeros({C}, rewards.options());
            const Tensor delta = rewards.select(1, t) + c_.discount * v_next - values.select(1, t);
            last = delta + c_.discount * c_.gae_lambda * last;
            adv.select(1, t).copy_(last);
        }
        returns = adv + values;
    }

    // ---- ppo.history_days > 1 (section 18, "Earlier days") ----

    // Append bean b's day log (today) to its history: slots 0 .. n-1, oldest first. When
    // the history is full, the oldest day is dropped.
    void push_day(int b, const DayLogView& L) {
        const size_t H = size_t(c_.history_days), D = size_t(L.D), I = size_t(L.I),
                     T = size_t(L.T), B = size_t(L.B);
        int& n = hist_n_[size_t(b)];
        const size_t base = size_t(b) * H;  // day slot index of the bean's slot 0
        if (size_t(n) == H) {
            std::copy(&hist_x_[(base + 1) * D * I], &hist_x_[(base + H) * D * I], &hist_x_[base * D * I]);
            std::copy(&hist_type_[(base + 1) * D], &hist_type_[(base + H) * D], &hist_type_[base * D]);
            std::copy(&hist_tgt_[(base + 1) * D * T], &hist_tgt_[(base + H) * D * T], &hist_tgt_[base * D * T]);
            if (B > 0)
                std::copy(&hist_sig_[(base + 1) * D * B], &hist_sig_[(base + H) * D * B], &hist_sig_[base * D * B]);
            std::copy(&hist_r_[(base + 1) * D], &hist_r_[(base + H) * D], &hist_r_[base * D]);
            --n;
        }
        const size_t slot = base + size_t(n), e = size_t(b) * D;
        std::copy(L.x + e * I, L.x + (e + D) * I, &hist_x_[slot * D * I]);
        std::copy(L.type + e, L.type + e + D, &hist_type_[slot * D]);
        std::copy(L.tgt + e * T, L.tgt + (e + D) * T, &hist_tgt_[slot * D * T]);
        if (B > 0) std::copy(L.sig + e * B, L.sig + (e + D) * B, &hist_sig_[slot * D * B]);
        std::copy(L.r + e, L.r + e + D, &hist_r_[slot * D]);
        ++n;
    }

    // PPO on each bean's last n <= history_days days (section 18). Each day is its own
    // episode (memory from zero, V = 0 after its last tick) and is one row of the batch:
    // row k * H + d is bean k's day d, and the bean's weights are repeated over its H rows,
    // so the backward pass adds up the bean's gradient over its own days only. Advantage
    // normalisation and every mean are over the bean's own logged ticks (n x D); empty day
    // slots are masked out. Same clipping and Adam as section 18.
    void train_chunk_history(const std::vector<int>& beans, std::vector<float>& weights) {
        torch::NoGradGuard outer_no_grad;
        const int64_t C = c_.train_chunk, n = int64_t(beans.size()), H = c_.history_days,
                      D = c_.ticks_per_day, I = s_.I, T = s_.T, B = s_.B, P = int64_t(s_.total);
        const auto f32 = torch::TensorOptions().dtype(torch::kFloat32);

        Tensor flat = torch::empty({C, P}, f32), m = torch::zeros({C, P}, f32),
               v = torch::zeros({C, P}, f32);
        Tensor x = torch::zeros({C * H, D, I}, f32), tgt = torch::zeros({C * H, D, T}, f32),
               sig = torch::zeros({C * H, D, B}, f32), rew = torch::zeros({C * H, D}, f32);
        Tensor act = torch::zeros({C * H, D}, torch::TensorOptions().dtype(torch::kInt64));
        Tensor mask = torch::zeros({C}, f32), valid = torch::zeros({C, H}, f32),
               steps = torch::zeros({C, 1}, torch::kFloat64);
        float* pf = flat.data_ptr<float>();
        float* pm = m.data_ptr<float>();
        float* pv = v.data_ptr<float>();
        float* px = x.data_ptr<float>();
        float* pt = tgt.data_ptr<float>();
        float* ps = sig.data_ptr<float>();
        float* pr = rew.data_ptr<float>();
        int64_t* pa = act.data_ptr<int64_t>();
        for (int64_t k = 0; k < C; ++k) {
            const int b = beans[size_t(k < n ? k : 0)];
            const size_t wo = size_t(b) * s_.total;
            std::copy(&weights[wo], &weights[wo] + s_.total, pf + k * P);
            if (k >= n) continue;  // a dummy: zero Adam state, zero logs, mask 0
            std::copy(&m_[wo], &m_[wo] + s_.total, pm + k * P);
            std::copy(&v_[wo], &v_[wo] + s_.total, pv + k * P);
            mask.data_ptr<float>()[k] = 1.0f;
            steps.data_ptr<double>()[k] = double(steps_[size_t(b)]);
            for (int64_t d = 0; d < hist_n_[size_t(b)]; ++d) {
                valid.data_ptr<float>()[k * H + d] = 1.0f;
                const size_t slot = size_t(b) * size_t(H) + size_t(d);
                const int64_t row = k * H + d;
                std::copy(&hist_x_[slot * size_t(D * I)], &hist_x_[(slot + 1) * size_t(D * I)],
                          px + row * D * I);
                for (int64_t t = 0; t < D; ++t) {
                    const size_t e = slot * size_t(D) + size_t(t);
                    for (int64_t j = 0; j < T; ++j) pt[(row * D + t) * T + j] = hist_tgt_[e * size_t(T) + size_t(j)];
                    for (int64_t j = 0; j < B; ++j) ps[(row * D + t) * B + j] = hist_sig_[e * size_t(B) + size_t(j)];
                    pr[row * D + t] = float(hist_r_[e]);
                    pa[row * D + t] = hist_type_[e];
                }
            }
        }
        // Per-tick mask [C, H * D] and each bean's tick count (at least 1, for the dummies).
        const Tensor tick_valid = valid.unsqueeze(2).expand({C, H, D}).reshape({C, H * D});
        const Tensor count = tick_valid.sum(1).clamp_min(1.0);
        auto rows = [&](const Tensor& w) { return w.unsqueeze(1).expand({C, H, P}).reshape({C * H, P}); };
        auto bean_mean = [&](const Tensor& per_tick) {  // [C * H, D] -> [C]
            return (per_tick.reshape({C, H * D}) * tick_valid).sum(1) / count;
        };

        Tensor logp_old, ent_unused, adv, returns;
        {
            const DayOut o = run_day(s_, rows(flat), x);
            logp_entropy(o, act, tgt, sig, c_.beans_talk, logp_old, ent_unused);
            gae_raw(rew, o.value, adv, returns);
            // Normalise over the bean's own logged ticks, population std.
            Tensor a = adv.reshape({C, H * D});
            const Tensor mean = (a * tick_valid).sum(1, true) / count.unsqueeze(1);
            const Tensor var = ((a - mean).pow(2) * tick_valid).sum(1, true) / count.unsqueeze(1);
            a = (a - mean) / (var.sqrt() + 1e-8) * tick_valid;
            adv = a.reshape({C * H, D});
        }

        for (int epoch = 0; epoch < c_.ppo_epochs; ++epoch) {
            Tensor w = flat.detach().clone();
            {
                torch::AutoGradMode grads_on(true);
                w.requires_grad_(true);
                const DayOut o = run_day(s_, rows(w), x);
                Tensor lp, ent;
                logp_entropy(o, act, tgt, sig, c_.beans_talk, lp, ent);
                const Tensor ratio = torch::exp(lp - logp_old);
                const Tensor l_clip = -bean_mean(
                    torch::min(ratio * adv, ratio.clamp(1 - c_.ppo_clip, 1 + c_.ppo_clip) * adv));
                const Tensor l_v = bean_mean((o.value - returns).pow(2));
                const Tensor l_h = -bean_mean(ent);
                const Tensor loss = l_clip + c_.value_coef * l_v + c_.entropy_coef * l_h;
                (loss * mask).sum().backward();
            }
            clip_and_adam(w.grad().detach(), c_.learning_rate, flat, m, v, steps);
        }

        flat = flat.contiguous();
        pf = flat.data_ptr<float>();
        pm = m.data_ptr<float>();
        pv = v.data_ptr<float>();
        for (int64_t k = 0; k < n; ++k) {
            const int b = beans[size_t(k)];
            const size_t wo = size_t(b) * s_.total;
            std::copy(pf + k * P, pf + (k + 1) * P, &weights[wo]);
            std::copy(pm + k * P, pm + (k + 1) * P, &m_[wo]);
            std::copy(pv + k * P, pv + (k + 1) * P, &v_[wo]);
            steps_[size_t(b)] += c_.ppo_epochs;
        }
    }

    const Config c_;
    const NetShape s_;
    std::vector<float> m_, v_;
    std::vector<int64_t> steps_;
    // ppo.history_days > 1: each bean's last trained days, [max_beans][H][D][...].
    std::vector<int> hist_n_;
    std::vector<float> hist_x_;
    std::vector<uint8_t> hist_type_, hist_tgt_, hist_sig_;
    std::vector<double> hist_r_;
};

}  // namespace

// T5 needs a bean's result to be independent of its chunk. LibTorch's SIMD kernels for
// tanh, exp, sigmoid and friends treat the vector body and the leftover tail of a tensor
// differently, so the same bean gets different last bits in chunks of different sizes
// (measured with GCC 13 and AVX2, 29 Nov 2026). Its plain ("default") kernels don't. They
// cost ~20% against AVX2 chunks, where the fallback ppo.train_chunk = 1 costs ~4.7x.
// ATen reads ATEN_CPU_CAPABILITY when the library loads, before main(), so it can't be set
// from here: the trainer refuses to start without it. The Slurm scripts and ctest set it.
std::unique_ptr<Trainer> make_trainer(const Config& c, const NetShape& shape) {
    const char* cap = std::getenv("ATEN_CPU_CAPABILITY");
    if (!cap || std::string(cap) != "default")
        throw std::runtime_error(
            "set ATEN_CPU_CAPABILITY=default before starting (LibTorch's SIMD kernels make a "
            "bean's training depend on its chunk, which breaks test T5; see "
            "docs/IMPLEMENTATION.md section 18)");
    return std::unique_ptr<Trainer>(new TorchTrainer(c, shape));
}

}  // namespace bt
