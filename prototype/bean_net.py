"""The bean network and nightly PPO in PyTorch: the numerical reference for the C++.

Follows docs/IMPLEMENTATION.md exactly:
- section 11: tanh encoder -> GRU cell -> heads (type softmax, target bits, signal bits,
  value), with the pinned flat parameter order;
- section 18: per-bean PPO on one day log: old values recomputed with the weights before
  training, GAE with V = 0 after the last tick, per-bean advantage normalisation, clipped
  loss + value loss + entropy bonus, per-bean gradient clipping and our own Adam with
  per-bean step counts.

Many beans are handled at once as stacked tensors [beans, out, in] with bmm, the same
layout the C++ LibTorch trainer uses. Each bean's loss is reduced over its own ticks only
and the batch backward runs on the sum, so a bean's gradient depends only on its own loss.
"""

from dataclasses import dataclass

import torch

ACTION_TYPES = 3  # go home, stay, go to
GO_TO = 2


@dataclass(frozen=True)
class Shape:
    I: int  # inputs
    H: int  # encoder units
    M: int  # memory (GRU) units
    T: int  # target bits (id_bits)
    B: int  # signal bits (message bits)

    def layout(self):
        """(name, rows, cols) in the pinned flat order; cols = 0 for a bias vector."""
        I, H, M, T, B, A = self.I, self.H, self.M, self.T, self.B, ACTION_TYPES
        return [
            ("W_enc", H, I), ("b_enc", H, 0),
            ("W_ih", 3 * M, H), ("W_hh", 3 * M, M), ("b_ih", 3 * M, 0), ("b_hh", 3 * M, 0),
            ("W_type", A, M), ("b_type", A, 0),
            ("W_tgt", T, M), ("b_tgt", T, 0),
            ("W_sig", B, M), ("b_sig", B, 0),
            ("W_val", 1, M), ("b_val", 1, 0),
        ]

    @property
    def total(self):
        return sum(r * (c if c else 1) for _, r, c in self.layout())

    def fan_in(self, name):
        return self.I if name in ("W_enc", "b_enc") else self.M


def unflatten(shape, flat):
    """flat [N, P] -> dict of views: matrices [N, rows, cols], biases [N, rows]."""
    out, o = {}, 0
    for name, rows, cols in shape.layout():
        n = rows * (cols if cols else 1)
        part = flat[:, o:o + n]
        out[name] = part.reshape(-1, rows, cols) if cols else part
        o += n
    return out


def init_flat(shape, beans, generator):
    """PyTorch-style uniform init in [-1/sqrt(fan_in), 1/sqrt(fan_in)], float32.
    (The C++ draws the same distribution from Philox; the values differ, which is fine:
    the test vectors carry their own weights.)"""
    parts = []
    for name, rows, cols in shape.layout():
        n = rows * (cols if cols else 1)
        bound = 1.0 / shape.fan_in(name) ** 0.5
        parts.append((torch.rand(beans, n, generator=generator, dtype=torch.float64) * 2 - 1) * bound)
    return torch.cat(parts, dim=1).to(torch.float32)


def _affine(W, b, x):
    # W [N, out, in], b [N, out], x [N, in] -> [N, out]
    return torch.bmm(W, x.unsqueeze(2)).squeeze(2) + b


def step(p, x, h):
    """One tick for N beans. Returns h', type logits, target logits, signal logits, value."""
    M = h.shape[1]
    e = torch.tanh(_affine(p["W_enc"], p["b_enc"], x))
    gi = _affine(p["W_ih"], p["b_ih"], e)
    gh = _affine(p["W_hh"], p["b_hh"], h)
    r = torch.sigmoid(gi[:, :M] + gh[:, :M])
    z = torch.sigmoid(gi[:, M:2 * M] + gh[:, M:2 * M])
    n = torch.tanh(gi[:, 2 * M:] + r * gh[:, 2 * M:])
    h2 = (1 - z) * n + z * h
    type_logits = _affine(p["W_type"], p["b_type"], h2)
    tgt_logits = _affine(p["W_tgt"], p["b_tgt"], h2)
    sig_logits = _affine(p["W_sig"], p["b_sig"], h2)
    value = _affine(p["W_val"], p["b_val"], h2).squeeze(1)
    return h2, type_logits, tgt_logits, sig_logits, value


def run_day(shape, flat, x):
    """Rerun a whole day from zero memory. x [N, D, I]. Returns per-tick logits and values,
    each [N, D, ...]."""
    p = unflatten(shape, flat)
    N, D, _ = x.shape
    h = torch.zeros(N, shape.M, dtype=flat.dtype)
    outs = []
    for t in range(D):
        h, a, b, c, v = step(p, x[:, t], h)
        outs.append((a, b, c, v))
    return tuple(torch.stack([o[k] for o in outs], dim=1) for k in range(4))


def _bernoulli_logp(logits, bits):
    # log p(bit) with p = sigmoid(logit): bit * log s + (1 - bit) * log(1 - s)
    return -(torch.nn.functional.softplus(-logits) * bits + torch.nn.functional.softplus(logits) * (1 - bits))


def _bernoulli_entropy(logits):
    p = torch.sigmoid(logits)
    return torch.nn.functional.softplus(logits) - p * logits  # -(p log p + (1-p) log(1-p))


def logp_entropy(type_logits, tgt_logits, sig_logits, act_type, tgt_bits, sig_bits, beans_talk):
    """Section 18: log-probability of what the bean did, and the entropy, per tick."""
    logp_type = torch.log_softmax(type_logits, dim=-1)
    lp = logp_type.gather(-1, act_type.unsqueeze(-1)).squeeze(-1)
    go_to = (act_type == GO_TO).to(lp.dtype)
    lp = lp + go_to * _bernoulli_logp(tgt_logits, tgt_bits).sum(-1)
    ent = -(logp_type.exp() * logp_type).sum(-1) + _bernoulli_entropy(tgt_logits).sum(-1)
    if beans_talk:
        lp = lp + _bernoulli_logp(sig_logits, sig_bits).sum(-1)
        ent = ent + _bernoulli_entropy(sig_logits).sum(-1)
    return lp, ent


@dataclass
class PPOConfig:
    epochs: int = 4
    clip: float = 0.2
    learning_rate: float = 3e-4
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_eps: float = 1e-8
    discount: float = 0.99
    gae_lambda: float = 0.95
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    beans_talk: bool = True


class Adam:
    """Our own Adam, per bean: m, v [N, P] and a step count per bean (section 18)."""

    def __init__(self, beans, params):
        self.m = torch.zeros(beans, params)
        self.v = torch.zeros(beans, params)
        self.steps = torch.zeros(beans, dtype=torch.int64)

    def step(self, flat, grad, cfg):
        self.steps += 1
        t = self.steps.to(torch.float64).unsqueeze(1)
        self.m.mul_(cfg.adam_beta1).add_((1 - cfg.adam_beta1) * grad)
        self.v.mul_(cfg.adam_beta2).add_((1 - cfg.adam_beta2) * grad * grad)
        m_hat = self.m / (1 - cfg.adam_beta1 ** t).to(torch.float32)
        v_hat = self.v / (1 - cfg.adam_beta2 ** t).to(torch.float32)
        return flat - cfg.learning_rate * m_hat / (v_hat.sqrt() + cfg.adam_eps)


def gae(rewards, values, cfg):
    """rewards, values [N, D]. V after the last tick is 0 (the day is the episode)."""
    N, D = rewards.shape
    adv = torch.zeros_like(rewards)
    last = torch.zeros(N, dtype=rewards.dtype)
    for t in reversed(range(D)):
        v_next = values[:, t + 1] if t + 1 < D else torch.zeros(N, dtype=rewards.dtype)
        delta = rewards[:, t] + cfg.discount * v_next - values[:, t]
        last = delta + cfg.discount * cfg.gae_lambda * last
        adv[:, t] = last
    returns = adv + values
    mean = adv.mean(dim=1, keepdim=True)
    std = adv.std(dim=1, unbiased=False, keepdim=True)
    return (adv - mean) / (std + 1e-8), returns


def train_night(shape, flat, adam, x, act_type, tgt_bits, sig_bits, rewards, cfg):
    """One night of PPO for N beans, each on its own day log (all D ticks).
    flat [N, P] float32 is not modified; returns the trained weights."""
    with torch.no_grad():
        a, b, c, v_old = run_day(shape, flat, x)
        logp_old, _ = logp_entropy(a, b, c, act_type, tgt_bits, sig_bits, cfg.beans_talk)
        adv, returns = gae(rewards, v_old, cfg)
    for _ in range(cfg.epochs):
        w = flat.detach().clone().requires_grad_(True)
        a, b, c, v = run_day(shape, w, x)
        logp, ent = logp_entropy(a, b, c, act_type, tgt_bits, sig_bits, cfg.beans_talk)
        ratio = torch.exp(logp - logp_old)
        l_clip = -torch.min(ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv).mean(dim=1)
        l_v = ((v - returns) ** 2).mean(dim=1)
        l_h = -ent.mean(dim=1)
        loss = l_clip + cfg.value_coef * l_v + cfg.entropy_coef * l_h  # one loss per bean
        loss.sum().backward()
        grad = w.grad.detach()
        # Clip each bean's gradient to global norm max_grad_norm over its own parameters.
        norm = grad.norm(dim=1, keepdim=True)
        coef = (cfg.max_grad_norm / (norm + 1e-6)).clamp(max=1.0)
        grad = grad * coef
        flat = adam.step(flat.detach(), grad, cfg)
    return flat.detach()
