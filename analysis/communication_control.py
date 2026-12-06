"""Local two-choice developmental control. Run with the repo's PyTorch reference available."""
import argparse
import csv
import json
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'prototype'))
from bean_net import Adam, init_flat, run_day, train_night
from make_vectors import shape_from_config

torch.set_num_threads(1)
SHAPE, _, default_ppo = shape_from_config([str(ROOT / 'data/default.ini')])
SEEDS = (11, 22, 33, 44)
ARMS = ('scratch', 'warmup')
DAYS, WARMUP, TICKS, EVAL_BLOCKS = 110, 55, 32, 64
N = len(SEEDS) * len(ARMS)


def observations(bit):
    # All other sensor coordinates are constant. Zero is left and one is right.
    x = torch.zeros((*bit.shape, SHAPE.I))
    x[:, :, 0] = 2 * bit - 1
    x[:, :, 1] = 1 - 2 * bit
    return x


def seed_draws(phase, day, dims):
    # Independent streams per training seed. The arms share random draws within each seed.
    arrays = [np.random.default_rng(np.random.SeedSequence([s, phase, day])).random(dims)
              for s in SEEDS]
    return torch.from_numpy(np.stack(arrays * len(ARMS))).float()


def sample_heads(w, x, uniforms):
    types, targets, signals, _ = run_day(SHAPE, w, x)
    action = (uniforms[:, :, :1] > types.softmax(-1).cumsum(-1)).sum(-1).clamp_max(2)
    target = (uniforms[:, :, 1:1 + SHAPE.T] < targets.sigmoid()).float()
    signal = (uniforms[:, :, 1 + SHAPE.T:] < signals.sigmoid()).float()
    return action, target, signal


@torch.no_grad()
def rollout(w, day):
    width = 1 + SHAPE.T + SHAPE.B
    draws = seed_draws(1, day, (TICKS, 1 + 2 * width))
    goal = (draws[:, :, 0] < 0.5).float()
    x_s = observations(goal)
    s = sample_heads(w[:N], x_s, draws[:, :, 1:1 + width])
    heard = s[2][:, :, 0].clone()
    if day < WARMUP:
        heard[len(SEEDS):] = goal[len(SEEDS):]  # scripted sender paired with learned listener
    x_r = observations(heard)
    r = sample_heads(w[N:], x_r, draws[:, :, 1 + width:])
    correct = ((r[0] == 0) == goal.bool()).float()
    sender_reward = correct.clone()
    if day < WARMUP:
        sender_reward[len(SEEDS):] = (s[2][len(SEEDS):, :, 0] == goal[len(SEEDS):]).float()
        # Scripted listener follows the sent bit. Both learners have one decision/reward per trial.
    logs = [torch.cat((x_s, x_r))] + [torch.cat(v) for v in zip(s, r)]
    return *logs, torch.cat((sender_reward, correct))


@torch.no_grad()
def evaluate(w, label):
    modes = ('intact', 'mute', 'shuffle')
    hits = {mode: torch.zeros(N) for mode in modes}
    for block in range(EVAL_BLOCKS):
        draws = seed_draws(2, block, (TICKS, 4))
        goal = (draws[:, :, 0] < 0.5).float()
        _, _, logits, _ = run_day(SHAPE, w[:N], observations(goal))
        bits = (draws[:, :, 1] < logits[:, :, 0].sigmoid()).float()
        shuffled = bits.gather(1, draws[:, :, 3].argsort(dim=1))
        for mode, delivered in zip(modes, (bits, torch.zeros_like(bits), shuffled)):
            logits, _, _, _ = run_day(SHAPE, w[N:], observations(delivered))
            guess = draws[:, :, 2] < logits.softmax(-1)[:, :, 0]
            hits[mode] += (guess == goal.bool()).sum(dim=1)
    rows = []
    for ai, arm in enumerate(ARMS):
        for si, seed in enumerate(SEEDS):
            for mode in modes:
                count = int(hits[mode][ai * len(SEEDS) + si])
                rows.append(dict(stage=label, arm=arm, seed=seed, channel=mode, correct=count,
                                 trials=TICKS * EVAL_BLOCKS, accuracy=count / (TICKS * EVAL_BLOCKS)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--learning-rate", type=float, default=default_ppo.learning_rate)
    parser.add_argument("--discount", type=float, default=default_ppo.discount)
    parser.add_argument("--epochs", type=int, default=default_ppo.epochs)
    args = parser.parse_args()
    cfg = replace(default_ppo, learning_rate=args.learning_rate, discount=args.discount,
                  epochs=args.epochs)
    args.output.mkdir(parents=True, exist_ok=False)
    first = [init_flat(SHAPE, 2, torch.Generator().manual_seed(s)) for s in SEEDS]
    senders, listeners = [torch.stack([p[i] for p in first] * len(ARMS)) for i in (0, 1)]
    w = torch.cat((senders, listeners))
    adam = Adam(2 * N, SHAPE.total)
    rows = evaluate(w, 'initial')
    for d in range(DAYS):
        log = rollout(w, d)
        w = train_night(SHAPE, w, adam, *log, cfg)
        if (d + 1) % 10 == 0:
            print(f'day {d+1}: mean receiver success {log[-1][N:].reshape(2, -1).mean(1).tolist()}', flush=True)
        if d + 1 == WARMUP:
            rows.extend(evaluate(w, 'at_switch'))
    rows.extend(evaluate(w, 'final'))
    with (args.output / 'accuracy.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    torch.save(w, args.output / 'final-weights.pt')
    meta = dict(git=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                torch=torch.__version__, seeds=SEEDS, shape=asdict(SHAPE), ppo=asdict(cfg),
                days=DAYS, warmup_days=WARMUP, ticks=TICKS, heldout_trials_per_pair=TICKS * EVAL_BLOCKS,
                arms=ARMS, weight_order='senders then receivers, within role arm then seed')
    (args.output / 'config.json').write_text(json.dumps(meta, indent=2) + '\n')


if __name__ == '__main__':
    main()
