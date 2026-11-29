"""Write the reference vectors the C++ tests compare against (docs/IMPLEMENTATION.md 22):

- tests/vectors/forward.txt   (T4): weights, a day of inputs, and every tick's memory,
  type probabilities, target and signal probabilities and value from the PyTorch forward.
- tests/vectors/ppo_night.txt (T6): weights, a day log (inputs, action types, target and
  signal bits, rewards) and the weights after one PPO night. No Adam state is stored: the
  night starts from zero Adam state (m = v = 0, step count 0, as for a newborn), so a T6
  loader must start from zeros too.
Float32 values are written with 9 significant digits, which is exact.

The shapes are the start world's (I = 138, H = M = 64, id_bits 9, message bits 13,
26 ticks), read from the config through analysis/balance.py so they follow data/.

    python prototype/make_vectors.py            (from the repo root, in the .venv)
"""

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis"))
sys.path.insert(0, os.path.dirname(__file__))
import balance  # noqa: E402
from bean_net import ACTION_TYPES, Adam, PPOConfig, Shape, init_flat, run_day, train_night  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "tests", "vectors")


def shape_from_config(files):
    cfg = balance.read(files)
    d = balance.derive(cfg)
    vt = int(cfg.get("beans", "visible_trees"))
    vp = int(cfg.get("beans", "visible_predators"))
    hb = int(cfg.get("beans", "heard_beans"))
    id_bits, msg_bits = int(d["id_bits"]), int(d["msg_bits"])
    inputs = vt * (5 + id_bits) + vp * 5 + hb * (4 + id_bits + msg_bits) + 3
    shape = Shape(I=inputs, H=int(cfg.get("brain", "hidden_units")),
                  M=int(cfg.get("brain", "memory_units")), T=id_bits, B=msg_bits)
    ppo = PPOConfig(
        epochs=int(cfg.get("ppo", "epochs")), clip=float(cfg.get("ppo", "clip")),
        learning_rate=float(cfg.get("ppo", "learning_rate")),
        adam_beta1=float(cfg.get("ppo", "adam_beta1")), adam_beta2=float(cfg.get("ppo", "adam_beta2")),
        adam_eps=float(cfg.get("ppo", "adam_eps")), discount=float(cfg.get("ppo", "discount")),
        gae_lambda=float(cfg.get("ppo", "gae_lambda")), value_coef=float(cfg.get("ppo", "value_coef")),
        entropy_coef=float(cfg.get("ppo", "entropy_coef")),
        max_grad_norm=float(cfg.get("ppo", "max_grad_norm")),
        beans_talk=cfg.getboolean("comm", "beans_talk"))
    return shape, int(d["ticks"]), ppo


def fake_inputs(shape, beans, ticks, g):
    """Inputs with the right kinds of values: 0/1 flags and bits, and small offsets."""
    x = torch.rand(beans, ticks, shape.I, generator=g) * 2 - 1
    bits = torch.rand(beans, ticks, shape.I, generator=g) < 0.5
    use_bits = torch.rand(shape.I, generator=g) < 0.6
    return torch.where(use_bits, bits.to(torch.float32), x).to(torch.float32)


def write(f, name, t):
    flat = t.detach().reshape(-1).tolist()
    if t.dtype in (torch.int64, torch.int32, torch.uint8, torch.bool):
        f.write(f"{name} {len(flat)} " + " ".join(str(int(v)) for v in flat) + "\n")
    else:
        f.write(f"{name} {len(flat)} " + " ".join(f"{v:.9g}" for v in flat) + "\n")


def main():
    torch.manual_seed(0)
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(20261128)
    shape, ticks, ppo = shape_from_config(["data/default.ini"])
    os.makedirs(OUT, exist_ok=True)

    # ---- T4: forward pass, 2 beans, one whole day ----
    beans = 2
    flat = init_flat(shape, beans, g)
    x = fake_inputs(shape, beans, ticks, g)
    with torch.no_grad():
        from bean_net import step, unflatten
        p = unflatten(shape, flat)
        h = torch.zeros(beans, shape.M)
        hs, types, tgts, sigs, vals = [], [], [], [], []
        for t in range(ticks):
            h, a, b, c, v = step(p, x[:, t], h)
            hs.append(h)
            types.append(torch.softmax(a, -1))
            tgts.append(torch.sigmoid(b))
            sigs.append(torch.sigmoid(c))
            vals.append(v)
    with open(os.path.join(OUT, "forward.txt"), "w") as f:
        f.write("# T4 forward vectors from prototype/make_vectors.py. name count values...\n")
        write(f, "dims", torch.tensor([shape.I, shape.H, shape.M, shape.T, shape.B, ticks, beans]))
        write(f, "weights", flat)
        write(f, "inputs", x)
        write(f, "h", torch.stack(hs, 1))
        write(f, "type", torch.stack(types, 1))
        write(f, "target", torch.stack(tgts, 1))
        write(f, "signal", torch.stack(sigs, 1))
        write(f, "value", torch.stack(vals, 1))

    # ---- T6: one PPO night, 2 beans with sampled actions and rewards ----
    beans = 2
    flat = init_flat(shape, beans, g)
    x = fake_inputs(shape, beans, ticks, g)
    with torch.no_grad():
        a, b, c, _ = run_day(shape, flat, x)
        act_type = torch.multinomial(torch.softmax(a.reshape(-1, ACTION_TYPES), -1), 1,
                                     generator=g).reshape(beans, ticks)
        tgt_bits = (torch.rand(b.shape, generator=g) < torch.sigmoid(b)).to(torch.float32)
        sig_bits = (torch.rand(c.shape, generator=g) < torch.sigmoid(c)).to(torch.float32)
        rewards = (torch.randint(0, 3, (beans, ticks), generator=g).to(torch.float32) * 0.25)
    adam = Adam(beans, shape.total)
    trained = train_night(shape, flat, adam, x, act_type, tgt_bits, sig_bits, rewards, ppo)
    with open(os.path.join(OUT, "ppo_night.txt"), "w") as f:
        f.write("# T6 PPO night vectors from prototype/make_vectors.py. name count values... "
                "Adam state starts at zero (m = v = 0, step 0) and is not stored.\n")
        write(f, "dims", torch.tensor([shape.I, shape.H, shape.M, shape.T, shape.B, ticks, beans]))
        write(f, "weights_before", flat)
        write(f, "inputs", x)
        write(f, "action_type", act_type)
        write(f, "target_bits", tgt_bits)
        write(f, "signal_bits", sig_bits)
        write(f, "rewards", rewards)
        write(f, "weights_after", trained)
    moved = (trained - flat).abs().max().item()
    print(f"wrote {OUT}/forward.txt and ppo_night.txt; PPO moved weights by up to {moved:.3g}")


if __name__ == "__main__":
    main()
