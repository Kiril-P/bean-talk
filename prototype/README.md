# PyTorch prototype

A single-process Python/PyTorch implementation of the bean network and nightly PPO, following `docs/IMPLEMENTATION.md` sections 9 to 18 exactly (input layout, network, sampling, rewards, PPO).

It has two jobs:

1. **Check that learning works** on the small world before the C++ exists (milestone M0): fruit per bean should rise over days, compared with an untrained population.
2. **Be the numerical reference** for the C++: `make_vectors.py` writes weights, inputs, expected outputs and one PPO night's expected weights to `tests/vectors/`, used by tests T4 and T6.

## What is here

- `bean_net.py`: the network (section 11, the pinned flat parameter order) and one PPO night (section 18) for many beans at once, as stacked `[beans, out, in]` tensors with `bmm`: old values recomputed, GAE with V = 0 after the last tick, per-bean advantage normalisation, per-bean losses, per-bean gradient clipping and our own per-bean Adam (`m̂ / (√v̂ + ε)`, bias correction from each bean's own step count). The C++ LibTorch trainer must copy this.
- `make_vectors.py`: writes `tests/vectors/forward.txt` (T4) and `tests/vectors/ppo_night.txt` (T6) for the start-world shapes read from `data/default.ini`.

```sh
python -m venv .venv && .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
.venv/bin/python prototype/make_vectors.py   # from the repo root
```

**Not here yet:** the world loop for the M0 learning check (fruit per bean rising over days). See the note on day 0 in the C++ results before building it: an untrained colony delivers almost no fruit on day 0, and only fed beans train.

It does **not** have to match a C++ run tick for tick (its RNG and world loop may be simpler). It must not change any rule: if the prototype needs a rule change to learn, raise it with the team (docs/WHAT_CAN_CHANGE.md).
