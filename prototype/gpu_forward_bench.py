"""The additional-technology test: the daytime forward pass of every bean on one GPU.

Runs the reference network of bean_net.py (encoder -> GRU cell -> heads, section 11 of
IMPLEMENTATION.md) for a scale-256 colony: 12,538 beans, 410 ticks, each bean with its own
weights, as batched matrix-vector products. It measures, per tick:

- PyTorch on the CPU of the same node (the job's CPUs as intra-op threads);
- PyTorch on one GPU, compute only (inputs already on the GPU);
- PyTorch on one GPU, end to end: inputs copied in and the 42 output numbers per bean
  copied back every tick, as the simulation would need (sensing and sampling stay on the CPU);
- the same, with the step fused by torch.compile (Triton kernels, no nvcc needed), if it works.

and checks the T4 rule (section 20.6): GPU outputs within 1e-5 of the CPU, and whether two
GPU runs are bit-identical. The C++ OpenMP forward pass to compare with is the decide phase
of job 42584 (results/scaling/omp-42584).

This is a benchmark outside the simulation: its weights and inputs come from torch's own
generator, which the simulation never uses.

Usage: python prototype/gpu_forward_bench.py [--beans 12538] [--ticks 410] [--out DIR]
"""

import argparse
import json
import os
import time

import torch

from bean_net import Shape, init_flat, step, unflatten

POOL = 16  # distinct input slabs, cycled over the ticks (all ticks would be 4.3 GB)


def fake_inputs(shape, beans, g):
    """Inputs with the right kinds of values: 0/1 flags and bits, and small offsets."""
    x = torch.rand(POOL, beans, shape.I, generator=g) * 2 - 1
    bits = (torch.rand(POOL, beans, shape.I, generator=g) < 0.5).to(torch.float32)
    use_bits = torch.rand(shape.I, generator=g) < 0.6
    return torch.where(use_bits, bits, x).contiguous()


def outputs(p, x, h):
    """One tick: the new memory and the 42 numbers the CPU needs to sample a decision."""
    h2, ty, tg, sg, v = step(p, x, h)
    out = torch.cat([torch.softmax(ty, dim=1), torch.sigmoid(tg), torch.sigmoid(sg),
                     v.unsqueeze(1)], dim=1)
    return h2, out


def run(p, xs, ticks, M, device, step_fn, copy_in, copy_out, keep=None):
    """Runs `ticks` ticks; returns seconds per tick (after 10 warm-up ticks).
    keep: list to append each tick's outputs (on the CPU) for the accuracy check."""
    beans = xs.shape[1]
    h = torch.zeros(beans, M, device=device, dtype=xs.dtype)
    xs_dev = xs if copy_in else xs.to(device)

    def tick(t):
        nonlocal h
        x = xs_dev[t % POOL]
        if copy_in:
            x = x.to(device, non_blocking=True)
        h, out = step_fn(p, x, h)
        if copy_out:
            out = out.to("cpu")
        return out

    for t in range(10):
        tick(t)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for t in range(ticks):
        out = tick(t)
        if keep is not None:
            keep.append((h.detach().to("cpu", copy=True), out.detach().to("cpu", copy=True)))
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / ticks


def max_diff(a, b):
    return max(float((x[0] - y[0]).abs().max()) for x, y in zip(a, b)), \
        max(float((x[1] - y[1]).abs().max()) for x, y in zip(a, b))


def main():
    ap = argparse.ArgumentParser()
    # Scale 256 as resolved in job 42584's run.json: input_size 210, id_bits 17, message_bits 21.
    ap.add_argument("--beans", type=int, default=12538)
    ap.add_argument("--ticks", type=int, default=410)
    ap.add_argument("--cpu-ticks", type=int, default=60)
    ap.add_argument("--check-ticks", type=int, default=26)
    ap.add_argument("--inputs", type=int, default=210)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--memory", type=int, default=64)
    ap.add_argument("--id-bits", type=int, default=17)
    ap.add_argument("--message-bits", type=int, default=21)
    ap.add_argument("--out", default=".")
    ap.add_argument("--device", default="cuda", help="cuda; cpu only to test this script")
    a = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False  # full float32, like the C++
    torch.backends.cudnn.allow_tf32 = False
    shape = Shape(I=a.inputs, H=a.hidden, M=a.memory, T=a.id_bits, B=a.message_bits)
    g = torch.Generator().manual_seed(1)
    flat = init_flat(shape, a.beans, g)
    xs = fake_inputs(shape, a.beans, g)
    gpu = torch.device(a.device)
    on_gpu = gpu.type == "cuda"
    cpu = torch.device("cpu")
    res = {
        "beans": a.beans, "ticks": a.ticks, "weights_per_bean": shape.total,
        "weight_bytes_per_tick": a.beans * shape.total * 4,
        "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if on_gpu else "none (test)", "cpu_threads": torch.get_num_threads(),
        "host": os.uname().nodename,
    }
    print(json.dumps(res, indent=1), flush=True)

    with torch.no_grad():
        p_cpu = unflatten(shape, flat)
        p_gpu = unflatten(shape, flat.to(gpu))
        xs_pin = xs.pin_memory() if on_gpu else xs

        # Accuracy (T4) and repeatability, over the first check_ticks ticks, every bean.
        ref64, ref32, g1, g2 = [], [], [], []
        p64 = unflatten(shape, flat.double())
        run(p64, xs.double(), a.check_ticks, shape.M, cpu, outputs, False, False, ref64)
        run(p_cpu, xs, a.check_ticks, shape.M, cpu, outputs, False, False, ref32)
        run(p_gpu, xs_pin, a.check_ticks, shape.M, gpu, outputs, True, True, g1)
        run(p_gpu, xs_pin, a.check_ticks, shape.M, gpu, outputs, True, True, g2)
        r64 = [(x[0].float(), x[1].float()) for x in ref64]
        res["check_ticks"] = a.check_ticks
        res["gpu_vs_cpu32_max_abs"] = dict(zip(("memory", "outputs"), max_diff(g1, ref32)))
        res["gpu_vs_float64_max_abs"] = dict(zip(("memory", "outputs"), max_diff(g1, r64)))
        res["cpu32_vs_float64_max_abs"] = dict(zip(("memory", "outputs"), max_diff(ref32, r64)))
        res["gpu_vs_cpu32_bit_identical"] = all(
            torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]) for x, y in zip(g1, ref32))
        res["gpu_repeat_bit_identical"] = all(
            torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]) for x, y in zip(g1, g2))
        res["t4_pass_1e-5"] = max(res["gpu_vs_cpu32_max_abs"].values()) <= 1e-5
        del ref64, ref32, g1, g2, p64
        print(json.dumps(res, indent=1), flush=True)

        # Speed.
        ms = {}
        ms["cpu_torch"] = 1e3 * run(p_cpu, xs, a.cpu_ticks, shape.M, cpu, outputs, False, False)
        ms["gpu_compute_only"] = 1e3 * run(p_gpu, xs, a.ticks, shape.M, gpu, outputs, False, False)
        ms["gpu_end_to_end"] = 1e3 * run(p_gpu, xs_pin, a.ticks, shape.M, gpu, outputs, True, True)
        try:
            fused = torch.compile(outputs, dynamic=False)
            run(p_gpu, xs, 5, shape.M, gpu, fused, False, False)  # compile outside the timing
            ms["gpu_compiled_compute_only"] = 1e3 * run(p_gpu, xs, a.ticks, shape.M, gpu, fused,
                                                        False, False)
            ms["gpu_compiled_end_to_end"] = 1e3 * run(p_gpu, xs_pin, a.ticks, shape.M, gpu, fused,
                                                      True, True)
        except Exception as e:  # noqa: BLE001 - record why, keep the other numbers
            res["compile_error"] = f"{type(e).__name__}: {e}"[:500]
        res["ms_per_tick"] = {k: round(v, 3) for k, v in ms.items()}
        res["weights_GB_per_s"] = {k: round(res["weight_bytes_per_tick"] / (v * 1e-3) / 1e9, 1)
                                   for k, v in ms.items()}
        if on_gpu:
            res["gpu_peak_memory_GiB"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)

    print(json.dumps(res, indent=1), flush=True)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "gpu_forward.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
