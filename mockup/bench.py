"""Time and profile the toy model on one core: ms per tick vs bean count, a full 300-day run, and a cProfile of 800 beans.
Usage (from mockup/): python3 bench.py   Results quoted in the check-in deck (slides 8 and 12)."""
import sys, time, cProfile, pstats, io, platform
sys.path.insert(0, '.')
import toy_sim as T
def bench(n, ticks=20, seed=1):
    w = T.World(seed=seed, n_beans=n, n_preds=max(5, n//10))
    for _ in range(3): w.step()
    t0 = time.perf_counter()
    for _ in range(ticks): w.step()
    return (time.perf_counter() - t0) / ticks
print(platform.processor(), platform.python_version())
for n in [50, 100, 200, 400, 800, 1600, 3200]:
    t = bench(n, ticks=20 if n <= 800 else 5)
    print(f"n={n} ms_per_tick={t*1000:.2f}", flush=True)
# full run timing: 60 beans 300 days
w = T.World(seed=100, n_beans=60, n_preds=5)
t0 = time.perf_counter()
for d in range(300):
    alive = [b for b in w.beans if b["alive"]]
    if len(alive) < 4: w.beans = [w.new_bean(w.random_genome()) for _ in range(30)]
    for _ in range(30): w.step()
print("full_run_300days_60beans_s", round(time.perf_counter()-t0, 2))
# profile at n=800
w = T.World(seed=1, n_beans=800, n_preds=80)
pr = cProfile.Profile(); pr.enable()
for _ in range(10): w.step()
pr.disable()
s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats('tottime').print_stats(12); print(s.getvalue())
