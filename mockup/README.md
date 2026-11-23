# Toy prototype (presentation mock-up)

A small serial Python version of the rules in `docs/spec.md`, written to make visuals for the check-in. It is not the real simulation. Simplifications: beans head home at dusk, predators catch on adjacent cells and move 4 cells, plain numpy RNG.

```sh
pip install numpy pillow   # ffmpeg needed for the video
python3 toy_sim.py video out/video   # renders a few days to frames + mp4
python3 toy_sim.py evolve out        # 8 seeds x 300 days, talking vs silent
```

First look (8 seeds × 300 days, with the G12 rule that a bean's codes differ by at least 2 bits): agreement on the "predator" code averages 0.59 with talking and 0.48 without over the last 50 days, so drift alone already gets codes far. Talking populations were smaller (48 vs 68 beans on average).
