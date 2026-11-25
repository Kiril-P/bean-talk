# Bean Talk check-in presentation

**A separate, self-contained project inside the repo.** Nothing here is part of the simulation, and nothing in the simulation depends on it.

The slides present the **redesigned model** (25 Nov, `../docs/PROJECT.md`). Rules for keeping it honest: anything only designed carries a red **Not built yet** stamp, toy results carry a grey **Old model** stamp, estimates a yellow one, and every live background says **Animation: old toy model**, because the animation is still the old rule-based toy (`live/sim.js`), not the new model. When something gets built, remove its stamp in `deck.js` and the "not built yet" line in `notes.js`.

A 17-slide live deck drawn in the Pixel Lab style (`art-style.md`), with the old toy simulation running in the background (`live/`).

## Layout

| Path | What |
|---|---|
| `index.html`, `deck.js`, `notes.js` | The deck and its speaker notes |
| `SCRIPT.md`, `make_script.js` | Speaker script, generated from `notes.js` |
| `capture.py` | Exports every slide to PNG and a PDF in `out/` |
| `live/` | The toy simulation (`sim.js`), renderer (`render.js`) and packed sprites (`sprites/`, rebuilt with `sprites/pack.py`) |
| `art/` | The sprite pipeline (`handmade.py` draws the bean and predator; `slice_sprites.py` and `pixelize.py` turn the `pixel-primer/` sheets into the place and prop atlases) |
| `art-style.md` | Art style, pixel craft and slide readability rules |
| `data/bench.txt` | Toy timing and profile numbers quoted on the "why HPC" slides |
| `results.js`, `data/toy-lang-36634-*` | Results of 108 toy runs on SciTech (Slurm job 36634, by Ali), shown on slide 8. The toy run code is in git history (commit `fa9a072`). |
| `out/` | Exports from `capture.py` (not committed) |

## Present

Open `index.html` in Chrome, full screen (F11 or ⌃⌘F), on a 1920 × 1080 display so the pixel art stays at exact whole-number scales.

| Key | Action |
|---|---|
| → / space / click / clicker | Next reveal, then next slide |
| ← | Previous slide |
| N | Open the presenter view (notes, timer, next slide) in a second window |
| P | Pause the simulation |
| B | Black screen |

The presenter view follows the deck and can drive it (→ / ← in that window); T resets its timer. Put it on your laptop screen and the deck on the projector.

The URL keeps the slide number (`index.html#7`). Fonts load from Google Fonts, so open it once with internet before presenting.

## Script

`SCRIPT.md` is the speaker script (about 35 s per slide, split across the five of us). It is generated from `notes.js`:

```sh
node make_script.js
```

## Export the PDF

```sh
python3 capture.py        # writes out/slide-01.png … and out/Bean_Talk_checkin.pdf (every reveal shown)
```
