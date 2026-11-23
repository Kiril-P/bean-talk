# Bean Talk check-in presentation

A 15-slide live deck: every slide is the real toy simulation (`../mockup/live/`) drawn in the Pixel Lab style (`../docs/art-style.md`).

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

`SCRIPT.md` is the speaker script (about 40 s per slide, split across the five of us). It is generated from `notes.js`:

```sh
node make_script.js
```

## Export the PDF

```sh
python3 capture.py        # writes out/slide-01.png … and out/Bean_Talk_checkin.pdf (every reveal shown)
```
