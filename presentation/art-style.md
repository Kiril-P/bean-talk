# Bean Talk art style: "Pixel Lab"

Cozy 16-bit pixel art, explained the way good simulation videos explain things: one idea at a time, the simulation itself on screen, and the numbers growing live beside it. Everything we make (slides, videos, the visual game later) follows this guide.

## 1. Principles

1. **The simulation is the picture.** Every visual is our real simulation running, not an illustration of it.
2. **One idea per scene.** Start with one bean, add one rule, run it. Then zoom out.
3. **Colour is genetics.** A bean's body colour is its "predator" code. Same code, same colour. When the language emerges, the field turns one colour.
4. **Numbers live next to the world.** Population and code agreement are live charts that grow while the world runs.
5. **Calm world, loud subjects.** The ground is quiet; beans, fruit, predators and signals carry the colour.

## 2. Pixel craft rules

These are the rules that separate proper pixel art from "AI slop". Every asset and every effect must pass them.

| # | Rule | What it means for us |
|---|---|---|
| 1 | **One pixel grid.** No mixels. | The world is drawn on one 576 × 324 native canvas and scaled by a whole number (×2 on a 1080p slide). Sprites are never scaled or rotated at runtime; horizontal flips are the only transform. |
| 2 | **Integer scaling, nearest neighbour.** | `image-rendering: pixelated`, `imageSmoothingEnabled = false`. Present and record at 1920 × 1080 so ×2 stays exact. |
| 3 | **Integer positions.** | Everything is rounded to whole native pixels before drawing; no sub-pixel jitter. |
| 4 | **One master palette.** | Every colour in the world comes from **Resurrect 64** (Kerrie Lake, lospec.com). UI colours come from it too. |
| 5 | **Ramps are hue-shifted.** | Shadows move toward blue/purple, highlights toward yellow, not just darker or lighter. Resurrect's ramps already do this. |
| 6 | **One light source.** | Light comes from the top-left: highlight top-left, shadow bottom-right. No pillow shading. |
| 7 | **One outline rule.** | 1 native pixel, palette darkest `#2e222f`, around every character and prop. No double outlines, no spikes. |
| 8 | **No noise, no orphan pixels.** | Texture is placed in clusters (grass tufts, flowers), never random per-pixel or per-tile colour. |
| 9 | **Recolour by palette swap, never tint.** | The bean is drawn in 4 neutral tones; each gene swaps them for a 4-colour ramp from the palette. |
| 10 | **No alpha gradients in the world.** | Dusk, night and spotlights are palette remaps (each colour maps to a darker palette colour), with an ordered (Bayer) dither at the edges. |
| 11 | **Shapes are drawn as pixels.** | Rings use the midpoint circle algorithm, lines use Bresenham; fades are done by dithering, not opacity. |
| 12 | **Contact shadows.** | Characters stand on a 2-row shadow in the dark grass colour. |
| 13 | **Timing per action.** | Idle 2 fps (held frames), walk 10 fps, flee 8 fps, talk 5 fps, carry 4 fps, predator chase 12 fps. Every bean is offset in time so the crowd doesn't move in lockstep. |
| 14 | **Readable pixel type.** | Jersey 10 for titles and big numbers, VT323 for every other word (see §7). All-caps pixel fonts like Silkscreen read badly on a projector. |
| 15 | **Animated characters are hand-authored.** | Frames must match each other exactly. AI-generated frames drift between frames, so animated characters are drawn by hand (`presentation/art/handmade.py`); AI art is reference only. |

## 3. Palette

Master: [Resurrect 64](https://lospec.com/palette-list/resurrect-64).

| Role | Hex |
|---|---|
| Outline, eyes, UI background | `#2e222f` |
| UI panels / lines | `#3e3546` / `#625565` |
| Grass base / light / dark / pale | `#547e64` / `#92a984` / `#374e4a` / `#b2ba90` |
| Road / road edge | `#ab947a` / `#966c6c` |
| Fruit | `#f79617` (shade `#cd683d`) |
| Signal, UI accent | `#30e1b9` |
| Danger | `#e83b3b` |
| Predator ramp | `#45293f` / `#6b3e75` / `#905ea9`, eye `#f9c22b` |
| Bean neutral ramp (swapped per gene) | `#7f708a` / `#9babb2` / `#c7dcd0` / `#ffffff` |

**Gene ramps (12):** red, orange, yellow, lime, green, teal, cyan, blue, purple, lilac, rose, magenta, each four tones from Resurrect 64 (see `RAMPS` in `presentation/live/render.js`). Each 8-bit code maps to one ramp.

## 4. Characters and places

- **Bean** (15 × 14 px, hand-authored): heart-shaped, dot eyes, two feet. Frames: idle (2), hop (4, with squash and stretch), carry (2), scared (2, wide eyes and sweat drop), talk (2), happy eat (2), poof (3).
- **Predator** (24 × 11 px, hand-authored): purple cat-wolf, amber eye, pink inner ears. Frames: idle (2), run (4), pounce (2), carry a bean (2).
- **Static props** (trees full and empty, bush, rock, City, Evil Lair): AI-generated reference, cleaned by the pipeline below.

## 5. Asset pipeline

1. Generate reference sheets on a flat magenta background (GPT image agents), saved in `presentation/art/pixel-primer/`.
2. `slice_sprites.py SHEET OUT --px N`: cut frames and block-downscale to the native pixel size.
3. `pixelize.py OUT`: strip the old outline, snap every colour to Resurrect 64, remove noise and 1-pixel spurs, merge rare colours, redraw one clean outline.
4. Animated characters: edit `handmade.py` (character grids) and run it.
5. `live/sprites/pack.py`: bundle atlases into `sprites.js` so the page runs from a file.

## 6. Explainer grammar

| Device | Look | Used for |
|---|---|---|
| **Spotlight** | World remaps to its dim palette, a dithered circle stays lit round the subject | Following one bean through a rule |
| **Callout** | Pixel box (4 px border = 2 art pixels), VT323 56 px, leader line | Naming a thing once |
| **Signal ring** | Pixel circle in 3 steps in the gene's light colour, last step dithered | A message |
| **Hear line** | Dashed Bresenham line, coral (warning) or mint (food) | Who hears whom |
| **Live chart** | 1-px pixel line on a panel, drawn as days pass | Population, agreement |
| **Colour share bar** | Gene ramp colours, widest first | How far the language has spread |
| **Day and night** | Palette remaps: day, dusk (dithered in), night | Time passing |

## 7. Type and slide readability

Based on presentation readability guidance (sources at the end). On a 1920 × 1080 slide, **1 pt = 2 px**.

| Rule | Value |
|---|---|
| Typefaces | **Two pixel fonts, one job each.** Jersey 10 (bold, condensed) = slide titles, the title-slide wordmark and big numbers. VT323 (pixel terminal, very legible) = every word you read: labels, sentences, callouts, footer. Never both inside one line. VT323 has one weight, so emphasis is colour, never bold. |
| Minimum size | **48 px (24 pt)** for anything the audience must read. VT323 runs small, so it is set 56–68 px (~1.2×). Titles 104 px. Big numbers 104–136 px. |
| Amount of text | **≤ ~6 lines per slide**, left-aligned, sentence case, no all-caps. The speaker carries the detail. |
| Contrast | Every text colour ≥ **4.5:1** on its background (WCAG AA). Coral text uses `#f68181`, not `#e83b3b` (2.8:1). |
| Backgrounds | Text sits on solid panels, never on the busy world; dim the world first if text must go over it. |
| Test | Check the deck on the real screen; room size changes everything. |

Sources: [Oakland University CETL](https://oakland.edu/cetl/teaching-resources/teaching-tips/2018/Slide-Presentations-Recommended-Practices), [UF/IFAS WC104](https://edis.ifas.ufl.edu/publication/WC104/pdf), [CreativePro: TypeTalk for presentations](https://creativepro.com/typetalk-typography-presentations/), [Kawasaki 10/20/30](https://mannerofspeaking.org/2010/03/09/powerpoint-math-the-10-20-30-rule/), [W3C WCAG 1.4.3](https://www.w3.org/WAI/WCAG21/Understanding/contrast-minimum).

## 8. Slides

- **Frame:** dark ink background; the world sits in a pixel window at an exact whole-number scale (×2, or ×4 when the camera zooms) and is always alive.
- **Pixel game UI:** panels have notched 4 px corners, a 4 px highlight row on top and a shade row at the bottom. Labels sit in tabs on the panel's top edge. Callouts are speech bubbles with a stepped pixel tail.
- **Camera:** on slides about one bean, the camera zooms 2× and follows it instead of dimming the map.
- **Reveals:** content arrives click by click (a 3-frame pixel pop), so the audience listens instead of reading ahead.
- **Transitions:** a 300 ms ordered-dither dissolve between slides; titles type in.
- **Progress:** a sectioned bar (Idea · Rules · Prototype · Plan · Questions) with a walking bean in the current section.
- **Payoffs:** a banner and pulse when the language emerges; a live race chart for talking vs silent.
- **Team:** each teammate is a bean in their own gene colour, on the first and last slides.
