# Deck design: "Ink"

The design system of `deck/index.html`, the presentation of the 3GPP 5G RAG chatbot
(INSAT RT5, *Futurs réseaux mobiles*, 2026–2027). Chosen on 2026-12-07 from three combined
prototypes, after two rounds of style exploration.

**In one line:** Apple-keynote layout and white cards, explainer-video type with a blue
highlighter, faint drifting colour lights behind. Bright, because it is projected.

## Origin

| Ingredient | From | What we kept |
|---|---|---|
| Layout and surfaces | "Pro" (Keynote variant 1) | Off-white canvas, white rounded cards, product-shot answer card, icon nodes on a lit wire |
| Type and emphasis | "Kinetic" (variant 4) | Heavy grotesk, headings revealed word by word, one solid blue highlighter on the key word |
| Atmosphere | "Vision" (variant 3) | Three blurred colour lights drifting slowly, at 30 % strength |

## Tokens

| Token | Value | Use |
|---|---|---|
| `--slide-bg` | `#fbfbfd` | Canvas |
| `--ink` | `#0f1013` | Text, dark tiles, completed chapters |
| `--ink-2` | `#3d3f46` | Secondary text (dark enough for a projector) |
| `--ink-3` | `#6e7078` | Mono labels, inactive chapters |
| `--mute` | `#b4b6bd` | Not-yet-reached stages, soft bars only (never body text) |
| `--line` / `--fill` | `#e3e3e9` / `#f1f1f5` | Hairlines, wires, neutral chips |
| `--blue` | `#2b59ff` | The only accent: highlighter, active stage, citations, bars |
| `--blue-soft` | `#eaefff` | Citation chips, icon tiles |
| `--red` | `#e5352b` | Wrong answers only (strike, stamp, invalid label) |
| Lights | `#9ccbff`, `#ffc9ad`, `#a9eed6` | Background only, blurred 100 px, opacity .32 |

No violet. No gradients on text. Colour carries meaning: blue = the system / correct,
red = wrong, grey = not chosen.

## Type

- **Hanken Grotesk** (400–900) for everything; **Geist Mono** (400–500) for spec labels,
  section numbers, code and the chapter bar. Self-hosted in `deck/fonts/`, so the deck works
  offline.
- h1 124–150 px / 900; h2 84 px / 800, tracking −0.045em; body 25–34 px; mono labels 19–23 px.
- A heading is one statement in ink, with one word or phrase highlighted (`.hl`). No grey headings: low contrast on a projector.

## Components

- **Chapter bar** (built by `deck.js` from `data-chapter`): 8 chapters with a progress track
  each (done = ink, current = blue, filling with slide and build progress) and the slide
  number `07 / 25` on the right. Hidden on the title slide. Chapters are clickable.
- **Surface** `.surface`: white, radius 36, soft two-layer shadow; `.lift` adds a blue glow
  (hero answer card); `.blue` a blue border (the system's own output).
- **Chip** `.chip`: citation label in mono on blue-soft. **Tag** `.tag`: neutral mono pill
  (`.blue`, `.red` variants).
- **Icon tile** `.ic`: 64 px rounded square, inline SVG (1.8 stroke). Never unicode glyphs.
- **Highlighter** `.hl` (JS wraps its text in `.hl-t`): the blue block grows left to right and
  the text colour, clipped to the glyphs, sweeps with the same timing (.7 s, `cubic-bezier(.65,0,.25,1)`),
  so each letter turns white exactly as the blue edge passes it. `.hl.auto` plays on entry
  (`--h` = delay in s), `.hl[data-hl]` with its build.
- **Bars** `.bar > i` grow with their build; `.pillar` grows on entry.
- **Connectors**: `<svg class="links">` at slide level holds `<path class="draw" data-link="#a:r #b:l">`.
  deck.js measures both elements from layout (sides r/l/t/b, `data-gap` px) and draws a cubic
  curve, so lines always meet their cards; they sit behind surfaces. `.draw` draws itself on its
  build; `.grey` = not chosen; `.dots` = a dotted alternative path (refusal).

## Motion

- Entrance `.in`: rise 24 px + blur 6 px → 0 in .55 s, `cubic-bezier(.2,.9,.25,1)`, staggered
  with `--d` (seconds).
- Headings: words slide up from a mask, 40 ms apart.
- Builds `[data-step="n"]`: fade + rise in .4–.5 s; `.pop` uses a spring; `--sd` delays.
- Nothing slower than .9 s (count-ups). Respects `prefers-reduced-motion`.

## Controls (deck.js)

| Key | Action |
|---|---|
| → · Space · Enter · click | Next build, then next slide |
| ← · right-click | Previous build, then previous slide (fully built) |
| ↓ | Next slide, skipping the remaining builds |
| ↑ | Previous slide, fully built |
| Home / End · F · R | First / last · fullscreen · replay this slide |

`?s=N&end` opens slide N (0-based) fully built, `?s=N&at=K` at build K (screenshots); `#N` keeps the
position on reload.

## Content rules

- One idea per slide, few words, one concrete example (the cause #9 question runs through the
  pipeline chapter).
- No text at the bottom of slides; no eyebrow labels; no footers.
- Every visual explains something (a real passage, a real rank, a real score); no decoration
  that means nothing. Cards in a row share top and height so connectors run straight.
- Only numbers we can prove: each comes from `results/REPORT.md` or the design-time and demo
  measurements listed in `slides/README.md`. The plain-LLM answer is labelled illustrative.

## Files

```
presentation/
  DESIGN.md        this file
  deck/index.html  slides + their CSS
  deck/deck.js     controller (scale, builds, keys, chapter bar, counters)
  deck/base.css    fixed 1920×1080 stage (frontend-slides)
  deck/fonts/      self-hosted fonts
  deck/LISEZMOI.txt  how to open and navigate (FR + EN), shipped in the zip
  Presentation-RAG-5G.zip  the deliverable: deck/ without DESIGN.md, opens offline
```

To rebuild the zip after a change, copy `index.html`, `deck.js`, `base.css`, `fonts/` and
`LISEZMOI.txt` into a folder named `Presentation-RAG-5G` and zip that folder.

Serve it over http (`python3 -m http.server 8765` in `deck/`): the Zen browser is sandboxed
and can't open `file://` pages.
