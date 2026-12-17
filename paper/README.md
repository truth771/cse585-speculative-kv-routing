# Paper

The final report uses the ICML 2026 template. The main body must fit in 8 pages. References and the appendix do not count, but the appendix may not be graded, so the main body must stand alone.

## Build

Run these commands from `paper/`. They need a TeX Live installation with `latexmk`.

| Command | Result |
|---|---|
| `make pdf` | Builds `main.pdf` |
| `make figures` | Regenerates `figures/` (requires local archived results under `results/`; pre-built figures are checked in) |
| `make pages` | Builds the paper and fails if the main body passes page 8 |
| `make check` | Runs `make pages`, then fails on leftover outline markup, `TK` placeholders or undefined references |

## Layout

| Path | Contents |
|---|---|
| `main.tex` | Preamble, authors and section order |
| `macros.tex` | Outline markup |
| `sections/` | One file per section |
| `references.bib` | Bibliography |
| `make_figures.py` | Figure code |
| `figures/` | Generated figures, checked in so that the paper builds without Python. `timeline.png` is cropped from the poster, because its per-request timings are not archived. |
| `icml2026.sty`, `icml2026.bst`, `fancyhdr.sty`, `algorithm.sty`, `algorithmic.sty` | Unmodified [ICML 2026 style files](https://media.icml.cc/Conferences/ICML2026/Styles/icml2026.zip) |

## Writing conventions

- Each section starts as an outline. Blue text gives the target length and the source of each number. Red text marks an open question. Replace both with prose.
- Take every number from `results/`, and state its model, GPUs and load. Say when a number comes from a microbenchmark instead of the trace replay.
- Report the aggregate result before any subset of tool returns.
- Do not change margins, font sizes or spacing in the style files to save space.
