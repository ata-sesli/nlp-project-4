# System outputs

One file per system and direction: `outputs/<system>_<direction>.txt`, for
example `P1_uz-tr.txt`, `D2_uz-tr.txt`, `D1_tr-uz.txt`.

- Line *i* is the translation of line *i* of `data/flores/devtest.<source lang>`
  (FLORES-200 devtest, 1,012 lines).
- Exactly one line per source sentence, UTF-8, no empty lines unless the
  system really produced nothing, no extra header.
- Pivot systems also save their English step as `<system>_<direction>.en.txt`
  (for example `P1_uz-tr.en.txt`); it is not scored.
- Settings are chosen on FLORES-200 dev only; each system is run on devtest once.
