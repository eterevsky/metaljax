# Model benchmark suite — tracking over time

> Convention (Oleg, 2026-08-16): the rightmost column always tracks
> **HEAD** — updated opportunistically whenever a row is measured, no
> forced re-runs; missing or semi-stale cells are acceptable and marked.
> Release columns are frozen snapshots and follow release rule 1
> (CLAUDE.md): every release cell must come from the release binary.

*One column per tracked run of the model suite (scripts/model_bench/).
Cells: metaljax warm decode ms/token (or the row's noted metric);
✗ = blocked (the measured reason is in that release's gate record,
notes/release-gates-<version>.md). Comparators, footnotes and the current
release's cells: STATUS.md. Append a column per release / major
optimization.*

| # | benchmark | 0.11.1 | 0.11.2 | 0.11.3 | 0.11.4 | 0.11.5 | 0.11.6 | 0.11.7 | 0.11.8 | 0.11.9 | 0.12.0 | HEAD | goal |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | gemma4-31B | 363 | 350 | 237.5 | 301.6 | 235.5 | 235.2 | 126.1 | 123.1 | 123.2 | **126.3** |  | 111.2 ˡ |
| 2 | gemma4-12B | 101 | 97.1 | 92.5 | 92.9 ᴾ²⁷ | 92.3 | 92.1 | 57.3 | 56.2 | 58.1 | **57.9** |  | 44.2 ˡ |
| 3 | gemma4-26B-A4B (MoE) | 473 | 284 | 44.3 | 43.4 | 43.5 | 43.3 | 33.4 | 31.1 | 31.2 | **31.5** |  | 16.9 ˡ |
| 4 | gemma4-E2B | 28.9 | 29.5 | 27.5 | 27.0 | 27.2 | 27.2 | 24.0 | 16.9 | 16.9 | **16.9** |  | 10.5 ˣ |
| 5 | Qwen3-8B | 60.3 | 60.4 | 57.8 | 58.1 | 57.9 | 57.6 | 42.0 | 36.0 | 36.2 | **36.1** |  | 29.6 ˡ |
| 6 | Llama-3.1-8B | 58.6 | 57.3 | 54.2 | 54.7 | 54.5 | 54.3 | 42.2 | 38.6 | 39.2 | **34.5** |  | 29.2 ˡ |
| 7 | gpt-oss-20b | 220 | 222 | 22.2 | 22.0 | 21.7 | 21.3 | 19.8 | 13.2 | 13.2 ˢ | **13.0** |  | 8.8 ˣ |
| 8 | Qwen3.6-35B-A3B | ✗ | ✗ | ✗ | ✗ | 29.7 ᴳ | 29.4 ᴳ | 28.5 ᴳ | 23.4 ᴳ | 23.5 ᴳ | **21.2** ᴳ ʳ |  | 13.7 ˣ |
| 9 | R1-Distill-32B | ✗ | ✗ | 217.7 | 214.4 | 210.3 ᴳ | 211.0 ᴳ | 190.8 ᴳ | 199.9 ᴳ | 198.3 ᴳ | **204.0** ᴳ |  | 114.9 ˡ |
| 10 | DeepSeek-V2-Lite ᵖ | ✗ | ✗ | ✗ | ✗ | 1871.1 ᴳ | 1948.2 ᴳ | 25.9 ᵖ | 19.6 ᵖ | 20.3 ᵖ | **42.3** ᵖ ᴿ |  | 10.5 ˣ |
| 11 | Qwen3-0.6B decode ᵐ | ✗ | 16.0 ᵐ | 15.8 ᵐ | 16.63 ᵐ | 16.35 ᵐ | 16.35 ᵐ | 12.33 ᵐ | 5.1 | 5.1 | **5.1** |  | 3.2 ˣ |
| 12 | Mixtral 8×7B | ✗ | ✗ | ✗ | ✗ | ✗ | 91.3 ᴳ | 85.6 ᴳ | 69.0 ᴳ ˢ | 70.5 ᴳ ˢ | **69.2** ᴳ |  | 53.5 ˣ |
| 13 | gemma4-E2B keras-int4 ᵇ | 340 ᵇ | 336 ᵇ | 81.1 ᵇ | 80.3 ᴾ²⁷ ᵇ | 78.0 ᵇ | 78.0 ᵇ | 77.0 ᵇ | 6.0 | 6.0 | **5.8** |  | 4.5 ˣ |
| 14 | Qwen3-0.6B qwix-int8 | 48.3 | 48.5 | 32.5 | 35.0 | 31.77 | 31.85 | 29.88 | 26.32 | 26.33 | **25.61** |  |  |
| 15 | Qwen3-8B qwix-int8 | ✗ | ✗ | ✗ | ✗ | 401.4 ᵛ | 381.7 ᵛ | 388.4 ᵛ | 265.3 ᵛ | 265.5 ᵛ | **266.0** ᵛ ʳ |  |  |
| 16 | SigLIP 2 (fwd ms) | 248 | 93.4 | 82.9 | 87.9 | 88.37 | 88.31 | 86.68 | 41.77 | 41.74 | **36.80** |  | 29.8 ᵗ |
| 17 | SD3.5 (ms/step, 512² / 1024²) | ✗ | ✗ | 1389 / 5141 | 1234.8 / 5781.6 | 1231.3 / 5696.8 | 1234.7 / 4974.9 | 1249.3 / 4961.6 | 460.6 / 2090.4 | 457.2 / 2102.8 | **454.4 / 2088.8** |  | 553 / 3078 ᵗ |
| 18 | LoRA gemma4-E2B (ms/step) | 417 | 407 | 407 | 360.2 ᴾ²⁷ | 370.7 | 369.2 | 362.1 | 126.1 | 115.1 | **116.5** |  | 135.6 ᵗ |
| 19 | Qwen3-0.6B maxtext train (ms/step) | ✗ | 440 | 440 | 469.7 ᴾ²⁷ | 460.2 | 463.4 | 444.6 | 362.8 | 362.6 | **369.5** |  | 818 ᵗ |
| 20 | Qwen3-235B-A22B 3-bit (mlx quant) | ✗ | ✗ | ✗ | ✗ | ✗ | 66.3 ᴳ | 56.2 ᴳ | 45.2 ᴳ | excl. ᵉ | excl. ᵉ |  | 28.0 ˣ |
| 21 | Qwen3.8-27B bf16 | — | — | — | — | — | — | 154.9 | 142.3 | 142.6 | **141.9** ʳ |  | 98.2 ˡ |

Notes:

- **goal** = the best non-metaljax cell for the row in STATUS.md's table at
  the same precision and workload (STATUS.md's like-for-like rule, fn 10):
  ˣ mlx-lm, ˡ llama.cpp, ᵗ torch-MPS; jax-CPU is never a goal and rows with
  no other framework stay empty. It sits last, beside HEAD, so a row's
  current status is its last two cells. Standing caveats (STATUS.md has the
  detail): row 4's goal is a dated mlx-lm cell whose run record is lost
  (fn 7); row 12's goal is mlx-lm on a local bf16 conversion of the
  float16 mirror (fn 17); row 13's goal is mlx-lm's own 4-bit quantization
  of the same checkpoint (fn 19); row 19's goal is a torch-MPS full train
  step at MaxText's defaults (fn 20); row 7's goal is mlx-lm because
  the llama.cpp GGUF quantizes attention/embeddings/head to Q8_0 (fn 16);
  row 17's torch goal runs with the T5 encoder off, matching our context
  (fn 18); the llama.cpp cells carry a 4 % two-pass band, wider than their
  lead over mlx-lm on rows 3 and 6.
- ʰ = HEAD-column cells: rerun-first medians of ≥ 2 runs on a frozen build
  of main, token streams identical to the row's release record unless
  stated. As of 2026-11-26 the column is empty: the 0.12.0 gate re-measured
  every row of the suite on the release binary (notes/release-gates-0.12.0.md)
  and no merge has landed since.
- ᵇ **Row 13's cells through 0.11.7 measured a numerically broken model**:
  keras-hub's Gemma4 decoder block bypasses the int4 FFN layers' scale
  (its "HOTFIX" multiplies by the raw int4 codes), so every backend
  decoded one repeated token; the bench harness routes the int4 FFN
  through the quantized layers and gathers embedding rows before unpacking
  (scripts/model_bench/int4_fix.py, from 2026-09-21; STATUS.md fn 8).  Those
  cells are timings of the broken graph and are NOT comparable to the
  HEAD cell; the jax-CPU history (340 → 67.8) is broken the same way.
- ˢ (0.11.8 and 0.11.9 columns) = standalone re-run: the row read high inside
  the gate's sequence and resolved to this value alone. 0.11.8: row 12 (73.3 in
  sequence). 0.11.9: row 7 (16.6 in the battery; 13.1-13.3 in ten standalone
  and battery-protocol re-runs on the 0.11.8 and 0.11.9 binaries alike) and
  row 12 (refused cleanly in sequence while a browser held ~7 GB of the
  machine; 70.5 alone). Rows 3, 6 and 18 keep their in-battery cells with the
  standalone readings in notes/release-gates-0.11.9.md (*Standalone
  re-draws*), the 0.11.7 convention.
  The 0.11.8 column was measured 2026-09-23 and the 0.11.9 column 2026-09-27/28,
  both on jax 0.11.2 (the maxtext rows 10, 14, 15, 19 on jax 0.11.0: no
  released flax imports on 0.11.2); rows 8, 9, 12 under the memory governor.
- **The 0.12.0 column** was measured 2026-11-26 on the release binary (the
  second release candidate, `frozen-0120rc2-07ccf7b6`, built at 27c6812, which
  Oleg chose as 0.12.0 on 2026-11-27), on jax 0.12.0.1 in every venv
  (the maxtext rows 10, 14, 15, 19 included) and on **macOS 27.2.1** (26B131);
  every earlier column ran on macOS 26 (0.11.9 on 26.6.2), so a step from
  0.11.9 to 0.12.0 mixes the plugin, jax 0.12 and the OS. Rows 8, 9, 12 under
  the memory governor; row 12 ran in sequence. It has no ˢ cell: rows 3, 7 and
  17 (1024²) keep their in-sequence cells, with their standalone re-draws in
  STATUS.md fn 12 (row 3 28.6 / 28.6, row 7 13.2 / 13.1, row 17 2079.6).
- ʳ (0.12.0 column) = re-draw. On macOS 27.2.1 the first run of a program
  with a new plugin binary read slow on three big rows: row 15 347.0 ms/token
  against 266.0 on its re-draw, row 8 24.6 against 21.2, row 21 154.4 against
  141.9. Those cells are the re-draws, run later in the same gate on the same
  binary; both readings are in the gate's `c3/cells.tsv`. The cause is not
  established. The battery rows (1-7, 11, 13, 14, 16, 18, 19) keep their
  battery readings; none of them read more than 3 % slower than at 0.11.9
  (the most: row 1, 126.3 against 123.2, +2.5 %).
- ᴿ **Row 10 regressed at 0.12.0 (release rule 2)**: 42.3 ms/token against
  20.3 at 0.11.9, 2.1× slower; the gate's other completed attempt read 40.8
  (2.0×). The cell is the first of the two: the row showed no first-run
  effect on the first release candidate (40.98 and 40.94), so the re-draw
  rule (ʳ) does not apply, and the less favourable reading is the cell. The
  cause is known: jax 0.12 inlines `lax.scan` bodies into the
  loop instead of calling a separate function, XLA then moves their constants
  out of the loop, and the plugin's constant folding stops at the loop
  boundary, so MaxText's 40 MiB YaRN rotary table is rebuilt in every layer
  loop on every call (220 more kernel launches and about 19.5 ms more GPU time
  per decode step, measured on the first release candidate, which differs
  from this binary only in the memory governor). A plugin fix is drafted,
  not yet reviewed, and is NOT in this binary. Oleg accepted shipping 0.12.0
  over this regression on 2026-11-27 (release rule 2), with the fix to follow
  shortly after the release (notes/release-gates-0.12.0.md, *Verdict*).
  The row's second cell, the harness variant with the RNG split
  hoisted out of the timed loop (`MAXTEXT_RNG_PRESPLIT=1`, 19.1 at 0.11.9),
  has no 0.12.0 number: the benchmark's memory guard stopped all 3 of its
  attempts during the checkpoint load, on both release candidates; the main
  cell completed 2 of 3 (STATUS.md fn 11).
- ᵉ **Row 20 left the suite at 0.11.9** (Oleg, 2026-09-28): it needs ~104 GB
  of its own under its approved 114 GB machine ceiling, which leaves ~10 GB for
  everything else, and this machine no longer idles that low with the desktop
  session open (11.5-14 GB, also after a reboot; the earlier cells started at
  8.7-9.2 GB). Its cells through 0.11.8 stay as history
  (notes/release-gates-0.11.9.md). The 0.12.0 gate did not run it.
- ᵐ **Row 11 changed benchmark implementation after 0.11.7** (the
  best-available-implementation rule): every cell through the 0.11.7 column
  is the maxtext decode harness and is NOT comparable to the keras-hub cells
  that follow — the harness switch is worth ~1.36× by itself (same-session
  control: maxtext 12.22 vs keras 9.0 on one binary), so no release-over-
  release comparison may span it. The same applies to the row's jax-CPU
  history (maxtext 89.7 → keras-hub 29.4).
- ᵖ **Row 10 changed workload on 2026-09-06**: the cell now decodes the
  manifest prompt (50 tokens in a 64-slot prefill) for 128 tokens like the
  comparators (25.9 on the 0.11.7 release binary); every earlier cell used
  the adapter's 5-token default prompt for 8 tokens (24.8 on the same
  binary) and is not comparable across the switch. The harness's per-step
  RNG split is worth ~0.5 ms/token on this row; the cell keeps the original
  harness (MAXTEXT_RNG_PRESPLIT=1 is the reported variant).
- ᴳ = measured under the memory governor (from 2026-08-17): the original jax
  implementation with no benchmark-code changes; rows that previously
  panicked or were guard-killed run under the no-panic contract.
- ᴾ²⁷ (0.11.4 column) = re-measured on the 2026-08-16 flush-pressure build
  (notes/cpp-p27-flush-pressure.md) rather than the release-gate run.
- ᵛ (row 15) = a timing cell; before 2026-08-18 the row produced wrong
  output (MLX's dropped command-buffer fence, fixed in the vendored MLX,
  notes/mlx-patch-diagnosis.md) and its earlier cells were not timings.
