# metaljax progress: one row per release, alpha and campaign checkpoint

Oldest first; the date is the tag's commit date (checkpoints: the run date). Every cell is a number
somebody measured and recorded, except ᵈ and the suite skipped column (both derived here from
committed or logged raw data); the source of every cell is in
[`notes/progress-sources.md`](notes/progress-sources.md). **n/r** = not recorded. Superscripts flag
cells that do not compare with other rows (legend below). A release row is filled from what
was recorded for that release (its gate where it had one; superscripts mark cells taken from
elsewhere); an alpha row (from 0.12.0a1) from the lighter alpha check, measured on the alpha's own
binary before its upload.

**Columns.**
- **date**, **version / checkpoint**: the release, the alpha, or a campaign checkpoint between
  releases (named by what was measured).
- **commit · binary**: the git commit the row's code comes from, then the plugin binary that was
  measured (a frozen file's name, or the first 8 hex digits of its sha256). When a column was
  measured on another commit, the cell says which.
- **jax tree**: which checkout of jax's own test suite ran (the pinned release tree from 0.11.0).
- **suite files / passed / failed / skipped / errors**: that suite on Metal: test files run, then
  tests passed, failed and skipped, and collection or setup errors.
- **tests/**: this repository's pytest suite (Metal against the CPU backend), as passed / xfailed
  (expected failures) / failed.
- **contract execute / ingest**: the plugin's two differential suites,
  `plugin-native/execute_test.py` and `ingest_test.py` (pass = rc 0, "all cases match the CPU
  backend" / "0 failed"; a failure is named).
- **texmo correctness**: whole-model training correctness against jax-CPU, configs ok / configs
  run.
- **P1 texmo speed**: the texmo performance sweep, as how many times faster than a fixed anchor
  sweep (geomean; > 1 = faster; definition in the legend).
- **P2 row 2 ms/tok**, **P3 row 18 ms/step**: two model rows of `models.md`, gemma4-12B bf16 decode
  (milliseconds per token) and a LoRA gemma4-E2B training step (milliseconds per step); lower is
  better.
- **known failures / gaps**: the failing-test list or the missing features recorded for the row,
  and where they are listed.

| date | version / checkpoint | commit · binary | jax tree | suite files | suite passed | suite failed | suite skipped (pytest) | suite errors | tests/ pass / xfail / fail | contract execute / ingest | texmo correctness | P1 texmo speed | P2 row 2 ms/tok | P3 row 18 ms/step | known failures / gaps (where listed) |
|---|---|---|---|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|---|
| 2026-07-24 | 0.1.0 | 2bffa57 | none | n/r | n/r | n/r | n/r | n/r | 131 / – / – ˢᶜ | n/r | n/r | n/r | n/r | n/r | argmax/argmin reduce, sort, partial-window scatter (CLAUDE.md roadmap item 5) |
| 2026-07-24 | 0.1.1 | e380cdf | none | n/r | n/r | n/r | n/r | n/r | n/r | n/r | n/r | n/r | n/r | n/r | n/r |
| 2026-07-25 | 0.2.0 | 0869b47 | none | n/r | n/r | n/r | n/r | n/r | n/r | n/r | n/r | n/r | n/r | n/r | n/r |
| 2026-07-25 | 0.2.1 | 4c4b06f | none | n/r | n/r | n/r | n/r | n/r | n/r | n/r | n/r | n/r | n/r | n/r | n/r |
| 2026-07-25 | 0.2.2 | c2bcfce | none | n/r | n/r | n/r | n/r | n/r | n/r | n/r | n/r | n/r | n/r | n/r | n/r |
| 2026-07-26 | 0.3.0 | ae81098 | none | n/r | n/r | n/r | n/r | n/r | n/r | n/r | 104/104 ᵗ | n/r | n/r | n/r | n/r |
| 2026-07-26 | 0.3.1 | 49a72e4 | none | n/r | n/r | n/r | n/r | n/r | n/r | n/r | n/r | n/r | n/r | n/r | n/r |
| 2026-07-27 | 0.3.2 | 2beb2cf | none | n/r | n/r | n/r | n/r | n/r | n/r | n/r | n/r | n/r | n/r | n/r | n/r |
| 2026-07-27 | 0.4.0 | 269f00b · suite on c76a99f (pre-tag; 269f00b fixes ~149) | HEAD clone ᴴ | 164 | 26,937 ᴴ | 1,266 ᴴ | n/r ᵒ | n/r | n/r | n/r | 104/104 ᵗ | n/r | n/r | n/r | 1,266 by bucket (notes/jax-test-suite-2026-07.md) |
| 2026-07-27 | 0.4.1 | 70cb7a0 | HEAD clone ᴴ | 164 | 27,304 ᴴ | 898 ᴴ | n/r ᵒ | n/r | n/r | n/r | 104/104 ᵗ | n/r | n/r | n/r | same note |
| 2026-07-28 | 0.4.2 | 54d47aa | HEAD clone ᴴ | n/r | 27,779 ᴴ | 418 ᴴ | n/r ᵒ | n/r | n/r | n/r | 104/104 ᵗ | n/r | n/r | n/r | 418 dispositioned (same note) |
| 2026-07-28 | 0.4.3 | 1f8fc44 | none | n/r | n/r | n/r | n/r | n/r | 199 / – / – ˢᶜ | n/r | 104/104 ᵗ | n/r | n/r | n/r | n/r |
| 2026-07-29 | 0.4.4 | 2e2d5e4 | none | n/r | n/r | n/r | n/r | n/r | 200 / – / – ˢ | n/r | 104/104 ᵗ | n/r | n/r | n/r | n/r |
| 2026-07-31 | 0.11.0 | d6926f5 · suite on 725bd84, tests/ + texmo on 7698af4 | jax-v0.11.0 | n/r | 27,649 | 130 | n/r | n/r | 300 / – / 0 ˢᶜ | n/r | 104/104 ᵗᶜ | n/r | n/r | n/r | 130 ids (notes/data/pinned-0.11.0-failures.txt) |
| 2026-08-01 | 0.11.1 | ff2c5d1 · tests/ + texmo on 7421026 | jax-v0.11.0 | n/r | n/r | n/r | n/r | n/r | 303 / – / 0 ˢᶜ | n/r | 104/104 ᵗᶜ | n/r | n/r | n/r | n/r |
| 2026-08-03 | 0.11.2 | c61e3a7 · tests/ + texmo on 52b90a2 | jax-v0.11.0 | n/r | n/r | n/r | n/r | n/r | 323 / – / 0 ˢᶜ | n/r | 96 + 8 known / 104 ᵗᶜ | 1.008 ᵃ | 97.1 | 407 | n/r |
| 2026-08-05 | 0.11.3 | dc101a1 · gated 0012813 | jax-v0.11.0 | 164 | 28,067 | 132 | 6,925 | 35 | n/r | n/r | 104/104 ᵗ | 1.0016 ᵃ | 92.5 | 535.1 ˡ | 132 incl. 2 wrong-value sparse ids (pinned-0.11.3-failures.txt) |
| 2026-08-16 | 0.11.4 (TestPyPI only, burned) | da621c6 · frozen-rc-ed355691 (tree d58c43e) | jax-v0.11.0 | 164 | 28,068 | 129 | 6,927 | 35 | 1,187 / 0 / 71 ˢ | pass / pass | 106/106 | 1.0724 ᵃᵈ | 98.6 | 394.7 | 129 ids (p12-14-native-failures.txt minus 13 fixed) |
| 2026-08-18 | 0.11.5 | 741a160 · frozen-vendor-d651add3 | jax-v0.11.0 | 164 | 28,073 | 129 | 6,928 | 35 | 1,048 / 0 / 5 ˢᵏ | pass / pass | 106/106 | 1.0668 ᵃ | 92.3 | 370.7 | 129 ids (notes/parity-whitelist-report.md) |
| 2026-08-28 | 0.11.6 | bd05bae · frozen-0.11.6-dde2d668 | jax-v0.11.0 | 164 | 28,073 | 129 | 6,928 | 35 | 485 / 1 / 0 | pass / pass | 106/106 | 1.0348 | 92.1 | 369.2 | 129 ids (pinned-0.11.6-failures.txt) |
| 2026-09-01 | 0.11.7 | 38823d6 · c0ed1a10 | jax-v0.11.0 | 164 | 28,073 | 129 | 6,928 | 35 | n/r | n/r | 106/106 | 1.0421 | 57.3 | 362.1 | same 129 |
| 2026-09-23 | 0.11.8 | ec39b48 · e2ffcc75 | jax-v0.11.2 | 163 | 28,679 | 135 | 6,905 | 35 | 559 / 1 / 0 | pass / pass | 106/106 | 1.1149 | 56.2 | 126.1 | 135 ids (pinned-0.11.2-failures.txt) |
| 2026-09-28 | 0.11.9 | 7546eb9 · c8577cab | jax-v0.11.2 | 163 | 28,679 | 135 | 6,905 | 35 | 559 / 1 / 0 | pass / pass | 106/106 | 1.1392 | 58.1 | 115.1 | 135 ids; model row 20 excluded |
| 2026-10-28 | jax 0.12 move, first run: the 0.11.9 binary on jax 0.12.0.1 | 7546eb9 · c8577cab | jax-v0.12.0.1 | 163 | 29,486 | 185 | 7,085 | 35 | 559 / 1 / 0 | **5 FAIL** (ragged decode ×5) / pass | 106/106 | n/r | n/r | n/r | 185 ids: 54 new upstream tests; ragged_dot fast path lost (`~/.cache/metaljax-bench/logs/jax0120/plan.md`:12-25) |
| 2026-11-11 | campaign main (tests/, contract, texmo on 11-09) | fdc702f · merge12-0a7110e4 | jax-v0.12.0.1 | 163 | 29,571 | 129 | 7,098 | 35 | 4,271 / 109 / 0 | pass / pass | 106/106 | n/r | n/r | n/r | 129 ids (notes/gap-vs-jax-0.12.0.1-2026-11-11.md) |
| 2026-11-21 | main before the MLX update | 2213e9a · merge16-0d61e669 | jax-v0.12.0.1 | n/r | n/r | n/r | n/r | n/r | 4,684 / 113 / 0 | pass / pass | 106/106 | n/r | n/r | n/r | no whole-suite run on this binary: 40 per-file runs (merges 14-16) cover 32 distinct files; 131 files last ran on merge12. Draft whitelist: 128 ids + 35 ERROR entries = the 11-11 set minus 1 id that passed in those reruns (notes/data/pinned-0.12.0.1-failures.txt, committed in 2b9cc57) |
| 2026-11-21 | MLX-update arm R7 (the validated arm of 4e01ed2) | 2213e9a + staged MLX v0.32.4 fork · R7-1cf85765 | jax-v0.12.0.1 | 163 | 29,575 | 126 | 7,097 | 35 | 5,900 / 134 / 0 | pass (3 runs) / pass | 106/106 | n/r | n/r | n/r | 126 = draft whitelist minus the 2 sparse spdot ids |
| 2026-11-22 | **0.12.0a1** | 82ba37a · 0120a1-2efd079f | jax-v0.12.0.1 | 164 | 29,582 | 126 | 7,097 | 35 | 5,918 / 140 / 0 | pass / pass | 106/106 | 1.1506 | 56.2 ᵖ | 112.8 ᵖ | 126 ids + 35 ERROR (jax_suite.md); new vs whitelist 0, now passing 2. Found by this run: the first calls in a process take 1.6–2.1× as long as on the 0.11.9 plugin on model rows 2, 4, 16 and 18 (then the README's *Known costs*; now [CHANGELOG.md](CHANGELOG.md#0120), 0.12.0) |
| 2026-11-26 | 0.12.0 | 27c6812 · 0120rc2-07ccf7b6 | jax-v0.12.0.1 | 164 | 29,582 | 126 | 7,097 | 35 | 5,930 / 140 / 0 | pass / pass | 106/106 | 1.1783 ᵐ | 57.9 ᵐ | 116.5 ᵐ | 126 ids + 35 ERROR (jax_suite.md); new vs whitelist 0, now passing 2 (on the draft list the gate judged against; the list regenerated from this run, without them, was committed 2026-11-29). Model row 10 (DeepSeek-V2-Lite) decodes 2.1× slower than at 0.11.9 and its RNG-presplit cell has no number, and rows 15 and 10 peak higher in memory (row 15 64-80 GiB against 53, row 10 91-107 against 83-87): regressions under release rule 2, released over on Oleg's answer of 2026-11-27; row 20 excluded (notes/release-gates-0.12.0.md) |
| 2026-11-30 | jax 0.12.1 move, first run: the 0.12.0 binary on jax 0.12.1 | 27c6812 · 0120rc2-07ccf7b6 | jax-v0.12.1 | 169 | 28,658 | 2,274 | 7,753 | 35 | 5,812 / 136 / 122 | n/r | n/r | n/r | n/r | n/r | the 161 known entries all still fail or error; 2,148 new failures: 2,137 are `stablehlo.fma`, which jax 0.12.1 emits (through `jax.random.normal` and the special functions) and jaxlib cannot serialize down to the binary's VHLO 1.22; 5 SerializeExecutable (new aot tests), 2 f64, 2 export platform lists, 1 inliner, 1 wrong value (a uint32 gather index ≥ 2^31 in clip mode); CPU fails none of the 2,148. tests/: 116 of the 122 are places where jax's CPU reference itself changed (110 one subnormal-divisor fold). 2,180 tests added upstream, 300 removed (`~/.cache/metaljax-bench/logs/jax0121/first-contact/first-contact.md`) |

**Legend.** Paths under `~/.cache/metaljax-bench/logs/` are the maintainer machine's run logs, not
part of the repository.
- **jax tree.** ᴴ 0.4.0-0.4.2 ran the jax HEAD clone (0.11-era), not a release tree. Pinned trees:
  jax-v0.11.0 (164 files) to 0.11.7, jax-v0.11.2 (163) for 0.11.8-0.11.9, jax-v0.12.0.1 (163
  top-level) from 2026-10-28; from a1 the runner also runs `third_party/` (1 file, 7 tests): 164
  files, +7 passed. passed / failed compare only within one tree.
- **suite skipped (pytest)** = pytest's own final-line count summed over the per-file logs, recounted for
  0.11.3-R7 (`~/.cache/metaljax-bench/logs/jax0120/alpha/recount/recount_pytest.py`; passed / failed / errors reproduce the recorded cells
  exactly). The old runner dropped every file whose only outcome was "N skipped" (24-26 files,
  712-785 tests); its figures: 0.11.3 6,158 · 0.11.4 6,160 · 0.11.5-0.11.7 6,161 · 0.11.8-0.11.9
  6,120 · 10-28 6,373 · 11-11 6,386 · R7 6,385. ᵒ logs gone, and the 0.4.x runs used a
  scratchpad runner (scripts/run_jax_tests.py was first committed in fcb1b4c, 2026-07-30) whose skip accounting is
  unknown: 0.4.0 reported 6,957, 0.4.1 / 0.4.2 6,191. The 766 drop between them matches the 767
  skips of the skip-only files (0.11.3 tree), so 0.4.0 probably counted those files and 0.4.1 /
  0.4.2 probably did not.
- ⁱ a file whose log lacks pytest's final line (run_jax_tests.py complete=0) contributes 0;
  jax_suite.md lists it as INCOMPLETE.
- **tests/** = passed / xfailed / failed; – = the record gives no split. ˢ the Stage-1-era suite
  (through 0.11.5 its "native leg" mostly ran the Python engine in-process, CLAUDE.md roadmap item 23).
  0.11.4 = the native leg on the shipped binary (71 = Stage-1 counter tests; the Stage-1 leg read
  1,258 / 0). ᵏ 205 deselected, which include 0.11.4's 71 Stage-1 counter tests, so not
  comparable with 0.11.4's cell. The same binary undeselected read 1,182 / 0 / 76 = 71 + the 5
  (`~/.cache/metaljax-bench/logs/regate-0.11.5/texmo-tests/rg3-tests-native.log`). The 5 = command-buffer canaries, failing
  because the vendored fix removed their bug; deleted in the tag commit 741a160, so the shipped
  tree would read 1,048 / 0 / 0 (not run). The case list grows every row (R7 adds 1,237
  tests). From a1 the report lists xfail ids added / removed.
- ᶜ from a commit message on code that differs from the tag only in the version line (0.11.2: plus
  model-bench harness scripts; 0.1.0, 0.4.3: the tag commit itself).
- **contract** compares only as pass / fail (the case list grows).
- **texmo correctness.** ᵗ = Stage-1 `texmo_check.py`, 104 configs (0.11.2: 96 ok + 8 known, run by an
  agent in a worktree). 106/106 = `plugin-native/texmo_gate.py` on the native plugin, from 0.11.4.
- **P1** = geomean of anchor ms/step ÷ new ms/step (>1 = faster). Unmarked (0.11.6-0.11.9, a1; 0.12.0 is marked ᵐ for its OS only): 223
  configs, `bench_texmo_pjrt.py` 256-step chunks, HEADLINE of `texmo_topconfs_compare.py` against
  `notes/data/topconfs16k-metal-2026-08-22.jsonl`. ᵃ 163 configs against the previous sweep: 0.11.2
  vs the 0.11.1+fixes dev sweep and 0.11.3 vs 0.11.2's (`texmo_topconfs.py`, Stage-1 route,
  256-step chunks); 0.11.4 and 0.11.5 vs 0.11.3's (`bench_texmo_pjrt.py`, PJRT route, 64-step
  chunks, geomean as `analyse_regate.py`). ᵈ derived here from the RC's committed per-config data.
- **P2 / P3** = models.md rows 2 and 18 (gemma4-12B bf16 warm decode; LoRA gemma4-E2B train step),
  each from its release's gate on the release binary, in battery context. ˡ same configuration as
  0.11.2's 407 (seq 256, rank 4, 1,873,920 trainable): a recorded +31 % regression on the 0.11.3
  binary, which models.md's 0.11.3 column hides by carrying 407.
- ᵖ from 0.12.0a1: P2 / P3 come from the 5-row alpha panel (`~/.cache/metaljax-bench/logs/jax0120/alpha/alpha-procedure.md` §2), in one session
  with the paired arm, not from the 20-row release battery (the FIRST alpha-arm reading; a re-run
  goes in the report, never in the cell). The 0.11.9 battery read rows 3 / 6 / 18 1.2-13.6 % slower
  than standalone (notes/release-gates-0.11.9.md:101-103), so an alpha cell can look faster than a
  recorded one by context alone.
- **Venv jax** (P1-P3): 0.11.0 to 0.11.7, 0.11.2 for 0.11.8-0.11.9, 0.12.0.1 from a1, so a1's step
  mixes jax-side and plugin-side causes (the same file's §2: the paired arm).
- ᵐ a timing measured on macOS 27.2.1 (26B131); every earlier row ran on macOS 26 (0.11.9 and a1
  on 26.6.2), so the step from 0.11.9 or a1 to 0.12.0 mixes the OS with the plugin and jax. Every
  cell of the 0.12.0 row ran on macOS 27.2.1; the mark sits on the timings (P1-P3), the cells an OS
  change can move by itself, and not on the test counts, which compare as before. 0.12.0's
  P2 / P3 are battery cells from its release gate, like 0.11.9's, not alpha-panel readings (ᵖ).
