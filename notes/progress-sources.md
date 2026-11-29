# Sources for every non-empty cell of [PROGRESS.md](../PROGRESS.md)

Abbreviations: `R` = the repository root (this file is `R/notes/progress-sources.md`; on the
maintainer machine R = /Users/oleg/metaljax), `B` = /Users/oleg/.cache/metaljax-bench/logs,
`J` = /Users/oleg/.cache/metaljax-bench/logs/jax0120, `A` = J/alpha (B, J and A are run logs on that
machine, not part of the repository). "file:N" = line N. `R/CLAUDE.md:N` is line N of CLAUDE.md
at commit 2213e9a (`git show 2213e9a:CLAUDE.md`); the roadmap item named beside it is the stable
reference. Reads were made on 2026-11-21/22 (the 0.12.0 section on 2026-11-26). Nothing was re-measured: every value was copied from the file named, or
recomputed from committed / logged raw data by the script named (marked so).

## Columns that every release row shares

- **date, commit.** `git -C R tag -l` with `git log -1 --format='%h %ad' --date=short <tag>`
  for each tag. Output: v0.1.0 2bffa57 07-24, v0.1.1 e380cdf 07-24, v0.2.0 0869b47 07-25,
  v0.2.1 4c4b06f 07-25, v0.2.2 c2bcfce 07-25, v0.3 ae81098 07-26, v0.3.1 49a72e4 07-26,
  v0.3.2 2beb2cf 07-27, v0.4.0 269f00b 07-27, v0.4.1 70cb7a0 07-27, v0.4.2 54d47aa 07-28,
  v0.4.3 1f8fc44 07-28, v0.4.4 2e2d5e4 07-29, v0.11.0 d6926f5 07-31, v0.11.1 ff2c5d1 08-01,
  v0.11.2 c61e3a7 08-03, v0.11.3 dc101a1 08-05, v0.11.5 741a160 08-18, v0.11.6 bd05bae 08-28,
  v0.11.7 38823d6 09-01, v0.11.8 ec39b48 09-23, v0.11.9 7546eb9 09-28. There is no v0.11.4 tag.
  0.11.4 comes from `git log`: da621c6 (2026-08-16, "0.11.4: version bump + models.md column")
  and a89ad70 ("version 0.11.5 (0.11.4 burned on TestPyPI, predates P24-P27)").
- **"jax tree = none" (0.1.0-0.4.4 rows without a suite run).** No pinned suite existed; the
  pyproject at every tag says `jax>=0.11,<0.12` (`git show <tag>:pyproject.toml`).
- **skipped (pytest), recomputed.** `python3 A/recount/recount_pytest.py` (output
  A/recount/recount_pytest.out; it extends the round-2 checker's check2-numbers/recount_skips.py).
  For every gate's per-file log directory it sums pytest's own final line ("N passed, M skipped ...
  in S s") over all files: 0 files without a final line in every directory, and passed / failed /
  errors equal the recorded cells in all ten rows (MATCH). pytest's skipped minus the old runner's
  skipped equals, exactly, the skips of the files whose final line says only "N skipped" (the files
  the old runner's parser ignored). Directories and results:

  | row | per-file logs | files | skip-only files | pytest skipped | old runner |
  |---|---|---:|---:|---:|---:|
  | 0.11.3 | B/release-gate/2026-08-05/jaxtests | 164 | 26 | 6,925 | 6,158 |
  | 0.11.4 | B/rc-gates-2026-08-16/jax-suite/jaxtests | 164 | 26 | 6,927 | 6,160 |
  | 0.11.5 | B/regate-0.11.5/jax-suite/jaxtests | 164 | 26 | 6,928 | 6,161 |
  | 0.11.6 | B/gate-0.11.6/jax-suite/jaxtests | 164 | 26 | 6,928 | 6,161 |
  | 0.11.7 | B/gate-0.11.7/jax-suite/jaxtests | 164 | 26 | 6,928 | 6,161 |
  | 0.11.8 | B/release-gate/2026-09-23c/jaxtests | 163 | 25 | 6,905 | 6,120 |
  | 0.11.9 | B/release-gate/2026-09-27/jaxtests | 163 | 25 | 6,905 | 6,120 |
  | 10-28 | J/jaxtests | 163 | 24 | 7,085 | 6,373 |
  | 11-11 | J/gap-1111/suite-m12 | 163 | 24 | 7,098 | 6,386 |
  | R7 | J/revendor/val/jaxsuite-R7 | 163 | 24 | 7,097 | 6,385 |

  No per-file logs exist for 0.11.0 or the 0.4.x runs (`find B -name lax_numpy_test.log`: the
  oldest directory is 2026-08-05), so 0.4.0-0.4.2 keep only the figure their scratchpad runner
  reported (ᵒ, in the legend: skip accounting unknown; scripts/run_jax_tests.py was first committed
  in fcb1b4c, 2026-07-30) and 0.11.0's skipped stays n/r. The new runner (gatetools `scripts/run_jax_tests.py`,
  "Accounting (fixed 2026-11-21)") takes every count from the same final line, so the a1 cell is
  comparable with the recounted ones; it also runs `third_party/` (+1 file, 7 tests).
- **P2 / P3 (0.11.2, 0.11.5-0.11.9).** R/models.md:19 (row 2) and R/models.md:35 (row 18), the
  release columns 0.11.2 and 0.11.5 ... 0.11.9. The 0.11.9 cells match
  B/release-gate/2026-09-27/final_run.jsonl:1 (`decode_ms_tok` 58.1) and :19 (`step_ms`
  115.137...). 0.11.2: `git show c61e3a7:benchmarks/models.md`:12 header "**0.11.2 gate**
  (2026-08-03)", row 2 = 97.1, row 18 = 407. 0.11.3 and 0.11.4 are NOT read from models.md (see
  their rows and the record errors below). All are battery-context readings (the 0.11.9 gate
  measured rows 3 / 6 / 18 at 31.2 / 39.2 / 115.1 in sequence against 28.2 / 34.5 / 113.7
  standalone, R/notes/release-gates-0.11.9.md:101-103).
- **0.11.1 P2 / P3 = n/r.** models.md's leftmost column (101 / 417) is headed "0.11.1+fixes
  (2026-08-02)¹" (`git show c61e3a7:benchmarks/models.md`:12), footnote ¹ (:35): "pre-buffer-fix
  era, mixed command-buffer caps; raw data lost to the panic reboots — values from STATUS
  history". That is a dev build after the v0.11.1 tag (ff2c5d1, 2026-08-01), not the release
  binary, so it is not used.
- **contract column.** Per row below; "pass" = execute_test rc 0 / "all cases match the CPU
  backend" and ingest_test "0 failed".
- **ᶜ cells (commit messages).** `git log -1 --format=%b <commit>`; code delta to the tag from
  `git diff --stat <commit> <tag> -- src plugin native tests plugin-native scripts hatch_build.py
  pyproject.toml`:
  - 0.1.0: 2bffa57 (the v0.1.0 tag commit) body line 14 "131 tests pass on 3.14." (no split);
  - 0.4.3: 1f8fc44 (the v0.4.3 tag commit) body line 23 "pytest 199" (no split);
  - 0.11.0: 7698af4 (2026-07-31 19:00) line 13 "Gate: texmo_check 104/104; pytest 300/300";
    delta to v0.11.0 = pyproject.toml and src/metaljax/__init__.py version lines only;
  - 0.11.1: 7421026 lines 32-34 "pytest 303/303 ... texmo_check 104/104 (96 on the suite CSV + 8
    raw_fold rows via name translation ...)"; delta = the version lines only;
  - 0.11.2: 52b90a2 line 19 "pytest 323/323; texmo gate 96+8-known (agent, worktree)"; delta = the
    version lines plus scripts/model_bench harness files (README_llamacpp.md,
    README_torch_extra.md, adapter_llamacpp.py, adapter_torch_mps.py, compare_tokens.py,
    final_run.sh), none of which is on the plugin's execute path.
  "N/N" is read as N passed / 0 failed; none of these messages separates xfails (–).
- **models.md record errors (pre-existing, flagged, not used).**
  1. 0.11.4 column: da621c6 wrote row 2 = 98.8 and row 18 = 394.7
     (`git show da621c6:benchmarks/models.md`:12, :28); 00fba0f ("P27: pressure-aware flush trim",
     committed after the 0.11.4 upload) overwrote them with 92.9 ᴾ²⁷ and 360.2 ᴾ²⁷: numbers from
     later code under the 0.11.4 heading (a89ad70: "0.11.4 burned on TestPyPI, predates P24-P27").
  2. 0.11.3 column, row 18: R/models.md:35 reads 407, carried from 0.11.2 (`git show
     7b6151d:benchmarks/models.md`:31 "(407)", parentheses later stripped by 1147467). The 0.11.3
     gate measured 535.1 on the identical configuration (row 0.11.3 below), so the column hides a
     recorded +31 % regression; 7b6151d's subject "every re-measured row improved or held" is true
     only because row 18 was not presented as re-measured.

## Per row

**0.1.0.** Known missing: R/CLAUDE.md:179 ("Remaining coverage gaps: argmax/argmin multi-result
reduce (sampling path), sort, partial-window scatter"), roadmap item 5, written before item 6 =
v0.1.0. tests/: ᶜ above.

**0.3.0.** texmo: R/CLAUDE.md:285 ("104/104 x3 runs", roadmap item 12 = v0.3.0, R/CLAUDE.md:265).

**0.4.0.** R/notes/jax-test-suite-2026-07.md:110-114 ("0.4.0 final (2026-07-27 evening)", "Full
164-file rerun ... 26,937 passed / 1,266 failed / 6,957 skipped", "texmo gate 104/104"). HEAD
clone: :3-4. **Measured commit:** `git log -S'0.4.0 final' -- notes/jax-test-suite-2026-07.md`
gives c76a99f (2026-07-27 16:33, "docs: final 0.4 suite numbers (95.4%)"), a docs-only commit
whose code is its parent e588628's (16:11, version 0.4.0). `git log c76a99f..v0.4.0` = 269f00b
(20:07), the tag commit, which fixes the windowed-scatter size-1-window transpose ("ValueError
across ~149 tests: vmapped scatters, dynamic_update_slice batching rules"), reduce_window guards
and complex iota (src/metaljax/ops/{elementwise,gather,reduction}.py, 10 lines). So the suite
numbers predate the tag by those fixes; the annotated tag v0.4.0 is dated 20:16. The records
disagree on where the fix belongs: R/CLAUDE.md:337-338 lists it as "Crash fixes over released
0.4.0" (roadmap item 16, v0.4.1), while the v0.4.0 tag contains it.

**0.4.1.** jax-test-suite-2026-07.md:147-150 ("0.4.1 final (2026-07-28)", "Full 164-file rerun:
27,304 passed / 898 failed / 6,191 skipped", "texmo gate 104/104"). `git log -S'0.4.1 final'`
= 70cb7a0 (2026-07-27 23:13), which is the v0.4.1 tag commit itself: the measured code is at most
the tag commit. The heading's date is a day ahead of the commit that wrote it.

**0.4.2.** jax-test-suite-2026-07.md:214-217 ("0.4.2 final (2026-07-29)", "27,779 passed / 418
failed / 6,191 skipped", "texmo gate 104/104"); R/CLAUDE.md:356-357 repeats it. `git log
-S'0.4.2 final'` = 54d47aa (2026-07-28 19:51), the v0.4.2 tag commit: measured code at most the
tag commit; heading again a day ahead. The file count is not stated for this run, hence n/r.

**0.4.3.** texmo: R/CLAUDE.md:399 (item 18 = v0.4.3, :381). tests/: ᶜ above (1f8fc44).

**0.4.4.** R/CLAUDE.md:421 ("104/104, 200 pytest"; item 19 = v0.4.4, :403). No split.

**0.11.0.** Suite: R/notes/data/pinned-0.11.0-failures.txt:1-3 ("Sequential run, 2026-07-31, tree
725bd84", "TOTAL: 27,649 passed / 130 failed"); also R/notes/jax-test-suite-2026-07.md:224-225.
Known missing: the same file's 130 ids, classified at :5-9. tests/ and texmo: ᶜ above (7698af4).
P2 n/r: `git show v0.11.0:README.md`:339 records gemma-4-12B-it bf16 metaljax **189** ms/tok, but
from the pre-model_bench Gemma harness (`git ls-tree -r v0.11.0 | grep -c model_bench` = 0), so it
is not a row-2 cell; noted here only.

**0.11.1.** tests/ and texmo: ᶜ above (7421026).

**0.11.2.** tests/ and texmo: ᶜ above (52b90a2; the texmo run was an agent's, in a worktree; the
8 "known" are not itemized in the message). P1 1.008 ᵃ: R/benchmarks/texmo.md:12 ("2026-08-03 |
0.11.2 release gate (ops=800) | 1.008² | ... | notes/data/texmo-topconfs-final.jsonl"), the
ledger's "geomean vs prev" against its :11 row, the 0.11.1+fixes dev sweep of 2026-08-02
(notes/data/texmo-topconfs-2026-08-02{,b}.jsonl, "256-step chunks"); footnote ² (:21-22): CPU
control drifted +2.2 %. Route: `scripts/texmo_topconfs.py` (Stage-1 engine, `BENCH_CHUNK = 256`,
`git show v0.11.3:scripts/texmo_topconfs.py`:64), 163 configs, main .venv jax 0.11.0.

**0.11.3.** R/notes/data/release-gate-0.11.3-summary.md:3 (tree `0012813` +1 dirty file), :23
(164 test files), :24 (28,067 / 132 / 6,158 old-runner skipped / 35 collection errors; pytest
skipped 6,925 recomputed above), :52 (texmo_check 104 ok), :53-54 (perf sweep `texmo_topconfs.py`,
geomean 1.0016x vs texmo-topconfs-final.jsonl, 163 configs, "old/new, >1 = faster"). That anchor
is the 0.11.2 gate sweep (`git log` on it: 9a3ed21 "notes/data: texmo topconfs release-gate run
(0.11.2 anchor raw data)"). Raw: B/release-gate/2026-08-05/texmo_compare.log:4.
P2 92.5: :84 and :107 ("row 2 gemma4-12B: 92.5").
**P3 535.1 ˡ.** :100 ("| 18 | LoRA E2B (ms/step) | — | 535.1 | — | NEW (was blocked) |") and :113;
raw R/notes/data/model-bench-0.11.3.jsonl:17 (`lora-gemma4-e2b`, metaljax, 2026-08-05, step_ms
535.05, samples 532.3-535.8 after the 2,419.8 compile step). It is **the same configuration** as
0.11.2's: R/notes/data/model-bench-0.11.2-final.jsonl:17 (2026-08-03, step_ms 407.44, samples
404.9-408.6 plus 422.9 and 501.7, after the 2,091.0 compile step) has the same model, seq_len 256, lora_rank 4, batch 1 and 1,873,920
trainable parameters. So 535.1 is a steady, recorded +31 % regression on the 0.11.3 binary. "NEW
(was blocked)" compares only against the summary's own reference column "0.11.3-dev (2026-08-04)"
(header :81), not against 0.11.2. models.md hid it (record error 2 above). 0.11.4's RC gate read
394.7 again, so the regression did not survive into 0.11.4 (which change cured it is not recorded).
Contract: no execute/ingest record in the summary (grep), hence n/r. Known missing:
R/notes/data/pinned-0.11.3-failures.txt (146 lines; header :1-3), and the 2 tracked-open ids in
`git log -1 v0.11.3` ("The 2 sparse spdot_general tests are recorded tracked-open ... (wrong
values)"). That gate's overall verdict was FAIL on those 2 new ids (summary :3, :12); 0.11.3
shipped with them tracked-open per Oleg.

**0.11.4.** The binary is the RC gate's: `git diff --stat d58c43e da621c6` touches only
benchmarks/models.md, notes/rc-gates-2026-08-16.md and pyproject.toml (the version), so the RC
binary built from tree d58c43e is the 0.11.4 wheel's plugin; da621c6's message: "Wheel published
to TestPyPI and verified from a fresh venv (native plugin serves ... engine never imported)". From
R/notes/rc-gates-2026-08-16.md:
- binary: :8-12 (tree `d58c43e`, `frozen-rc-ed355691.dylib`, verified byte-identical to the
  tree's build);
- suite: :255-260 (164 of 164 files, `--jobs 1`), :264-267 (28,068 passed / 129 failed / 6,160
  old-runner skipped / 35 collection errors); pytest skipped 6,927 recomputed above; known
  missing :270-280 (diffed against notes/data/p12-14-native-failures.txt, 142 reviewed ids, 13
  newly passing → 129, 0 new);
- **tests/ = the native leg**, :303 "1187 passed, 71 failed" with `METALJAX_PLUGIN_PATH` = the
  frozen RC dylib (raw B/rc-gates-2026-08-16/gate4-tests-native.log, last line "71 failed, 1187
  passed"; no xfails). That is the row's binary, the one published to TestPyPI; :99 says the gated
  dylib "travels with the native wheel only". The 71 are itemized at :308-317 (tests/test_moe.py
  28, test_qmm.py 26, test_qmm_mxfp4.py 16, test_engine_gc.py 1: Stage-1 Python counters and the
  Python engine's GC). The default **Stage-1 trampoline** leg, :302 "1258 passed, 0 failed"
  (gate4-tests-stage1.log), which the report called "the release number", measures the Python
  engine, not this binary: legend only. 0.11.5's cell is the native leg too, but with 205 tests deselected, the 71 among them; its undeselected native run read 1,182 passed / 76 failed (B/regate-0.11.5/texmo-tests/rg3-tests-native.log, last line).
- contract: :333 (`execute_test.py` "all cases match the CPU backend (rc=0)"), :334
  (`ingest_test.py` "0 failed (8 of 8)");
- texmo: :245 (`plugin-native/texmo_gate.py` on the frozen RC dylib: "106 ok ... 0 FAIL, 0
  error, of 106"); :246 the Stage-1 texmo_check, also 106 ok;
- P2 98.6: :148 (row 2, column "RC native"); P3 394.7: :43 (row 18, column "RC native", header :38);
- **P1 1.0724 ᵃᵈ, derived.** `python3 A/check2-numbers/p1_0114.py` (re-run 2026-11-22: "n 163
  geomean anchor/new 1.0724 median 1.0425"): R/notes/data/p23-dispatch-2026-08-16.csv rows with
  suite=topconfs, column native_ms (the RC binary frozen-rc-ed355691, PJRT route, 64-step chunks:
  R/benchmarks/texmo.md:46-55 footnote ⁶, R/notes/cpp-p23-dispatch.md:129) against
  R/notes/data/texmo-topconfs-2026-08-05.jsonl `metal_ms_step` (the 0.11.3 gate sweep), geomean of
  anchor/new: exactly the definition analyse_regate.py uses for 0.11.5's cell. Recorded neighbours
  agree: rc-gates :444 "both stacks vs the 0.11.3 anchor 1.07x faster" (P22) and texmo.md footnote
  ⁵ "1.073x". The gate's own top_confs line :441 (1.0016, native / Stage 1 on P23) is a pairing,
  not anchor/new, and is not used. Note: 0.11.5's 1.0668 against the same anchor is 0.5 % below
  this (different runs; within run-to-run spread, not attributed).
- commit · date: `git log -1 da621c6` (2026-08-16, "0.11.4: version bump + models.md column").

**0.11.5.** Binary and tree: R/notes/release-gates-0.11.5.md:47-48 (`frozen-vendor-d651add3`,
tree `29bb8eb`). Suite: :55 (164 files, 28,073 / 129) and B/regate-0.11.5/jax-suite/jax_suite.md:4
(6,161 old-runner skipped / 35 collection errors); pytest skipped 6,928 recomputed above.
**tests/ 1,048 / 0 / 5 ᵏ:** :56 ("1048 / 5 / 205-deselected vs banked 1053 / 0 / 205; the ONLY
delta was the 5 command-buffer corruption canaries, which failed because the vendored fix removed
the bug they detect"); raw B/regate-0.11.5/texmo-tests/rg3-tests-native-deselected.log last line
"5 failed, 1048 passed, 205 deselected" (no xfails). The v0.11.5 tag commit 741a160 is "Remove the
5 command-buffer corruption canaries (per Oleg)" (`git diff --stat 29bb8eb 741a160`:
tests/test_command_buffer.py | 168 +++----, the rest docs), so the shipped tree would read 1,048 / 0
(not run);
the cell keeps the gate binary's measured 5 with that note. Contract: :60 ("smoke / execute (48 s)
/ ingest (37 s) / decline_census / bazel test, all rc=0"). texmo: :57 ("texmo_gate 106/106").
**P1 1.0668 ᵃ:** B/regate-0.11.5/texmo-tests/regate-texmo-aggregates.json, key
`topconfs/"anchor_over_new (>1 = new faster)"`: n 163, geomean 1.0668 (median 1.0349). The sweep
ran `scripts/bench_texmo_pjrt.py top_confs.jsonl --steps 64`
(B/regate-0.11.5/texmo-tests/rg3_texmo_tests.sh:47; rg3-topconfs-native.log:2 "# platform=metal
plugin=.../frozen-vendor-d651add3.dylib configs=163 steps=64"), and analyse_regate.py computes
the geomean itself (:130-141) against `ANCHOR = R/notes/data/texmo-topconfs-2026-08-05.jsonl`
(:26), the 0.11.3 gate's 256-step Stage-1 sweep (release-gate-0.11.3-summary.md:53). Not used: the
gate's headline "top_confs 1.0053" (:57) = `new_over_recorded_native_b` = new/recorded (>1 =
SLOWER, analyse_regate.py:11-12, :136), the inverse direction against a recorded native arm; and
"1.072x the 0.11.3 anchor" (:576), measured on the pre-vendoring binary. Known missing: :811-818
and R/notes/parity-whitelist-report.md.

**0.11.6.** R/notes/release-gates-0.11.6.md:3-6 (binary `frozen-0.11.6-dde2d668`, tree 83ff94f),
:16 (164 files, 28,073 / 129), :18 (texmo_gate 106/106; top_confs-223 fp32 1.035x), :19 (pytest
485 + 1 xfail). Raw tests/: B/gate-0.11.6/texmo-tests/pytest-tests.log, last line "485 passed, 1
xfailed" — the primary record; R/CLAUDE.md:509's "retained suite 483 pass + 1 xfail" disagrees and
is not used. Skipped and errors: B/gate-0.11.6/jax-suite/jax_suite.md:4 (6,161 old-runner / 35);
pytest skipped 6,928 recomputed above. P1: B/gate-0.11.6/texmo-tests/topconfs-fp32-compare.log:4
("metal ms/step : 1.0348x"), anchor notes/data/topconfs16k-metal-2026-08-22.jsonl per
B/gate-0.11.6/texmo-tests/g3_texmo_tests.sh:71-78 (topconfs-fp32-bench.log header "configs=223
steps=256"). Contract: :19 ("execute_test ~566 checks all match CPU; ingest 13/13"). Known
missing: :56-60 (pinned-0.11.6-failures.txt).

**0.11.7.** R/notes/release-gates-0.11.7.md:16-18 (tree e9c0728, `frozen-0117-combined-c0ed1a10`),
:44-48 (28,073 / 129 / 6,161 old-runner, 164 files), :64 (35 collection/setup errors), :87
(top_confs-16k fp32 1.0421x vs the 0822 anchor), :109-110 (texmo_gate 106 ok of 106). Raw P1:
B/gate-0.11.7/texmo/topconfs-fp32-vs-anchor.log:4 (bench log header "configs=223 steps=256").
pytest skipped 6,928 recomputed above. tests/: not in the report or in B/gate-0.11.7/ (searched),
hence n/r. Contract n/r for the same reason: B/gate-0.11.7/texmo/stageB.sh:7-8 says pytest,
execute_test and ingest_test "were already run on this binary by today's battery", but that
battery's results were not found.

**0.11.8.** R/notes/release-gates-0.11.8.md:3 (re-gated on jax 0.11.2), :10-11 (tree a66dbc9,
`frozen-x918main-e2ffcc75`), :25 (contract: "`execute_test.py` and `ingest_test.py` pass"; pytest
559 passed + 1 xfailed), :31 (163 files, 28,679 / 135 / 6,120 old-runner), :41 (106/106). Errors
and P1: B/release-gate/2026-09-23c/summary.md:22 (35 collection errors), :46 (1.1149x vs
topconfs16k-metal-2026-08-22.jsonl, 223 configs); B/release-gate/2026-09-23c/texmo_compare.log:4
(texmo_topconfs.log header "steps=256"). pytest skipped 6,905 recomputed above. Known missing:
R/notes/data/pinned-0.11.2-failures.txt (135 lines).

**0.11.9.** R/notes/release-gates-0.11.9.md:9-11 (tree a946942, `frozen-0119main-c8577cab`), :13
(jax/jaxlib 0.11.2 in main's .venv and the bench/gemma venvs), :23 (pytest 559 + 1 xfailed;
texmo_gate 106/106), :38 (163 files, 28,679 / 135 / 6,120 old-runner), :43-44.
B/release-gate/2026-09-27/summary.md:24 (35 collection errors), :48 (1.1392x, 223 configs);
B/release-gate/2026-09-27/texmo_compare.log:4 (reproduced by A/tools/texmo_movers.py, 1.1392x, in
A/tools/test-texmo_movers-0119.md). pytest skipped 6,905 recomputed above. Contract: :21-22 ("On
these exact bytes ... `execute_test.py` ... and `ingest_test.py` pass"). Row 20 excluded:
release-gates-0.11.9.md:108-117.

**2026-10-28 (the 0.11.9 binary on jax 0.12.0.1).**
- Binary and tree: J/scoutC/suites-driver.log:1 ("plugin c8577caba62378ec tree 7546eb9"); jax:
  J/scoutC/version-jax0120.log:2-3 (jax 0.12.0.1, jaxlib 0.12.0.1).
- Suite: J/scoutC/jaxsuite.log:1 (163 test files) and :171 ("TOTAL passed=29486 failed=185
  skipped=6373 errors=35"; 6,373 is the old runner's). The same totals come from summing
  J/jaxtests/summary.csv (163 rows), and `wc -l J/jaxtests/failures.txt` gives 185. pytest
  skipped 7,085 recomputed above.
- tests/: J/scoutC/pytest-new.log:28 ("559 passed, 1 xfailed"); "new" = the jax 0.12 venv per
  J/scoutC/scripts/suites.sh:3. texmo: J/scoutC/texmo_gate-new.log:113 ("106 ok (21 via
  sensitivity scaling)").
- Contract: J/scoutC/suites-driver.log:4 ("execute_test new rc=1 wall=242s"; the base venv, jax
  0.11.2, :5 rc=0), :6 ("ingest_test new rc=0"). The five failing cases:
  J/scoutC/execute_test-new.log, last line: "5 failure(s): ragged decode fires, ragged decode
  declines, ragged decode kill switch, ragged decode removes dispatches, ragged decode shared
  ends". J/scoutC/ingest_test-new.log:15 ("0 failed").
- Known missing: J/plan.md:12-25.

**2026-11-11 (main fdc702f).**
- Suite: J/gap-1111/suite-m12.out:1 (head=fdc702f), :2 (163 test files), :172 ("TOTAL
  passed=29571 failed=129 skipped=6386 errors=35"; 6,386 old runner). Binary: J/gap-1111/suite.sh:8
  (frozen-j012-merge12-0a7110e4). pytest skipped 7,098 recomputed above (it equals the gatetools
  pin note's recount, J/gatetools/review1/staged.diff:262-263).
- tests/ and texmo (2026-11-09, same binary per J/merge/suites.log:39,42):
  J/merge/pytest-m12.log:86 ("4271 passed, 109 xfailed"), J/merge/texmo-m12.log:113 (106 ok of
  106).
- Contract (same session and binary): J/merge/suites.log:40 ("suite execute m12 rc=0"), :41
  ("suite ingest m12 rc=0"); J/merge/execute-m12.log last line "all cases match the CPU backend";
  J/merge/ingest-m12.log:60 ("0 failed").
- Known missing: R/notes/gap-vs-jax-0.12.0.1-2026-11-11.md:1-30.

**2026-11-21 main before the MLX update (2213e9a, plugin frozen-j012-merge16-0d61e669).**
- The binary is the one in R/src/metaljax/lib (`shasum -a 256`: 0d61e669695f027a52b1..., the same
  as the merge16 frozen file). It is the BEFORE arm of J/revendor/arms/BEFORE.path, whose R6/R7
  arms were built on worktree-head 2213e9a (J/revendor/arms.txt:1-2).
- Suite columns n/r: no whole-suite run exists on this binary. The per-file reruns after merge12
  are 40 run directories (`ls J/merge/suite-m14 | wc -l` = 11, suite-m15 = 8, suite-m16 = 21),
  with repeated names (lax_control_flow_test ×3; api_test, custom_api_test, lax_test,
  shard_map_test and others ×2) and several files per directory (suite-m16/api_test holds
  api_test.log and array_api_test.log): `find J/merge/suite-m1{4,5,6} -name '*_test.log' -exec
  basename {} \; | sort -u | wc -l` = **32 distinct files** (48 per-file logs; list in
  A/check2-numbers/rerun-files-m14-m16.txt). So **131 of 163 files** were last measured on merge12,
  before 0e64dad, 27a8ea6, 10cb73c and 2213e9a.
- Known-missing cell (the draft whitelist, 128 ids + 35 ERROR entries):
  J/gatetools/round2-workflow-result.json, final_fix.whitelist ("Start from gap-1111/suite-m12
  (129 FAILED ...). Apply the per-file re-runs in merge/suite-m14, m15 and m16. Only change:
  shard_map_test::...::test_custom_linear_solve_rep_rules no longer fails"). Recounted from
  the j012-gatetools worktree's notes/data/pinned-0.12.0.1-failures.txt, since committed in 2b9cc57 as
  R/notes/data/pinned-0.12.0.1-failures.txt (the committed file gives the same count): 128 non-ERROR ids
  (grep -v '^#' | grep -v '^ERROR' | sort -u | wc -l). The same json derives a full triple
  (29,580 / 128 / 7,097); it is a reconciliation, not a run, so it is not in the table.
- Contract: J/merge/suites.log:85 ("suite execute m16 rc=0"), :86 ("suite ingest m16 rc=0");
  J/merge/execute-m16.log last line "all cases match the CPU backend"; J/merge/ingest-m16.log:60
  ("0 failed").
- tests/: J/merge/pytest-m16.log:92 ("4684 passed, 113 xfailed"); J/revendor/val/collect-main.txt
  ("4797 tests collected"). texmo: J/merge/texmo-m16.log:113 (106 ok, 22 via sensitivity). Both
  ran on the merge16 dylib (J/merge/suites.log:84,87).

**2026-11-21 MLX-update arm R7.**
- Binary: J/revendor/arms.txt:2 (frozen-j012-mlxrebase-R7-1cf85765, worktree-head 2213e9a +
  staged diff, sdk mlx-rebase-sdk-r4). MLX: ~/.cache/metaljax-bench/mlx-rebase-sdk-r4/
  VENDOR_STAMP:1-2 (branch vendor/0.32.4, d5cc882a, dirty=0).
- Suite: J/revendor/val/jaxsuite-R7.runner.log:1 (163 test files), :171 ("TOTAL passed=29575
  failed=126 skipped=6385 errors=35"; old runner). pytest skipped 7,097 recomputed above. The suite
  was pinned to the R7 dylib (J/revendor/out/driver6.out:1).
- tests/: J/revendor/val/pytest-R7.log:6593 ("5900 passed, 134 xfailed"; 134 "XFAIL" lines in the
  log); J/revendor/val/pytest-R7.xml gives the same 5,900 / 134 / 0 through
  A/tools/pytest_xml_summary.py, and is a1's previous-xfail reference. J/revendor/val/collect-wt.txt
  (6034 collected). The 607 that fail on main's MLX: J/revendor/val/pytest-cmp.txt:1-3.
- texmo: J/revendor/val/texmo-R7.log:113 (106 ok, 17 via sensitivity).
- Contract: J/revendor/val/execute-R7-1.log, -2.log, -3.log, each ending "all cases match the
  CPU backend" (901 lines each); J/revendor/val/ingest-R7.log:61 ("0 failed").
- Known missing: `comm` of J/revendor/val/jaxsuite-R7/failures.txt (126 ids) against the draft
  whitelist's 128 ids. Every R7 id is in the whitelist; the whitelist ids not in R7 are
  sparse_bcoo_bcsr_test.py::BCOOTest::test_bcoo_spdot_general0 and ...general6.

**0.12.0a1 (alpha, 2026-11-22).** `A1` = B/alpha/0.12.0a1, the alpha run's directory (filled by
the procedure in A/alpha-procedure.md §3; the cell rules are its step 10). The run proper starts at
A1/steps.log:5 (09:46:56, one hold of the machine lock for every step); :1-4 are two earlier
launches that ran only the identity check.
- date: A1/jaxtests/run.json:85 (`"started": "2026-11-22 10:02:57"`).
- commit: A1/steps.log:6 ("HEAD 82ba37a"). Main moved on to e6def96, a text-only commit (README,
  CLAUDE.md, four notes, comments in plugin-native/runtime/ops_reduce.cc); the plugin built at
  e6def96 is the same bytes, per e6def96's commit message ("the plugin rebuilt from this tree is
  byte-identical (2efd079f)") and J/merge/build-a1-comments.log:29 ("Target
  //metal:libmetal_pjrt_native.dylib up-to-date:", log written 09:13). The j012-merge
  worktree's bazel-bin has since been rebuilt (11:18) from uncommitted changes, so it no longer
  holds those bytes. Main moved from 82ba37a to e6def96 at 11:03:16, after A1_RUN_DONE (`git
  reflog show main`).
- binary 0120a1-2efd079f: the frozen bundle ~/.cache/metaljax-bench/frozen-0120a1-2efd079f,
  MANIFEST:4 (plugin sha256 2efd079f05d31bca34acee701c30970747d337a38a7fce3755b1a3df6726a958),
  :7 (libmlx_metaljax 0e16acd2...), :8 (mlx.metallib 3fe5b1a1...); A1/plugin.txt:1-2 (the jax
  suite and texmo steps ran that plugin, gate identity 580dc774d75c97f0...).
- jax tree: A1/jaxtests/run.json `tests_prefix` "jax-v0.12.0.1/tests"; A1/jax_suite.md:3
  (versions 0.12.0.1 / 0.12.0.1).
- suite files 164: `tail -n +2 A1/jaxtests/summary.csv | wc -l` = 164 (A1/jax_suite.md:3 "164
  test files"); one of them is third_party/scipy/line_search_test.py (summary.csv:154, 7 passed,
  0 failed). Every row has complete=1, so no ⁱ.
- suite passed / failed / skipped / errors 29,582 / 126 / 7,097 / 35: sums of the `passed`,
  `failed`, `skipped` and `errors` columns of A1/jaxtests/summary.csv (`python3 -c "import
  csv; r=list(csv.DictReader(open('A1/jaxtests/summary.csv'))); print([sum(int(x[c]) for x in r) for c in
  ('passed','failed','skipped','errors')])"`); A1/jax_suite.md:6 prints the same totals.
- tests/ 5,918 / 140 / 0: A1/tests-summary.txt:1 ("tests/ cell: 5,918 / 140 / 0 [skipped 0,
  testcases 6058]", from A/tools/pytest_xml_summary.py on A1/pytest.xml); A1/pytest.log:110
  ("5918 passed, 140 xfailed, 6 warnings in 532.66s"); A1/tests-rc.txt ("pytest rc=0"). Against
  R7's xml: 6 xfails added (all in tests/test_pooling.py), 0 removed (tests-summary.txt:7-14).
- contract pass / pass: A1/contract.txt:1 ("execute rc=0 | all cases match the CPU backend"), :2
  ("ingest rc=0 | 0 failed"); A1/execute_test.log:901, A1/ingest_test.log:60.
- texmo correctness 106/106: A1/texmo_check.log:113 ("SUMMARY: 106 ok (20 via sensitivity
  scaling), 0 decline, 0 FAIL, 0 error, of 106").
- P1 1.1506: A1/texmo_compare.log:4 ("metal ms/step : 1.1506x"), :1 ("223 matched configs");
  sweep header A1/texmo_topconfs.log:2 ("configs=223 steps=256"), :227 ("SUMMARY: 223 ok, 0
  error"). The sweep file is R/notes/data/texmo-topconfs-0.12.0a1.jsonl.
- P2 56.2 ᵖ: A1/panel.jsonl:1 (`gemma4-12b-bf16`, metaljax, ok, `decode_ms_tok` 56.2,
  `out_tokens` 128), the first and only alpha-arm record of that row.
- P3 112.8 ᵖ: A1/panel.jsonl:5 (`lora-gemma4-e2b`, metaljax, ok, `step_ms` 112.79587...), the
  first and only alpha-arm record of that row.
- known failures 126 ids + 35 ERROR, new 0, now passing 2: A1/jax_suite.md:6 (126 failed / 35
  errors), :9 ("NEW failures: 0 · NEW errors: 0 · ... fixed (remove from whitelist): 2 · still
  failing: 161"), :13-14 (the two sparse spdot_general ids); `wc -l` of A1/jaxtests/failures.txt
  = 126 and errors.txt = 35. Judged against the DRAFT whitelist and baseline
  (R/notes/data/pinned-0.12.0.1-failures.txt and -counts.csv, A1/jax_suite.md:7-8).

**0.12.0 (release, gate of 2026-11-26).** `G` = B/release-gate/2026-11-26, the release gate of the
second release candidate (rc2): bundle ~/.cache/metaljax-bench/frozen-0120rc2-07ccf7b6, gate
identity bcc1c2cfc9a3df0c3ca7f9e55fe78f7280c1332cec59ff9ba9cc00d2936da9a7. The gate ran in order
of risk (J/release/rc2cut/gate/gate_by_risk.log): `scripts/release/rc_gate_run.sh <P> 2026-11-26
V,G` (the test phase V and gate steps 2-4, logs in G/driver/), then `scripts/model_bench/stage_c3.sh`
one row group at a time (G/c3/), then the real-cap tests (`rc_gate_run.sh ... CAP`, G/driver-cap/).
Every cell below was printed with its source by
J/release/docs0120/table_numbers.py (output J/release/docs0120/table_numbers.out), which also checks
that every model record carries rc2's gate identity and plugin path.
- date: G/jaxtests/run.json:85 (`"started": "2026-11-26 01:01:16"`). There is no release commit or
  tag yet: the cell is the gate's run date, to be replaced by the tag commit's date if that differs.
- commit 27c6812: G/driver/steps.log:1 ("HEAD 27c6812a912b..."); G/summary.md:3 ("tree `27c6812`").
  rc2 = the first candidate (frozen-0120rc1-ed481336, built at 3a207f8, gated in
  B/release-gate/2026-11-25) plus one commit, 27c6812 ("Memory governor on macOS 27: free is the sum
  of the kernel's free terms"); between them main also gained dc01e7a, a test-only commit.
- binary 0120rc2-07ccf7b6: G/summary.md:5 (plugin sha256 `07ccf7b6ba811de0`, MLX `c0b31bc23da2343b`,
  metallib `3fe5b1a19a3d756a`, identity `bcc1c2cfc9a3df0c`); the full sha256
  07ccf7b6ba811de027725a6230d82f287040883d333864ddee6d4ec3b5faba22 in G/jax_suite.md's environment
  line (`METALJAX_PLUGIN_SHA256`).
- jax tree, suite files 164: G/jaxtests/summary.csv has 164 rows, every one complete (no ⁱ);
  G/jax_suite.md:3 (`jax-v0.12.0.1/tests` (164 test files)).
- suite passed / failed / skipped / errors 29,582 / 126 / 7,097 / 35: sums of the four columns of
  G/jaxtests/summary.csv (table_numbers.out section C); G/jax_suite.md:6 prints the same totals.
- tests/ 5,930 / 140 / 0: G/driver/pytest.log:110 ("5930 passed, 140 xfailed, 6 warnings in
  383.39s"); G/driver/steps.log:5 (`END V.pytest rc=0`). A/tools/pytest_xml_summary.py on
  G/driver/pytest.xml with `--previous` = a1's pytest.xml (output
  J/release/docs0120/tests-summary-rc2.txt): 5,930 / 140 / 0, 6,070 testcases, xfail ids added 0,
  removed 0.
- contract pass / pass: G/driver/execute_test.log:901 ("all cases match the CPU backend"),
  G/driver/ingest_test.log:61 ("0 failed"); G/driver/steps.log:7, :9 (rc=0 each). Not a column: the
  same phase's `bazel test //...` passed 8 of 8, of which 4 were executed and 4 served from bazel's
  cache (G/driver/bazel_test.log, "Executed 4 out of 8 tests: 8 tests pass."). On the first
  candidate's gate (B/release-gate/2026-11-25) ingest_test failed three governor checks on
  macOS 27.2.1, the bug 27c6812 fixes.
- texmo correctness 106/106: G/texmo_check.log:113 ("SUMMARY: 106 ok (20 via sensitivity scaling),
  0 decline, 0 FAIL, 0 error, of 106"). The first candidate's gate read 105/106: db08-b4l1024 failed
  once, an intermittent config that fails about 1 run in 100 on that candidate and on the 0.11.9
  plugin alike: 4 FAIL in 360 runs on the candidate and 2 in 360 on the 0.11.9 plugin, in two
  batches each (J/release/rc/os27/db08/steps.log: 60 runs, 1 and 0 FAIL; then 300 runs,
  db08_rate_rc_300.out and db08_rate9_300.out, 3 and 2 FAIL), every FAIL the same blow-up
  (worst=inf).
- P1 1.1783 ᵐ: G/texmo_compare.log:4 ("metal ms/step : 1.1783x"), :1 (223 matched configs); sweep
  header G/texmo_topconfs.log:2 ("configs=223 steps=256", the rc2 plugin and identity), :227
  ("SUMMARY: 223 ok, 0 error"). The sweep file is G/texmo-topconfs-2026-11-26.jsonl.
- P2 57.9 ᵐ: G/model_merged.jsonl:1 (`gemma4-12b-bf16`, metaljax, ok, `decode_ms_tok` 57.9,
  `out_tokens` 128); G/model_gate.json row 2 `value` 57.9.
- P3 116.5 ᵐ: G/model_merged.jsonl:19 (`lora-gemma4-e2b`, metaljax, ok, `step_ms`
  116.46987...); G/model_gate.json row 18 `value`.
- known failures: G/jax_suite.md:6 (126 failed / 35 errors), :9 ("NEW failures: 0 · NEW errors:
  0 · ... fixed (remove from whitelist): 2 · still failing: 161"), :11-14 (the two sparse
  spdot_general ids); `wc -l` of G/jaxtests/failures.txt = 126, errors.txt = 35. The whitelist and
  its counts file were regenerated from G/jaxtests by `scripts/release/jax_suite_diff.py
  G/jaxtests --emit-whitelist notes/data/pinned-0.12.0.1-failures.txt` (output
  J/release/docs0120/emit-whitelist.out: "REMOVED" for those two ids, "wrote ... (126 failure
  entries, 35 error entries ...) verdict of this run was PASS"); the regenerated pair was NOT committed with
  the 0.12.0 documents (kept as J/release/docs0120/whitelist-regenerated.diff until Oleg had reviewed
  it); it was committed on 2026-11-29. Row 10: G/c3/cells.tsv lines 13-18
  (main cell 42.34 ms/token at :13 and 40.82 at :17, one guard stop at :15; the presplit cell
  NO NUMBER at :14, :16, :18), against 0.11.9's 20.31
  (B/head-final/deepseek-v2-lite-g0119-r10-0927-232950.log:843). Row 20: models.md note ᵉ.

### jax 0.12.1 move, first run (2026-11-30): the 0.12.0 binary on jax 0.12.1

F = `~/.cache/metaljax-bench/logs/jax0121/first-contact`. Not a gate: one top-level agent ran the released
plugin (`frozen-0120rc2-07ccf7b6`, loader from the tree at 9bc67c9) in a new environment
(`venvs/jax0121`: jax / jaxlib 0.12.1 and `hypothesis`, every other package as `.venv`; F/venv-freeze.txt),
under the machine lock in batches while other agents worked, on macOS 27.2.1.
- Suite: 169 files (168 top-level in `jax-v0.12.1/tests` + `third_party/scipy/line_search_test.py`), each
  through `run_jax_tests.run_file` as the gate runs it, driven by F/suite_batch.py; totals 38,685 collected /
  28,658 passed / 2,274 failed / 7,753 skipped / 35 errors from F/first-contact.md (per file: F/per-file.tsv).
  New failures and their groups: F/new-failures.tsv (2,148; each re-run on Metal with tracebacks and on CPU
  in the same environment: CPU 2,132 passed, 16 skipped, 0 failed).
- tests/: all of `tests/` in 5 batches, 5,812 passed / 122 failed (2 of them strict XPASS) / 136 xfailed;
  F/tests/failures.tsv; the CPU-reference changes were confirmed by CPU-only probes in both environments
  (F/cpu-*.txt), on representative forms, not on every id.
- Not run: execute_test, ingest_test, the bazel tests, texmo, any model row, any timing. The suite's wall
  time is not a measurement.

## Measured on jax 0.12 but not in the table (different protocol)

- **Row 2, 8-token decode.** J/ingest/fix1/model/*.jsonl, fix2/model/*.jsonl and fix3/model/*.jsonl:
  29 gemma4-12b-bf16 metaljax records, all 2026-11-04, `out_tokens` 8, `decode_ms_tok` 54.1-57.0
  (ingest fix rounds; J/ingest/fix3/model/round.sh header: "--decode-tokens 8, venvs/gemma (jax
  0.12.0.1)"). The 0.11.9 gate's row-2 record decoded 128 tokens (final_run.jsonl:1 `out_tokens` 128), so these 8-token readings are not P2 cells.
- **transformer_d256_b32 cell.** J/revendor/perf/final-table.md:12: 30.7 / 30.6 ms on jax 0.12
  (cells.py extension cell, no release baseline).
- **texmo top_confs-223, bf16 leg.** J/mslbits/r1/out/time/bf16-{BEFORE,R1c,R1d}.{log,jsonl} (2026-11-07, frozen-j012-merge9-65731c9f, configs=223 steps=256): the bf16 leg, not P1's fp32 sweep against the 0822 metal anchor.
So no P1 / P2 / P3-protocol run exists on jax 0.12; a1's row is the first.

## The three performance columns: why these, and how each is computed

- **P1, texmo top-configs sweep geomean.** For the unmarked cells (0.11.6-0.11.9, and a1):
  `scripts/bench_texmo_pjrt.py top_confs.jsonl` (defaults `--steps 256`, `--budget-s 3.0`,
  R/scripts/bench_texmo_pjrt.py:156-157; every gate log header reads "configs=223 steps=256"),
  then `scripts/texmo_topconfs_compare.py notes/data/topconfs16k-metal-2026-08-22.jsonl
  <new.jsonl>`; the cell is its "HEADLINE ... metal ms/step" line, the geomean over matched configs
  of anchor ms/step / new ms/step. The same 223-config file was used at every gate (md5 of
  /Users/oleg/top_confs_16k.jsonl, which the 0.11.6 gate used, equals R/top_confs.jsonl:
  bcd1d4fa...). Under the gatetools `texmo_gate.sh` the same compare runs as step (c), plus the
  last-release comparison. The ᵃ cells (163 configs, each against the previous sweep) are listed
  per row above: 0.11.2 ledger value (texmo.md), 0.11.3 gate compare (Stage-1
  `texmo_topconfs.py`, 256-step), 0.11.4 derived and 0.11.5 analyse_regate (PJRT route, 64-step).
  Venv jax: 0.11.0 through 0.11.7, 0.11.2 for 0.11.8-0.11.9 (release-gates-0.11.8.md:3,
  release-gates-0.11.9.md:13), 0.12.0.1 at a1.
- **P2, row 2 gemma4-12B bf16 decode ms/token**, and **P3, row 18 LoRA gemma4-E2B ms/step.**
  `scripts/model_bench/run_bench.py gemma4-12b-bf16 metaljax` (gemma venv, field
  `decode_ms_tok`) and `run_bench.py lora-gemma4-e2b metaljax` (bench venv, field `step_ms`). They
  are the longest models.md rows with release-gate cells: eight releases, 0.11.2-0.11.9, every
  one read from its own gate on its release binary (0.11.1 has no release measurement; 0.11.3's
  LoRA cell is a recorded regression, ˡ). One covers decode and one training. All recorded cells are
  battery-context readings; a1's (ᵖ) come from the 5-row alpha panel, the FIRST alpha-arm reading
  (A/alpha-procedure.md §3 step 10).
- **Rejected.**
  - suite-106 geomean vs the 0.11.5 native arm: release values exist only for 0.11.6 (1.0264,
    B/gate-0.11.6/texmo-tests/suite106-compare.log:4) and 0.11.7 (1.0319,
    release-gates-0.11.7.md:86); the run_gates.sh gates of 0.11.8/0.11.9 did not run it.
  - bench_compare transformer d256/b32: the README cell reads 31.2 at v0.1.0, then 30.2 unchanged
    from v0.3 through v0.11.5 (the same text carried forward, not re-measured), then 30.6 at
    v0.11.6. That is `git show <tag>:README.md | grep d256`, at :201, :182, :226, :268, :258,
    :291 per tag.
  - Counts of model rows faster or slower than the previous release: stated in prose,
    inconsistently, per report.
