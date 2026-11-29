# metaljax 0.12.0 — RELEASE GATE REPORT

Gated 2026-11-25/26 on jax 0.12.0.1, on macOS 27.2.1. 0.12.0 is the first release of the jax 0.12 line
(after the alpha 0.12.0a1). The version follows jax's X.Y.Z (Oleg, 2026-11-25: metaljax X.Y.Z tracks jax
X.Y.Z exactly, a fourth part X.Y.Z.T is metaljax's own counter), so 0.12.0 is built and tested against
jax 0.12.0.1. Two release candidates were gated; this report is written for the second, **rc2**, which
Oleg chose as 0.12.0 on 2026-11-27 (his words are under *Verdict*).

Every number below was read from the gate records by
`~/.cache/metaljax-bench/logs/jax0120/release/docs0120/gate_numbers.py` (its output is `gate_numbers.out`
in the same directory), except where a line names another file. The geometric means that involve row 10
were recomputed with row 10's cell as its first complete reading by `geomean_row10_first.py` in the same
directory (output `geomean_row10_first.out`). Memory figures are the flight logs' footprint column
(top's figure, in GiB); "peak" is the largest sample of a run.

**Terms used below.** *R* is the repository checkout on the gate machine (`/Users/oleg/metaljax`).
*mem_guard* is the benchmark harness's memory guard (`scripts/model_bench/mem_guard.sh`), not part of the
plugin: it samples a model run's footprint and the machine's claimed memory at a fixed period (0.5 s on
row 10) into a *flight log* and kills the run (exit 137) when a reading crosses the row's budget, its
projection crosses it twice in a row, or the whole machine crosses its system line. It prints its limits and readings as
"GB" but computes them in units of 1024³ bytes, the same unit as the flight logs' GiB, so its budgets are
given here in GiB. *<P>* in a command line is the frozen candidate's plugin path. Row 15 runs as two cells:
*15t*, the timed decode, and *15d*, a forensic run that checks the first prefill draws. Tags beginning
*c4-* (`c4-r3a`, `c4-r7b`, `c4-r17b`) are the standalone re-draws of rows 3, 7 and 17b that the gate's
fourth group of big rows ran. In the model tables, ˢ marks a 0.11.9 cell that was a standalone re-run and
ᵖ marks row 10's protocol (both as in `models.md`). Release rules 1 and 2 are CLAUDE.md's: every number in
a release table comes from the release binary, and a significant regression makes the verdict REGRESSION,
which only Oleg's explicit confirmation, with the regression stated in this report, can release over.

## Verdict: REGRESSION, released over on Oleg's answer of 2026-11-27 — row 10's decode speed (named in his answer) and the memory growth of rows 15 and 10 (this report's reading of it)

**Oleg's confirmation (release rule 2), 2026-11-27**, after the gate's results, the regressions below and
the geometric means had been put to him: "Sounds good to promote rc2 to 0.12.0 with the view to treat row
10 regression shortly after launch. Please upload to TestPyPI, and check that it works." What had been
put to him as needing his yes, in the status message of 2026-11-26: releasing "over row 10 (decode 2.1x
slower, and its variant cell with no number) and over the memory growth of rows 15 and 10"; the message
he answered repeated it only as "your explicit yes on row 10". His answer names row 10's regression; this
report reads it as covering the three items of that question, together with his statement of 2026-11-25
on the memory growth, made on rc1's numbers (quoted at the end of this section). The answer is a go-ahead
for TestPyPI only; the PyPI upload needed its own, which he gave on 2026-11-29, after the report of the
TestPyPI checks had put that reading to him again: "Ok, let's publish 0.12.0 publicly." He did not
comment on the reading.

- **Passed on rc2**: the test phase (`tests/` 5,930 passed / 140 xfailed / 0 failed; `execute_test.py`
  all cases match the CPU backend; `ingest_test.py` 0 failed; the plugin's bazel tests 8 of 8, 4 of them from bazel's cache); the
  pinned jax 0.12.0.1 suite (29,582 passed / 126 failed, 0 new failures, 2 fixed); texmo correctness
  106/106 and speed 1.034× faster than 0.11.9's own sweep; the model battery (0 rows more than 10 %
  slower, token agreement as at 0.11.9); 19 of 20 model rows within 10 % of 0.11.9 or faster (five of
  them 1-3 % slower, listed under *Regressions and costs*); every big-memory row ran without a kernel
  panic; the real-cap tests (29 passed; the buffer test at Metal's real 499,000-buffer cap, 335 checks,
  0 failures).
- **The regression: row 10 (DeepSeek-V2-Lite through MaxText) decodes 2.1× slower than at 0.11.9**:
  42.3 ms/token against 20.3 (the row's other complete run read 40.8, 2.0×). The cause is known (jax
  0.12 inlines scan bodies, and the plugin's constant folding stops at the loop boundary); a fix is drafted (not reviewed, not measured on row 10)
  and is **not** in this release. The row's second cell (the RNG split hoisted out of the decode step)
  got no number: mem_guard stopped it during the model load in 3 of 3 attempts, on both candidates.
- **Memory growth, also judged a regression under rule 2**: the two MaxText rows hold more memory. Row
  15 peaks at 64 GiB (first run) and 80 GiB (the cell's run) against 53 GiB, and after its load holds
  62-64 GiB against 26-28 GiB; row 10 peaks at 91-107 GiB against 83-87 GiB. Both ran inside their
  approved envelopes, and no other row's peak moved by more than 2 GiB.
- **Costs to accept with it** (the list under *Regressions and costs*): on macOS 27 the first run of a
  program with a new plugin binary reads slow (row 15: 347.0 ms/token, then 266.0 on the re-draw);
  first calls are slower than on 0.11.9; five rows read 1-3 % slower; and the costs carried from the
  alpha.
- **What needed Oleg's explicit yes** (release rule 2): releasing over row 10's regression (the 2.1×
  decode and the cell without a number), and over the memory growth of rows 15 and 10. His answer quoted
  above names row 10's regression; that it also covers the cell without a number and the memory growth is
  this report's reading of it, together with his statement of 2026-11-25, as said above. The gate tooling's own verdict is `Overall: WARN` (`summary.md`) because it does not judge the
  big-memory rows; those are judged by hand, here, and they make the verdict REGRESSION.
- **Row 10's cell.** The main cell completed twice on rc2 (42.34 and 40.82 ms/token). The cell is the
  first, 42.34: unlike rows 15t, 8 and 21, row 10 shows no first-run effect on rc1 (40.98 and 40.94 in
  its two complete runs), so the re-draw rule (section *First readings and re-draws*) has no ground
  here, and of two valid readings of a regression the report takes the less favourable. Every document
  of this release uses the same cell.

Before the gate, Oleg said: "Limited performance regressions are ok for 0.12.0. We'll fix them as
followups." (2026-11-22, `rc-checklist.md`) and, after a first count of the affected rows on rc1, "Ok, this
sounds good enough for 0.12 with the goal to overhaul the memory management in a followup." (2026-11-25).
Both predate this gate's numbers and its second candidate, so neither is the confirmation that release
rule 2 requires; that is his answer of 2026-11-27 above.

## 0. What was gated (release rule 1)

- **Release binary (rc2)**: bundle `~/.cache/metaljax-bench/frozen-0120rc2-07ccf7b6/`, plugin
  `libmetal_pjrt_native.dylib` sha256 `07ccf7b6ba811de027725a6230d82f287040883d333864ddee6d4ec3b5faba22`,
  built in R at main `27c6812` on 2026-11-26 00:45 (`rc2cut/steps.log`). Vendored MLX runtime unchanged
  since the MLX re-vendor of 2026-11-22: `libmlx_metaljax.dylib` `c0b31bc2…`, `mlx.metallib` `3fe5b1a1…`,
  `libjaccl_metaljax.dylib` `66c7434f…` (`vendor/0.32.4 @ 3c94b582`). Python loader digest `dd060984…`
  (two files). **Gate identity** `bcc1c2cfc9a3df0c3ca7f9e55fe78f7280c1332cec59ff9ba9cc00d2936da9a7`, over
  the four step interpreters (main `.venv`, `venvs/bench`, `venvs/gemma`, `maxtext/venv012`, each jax and
  jaxlib 0.12.0.1). Milestone zero `[2 4 6]` on MetalDevice(id=0), version 0.12.0; gate self-test 125
  passed; smoke WARN (`rc2cut/steps.log`).
- Every record of the gate carries this identity: `plugin.txt` (four steps), both driver logs, every
  line of `c3/cells.tsv` and every C3 record (`gate_numbers.out`, "record identities").
- **Two candidates.** rc1 = bundle `frozen-0120rc1-ed481336` (plugin sha256 `ed4813360f8a746b…`, identity
  `dde2c2d0…`), built at `3a207f8` ("0.12.0: version") on 2026-11-22 under macOS 26.6.2. On 2026-11-25 the
  machine moved to macOS 27.2.1, and rc1's test phase found a plugin bug there: the memory governor read
  the machine 0.4-1.9 GB too full and refused early (`ingest_test.py`, three checks). Commit `27c6812`
  ("Memory governor on macOS 27: free is the sum of the kernel's free terms") fixes it; rc2 is built from
  it. Between the two the tree also has `dc01e7a`, a test-only commit (the real-cap buffer test runs
  under its interposer; a build at `dc01e7a` gave rc1's plugin bytes again). So **rc2 = rc1 plus one
  plugin change, `27c6812`**; the MLX runtime and the Python loader are the same files. rc1's gate stays
  on disk as the record of what rc1 did (section *rc1's gate*).
- Tree at the gate: HEAD `27c6812`, tracked files clean (`driver/steps.log`: "HEAD 27c6812 (clean)",
  `tree=unchanged` at the end). `summary.md`'s "+3 dirty files" counts untracked files (`git status
  --porcelain`): the two texmo sweeps the gates copied into `notes/data/` and `scratch/`.
- Drivers: `rc2cut/gate/gate_by_risk_rc2.sh` (log `rc2cut/gate/gate_by_risk.log`), which called
  `scripts/release/rc_gate_run.sh` (phases V,G, then CAP) and `scripts/model_bench/stage_c3.sh` (one call
  per group of big rows). Gate directory `~/.cache/metaljax-bench/logs/release-gate/2026-11-26/`.

## 1. Conditions

- **The OS changed under the baselines.** Both gates ran on macOS 27.2.1 (26B131, Darwin 27.2.0), Xcode
  27.2 (`rc2cut/steps.log`). Every 0.11.9 number this report compares with was measured on macOS 26.6.2
  (25G83), and macOS 26 is no longer on this machine, so no row has a paired run of the 0.11.9 plugin on
  macOS 27 except texmo's row db08-b4l1024 (section *rc1's gate*). A difference against 0.11.9 mixes the
  plugin, jax 0.12 and the OS.
- **Order of risk, three launches instead of one hold.** Oleg, leaving the machine: "While I'm away,
  start the 0.12 release suite, starting with the less risky benchmarks and ending with the most risky
  ones." So the gate did not run as RELEASING.md and the release checklist describe it (one driver hold
  that starts with the real-cap tests). It ran as three launches:
  1. `rc_gate_run.sh <P> 2026-11-26 V,G` — the test phase and the three gate steps in one hold,
     00:49-01:54;
  2. the big-memory rows through `stage_c3.sh`, one group at a time from least to most memory:
     rows 17a,17b | 15t,15d | the re-draws of rows 7, 3 and 17b | 21 | 9 | 8 | 10 (up to three attempts,
     0.11.9's protocol for a cell the guard stops during its load) | 12, 01:55-03:09;
  3. `rc_gate_run.sh <P> 2026-11-26 CAP` — the real-cap tests, last, 03:10-03:13.
  Then, at 03:14-03:22, re-draws of rows 15t, 8 and 21 into the same directory (section *First readings
  and re-draws*).
- **Same boot as rc1's gate, after two real-cap runs.** The machine last booted 2026-11-25 19:18 (after
  the second panic below). rc1's whole gate (19:56-22:49) and rc2's ran in that boot with no reboot.
  The real-cap tests leave wired kernel memory behind until a reboot: rc1's real-cap run took wired
  memory from 3,343 MB to 5,289 MB (top's figures in `2026-11-25/driver-cap/machine-state.txt`), rc2's
  from 5,331 MB to 7,267 MB. So rc2's test phase, gate steps and big rows ran after rc1's real-cap run,
  and the three re-draws ran after rc2's own.
- **Machine at the start** (`driver/machine-state.txt`, 00:49:17): claimed (wired + anonymous +
  compressor) 12.6 GiB, file-backed 6.7 GiB, free 107.9 GiB; swap 6.31 MB used of 1,024 MB; AC power;
  load average 2.46. The 21 settle checks before the big-row cells read claimed 9-12 GiB (12 on 13 cells, 11 on
  two, 9 on six: row 10's attempts after its first, the hoisted-split attempts and row 12; printed "G",
  units of 1024³ bytes) and swap 0, and started at once (`c3/driver.log`). At the start of the real-cap tests: claimed 9.5 GiB, free 97.2 GiB, swap 91 MB.
  The candidate cut found no other job running at 00:45 (`rc2cut/steps.log`: "other jobs: 0"), and every
  launch held the machine lock while it ran.
- **The plugin's bazel tests were partly served from bazel's cache.** The driver runs `bazel test //...`
  without `--nocache_test_results`. On rc2, 4 of the 8 tests executed (`bind_refused_test`,
  `buffer_layout_test`, `runtime_gil_free_test`, the new `free_terms_test`) and 4 were cached
  (`bindthread_race_test`, `gc_collector_test`, `retire_concurrent_test`, `stage_pool_test`): bazel
  reused results of identical test actions from an earlier run, most likely the governor fix's own
  validation runs on macOS 27.2.1 (8 of 8 executed, `rc/os27/ingest27/trim/bazel-test.log` and
  `trim/rev1/bazel-test.log`; the attribution is an inference). On rc1 all 7 were cached (most likely
  from the test-phase preview on the same tree and OS at 19:30, 7 of 7 executed,
  `release-gate/os27-preview/driver/bazel_test.log`). The real-cap buffer test executed in both gates.

## Stage V — the test phase → **PASS**

`driver/steps.log`: `tests/` (pytest) **5,930 passed / 140 xfailed** (384 s); `execute_test.py` "all cases
match the CPU backend" (148 s); `ingest_test.py` **"0 failed"** (165 s; rc1: "3 failed", section *rc1's
gate*); `bazel test //...` **8 tests pass**, 4 executed and 4 from cache (19 s). Driver line:
`RC_GATE_DONE overall=PASS phases=V.pytest:0,V.execute_test:0,V.ingest_test:0,V.bazel_test:0,G:0`.

## Stage A — pinned jax test suite (jax-v0.12.0.1) → **PASS**

164 files, 16.9 min: **29,582 passed / 126 failed** / 7,097 skipped / 35 errors → 99.58 %. Against the
whitelist `notes/data/pinned-0.12.0.1-failures.txt` (128 failures + 35 error entries): 0 new failures,
0 new errors, 0 unvetted, 0 coverage lost. **2 fixed** (the same two the alpha found):
`sparse_bcoo_bcsr_test.py::BCOOTest::test_bcoo_spdot_general0` and `…general6`. The whitelist and its
counts file were regenerated from this run (`scripts/release/jax_suite_diff.py … --emit-whitelist`,
which removed exactly these two ids: 161 entries, 126 failures and 35 errors). Release checklist step 14
orders that regeneration after Oleg's approval of this step, and then a stop for his review of the list;
it was run before that approval, and his answer of 2026-11-27 did not address the list (he had been asked
to review it or drop it from the commit). So the regenerated pair is NOT committed with these documents:
the committed pair stays the draft of 2026-11-21 that the gate judged against (163 entries, the two
fixed ids still on it; a rerun reports them as fixed, which is not a failure), and the regenerated pair
is kept for his review as `~/.cache/metaljax-bench/logs/jax0120/release/docs0120/whitelist-regenerated.diff`.
(Committed after the release, on 2026-11-29: that day he was shown its changes -- the two fixed ids
dropped against the draft, nothing added, no annotation changed, and the changes against 0.11.9's list
as counted below -- and answered "All sounds good, except what's a `hypothesis`?". The question is about
two of the 35 error nodes: `state_test.py` and `hypothesis_test_util_test.py` import the property-testing
library `hypothesis`, which the gate's environment lacks, so both fail at collection, on CPU too. From
that commit on, the committed pair is the regenerated one: 161 entries, 126 failures and 35 error nodes,
the ids this gate's run produced.)
He had been told before answering that the list has not had an id-by-id pass by him, and that against
0.11.8's list it has 48 new entries, all classified in the gap review of 2026-11-11 (35 error nodes the old
runner counted but never listed, 9 complex-plane accuracy tests that fail identically on CPU, 4 f64 tests
under the keep-raising policy). That count was taken against the wrong file (corrected 2026-11-29):
`pinned-0.11.8-failures.txt` is the list for the jax-v0.11.0 tree (129 ids), while 0.11.8 and 0.11.9 were
judged against `pinned-0.11.2-failures.txt` (135 ids, jax-v0.11.2 tree), which already held the 9
complex-plane tests. Against that list the regenerated one has 39 new entries, 122 carried over and 13
gone. The 39: the 35 error nodes, which 0.11.9's run had too without listing them (33 teardown errors
of compilation-cache tests, 2 collection errors for the missing `hypothesis`), and 4 f64 tests that are
new in jax 0.12 (`checkify_test` `test_enable_x64_inner_scope0/1`,
`lax_autodiff_test` `testAsinhAcoshGradLargeValuesFloat640/1`). The 13: 12 pass in this gate's run (checkify
2, jaxpr_effects 1, layout 3, profiler_session 3, shard_map 1, sparse BCOO 2), and
`testAcoshGradLargeValuesFloat64` no longer exists: jax 0.12 parametrized it into the two
`testAsinhAcosh…` arrivals. Not put to him: 54 of the 161 entries cite no approval of his. (0.11.9 on jax-v0.11.2: 28,679 / 135; the trees differ, so the
counts compare only within one tree.)

## Stage B — texmo → **PASS**

- Correctness (`texmo_gate.py`): **106/106** (20 via sensitivity scaling), 0 decline, 0 FAIL. The two
  known intermittent configurations passed: `mid03-b16l256` ok, `db08-b4l1024` ok via sensitivity
  scaling.
- Speed sweep (223 configurations): **1.1783× faster** than the standing anchor (0.11.9: 1.1392×); 141
  configurations faster by more than 5 %, 1 slower by more than 5 %. Against 0.11.9's own release sweep
  (`notes/data/texmo-topconfs-2026-09-27.jsonl`, jax 0.11.2, macOS 26.6.2): **1.0343× faster**, 52 faster by
  more than 5 %, one slower by more than 5 %: the configuration the alpha already listed,
  `bits.4.oh+bp|rnn.32.gelu-rnn.16.gelu-split.add(dense.16.gelu-rmsnorm, pass)` fp32 b32 l256, 0.9529 →
  1.0122 ms per step (+6.2 %).
- First calls (each configuration's `warmup_s`, compile plus first chunk) take **1.108× as long** as in
  0.11.9's sweep (geomean of old/new 0.9029; against the anchor 0.9974, where 0.11.9 read 1.1047). The
  sweep's first configuration (`tc000-w5`, a 5-weight bf16 model at batch 2, the first program the
  sweep's process compiles) took 2.39 s against 0.17 s. See *Regressions and costs*.

## Stage C1 — the model battery (`final_run.sh`) → **PASS** (tooling: WARN for the known token divergence)

18.3 min. Metaljax against models.md's 0.11.9 column; jax-CPU on jax 0.12.0.1 (this gate) and on jax
0.11.2 (0.11.9's gate records; the maxtext rows 14, 19 and row 11's maxtext arm, on jax 0.11.0, from
`notes/release-gates-0.11.9.md`). Milliseconds per token unless the row says otherwise.

| row | benchmark | 0.11.9 | **0.12.0 (rc2)** | Δ | jax-CPU 0.12.0.1 | jax-CPU at 0.11.9 |
|---|---|---:|---:|---:|---:|---:|
| 1 | gemma4-31B | 123.2 | **126.3** | +2.5 % | ✗ | ✗ |
| 2 | gemma4-12B | 58.1 | **57.9** | −0.3 % | 313.8 | 312.1 |
| 3 | gemma4-26B-A4B | 31.2 | **31.5** | +1.0 % | ✗ | ✗ |
| 4 | gemma4-E2B | 16.9 | **16.9** | 0 | 67.1 | 67.2 |
| 5 | Qwen3-8B | 36.2 | **36.1** | −0.3 % | 202.9 | 204.2 |
| 6 | Llama-3.1-8B | 39.2 | **34.5** | −12.0 % | 201.7 | 207.9 |
| 7 | gpt-oss-20b | 13.2 ˢ | **13.0** | −1.5 % | ✗ | ✗ |
| 11 | Qwen3-0.6B keras-hub | 5.1 | **5.1** | 0 | 28.1 | 28.6 |
| 13 | gemma4-E2B keras-int4 | 6.0 | **5.8** | −3.3 % | 68.4 | 67.3 |
| 14 | Qwen3-0.6B qwix-int8 | 26.33 | **25.61** | −2.7 % | 105.0 | 143.2 |
| 16 | SigLIP 2 fwd b1 (ms) | 41.74 | **36.80** | −11.8 % | 341.1 | 363.6 |
| 18 | LoRA gemma4-E2B (ms/step) | 115.1 | **116.5** | +1.2 % | 1344.0 | 1441.7 |
| 19 | Qwen3-0.6B maxtext train (ms/step) | 362.6 | **369.5** | +1.9 % | 2001.1 | 1397.7 |
| 11 (maxtext arm) | Qwen3-0.6B | 8.05 | 7.91 | | 64.9 | 89.9 |

- Row 6's −12.0 % is the 0.11.9 battery reading's suite context, not a speed-up of the binary: 0.11.9's
  standalone re-draws read 34.5 / 34.6 (`notes/release-gates-0.11.9.md`). Row 16's −11.8 % is the faster
  path the alpha already measured (37.41 against 41.67 on the 0.11.9 plugin, same session).
- Row 7 read 13.0 in the battery this time (0.11.9's battery: 16.6, its cell the standalone 13.2); the
  stage-C3 re-draws read 13.2 / 13.1.
- Token agreement against jax-CPU: rows 2, 5, 6, 11, 13 AGREE 64/64; row 4 diverges at token 51/64, the
  certified-benign entry (as at 0.11.9). Rows 1, 3, 7 have no CPU arm.
- The jax-CPU columns moved with jax, not with the plugin (row 19's CPU step 1397.7 → 2001.1 ms; row 14's
  143.2 → 105.0 ms/token): comparator references, not plugin numbers.

## Stage C3 — the big-memory rows (judged by hand) → row 10 REGRESSED (speed and memory), row 15's memory grew; the others within 10 %

Each cell ran under mem_guard at its approved envelope (unchanged since 0.11.9). ms/token unless noted;
peak = flight-log footprint in GiB; 0.11.9's peaks from its own flight logs. "First reading" is a row's
first run in sequence where a later run of the same cell is the table's cell.

| row | benchmark | 0.11.9 | **0.12.0 (rc2)** | first reading | peak 0.11.9 → rc2 (GiB) | note |
|---|---|---:|---:|---:|---|---|
| 17a | SD3.5 512² (ms/step) | 457.2 | **454.4** | | 21 → 21 | |
| 17b | SD3.5 1024² (ms/step) | 2102.8 | **2088.8** | | 27 → 26 | re-draw 2079.6 (26 GiB); 0.11.9's re-draw 2086.0 |
| 15t | Qwen3-8B qwix-int8 (8 tokens) | 265.5 | **266.0** | 347.0 | 53 → 64 (first) / 80 (re-draw) | held after the load 62-64 (0.11.9: 26-28); same text " Paris. The capital of Germany is Berlin" |
| 15d | Qwen3-8B qwix-int8 forensics | — | ok | | 71 → 72 | 10 of 10 prefill draws token 12095 (" Paris"), 0 collapsed; decode " Paris. The capital" |
| 7 (re-draws) | gpt-oss-20b | 13.2 | 13.2 / 13.1 | | 35 → 35 | the battery cell (13.0) stands |
| 3 (re-draws) | gemma4-26B-A4B | 28.2 | 28.6 / 28.6 | | 53 → 52 | standalone; the battery cell (31.5) stands, as at 0.11.9 |
| 21 | Qwen3.8-27B bf16 | 142.6 | **141.9** | 154.4 | 57 → 56 | |
| 9 | R1-Distill-32B | 198.3 | **204.0** | | 69 → 68 | +2.9 %, read once |
| 8 | Qwen3.6-35B-A3B | 23.5 | **21.2** | 24.6 | 73 → 74 | readings on the 0.12 line 21.2-24.6: no speed-up claimed |
| 10 | DeepSeek-V2-Lite (MaxText, 128 tokens) | 20.3 ᵖ | **42.3** | | 83 → 92 (cell) / 96 | **2.1× slower**; 2 of 3 attempts gave a number, the cell is the first (the third read 40.8) |
| 10 (RNG split hoisted) | the reported variant | 19.1 | **no number** | | 87 → 100 / 96 / 107 at the stop | mem_guard stopped 3 of 3 during the load |
| 12 | Mixtral 8×7B | 70.5 ˢ | **69.2** | | 93 → 95 | ran in sequence (0.11.9's cell was a standalone re-run) |

Guard actions: the four row-10 stops below, nothing else. Panics: 0. Every row-10 stop came 163-176 s
into its run, at the end of the model load (load took 175.0 and 178.2 s in the two runs that finished),
where MaxText's initial device state and the checkpoint restore's host arrays overlap (shakedown record,
section 7). In the guard's own words and units:

| run (rc2) | outcome | peak GiB | guard |
|---|---|---:|---|
| row 10 attempt 1 | ok, 42.34 ms/token | 92 | — |
| row 10 presplit attempt 1 | stopped, exit 137 | 100 | "system 111.4 GB used > 110 GB" |
| row 10 attempt 2 | stopped, exit 137 | 91 | "projected 121.00 GB (+15.00 GB/sample) crosses budget 105 GB (2nd consecutive)" |
| row 10 presplit attempt 2 | stopped, exit 137 | 96 | "projected 122.00 GB (+13.00 GB/sample) crosses budget 105 GB (2nd consecutive)" |
| row 10 attempt 3 | ok, 40.82 ms/token | 96 | — |
| row 10 presplit attempt 3 | stopped, exit 137 | 107 | "system 110.1 GB used > 110 GB" |

A stop is mem_guard's projection or system-memory rule acting before the machine runs short, not an
out-of-memory error and not a panic; at 0.11.9 about a third of this row's cells were also stopped at load
and re-run (STATUS.md footnote 11 as it stood for 0.11.9: `git show 27c6812:STATUS.md`). Row 10's
envelope: mem_guard budget 105 GiB, system line 110 GiB, RSS line 112 GiB (the guard prints them as
"GB"), and the plugin's own machine line `METALJAX_MEM_SYS_MB=107520` (105 GiB).

## Stage CAP — the real-cap tests, run last → **PASS**

`driver-cap/steps.log`: `tests/test_gc_hook.py` at `METALJAX_TEST_BUFFER_CAP=real` **29 passed** (183 s);
`//metal:buffer_layout_test` at the real cap executed (not cached) and passed (18 s). Its log
(`plugin-native/bazel-testlogs/metal/buffer_layout_test/test.log` in R, written 03:13 by this run):
"498997 live buffers filled the cap ([metal::malloc] Resource limit (499000) exceeded.) in 3.72 s";
"4000 refused 256-byte transfers: 4000 RESOURCE_EXHAUSTED, 0 escaped"; "PASS: 335 checks, 0 failures".
Wired memory after the run: 7,267 MB against 5,331 MB before (top's figures).

## First readings and re-draws

On macOS 27 the first run of a program with a new plugin binary reads slow. rc1's gate showed it first
(row 15t 348.7 ms/token in the gate, then 266.1 in a re-draw), so rc2's gate re-drew rows 15t, 8 and 21
after its end, through `stage_c3.sh` into the same directory, with the same identity and envelopes. Both
readings are in `c3/cells.tsv`.

| row | first reading (in sequence) | re-draw (03:14-03:22) | 0.11.9 | which is the cell |
|---|---:|---:|---:|---|
| 15t | 347.03 (warm-up 10.47 s) | 266.01 (warm-up 5.34 s) | 265.5 | the re-draw |
| 8 | 24.6 | 21.2 | 23.5 | the re-draw |
| 21 | 154.4 | 141.9 | 142.6 | the re-draw |
| 10 | 42.34 (attempt 1) | 40.82 (attempt 3, not a re-draw: the third of the row's three attempts) | 20.3 | the first reading (rc1 shows no first-run effect on this row: 40.98 / 40.94); 2.09× and 2.01× |
| 17b | 2088.8 | 2079.6 (`c4-r17b`, the standalone re-draw) | 2102.8 | the in-sequence reading (no first-run effect seen; 0.11.9's convention) |
| 3, 7 | battery 31.5, 13.0 | 28.6 / 28.6, 13.2 / 13.1 | 31.2, 13.2 ˢ | the battery cells (0.11.9's convention) |

Why the re-draw is the cell for 15t, 8 and 21: rc1's first readings were the same (24.6 and 154.4 exactly,
348.7 for 15t) and its re-draws agreed with 0.11.9 (266.1, 23.0, 142.4), so the slow first reading follows
a new binary, not the code. The cause is not established (a per-binary cache of compiled Metal shaders is
the obvious hypothesis; not verified). The re-draws ran after rc2's real-cap tests (wired memory
+1.9 GB, section *Conditions*), about an hour after the first readings. Rows that ran only once (1, 2,
4, 5, 6, 9, 11-14, 16, 17a, 18, 19, and row 12) may include the same effect; none of them is more than
10 % slower. Rows 3 and 7 ran three times each (the battery and two standalone re-draws), row 17b twice.

## The model table: all 20 rows against 0.11.9

The release column, one cell per row (row 17 as two cells), from rc2's gate. Ratio = 0.12.0 / 0.11.9
(below 1 = faster).

| row | benchmark | 0.11.9 | **0.12.0** | ratio | peak GiB 0.11.9 → 0.12.0 | where the cell comes from |
|---|---|---:|---:|---:|---|---|
| 1 | gemma4-31B | 123.2 | **126.3** | 1.025 | not recorded | battery |
| 2 | gemma4-12B | 58.1 | **57.9** | 0.997 | not recorded | battery |
| 3 | gemma4-26B-A4B (MoE) | 31.2 | **31.5** | 1.010 | 53 → 52 (re-draws) | battery |
| 4 | gemma4-E2B | 16.9 | **16.9** | 1.000 | not recorded | battery |
| 5 | Qwen3-8B | 36.2 | **36.1** | 0.997 | not recorded | battery |
| 6 | Llama-3.1-8B | 39.2 | **34.5** | 0.880 | not recorded | battery |
| 7 | gpt-oss-20b | 13.2 ˢ | **13.0** | 0.985 | 35 → 35 (re-draws) | battery |
| 8 | Qwen3.6-35B-A3B | 23.5 | **21.2** | 0.902 | 73 → 74 | C3 re-draw |
| 9 | R1-Distill-32B | 198.3 | **204.0** | 1.029 | 69 → 68 | C3 |
| 10 | DeepSeek-V2-Lite ᵖ | 20.3 | **42.3** | **2.084** | 83 → 92 | C3, first complete reading (the other read 40.8) |
| 11 | Qwen3-0.6B decode | 5.1 | **5.1** | 1.000 | not recorded | battery |
| 12 | Mixtral 8×7B | 70.5 ˢ | **69.2** | 0.982 | 93 → 95 | C3 |
| 13 | gemma4-E2B keras-int4 | 6.0 | **5.8** | 0.967 | not recorded | battery |
| 14 | Qwen3-0.6B qwix-int8 | 26.33 | **25.61** | 0.973 | not recorded | battery |
| 15 | Qwen3-8B qwix-int8 | 265.5 | **266.0** | 1.002 | 53 → 80 (first reading 64) | C3 re-draw |
| 16 | SigLIP 2 (fwd ms) | 41.74 | **36.80** | 0.882 | not recorded | battery |
| 17 | SD3.5 (ms/step, 512² / 1024²) | 457.2 / 2102.8 | **454.4 / 2088.8** | 0.994 / 0.993 | 21 → 21 / 27 → 26 | C3 |
| 18 | LoRA gemma4-E2B (ms/step) | 115.1 | **116.5** | 1.012 | not recorded | battery |
| 19 | Qwen3-0.6B maxtext train (ms/step) | 362.6 | **369.5** | 1.019 | not recorded | battery |
| 20 | Qwen3-235B-A22B 3-bit | excl. | excl. | | | excluded since 0.11.9 (Oleg, 2026-09-28) |
| 21 | Qwen3.8-27B bf16 | 142.6 | **141.9** | 0.995 | 57 → 56 | C3 re-draw |

"Not recorded": the battery runs without mem_guard, at 0.11.9 and now, so those rows have no peak.

**Geometric means** (0.12.0 / 0.11.9, 21 cells: rows 1-19 and 21, row 17 as two cells):

| | latency | peak memory (10 rows with flight logs on both sides: 3, 7, 8, 9, 10, 12, 15, 17a, 17b, 21) |
|---|---:|---:|
| all rows | **1.017** | **1.047** |
| without row 10 | **0.981** | 1.041 |
| without rows 10 and 15 | 0.980 | 0.993 |
| with the first readings of rows 8, 15, 21 instead of the cells (row 10's cell is already its first) | 1.041 (without row 10: 1.006) | |

(The row ratios in the table are computed from the displayed values; the geometric means from the
unrounded ones.) One row is more than 10 % slower (10, +108.6 % in time per token). Two take more than
10 % less time (6, −12.0 %, suite context at 0.11.9; 16, −11.8 %); row 8 takes 9.8 % less (within its
own spread, 21.2-24.6, so no speed-up is claimed). Two rows' peaks are more than 10 % higher (10, 92
against 83 GiB, and 15, 80 against 53).

## Row 10: what is regressed and why

- **Decode**: 42.34 and 40.82 ms/token on rc2 (rc1: 40.98 and 40.94) against 20.31 at 0.11.9 (presplit
  variant 19.10); prefill 150.0 / 148.7 ms; 128 tokens as before. The decoded text is the same in every
  0.12-line run (both candidates, macOS 26.6.2 and 27.2.1) and matches 0.11.9's for its first ~300
  characters, then takes other words ("accessed and used by the model's processing units" against
  "accessed and fed into the model's computation units"). Not compared with a CPU reference; whether jax
  0.12's MaxText or the plugin moved this bf16 greedy decode is not established.
- **Cause** (read-only investigation on rc1, `rc/blockers/workflow-result.json`, "work:row10-decode", with
  a probe that reproduces it, `rc/row10decode/`): jax 0.12 inlines scan bodies into the caller, and XLA
  then hoists their constants out of the loop region into `main`. The plugin's constant folding
  (`FoldConstants`) treats a value as constant only when it is built from constants in the same region,
  so it stops folding there. MaxText's YaRN rope table ([163840, 32] complex64, 40 MiB, built from
  `jnp.arange` on every call) was folded once at compile time at 0.11.9 and is now rebuilt inside every
  layer loop on every call: 220 more kernel launches and 19.5 ms more GPU time per decode step (2406 →
  2626 launches, 17.4 → 37.0 ms), and the same fixed cost per prefill. Everything else in the programs
  matches 0.11.9.
- **The fix** (constant folding across the loop boundary) is drafted in the worktree `j012-foldhoist`
  (an uncommitted change and a new test), validated on the probe and the plugin's test phase
  (`rc2/foldhoist/`); it is not reviewed, not committed, not
  measured on row 10, and in neither candidate. It is follow-up material (0.12.0.1).
- **The presplit cell has no number** on either candidate (3 of 3 stopped at load each time), and the
  main cell got a number 2 of 3 times on each. The load's peak is MaxText's initial device state
  overlapping the checkpoint restore's host arrays; 0.11.9 peaked at 83 / 87 GiB and also touched
  free = 0 there.

## Memory: only the two MaxText rows grew

- Rows 3, 7, 8, 9, 12, 17a, 17b, 21 and 15d: peaks within 2 GiB of 0.11.9 (table above).
- **Row 15**: peak 64 GiB in the first reading and 80 in the re-draw (a two-sample spike at the end of
  the load), against 53; after the load it holds 62-64 GiB until the process ends, against 26-28 at
  0.11.9 (min-max of the last ten samples). Within its approved budget of 92 GiB.
- **Row 10**: 92 and 96 GiB in the runs that finished, 91-107 at the stops, against 83 (plain) / 87
  (presplit); held during decode 65-78 and 72-74 GiB.
- **Cause** (shakedown record `rc/shakedown-2026-11-25.md`, sections 3-7, measured on rc1 under macOS
  26.6.2): the held memory is the macOS allocator's large-block cache keeping the loader's freed host
  copies (orbax reads each tensor into `np.zeros`, converts it, then `jax.device_put`s it). With
  `MallocLargeCache=0` row 15t held 18 GiB (its 15.26 GiB parameter set plus little else) and row 10
  30-31 GiB. The staging pool adds about 12 GiB on row 15t because pooled staging no longer reuses the
  blocks the loader freed. Row 10's peak is its initial device state (40-59 GiB) overlapping the restore's
  host arrays. Not a Python reference, not a plugin leak.
- On macOS 27.2.1 the OS gave such a cache back by itself in batches about 13-42 s after the free, in a
  synthetic test (shakedown record, section 8). The gate's processes end 10-18 s after their load's peak
  (rows 15t and 10), so the held figures above are what a short run sees; whether a longer-lived process
  gets the memory back on macOS 27 was not measured on these rows.

## Regressions and costs (release rule 2)

Each item states what this gate measured. "Not measured by the gate" means the figure is carried from the
named source.

1. **Row 10 decode 2.1× slower** (42.3 against 20.3 ms/token; the other complete run 40.8, 2.0×).
   Regression. Cause and fix above; the fix is not in this release.
2. **Row 10's presplit cell without a number** (mem_guard stopped it during the load, 3 of 3, on both
   candidates; the main cell was stopped 1 of 3 times on each and got a number in the other two).
3. **Memory growth of rows 15 and 10** (peaks 64-80 against 53 GiB and 91-107 against 83-87 GiB; held
   62-64 against 26-28 GiB on row 15). Regression (memory). No other row's peak moved by more than
   2 GiB.
4. **Five rows 1-3 % slower than 0.11.9** (limited performance regressions, named here as the release
   checklist requires for Oleg's 2026-11-22 allowance): row 9 R1-Distill-32B 204.0 against 198.3
   ms/token (+2.9 %, read once); row 1 gemma4-31B 126.3 against 123.2 (+2.5 %); row 19 MaxText training
   369.5 against 362.6 ms/step (+1.9 %); row 18 LoRA 116.5 against 115.1 ms/step (+1.2 %); row 3
   gemma4-26B-A4B 31.5 against 31.2 ms/token (+1.0 %). Every one crosses the OS change and jax 0.12; none
   was re-measured against the 0.11.9 plugin on macOS 27.
5. **First run of a program with a new plugin binary reads slow on macOS 27**: row 15t +30.5 % (347.0
   against its re-draw 266.0), row 21 +8.8 %, row 8 +16 % against its re-draws; the same on both
   candidates. The re-draws are the cells.
6. **First calls slower than on 0.11.9** (LAUNCH.md, measured 2026-11-22 on macOS 26.6.2 against the 0.11.9
   plugin: LoRA's first step about +0.6 s / 9.5 %, gemma4-12B's +0.64 s / 10 %, texmo's cold sweep
   1.034×). This gate, against 0.11.9's gate records (different OS, different
   sessions): row 18's first training step 6.89 s against 5.44 s (+27 %); row 2's warm-up 7.37 s
   against 6.07 s (+21 %); row 4's warm-up 3.44 against 2.66 s; texmo's first calls 1.108× as long (geomean over
   223 configurations; the sweep's first configuration 2.39 s against 0.17 s). Larger than LAUNCH.md's
   figures; not separated from the OS change.
7. **Staging pool** (LAUNCH.md): six 1 GB arrays put and deleted per round run 1.75× slower at the
   4096 MB cap; a put more than 10 s after its block's last use pays about +33 ms per GB. Not measured by
   the gate. Also the pool's part of row 15's held memory (item 3).
8. **texmo `tc027`** (`bits.1+bp|rnn.4.gelu-norm-suffix.2-dense.1.tanh` b1 l4096) runs at two speeds on the
   new runtime: rc2 3.2535 ms (0.867× 0.11.9's 3.7528), rc1 3.7378 (0.996×). Not a cost; named because it
   moves the sweep's geomean.
9. **texmo's intermittent configurations**: `mid03-b16l256` (about 1 run in 25 since 2026-11-02, on six
   binaries; the release checklist's known-trap entry 29) and `db08-b4l1024` (about 1 run in 100 on rc1
   and on the 0.11.9 plugin, section *rc1's gate*). Both passed in rc2's correctness leg.
10. **Carried from the alpha** (README, *Known costs in this alpha*), re-checked where the gate measures
    it:
    - the one texmo configuration +7 %: this gate +6.2 % (0.9529 → 1.0122 ms); still the only
      configuration more than 5 % slower than 0.11.9's sweep;
    - cold start when kernels are not in the OS shader cache, and first calls: item 6;
    - bf16 recurrent scan kernels +1.5-2.5 % on about half of texmo's bf16 rows: the gate's sweep holds
      2 bf16 configurations, both faster than 0.11.9 (geomean old/new 1.092, i.e. 1.09× faster; new/old
      0.915); texmo's bf16 sweep is not part of the gate;
    - not measured by the gate, carried with their README figures: signed integer `//` and `%` 1.30-1.38×;
      max-pool gradients / JVPs with a window dimension past 64 1.03-1.11× (the window-select costs) and
      the other pooling notes; complex `tanh` in fused code 1.3-4×; host callbacks about twice the per-call
      overhead; the no-alias copies; compile blocking other threads; host linear algebra; a failing execute
      +74 µs; the signed-zero folds after reduces; `lu_solve` exports not loading on older plugins.
11. **Rows 8 and 21's hub revisions moved** (2026-11-07, chat template and tokenizer config only; the
    loaders read neither; `hub-revisions-2026-11-22.md`, rechecked 2026-11-25 and 2026-11-26 with the same
    result). No "Cannot find special token" retry in rc2's row 8 / 21 logs.
12. **Reference changes that are jax's**: the jax-CPU comparator timings (row 19's CPU step 1397.7 →
    2001.1 ms, row 14's CPU decode 143.2 → 105.0 ms/token), MaxText's CPU texts and token streams on jax
    0.12, row 19's initial parameters (jax 0.12's `jax.nn.initializers.normal` moved by 1 ULP, the
    campaign plan's section E3; not re-measured by this gate), and 22 texmo norm / rmsnorm backward
    configurations whose AD sums jax 0.12 reorders (`scripts/release/texmo_gate.sh`). The texmo step
    passed; no delta is attributed to them.
13. LAUNCH.md's "the gate ran with the real-cap tests' ~1.7 GB kernel leftover" was written for a gate
    that starts with the real-cap tests. This gate ran them last, but it ran in the same boot as rc1's
    gate, so the leftover of rc1's real-cap run (wired memory +1.9 GB) was present throughout, and of
    rc2's own (+1.9 GB more) during the three re-draws.

## rc1's gate (2026-11-25), where it differs

Same order of risk, same OS, the evening before (gate directory `release-gate/2026-11-25`, orchestrator
log `rc/os27/gate_by_risk.log`). Tooling verdict `Overall: REGRESSION`.

- **`ingest_test.py` failed three governor checks** ("sys ceiling, 16 MB pieces …: refused at the
  ceiling, not short of it": −367, −437 and −442 MB past it, tolerance −160 MB). Cause: on Darwin 27
  `vm.page_free_count` is the global free queue only; the kernel's free count also holds the per-CPU
  queues and, on this memory-tagging hardware, four tag-storage counters, so the governor counted
  0.4-1.9 GB of free pages as claimed and refused or paced that much early. macOS 26 is unaffected. Fixed
  by `27c6812`; rc2's `ingest_test.py` reads "0 failed".
- **texmo correctness 105/106**: `db08-b4l1024` (`tokens.32.fold.oh|lrnn.4.4`) FAILed with worst=inf at
  out[19]. It is an intermittent configuration, not a 0.12 regression: alone it passed 9 of 9 reruns; on
  macOS 27.2.1 it FAILed 4 times in 360 runs on rc1 and 2 times in 360 on the 0.11.9 plugin
  (`rc/os27/db08/steps.log`), every FAIL with worst=inf (texmo draws a new model each run, and this
  `lrnn.4.4` model blows up for some draws). Not measured on rc2 beyond its gate run, which passed.
- **The bazel tests**: 7 of 7 served from cache (section *Conditions*).
- Everything else agrees with rc2 within noise, row by row (`gate_numbers.out`, "rc1 vs rc2"): the jax
  suite is identical (29,582 / 126, 2 fixed); texmo speed 1.1819× the anchor, 1.0375× 0.11.9's sweep;
  the battery rows within 1 % of rc2 (row 14 25.51, row 19 369.0); the C3 rows within about 3 % (row
  17b's in-sequence 2152.7 against rc2's 2088.8, re-draw 2097.6), except row 8's re-draw (23.0 against
  rc2's 21.2, both first readings 24.6); row 10 40.98 / 40.94 ms/token with the third attempt stopped,
  the presplit cell stopped 3 of 3; peaks within 2 GiB of rc2's, except row 10's runs, which spread over
  92-100 GiB on rc1 (main cell 92 / 100 / 94, presplit 96 / 99 / 100) and 91-107 GiB on rc2. The
  real-cap tests passed (29 passed; the buffer test passed).

## Known issue outside the plugin: macOS 27.2.1 can freeze after very large frees

Two kernel watchdog panics on 2026-11-25 in synthetic tests on this machine (record:
`rc/shakedown-2026-11-25.md`, sections 8-9; logs `rc/cacheoom/`):

- **Panic 1 (froze 18:32:39; panic report 18:35)**: a probe that freed 46 GiB of 1 GiB malloc blocks and then allocated GPU buffers
  fast through the plugin with its memory governor off froze the machine 12.8 s after the free, with
  18-21 GiB free, memory pressure level 1 and no swap; "watchdog timeout: no checkins from watchdogd in
  92 seconds". Not an out-of-memory. It coincided with the OS's first scheduled drain of the freed blocks.
  The same run repeated with the shipped governor did not freeze (it refused cleanly at 57 GiB live).
- **Panic 2 (19:18)**: a plain Python + numpy + mmap program, no jax, no plugin, no GPU, froze right at
  the free of the 46 GiB, with 65.9 GiB free and pressure level 1 ("no checkins from watchdogd in 93
  seconds").
- Two panics in about 32 runs that freed such a cache; the other runs passed, or stalled the machine for
  5-50 s and recovered. The common element is the OS reclaiming tens of GiB of freed large malloc blocks;
  model loaders do exactly that (row 10's checkpoint restore leaves about 47 GiB of freed host blocks in
  that cache, shakedown record section 7). Not a metaljax bug; the cause inside the OS is
  not established, and neither is whether `MallocLargeCache=0` avoids it on macOS 27.
- **Neither gate met it.** The machine has not rebooted since 19:18 on 2026-11-25 (`kern.boottime`):
  both gates' twelve row-10 runs, their rows 15, 12, 9 and 8, and both real-cap runs ran in that boot.
  Panic experiments on this machine stopped after Oleg proposed moving them to another Mac; a C
  reproducer (`rc/cacheoom/repro/malloc_free_repro.c`) is on the Mac mini, which is still on macOS 26.6.2.
  The Apple bug report is listed as open in the campaign notebook (not filed).

## After the gate: the release's files on macOS 26.6.2 (2026-11-27)

Not a gate step. A wheel built from the rc2 bundle by `scripts/build_native_wheel.sh` before the README
was final (sha256 `e51453eb…`, verify-wheel OK against this gate's identity: the same plugin, MLX runtime
and loader files as the release wheel, which differs in its metadata) was installed in a fresh Python 3.13
environment on a Mac mini (M4, 32 GiB, macOS 26.6.2 25G83; jax and jaxlib 0.12.0.1, numpy 2.5.5; no
`mlx`). pip accepted the `macosx_26_0` tag, the plugin loaded, and `2 * jnp.array([1, 2, 3])` printed
`[2 4 6]` on `MetalDevice(id=0)`. Then this repository's `tests/` from R, copied there (without
`test_model_gate_report.py`, which tests the gate tooling and needs `scripts/`):

- First run: **5,887 passed / 4 failed / 23 skipped / 140 xfailed** in 639 s. The 23 skips: 20 need a C
  compiler to build the buffer-cap interposer (that machine has none), 3 need 16-26 GB of device memory.
- The 4 failures, all passing on a rerun (`rerun4.log`, 6 passed with the rest of their file): two
  `jax.export` round trips needed the `flatbuffers` package, which the environment lacked; and two
  `test_command_buffer.py` scan probes were refused by the memory governor with `RESOURCE_EXHAUSTED`
  ("the machine would have 24.2 GB of unreclaimable memory claimed, over the 24.0 GB
  METALJAX_MEM_SYS_MB ceiling ... the machine has 32.0 GB total, 0.7 GB free ... this process holds
  3.7 GB") while another user's desktop session held most of the machine; the rerun had 18 GiB free.
  The governor's message agrees with `vm_stat` taken at the start of that run (38,162 free pages, 0.6
  GiB), which is the first reading of `27c6812`'s Darwin 26 path outside this machine.
- So: 5,891 passed, 23 skipped and none failed, with the same 140 expected failures as on the M5 (6,054
  tests; the M5's 6,070 include the 16 of the tooling test). This is the release's only run on macOS 26 and its only run on a chip other than the M5 (no NAX
  path, no memory tagging). The jax suite, texmo, the plugin's own suites and the model rows did not run
  there.
- Logs: `~/.cache/metaljax-bench/logs/jax0120/release/wheel0120/mini-26.6.2/` (`pytest.log`,
  `pytest.xml`, `rerun4.log`, `environment.txt`).

## Deferred to the follow-up (0.12.0.1 and later)

- **Row 10's fold fix** (worktree `j012-foldhoist`, drafted; constant folding across the loop boundary
  jax 0.12's inlining creates).
- **The allocator-cache work** (worktree `j012-allocflush`, staged, `METALJAX_ALLOC_FLUSH`, default off):
  the only in-process lever found is a private call (`mach_vm_deferred_reclamation_buffer_flush`); using
  it is Oleg's decision. Also the staging pool's defaults (Oleg, 2026-11-25: "evaluate the gains
  afterwards and possibly relax this restriction in a quick followup").
- **The memory-governor overhaul** Oleg asked for ("good enough for 0.12 with the goal to overhaul the
  memory management in a followup"): refuse as rarely as possible, legible errors over panics, and a
  governor that does not count the allocator's stale cache as claimed (it refused early in the panic-1
  repeat because of it).
- **A run-time check of the governor's free terms**: `27c6812` chooses one term list per Darwin version
  and nothing compares the sum with the kernel's own count at run time; a cross-check was written and
  left out of the release (unreviewed; it could reach a false verdict while another process polls).
- The gate driver's bazel test without `--nocache_test_results`.

## Not done or not verified

- No paired run of the 0.11.9 plugin on macOS 27 for any model row: every 0.11.9 comparison crosses the
  OS change (only texmo's db08 rate run is paired).
- `27c6812`'s Darwin 26 path (unchanged single read) did not run in the gate: macOS 26 is gone from this
  machine. It ran once after the gate, on the mini (section *After the gate*). Its Darwin 27 path for
  Macs without memory tagging (M1-M4) is inferred, not measured (the mini is still on 26.6.2).
- The plugin's bazel tests ran 4 of 8 on rc2 (the rest from cache); no uncached `bazel test //...` on the
  rc2 binary itself.
- The first-run effect's cause; rows read once may include it.
- Row 10 with the fold fix; row 10's and row 15's memory with `MallocLargeCache=0` on macOS 27; why row
  10's decoded text differs from 0.11.9's after ~300 characters.
- The texmo intermittent rates were measured on rc1, not on rc2.
- Not part of the gate (as at 0.11.9): row 20 (excluded), the comparator stacks (mlx-lm, llama.cpp,
  torch-MPS), texmo's bf16 sweep and its 106-configuration speed sweep, the `jax.export` harness sweep,
  the model-sized command-buffer canaries. The staging-pool costs were not re-measured.
- Release steps after this report (2026-11-27, on Oleg's answer above): the docs commit, the wheel built
  from the frozen rc2 bundle and its smoke tests, and the TestPyPI upload.
- Published to PyPI on 2026-11-29 (21:51 UTC), on Oleg's go-ahead of that day: one file,
  `metaljax-0.12.0-py3-none-macosx_26_0_arm64.whl`, sha256 `1777e13f63146abf9eb2536b9cf8e0530cc1f0825f0e7888cf5afbe79136f726`
  (89,385,171 bytes), built at `4e8a8fc` from the rc2 bundle; the file TestPyPI received on 2026-11-27,
  and PyPI's recorded sha256 equals it. Right before the upload RELEASING.md's step-6 check was repeated
  (verify-wheel record, sha256, gate identity `bcc1c2cf…` of this gate). After it, `metaljax==0.12.0`
  was installed from PyPI alone into fresh environments: Python 3.12, 3.13 and 3.14 on the M5 (macOS
  27.2.1) and Python 3.13 on the mini (M4, macOS 26.6.2). Each resolved jax and jaxlib 0.12.0.1, ran
  `2 * jnp.array([1, 2, 3])` on `MetalDevice(id=0)`, a jitted gradient and the RNG (the M5 ones a scan
  too) with the same values, and the installed plugin hashed to rc2's `07ccf7b6…`. Before that, on
  2026-11-27, the TestPyPI install had run this repository's `tests/` on the mini: 5,891 passed, 23
  skipped, 140 xfailed, none failed, in one run (the section *After the gate* describes the earlier run
  of a trial wheel there). Logs: `~/.cache/metaljax-bench/logs/jax0120/release/wheel0120/`
  (`pypi-upload.log`, `pypi-verify.log`, `pypi-verify-mini.log`, `mini-26.6.2-testpypi/`).
- Still Oleg's: the tag (`v0.12.0` on `4e8a8fc`, the commit the wheel was built from) and the push. (The
  regenerated whitelist pair was committed on 2026-11-29; section *Stage A*.)
