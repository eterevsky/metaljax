# Releasing metaljax

Two halves: the **release gates** (steps 0–5 — prove the tree is good, get
Oleg's greenlight) and the **upload mechanics** (steps 5.5–7 — build, smoke,
publish).

One wheel covers all supported Pythons — `metaljax-X.Y.Z-py3-none-<tag>.whl`,
the tag being the one `hatch_build.py` declares (`build_data["tag"]`) —
because the PJRT plugin embeds no CPython at all. **Wheel only, no
sdist**: the plugin is built with bazel against a pinned XLA workspace and
links our vendored MLX runtime, none of which an sdist could compile at
install time.

---

## The canonical checklist

### 0. Preflight

- Working tree clean (`git status`), everything intended for the release
  committed.
- Version bumped in **both** places:
  - `pyproject.toml` → `[project] version`
  - `src/metaljax/__init__.py` → `__version__`
- Raw gate data from the *previous* release committed under `notes/data/`
  (topconfs JSONL, model-bench JSONL, pinned-failure list) so the new run
  has an anchor to diff against.

### 1. Local test suite

```bash
cd /Users/oleg/metaljax
.venv/bin/python -m pytest tests/
```

All green, no skips you did not expect. Baseline: **6,070 tests** at
0.12.0 (5,930 passed + 140 xfailed, the release gate of 2026-11-26); the
case list grows, so compare failed and xfailed ids, not totals. Everything runs through
the plugin, so pin the binary under test with `METALJAX_PLUGIN_PATH` when
it matters.

Then the plugin's own suites (they are the differential ones):

```bash
.venv/bin/python plugin-native/execute_test.py
.venv/bin/python plugin-native/ingest_test.py
cd plugin-native && bazel test //... && cd ..
```

The tests that meet Metal's live-buffer cap (`tests/test_gc_hook.py`'s cap
children, `buffer_layout_test`'s fill — the no-panic contract's
RESOURCE_EXHAUSTED at the cap) meet a tenth of it by default, through a
test-only interposer (`plugin-native/metal/rsrc_limit_interpose.c`; pytest
builds it with clang, `buffer_layout_test` re-executes itself under the copy
bazel builds and FAILS if the cap did not come down). The reason: on macOS
26.5 a process that has held more than 65,536 Metal resources leaves ~188
bytes of wired kernel memory per resource of that peak behind until a
reboot — ~92 MB per process at the real cap, and ~650 such processes leave
the machine unable to allocate Metal buffers at all. Once per release
candidate, on the RC binary (and whenever a change touches the cap's
recovery paths: `runtime/host.cc`'s collector, the recovery rungs it names),
run them at the real cap as well:

```bash
METALJAX_TEST_BUFFER_CAP=real .venv/bin/python -m pytest tests/test_gc_hook.py
cd plugin-native && METALJAX_TEST_BUFFER_CAP=real \
    bazel test //metal:buffer_layout_test --test_env=METALJAX_TEST_BUFFER_CAP \
    && cd ..
```

That costs the machine ~1.7 GB of kernel memory until the next reboot (17 cap
children and one fill); `zprint iokit.OSSet` shows the pool it draws on
(~1.28M records is all of it).  At the real cap `buffer_layout_test` still
re-executes itself under the interposer, with Metal's cap left alone: its
host transfers at the cap need the interposer's switch that refuses Metal's
no-copy wraps (a wrap is not counted against the cap), and it fails if the
interposer is missing or lowered the cap after all.  Its pass line is
`PASS: 335 checks, 0 failures` after `limit: filling a cap of 499000
(Metal's own, ...)`.  `--test_env=METALJAX_TEST_BUFFER_CAP=real-dry` checks
that setup (the interposer in the process, Metal's own cap, the switch)
without filling the cap; it is not the real-cap run, and its last line says
so.

**For a release candidate they run FIRST, before the gate** (Oleg,
2026-11-22: "Rather run them first, while I'm next to the machine."):

1. the release candidate is frozen (its bundle `P`);
2. with Oleg at the machine, the real-cap tests run on `P` as an
   invocation of their own, `scripts/release/rc_gate_run.sh "$P"
   "$GATE_DATE" CAP` (the launch line below, phase list `CAP`): under the
   machine lock, with the identity check, `zprint iokit.OSSet` before and
   after, and `bazel shutdown` at the end; its logs go to
   `<gate dir>/driver-cap/`; to abort it, `kill -TERM <driver pid>` (the
   first line of `driver-cap/steps.log`), then `bazel shutdown` in
   `plugin-native`, as "To abort" below;
3. recommended: Oleg reboots. That frees the 1.7 GB the big model rows'
   envelopes do not budget for. A reboot wipes `/tmp` — the machine lock
   directory with it, and the session scratchpads; the frozen bundle, the
   gate directory and the bazel output bases survive;
4. the gate proper runs afterwards, unattended: `rc_gate_run.sh "$P"
   "$GATE_DATE" V,G,C3 [rows]` into the same gate directory (its logs in
   `<gate dir>/driver/`; the CAP run does not block it; `CAP,V,G,C3` for
   that `GATE_DATE` is refused, CAP having run already). Its
   `machine-state.txt` starts with `zprint iokit.OSSet`, which shows the
   pool is low again after the reboot.

Without the reboot the same hold may be `CAP,V,G,C3` instead: CAP first,
the 60 s pause, then the rest; the gate report then says the gate ran with
the leftover. Outside a release candidate (a change to the cap's recovery
paths) the two commands above are enough.

### 2–4. Release gates (overnight, one command)

```bash
nohup scripts/release/run_gates.sh > ~/gates.log 2>&1 &
```

Runs steps 2, 3, 4 **strictly sequentially** (each wants the whole GPU),
continues past a failing gate so one overnight run yields the complete
picture, and finishes by consolidating everything into a single markdown
report. Everything lands in
`~/.cache/metaljax-bench/logs/release-gate/<date>/`; the final line is
`RELEASE_GATES_DONE overall=<VERDICT> failed_steps=N dir=…` and the exit
code is the overall verdict's (`summary.py`'s): 0 PASS/WARN, 1 REGRESSION,
3 INCOMPLETE, 4 REGRESSION-ACCEPTED, 2 harness error (`overall=ERROR(…)`).
**The verdict is `overall=`, never `failed_steps`.** A partial batch
(`--only jax|texmo|models`) prints `overall=PARTIAL(<verdict>)` and never
exits 0; after re-running one step, the gate's verdict is
`.venv/bin/python scripts/release/summary.py --gate-dir <dir>` (exit code as
above), over every step's record in that directory. One gate directory
measures ONE identity: a step refuses (exit 2) a directory whose
`plugin.txt` holds another binary's records — after a re-freeze use
`GATE_DATE=<date>-<tag>`. Budget **about 1-1.5 h**: 0.11.9's run took 64 min
(jax 24.0 min, texmo 17.8 min, models 22.2 min; its `steps.tsv`),
0.12.0a1's jax step 35.7 min, and 0.12.0's run 53 min (jax 16.9 min,
texmo 17.7 min, models 18.3 min; the gate of 2026-11-26).

**The overnight run of a release candidate is ONE machine-lock hold** over
the local suites (step 1), this command and the big-memory model rows,
driven by `scripts/release/rc_gate_run.sh` from a clean environment, as a
background job of the main agent's own Bash tool (`run_in_background`, so
the agent is told when it exits; a workflow-hosted agent kills its
background children):

```bash
env -i HOME="$HOME" PATH="$PATH" USER="$USER" TMPDIR="${TMPDIR:-/tmp}" \
  nohup bash scripts/release/rc_gate_run.sh "$P" "$GATE_DATE" V,G,C3 \
  > ~/.cache/metaljax-bench/logs/release-gate/rc-"$GATE_DATE".out 2>&1
```

(no trailing `&`: the Bash tool backgrounds it; `nohup` keeps a hangup from
aborting the run; no outer `caffeinate`: the driver keeps the machine awake
itself, and a launch through one still ends since fix round 5, when the
driver stopped waiting for caffeinate's helper.) The real-cap run of step 1
comes BEFORE it, with Oleg at
the machine: the same line with the phase list `CAP` (output
`rc-"$GATE_DATE"-cap.out`), then the recommended reboot (step 1). Phases
always run in the order CAP, V, G, C3; CAP only when named.

It refuses (exit 2, nothing run) an inherited `RELEASE_GATE_DIR` /
`GATE_DATE` / measured knob, and other variables that move a download or a
measurement (`XDG_*` — huggingface_hub's cache is
`$XDG_CACHE_HOME/huggingface` —, `LC_*`, `LANG`, `BASH_ENV`, `ENV`,
`BASH_FUNC_*`, `SHELLOPTS`, `BASHOPTS`, `CDPATH`, `GLOBIGNORE`, `GIT_DIR` &
co., proxies, CA bundles, …: a deny-list; the `env -i` launch is what makes
the environment clean), battery power, a plugin outside a frozen bundle,
tracked changes, an existing gate directory or driver directory, a phase
list with blanks or empty items, CAP for a `GATE_DATE` whose `driver-cap/`
exists (CAP once per boot), a bad C3 row list; keeps the
machine awake (`caffeinate -ims -w <pid>`); takes the lock once (a 2 ms
waiter that writes the owner file itself) and runs every phase with
`METALJAX_GATE_LOCK=0`, each in a process group of its own (made by
`/usr/bin/perl`, which also puts SIGINT / SIGQUIT back to their default —
bash starts a background job with both ignored — so a phase starts as
0.11.9's chain.sh started its stages, in the foreground); checks the
identity over the four step interpreters inside the hold; shuts the bazel
server down after `bazel test`; pauses 60 s after CAP and before C3 (as
0.11.9's chain did); logs every phase's time, exit code, process group and
the machine's memory, power and bazel servers around it, and `zprint
iokit.OSSet` at the start and around CAP (one that cannot be read says so),
to `<gate dir>/driver/` — `<gate dir>/driver-cap/` for a run of CAP alone,
so the gate after it is not refused; continues past a failed phase; once
HEAD or the tracked tree moved, starts no later phase; its last line is
`RC_GATE_DONE overall=<PASS|FAIL|ABORTED> phases=… gates=… tree=… dir=…`.

**To abort: `kill -TERM <driver pid>` and nothing else** (the pid is in the
first line of `<gate dir>/driver/steps.log`, `<gate dir>/driver-cap/steps.log`
for the CAP run). The driver TERMs the running
phase's process group, waits until no process of it is left (mem_guard.sh
and the stage_c3 scripts wait for their model to exit), starts no later
phase, frees the lock and prints `RC_GATE_DONE overall=ABORTED …`; further
signals are ignored meanwhile. The abort may take up to about two minutes to
complete (a model unloading — mem_guard.sh KILLs it after 5 s —, then, during
C3, the stage's 60 s wait after a model; the identity probe); in the 60 s
pause it acts at once. Never kill workload
scripts by name first, and never KILL `mem_guard.sh` or a cell script: a
killed `run_gates.sh` or `stage_c3.sh` orphans what runs under it. Then
check that nothing of the group is left (`ps -axo pid,pgid,command | awk -v
g=<pgid> '$2 == g'`, the pgid is the `process group` of the phase's START
line) and that the lock is gone. After an abort during CAP or V run `bazel
shutdown` in `plugin-native` (an abort skips the phase's own `bazel
shutdown`, and the test actions belong to the bazel server, outside the
phase group) and check that no bazel test action is left. Keep
the Claude app and the main agent's session open until `RC_GATE_DONE`: a
session end may abort the run, or KILL the driver and leave a stale lock.

**A stale lock** (no `RC_GATE_DONE` line at all: the driver is still running
— `ps -p <driver pid>` first — or was killed with KILL; a KILLed driver's
phases run on to their end under its token).
Remove `/tmp/metaljax-bench.lock` only when BOTH hold:

- (a) no process of the run is left: for every `START` line of
  `steps.log`, `ps -axo pid,pgid,command | awk -v g=<pgid> '$2 == g'` is
  empty, and `pgrep -fl 'final_run|run_gates|stage_c3|c3_|mem_guard|run_bench|adapter_|run_model'`
  lists nothing of it;
- (b) either the owner's pid (the first field of `…/owner`) is dead
  (`ps -p <pid>` finds nothing), or there is no owner file, it is still
  missing 10 s later, and no lock-taking job is running (the same `pgrep`):
  a lock without an owner file is not by itself stale — every take writes
  the owner just after its `mkdir`, and older scripts take the lock with a
  plain `mkdir`.

Then `rm -f /tmp/metaljax-bench.lock/owner; rmdir /tmp/metaljax-bench.lock`,
and say so in the run log.

Cheap plumbing check before trusting an overnight run:

```bash
scripts/release/run_gates.sh --smoke      # under a minute (12 s on 2026-11-22), filtered/skipped workloads
```

The smoke proves the plumbing (every step writes its record, `summary.py`
consolidates, the exit code follows the verdict), not the tree: its overall
verdict can read REGRESSION on a healthy binary. Its texmo leg times ONE
sub-millisecond config, cold (2026-11-22: 0.339 ms against 0.311-0.313 in six
standalone re-draws on the same binary), and its model leg audits whatever
`B/logs/final_run.jsonl` the last battery left (on 2026-11-22: 0.11.9's, whose
row 7 read 16.6 against the ledger's 13.2). Read the per-step records.

Individual steps (each is also fire-and-forget on its own, and each accepts
`--smoke`):

#### Step 2 — JAX pinned test suite (`scripts/release/jax_suite.sh`, ~25-35 min)

Every gate step measures ONE frozen bundle. Freeze the release build first:

```bash
.venv/bin/python scripts/release/plugin_identity.py freeze \
    plugin-native/bazel-bin/metal/libmetal_pjrt_native.dylib --tag <tag>
# -> ~/.cache/metaljax-bench/frozen-<tag>-<sha8>/ : the plugin, mlx/lib/{libmlx_metaljax,
#    libjaccl_metaljax}.dylib, mlx/lib/mlx.metallib, mlx/VENDOR_STAMP, MANIFEST
METALJAX_PLUGIN_PATH=~/.cache/metaljax-bench/frozen-<tag>-<sha8>/libmetal_pjrt_native.dylib \
    scripts/release/jax_suite.sh
```

(`run_gates.sh` takes the same `METALJAX_PLUGIN_PATH`.) The step runs
`scripts/run_jax_tests.py <outdir> --python .venv/bin/python --jobs 1` over the
pinned tree `jax-v0.12.1/tests` (the pin is named once, `PIN_DIR`; which
subdirectories run, and why, is in the runner's header).

- `--jobs 1` is load-bearing. Parallel (3/4-job) runs **under-report**
  failures — the campaign lesson in CLAUDE.md item 20 (fft_test showed 3
  failures at 4 jobs, 5 sequentially). Never gate on a parallel run.
- The measured binary is the plugin + its MLX runtime + the metallib + the
  metaljax Python files (the loader) the step's interpreter resolves — one
  identity, recorded in `$GATE_DIR/plugin.txt` per step, re-checked at the end
  of each step, compared across steps by `summary.py`; every measured
  process also stamps the loader file it ran (path + sha256, from inside
  itself) into its records, and each step compares that with the identity.
  The environment rules are in "Gate knobs" below (refused variables exit 2:
  unset them); every step interpreter must have the pin's jax and jaxlib,
  and `plugin.txt` records each one with its versions.
- The step interpreter's test packages (2026-12-01). The jax step runs the
  tree's `.venv` (gatelib refuses another `MJ_PY`), and the pin's references
  were measured with these packages in it; each one decides counts:
  `hypothesis` (with its dependency `sortedcontainers`; the `.venv` has
  6.170.24 / 2.4.0 since 2026-12-01) -- the helper table's `state_test.py`
  and `hypothesis_test_util_test.py` import it at module level, so without it
  both are collection errors that the 0.12.1 whitelist no longer lists (two
  new errors, and the 187 + 9 tests they collect lost). The runner only
  prints a banner and writes `preflight.txt`; `jax_suite_diff.py` reads
  that record: a missing package the baseline was made with (a file that is
  a collection error without it collected tests in its baseline row; the
  runner's `OPTIONAL_DEPS_COLLECT`) makes the run INCOMPLETE, naming the
  package, whatever else it shows. `mpmath` -- the
  `.venv` has 1.3.0, held below 1.4 by sympy 1.14.0 (which torch pulls in),
  and the nine `FunctionAccuracyTest::testSuccessOnComplexPlane_*_complex64`
  entries are classed CPU-also-fails because of it; jax 0.12.1's own test
  requirements ask `mpmath>=1.4.1`, with which they pass on CPU and Metal
  alike (they would read FIXED). `torch` (`image_test`, +10 tests) and `rich`
  (`debugging_primitives_test` VisualizeShardingTest, +12) move per-file
  counts too, and `flatbuffers` jax.export serialization (the runner's
  `OPTIONAL_DEPS`). Adding, removing or moving one of them is a reference
  change: re-measure and commit the pair before the gate.

`jax_suite_diff.py` re-derives every count and id from pytest's own output and
the per-id outcomes record, and judges the run against
`notes/data/pinned-0.12.1-failures.txt` (FAILED ids and `ERROR <id>`
entries, each with a class) and the per-file test-level baseline
`notes/data/pinned-0.12.1-counts.csv`. A test with a failed subtest (the
unittest `self.subTest` jax uses prints only `SUBFAILED … <id>` and leaves the
parent PASSED) is a FAILED test, keyed by its parent id. Verdicts:

- **REGRESSION** — a failing or erroring test not listed; a listed entry
  classed `UNCLASSIFIED` (or unclassed) whose test fails; a file executing
  fewer tests than its baseline row; a whitelisted failure that now skips.
- **INCOMPLETE** — the run cannot vouch for itself: a missing or truncated log
  or outcomes record, a crash or timeout, a filtered or parallel run, a tree or
  jax/jaxlib that is not the pin, a binary that is not a self-contained frozen
  bundle or that changed mid-run, a pytest process that ran another loader, a
  refused or unrecorded environment, a whitelist or baseline that is not the
  committed one (tracked and byte-identical to HEAD; both sha256 and the
  HEAD commit go into `jax_suite.json` and the report), a whitelist id that
  names no test, a duplicate entry, an `ERROR` entry whose test fails without
  erroring, baseline drift (collected count changed), a `preflight.txt`
  naming a package the baseline was made with (above).
- **REGRESSION-ACCEPTED** (exit 4) — the only failing listed entries are
  classed `ACCEPTED-REGRESSION: <where Oleg's sign-off is recorded>`; never a
  PASS, the ids are printed in the step report and in the summary's overall
  line (release rule 2).
- **PASS** — none of the above. Listed ids whose own result PASSED (with no
  failed subtest) are reported FIXED, for removal on approval.

**Run-anyway pass** (2026-11-30). `notes/data/pinned-<pin>-run-anyway.txt`
lists tests upstream skips on this backend only because of a device
allow-list (`@jtu.run_on_devices("cpu")`, `if not jtu.test_device_matches([...]):
skipTest`), each annotated with the gate it bypasses and why it is
meaningful on Metal. After the normal pass the runner runs exactly those ids
in a second pytest process per file (`scripts/pytest_plugin/mj_run_anyway.py`:
it admits each listed gate for its own id only, and every other device
question in the test keeps its true answer). The headline counts above are
the normal pass's alone; the second pass has its own records
(`<file>.run-anyway.*`, `run_anyway_summary.csv`), its own baseline
`notes/data/pinned-<pin>-run-anyway-counts.csv` (committed, like the pair) and
its own section in `jax_suite.md` (its failures, errors, losses and accepted
regressions are counted in the step's headline and named in the report and in
`accepted_regressions`). A listed id that fails or errors (a teardown error
of a passing test included) and is not whitelisted with a class is a NEW
failure (REGRESSION); one that is not collected, or is collected and skipped,
or a file executing fewer tests or subtests than its baseline row, is
COVERAGE LOST (REGRESSION); one the normal pass now runs (upstream dropped the
gate), one that passed without compiling for or transferring to the metal
device, one that ran something on the CPU device of its own (a CPU
computation outside host callbacks, or a transfer its own code or a DLPack
import asked for), one the probe cannot vouch for, baseline drift, and a
missing or unreadable second-pass record, are INCOMPLETE. No list (or an empty
one), or a smoke run whose filter selects no listed file: the step is exactly
what it was before. **Helper modules**:
`notes/data/pinned-<pin>-test-helpers.tsv` (absent for 0.12.0.1; 0.12.1's names
`state_test.py` and `hypothesis_test_util_test.py`) names test
files that import a module of jax's source tree the wheel does not ship
(`jax._src.hypothesis_test_util`); the runner makes exactly those modules
importable for those files, records it in run.json, and the diff requires
the record to be the committed table's. This changes the normal pass of those
files, so the table is created together with the references it was measured
with.

New failures are not automatically fatal to the *release* — they are fatal to
the gate: discuss with Oleg; a carried regression is entered BY HAND with the
class `ACCEPTED-REGRESSION: <where the sign-off is recorded>`.

After approval, regenerate the whitelist and baseline from the release run:

```bash
.venv/bin/python scripts/release/jax_suite_diff.py <gate-dir>/jaxtests \
    --emit-whitelist notes/data/pinned-0.12.1-failures.txt
```

It refuses (exit 2, nothing written) a smoke run, an incomplete run, and any
run whose verdict against the current whitelist + baseline is REGRESSION or
INCOMPLETE: regeneration only removes FIXED ids (each one printed as
`REMOVED <id>: FIXED …`; an entry whose test is now skipped stays, with its
annotation, printed as `KEPT`) and raises counts. A lower
executed count needs `--accept-coverage-drop <file>`, collected-count drift
`--accept-baseline-drift`; both are written into the csv and reported. A pin
move (no whitelist for the new tree yet) uses `--bootstrap --previous
<old pin's whitelist>`, which writes every id whose class cannot be carried
over UNCLASSIFIED — such a whitelist cannot PASS until a human has classed
each entry (`notes/jax-0.12-pin.md`, "How to move the pin"); it is refused
once the pin's whitelist or baseline exists, and the carried classes are
printed as reviewed by nobody. Both modes only ever write the pin's own
`notes/data/pinned-<pin>-{failures.txt,counts.csv}`, the pair the run was
judged against. A whitelist class is the annotation's first word from a
closed vocabulary (`jax_suite_diff.py` VETTED_CLASSES,
`ACCEPTED-REGRESSION: <where>`, `UNCLASSIFIED`); any other word is MALFORMED
(INCOMPLETE, and REGRESSION when its test fails). A test whose subtests
turn into skips loses coverage at the subtest level: the baseline carries
`sub_executed` / `sub_skipped` per file.
The run-anyway list and its baseline are regenerated the same way, as a
separate step after the pair (the pair's regeneration ignores listed ids that
no longer exist -- that is list maintenance -- and run-anyway baseline drift;
every other run-anyway regression refuses it). Review and COMMIT the
regenerated pair first: `--emit-run-anyway` refuses an uncommitted whitelist
or baseline (and `--emit-whitelist` always rewrites the pair's provenance
lines, so the commit is never optional). Then, on the same run:

```bash
.venv/bin/python scripts/release/jax_suite_diff.py <gate-dir>/jaxtests \
    --emit-run-anyway notes/data/pinned-0.12.1-run-anyway.txt
```

It keeps every entry with its annotation and drops (printing `REMOVED <id>:
<why>`) only ids that no longer exist, that upstream now runs, that touched
no Metal device, or that ran something on the CPU device of their own; it
refuses (exit 2) a smoke or incomplete run, references that are not the
committed ones, a normal pass that is not clean, any listed id that fails,
errors or is skipped, a coverage loss (tests or subtests) that the dropped
ids do not explain, any other INCOMPLETE item (a listed file outside the
selection, a record the plugin could not vouch for), and baseline drift
unless `--accept-baseline-drift` is given (recorded in the csv) — a human
fixes, whitelists or removes the rest. A whitelisted listed id now passing in
the second pass is removed from the whitelist by `--emit-whitelist`
(`REMOVED <id>: FIXED in the run-anyway pass`). A new entry is written by
hand, with its gate and reason, and reviewed; a listed test must assert
something that reaches the plugin (a Metal compile or transfer in its setup
alone is not enough). Review and commit the list and its csv afterwards; the
rewritten list no longer matches the run it came from, so the next gate run is
the one that must PASS.
`scripts/release/gatetools_test.py` is the tooling's self-test (no GPU).

#### Step 3 — texmo (`scripts/release/texmo_gate.sh`, ~18 min)

1. `plugin-native/texmo_gate.py benchmarks/texmo-suite.csv` — whole-model
   correctness vs jax-CPU over every suite configuration, through the
   plugin. Baseline: **106 ok, 0 decline**. A `decline` (the plugin
   refusing a program by name) is a coverage TODO → warning; **any FAIL or
   unexpected ERROR = gate fail**, and so is an unfinished run: no SUMMARY
   line, a total that is not the CSV's 106, or a driver exit other than 0
   (1 with FAIL/ERROR lines).
2. `scripts/bench_texmo_pjrt.py top_confs.jsonl --out <gate dir>/texmo-topconfs-$GATE_DATE.jsonl`
   — 223-config perf sweep, same route. The old output is removed first;
   every record carries the gate identity and its process's loader stamp,
   and the report refuses a sweep that did not finish (rc, SUMMARY, 223
   records) or of another identity / loader. Only after the report exists is
   the sweep copied to `notes/data/texmo-topconfs-$GATE_DATE.jsonl`; the step
   refuses to start when that path is a file git tracks. An alpha snapshot:
   `RELEASE_GATE_DIR=<alpha dir> GATE_DATE=0.12.0a1 scripts/release/texmo_gate.sh`
   (no `--smoke`). (The wheel's version is `pyproject.toml`'s and
   `src/metaljax/__init__.py`'s, never `GATE_DATE`: set both to the alpha's
   version, e.g. `0.12.0a1`, before freezing and building an alpha wheel.)
3. `scripts/texmo_topconfs_compare.py <anchor> <new>` against
   `notes/data/topconfs16k-metal-2026-08-22.jsonl` and the last release's
   sweep. Gate: geomean regression > 3 % or any single config more than
   1.3× slower, against either.

Both legs were re-pointed at the PJRT route in 0.11.6 (the Stage-1
drivers `texmo_check.py` / `texmo_topconfs.py` could not see a plugin at
all), and the anchors were re-baselined with them: the old
`texmo-topconfs-final.jsonl` is retired twice over — wrong route, and it
covers the superseded 163-config set (`top_confs.jsonl` became the
223-config 16k set at `112ae10`). The suite-CSV perf anchor, for runs that
bench the 106 suite configs rather than top_confs, is the 0.11.5 release
native arm (`TEXMO_SUITE_ANCHOR`).

Commit the new topconfs JSONL under `notes/data/`.

#### Step 4 — models (`scripts/release/model_gate.sh`, ~22 min at 0.11.9)

Wraps `scripts/model_bench/final_run.sh`, then audits:

- merges the `[maxtext] … RESULT {json}` lines from
  `final_run.jsonl.maxtext` into records shaped like `final_run.jsonl`;
- `scripts/model_bench/compare_tokens.py` — bf16 greedy streams must match
  CPU. Certified-benign tie-flip rows (`gemma4-e2b-bf16`, `llama31-8b-bf16`;
  the current one, row 4 at token 51/64, is in STATUS.md footnote 12) are warnings; a divergence on any other row is a
  gate fail, and so is a bf16 pair without both legs ok with token_ids;
- per-row timing table vs the LAST RELEASE's column of `models.md`, named
  by `LEDGER_BASELINE` in `scripts/release/model_gate_report.py` (today
  `0.12.0`; a missing column is a gate fail), `models.md` itself tracked
  and byte-identical to HEAD; flagging rows regressed > 10 % and rows newly
  failing (both gate fails). Move `LEDGER_BASELINE` after a release ships;
  appending this release's column (4.5) does not move the baseline. A row
  in `HELD_BASELINE` (today row 10, held on `0.11.9`: "The big-memory rows"
  below) is listed with the held column's figure, named in the cell and
  the note, never the `LEDGER_BASELINE` cell; a ledger without that
  column's figure for it is a gate fail;
- provenance: the report reads exactly `final_run.jsonl{,.maxtext}`, and
  every record must carry this gate's identity, a start time inside the
  step and the platform its backend names (`final_run.sh` sets
  `JAX_PLATFORMS` per cell).

**Locking:** `final_run.sh` grabs `/tmp/metaljax-bench.lock` per cell (owner
file; it only ever removes a lock it holds) — the wrapper deliberately adds no
outer lock. With `METALJAX_GATE_LOCK=0` (a caller holding the lock for the
whole gate, the same switch steps 2 and 3 honour) it takes none, so one outer
hold covers the battery and nothing can run between its cells; 0 is accepted
only while the lock's owner pid is the script or one of its ancestors (as
in steps 2 and 3 and the big-row scripts since fix round 5: a 0 beside
another job's lock is refused). Nothing else
may touch the GPU while it runs.
`final_run.sh` runs the scripts of its own tree and prints each cell's
environment; the identity's Python side is hashed for all three venvs it uses.

`final_run.sh` **appends** to `final_run.jsonl.maxtext` instead of truncating
it (the wrapper rotates the old side file away first). Its old trailing texmo
re-baseline is gone (step 3 owns the sweep); the wrapper still guards the
retired anchor `notes/data/texmo-topconfs-final.jsonl` against being
rewritten.

#### The big-memory rows (`scripts/model_bench/stage_c3.sh`, ~55 min at 0.11.9)

Rows 8, 9, 10, 12, 15, 17 and 21 are not in `final_run.sh` and step 4 does
not judge them. `stage_c3.sh [rows] <gate dir>` measures them on the same
bundle, one guarded process per cell, each at the envelope Oleg approved
(mem_guard budget, system / RSS guards, governor, stream throttle,
compile-bytes cap, settle prechecks and sleeps, decode lengths,
METALJAX_DEBUG: the 0.11.9 stage C3's, set per cell; an inherited one is
refused), then row 7's two standalone re-draws (`c4r7`; `c4r3` and `c4r17b`
on request). The maxtext rows run on `maxtext/venv0121`. Row 20 is excluded
(2026-09-28) and does not exist there. Records and logs go to
`<gate dir>/c3/`, indexed in `cells.tsv` (time, tag, bench id, exit status,
outcome, identity, record, flight log); every record carries
`METALJAX_GATE_IDENTITY`. The outcome is `ok` or why the cell has no
number (`NO RECORD`, `NO NUMBER: ok=false …` — run_bench.py exits 0 on a
RESOURCE_EXHAUSTED —, `NO NUMBER: no RESULT line`, `IDENTITY …`); such a
cell, or one that exited non-zero, fails the stage (exit 1, `CELL <tag> NOT
OK` in `c3/driver.log`). The cells are judged by hand against `models.md`'s
last release column, > 10 % slower = regressed, as in
`notes/release-gates-0.11.9.md` "Stage C3"; a guard kill or a clean
RESOURCE_EXHAUSTED is a no-panic data point, never a pass.

**Exception: row 10's speed, and the peak memory of rows 10 and 15, are
judged against 0.11.9, not 0.12.0.** 0.12.0 shipped over these regressions,
accepted by Oleg for that release only (`notes/release-gates-0.12.0.md`,
*Verdict*), so those 0.12.0 figures are not a baseline (row 15's 0.12.0
speed cell, 266.0 against 265.5, is not a regression and is one):

- row 10 (`row10m`) speed against **20.3 ms/token** (`models.md`'s 0.11.9
  cell; 20.31 unrounded), never the 0.12.0 cell's 42.3; its presplit
  variant against **19.1** (`models.md` note ᴿ; 0.12.0 has no number);
- peak memory (flight-log footprint; `models.md` has no memory column)
  against 0.11.9's own flight logs, as tabulated in
  `notes/release-gates-0.12.0.md` *Stage C3* and *Memory*: row 15 (`row15t`)
  **53 GiB** peak and 26-28 GiB held after the load, row 10 **83 GiB**
  (presplit **87 GiB**). Report the 0.12.0 figures beside them (row 15
  64-80 GiB peak and 62-64 GiB held after the load, row 10 91-107 GiB).

Delete the speed exception once the row-10 fix (constant folding across the
loop boundary, planned for 0.12.1) has shipped and its gate has measured
row 10 (with `HELD_BASELINE`'s row-10 entry in `model_gate_report.py`);
delete the memory one once a fix for the memory growth has shipped and been
measured the same way (with `ACCEPTED_REGRESSION_ROWS` there). Every other
big row's speed is judged against the `models.md` column `LEDGER_BASELINE`
names (today 0.12.0), and any other row's peak, where one is compared,
against the last release gate's flight logs (today 0.12.0's); re-check this
paragraph whenever `LEDGER_BASELINE` moves (4.5). `rc_gate_run.sh`
runs it as phase `C3` inside its hold; on its own it takes the lock for the
whole stage (`METALJAX_GATE_LOCK=0` only when a caller of the script holds
it: refused when no lock with an owner exists, or when the owner's pid is
not the script or one of its ancestors — another job's lock). No script of
the stage exits while its cell's model is loaded, so a killed stage never
frees the lock early; and before each cell, and before it ends, the stage
waits until no model process of an earlier cell is left (the pid in its
flight log's header, counted only while it is still that process: a
`scripts/model_bench/` command, not the stage or an ancestor of it, started
no later than the flight log — pids wrap every 20-35 min, and a stale log of
an earlier run into the same gate directory must not hang the stage), then
60 s more when it did wait, so a `mem_guard.sh` or cell script KILLed by
hand does not start the next cell beside a loaded model; the stage's own
exit (a TERM included) waits the same way before it frees a lock it took.
`mem_guard.sh` KILLed in the milliseconds between starting its model and
writing the flight log's header leaves a model no log names: one more
reason never to KILL it.

### 4.5 Docs

Update, in this order:

- `STATUS.md` — the per-benchmark rows with the new numbers/footnotes.
- `benchmarks/texmo.md` — append a column/row for this run (geomean vs the
  previous anchor, checks, raw file).
- `models.md` — append the new run column (transposed ledger:
  benchmark rows, run columns). The gate's per-row table is the source.
  After the release ships, move `LEDGER_BASELINE` (model_gate_report.py),
  `TEXMO_PREV_RELEASE` (texmo_gate.sh) and DEFAULT_REFS (texmo_gate_report.py)
  to it, and `LAST_RELEASE_BUNDLE` (model_gate_report.py) to its frozen
  bundle; re-check the exception paragraph of "The big-memory rows" above.
  A row the release shipped over a regression on keeps its older baseline
  (today row 10's speed and the peak memory of rows 10 and 15, against
  0.11.9; `HELD_BASELINE` / `ACCEPTED_REGRESSION_ROWS`) until its fix has
  shipped and been measured.
- `docs/benchmarks.md` — the model table (a column for this release; the
  previous release's column becomes the comparison column), its footnotes
  and the texmo paragraph, from the gate's per-row table and texmo report.
  Every number in it comes from the release binary (release rule 1).
- `CHANGELOG.md` — a new section `## <version>` at the top, newest first:
  what changed, the gate's headline counts, the known costs and what the
  gate did not run. The per-release detail goes here, never into the
  README. `docs/coverage.md` and `docs/limitations.md` — update the suite
  counts and any gap or limitation the release adds or removes;
  `docs/configuration.md` for new or changed environment variables.
- `README.md` — short, and rendered on PyPI as well as GitHub: only the
  status line (current release, its jax line), at most a couple of
  one-line release highlights, the small performance table (each cell
  from the new column of `docs/benchmarks.md`, quoted exactly), the suite
  pass rate under *What works*, and any item of *What does not work* the
  release adds or removes. No per-release narrative, no full tables.
  Links from README.md to repository files are absolute
  `https://github.com/eterevsky/metaljax/blob/main/...` URLs (relative
  links do not resolve on PyPI).
- `notes/data/` — commit the raw JSONLs the gates produced.

### 5. Summary to Oleg

`~/.cache/metaljax-bench/logs/release-gate/<date>/summary.md` is the report:
per-step status, wall time, new-failure lists, perf tables, links to every
raw log, the release binary's identity and each step's environment. Overall
PASS / WARN / REGRESSION / INCOMPLETE / REGRESSION-ACCEPTED (exit 0/0/1/3/4;
an accepted regression names its ids in the overall line). Oleg greenlights
TestPyPI from it.

summary.md's overall does NOT cover stage C3 (the big-memory rows):
`stage_c3.sh` fails a cell only when it has no number or exited non-zero,
`rc_gate_run.sh`'s overall comes from the phase exit codes, and summary.py
reads nothing of `c3/`, so a row 10 at 2x its baseline still reads PASS
there. Before asking Oleg, write the C3 verdict into the gate report
(`notes/release-gates-<version>.md`) by hand and put it in front of him with
summary.md: row 10 (`row10m`) against 20.3 ms/token and its presplit cell
against 19.1; the peaks of `row15t`, `row10m` and `row10m-p` against 53, 83
and 87 GiB (0.11.9's flight logs; "The big-memory rows" above, while its
exception stands); every other C3 row against the `LEDGER_BASELINE` column,
> 10 % slower = regressed. A regressed C3 row makes the gate verdict
REGRESSION (release rule 2), whatever summary.md's overall says.

---

## Upload mechanics

### 5.5 Build and local smoke

```bash
scripts/build_native_wheel.sh \
    --bundle ~/.cache/metaljax-bench/frozen-<tag>-<sha8> \
    --gate-dir ~/.cache/metaljax-bench/logs/release-gate/<date>
# exit 0 and a last line "WHEEL_VERIFIED <path>" -- anything else: stop
W=~/.cache/metaljax-bench/wheels-vendored/native/metaljax-<version>-py3-none-<tag>.whl
uvx twine check "$W"
```

**The release artifact is that ONE file**, and only after
`build_native_wheel.sh` exited 0: it builds in a temporary directory and
moves a wheel into `wheels-vendored/native/` only once verify-wheel passed
(with `verify-wheel.json`); a wheel that failed is left as
`*.whl.UNVERIFIED`. A wheel from a plain `uv build` (`dist/`, or anywhere
else) is never a release artifact: it carries whatever plugin and MLX the
tree has, unverified.

Both arguments are required — there is no default (the old fallback to
`logs/mlx-vendoring/frozen-path.txt` is gone, and so is taking the MLX runtime
from `src/metaljax/lib/mlx` at wheel time). The wheel's binaries are COPIED
from the gated bundle (`METALJAX_NATIVE_DYLIB` + `METALJAX_VENDORED_MLX` for
`hatch_build.py`; nothing re-signs or rewrites a dylib), the Python files are
the tree's `src/`. After `uv build` the script runs
`scripts/release/plugin_identity.py verify-wheel`, which FAILS the build
unless: the bundle still matches its MANIFEST; the plugin,
`libmlx_metaljax`, `libjaccl_metaljax`, `mlx.metallib` and `VENDOR_STAMP`
inside the wheel hash to the MANIFEST; the wheel carries nothing else but its
two Python files and dist-info; and the identity of the bundle's binaries plus
the wheel's Python files equals the identity in the gate's `plugin.txt` (the
loader in the wheel is byte for byte the one every gate step imported). The
result is written to `wheels-vendored/native/verify-wheel.json`. It also
asserts that no Stage-1 module reappeared; `hatch_build.py` refuses to build
if `metaljax.__version__` and the pyproject version disagree (they drifted
once), or if a prebuilt plugin is named without its runtime. Expect **12
files** (7 + 5 dist-info) and ~89 MB compressed (the 0.12.0a1 estimate;
0.11.9's wheel was 68 MB; PyPI's default per-file limit is 100 MB): the loader,
`metaljax/__init__.py`, the plugin, and the vendored MLX runtime
(`libmlx_metaljax`, `libjaccl_metaljax`, `mlx.metallib`, `VENDOR_STAMP`). The tag must be the one
`hatch_build.py` declares; verify-wheel also checks the dist-info: `entry_points.txt` exactly
`[jax_plugins] metal = jax_plugins.metal`, `Requires-Dist` jax / jaxlib equal to pyproject.toml's
ranges, the `WHEEL` Tag (and the file name's) equal to hatch_build.py's.
NB the build hook copies the plugin into `src/metaljax/lib/` of the tree: after
a release build the tree's default plugin is the release plugin.

Install the wheel **non-editable** into a fresh venv on a *different* Python
than the one that built it — do this on **3.12 and 3.14**, and note that
neither venv should have `mlx` in it: the wheel carries its own:

```bash
# $W: the one verified file named above (never a glob)
for PY in 3.12 3.14; do
  uv venv --python $PY /tmp/mj-check-$PY
  uv pip install -p /tmp/mj-check-$PY/bin/python "$W"
  JAX_PLATFORMS=metal /tmp/mj-check-$PY/bin/python -c \
    "import jax, jax.numpy as jnp; print(jax.devices()); print(2 * jnp.array([1,2,3]))"
done
```

### 6. TestPyPI (only with Oleg's explicit approval)

The upload is done by the main agent, and only on Oleg's explicit
go-ahead for TestPyPI. It uploads exactly ONE file, the verified wheel —
never a glob, never `uv publish`'s `dist/*` default — and checks its sha256
against `verify-wheel.json`, and the wheel's identity against the gate
directory Oleg approved, right before:

```bash
W=~/.cache/metaljax-bench/wheels-vendored/native/metaljax-<version>-py3-none-<tag>.whl
G=<the gate directory whose report Oleg approved>
.venv/bin/python - "$W" "$G" <<'EOF'     # must print OK; REFUSED = stop
import hashlib, json, pathlib, sys
w = pathlib.Path(sys.argv[1]).expanduser()
g = pathlib.Path(sys.argv[2]).expanduser()
v = json.loads((w.parent / "verify-wheel.json").read_text())
sha = hashlib.sha256(w.read_bytes()).hexdigest()
gate = (g / "plugin.txt").read_text().splitlines()[0].split("\t")[4]
ok = (not v["problems"] and v["wheel_sha256"] == sha
      and pathlib.Path(v["wheel"]).name == w.name
      and v["gate_identity"] == gate == v["identity"])
print(("OK " if ok else "REFUSED ") + w.name + " " + sha)
sys.exit(0 if ok else 1)
EOF
# only after OK:
uv publish --index testpypi --token <testpypi-token> "$W"
uv venv --python 3.13 /tmp/mj-testpypi
# PyPI first, TestPyPI as the extra index, and the exact version: TestPyPI
# has squatted names among the dependencies, and an unpinned `metaljax`
# may resolve to another version than the one just uploaded.
uv pip install -p /tmp/mj-testpypi/bin/python \
  --index-url https://pypi.org/simple/ \
  --extra-index-url https://test.pypi.org/simple/ \
  --index-strategy unsafe-best-match "metaljax==<version>"
JAX_PLATFORMS=metal /tmp/mj-testpypi/bin/python -c \
  "import jax, jax.numpy as jnp; print(jax.devices()); print(2 * jnp.array([1,2,3]))"
```

(`uv publish --index testpypi` needs `[[tool.uv.index]]` config; the
plain form is `uv publish --publish-url https://test.pypi.org/legacy/`.)

### 7. Public PyPI + git

The PyPI upload is done by the main agent, only on Oleg's explicit
go-ahead for PyPI (a TestPyPI go-ahead does not cover it), with the SAME
verified file uploaded to TestPyPI: repeat step 6's sha256 check, then

```bash
uv publish --token <pypi-token> "$W"   # one file, never a glob or dist/*
```

`git push` and the release tag (`git tag v<version>`, e.g. `v0.12.0`, and
`git push origin v<version>`) are Oleg's.

Tokens come from https://pypi.org/manage/account/token/ (create the
project-scoped token after the first upload).

---

## Gate knobs

A release gate takes its references, tolerances and verdict rules from the
tracked files and the scripts' defaults, never from the environment (fix
round 4).  `scripts/release/plugin_identity.py` records every variable of
the families `METALJAX_ MJDBG_ MLX_ JAX_ XLA_ DYLD_ TEXMO_ MODEL_ BENCH_
KERAS_ MAXTEXT_ CHECK_TOL MTL_ METAL_ VECLIB_ PYTEST_ PJRT_ PYTHON`
(`$GATE_DIR/plugin.txt`, run.json, the step records) and REFUSES an
inherited one of the families below at every step start (exit 2) unless it
is on `MJ_ENV_ALLOW` in `scripts/release/gatelib.sh` (each entry with its
reason; today `METALJAX_PLUGIN_PATH`, `METALJAX_PLUGIN_SHA256`,
`METALJAX_GATE_IDENTITY`, `METALJAX_GATE_LOCK`, `JAX_TRACEBACK_FILTERING`,
and `TEXMO_PREV_RELEASE=` empty):

| refused when inherited | when | why |
|---|---|---|
| `METALJAX_*` / `MJDBG_*` / `MLX_*` | always | the plugin reads ~40 such knobs; the loader maps `METALJAX_MATMUL_PRECISION` onto MLX's |
| every `DYLD_*` | always | library lookup (`DYLD_VERSIONED_LIBRARY_PATH` swapped libmlx under an unchanged identity) |
| every `JAX_*` / `XLA_*` (but `JAX_SUITE_*`, `JAX_SMOKE_FILTER`: next row) | always | `JAX_PLATFORMS` (where the CPU reference legs run), `JAX_ENABLE_X64`, `XLA_FLAGS` (the CPU reference's compiler), `JAX_DISABLE_JIT` (the suite op by op, without the fused paths), ... |
| `TEXMO_*`, `MODEL_*`, `BENCH_*`, `JAX_SUITE_*`, `JAX_SMOKE_FILTER`, `KERAS_*`, `MAXTEXT_*`, `CHECK_TOL` | outside `--smoke` | whitelist / baseline / anchors / suite CSV / tolerances / verdict switches / workload |
| `PYTEST_ADDOPTS`, `PYTEST_PLUGINS` | the jax step | they reach every pytest the runner starts |
| `MJ_PY` (gatelib's interpreter) | outside `--smoke` | a gate step's interpreter is the tree's own venv; every interpreter must have the pin's jax and jaxlib anyway |

| variable | default | meaning |
|---|---|---|
| `METALJAX_PLUGIN_PATH` | none — required | the plugin inside the frozen release bundle; every gate step refuses to run unless `scripts/release/plugin_identity.py check --probe` finds every library the plugin loads, and its mlx.metallib, inside the bundle, statically AND as dyld really loads it in each step interpreter; the identity (plugin + MLX + metallib + the metaljax Python files the step's interpreter resolves) is logged to `$GATE_DIR/plugin.txt`, re-checked after each step, and compared across steps by summary.py |
| `METALJAX_PLUGIN_SHA256` / `METALJAX_GATE_IDENTITY` | set by gatelib | pin the expected digest / identity for later steps |
| `METALJAX_GATE_LOCK` | 1 | take `/tmp/metaljax-bench.lock` around steps 2 and 3 and per cell in `final_run.sh`; `0` = the caller holds it for the whole run (accepted only while a lock with an owner file exists whose owner pid is the script or one of its ancestors, in every script since fix round 5); any value but 0 / 1 is refused |
| `TEXMO_PREV_RELEASE` | `notes/data/texmo-topconfs-2026-11-26.jsonl` (0.12.0 gate) | the only TEXMO_ variable a release gate may inherit, and only EMPTY: turns the last-release comparison OFF, reported as WARN; move the default in `texmo_gate.sh` (and `texmo_gate_report.py` DEFAULT_REFS) after a release ships |
| `RELEASE_GATE_DIR` | `~/.cache/metaljax-bench/logs/release-gate/<date>` | where every gate artifact goes |
| `GATE_DATE` | today | just the directory name (use for re-runs: `2026-08-04-rerun`) |

Fixed policy (change it by editing the tracked default, reviewed like code):
jax whitelist / baseline = `notes/data/pinned-<pin>-{failures.txt,counts.csv}`,
run-anyway list / baseline `notes/data/pinned-<pin>-run-anyway{.txt,-counts.csv}`,
helper table `notes/data/pinned-<pin>-test-helpers.tsv`
(`jax_suite_diff.py` calls a verdict against any other file INCOMPLETE);
texmo suite CSV `benchmarks/texmo-suite.csv` (106 configs), `top_confs.jsonl`
(223), anchor `notes/data/topconfs16k-metal-2026-08-22.jsonl`, geomean
tolerance 3 %, single config 1.3x; model regression threshold 10 %,
certified-benign token rows `gemma4-e2b-bf16,llama31-8b-bf16`.  The
`TEXMO_*` / `MODEL_*` / `JAX_SUITE_*` overrides (`TEXMO_GEOMEAN_TOL`,
`TEXMO_CONFIG_TOL`, `TEXMO_ANCHOR`, `TEXMO_SUITE_CSV`, `MODEL_REGRESS_TOL`,
`MODEL_TOKEN_KNOWN`, `MODEL_RUN_JSONL`, `JAX_SUITE_WHITELIST`,
`JAX_SUITE_COUNTS`, `JAX_SUITE_RUN_ANYWAY`, `JAX_SUITE_TESTS`,
`JAX_SUITE_JOBS`, the smoke filters)
work in `--smoke` runs only.  `MODEL_REGRESS_FAIL` no longer exists:
carrying a known regression into a release is a recorded sign-off stated in
the gate report (jax: a whitelist entry classed
`ACCEPTED-REGRESSION: <where>`), never a switch.

## Known limits

The gate defends against a cooperative but fallible operator (a rerun, a
reused directory, a stale variable, an uncommitted edit, a missed exit
code). Out of scope, written down rather than fixed (git history is the
audit trail for tracked files; nothing here defends against its own
operator's intent):

- Coverage is per-file COUNTS: a same-file swap (test A passed then skipped
  while test B skipped then passed, or the same between two tests' subTest
  iterations) leaves every count equal and is not seen.
- A loader planted deliberately beside the source (a compiled
  `__init__.<EXT_SUFFIX>` shadowing `jax_plugins/metal/__init__.py` in a
  process that never imports it, a `sys.path_hooks` / meta-path finder, a
  `.pth` that patches the import system) can defeat the loader stamp; the
  accidental routes (another cwd / sys.path[0], another venv, a stale
  editable install) are caught.
- The sign-off of an `ACCEPTED-REGRESSION: <where>` entry is free text:
  nothing checks that `<where>` names a real record or a date — the entry
  is a reviewed, committed edit, and the report prints every such id.
- A reference edited by hand AND committed is the reference: the gate pins
  the reference to HEAD's content, and that commit's review is the guard.
- Records, plugin.txt rows or a bundle MANIFEST forged by hand are not
  detected (they are evidence files, not a signature).
- `freeze` bundles the MLX runtime vendored in `src/metaljax/lib/mlx` at
  freeze time; rebuild the plugin (bazel) after every re-vendor, because
  nothing checks that the plugin was built against that runtime.
- The texmo / model report checks that each record carries the identity
  and loader stamp; a measured process that edits its own environment or
  `sys.modules` after the stamp is taken is not seen.

## A/B-ing the MLX runtime

The Stage-1-era trick — swap the venv's `mlx` wheel and re-run — died with
the Python engine: the plugin links its MLX by private install name. The
replacement is a BUILD-level A/B, which is what the vendoring battery used
for its row-1 comparison: point the bazel workspace at another MLX tree
with `METALJAX_MLX_DIR` (a public pip layout works, as does a second
vendored build), rebuild the plugin, and pin each resulting dylib with
`METALJAX_PLUGIN_PATH` when measuring.

```bash
METALJAX_MLX_DIR=/path/to/other/mlx bazel build //metal:libmetal_pjrt_native.dylib
```
