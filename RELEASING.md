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

All green, no skips you did not expect. Baseline: **6,034 tests** at
the MLX v0.32.4 update (5,900 passed + 134 xfailed, 4e01ed2); the case
list grows, so compare failed and xfailed ids, not totals. Everything runs through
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
(~1.28M records is all of it), so reboot before the overnight gates if it
is already high.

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
`GATE_DATE=<date>-<tag>`. Budget **6–8 h**.

Cheap plumbing check before trusting an overnight run:

```bash
scripts/release/run_gates.sh --smoke      # ~15 min, filtered/skipped workloads
```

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
pinned tree `jax-v0.12.0.1/tests` (the pin is named once, `PIN_DIR`; which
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

`jax_suite_diff.py` re-derives every count and id from pytest's own output and
the per-id outcomes record, and judges the run against
`notes/data/pinned-0.12.0.1-failures.txt` (FAILED ids and `ERROR <id>`
entries, each with a class) and the per-file test-level baseline
`notes/data/pinned-0.12.0.1-counts.csv`. A test with a failed subtest (the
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
  erroring, baseline drift (collected count changed).
- **REGRESSION-ACCEPTED** (exit 4) — the only failing listed entries are
  classed `ACCEPTED-REGRESSION: <where Oleg's sign-off is recorded>`; never a
  PASS, the ids are printed in the step report and in the summary's overall
  line (release rule 2).
- **PASS** — none of the above. Listed ids whose own result PASSED (with no
  failed subtest) are reported FIXED, for removal on approval.

New failures are not automatically fatal to the *release* — they are fatal to
the gate: discuss with Oleg; a carried regression is entered BY HAND with the
class `ACCEPTED-REGRESSION: <where the sign-off is recorded>`.

After approval, regenerate the whitelist and baseline from the release run:

```bash
.venv/bin/python scripts/release/jax_suite_diff.py <gate-dir>/jaxtests \
    --emit-whitelist notes/data/pinned-0.12.0.1-failures.txt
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
`scripts/release/gatetools_test.py` is the tooling's self-test (no GPU).

#### Step 3 — texmo (`scripts/release/texmo_gate.sh`, ~2 h)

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

#### Step 4 — models (`scripts/release/model_gate.sh`, 2–4 h)

Wraps `scripts/model_bench/final_run.sh`, then audits:

- merges the `[maxtext] … RESULT {json}` lines from
  `final_run.jsonl.maxtext` into records shaped like `final_run.jsonl`;
- `scripts/model_bench/compare_tokens.py` — bf16 greedy streams must match
  CPU. Certified-benign tie-flip rows (`gemma4-e2b-bf16`, `llama31-8b-bf16`
  — STATUS.md footnote 21) are warnings; a divergence on any other row is a
  gate fail, and so is a bf16 pair without both legs ok with token_ids;
- per-row timing table vs the LAST RELEASE's column of `models.md`, named
  by `LEDGER_BASELINE` in `scripts/release/model_gate_report.py` (today
  `0.11.9`; a missing column is a gate fail), `models.md` itself tracked
  and byte-identical to HEAD; flagging rows regressed > 10 % and rows newly
  failing (both gate fails). Move `LEDGER_BASELINE` after a release ships;
  appending this release's column (4.5) does not move the baseline;
- provenance: the report reads exactly `final_run.jsonl{,.maxtext}`, and
  every record must carry this gate's identity, a start time inside the
  step and the platform its backend names (`final_run.sh` sets
  `JAX_PLATFORMS` per cell).

**Locking:** `final_run.sh` grabs `/tmp/metaljax-bench.lock` per cell (owner
file; it only ever removes a lock it holds) — the wrapper deliberately adds no
outer lock (it would deadlock). Nothing else may touch the GPU while it runs.
`final_run.sh` runs the scripts of its own tree and prints each cell's
environment; the identity's Python side is hashed for all three venvs it uses.

`final_run.sh` **appends** to `final_run.jsonl.maxtext` instead of truncating
it (the wrapper rotates the old side file away first). Its old trailing texmo
re-baseline is gone (step 3 owns the sweep); the wrapper still guards the
retired anchor `notes/data/texmo-topconfs-final.jsonl` against being
rewritten.

### 4.5 Docs

Update, in this order:

- `STATUS.md` — the per-benchmark rows with the new numbers/footnotes.
- `benchmarks/texmo.md` — append a column/row for this run (geomean vs the
  previous anchor, checks, raw file).
- `models.md` — append the new run column (transposed ledger:
  benchmark rows, run columns). The gate's per-row table is the source.
  After the release ships, move `LEDGER_BASELINE` (model_gate_report.py),
  `TEXMO_PREV_RELEASE` (texmo_gate.sh) and DEFAULT_REFS (texmo_gate_report.py)
  to it.
- `README.md` — headline numbers.
- `notes/data/` — commit the raw JSONLs the gates produced.

### 5. Summary to Oleg

`~/.cache/metaljax-bench/logs/release-gate/<date>/summary.md` is the report:
per-step status, wall time, new-failure lists, perf tables, links to every
raw log, the release binary's identity and each step's environment. Overall
PASS / WARN / REGRESSION / INCOMPLETE / REGRESSION-ACCEPTED (exit 0/0/1/3/4;
an accepted regression names its ids in the overall line). Oleg greenlights
TestPyPI from it.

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
| `METALJAX_GATE_LOCK` | 1 | take `/tmp/metaljax-bench.lock` around steps 2 and 3 |
| `TEXMO_PREV_RELEASE` | `notes/data/texmo-topconfs-2026-09-27.jsonl` (0.11.9 gate) | the only TEXMO_ variable a release gate may inherit, and only EMPTY: turns the last-release comparison OFF, reported as WARN; move the default in `texmo_gate.sh` (and `texmo_gate_report.py` DEFAULT_REFS) after a release ships |
| `RELEASE_GATE_DIR` | `~/.cache/metaljax-bench/logs/release-gate/<date>` | where every gate artifact goes |
| `GATE_DATE` | today | just the directory name (use for re-runs: `2026-08-04-rerun`) |

Fixed policy (change it by editing the tracked default, reviewed like code):
jax whitelist / baseline = `notes/data/pinned-<pin>-{failures.txt,counts.csv}`
(`jax_suite_diff.py` calls a verdict against any other file INCOMPLETE);
texmo suite CSV `benchmarks/texmo-suite.csv` (106 configs), `top_confs.jsonl`
(223), anchor `notes/data/topconfs16k-metal-2026-08-22.jsonl`, geomean
tolerance 3 %, single config 1.3x; model regression threshold 10 %,
certified-benign token rows `gemma4-e2b-bf16,llama31-8b-bf16`.  The
`TEXMO_*` / `MODEL_*` / `JAX_SUITE_*` overrides (`TEXMO_GEOMEAN_TOL`,
`TEXMO_CONFIG_TOL`, `TEXMO_ANCHOR`, `TEXMO_SUITE_CSV`, `MODEL_REGRESS_TOL`,
`MODEL_TOKEN_KNOWN`, `MODEL_RUN_JSONL`, `JAX_SUITE_WHITELIST`,
`JAX_SUITE_COUNTS`, `JAX_SUITE_TESTS`, `JAX_SUITE_JOBS`, the smoke filters)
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
