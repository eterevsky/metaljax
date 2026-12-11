# Vendoring MLX: build plan, and what was built (2026-08-17 / 18)

Written after the command-buffer defect was located and fixed
(`notes/mlx-patch-diagnosis.md`). §§1–5 are the original plan and decision
brief; **§6 is the as-built record** of the milestone that executed it on
2026-08-18. Where the two disagree, §6 is what exists.

**Status: BUILT AND ACCEPTED.** The plugin links our fork, the release wheel
carries it, and the acceptance battery is in §6.4. The sentence that used to
stand here — "nothing here is shipped" — is no longer true.

## 0. The headline

| question | measured answer |
|---|---|
| does our fork build from source on this machine? | yes — 1 m 50 s clean, ~1 min incremental (`-j12`, M5 Max) |
| does the build need anything new? | **Xcode's Metal Toolchain** (`xcodebuild -downloadComponent MetalToolchain`, 688 MB, one-time) — the wheels ship a prebuilt metallib, source builds compile it |
| is the output a drop-in for the wheel's C++ SDK? | yes — same layout (`mlx/lib/libmlx.dylib`, `libjaccl.dylib`, `mlx.metallib`; `mlx/include/{mlx,jaccl,metal_cpp}`), same file sizes |
| how much does the payload weigh? | 183 MB on disk, **64.2 MB compressed** (`mlx.metallib` is 162 MB of it) |
| how many wiring changes does the plugin need? | **one**: `METALJAX_MLX_DIR` (or the default in `plugin-native/third_party/mlx/workspace.bzl`) |
| what does it buy today | a Qwen3-8B prefill that is correct and deterministic instead of silently wrong 2 draws in 4 (§ diagnosis), and the retirement of the `MLX_MAX_*_PER_BUFFER` pins |

## 1. Fork shape (in place, `mlx-src/`, gitignored, never pushed by agents)

```
main                          v0.32.0 (7a1d4f5c), untouched
fix/command-buffer-split      cherry-pick of upstream 7e8b4ccc (#4099) + its test
fix/temporary-fence-tracking  generic end_encoding() hardening (ours, upstream-worthy)
diag/split-instrumentation    MLX_SPLIT_DEBUG / MLX_SPLIT_FIX scaffolding (never ship)
vendor/0.32.0                 main + the two fix branches, merged -- the build candidate
```

Remote is `https://github.com/ml-explore/mlx` (fetch only). When Oleg pushes the
fork, `origin` becomes his fork and `upstream` the Apple repo; the branches are
already shaped for `gh pr create` (one topic each, PR bodies drafted in
`notes/patches/`).

> **Done, 2026-08-18: Oleg pushed the branches to `eterevsky/mlx`.** The
> vendored source is therefore durable rather than living only in this
> machine's gitignored checkout — which matters, because `VENDOR_STAMP`
> identifies the build by commit (§6.2) and that commit is now fetchable.
> What remains upstream is the release request on ml-explore/mlx#4099 and
> our own hardening PR.

## 2. Build mechanics

```bash
# one-time, if `xcrun -sdk macosx metal --version` fails
xcodebuild -downloadComponent MetalToolchain

cd mlx-src && git checkout vendor/0.32.0
CMAKE_ARGS="-DFETCHCONTENT_SOURCE_DIR_METAL_CPP=$PWD/build/.../metal_cpp-src" \
CMAKE_BUILD_PARALLEL_LEVEL=12 \
  uv pip install --python <venv>/bin/python --no-build-isolation -e .
```

Notes that cost time to learn:

* **Pin metal-cpp.** MLX's CMake fetches
  `https://developer.apple.com/metal/cpp/files/metal-cpp_26.zip` at configure
  time; Apple's server returned **502** twice tonight and the build fails hard.
  Vendoring must keep a local copy and point `FETCHCONTENT_SOURCE_DIR_METAL_CPP`
  at it (or vendor metal-cpp into the fork).
* `--no-build-isolation` + `cmake` and `setuptools>=80` in the build venv gives
  an *in-tree* `build/` that makes patch iteration ~1 min instead of ~2.
* The editable install writes `python/mlx/{lib,include}` — i.e. `cmake
  --install` output — which is exactly what `third_party/mlx/workspace.bzl`
  consumes.

## 3. Linkage plan (NOT executed in this milestone)

### 3.1 The native plugin (bazel)

`plugin-native/third_party/mlx/workspace.bzl` already resolves MLX from a
directory that `METALJAX_MLX_DIR` can override, and already emits a
`cc_import` + rpaths. Vendoring is therefore:

1. point the default at the vendored tree (`src/metaljax/lib/mlx/`) instead of
   `.venv/.../site-packages/mlx`;
2. keep the two rpaths as they are — `@loader_path/../../mlx/lib` becomes
   `@loader_path/mlx/lib` once the tree lives beside the plugin dylib;
3. copy `lib/` into the wheel in `hatch_build.py` next to
   `libmetal_pjrt.dylib`.

### 3.2 Private install name — the reason to bother

`libmlx.dylib`'s install name is `@rpath/libmlx.dylib`. If a consumer's process
also imports the public `mlx` wheel, dyld can serve **two** MLX runtimes, each
with its own `Device`, allocator, residency set and command encoders — the same
class of hazard the workspace file's comment already records (a 3.13 venv
silently loading a 3.14 venv's libmlx). So the vendored copy gets

```bash
install_name_tool -id @rpath/libmlx_metaljax.dylib libmlx.dylib
install_name_tool -change @rpath/libmlx.dylib @rpath/libmlx_metaljax.dylib core.*.so
```

and the plugin links the renamed one. Then "user also has mlx installed" is
merely two independent libraries rather than a symbol-interposition lottery.

### 3.3 The Python side (Stage 1) — the one real decision

`src/metaljax/engine.py` imports `mlx.core` at module import, so the shipped
wheel needs *an* mlx python module. Three options:

| option | what ships | cost |
|---|---|---|
| **A. vendor the whole python package** as `metaljax/_vendor/mlx/`, import it privately, fall back to public `mlx` | +64 MB compressed; drop the `mlx>=` dependency | one import shim; guarantees ABI identity between plugin and python side |
| B. vendor only the C++ SDK for the plugin, keep depending on public `mlx` for python | +22 MB (dylib only, no metallib? no — the metallib is needed by our dylib too) | **two libmlx in one process**: rejected |
| C. vendor C++ SDK, make the python engine optional (native engine only) | +64 MB, and Stage 1 stops working in wheels | loses the reference engine that today's parity harness uses |

**Recommendation: A.** It is the only one that preserves today's invariant
(*exactly one* libmlx per process, the same one on both sides), and it is what
makes the ABI handshake in `engine.py` (`compiled/linked/python` version
triple) collapse from a runtime check into a build-time fact — we control both
sides, so a skew is impossible by construction and the check becomes an
assertion that never fires.

### 3.4 Wheel size

| payload | on disk | compressed |
|---|---|---|
| `mlx.metallib` | 162.4 MB | ~63 MB |
| `libmlx.dylib` | 21.7 MB | ~1 MB |
| `libjaccl.dylib` | 0.93 MB | — |
| `include/` (C++ SDK, only needed to *build* against) | 3.9 MB | ~1 MB |
| **total lib+include** | **183 MB** | **64.2 MB** (zip -1) |

Today's metaljax wheel is ~110 KB and pulls `mlx` (a wheel of the same size) as
a dependency, so option A leaves the *installed* footprint roughly unchanged and
moves ~64 MB from PyPI's mlx wheel into ours. `include/` can be dropped from
the wheel (it is a build input, not a runtime one), saving ~1 MB.

If size ever matters: `-DMLX_METAL_JIT=ON` shrinks the metallib dramatically by
compiling kernels from source at first use — at the cost of first-call latency
and of the runtime shader compiler being in the loop. Not recommended for a
backend whose selling point is warm-graph latency.

## 4. Maintenance loop

1. Upstream tags `vX.Y.Z`; fetch it into `mlx-src`.
2. `git rebase --onto vX.Y.Z v0.32.0 fix/<branch>` for each fix branch. Branches
   that upstream has merged (e.g. `fix/command-buffer-split` once #4099 ships)
   **disappear** — rebasing drops them, which is the desired outcome and the
   signal to delete the branch.
3. Rebuild `vendor/vX.Y.Z`; run OUR acceptance, in this order:
   * `notes/data/mlx-cbuf-repro/repro_c.py` (2 s, must print 0 wrong),
   * `tests/test_command_buffer.py` (~30 s; the two corruption canaries must
     now *fail to find* a corrupting budget — that is the patched-build
     signature, and it is how we detect a regression in the other direction),
   * `scripts/mlx_patch_canary.sh` on the 8B asset, 3 draws at 40 / 512 / 2048
     MB (must be identical to the digit),
   * `scripts/texmo_check.py` + the release perf battery (the patch changes
     command-buffer *waits*, so measure, do not assume, the perf delta).
4. Version-stamp: the fork's build already reports
   `0.32.0.dev20260817+<sha>`; the wheel should carry the fork sha so a bug
   report names the exact MLX.

## 5. Which of the 8 tallied MLX bugs get a branch now

CLAUDE.md item 20's tally, with today's evidence:

| # | bug | reproducer in hand? | branch |
|---|---|---|---|
| — | **command-buffer split corruption** (all three faces) | yes: `repro_c.py`, 20 lines, pure MLX | **`fix/command-buffer-split` (done)** + `fix/temporary-fence-tracking` (done) |
| 8 | compiled scatter-add drops updates (fusion) | partial: the two-jax-test repro + `METALJAX_VERIFY_COMPILE`; no pure-MLX repro yet | **next**: needs an MLX-level scatter repro (MLX's python API has no general scatter — a C++ `tests/` case or `mx.put_along_axis` may serve) |
| 1 | strided-view reductions | fixed upstream (`a1e0e0b5`, post-0.32.0) | rebase onto next tag; no branch needed |
| 2 | strided argsort | fixed upstream (`052d4281`) | same |
| 3 | conv zero-dim short buffer | ours to re-check against main | issue-in-notes |
| 4 | rfftn unit-last-length | ours to re-check | issue-in-notes |
| 5 | FFT-vs-async_eval race | plausibly the same fence family — **re-test on the patched build** | issue-in-notes, then branch if it survives |
| 6 | `%.7g` rank-0 constant baking (1 ULP) | trivial repro, cosmetic-but-numeric | branch when convenient (`fix/compiled-constant-precision`) |
| 7 | complex sqrt cancellation | numerical, not a race | issue-in-notes |

Three of the eight are already fixed upstream after v0.32.0, which is itself an
argument for the vendored fork: *we get them by rebasing rather than by waiting
for a release*.

---

# 6. As built (2026-08-18)

The milestone that executed §§2–3, plus the two things the plan did not
foresee. Artifacts: `~/.cache/metaljax-bench/logs/mlx-vendoring/`
(`v1r*` build, `v2*` contracts, `v3*` command buffer, `v4r*` texmo,
`v5*` model rows, `v6r*` wheels).

## 6.1 What the build produces

`scripts/vendor_mlx.sh` stages the fork's install into
`src/metaljax/lib/mlx/` (gitignored — it is a build output, not source):

| file | size | what it is |
|---|---:|---|
| `lib/libmlx_metaljax.dylib` | 21.6 MB | our fork, install name `@rpath/libmlx_metaljax.dylib` |
| `lib/libjaccl_metaljax.dylib` | 0.94 MB | its companion, renamed to match |
| `lib/mlx.metallib` | 162.4 MB | kept under its own name — MLX finds it by dladdr'ing itself and looking in its own directory, never by install name |
| `include/` | 3.9 MB | build input only; deliberately not shipped |
| `VENDOR_STAMP` | — | fork branch @ sha, dirty count, sha256 of every staged file |

The rename is the whole point: a consumer process may also import the public
`mlx` wheel, and two images claiming `@rpath/libmlx.dylib` in one process is
a symbol-interposition lottery over one GPU. Renamed, they are two
independent libraries — measured in §6.4 (`v2h`, `v6r`), where `vmmap` and
`DYLD_PRINT_LIBRARIES` show both loaded and both working.

The vendored pair is self-locating: `libmlx_metaljax.dylib` carries its own
`LC_RPATH` of `@loader_path`, so it finds its libjaccl in the wheel, in
`bazel-bin`, and in the staging tree alike. Both are re-signed after
`install_name_tool` (which invalidates the adhoc signature on arm64).

## 6.2 The ABI handshake — the plan's one real miss

§3.3 predicted the handshake would "collapse from a runtime check into a
build-time fact". It did, but not for free: the first vendored build made it
**fail**.

`native/metaljax_native.cc` reports `compiled_mlx_version()` from
`MLX_VERSION_{MAJOR,MINOR,PATCH}` — *numbers* — while `linked_mlx_version()`
and `mlx.core.__version__` are both `mx::version()`, the string CMake was
given. `setup.py` appends `.dev<date>+<sha>` to that string unless
`PYPI_RELEASE` is set, so a fork build is **skew by construction**, and
`engine.py` raises `ImportError` on skew. The first build produced

    ('0.32.0', '0.32.0.dev20260817+651c39cd', '0.32.0.dev20260817+651c39cd')  SKEW

which would have blocked every native run in the battery.

`src/` and `native/` are frozen this era, so the fix is on the build side:
the vendored build sets **`PYPI_RELEASE=1`**, whose version is exactly
`0.32.0` for both the C++ and the Python side, and the triple agrees. It
changes nothing else — the two-stage wheel split (`mlx` / `mlx-metal`) is
gated on `MLX_BUILD_STAGE`, not on this.

**The cost, and it is a real one: our patched MLX now reports the same
version string as upstream's unpatched release.** Provenance moves entirely
into `VENDOR_STAMP` (staged beside the library, shipped inside the wheel at
`metaljax/lib/mlx/VENDOR_STAMP`), which records the fork branch, the commit
and the sha256 of every file. *Read the stamp, not `pip list`, to answer
"which MLX is this?".* The better long-term fix is to compare only
`major.minor.patch` in `engine.py`'s handshake, which would let the fork keep
its `+sha` — a one-line change in a frozen file, for Oleg.

## 6.3 Linkage and the wheel

`plugin-native/third_party/mlx/workspace.bzl` now defaults to
`src/metaljax/lib/mlx` and picks its rpath from what it finds there: the
vendored tree gets `@loader_path/mlx/lib` (the library lives *inside* the
wheel, next to the plugin), a pip wheel's `mlx` still gets the old
`@loader_path/../../mlx/lib`, so a pre-vendoring A/B can still be built with
`METALJAX_MLX_DIR`. Order is load-bearing and unchanged: the relative rpath
precedes this machine's absolute one, or a wheel installed elsewhere on this
machine would silently load the build tree's library.

The release wheel is **native-only** (Oleg, 2026-08-18) and is built by
`scripts/build_native_wheel.sh` from a *staged* source tree rather than from
the repo:

* hatchling's file selection is static config, so a build hook cannot
  subtract `src/metaljax`'s Stage 1 modules from the wheel; and moving them
  aside during the build — the trick the hook already uses for the
  trampoline — would mutate a tree other agents run against. Staging
  touches nothing.
* `src/metaljax/__init__.py` imports the interpreter and the whole ops tree
  at package import, so shipping it over an excluded engine would make
  `import metaljax` an ImportError. The staged tree carries a generated
  minimal `__init__` holding `__version__` (parsed from the real file, so it
  cannot drift) and nothing else.
* Two new build-hook env hooks make that possible and also make the wheel
  honest: `METALJAX_NATIVE_DYLIB` packages a **prebuilt** plugin — the
  gated binary, byte-identical, instead of whatever bazel produces at
  packaging time (release rule 1) — and `METALJAX_VENDORED_MLX` locates the
  183 MB runtime outside the tree being packaged.
* `mlx` is dropped from the staged dependency list: no packaged module
  imports it, and the Metal runtime is inside the wheel.

Result: 12 files, 65 MB, no Stage 1 module, and the plugin dylib in the
wheel sha256-identical to the binary the battery measured.

## 6.4 The acceptance battery

Everything below is the **release binary** `frozen-vendor-d651add3`
(sha256 `d651add3…6abeb8`, 47.4 MB) — `plugin-native` at HEAD linked against
`libmlx_metaljax.dylib` — with the machine lock held per measured phase.
`plugin-native/` source is unchanged between these runs and the recorded
pre-vendoring ones, so **libmlx is the only variable**.

### Contracts and canaries

| item | result |
|---|---|
| `smoke_test` | pass (4 checkpoints) |
| `execute_test` | **pass** — see the note below |
| `ingest_test` | pass, 0 failed |
| `decline_census` | 35 of 35 programs lower |
| `coexist_test` (bench venv, gemma venv) | pass |
| `bazel test //...` | 1/1 pass |
| pip-mlx + private libmlx in ONE process | pass — `vmmap` shows all four images, both libraries compute |
| a python with **no mlx at all** | pass — `MetalDevice(id=0)`, matmul correct |
| `texmo_gate` (whole-model vs jax-CPU) | **106 ok, 0 decline, 0 FAIL, 0 error, of 106** |

*The `execute_test` note.* Its first run reported one failure, in the
benefit-gate milestone's new "earn rule" test. That result attests nothing:
the file was **edited at 11:36:02, inside the 11:35:35–11:36:17 run**, and
the message it printed exists in no version of the file since. Re-run on the
settled file (sha256 `3ff58598…`, modified 11:45:19) it **passes, rc=0** —
"all cases match the CPU backend". Contract suites are green; the moving
file, not the vendored library, produced the failure.

### `tests/test_command_buffer.py` — all 11, and the canaries invert

The diagnosis milestone could only run the four Python-engine cases (its
patched mlx lived in a 3.13 venv while `native/build`'s extension is a 3.14
artifact whose handshake refused the skew). §6.2 removed that, so **every
detector ran for the first time**:

| | result |
|---|---|
| 6 correctness tests (eager, compiled, engine-vs-op-by-op, native, **pipelined**) | **PASS** |
| 5 corruption canaries (kernel + byte, Python / native / pipelined) | **FAIL — which is the patch's signature** |

The canaries assert that *some* budget still corrupts; they exist so a clean
run cannot be mistaken for a fixed bug. On the vendored build none of them
can find one, across **28 budget settings** (kernel 50–2000, bytes 8–256 MB)
and three sync-point layouts:

> `no kernel budget in (400, 200, 100, 2000, 50, 1600) corrupts the init scan
> any more … Either MLX fixed the command-buffer split bug … or our lowering
> moved`

It is the first. The **eager kernel-budget face** (the face that gave maxtext
a wrong first-step loss) and the **compiled byte-budget face** are both gone,
as is the pipelined-vs-serial disagreement — one one-line patch, three faces.

`notes/data/mlx-cbuf-repro/repro_c.py`, 20 lines of pure MLX, under the lock:

| build | fresh processes × 20 evaluations | wrong |
|---|---|---|
| public pip wheel 0.32.0 (`1876795e…`) | 3 | **1/20 every time** — the 7 lands at `[0,0]` |
| vendored fork (`06da3cfd…`) | 1 | **0/20** |

That also closes the provenance gap `mlx-patch-diagnosis.md` §3.5 left open:
the packaged reproducer has now been run wheel-side and **does fail there**,
so it is safe to attach to ml-explore/mlx#4099.

### Performance — the fence fix costs nothing

The patch adds at most one `waitForFence` per encoder boundary, so it was
measured, not assumed. Native-only per Oleg's 2026-08-18 scope change; the
control is the same binary's own **recorded** native suite on the
pre-vendoring library (`today/recorded`, >1 = slower):

| comparison | geomean | median | within 1.2× | worst row |
|---|---:|---:|---|---|
| vs 0.11.5 gate native (`ebe56e71`, 14:23) | **0.9989** | 1.0020 | 105/106 | big01-b8l256 1.050 |
| vs p28 native (22:57) | **1.0026** | 1.0027 | 106/106 | mid12-b64l128 1.037 |
| *(control)* those two recorded runs against each other | 0.9963 | 0.9997 | 105/106 | mid11-b64l128 1.094 |

Both vendored comparisons sit **inside the run-to-run noise of two
pre-vendoring runs of the same binary**, and the control's worst row (1.094)
is worse than either vendored worst. No measurable cost, confirming the
diagnosis' timing arms.

### Model rows

| row | result | vs its cell |
|---|---|---|
| **15** qwix-int8 Qwen3-8B, native | **10/10 same first token** (12095 `" Paris"`), 0 collapses, decode `" Paris. The capital"`, 76 GB peak | ✗ WRONG OUTPUT → **✅ FIXED** |
| **19** maxtext train 0.6B | 462.2 ms/step, `loss` 87.0428237915039 and `loss_first` 228.39447021484375 **bit-identical to all eight prior runs** | inside the required 456–470 |
| **5** Qwen3-8B bf16 | 58.4 / 58.5 / 58.4 / 58.9 ms/tok | at its 58.5 cell |
| **7** gpt-oss-20b | 21.9 / 18.0 / 21.9 ms/tok | at its 21.9 cell |

### Rows 5 and 7 — the nondeterminism **survives the fence fix**

The open question (release-status: "accepted as a release-note item *if it
survives the fence fix*") is answered: it survives.

| row | draws | outcome | divergence index |
|---|---:|---|---|
| 5 Qwen3-8B | **6** | 5 identical, **1 diverges from all five** | 51 |
| 7 gpt-oss-20b | 3 | **every pair diverges** | 50 / 51 |

**Row 5's first three draws agreed** — and the gate document had already
recorded that a two-sample agreement on this exact row "was luck, not
determinism". Three more draws were run for that reason; the fourth broke
it. Stopping at three would have published a false retirement. The *rate*
changed, the property did not, and both rows keep their token-50/51
signature — consistent with §4 of the diagnosis: the fence drop is
command-buffer synchronisation, this is fused-attention emit ordering, and
they are different mechanisms.

### Wheel

One artifact now — the native-only release wheel (Oleg, 2026-08-18):
**65 MB** (67,580,186 B), sha256 `95d6f1f0…86087be`, twine check PASSED,
**12 files**, `Requires-Dist: jax, ml-dtypes, numpy` (no `mlx`).

| venv | result |
|---|---|
| 3.12 / 3.13 / 3.14, **no mlx installed** | plugin loads, `wheel_poc` passes, eigh + msl scan+grad smoke passes, `__version__` and dist both 0.11.5 |
| 3.13 **with** pip `mlx==0.32.0` | both libraries load and compute; plugin correct |
| purity, all four | **no Stage 1 module shipped, none imported** |

`DYLD_PRINT_LIBRARIES` settles the rpath question both ways: the no-mlx venv
maps **only** its own `site-packages/metaljax/lib/mlx/lib/libmlx_metaljax.dylib`
— never this machine's build tree — and the pip-mlx venv maps **all four**
images, the public pair and ours.

The native path's import purity is exact: a meta-path trace shows
`jax_plugins.metal.initialize()` only ever *consults* `find_spec("metaljax")`
(a top-level lookup, which does not execute the module). The `metaljax` entry
that appears in `sys.modules` during the purity probe is the probe's own
dotted `find_spec("metaljax.engine")` importing the parent package — not the
loader. So the wheel's generated `__init__` is a courtesy to `import
metaljax; metaljax.__version__`, not a load-bearing part of the plugin path.

### Row 1 — measured, unattributed to the vendoring, and named

Row 1 (gemma4-31B bf16) drew **258.3 ms/tok** in the battery against its
published **237.3** cell (+8.8 %). It did not survive first contact with the
standalone rule (CLAUDE.md item 12) — re-run alone after a hard settle it
read **256.8**, then **275.6** on a second standalone draw (both inside the
day's drift span), so it is not a sweep artefact — and the published cell was
measured on 2026-08-17 12:18, since when `plugin-native` source has moved
(P27, P28). "Vendored MLX" and "newer source" were therefore confounded.

Unconfounded with one source tree and two libraries, three arms back to back
in one hold (control plugin built with `METALJAX_MLX_DIR` at the public
wheel's mlx; `bazel-bin` restored to the vendored link afterwards so nothing
downstream inherits a control build):

| arm | libmlx | decode ms/tok |
|---|---|---:|
| B | public pip 0.32.0 (`1876795e…`) | 292.3 |
| **A** | **vendored fork** (`06da3cfd…`) | **291.0** |
| B2 | public pip 0.32.0 | 285.7 |

**The substitution is flat**: the vendored arm lands between the two public
arms. What the same three hours also show is that this row's absolute value
drifts hard with machine state — 256.8 → 292.3 within 90 minutes **on both
libraries**, against a historical span of 237–302 across campaigns.

So: row 1 **holds as a vendoring matter**, and the gap between today's
readings and the 237.3 cell is a separate, still-open question about that
cell's reproducibility on the current source — named here rather than
absorbed, per release rule 2. It is not evidence against the fence fix.

# 7. The v0.32.4 rebase, ported onto main 2213e9a (2026-11-21)

The fork moved from v0.32.0 to v0.32.4 (31 fix branches, integration
`vendor/0.32.4` = d5cc882a2, tree 7f35b83e; the series, the old-to-new map
and the upstream behaviour changes are in `notes/patches/`).  The plugin
port was written and reviewed on main f1c6720 and then re-applied onto main
2213e9a, which had gained four changes that had never run on the new MLX.
Arms: `frozen-j012-mlxrebase-R6-1374e85a` (conflicts resolved) and the final
`frozen-j012-mlxrebase-R7-1cf85765`, both linked against SDK r4
(`mlx-rebase-sdk-r4`, byte-identical to what `scripts/vendor_mlx.sh` stages
from the final raw build); logs `~/.cache/metaljax-bench/logs/jax0120/revendor/`.

What the four merged changes needed on the new MLX:

* **Pooling without a size cap** (2213e9a): the window folds use no arg
  reduction and kept their semantics (maximum / minimum, the reductions,
  where, comparisons, strided and offset views are unchanged in
  substance from v0.32.0 to v0.32.4); its tests pass unchanged.  The one
  textual conflict was its materializing select arms against the port's
  NaN mapping for #4291 (argmax now propagates NaN).  Checking those arms
  against XLA:CPU showed that NEITHER the old argmax rule nor the port's
  mapping is XLA's loop on a window holding a NaN -- wrong on the v0.32.0
  build too.  The port first computed XLA's loop in closed form there (arm
  R7); that was withdrawn for its cost (below) in the select round
  (2026-11-22): the arms keep "a NaN never wins" -- NaN mapped to the losing
  extreme, then the argmax; select_and_scatter bit-identical to BEFORE --
  plus the gather arm's two ordered-data fixes (holes as `select_loser`, the
  inits compete against the winner's raw key, so a picked NaN stays picked
  as on BEFORE), and NaN-in-window exactness is deferred past 0.12.0 under
  six strict xfails (notes/pooling-size-cap-2026-11.md, last section).
* **Host LU** (27a8ea6): `host_lapack.cc`'s result buffer moved to the
  v0.32.4 allocator API (`allocator::malloc` returns the owning
  `allocator::Data`, which the array takes over), as the port had already
  done in `runtime.cc` and `metal_executable.cc`; tests/test_linalg.py
  (ownership, donation) passes.
* **Complex tan / tanh kernel** (0e64dad): nothing.  Custom kernels still
  build with `MathMode::Safe` (no fast-math; `CompileOptions` default,
  unchanged), and `tests/test_complex_tan.py` passes in full with the
  kernel reached (`test_every_form_reaches_the_kernel`).  One upstream
  change to know about: a custom kernel's Metal library is now named by
  kernel name + source hash + options and is never cleared (v0.32.0 cleared
  and rebuilt a same-named library whose source changed); every plugin
  kernel name is either unique per kernel (`mjn_scan_<n>`, `mjn_mla2_<n>`,
  `mjn_gdn_<n>`) or derived from its source's signature (`mj_accfold_`,
  `mj_seqfold_`, the fixed `mjn_fmod` / `mjn_ctan(h)`), so no library is
  rebuilt under an old name and this changes nothing here.
* **The BindThread race fix** (10cb73c): nothing.  Stream creation
  (`new_thread_unsafe_stream` -> `try_emplace` into a plain global
  `unordered_map`) and the unlocked encoder lookup
  (`metal::get_command_encoder`, still exported) are the same design in
  v0.32.4, so the fix is still needed and still sufficient;
  `bindthread_race_test` links and passes.  The port's per-thread compile
  cache registry (`Program::CompileCaches`) cannot deadlock against the
  submission lock: its mutex is a leaf (held only around its own list and
  `compile_erase`, whose v0.32.4 cache lock is held only for the map
  operation, never across a trace), and the submission lock is recursive,
  so the compile lock taken around a lowering that runs compiled variants
  is a re-entry, not a second take.

Validation on R7 (each step its own lock hold; `revendor/val/`):

* `bazel test //...` 5 / 5 (bindthread_race, buffer_layout 295 / 0,
  gc_collector, retire_concurrent, runtime_gil_free).
* `pytest tests/`: 5900 passed, 134 xfailed, 0 failed (6034 tests; main
  2213e9a on BEFORE: 4684 / 113 of 4797).  The same 6034 ids on BEFORE (one
  process per file): 5293 / 607 failed / 134 xfailed -- the ONLY status
  change is those 607 failed -> passed: 588 held tests of the port (one
  more, `test_strided_scan_grid_rows`, is the documented SHIPPED flake and
  happened to pass on BEFORE), the 9 bug-#8 tests and this round's 10
  (`test_fused_kernel_names` widened to f16 / bf16 / int32 and scatter mul,
  5; the materializing selects, 5).  Against main's own 4684 / 113: +1194
  new tests passing, +43 new strict xfails (test_cumulative_nan's NaN-sign
  pins), and main's 22 strict xfails for cummax / cummin NaN
  (test_reduction) converted to plain tests by the port.
* `execute_test.py` x3 (all match, "32 executes on 8 threads" ok each
  time), `ingest_test.py` 0 failed, `texmo_gate.py` 106 / 106,
  `test_gc_hook.py` 29 passed x5, `test_concurrency.py` 4 passed x5.
* Pinned jax suite, every file, one job: 29575 passed, 126 failed, 6385
  skipped, 35 errors.  Against gap-1111's suite-m12 (main fdc702f) adjusted
  for main's known changes (shard_map `test_custom_linear_solve_rep_rules`
  passes; lax `testFailureOnComplexPlane_tanh_complex64` skipped -> passed):
  fixed `sparse_bcoo_bcsr_test::test_bcoo_spdot_general0` and `6` (bug #8);
  newly failing: none; per-file counts otherwise identical.

* `tests/test_cumulative_nan.py` was edited after the full run (xfail
  reasons and docstrings no longer call the NaN-sign and zero-sign rules
  pending decisions; they are recorded ones): rerun on R7 twice, 357 passed /
  43 xfailed each, the same ids as the full run.

Performance, R7 against BEFORE (`frozen-j012-merge16-0d61e669`, main 2213e9a
on the v0.32.0 fork): a fresh process per cell, a discarded warm-up process
before every pair, the pair's order alternated, one lock hold per item
(`revendor/tools/perf.sh`, `perf2.sh`).  The battery ran 3 reps of every cell;
every cell it flagged was rerun to 9 reps in a shuffled order, the bimodal ones
to 15 (`revendor/perf/paired.jsonl`, `remeasure.jsonl`, the table
`final-table.md`).  Ratios are medians of the per-rep R7 / BEFORE ratios.

| cell | reps | min ratio | median ratio | |
|---|---:|---:|---:|---|
| 9 texmo rows (big01, big08, db02, db03, db06, db08, db12, db17, mid06) | 3-9 | 0.995-1.006 | 0.995-1.006 | |
| transformer_d256_b32 | 3 | 0.997 | 0.994 | |
| threefry_loop | 15 | 0.951 | 0.969 | faster; not isolated (the only plugin change on its path is the compile-cache registry, which adds work, so MLX-side) |
| conv | 9 | 1.005 | 0.975 | |
| scatter_add | 15 | 1.020 | 1.051 | slower, MLX-side (plugin scatter code unchanged); the port stage saw it too (V0 0.666 vs R3 0.696-0.709 ms min) |
| intdiv_chain (`a // b + a % b`, int32 1M) | 15 | 1.195 | 1.174 | the port's `int_safe_div` (MLX's floor_divide now floors; measured 1.33-1.38x on this op in the port stage) |
| matmul_chain | 15 | 1.013 | 0.998 | bimodal on both arms (0.30 / 0.77 ms) |
| fused_wide | 9 | 1.002 | 1.022 | |
| pooling stem_max fwd / grad, stem_avg grad B16, cnn_step, small_avg fwd, small_avg grad (eager) | 3-15 | 0.995-1.004 | 0.991-1.003 | |
| lu solve n=100 / n=1000, inv 65536x8x8 | 3-9 | 0.997-1.001 | 0.994-1.003 | |
| complex tanh alone 1e6 / 32-step loop 1e6 | 3 / 9 | 0.979 / 0.971 | 1.010 / 0.978 | |

Not in the battery (the cells above all take the folds): the materializing
select arms.  On R7 they computed XLA's loop in closed form, and under the
DEFAULT knobs every max-pool gradient / JVP with a window dimension past 64
takes them -- a global max pool written as a `reduce_window`, a 1-D pool of
width 128 -- where review 1 measured up to 2x (`revendor/review1-regression/
perf/wide-table.txt`: global 112x112 JVP 1.99x, gradient 1.26x; w128 JVP
1.67x, gradient 1.35x) and review 2 up to 1.53x on gradients plus 2.4-3.2x
the peak footprint (below).  Withdrawn in the select round (2026-11-22,
`~/.cache/metaljax-bench/logs/jax0120/select/`): the arms keep "a NaN never
wins" (NaN mapped to the losing extreme, then the argmax).  Measured there
on `frozen-j012-select-s3-2efd079f` against BEFORE and merge17 (the closed
form), 7 paired reps, each arm warmed by its own process
(`select/perf/table-s3.txt`): global 112x112 JVP 1.19x (closed form 1.64x),
gradient 1.07x (1.28x); w128 JVP 1.05x (1.65x), gradient 1.025x (1.35x);
65-wide stride 1, one piece, JVP / gradient 1.06x / 1.04x (1.47x / 1.43x),
in slabs 1.11x / 1.08x (1.55x / 1.52x); folds forced off, stem_max
1.03-1.04x (1.04-1.055x), glob7_max 1.15-1.17x (1.27-1.45x), its gradient
bimodal per process with a slow mode at 1.42x (4 of 7 processes in the final
review's battery, `select/review2/perf/table-r2.txt`; unexplained, and
slower than the closed form); the fold cells 1.00x.  On NaN data the
max-pool JVP differs from BEFORE on windows holding a NaN and otherwise
only -inf and padding, whose first element is a real -inf: tangent 0 where BEFORE returned
that element's -- a regression under a constant tangent (XLA:CPU returns the
tangent there too), inside the deferred NaN-in-window exactness.  The remaining cost is the NaN replacement writing the window copy
(notes/pooling-size-cap-2026-11.md, last section).

Cold start.  A process whose kernels are not in the OS Metal shader cache
(`$(getconf DARWIN_USER_CACHE_DIR)com.apple.metal`) pays to build them, and
R7 pays clearly more than BEFORE.  Classified by the process run just before
(`revendor/fix2/coldtable.py` -> `coldtable.txt`, over `perf/paired.jsonl`,
`remeasure.jsonl` and `suitewall-warm.jsonl`): "cold" = right after the
other arm, "warm" = right after the same arm on the same item.  Warm, the
arms are equal on every item.  Cold, R7 against BEFORE (warm in brackets):
nn_test 25.0-49.7 s against 15.2 (8.3-8.8), optimizers_test 19.3-20.0
against 8.8-9.0 (7.9-8.1), random_test 16.7-17.1 against 5.0-5.1
(2.4-2.5); texmo first-step warm-up db02 3.14 s against 0.50-0.57 (0.35),
db03 1.22-6.81 against 0.48-0.75 (0.40-0.42), db06 4.38 against 1.17-1.32
(0.61), db17 2.72-2.96 against 1.89 (1.66-1.67), mid06 4.17 against
3.13-3.14 (2.64-2.67), big01 11.78 against 9.96-10.05 (9.52-9.54); big08,
db08 within 0.6 s, db12 equal.  Review 1's probe
(`review1-regression/perf/crand.out`, 240 distinct jit programs per
process, arms alternated): 3.66-3.90 s cold on R7 against 2.14-2.74 s on
BEFORE, 1.12-1.27 s for the next same-arm process on both (fresh random
constants included); single first calls (`firstcall.out`): a reduction
(`vreduce_d0`) 149-161 ms cold on R7 against 65-82 ms, 7.8-8.2 against
13.2-13.6 warm.  So the cost is per process and paid again whenever the
kernels are not in the OS cache: about +2.5-2.8 s on R7 against +0.9-1.6 s
on BEFORE for those 240 programs, +11-41 s against +1-7 s on these jax
test files, texmo's first step 5.5-6.3x BEFORE's cold one on db02 and up
to 9x on db03 (1.22-6.81 s against 0.48-0.75).  It
reaches users: the first run after installing or upgrading metaljax (every
kernel is new), and whenever the shared cache no longer holds the entries
(on this machine both of its files sit at their ~1.1 GB cap and rotate;
that this is how a run of the other arm evicts them is a guess, not
tested).  So it is a release-gate (rule 2) item, not a harness artefact.
Mechanism: not established.  Consistent with a slower backend compile of
the new kernels on a cache miss -- the v0.32.4 metallib is 214 MB against
162 MB, built with the 17F109 toolchain, and its reductions moved to 64-bit
index arithmetic -- but testing it cleanly needs the OS cache cleared,
which is not done without Oleg's say-so.

The battery's large single-rep ratios were mode mixes, not arm effects:
intdiv_chain's 2.22 paired BEFORE's fast mode (0.18 ms min) with R7's slow
one (0.40); scatter_add's 0.55 / 1.92 are its known 1.3 ms mode; stem_max
fwd ran in a slow mode (2.47-2.51 ms median against 1.50) in 2 of R7's 15
paired samples, both in the original battery (reps 1 and 3) and both right
after R7's own warm-up process, never on BEFORE (0 of 15), and in 0 of 16 per
arm in a dedicated probe (each arm warmed by its own process,
`perf/stemmode.jsonl`: medians 1.50-1.53 ms on both); stem_max grad likewise
(a min of 6.4-7.9 ms against 5.6-5.8 in 3 of R7's 15 samples, 0 of BEFORE's;
5.63-5.74 ms on both arms in the probe).  Not reproduced, so not attributed;
the fast-mode cells agree to 1 %.

The pinned suite's per-file walls on R7 (2320 s in all) ran 1.5x those of
suite-m12 (1545 s, a different day); timed under control they are the same:
nn_test / optimizers_test / random_test, 6 runs per arm, each arm warmed by its
own process: 8.30-8.79 / 8.33-8.47 s, 7.91-8.06 / 7.96-8.10 s, 2.36-2.52 /
2.44-2.54 s (`perf/suitewall-warm.jsonl`).  So the suite total's 1.5x is
not a steady-state difference; how much of it is the cold start above (R7's
kernels were new to the shared cache when that run began, and other jobs
were using the machine and its cache) is not measured.  On these three
files the cold penalty over a warm process is R7 2.4-7.3x, BEFORE 1.1-2.1x
(`revendor/fix2/coldtable.txt`): wall-clock comparisons need each arm
warmed by its own process, and the cold-start difference is listed on its
own.

Review 2 of the rebase (2026-11-22, `revendor/review2-regression/`; paired,
randomized order, each arm warmed by its own discarded process) added what
the battery above had no cell for, and corrected three of its readings:

* `jnp.argmax` / `argmin` are 1.03-1.06x of BEFORE on row reductions (f32
  4096x4096 axis -1: 1.05x min / 1.06x median over 8 reps, R7 slower in 12
  of 13 samples; argmin 1.04x; bf16 1.04x; a 1024x1000 classifier row
  1.04-1.05x; axis 0 1.01-1.02x; `perf/re-table.txt`): MLX's arg-reduce
  kernel with its #4291 NaN check, upstream-caused.  The plugin's own
  first-NaN override in kArgReduce (an isnan, an any and a second argmax
  over the input, written for v0.32.0's NaN-skipping argmax) turned out
  redundant on v0.32.4 and was removed in the select round: a probe of
  1539 argmax / argmin / (values, indices)-reduce cases (f32 / f16 / bf16; NaN first / last / random /
  all, -NaN, ties, -0 / +0, +-inf; keepdims, flat, size-1, empty-batch,
  non-last and multi-threadgroup axes) is bit-identical to merge17's and
  its indices to XLA:CPU's (`select/logs/cmp-arg-M17-argx.txt`), and
  tests/ and the pinned lax_numpy_reducers_test, lax_numpy_test and
  lax_test keep their ids.  Against BEFORE now (7 reps,
  `select/perf/table-s3.txt`): argmax_col 0.58x, argmax_row 0.77x
  (0.55-0.94), argmin_row 0.75x (0.55-0.94), argmax_bf16 0.95x, argmax_cls
  0.94x (0.85-1.16); merge17 0.85-1.05x on the same cells in that battery
  (medians; the s2 battery had 0.59-0.99x against 0.96-1.06x).
* The closed-form `select_arg` cost MEMORY as well as time.  A 65-wide
  stride-1 window over 8x4096x64 f32 (134M window elements, a 537 MB copy;
  `tools/selmem.py`, `perf/selmem-table.txt`): one piece, gradient 1888 MB
  of footprint growth against 592 MB (3.2x) and 30.1 ms against 20.9
  (1.45x), JVP 2474 MB against 1040 (2.4x) and 1.49x; in slabs
  (`METALJAX_WINDOW_ONE_PIECE_MAX=0`) no more memory than BEFORE and 1.53x
  for both.  Withdrawn with the closed form: the select round's arm grows
  592 / 1048 MB there (gradient / JVP; BEFORE 592 / 1040; arms s2 and s3), and
  tests/test_pooling.py `test_peak_memory_of_the_materializing_select` pins
  it.
* `intdiv_chain`: 1.30-1.37x in review 2 (13 paired reps, every per-rep
  median 1.26 or more), the port stage's 1.33-1.38x; the 1.17-1.20x in the
  table is too low.  `threefry_loop` (0.95-0.97x above) and `scatter_add`
  (1.02-1.05x above) did not reproduce in either direction (1.01-1.02x and
  0.80-0.98x over 5 reps): noise, not effects.

`notes/patches/upstream-behaviour-changes.md`'s #4291 row was brought up
to date in the select round (the select arms' NaN mapping, the withdrawn
closed form, the kArgReduce override's removal and the argmax timings),
edited identically in its series-directory copy
(`~/.cache/metaljax-bench/logs/jax0120/mlxrebase/patches/`), which it is
kept byte-identical to.

# 8. Branch 32: the cold first call (2026-11-22)

0.12.0a1's first calls were 1.6-2.1x slower than 0.11.9's whenever the OS
cache of compiled Metal sources was cold.  The cause is upstream's #3981
(first released in v0.32.1): it gave `complex_t` in
`mlx/backend/metal/kernels/complex.h` implicit conversion operators to
`vec<T, 2>`, and that header is part of the preamble of every Metal source
MLX compiles at run time (fused kernels, `mx.fast.metal_kernel`, gather /
scatter).  The Metal compiler then considers those operators in every
overload resolution that involves a complex value, and each cold compile
took about twice as long (the preamble with one trivial kernel: 29.8 ms on
v0.32.0, 95.6 ms on v0.32.4).

Fork branch 32, `fix-0.32.4/complex-explicit-vec-conversion` (ba9703ced;
`notes/patches/32-complex-explicit-vec-conversion.patch` and its `-pr.md`):
the four conversions to `vec<T, 2>` are explicit, the scalar conversion
`operator U()` is restricted to scalars, and operators between a complex
value and a vector are deleted (without that they would compile through the
scalar conversion and use the real part in every lane).  The preamble
compiles in 41.4 ms.  Only `complex.h` changes: `mlx.metallib` is
byte-identical (3fe5b1a1), every `.metal` file compiles to byte-identical
AIR, and 786 arrays computed on the runtime before and after are bitwise
equal.  No plugin source changed.

Integration: `vendor/0.32.4` = 3c94b5826 (tree af5c9ad4), 32 merges.  The
integration rebuilds every merge, so the new head does not descend from
d5cc882a2 (kept in `mlx-src` as `backup-r6/vendor-0.32.4`); the tree after
merge 31 is unchanged (7f35b83e).  Built offline as
`mlx-rebase-build-fork6-raw`; `scripts/vendor_mlx.sh --from` that build
stages libmlx_metaljax c0b31bc2, mlx.metallib 3fe5b1a1 and
libjaccl_metaljax 66c7434f, byte-identical to the SDK the fix was validated
against (`mlx-rebase-sdk-r6`).  The runtime shipped until then (r4,
libmlx_metaljax 0e16acd2) is kept as
`~/.cache/metaljax-bench/mlx-shipped-r4-0e16acd2`.

Measured with every library compile forced cold, a fresh process per
reading, arms rotating, 3 processes per arm (A = main before, N = the same
plugin source on the new runtime, O = the released 0.11.9; seconds):

| first call | A | N | O |
|---|---|---|---|
| siglip2-so400m | 3.61, 3.53, 3.47 | 2.12, 2.33, 2.09 | 2.24, 2.22, 2.24 |
| gemma4-e2b-bf16 | 5.80, 5.75, 5.77 | 3.45, 3.55, 3.53 | 3.48, 3.52, 3.58 |
| lora-gemma4-e2b, first step | 11.69, 11.08, 11.16 | 6.79, 6.99, 6.67 | 6.39, 6.32, 6.34 |
| qwen3-06b-keras | 3.81, 3.62, 3.60 | 2.20, 2.29, 2.23 | 2.24, 2.23, 2.22 |
| gemma4-12b-bf16 | 11.45, 10.85, 10.75 | 7.20, 7.51, 6.80 | 6.88, 6.37, 6.34 |
| texmo, 51 configs summed | 45.02, 44.50, 44.50 | 34.75, 35.04, 34.80 | 33.22, 33.39, 33.10 |

texmo's cold first calls, geomean against O: A 1.226, N 1.034.  Steady
state is unchanged (texmo ms/step over 60 configs, N/A 0.997; model steps
and decode within each arm's own spread; outputs identical).  One texmo
config, tc027, ran about 10-13 % faster on the new runtime in 4 of 7
processes and never on the old one; the cause was not measured.

What remains against 0.11.9, for the gate report: a cold compile is still
about 11 ms a library slower than on v0.32.0 (the seven fused kernels of a
small program 60.6 against 48.3 ms).  It shows in a first call that
compiles many libraries: LoRA's first step about +0.6 s (9.5 % pooled over
four batteries, 7-11 % per battery), gemma4-12b's first call +0.64 s
(10 %).  The investigation's bisect places about 5.5 ms of it at upstream
c4111f8c (#3970) and 3.4 ms at 4089fd56 (#4644); neither was isolated or
changed.

Not for 0.12.0, and before the branch goes upstream (the final review; the
list is in the PR note, "Before this goes upstream"): forms in user-written
Metal sources that still compile and now take the real part where v0.32.4
gave (real, imag) or refused to compile -- brace-elided aggregate
initialization, multi-argument vector constructors, operators with packed
vectors.  Nothing in MLX or the plugin uses them.

The plugin on the combined tree (this runtime and the staging pool of
`notes/staging-pool-2026-11.md`): `frozen-j012-merge21-ed481336`.  Logs:
`~/.cache/metaljax-bench/logs/jax0120/mlxfix/` (the fix; `mlxfix-note.md`,
`workflow-result-final.json`), `.../jax0120/firstcall/` (the investigation),
`.../jax0120/merge/run21.out` (the re-vendor and the suites on the combined
tree).

# 9. The v0.32.5 rebase (2026-11-30)

The fork moved from v0.32.4 to v0.32.5 (base cfc675e9).  Integration
`vendor/0.32.5` = 20a5624e (tree 28f6e2f3), 31 first-parent `--no-ff`
merges: 26 branches of `vendor/0.32.4` carried or re-done (02 gemv
occupancy re-done after #4850, 03/04/05 re-stacked, 06 re-done on the new
`config::get` getters, 07 on the new scan code), 6 dropped as upstreamed
with identical patch ids (concatenate-large-offsets #4758, pad-large-offsets
#4744, fft-partial-threadgroup-bounds #4740, sort-partition-stride #4807,
gather-scatter-data-size #4724, layer-norm-fill-loop #4772), and 5 new.
The series, PR notes and old-to-new map: `notes/patches/` (31/31 apply on
their own base and reproduce the branch trees; the working record of the
rebase is `~/.cache/metaljax-bench/mlxrebase-0325/`); the upstream
changes: `notes/patches/upstream-behaviour-changes.md`.  SDK r9
(`mlx-0325-sdk-r9`) is staged from 20a5624e (libmlx_metaljax 99bdbd6a,
mlx.metallib 3a5fba32, libjaccl_metaljax 48309c81).

2026-12-11: branch **32 gather-front-whole-row** (cf7b8d0c on v0.32.5).  The
Metal gather took its `gather_front` shortcut (row `idx` per index) for any
slice with a row's element count; it now requires a whole-row slice, which
the plugin's row-sized windows on axis 0 were not (details in
`notes/patches/32-gather-front-whole-row-pr.md`).  Integration
`vendor/0.32.5` = 0866dfbd (tree eecf562f) = 20a5624e + one `--no-ff`
merge, 32 merges (32/32 patches apply on their own base and reproduce the
branch trees).  SDK r10 (`mlx-0325-sdk-r10`) is staged from 0866dfbd
(libmlx_metaljax e3577fd5, mlx.metallib 3a5fba32, libjaccl_metaljax
48309c81: only libmlx differs from r9); `scripts/vendor_mlx.sh --from` the
same build gives the same three files.

The five new branches:

* **27 config-default-per-call.**  v0.32.5's `config::get` stores the first
  caller's default for an unset variable; the branch returns each call's
  own default.  MLX's `test_default_is_per_call` fails on vanilla v0.32.5
  and passes on the fork.
* **28 fma-primitive.**  `mx::fma` / `mx.fma`, a fusing fused multiply-add
  rounded once (float32 / float16 natively on Metal, bfloat16 through
  float32, CPU float16 / bfloat16 by round-to-odd), with grads, vmap,
  export and `MLX_HAS_FMA`; for jax 0.12.1's fma-lowered special
  functions.  A 10-fma Horner over a 4096 x 1024 f32 array: 2 kernels
  0.45 ms fused vs 11 kernels 0.96 ms as standalone fmas (indicative,
  `probes/fma/poly10-fork.out`).  The plugin does not call it at this
  commit; the jax 0.12.1 port does.
* **29 command-buffer-budget-cache.**  `needs_commit` reads its budgets
  once per command buffer instead of two `config::get` per primitive.
  Host encode 741 vs 854 ns per primitive (medians, interleaved, same
  tree, indicative); end to end the ranges overlap (1437.5 vs 1457.5 ns).
* **30 e8m0-scale-decode.**  The E8M0 decode keeps #4756's 0xFF -> NaN
  without its per-scale select (same bits for every code).  mxfp4
  `gather_qmv` at K = 2880: 92.5 / 44.6 ms vs 100.5 / 49.2 on v0.32.5,
  matching the build with #4756's hunk reverted (indicative); the cause of
  row 7's +12 ms prefill on v0.32.5.
* **31 compiled-negative-zero-constant.**  A size-1 constant baked into a
  compiled kernel kept its value except a -0.0 (printed as the integer
  `-0`, i.e. +0.0) and complex parts (7 digits, `-0`, bare `nan`); one
  printing helper fixes both.  Through the plugin, `x + (-0.0)` at x = -0.0
  now gives -0.0 like XLA:CPU (released 0.12.0 gave +0.0).  Side effect:
  given a true -0.0 literal the Metal compiler folds `x + (-0.0)` to `x`,
  so a denormal x went unflushed and the unit-add-window rows of
  tests/test_reduction.py (which pin the computed add) moved.  Resolved in
  the plugin (next list): a -0.0 is never baked.

Plugin side (this commit):

* **The literal guard refuses -0.0.**  `RoundTripsAsLiteral` / `LiteralSafe`
  (metal_lowering.cc) keep a negative zero of any float width, and a
  complex64 with a -0.0 part, out of kernel source: it rides in a
  one-element buffer at every rank-0 site (LowerConstant, emulated grids
  included; F32Constant; both constant-fold sites).  The add is computed
  as in 0.12.0, so the only change against it is the sign of zero, and
  it holds on either MLX (SDK r8 and r9 both pass
  tests/test_negative_zero_constant.py).

* **SDPA `window_size`.**  The two `fast::scaled_dot_product_attention`
  calls pass `window_size = -1` (`runtime/emits.cc`, `runtime/mla.cc`);
  `KernelMoves` mirrors v0.32.5's routes (split kernel, D = 512 arm,
  2-pass block count).
* **`METALJAX_MATMUL_PRECISION` is authoritative.**  Under `high` and
  `highest` an exported `MLX_ENABLE_TF32` / `MLX_METAL_GPU_ARCH` that
  disagrees is overridden, process-wide, with one warning; `default`
  honours an export.  `METALJAX_PRECISION_APPLIED` records what metaljax
  wrote, so it never warns about its own values; nothing is erased, and a
  child that inherits a stricter value than its mode asks for keeps it and
  is told once.  Same rule in the loader and the plugin's static
  initializer (`notes/env-flags.md`).
* **The projection-pack rule after #4850.**  The tile mirror models
  v0.32.5 (+ fork 02); bit identity is judged by the order key (bm, sm) /
  (bn, sn), the policy by the whole tile; `auto` leaves out members of at
  least 256 columns in #4850's bm4 tile when the pack would lose it.
  Rows 4, 7 and 8 now pack differently from 0.12.0 (table in
  upstream-behaviour-changes.md).  Row 4, measured on the final bundle,
  decodes at 16.2 ms/token with or without its 512+512 pack (0.12.0:
  16.8).  Row 7's new choice was its fastest on an earlier v0.32.5 bundle
  (12.6 ms/token) and is not re-measured on the final one; row 8 is
  unmeasured.
* **The stacked relayout check.**  Relayout-on and the slice chain no
  longer accumulate in the same order; each arm is held to an f64
  reference within an empirical margin, with per-layer sentinels (the
  scanned form bounded per layer).

Final numbers.  The MLX arm alone (0.12.0's sources at 9bc67c9 + these
edits, bundle `frozen-j0121-mlx-320fc1ea`, SDK r9; runs
`mlxrebase-0325/plugin/runs-r12`): tests/ 5,977 passed / 138 xfailed / 0
failed (0.12.0: 5,930 / 140 / 0; the c64 and f16 neg0-init rows left the
xfail list, tests/test_negative_zero_constant.py adds 31), execute_test all
cases match the CPU backend, ingest_test 0 failed, texmo_gate 106/106, bazel
test 8/8.  This commit's tree (main 5e56ffd, i.e. with the constant-fold
fix, + these edits; bundle `frozen-j0121-int1-b174723d`, SDK r9, jax
0.12.0.1; record `~/.cache/metaljax-bench/logs/jax0121/integrate/`): tests/
6,102 passed / 138 xfailed / 0 failed, execute_test all cases match,
ingest_test 0 failed, texmo_gate 106/106, bazel test 8/8.  The fold fix
rewrote the code the literal guard edits (three hunks of `FoldConstants`):
main's structure was kept and the guard's rule carried into it
(tests/test_fold_hoisted.py `test_negative_zero_size1_payload`).  MLX suite
(fork vs vanilla v0.32.5, touched modules on the later trees, the whole
suite on the fourth round's): no test fails on the fork that passes on
vanilla.

texmo's big10-b8l256 (`bits.4.oh+bp|gru.1024`), run alone with a new model
per draw, returned every Metal output NaN against a finite CPU reference in
2 of 100 draws on v0.32.5 bundles and in 0 of 50 on the released 0.12.0.
RESOLVED 2026-12-01, not a regression: 300 saved draws replayed on both
give bit-identical outputs on 0.12.0 and on the final v0.32.5 bundle, the
one NaN draw is NaN on both, and the cause is the model's gradients
overflowing (the CPU backend does the same on other draws).
`notes/texmo-unstable-draws-2026-12.md`.

Not checked: model rows on any v0.32.5 bundle except row 7 (gate cell,
bundle 216eb6a1) and the small MaxText rows; the jax suite on this commit's
tree (the four pinned files matched the 0.12.0 gate id by id on 27d4920b,
an earlier v0.32.5 bundle); CUDA (Fma excluded from fusion there,
untested); the doctest copy of branch 29's test (no doctest offline; an
identical standalone copy ran).
