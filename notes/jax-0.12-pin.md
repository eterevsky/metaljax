# The jax 0.12 pin (2026-10-28; gate tooling 2026-11-21)

metaljax 0.12.0 pins jax/jaxlib **0.12.0.1**.  From this pin on, metaljax's version tracks the jax release it is
built and tested against (Oleg, 2026-10-28, commit 719a743): 0.12.0 depends on its own jax release only, and jax
0.11 support is dropped.  Every fact below names where it was read; nothing is copied from prose that was not
re-checked.

## What is pinned

| what | value | read from |
|---|---|---|
| metaljax version | `0.12.0` | `pyproject.toml:3`; `src/metaljax/__init__.py:17` (`hatch_build.py:53-64` refuses to build when the two differ) |
| dependency range | `jax>=0.12.0,<0.12.1`, `jaxlib>=0.12.0,<0.12.1` (plus `numpy`, `ml_dtypes`; no `mlx`) | `pyproject.toml:26` |
| main `.venv` | CPython 3.14.4, jax 0.12.0.1, jaxlib 0.12.0.1, ml_dtypes 0.6.0, numpy 2.5.1, pytest 9.1.1, mpmath 1.3.0, flatbuffers 25.12.19; **no** `hypothesis` on 2026-11-21 (since 2026-12-01 the `.venv` is on jax / jaxlib 0.12.1 with hypothesis 6.170.24 and sortedcontainers 2.4.0, which the 0.12.1 suite step needs: RELEASING.md, step 2) | `importlib.metadata` in the venv, `uv pip list`, 2026-11-21 (and 2026-12-01) |
| benchmark venvs | `venvs/bench`, `venvs/gemma`, `maxtext/venv012`: CPython 3.13.5, jax/jaxlib 0.12.0.1, ml_dtypes 0.5.4; `maxtext/venv` stays on 0.11.0 and `venvs/jax0112` on 0.11.2 as comparison arms | `importlib.metadata` in each venv, 2026-11-21; `scripts/model_bench/versions.lock.md` ("jax 0.12 move") |
| pinned test tree | `jax-v0.12.0.1/` -- tag `jax-v0.12.0.1`, commit `dc4af684446e` ("Prepare for JAX release 0.12.0.1", 2026-10-20); read-only, gitignored | `git -C jax-v0.12.0.1 log -1`, `git describe --tags`; `.gitignore:19` |
| suite runner default | `run_jax_tests.PIN_DIR = "jax-v0.12.0.1"`; the gate (`scripts/release/jax_suite.sh`) uses the runner's default, and `jax_suite_diff.py` derives its default whitelist `notes/data/pinned-0.12.0.1-failures.txt` from the same constant | `scripts/run_jax_tests.py`, `scripts/release/jax_suite_diff.py` |
| the plugin's XLA | `d867969800d4a8fd045505eabc65e1e66f30794f` (2026-10-15), jax 0.12.0.1's own: the `archive_override` of module `xla` | `jax-v0.12.0.1/MODULE.bazel:34-44`; checkout `metaljax/xla-d8679698` (`git log -1`) |
| build mode | Bazel **8.7.0**, WORKSPACE mode (`local_repository` `xla` -> `/Users/oleg/metaljax/xla-d8679698`); `.bazelrc` imports `xla-d8679698/tensorflow.bazelrc` and re-points the downloader config at it | `plugin-native/.bazelversion`; `plugin-native/WORKSPACE:1-31`; `plugin-native/.bazelrc:32, 46-50`; commit 27a1bdf |
| PJRT C API | **0.116** at d8679698; the plugin reports `(0, 116)` | `xla-d8679698/xla/pjrt/c/pjrt_c_api.h:106,121`; `xla_bridge.backend_pjrt_c_api_version("metal")` on frozen-j012-merge15-69d44675 (`logs/jax0120/gatetools/parity/parity.out`) |
| StableHLO / VHLO | stablehlo `b9029ac2228a` at d8679698, current VHLO **1.22.0**; the plugin reports `stablehlo_current_version = [1, 22, 0]` | `xla-d8679698/third_party/stablehlo/workspace.bzl:21`; `external/stablehlo/stablehlo/dialect/Version.h:41` in the merge worktree's bazel output base (`_bazel_oleg/f8c107f1…`); backend attribute on merge15 (same `parity.out`) |

Not verified here: the PJRT C API / VHLO version jaxlib 0.12.0.1 itself was built with (the `stablehlo` Python
module is not importable from `jax._src.lib.mlir.dialects` in this jaxlib; `backend_pjrt_c_api_version("cpu")`
reads `(0, 0)` because the CPU client is not a C-API plugin).  jaxlib is built from the same XLA commit
(`MODULE.bazel`), so the versions should agree, but that was not measured.

Caution found on the way: main's own `plugin-native/bazel-plugin-native` output base still holds a stablehlo
whose `Version.h` says 1.20.0 (dated 2026-08-31, `_bazel_oleg/184815d5…`), i.e. main's `bazel-bin` was not
rebuilt after the XLA move (the merge builds happen in `.claude/worktrees/j012-merge`).  The loader falls back
to `bazel-bin` when `METALJAX_PLUGIN_PATH` is unset and no wheel copy exists, which is one more reason the gate
now refuses to run without an explicit frozen binary (`scripts/release/gatelib.sh`, `gate_require_plugin`).

The frozen binary is a BUNDLE, not a single dylib (fix round 2): the plugin links `@rpath/libmlx_metaljax.dylib`
and its LC_RPATHs are, in order, `@loader_path/../_solib_darwin_arm64/…`, `@loader_path/…runfiles…`,
`@loader_path/mlx/lib` and the absolute `/Users/oleg/metaljax/src/metaljax/lib/mlx/lib`
(`otool -l frozen-j012-merge15-69d44675.dylib`; the absolute one is `-Wl,-rpath,{mlx_dir}/lib` in
`plugin-native/third_party/mlx/workspace.bzl:69`).  A single frozen file therefore loads the dev tree's MLX (and
`mlx.metallib` beside it: `mlx-src/mlx/backend/metal/device.cpp` `load_colocated_library`), whose bytes nobody
recorded.  `scripts/release/plugin_identity.py freeze <built dylib> --tag <tag>` copies the plugin plus the
runtime it resolves into `~/.cache/metaljax-bench/frozen-<tag>-<sha8>/{libmetal_pjrt_native.dylib,
mlx/lib/{libmlx_metaljax,libjaccl_metaljax}.dylib, mlx/lib/mlx.metallib, MANIFEST}`; the bundle's own
`@loader_path/mlx/lib` rpath wins.  The gate accepts only such a bundle (`plugin_identity.py check`: every
resolved library and the metallib inside the bundle, by realpath) and records one identity digest over all of
it per step (`plugin.txt`) and per suite run (`run.json`, dlopen-probed at start and end).

Fix round 3 widened the identity to everything of metaljax a gate step executes.  The loader
`jax_plugins/metal/__init__.py` (it registers the metal linalg lowerings and host callbacks and sets
`MLX_ENABLE_TF32` / `MLX_METAL_GPU_ARCH` from `METALJAX_MATMUL_PRECISION`) ships in the same wheel, and every gate
venv imports it from a checkout's `src/` (editable installs; `.venv`, `venvs/bench`, `venvs/gemma` and
`maxtext/venv012` all resolve `/Users/oleg/metaljax/src/jax_plugins/metal/__init__.py`), so the identity also
hashes every `.py` of the `jax_plugins.metal` and `metaljax` packages as each step's interpreter resolves them
(`find_spec` in a child of that interpreter; the model step hashes all three venvs and requires them to agree;
`metaljax/lib/` is excluded -- binaries covered above, plus one header-generator script inside the vendored
MLX `include/` tree that is neither shipped nor imported).  Every `METALJAX_*` / `MJDBG_*` / `MLX_*` / `JAX_*` /
`XLA_*` variable is recorded (`plugin.txt` last column, `run.json` `env`), and an inherited `METALJAX_*` /
`MJDBG_*` / `MLX_*` one that is not on `MJ_ENV_ALLOW` in `scripts/release/gatelib.sh` refuses the gate: the
plugin reads ~40 such knobs (`getenv` in `plugin-native/metal` and `runtime`).  The release wheel is built from
the same bundle and verified against it and the gate's identity (`scripts/build_native_wheel.sh --bundle
<frozen-dir> --gate-dir <gate dir>`, `plugin_identity.py verify-wheel`; RELEASING.md step 5.5).

## What changed from 0.11.2 that mattered for the plugin

All on main between the 0.11.9 release (7546eb9) and 10cb73c; each line is the commit's own summary, re-read
for this note (`git show`):

- **Pin and packaging** (719a743): version 0.12.0, jax/jaxlib `>=0.12.0,<0.12.1`, `.gitignore` gains
  `jax-v0.12.0.1/`, main `.venv` to jax 0.12.0.1 and ml_dtypes 0.6.0.
- **ragged_dot** (924b2f6): jax 0.12 spells group starts `ends - group_sizes` instead of
  `concatenate([0], ends[:-1])`; the recognizer rejected it and row 10 fell to the dense chain (~1948 ms/tok).
  Both spellings match now.
- **XLA d8679698** (27a1bdf): PJRT C API 0.116, VHLO 1.22; VHLO 1.22's `compare_type WEAKORDER` declines at
  compile (jax never emits it); jax 0.12's explicit-axis meshes wrap values in `sdy.sharding_constraint`, so the
  recognizers look through the identity aliases (`metal_alias.h`; argmax on an explicit mesh had lost its fast
  path, 2.4-3.5x).
- **Narrow floats** (986d77f): `bitcast_convert` for every emulated f8/f6/f4 type, bit-exact vs XLA:CPU (the
  upstream f8E5M2 ldexp/frexp/flush ids pass; `scaled_dot_general` mxfp8/mxfp4 run).
- **int1/uint1** (dd7c167): ml_dtypes 0.6 exposes `jnp.int1`/`uint1`; S1/U1 are wire-only emulated types.
- **Layouts** (328ce7f): jax 0.12's layout API works (dense permutation layouts as metadata).
- **Callbacks** (89c0bc3): host callbacks go through jax's own lowering (`emit_python_callback` replaced for
  metal modules only).
- **Benchmark stacks** (13f7ed0): maxtext moves to `maxtext/venv012` (flax 0.12.12, drjax 0.2.1, tokamax
  0.0.12).

## The suite on 0.12.0.1

Newest complete run (`logs/jax0120/gap-1111/suite-m12`, main fdc702f, frozen-j012-merge12-0a7110e4), recounted
from its logs with the fixed parser: **29,571 passed / 129 failed / 7,098 skipped / 35 errors / 572 subtests
passed** over the 163 top-level files.  (The run's own `summary.csv` said 6,386 skips: the old parser dropped
files whose only outcome was "N skipped".)  Later per-file runs on merges 14-16 (`logs/jax0120/merge/suite-m14`,
`-m15`, `-m16`) change one id: `shard_map_test::test_custom_linear_solve_rep_rules` passes since the host-LU
merge (27a8ea6).

Against the 0.11.2 whitelist (135 ids, mapped by path below `tests/`), 125 ids carry over; 10 left, 4 arrived:

| | ids | why |
|---|---|---|
| left | `checkify_test::AssertPrimitiveTests::{test_assert_primitive_lowering, test_debug_check_noop}`, `jaxpr_effects_test::EffectOrderingTest::test_can_execute_python_callback` | not failing in m12 (likely the callbacks rework, 89c0bc3 -- not re-attributed here) |
| left | `layout_test::LayoutTest::{test_device_put_user_concrete_layout, test_host_auto_layout, test_in_layouts_jit_jnp_input}` | not failing in m12 (likely the layouts work, 328ce7f -- not re-attributed here) |
| left | `profiler_session_test::…{custom,empty,without}_session_id` (3) | not failing in m12 |
| renamed | `lax_autodiff_test::testAcoshGradLargeValuesFloat64` -> `testAsinhAcoshGradLargeValuesFloat64{0,1}` | jax 0.12 parametrized the test; still f64 compute (whitelisted 2026-11-02) |
| arrived | `checkify_test::AssertPrimitiveTests::test_enable_x64_inner_scope{0,1}` | new in jax 0.12; f64 compute (whitelisted 2026-11-02) |

The draft whitelist `notes/data/pinned-0.12.0.1-failures.txt` (128 FAILED + 35 ERROR ids; since 2026-11-29 the
committed file is the one regenerated from the 0.12.0 gate, 126 + 35) and its per-file
baseline `notes/data/pinned-0.12.0.1-counts.csv` (164 files: 36,805 collected, 29,708 executed, 7,097 skipped)
are built from these runs by `logs/jax0120/gatetools/bin/build_whitelist.py`; every id resolves in a whole-tree
`--collect-only`; every entry carries a class (0 UNCLASSIFIED).  The baseline is what makes "tests turned into skips" a REGRESSION (coverage lost) rather
than a PASS: per-file executed counts were identical across the m12/m14/m15/m16 runs of four different binaries
except lax_test's one skipped -> passed id (`logs/jax0120/gatetools/round2/stability.py`), so the tolerance is
0.  Both are regenerated from the release binary at the gate (the whitelist's header names the command).

**Subtests are tests, not reports** (fix round 3).  Under pytest 9.1.1 a failing unittest `self.subTest` (absltest
is unittest; 20 pinned files use it) prints `SUBFAILED(<params>) <parent id>`, counts the subtest under "failed"
and leaves the PARENT's own report PASSED -- no `FAILED <parent id>` line (measured on a synthetic file and on
the real `pickle_test.py` with one injected subtest failure: "1 failed, 19 passed, 3 skipped, 7 subtests
passed", the parent among the 19 passed; `logs/jax0120/gatetools/round3/subtest/`).  The gate now treats a test
with any failed subtest as a FAILED test keyed by its parent id (`scripts/pytest_plugin/mj_outcomes.py`
`test_level`); report counts still reconcile exactly with pytest's final line, and the per-file baseline is in
test-level counts.  For the draft baseline the two are identical: no file of suite-m12/m14/m15/m16 (or of any
later outcomes record) has a failed or skipped subtest report (`grep -rl '^SUBFAILED'`: 0 files), and every
baseline row's collected count equals the collect-only listing's, so no id changed class.
Fix round 4 adds the SKIPPED side: a test whose subTest iterations turn into skips stays "passed" at test
level, so the baseline also carries per file `sub_executed` (passed + failed + xfailed subtest reports) and
`sub_skipped`; fewer executed subtests is COVERAGE LOST, and a whitelisted test that stops failing while a
subtest of it is skipped is not FIXED.  The draft baseline's two columns come from each row's same source log
("N subtests passed" + SUBFAILED lines; `logs/jax0120/gatetools/round4/bin/add_sub_columns.py`): 22 files,
572 executed subtests, 0 skipped (every row's collected equals the collect-only count).  The per-file
"subtests passed" counts are identical across every Metal run of these files on record
(`round4/bin/substability.py`), so the tolerance is 0 here too.

**Whitelist states.**  Each entry's annotation starts with its class, from a CLOSED vocabulary (fix round 4):
the twelve vetted classes in `jax_suite_diff.py` VETTED_CLASSES, `ACCEPTED-REGRESSION: <where>`, or
`UNCLASSIFIED`; any other first word (a near-miss such as `ACCEPTED_REGRESSION:` or `UNCLASIFIED`) is
MALFORMED -- INCOMPLETE always, REGRESSION when its test fails.  `UNCLASSIFIED` (or no annotation) is
unvetted: its test failing makes the gate REGRESSION.  `ACCEPTED-REGRESSION: <where Oleg's sign-off is
recorded>` carries a known regression into a release; the step then reads REGRESSION-ACCEPTED (exit 4; never
PASS), and summary.py prints the ids in its overall line.  `--emit-whitelist` regenerates the whitelist and
baseline only from a run that passes against the current pair (it refuses REGRESSION, INCOMPLETE and smoke
runs, exit 2, writing nothing): it removes FIXED ids and raises counts; a lower executed count needs
`--accept-coverage-drop <file>` (recorded in the csv and reported), collected-count drift
`--accept-baseline-drift`.  Outside `--smoke` the verdict's reference is the pin's own pair: a judgment against
any other whitelist or baseline file is INCOMPLETE, and `--emit-whitelist` / `--bootstrap` write only
`notes/data/pinned-<pin>-{failures.txt,counts.csv}`, the pair the run was judged against (fix round 4).
Fix round 5: the pair is also pinned by CONTENT -- both files must be committed and byte-identical to HEAD
when a (non-smoke) verdict is judged, or it is INCOMPLETE; their sha256 and the HEAD commit go into
`jax_suite.json` and the report, and summary.py requires them.  So a regenerated or hand-edited pair is
committed (reviewed) before it judges anything.  `--emit-whitelist` keeps every entry that is not FIXED: an
entry whose test (or failing subtest iteration) is now skipped stays with its annotation, tagged
`[SKIPPED-ACCEPTED <date>: ...]` (it needs `--accept-coverage-drop <file>`, and its skip is then not coverage
lost again); every removed entry is printed `REMOVED <id>: <why>`.

### Which test directories run (decided 2026-11-21)

Upstream's pytest CI runs `pytest tests examples` recursively (`jax-v0.12.0.1/ci/run_pytest_cpu.sh:62`,
`run_pytest_cuda.sh:113`).  Measured per file on main's binary (frozen-j012-merge15-69d44675,
`JAX_PLATFORMS=metal,cpu`, `logs/jax0120/gatetools/subdirs/perfile/`):

| directory | files | collected | on Metal | decision |
|---|---:|---:|---|---|
| top level | 163 | 36,798 | the suite above | included |
| `third_party/` | 1 | 7 | 7 passed (scipy line search on `jax.scipy.optimize`) | **included** |
| `pallas/` | 64 | 10,276 | 471 passed, **64 failed**, 9,741 skipped, 15 collection errors | excluded: every failure is `MLIR translation rule for primitive 'pallas_call' not found for platform metal` (the same tests skip on CPU: 41 passed / 65 skipped there for the three affected files); the 15 errors import Bazel-only helpers (`jax._src.pallas.pallas_test_util`, `jax._src.hypothesis_test_util`) or `hypothesis`; the passes are trace/numpy-level |
| `mosaic/` | 11 | 198 | 144 passed (pure-Python constraint solver), 52 skipped, 7 errors | excluded: Mosaic GPU, CUDA-only |
| `multiprocess/` | 17 | 195 | 195 skipped ("Test requires multiple processes") | excluded |
| `thunky/` | 3 | 50 | 50 skipped ("requires a GPU backend") | excluded |
| `numerics/` | 10 | 0 | 10 skipped (module-level "Only runs under Bazel") | excluded |
| `filecheck/` | 0 pytest files | -- | `*.filecheck.py` lit tests | excluded |

Collect-only check (`logs/jax0120/gatetools/collect/compare.txt`): one-process `pytest --collect-only` over the
whole tree collects 47,524 ids (22 collection errors); the runner's per-file collection over its 164-file
selection collects 36,805, identical to the tree's ids inside the selection; the 10,719 outside are exactly
pallas 10,276 + mosaic 198 + multiprocess 195 + thunky 50.

Whether Pallas-on-Metal should be gated at all (a whitelisted "no Pallas lowering" class of 64 ids, or a Metal
Pallas backend) is open for Oleg.

## How to move the pin next time

1. Clone the new tag next to the repo (`git clone --depth 1 -b jax-vX.Y.Z https://github.com/jax-ml/jax
   jax-vX.Y.Z`), add it to `.gitignore`; never modify it.
2. Read its `MODULE.bazel` `archive_override` for `xla`; check out that commit as `metaljax/xla-<sha8>`, repoint
   `plugin-native/WORKSPACE` and `.bazelrc` (absolute paths), diff `build_defs/xla.bzl` against XLA's lists,
   build, freeze, and confirm `backend_pjrt_c_api_version("metal")` and `stablehlo_current_version` against the
   new `pjrt_c_api.h` / stablehlo `Version.h`.
3. Change `PIN_DIR` in `scripts/run_jax_tests.py` -- the one place the gate names the tree.  `jax_suite_diff.py`
   then expects `notes/data/pinned-<version>-failures.txt` and refuses (INCOMPLETE) a whitelist keyed on another
   tree.
4. Re-decide the subdirectories: the runner stops on any subdirectory with test files that is in neither
   `SUBDIRS_INCLUDED` nor `SUBDIRS_EXCLUDED`.  Re-run the collect-only comparison.
5. Run the full suite on the candidate's frozen bundle, then BOOTSTRAP the new whitelist and baseline:
   `jax_suite_diff.py <run> --emit-whitelist notes/data/pinned-<version>-failures.txt --bootstrap --previous
   notes/data/pinned-<old>-failures.txt` (refused once the new pin's whitelist or baseline exists, and when
   `--previous` is keyed on the new tree itself, and when HEAD has either file -- removing them by hand does
   not make a pin move; refuses an incomplete run; carries each class over by the id
   below `<checkout>/tests/` -- printed as reviewed by nobody for the new tree -- writes every other
   failing/erroring id UNCLASSIFIED, and writes `pinned-<version>-counts.csv` beside it).  The bootstrapped whitelist cannot PASS
   until every UNCLASSIFIED entry is classed -- review each with Oleg and rerun each new failure on CPU -- and
   until the pair is committed (a verdict is judged against HEAD's content).
   `scripts/release/gatetools_test.py` is the tooling's own self-test (synthetic trees, real pytest
   processes, no GPU).
5a. Rebuild the RUN-ANYWAY list for the new tree (`notes/data/pinned-<version>-run-anyway.txt` + its
   `-counts.csv`; format and lever: the runner's header and `scripts/pytest_plugin/mj_run_anyway.py`).  It is
   keyed by the tree's ids and gate lines, and upstream adds and moves device gates between releases, so nothing
   is carried over automatically, and `--emit-run-anyway` cannot do it (it regenerates only the pin's own list).
   The working sequence (walked end to end by gatetools_test.py::test_ra2_pin_move_sequence_of_item_5a):
   (1) by hand, write the new pin's list at its default path -- the old pin's entries re-keyed to the new tree
   with every gate line re-read from the new source, plus the new tree's device-gated skips that CPU passes --
   keeping only tests whose ASSERTED behaviour reaches the plugin (a test whose only assertion is a trace-time
   jax error, or that asserts nothing the plugin does, is out even if its setup touches Metal), and COMMIT it
   (every reference is judged by its committed content); (2) run the gate on the candidate bundle, bootstrap
   the pair from that run (item 5), class every UNCLASSIFIED entry the bootstrap wrote (item 5: until then
   the step reads REGRESSION and step 3 is refused) and commit it: only then does the step read INCOMPLETE for
   the missing run-anyway baseline alone -- a listed id that fails in the second pass reads as a NEW failure
   until it is removed from the list (back to step 1) or whitelisted with a class; (3) `jax_suite_diff.py <run> --emit-run-anyway <list>` on the same run (a missing or
   untracked baseline of a committed list does not stop it) drops the ids that fail the probe rules -- not
   touching the metal device, or running something on the CPU device of their own outside host callbacks --
   or that no longer exist / run upstream, and writes the baseline; it refuses failures, skips and coverage
   losses, which a human resolves by editing the list (back to step 1); (4) review and commit the list and its
   csv, and run the gate again (the emit rewrote the list's provenance line, so the run of step 2 no longer
   matches it): it must PASS.  The left-out candidates go into
   `notes/data/pinned-<version>-run-anyway-leftout.tsv` with their reasons.  Also decide
   `notes/data/pinned-<version>-test-helpers.tsv` (test files that import a source-tree-only helper such as
   `jax._src.hypothesis_test_util`): it changes the NORMAL pass, so it is created before the bootstrap run whose
   whitelist and baseline it shapes, never added to a pin whose references were made without it.
6. `pyproject.toml` dependency range and version, `src/metaljax/__init__.py`, the venvs (snapshot first; the
   jax step's interpreter keeps the test packages the references were measured with -- RELEASING.md, step 2), the
   benchmark stacks (`scripts/model_bench/versions.lock.md`), then the docs (CLAUDE.md, README, STATUS,
   RELEASING) -- never by global replace: metaljax's own 0.11.x versions share jax's number space.

## jax 0.12.1: closed-over arrays over 1 KiB are executable arguments (behaviour change)

Found in the 0.12.1 port's review round 2 (S2); measured on CPU in both venvs by the reviewers, and through the
plugin's ingest narration by `tests/test_const_args.py`.

jax 0.12.1 turned on `jax_use_simplified_jaxpr_constants` and raised `jax_embedded_constants_max_bytes` from 32
to 1024 (jax-v0.12.1 `config.py` 1497-1516 against 0.12.0.1's 1432-1446, False / 32).  A non-scalar
closed-over array of more than 1 KiB (`core.py` `is_hoistable`) reaches the plugin as `%argN {jax.const =
true}`, ahead of the user's arguments, not as a constant in the module.  What users meet:

* On jit's C++ fast path jax transfers it once and keeps the device buffer (`pxla.py` 1991-2009): one copy,
  then none.
* On a call that refuses the fast path -- ANY effect, ordered or not (`jax.debug.print(ordered=True)`,
  `io_callback`, unordered effects too: `pjit.py` 211), RefEffects, a PGLE rebuild -- jax's Python path
  re-shards it on EVERY call (`_pjit_call_impl_python` -> `shard_const_args`, `pjit.py` 1190): a 100 MB
  closed-over table under an ordered print is copied host -> device on 3 of 3 calls (reviewer CPU probe);
  `test_const_args.py` pins 1 / 1 / 1 transfers of a 64 KiB weight over 3 such calls on metal, against 1 /
  0 / 0 on the fast path.  On 0.12.0 the constant was in the module, folded and lowered once.
* The fresh buffer per call also defeats the plugin's identity-keyed packs (`Tape()`'s pack_arg_ids and data
  pointers, metal_executable.cc 793-826): a closed-over weight feeding a qmm / projection / stacked pack
  repacks each call, and after `kMaxRepacks` = 8 (`kMaxProjRepacks` = 2) the executable re-lowers without
  them.  Not observed on metal (no probe ran), and whether the 0.12.0 recognizers fired on EMBEDDED weights
  was not established either; model rows pass weights as arguments and are unaffected.
* A table DERIVED from such an array inside a loop body is no longer foldable (it depends on an argument):
  the row-10 fold fix's own test corpus closes over 2-4 KiB numpy tables (round-2 review E2) and must be
  rebuilt from jnp ops before it is merged onto the 0.12.1 tree.  Row 10's own YaRN table is iota-derived and
  stays foldable.
* Const args are never donated (`pxla.py` 887); a multi-GiB constant now enters through BufferFromHostBuffer,
  so the memory governor's admission applies (an improvement over embedding it).
* Escape hatch: `JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS=False` restores 0.12.0's embedding (test_const_args:
  0 transfers).
* texmo: only the four `bytes|` configs (big02, big13 x 2 shapes) have one (the 256x256 one-hot identity);
  `plugin-native/texmo_gate.py` passes `lowered._lowering.const_args` ahead of the arguments.

### Can the plugin avoid the repeated copy? (proposal, not implemented)

The copy happens in `BufferFromHostBuffer`, BEFORE Execute, and PJRT does not say the buffer is a `jax.const`
argument (that attribute is on the module's parameter, which the plugin does read at compile).  So the plugin
cannot skip the transfer at Execute; it can only make a repeated transfer cheap at the transfer itself:

1. A content-verified cache of recent large immutable host transfers, keyed by (host pointer, byte size,
   dtype, shape) and checked by a full-content hash (xxh3 at ~30 GB/s, about a memcpy's cost on the host but
   no device allocation, no governor admission and -- the real win -- the SAME mx::array, so identity-keyed
   packs stay hot and kMaxRepacks is never reached).  Only above a size floor (e.g. 1 MiB), only for
   `kImmutableOnlyDuringCall` / `kImmutableUntilTransferCompletes` semantics.
2. Risks, each a must-handle:
   * donation: two PJRT buffers would share one device array; a donated one would let an executable write in
     place into storage the cache hands out again.  Shared buffers must be marked non-donatable (the
     executable copies instead), or the cache entry dropped on donation -- before the write.  jax never
     donates const args, but a user array that happens to match a cached transfer could be donated.
   * the governor: retained cache bytes are device memory nobody holds; they must be counted as
     RECLAIMABLE (dropped first under pressure, before any refusal) or the no-panic contract's accounting
     is off.
   * in-place mutation of the numpy source between calls with the same pointer: caught only by the full
     hash (a partial / page-sampled hash would serve stale weights: silent wrongness).
   * hash cost on every large transfer, including ones that never repeat (model loads): bounded by keying
     first on (pointer, size) and hashing only on a key hit.
3. An alternative that needs no cache: use the `jax.const` parameter attribute at compile to exempt const
   arguments from the repack COUNTERS when their bytes are unchanged (a content check before repacking) --
   keeps packs, still pays the transfer.
4. The clean fix is jax's: keep the sharded const args across Python-path calls as the fast path does
   (an upstream issue / patch for Oleg to send).
