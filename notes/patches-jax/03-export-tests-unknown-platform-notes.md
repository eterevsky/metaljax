# Notes for the owner: jax export tests that hard-code their platform list

Working notes, facts only. Not issue or PR text: jax's contribution policy
asks that contributors not use AI to speak for them, so the commit message,
the PR title and the description are yours to write. The commit in the patch
carries a PLACEHOLDER subject for that reason; replace it (`git commit
--amend`) before sending.

Status: prepared 2026-12-11, NOT sent.

- Branch `metaljax/export-tests-unknown-platform` in
  `~/.cache/metaljax-bench/upstream/jax-patches` (worktree
  `jax-patches-wt/p6`), one commit `f7c5f764` on upstream main
  `844a9be75c6668a6d46674d6afffcd26c533ed02` (2026-12-10, fetched
  2026-12-11).
- Patch: `03-export-tests-unknown-platform.patch` (this directory),
  2 files, +44 / -18.
- Author line: Oleg Eterevsky <oleg@eterevsky.com> (the clone's configured
  identity; the address patch 01 was sent with).
- It supersedes the earlier draft branch
  `metaljax/export-test-skip-unexported-platform` (75a9971, 2026-11-30), which
  SKIPPED these tests outside cpu/tpu instead of running them.

## What `jax.export` is

`jax.export.export(jitted_fn, platforms=...)` lowers a FUNCTION to StableHLO
for the listed platforms; `Exported.serialize()` gives bytes and
`export.deserialize()` reads them back in any process; `Exported.call(...)`
runs it. Arrays are not serialized. With more than one platform the module
takes a platform-index argument and `lax.platform_dependent` branches are
kept for each listed platform. Calling on a platform that is not in the list
is refused at call time (`jax/_src/export/_export.py`,
`_call_exported_lowering`: "Function ... was exported for platforms ... but
it is used on ..."), unless the artifact was exported with
`DisabledSafetyCheck.platform()`. jax accepts ANY platform name at export
(no check against known platforms; `test_multi_platform_unknown_platform`
exports for "other" on purpose), so no jax-side change is needed for this
patch.

Measured on this machine (jax 0.12.1, metaljax rc1 plugin): an artifact
exported for `("cpu", "metal")` — including by a CPU-only process without
metaljax installed — runs on Metal and on CPU, across processes, with
`platform_dependent` metal branches, shape polymorphism, the VJP, bf16/f16.
So the tests below can run on such a platform if the platform is in their
list.

## What the tests assume

Seven tests export for a fixed tuple of platforms and then call the result on
the device under test:

| file | test | tuple | failure outside the tuple |
|---|---|---|---|
| export_test.py | test_multi_platform_nested_inside_single_platform_export | cpu, tpu, cuda, rocm, oneapi | call refused; expected value `_testing_multi_platform_to_add[platform]` KeyError |
| export_test.py | test_multi_platform_mlir_lower_fun_with_platform_specific_primitives | cpu, cuda, rocm, tpu, oneapi | expected value `dict(cpu=2, gpu=3, tpu=4)[dut]` KeyError (and the call would be refused) |
| export_test.py | test_multi_platform_and_poly | cpu, tpu (skips on GPU only) | call refused |
| export_test.py | test_ordered_effects_multi_platform_and_poly (v=9, v=10) | cpu, tpu (skips on GPU only) | call refused |
| lax_control_flow_test.py | test_platform_dependent_multi_platform_export_nested | inner cuda, cpu, rocm, oneapi; outer tpu, cpu, cuda, rocm, oneapi | call refused |
| lax_control_flow_test.py | test_platform_dependent_multi_platform_export_shared_jit | cpu, tpu, cuda, rocm, oneapi | call refused |

The two lax_control_flow tests are new in jax 0.12.1.

Other tests in upstream main with a hard-coded platform tuple (surveyed with
`git grep` over tests/) do not fail on an unlisted platform, so the patch
leaves them alone: they only lower (api_test, partitioning_test, lax_test
`lowering_platforms=`, pallas), call on an explicit CPU device
(lax_test::test_composite_with_multiple_platforms), loop over a
cpu/gpu/tpu device list (export_test::test_multi_platform,
test_multi_platform_nested, test_multi_platform_and_sharding), call only on
named platforms (test_memory_space_*, test_compute_on_host), or already guard
with `export.default_export_platform() in exp.platforms`
(lax_nd_loop_test) or a skip (test_multi_platform_with_donation).
export_test::test_unused_args_dce_poly_and_multi_platform already builds its
tuple from `export.default_export_platform()` — the same helper this patch
uses.

## The change

- A helper `_with_current_platform(platforms)` in each of the two files:
  returns the tuple unchanged if `export.default_export_platform()` is in it,
  else appends it. The five tuples above go through it.
- `_testing_multi_platform_fun_expected` (export_test.py): a platform not in
  `_testing_multi_platform_to_add` gets the "cpu" value, which is what
  `_testing_multi_platform_func`'s `default=` branch computes for it.
- test_multi_platform_mlir_lower_fun_with_platform_specific_primitives: the
  current platform, if it is none of cpu/cuda/rocm/tpu/oneapi, gets the same
  lowering rules as cpu (three `register_lowering` calls become loops over
  `cpu_platforms`), and the expected table uses `.get(dut, 2)`.
- Nothing is skipped. On cpu, cuda, rocm, oneapi and tpu the current platform
  is already in every tuple, so the exported modules, the registrations and
  the expected values are unchanged there (the GPU skip of the two `and_poly`
  tests stays as it is).

## How it was verified

Upstream main's tests cannot all run on the installed jax 0.12.1, so the
same edit (the patch applies to jax-v0.12.1's two files without fuzz) was
applied to scratch copies of the pinned jax-v0.12.1 tests and run with
jax 0.12.1, selection `-k "export or platform"` over both files (export_test
entirely, lax_control_flow_test's platform tests). Logs:
`~/.cache/metaljax-bench/logs/jax0121/export/verify/`.

- CPU, stock jax (metaljax plugin blocked from loading, `JAX_PLATFORMS=cpu`):
  before 167 passed / 22 skipped, after 167 passed / 22 skipped, no id
  changed outcome.
- Metal (`JAX_PLATFORMS=metal,cpu`, metal the default device, the
  frozen-0121rc1 plugin): before 122 passed / 7 failed / 60 skipped, after
  129 passed / 60 skipped. The 7 ids that moved, all failed -> passed:

  | id | cpu before/after | metal before/after |
  |---|---|---|
  | export_test::test_multi_platform_and_poly | pass / pass | FAIL / pass |
  | export_test::test_multi_platform_mlir_lower_fun_with_platform_specific_primitives | pass / pass | FAIL / pass |
  | export_test::test_multi_platform_nested_inside_single_platform_export | pass / pass | FAIL / pass |
  | export_test::test_ordered_effects_multi_platform_and_poly_v_9 | pass / pass | FAIL / pass |
  | export_test::test_ordered_effects_multi_platform_and_poly_v_10 | pass / pass | FAIL / pass |
  | lax_control_flow_test::test_platform_dependent_multi_platform_export_nested | pass / pass | FAIL / pass |
  | lax_control_flow_test::test_platform_dependent_multi_platform_export_shared_jit | pass / pass | FAIL / pass |

- The patched upstream-main files themselves, on CPU with jax 0.12.1: same
  outcomes as unpatched upstream main (168 passed / 22 skipped / 5 failed;
  the 5 failures are new upstream `test_unused_args_dce_*` tests that need a
  jax newer than 0.12.1, identical before and after).
- Not run: GPU, TPU, and upstream main with a matching jaxlib build.

## The other 44 ids of the class: export_harnesses_multi_platform_test (B1)

Not in this patch; a different cause. `PrimitiveTest` builds its device list
from cpu/gpu/tpu only, so on a metal machine it runs every harness on the CPU
device. The 44 failing rows (iota, iota_2x32_shape, random_*, sign_special_0)
have no array arguments, so `exp.call()` and the native run go to the
DEFAULT device (metal), outside the export's `("cpu","cuda","tpu")`. The same
happens on a GPU machine: those rows then run on the GPU in the "cpu"
iteration and pass silently, so their cpu leg is not tested there.

Two candidate changes, measured on Metal with jax 0.12.1 (scratch copies;
diffs against upstream main, where the file is identical to 0.12.1:
`~/.cache/metaljax-bench/logs/jax0121/export/harness-b1a.diff`, `-b1b.diff`):

- (a) wrap the native and exported runs in `with jax.default_device(device):`
  (12 lines re-indented; the same as the earlier draft branch
  `metaljax/export-harnesses-default-device`, 699b76f "wip3"). Metal: the 44
  pass; whole file 3,238 passed / 2,285 skipped, 0 failed. CPU (stock): 3,238
  passed / 2,281 skipped before and after, no id changed.
- (b) (a) plus adding the default device to the device list and
  `export.default_export_platform()` to `lowering_platforms` (+7 lines), so
  every harness also runs on the platform under test. Metal: 3,262 passed /
  2,261 skipped, 0 failed (24 rows that skipped as "uninteresting with fewer
  than 2 platforms" now run). CPU (stock): unchanged, as (a).

## What a maintainer might object to

- Tests in jax that make room for platforms jax itself does not ship; the
  counter-argument in the code is that `default_export_platform()` is already
  used this way in export_test and lax_nd_loop_test.
- The lower_fun test registers lowering rules for the current platform, a
  global registration in a test (the test already does this for cpu/gpu/tpu
  with its private primitives).
- The `.get(..., cpu value)` fallback in `_testing_multi_platform_fun_expected`
  would also hide a typo'd platform name in a call of that helper.
- Two copies of the same 4-line helper (export_test.py,
  lax_control_flow_test.py) instead of one in `jax._src.test_util`.
- The B1 file is left for a separate change; a reviewer may ask for it here.
