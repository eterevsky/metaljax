# Patch 1: CompilationCacheTest skips before its base setUp

**Sent 2026-11-30 as https://github.com/jax-ml/jax/pull/42991** (branch
`fix-compilation-cache-test-skip` of the fork `eterevsky/jax`, one commit on
upstream main 0321d61; at creation: mergeable, CLA check passed). Oleg
reviewed the change and wrote the title and the description himself; the
commit message is that same text. The text as sent:

> **Fix compilation cache tests on unsupported platforms**
>
> (Prompted by the test runs in [metaljax](https://github.com/eterevsky/metaljax))
>
> In the initialization of the compilation cache test class `CompilationCacheTest`, `super().setUp()` is called before checking whether the test applies to the current platform, leading to the tests failing instead of being skipped. The feature is not currently implemented in metaljax 0.12, and the tests fail despite "metal" not being on the list of included platforms.
>
> The issue also makes the tests fail with `--jax_test_dut=neuron`, for the same reason.

Rule for every patch to an external project (Oleg, 2026-11-30): he writes the
title, the description and any reply himself; the agent supplies facts,
checks his draft for accuracy and fixes grammar at most. jax's contributing
guide asks the same ("do not use AI to speak for you, other than for
translation or grammar editing").

What follows are the agent's working notes behind the patch (the problem,
the reproduction, what was run). They were written as a draft for him and
were not sent.

---

# Working notes (not sent)

Title: Skip CompilationCacheTest before its base setUp replaces the cache

## Problem

On any platform other than TPU, GPU and CPU, every test in
`tests/compilation_cache_test.py::CompilationCacheTest` fails in cleanup with

    AssertionError: Test changed the compilation cache object: before test it was None, now it is <__main__.InMemoryCache object at 0x...>

instead of skipping. This affects an out-of-tree PJRT plugin, and in principle
also `neuron`, which jax already lists in `compilation_cache.py` and
`mlir.py` (for neuron this comes from reading the code, not from a run).

The cause is the order of operations in `CompilationCacheTest.setUp`:

1. `super().setUp()` runs `CompilationCacheTestCase.setUp`, which sets
   `cc._cache = InMemoryCache()`. Before that, `JaxTestCase.setUp` has entered
   `assert_global_configs_unchanged()` as a cleanup, and that cleanup recorded
   the cache object as it was before the test.
2. Then the platform check raises `SkipTest`.
3. When setUp raises, unittest does not call tearDown, so
   `CompilationCacheTestCase.tearDown` never runs `cc.reset_cache()`. The
   cleanups still run, and `assert_global_configs_unchanged` finds a
   different cache object and fails the test.

The leaked cache object also breaks the next test that checks it. In pytest's
file order that is `CompilationCacheDisabledTest::test_jit`.

## Reproduction without unsupported hardware

On a CPU-only machine with jax main, use `--jax_test_dut` (the absl flag that
`jtu.device_under_test()` reads) to name another platform:

    python tests/compilation_cache_test.py --jax_test_dut=neuron

Before: `Ran 37 tests ... FAILED (failures=34, skipped=34)`. Every one of the
34 `CompilationCacheTest` tests both skips and fails with "Test changed the
compilation cache object".
After: `Ran 37 tests ... OK (skipped=34)`.

(The flag only renames the platform for the test utilities; the computations
still run on CPU. That is enough here, because the bug is in the skip path.)

## Change

Check the platform first, and call the base `setUp` only on supported
platforms. 4 lines added, 1 removed, in one file. The skip condition and
message are unchanged, and nothing changes on TPU, GPU or CPU, where the skip
is not taken.

## What was run

jax main at 0321d61 (2026-11-29), with jaxlib 0.12.1 and ml_dtypes 0.7.0, on
an Apple M5 Max CPU. Each configuration was run before and after the change.

| run | before | after |
|---|---|---|
| `pytest tests/compilation_cache_test.py`, JAX_ENABLE_X64 unset | 36 passed, 1 skipped | 36 passed, 1 skipped (same outcome for every test) |
| same, `JAX_ENABLE_X64=1` | 36 passed, 1 skipped | 36 passed, 1 skipped (same outcome for every test) |
| `python tests/compilation_cache_test.py --jax_test_dut=neuron`, x64 unset | 34 failures, 34 skipped | OK, 34 skipped |
| same, `JAX_ENABLE_X64=1` | 34 failures, 34 skipped | OK, 34 skipped |

The 1 skip in the CPU runs is `test_jit_sharded` ("Test requires 2 global
devices and found 1"), both before and after.

`ruff check` (0.16.1, the version pinned in `.pre-commit-config.yaml`) passes
on the file. The full `pre-commit` (pyrefly included) was not run.

On a real out-of-tree backend: metaljax (a PJRT plugin that runs JAX on Apple
GPUs through Metal) with jax 0.12.0.1, where this class has 33 tests, whole
file, JAX_PLATFORMS=metal,cpu:
- before: 1 failed, 2 passed, 33 skipped, 33 errors;
- after: 3 passed, 33 skipped.

The failure is `CompilationCacheDisabledTest::test_jit`.

## Not run

- GPU and TPU. The changed lines run there only on the non-skip path, in the
  same order as before apart from the platform check moving ahead of the base
  setUp.
- `pytest -n auto` / multi-threaded runs. The class is
  `thread_unsafe_test_class`, and this change does not touch that.
- A real `neuron` device.

---
Notes for the owner (not part of the PR text):
- Every number above comes from logs in this directory. CPU:
  `runs/cc-{main,p1}-x64{off,on}.{log,xml}` and
  `runs/cc-{main,p1}-absl-dut-neuron{,-x64on}.log`. Metal: the audit's
  `.../post0120/audit/runs/summary.txt` (`orig_compilation_cache` and
  `patched_compilation_cache`, plugin 07ccf7b6). The audit's draft has the same
  code as this commit, with a different comment, so Metal was not re-run.
- `contributing.md` asks for an issue or discussion first for proposals not
  tied to a "contributions welcome" issue. Either open a short issue first, or
  decide that a 4-line test fix can go straight to a PR.
- (Done before sending: the commit was re-created with the author e-mail
  the CLA is signed with; the clone's auto-detected machine identity would
  have failed the CLA check.)
