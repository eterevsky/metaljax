# Branch `fix-0.32.5/eval-exception-cleanup` -- carried (3-way, same +/- lines)

Old: `fix-0.32.4/eval-exception-cleanup` (patch 29, head 1fe34e50d). New head: b58629ec7 on v0.32.5 (cfc675e9). Patch: `23-eval-exception-cleanup.patch`.

## Port to v0.32.5

Applies via 3-way: #4882 (a3a610bb) replaced the inline back-pressure in `eval_impl`'s try block with `wait_for_capacity`, and #4711 added an NDEBUG check, both above the catch block this patches.

## Does it still do what it says? (read off the v0.32.5 code)

The catch block (#3675/#4556 cleanup) is unchanged in v0.32.5 (transforms.cpp ~372-401), so keeping the first failure the flush meets still applies. The test's trigger still exists: `CustomKernel::eval_gpu` copies a non-contiguous input (custom_kernel.cpp:33-40) before `get_library` (52).

## Planned check (written before the build)

Build; test_eval.py's five tests on vanilla v0.32.5 (the last one should still fail there) and fork.

## Built and run (2026-11-30; branches.tsv column 10, README.txt)

build ok; test_eval_exception_cleanup_failure_is_reported FAIL on vanilla gpu, ok on fork

---

## The fix-0.32.4 note (unchanged below this line)

# Branch `fix-0.32.4/eval-exception-cleanup` — encerr, shrunk to the fork delta

Old: encerr-bp `fix/eval-exception-cleanup` = #3675 (c266fc158) + #4556
(3d1e0336c) + fork 45b5be785. Both upstream commits are in v0.32.4 (#3675
v0.32.1 patch-id identical; #4556 v0.32.4, code reverse-applies on the tag)
and are dropped. The fork commit carries clean (+ Claude trailer).

Still needed: on vanilla v0.32.4 the eval-cleanup still swallows its own
failures ("Preserve the original exception"), so
`test_eval_exception_cleanup_failure_is_reported` FAILS on vanilla GPU (the
original JIT error propagates; b is lost silently) and passes on the fork.
The other four tests of the commit pass on vanilla (they test #3675/#4556,
now upstream) and stay as regression tests
(`vanilla-probes/tevalclean-*.log`).

Known caveat (pre-existing upstream, not a port regression; review fix
round 1): `CommandEncoder::synchronize()` calls `error_.check()` right after
`waitUntilCompleted`, but Metal may run a command buffer's completion
handler -- the one that records the error -- after `waitUntilCompleted`
returns. A cleanup failure can then be missed by that synchronize (it is
raised at the next check instead), so this branch's own reporting test can in
principle be timing-dependent; it passed in every run here. Likewise
`~CommandEncoder` / `clear_streams()` only `waitUntilCompleted`, while
commit()'s and end_encoding's completion handlers capture `this`. A robust
fix waits on a handler-signalled flag (or an MTLSharedEvent) before
`error_.check()`; left for the upstream discussion.

Upstream PR: title/body = the commit message.

Fix round 2 (review 2): the commit message is reworded and the head is now
1fe34e50d (the old head e5d92e26c is kept as
`backup-r2/eval-exception-cleanup`; the tree is identical).
- The round-1 message listed six tests "each failing on v0.32.0". The
  commit adds only five test functions.
- The sixth bullet described a test that does not exist: the CPU stream
  waits on a GPU result and then throws (#4556's case, with a custom
  kernel). It is not in this commit, in encerr 45b5be7, or in the encerr
  fixmerge. On v0.32.4, upstream's own
  `test_eval_exception_after_cross_stream_wait` (gather_qqmm) covers that
  case, and the message now says so.
- The message now says that only `..._cleanup_failure_is_reported` fails
  on v0.32.4. The other four failed on v0.32.0 and now serve as regression
  tests for #3675.
- The subject is now "test throwing evals" (it was "test v0.32.0's throwing
  evals"). "The two backported commits" now reads "ml-explore/mlx#3675 and
  #4556".


## Tests (MLX suite, test files from vendor/0.32.4)

| test | vanilla gpu | fork gpu | vanilla cpu | fork cpu |
|---|---|---|---|---|
| `test_eval_exception_completes_evaluated_arrays` | ok | ok | ok | ok |
| `test_eval_exception_dropped_output_not_rewritten` | ok | ok | ok | ok |
| `test_eval_exception_then_clear_cache` | ok | ok | ok | ok |
| `test_async_eval_exception_signals_events` | ok | ok | ok | ok |
| `test_eval_exception_cleanup_failure_is_reported` | FAIL | ok | ok | ok |
