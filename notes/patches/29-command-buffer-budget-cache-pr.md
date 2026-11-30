# Branch `fix-0.32.5/command-buffer-budget-cache` -- NEW: read the command-buffer budgets once per command buffer

New head: 78641e982 on fix-0.32.5/dispatch-counter (03; its test reads 03's
`metal::dispatch_stats`). Patch: `29-command-buffer-budget-cache.patch`.

## What upstream would review

metal: read the command-buffer budgets once per command buffer

Since #4647 `CommandEncoder::needs_commit()` -- called once per GPU
primitive by `gpu::eval` -- resolves MLX_MAX_OPS_PER_BUFFER and
MLX_MAX_MB_PER_BUFFER through `config::get` on every call: a thread_local
scoped-config check, a std::string key, the global config's shared_mutex
and a hash lookup, twice per primitive.  The values only matter when a
command buffer is about to be cut, and changing them in the middle of one
buffer has no useful meaning.

Cache them in the encoder: `needs_commit()` resolves them once per command
buffer (on its first call after a commit) and `commit()` invalidates the
cache, so a `config::update` / `scoped_update` still takes effect from the
next command buffer on -- including an update made by another thread in
the middle of an eval -- while the per-primitive path is an int compare.
With the variables exported before the first use, nothing changes.

Measured on an M5 Max, this change against the same tree with the cache
removed, alternating, 6 draws each (best of 25 per draw; indicative):
host encode per primitive (`async_eval` return of a 4000-primitive chain)
731-749 ns (median 741) with the cache, 810-896 ns (median 854) without --
about -110 ns per primitive; end to end per primitive (the same chain,
evaluated) 1377-1462 ns (median 1437.5) with, 1381-1564 ns (median 1457.5)
without -- about -20 ns, and the ranges overlap.

Not changed here: `scheduler::wait_for_capacity` now calls
`allocator::over_memory_limit()`, which takes the allocator mutex on every
eval step; that lock is the other per-primitive cost #4882/#4885 added and
is a separate question (it guards the memory accounting).

Test (tests/gpu_tests.cpp, "test command buffer budget follows config
updates"; it reads `metal::dispatch_stats`, a counter this fork carries -- an
upstream version must stand on v0.32.5 without it, e.g. a test through
`CommandEncoder::needs_commit` directly):
* budget 100000: a 200-primitive eval (longer than any device default)
  takes <= 2 command buffers;
* the first eval after an update to 4 already splits (9 primitives: 3
  buffers; 2 if the first buffer still used the old budget);
* 40 primitives at 4: >= 8 buffers;
* a 4000-primitive eval at 4, widened by another thread after 400
  dispatches, ends after < 400 buffers (measured 82; about 800 if the
  update were never seen in that eval).
The previous budget is restored on exit through a guard; a budget that
was never set is restored as the device default.  A build whose cache is
never invalidated fails it (wide = 5, first = 2, narrow = 2); a build without the
cache passes it.

## Interaction with the other fork branches (same file)

* 03 dispatch-counter: 29 is stacked on it (the test counts command buffers
  through `dispatch_stats`); 03's commit handler and accounting are
  untouched.
* 04 donate-through-stream-pins, 05 skip-empty-finalize: they change
  end_encoding / the pins and wait_for_capacity's finalize; 29 resets its
  cache in `commit()` only (where `buffer_ops_` is reset), so nothing in
  either changes.  05 skips committing an EMPTY buffer: no commit, no reset
  -- the next real buffer keeps the cached budget, which is the same buffer
  from the budget's point of view (nothing was encoded).
* 06 transient-byte-cadence: the one textual conflict (needs_commit and the
  commit() reset): hand union in the merge -- 06's transient-only size
  choice (its switch is already a function-local static) with 29's cached
  max_ops / max_mb.
* 27 config-default-per-call: unchanged; `config::get` is still how the
  budgets are read, now once per command buffer, and an UNSET budget gets
  the device default as before.  Because 27 keeps an unset variable unset,
  the test reads the previous value with a sentinel and restores an unset
  budget as the device default (it cannot be made unset again: config has
  no erase).
* The allocator lock in `scheduler::wait_for_capacity` (the other candidate
  for v0.32.5's +60 ns/primitive, `allocator::over_memory_limit()` taking
  the allocator mutex per eval step) is NOT touched: the memory accounting
  carries metaljax's no-panic contract.  A separate upstream question.

## Built and run (2026-11-30)

* Built in vendor/0.32.5 (SDK r8).  The doctest case is not compiled here (no doctest offline); the identical body
  runs as a standalone program (probes/b29/budget_test3.cpp): see README "Round 7" for the fork and broken-build runs.
* Interleaved measurement (same tree, cache vs no cache, 6 draws each, indicative): see the message.
