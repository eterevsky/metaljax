# Branch `fix-0.32.5/norm-softmax-grid-slices` -- test commit only (#4717 is in v0.32.5)

Old: `fix-0.32.4/norm-softmax-grid-slices` (patch 15, head 2c8c1eb5a). New head: df6c9b78a on v0.32.5 (cfc675e9). Patch: `12-norm-softmax-grid-slices.patch`.

## Port to v0.32.5

The #4717 cherry-pick (12b833699) drops: patch-id identical to b996a43f, in v0.32.5. The fork test commit 2c8c1eb5a applies clean (same diff).

## Does it still do what it says? (read off the v0.32.5 code)

What the tests now guard: #4717 (softmax / logsumexp / rms_norm / layer_norm past a 2^32-thread grid) as regression tests; expected to pass on vanilla v0.32.5. `test_norm_rows_past_32bit_grid` needs > 16 GB on the CPU device (killed by the watchdog last time on both arms).

## Planned check (written before the build)

Run on vanilla v0.32.5 and fork, GPU (CPU leg under the 16 GB watchdog, as before).

## Built and run (2026-11-30; branches.tsv column 10, README.txt)

suite: no difference (CPU leg memguarded as before)

---

## The fix-0.32.4 note (unchanged below this line)

# Branch `fix-0.32.4/norm-softmax-grid-slices` — upstream cherry-pick + fork test

Old: viewflags 0019: backport 1fb60b933 of #4717 + fork test 66065f92a.

#4717 (b996a43f), main only: original cherry-picked -x (clean); fork test re-attached clean.

`test_norm_rows_past_32bit_grid` needs more than 16 GB on the CPU device (killed by the watchdog on both arms there; passes on the GPU). Consider gating it to the GPU before sending upstream.

## Tests (MLX suite, test files from vendor/0.32.4)

| test | vanilla gpu | fork gpu | vanilla cpu | fork cpu |
|---|---|---|---|---|
| `test_norm_rows_past_32bit_grid` | 3xFAIL | ok | KILLED>16G | KILLED>16G |
| `test_softmax_logsumexp_rows_past_32bit_grid` | 4xFAIL | 2xok | ok | 2xok |
| `test_softmax` | FAIL 2xok | 3xok | 2xok | 3xok |

Statuses: one entry per result line (a passing subtest prints nothing; "2x"
= the module run plus the per-test rerun after a module abort).
