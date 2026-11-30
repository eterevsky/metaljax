# Branch `fix-0.32.5/reduce-dispatch-grid-overflow` -- carried clean (test only)

Old: `fix-0.32.4/reduce-dispatch-grid-overflow` (patch 14, head 2425cfe7e). New head: ceeaba96f on v0.32.5 (cfc675e9). Patch: `11-reduce-dispatch-grid-overflow.patch`.

## Port to v0.32.5

Same diff.

## Does it still do what it says? (read off the v0.32.5 code)

`test_init_reduce_large_output` on the GPU stream; #4888 (52e02c58) changed axis merging and row_reduce_small's counter, not the init reduce.

## Planned check (written before the build)

Run it on vanilla and fork.

## Built and run (2026-11-30; branches.tsv column 10, README.txt)

suite: no difference

---

## The fix-0.32.4 note (unchanged below this line)

# Branch `fix-0.32.4/reduce-dispatch-grid-overflow` — test-only

Old: viewflags 0018: #4437 (1588b4c58 -> 9cb9c06f, v0.32.4; code reverse-applies on the tag) + fork test 56a4765f7.

#4437 is in the base: dropped.

Fork commit "Run test_init_reduce_large_output on the GPU stream" carried clean.

## Tests (MLX suite, test files from vendor/0.32.4)

| test | vanilla gpu | fork gpu | vanilla cpu | fork cpu |
|---|---|---|---|---|
| `test_init_reduce_large_output` | ok | ok | ok | ok |

Statuses: one entry per result line (a passing subtest prints nothing; "2x"
= the module run plus the per-test rerun after a module abort).
