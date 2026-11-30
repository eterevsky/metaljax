# Branch `fix-0.32.5/reduce-large-offsets` -- carried (test only; union in test_reduce.py)

Old: `fix-0.32.4/reduce-large-offsets` (patch 18, head 857010d3f). New head: 7bc2ad73c on v0.32.5 (cfc675e9). Patch: `14-reduce-large-offsets.patch`.

## Port to v0.32.5

#4888 (52e02c58) and #4755 (83df5f0a) added tests at the same spot of python/tests/test_reduce.py; resolved as a union (upstream's first), same +/- lines.

## Does it still do what it says? (read off the v0.32.5 code)

Guards the small-row reduction's offsets past 2^31 (a regression test since #4549).

## Planned check (written before the build)

Run on vanilla and fork.

## Built and run (2026-11-30; branches.tsv column 10, README.txt)

suite: no difference

---

## The fix-0.32.4 note (unchanged below this line)

# Branch `fix-0.32.4/reduce-large-offsets` — test-only

Old: viewflags 0022: #4549 (8a582bf99 -> 0840c42a, v0.32.4; code reverse-applies) + fork test 7f75b47cc.

#4549 is in the base: dropped.

Fork test re-attached; placed after upstream test_large_offsets (hand-resolved, test file only).

## Tests (MLX suite, test files from vendor/0.32.4)

| test | vanilla gpu | fork gpu | vanilla cpu | fork cpu |
|---|---|---|---|---|
| `test_large_offsets_short_rows` | ok | ok | ok | ok |

Statuses: one entry per result line (a passing subtest prints nothing; "2x"
= the module run plus the per-test rerun after a module abort).
