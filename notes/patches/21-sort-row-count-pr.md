# Branch `fix-0.32.5/sort-row-count` -- carried clean (DEFENSIVE; carry-or-drop still the owner's call)

Old: `fix-0.32.4/sort-row-count` (patch 27, head 964680494). New head: 8a801cffd on v0.32.5 (cfc675e9). Patch: `21-sort-row-count.patch`.

## Port to v0.32.5

Same diff.

## Does it still do what it says? (read off the v0.32.5 code)

metal/sort.cpp has no commit v0.32.4..v0.32.5 (and kernels/sort.h only #4807, = old 17), so the patched code is the shipped one.

## Planned check (written before the build)

Build; its test (a regression test, not a detector, as before).

## Built and run (2026-11-30; branches.tsv column 10, README.txt)

build ok; suite no difference (regression test only)

---

## The fix-0.32.4 note (unchanged below this line)

# Branch `fix-0.32.4/sort-row-count` — the fork's own fix, carried as DEFENSIVE (carry-in 3)

Old: `fix/sort-row-count` (cbc659388, viewflags 0032, `sort-row-count-pr.md`).
Code applies unchanged. Carry-in 3 done:
`@unittest.skipIf("CI" in os.environ, "Allocates too much memory for CI")`
on `test_sort_rows_past_2_31` (4 GB input + 4 GB output + 2 GB pair).

**Fix round 2 (review 2): the test does not detect the bug on v0.32.4.**
`test_sort_rows_past_2_31` PASSES on vanilla v0.32.4, which has neither this
commit nor #4807. The evidence is `review2-accounting/tests-A-vanilla.log`
(an independent vanilla build, libmlx 9a29baf9, 65.8 s) and round 0's
`suite/mlx_suite-vanilla-gpu.log:2852`.

Why it passes is a hypothesis, not probed (fix round 4 rewording): Metal on
macOS 26 presumably truncates the sign-extended grid height to its low 32
bits, and below 2**32 rows those bits are the right row count. If so, the
`int n_rows` still produces an out-of-range grid height that the OS happens
to dispatch correctly, and past 2**32 rows the same truncation would
dispatch too few rows with no error. Nobody has inspected the dispatched
grid or run past 2**32 rows to confirm it (carry-in 7 below would).

So the branch is carried as a **defensive fix**: a size_t row count, and a
clean error past UINT32_MAX (single-block) or INT32_MAX (multi-block). Its
test is a regression test for the large-row-count path, **not a detector**.
The round-1 message said "the test was not run against the unfixed row
count". That was false: it was run twice and passed. The commit message is
reworded to match.

**Re-cut from the tag.** The branch used to be stacked on 17
(`fix-0.32.4/sort-partition-stride`, the #4807 cherry-pick), on the grounds
that this let it pass its own test on its own base. On v0.32.4 that does
not hold: the test passes without #4807. The code delta also applies to
v0.32.4 directly.

- New head: 44fe8241d. The old head 327802ccb is kept as
  `backup-r2/sort-row-count`.
- The code delta is identical to the old commit's, and the integration tree
  is unchanged (61a7fc34).
- Built alone with the 17F109 toolchain, 0 warnings
  (`fix2/build-sort-row-count.log`).
- On that build, `test_sort_rows_past_2_31` is ok on the GPU in 2 runs out
  of 2, and `test_sort` is ok on GPU and CPU (`fix2/27-branch-tests.log`).
- Patch: its own commit, base = v0.32.4.

Decision for Oleg: carry it (defensive, about 25 lines, no measured cost) or
drop it. The porter recommends carrying it, because without it the code
most likely depends on an undocumented truncation by the driver or hardware
(the hypothesis above).

Two related carry-ins were not run here:
- Carry-in 7 (gate phase): re-probe 0032's throw path now that #3675 is in
  the base (at least 2**32 rows, about 48 GB, thrown mid-tape).
- Carry-in 8 (post-0.12.0): plugin-side row chunking, for parity with XLA:CPU.


## Tests (MLX suite, test files from vendor/0.32.4)

| test | vanilla gpu | fork gpu | vanilla cpu | fork cpu |
|---|---|---|---|---|
| `test_sort_rows_past_2_31` | ok (not a detector) | ok | skipped | 2xskipped |
| `test_sort_rows_past_2_31`, 27 built alone (fix round 2) | | ok 2/2 | | skipped |

## Fix round 4 (message only)

Head 44fe8241d -> 964680494 (old head kept as `backup-r3/sort-row-count`),
tree identical. The commit message now states the 32-bit truncation as an
unprobed hypothesis ("presumably truncates"), as this note does above, and
re-wraps two lines that were longer than 72 columns.
