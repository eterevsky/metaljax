# Branch `fix-0.32.5/conv-bounds-int-overflow` -- carried (test only; union in test_conv.py)

Old: `fix-0.32.4/conv-bounds-int-overflow` (patch 20, head 525124210). New head: ad246a4bc on v0.32.5 (cfc675e9). Patch: `15-conv-bounds-int-overflow.patch`.

## Port to v0.32.5

#4653 (5c582abc), #4750 (8bbef759) and #4688 (6a304d14) added tests at the same spot; union (upstream's first), same +/- lines.

## Does it still do what it says? (read off the v0.32.5 code)

A filter wider than 32768 taps; #4653/#4750 changed the conv loaders' bounds, which is this test's territory, so it may now also exercise their fix.

## Planned check (written before the build)

Run on vanilla and fork.

## Built and run (2026-11-30; branches.tsv column 10, README.txt)

suite: no difference

---

## The fix-0.32.4 note (unchanged below this line)

# Branch `fix-0.32.4/conv-bounds-int-overflow` — test-only

Old: viewflags 0024: #4672 (3a2b4fdae -> 8295d5e5, v0.32.4; code reverse-applies) + fork test fdb47ca18.

#4672 is in the base: dropped.

Fork test carried clean.

## Tests (MLX suite, test files from vendor/0.32.4)

| test | vanilla gpu | fork gpu | vanilla cpu | fork cpu |
|---|---|---|---|---|
| `test_conv2d_filter_wider_than_32768` | ok | ok | ok | ok |

Statuses: one entry per result line (a passing subtest prints nothing; "2x"
= the module run plus the per-test rerun after a module abort).
