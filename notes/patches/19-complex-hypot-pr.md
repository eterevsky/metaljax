# Branch `fix-0.32.5/complex-hypot` -- carried clean (test only)

Old: `fix-0.32.4/complex-hypot` (patch 25, head 0b5a02549). New head: 33cad14da on v0.32.5 (cfc675e9). Patch: `19-complex-hypot.patch`.

## Port to v0.32.5

Same diff.

## Does it still do what it says? (read off the v0.32.5 code)

complex.h unchanged v0.32.4..main.

## Planned check (written before the build)

Run its test.

## Built and run (2026-11-30; branches.tsv column 10, README.txt)

suite: no difference

---

## The fix-0.32.4 note (unchanged below this line)

# Branch `fix-0.32.4/complex-hypot` — test-only

Old: viewflags 0031: #4345 (4a67b0c4e -> 90846adf, v0.32.3) + fork test e57145416.

#4345 is in the base: dropped.

Fork test (complex power at extreme magnitudes) carried clean; 26 adds its own test next to it (integration merge unions them).

## Tests (MLX suite, test files from vendor/0.32.4)

| test | vanilla gpu | fork gpu | vanilla cpu | fork cpu |
|---|---|---|---|---|
| `test_complex_power_extreme_magnitudes` | 2xok | 2xok | ok | 2xok |

Statuses: one entry per result line (a passing subtest prints nothing; "2x"
= the module run plus the per-test rerun after a module abort).
