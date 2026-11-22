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
