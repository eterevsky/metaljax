# Branch `fix-0.32.5/compiled-large-index-inputs` -- carried (union in test_compile.py)

Old: `fix-0.32.4/compiled-large-index-inputs` (patch 24, head 3762a08ee). New head: d2d94d6da on v0.32.5 (cfc675e9). Patch: `18-compiled-large-index-inputs.patch`.

## Port to v0.32.5

python/tests/test_compile.py conflicted with upstream test additions; union (upstream's first), same +/- lines.

## Does it still do what it says? (read off the v0.32.5 code)

mlx/backend/common/compiled.cpp has no commit in v0.32.4..v0.32.5 (nor through main), so the fix applies to the same code.

## Planned check (written before the build)

Build; its test.

## Built and run (2026-11-30; branches.tsv column 10, README.txt)

build ok; test_compile_strided_input_past_2_32 FAIL on vanilla gpu, ok on fork

---

## The fix-0.32.4 note (unchanged below this line)

# Branch `fix-0.32.4/compiled-large-index-inputs` — carried clean

Old: viewflags 0030: fork 15e157e97.

Fork-only fix.

Code clean; test union with upstream test_compile additions (test file only).

## Tests (MLX suite, test files from vendor/0.32.4)

| test | vanilla gpu | fork gpu | vanilla cpu | fork cpu |
|---|---|---|---|---|
| `test_compile_strided_input_past_2_32` | FAIL | ok | ok | ok |

Statuses: one entry per result line (a passing subtest prints nothing; "2x"
= the module run plus the per-test rerun after a module abort).
