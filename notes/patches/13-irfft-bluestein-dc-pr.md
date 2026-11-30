# Branch `fix-0.32.5/irfft-bluestein-dc` -- carried clean

Old: `fix-0.32.4/irfft-bluestein-dc` (patch 16, head 9b6c07745). New head: 6b94d0509 on v0.32.5 (cfc675e9). Patch: `13-irfft-bluestein-dc.patch`.

## Port to v0.32.5

Same diff.

## Does it still do what it says? (read off the v0.32.5 code)

kernels/fft/readwrite.h changed only by #4740 (56c2bf92), which is the old branch 13 the 0.32.4 fork already carried, so the patched file is the shipped one.

## Planned check (written before the build)

Build; its test on vanilla and fork.

## Built and run (2026-11-30; branches.tsv column 10, README.txt)

test_irfft_non_hermitian_bluestein: 10 subtests FAIL on vanilla gpu, ok on fork

---

## The fix-0.32.4 note (unchanged below this line)

# Branch `fix-0.32.4/irfft-bluestein-dc` — carried clean

Old: viewflags 0020: fork e4759c5ac.

Fork-only fix (upstream main has the same code).

Commit unchanged.

## Tests (MLX suite, test files from vendor/0.32.4)

| test | vanilla gpu | fork gpu | vanilla cpu | fork cpu |
|---|---|---|---|---|
| `test_irfft_non_hermitian_bluestein` | 10xFAIL | ok | ok | ok |

Statuses: one entry per result line (a passing subtest prints nothing; "2x"
= the module run plus the per-test rerun after a module abort).
