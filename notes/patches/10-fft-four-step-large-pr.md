# Branch `fix-0.32.5/fft-four-step-large` -- carried clean (test only)

Old: `fix-0.32.4/fft-four-step-large` (patch 10, head 9e214619b). New head: cb6ca8f35 on v0.32.5 (cfc675e9). Patch: `10-fft-four-step-large.patch`.

## Port to v0.32.5

Same diff.

## Does it still do what it says? (read off the v0.32.5 code)

`test_fft_too_large` runs on the GPU stream; #4705 (87122b51) only filters size-1 axes in `nd_fft_op`, not the four-step path the test reaches.

## Planned check (written before the build)

Run it on vanilla and fork (GPU).

## Built and run (2026-11-30; branches.tsv column 10, README.txt)

suite: no difference

---

## The fix-0.32.4 note (unchanged below this line)

# Branch `fix-0.32.4/fft-four-step-large` — test-only

Old: viewflags 0014: #4013 (6c2f32716 -> upstream 47bbfe8f, v0.32.1, patch-id identical) + fork test f3061e887.

#4013 is in the base: dropped.

Fork commit "Run test_fft_too_large on the GPU stream" carried clean (it makes the existing upstream test exercise the Metal FFT).

## Tests (MLX suite, test files from vendor/0.32.4)

| test | vanilla gpu | fork gpu | vanilla cpu | fork cpu |
|---|---|---|---|---|
| `test_fft_too_large` | ok | ok | ok | ok |

Statuses: one entry per result line (a passing subtest prints nothing; "2x"
= the module run plus the per-test rerun after a module abort).
