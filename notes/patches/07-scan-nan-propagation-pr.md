# Branch `fix-0.32.4/scan-nan-propagation` — shrunk to the delta over upstream #4047

Old: `fix/scan-nan-propagation` (9773153b7, the cumnan item). Upstream #4047
("Propagate NaN in cummax and curmin", 7eb3d854, v0.32.1) is in the base and
covers the core case (a float32 NaN propagates). The fork test
`test_scans_nan` still FAILS on vanilla v0.32.4, on both devices
(`vanilla-probes/t0320-{gpu,cpu}.log`), so the patch is kept as a delta.

## What is still wrong on v0.32.4

`#4047` returns `numeric_limits<U>::quiet_NaN()` from any combine that sees a
NaN:

* **CPU, float16 / bfloat16: a NaN becomes 0.** `std::numeric_limits` is not
  specialized for `__fp16` or the bf16 type, so `quiet_NaN()` is a
  value-initialized zero. `mx.cummax([1, nan, 2, 0.5])` on the CPU stream:
  `[1, 0, 2, 2]` (cummin `[1, 0, 0, 0]`)
  (`vanilla-probes/cummax_cpu_halfnan.out`). A silent wrong answer.
* **complex64, both backends:** `is_floating_point_v<complex64_t>` is false,
  so a NaN in either part is dropped as before #4047.
* **Which NaN:** a canonical +NaN replaces the input's (sign and payload
  lost); on Metal a +-0 tie depends on where the zeros fall in the block.

## The delta

Upstream's `combine` structure, `scan_init` (complex init) and test are kept;
`combine` takes the fork's rule (keep the EARLIER operand's NaN, complex NaN
when either part is) and `contiguous_scan` folds nearest-first for these two
ops (`ScanFoldsNearestFirst`). CPU lambdas use the same rule. Upstream's
`test_cummax_cummin_nan` passes with it.

## Proposed upstream PR

Title/body: the commit message ("Propagate the first NaN through the max/min
scans, on every dtype"). The CPU float16/bfloat16 zero is the headline: it is
a regression-class wrong answer introduced by #4047's `quiet_NaN()` on types
without a `numeric_limits` specialization.

## Validation

`test_scans_nan`: vanilla FAIL (gpu: payload; cpu: float16 NaN read as 0),
fork PASS on both devices (see the test table). Builds standalone.


## Tests (MLX suite, test files from vendor/0.32.4)

| test | vanilla gpu | fork gpu | vanilla cpu | fork cpu |
|---|---|---|---|---|
| `test_scans_nan` | 2xFAIL | 2xok | FAIL | 2xok |

## Own tests on this branch alone (fix round 1)

Built with Python bindings on its own base (no other fork branch) and run
against its own test file, GPU and CPU: all ok (`fix1/branch-py/branch-tests.log`).
