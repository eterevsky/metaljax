# Branch `fix-0.32.5/e8m0-scale-decode` -- NEW: branchless E8M0 scale decode (keeps #4756's 0xFF -> NaN)

New head: 0bfbf0510 on v0.32.5 (cfc675e9). Patch: `30-e8m0-scale-decode.patch`. One commit; its
message is the PR description (below).

## Why (for metaljax)

Row 7 (gpt-oss-20b) prefill went 132 -> 144 ms between the 0.12.0 bundle and the v0.32.5 bundles, with the same
dispatch and command-buffer counts.  Its MoE experts run mxfp4 `gather_qmv` (the plugin passes unsorted expert
indices), whose kernel source did not change; its per-scale E8M0 decode did (#4756).  Reverting only that hunk
restored the kernel's v0.32.4 time; this branch keeps the NaN semantics without the cost.

## What upstream would review

metal, cpu: branchless E8M0 scale decode (keeps 0xFF -> NaN)

#4756 (7d2d94a5) made the E8M0 scale decode map 0xFF to NaN, as the OCP
microscaling format specifies, with a second select:

    bits == 0 ? 0x400000 : (bits == 0xFF ? 0x7FC00000 : bits << 23)

The decode runs once per scale inside the mxfp4 / mxfp8 matvec loops
(fp_qmv_impl and its gather / fast variants, qvm, the qmm loaders), and the
extra select is measurable there: an mxfp4 `gather_qmv` at K = 2880 over 256
rows (a mixture-of-experts prefill, 32 experts, top-4) runs about 5-10 %
slower than before #4756.

Build the result without branches instead: place the 8 bits in the
exponent field and set the mantissa's top bit exactly for the two codes the
exponent field cannot express on its own,

    top = ((b + 1) >> 8) | ((b - 1) >> 31)     // 1 iff b == 0xFF or b == 0
    float:    (b << 23) | (top << 22)          // 0 -> 2^-127, 0xFF -> NaN
    bfloat16: (b << 7)  | (top << 6)

which is bit-for-bit the same value for every code (0x00 -> 2^-127,
0x01..0xFE -> 2^(b-127), 0xFF -> quiet NaN).  The CPU backend's decode
(backend/cpu/quantized.cpp) gets the same construction so the two stay
identical.  Every Metal path reads the scale through `fp8_e8m0`'s
conversion operators, so this one change covers qmv, qmm, the gather
variants, split-K, the NAX paths and mxfp8 as well as mxfp4.

Measured on an M5 Max (indicative: a shared machine, 6 interleaved rounds,
median [min, max] ms for 24 consecutive ops, bf16 activations, MLX_ENABLE_TF32=0):

  mxfp4 gather_qmv, 256 rows, K 2880 -> 5760:
    v0.32.4 91.7 [86.5, 114.0]  v0.32.5 100.5 [89.3, 124.7]
    v0.32.5 with #4756's fp8.h hunk reverted 94.4 [86.8, 96.8]
    this change 92.5 [87.7, 101.8]
  K 2880 -> 2880:
    v0.32.4 44.0 [40.1, 55.5]  v0.32.5 49.2 [41.7, 62.7]
    reverted 45.8 [40.5, 54.1]  this change 44.6 [39.7, 55.3]

Tests (python/tests/test_e8m0_scale.py): every finite code decodes to
2^(s - 127) exactly through dequantize (mxfp4 and mxfp8, CPU and GPU) and
through quantized_matmul with unit elements and a one-hot x, which runs
each backend's own decode (the CPU's dequantize takes an ops-level
fallback): codes 0..254, code 0 = 2^-127 exactly on the CPU, flushed to 0
on the GPU (float32 subnormal; vanilla gives the same); a
column of 0xFF scales gives NaN in exactly that output column through
dequantize, quantized_matmul at 1 and 64 rows, and gather_qmm with
unsorted and sorted indices, for mxfp4 and mxfp8 on the CPU and the GPU
(the test FAILS on a build with #4756's decode reverted).  On random
weights with ordinary scales every one of 84 outputs (dequantize, qmm at
1/3/64 rows, gather unsorted/sorted, gather qmm at 64 rows; float32,
bfloat16, float16 activations; CPU and GPU) is bitwise identical to
v0.32.5, and test_quantized gives the same results as v0.32.5.

## Built and run (2026-11-30)

* Branch arm build-b30 (Python bindings) and vendor/0.32.5 (SDK r5).
* python/tests/test_e8m0_scale.py: 3/3 on the branch and on vanilla v0.32.5 (the decode values are the same); on a build with #4756's fp8.h hunk reverted the NaN test FAILS.
* 84 outputs on random weights (probes/b30/dump.py; dequantize, qmm 1/3/64 rows, gather unsorted / sorted, gather qmm
  64 rows; f32 / bf16 / f16 activations; mxfp4 and mxfp8; CPU and GPU): bitwise identical to vanilla v0.32.5.
* test_quantized + test_e8m0_scale, branch vs vanilla v0.32.5, per test id: identical (gpu: the same 1,426 failing
  results on both -- MLX's default TF32 class; cpu: all ok).
* r7pf A/B (probes/r7pf/ops.py, 6 interleaved rounds, indicative): see the message.
