# Branch `fix-0.32.4/compiled-constant-names` — NEW fork fix (metaljax "MLX bug #8")

Head 0d6cb50ab (was ce4e8d36a; message-only reword, tree unchanged), one commit cut from v0.32.4, `mlx/compile.cpp` (+22/-4) and
`python/tests/test_compile.py` (+50). Not in upstream: the naming code is the
same on upstream main fc344c986 (2026-11-06) and on v0.32.0.

## Proposed PR

**Title:** Give fused kernels with different sources different names

**Body:**

`Compiled::Compiled` names a fused kernel after its tape, the
constant/scalar/vector pattern of its inputs and their dtypes, plus
`std::hash` of its inlined constants' text. The name is the cache key of the
kernel library: `metal::Device::get_library` keeps one library per name for
the life of the process; the CPU backend keeps one per name in memory and as
`$TMPDIR/mlx/<version>/cpu/lib<name>.so`; the CUDA backend keeps one JIT
module per name in memory and as PTX on disk. On a hit the source is never
rebuilt, so two different kernels with the same name share whichever was
built first. Two parts of the name are ambiguous:

1. The constants are printed back to back with no separator and no dtype:
   `(2, 14)` and `(21, 4)` both hash `"214"`.

   ```python
   x = mx.array([1, 2, 3], dtype=mx.int32)
   mx.compile(lambda x: (x + 2) * 14)(x)   # [42, 56, 70], right
   mx.compile(lambda x: (x + 21) * 4)(x)   # [42, 56, 70], want [88, 92, 96]
   ```

   Floats collide the same way (`x * 3 + 10.5` then `x * 31 + 0.5`), and so
   do `minimum`/`where`/`clip` bounds.

2. The tape lists each node's inputs by their `NodeNamer` names (A..Z, AA,
   AB, ...) with no separator. With more than 26 named arrays, `Add(A, AB)`
   and `Add(AA, B)` both print `AddAAB`, so two kernels that differ only in
   how one node is wired get the same name (no constants needed; the new
   `..._wiring` test builds such a pair from a sum of 20 inputs).

The fix keeps the readable part of the name and replaces the hashed
constant text by a description with explicit separators: every tape node's
name, dtype, output flag, primitive and inputs, then every input's kind and
dtype, and for a constant the literal `print_constant` writes into the
source, tagged with its dtype. Equal names then imply equal sources (up to a
64-bit hash collision). Apart from the kernel names, the generated code, the
number of kernels and when they are built do not change; the name is built once per traced graph.
Every Compiled kernel gets a new name, so libraries left in the CPU/CUDA disk
caches by an older build are simply never looked up again.

## Evidence

Tests: `test_compile_kernels_differing_only_in_constants` (int pair above,
float pair, minimum pair (7, 12)/(71, 2)) and
`test_compile_kernels_differing_only_in_wiring`. Test files from the branch;
CPU runs each with a fresh `TMPDIR` (logs `fuse8/fix/mlxtests/`).

| test | vanilla v0.32.4 gpu | branch alone gpu | vanilla cpu | branch alone cpu |
|---|---|---|---|---|
| `..._differing_only_in_constants` | FAIL ((21, 4)) | ok | FAIL ((21, 4)) | ok |
| `..._differing_only_in_wiring` | FAIL (second graph) | ok | FAIL (second graph) | ok |
| whole `test_compile.py` | 71 ok, 2 FAIL (the two above) | 73 ok | 71 ok, 2 FAIL | 73 ok |

Branch built alone: `mlx-rebase-build-fuse8fix(-raw)`, Python arm
`mlx-rebase-build-src-fuse8fix/python`, 0 warnings (`fuse8/fix/build-fuse8fix.log`,
17F109 toolchain).

How metaljax hit it (bug #8, open since 2026-08-05): the plugin's scatter
lowering builds XLA's out-of-bounds drop mask `(i0 < 0) | (i0 > top0) |
(i1 < 0) | (i1 > top1)`; fused, its constants are (0, top0, top1). A
scatter into a 3x15 operand ("0214") followed by one into 22x5 ("0214") ran
the first mask on the second scatter and dropped every update with row > 2.
Investigation and the independent check: `logs/jax0120/fuse8/README.txt`
(root-cause and refute sections).

## Sibling sites (by-name kernel caches), and why each is covered or safe

- Compiled on Metal, CPU and CUDA: all key on `kernel_lib_`; fixed here.
- `fast::metal_kernel` (custom kernels, metaljax's msl_scan kernels): the
  library name includes `std::hash` of the FULL generated source
  (`custom_kernel.cpp`), so it cannot alias different sources (64-bit hash).
- Gather/scatter/slice_update/masked_scatter (`indexing.cpp`): names are
  `fmt::format` of dtype names, flags and small integers with `_`
  separators; the dtype-name pairs (`float32int32`) split uniquely because
  every type name is letters followed by digits (or `bool_`). The runtime
  detector of the root-cause stage (every library hit re-runs its builder
  and compares source hashes) found no other mismatch over the whole
  sparse test file and `lax_numpy_indexing_test.py`.
- Hadamard (`hadamard_<n*m>_<type>`): m is 1, 12, 20 or 28 and n a power of
  two, so n*m determines (n, m). Dynamic-slice offset: keyed by the only
  input of its builder (the dtype).
- `jit_kernels.cpp` (about 45 names): compiled only with `MLX_METAL_JIT=ON`.
  metaljax's builds use `MLX_METAL_JIT=OFF` (precompiled metallib, kernels
  looked up by their compile-time `host_name`), so they are not in our
  build; not audited one by one.
- CPU disk cache keyed by `version()` only: vanilla and fork builds of 0.32.4
  share `$TMPDIR/mlx/0.32.4/cpu`. Safe for the fork today because no fork
  branch changes the CPU codegen (only dispatch decisions in
  `common/compiled.cpp`), so equal names still mean equal sources. A future
  codegen change under the same version would need the source hash in the
  file name (decision for Oleg, not in this branch).

## Integration and plugin results (fuse8/fix)

Merged --no-ff into vendor/0.32.4: a745bbd80 (tree 7f35b83e) on top of
f90d08f31; clean merge. Build `mlx-rebase-build-fork3(-raw)`, 0 warnings;
SDK `mlx-rebase-sdk-r3`; plugin arm R5 = `frozen-j012-mlxrebase-R5-2e9f2008.dylib`
(j012-mlxrebase worktree, staged; the only plugin source change is an unrelated
review nit in compile.cc). On R5 vs R4 (logs `fuse8/fix/`):

- p16 (the old standalone repro): 22x5 wrong 287/281/282 and 267/301/304 of
  1100 on R4, 0 everywhere on R5.
- upstream `test_bcoo_concatenate5` + `test_bcoo_spdot_general0` + `6` in one
  process: R4 2 failed, R5 3 passed. Whole `sparse_bcoo_bcsr_test.py`: R4
  418 passed / 2 failed, R5 420 / 0. The other 11 pinned files: identical ids.
- plugin `tests/test_fused_kernel_names.py` (9 cases): R4 9 failed, R5 9 passed.

Note on the commit message: the old head ce4e8d36a said "Nothing else
changes: the generated source ... the same", which was not literally true
(the kernel function names inside the source change with the library name).
Final integration (2026-11-21, logs `mlxfinal/`) reworded it, message only
(tree ee353072 unchanged), to: "Apart from the kernel names (the library
name and the kernel function names built from it), the generated code is
unchanged; the number of kernels and when they are built are the same; the
name is built once per traced graph." New head 0d6cb50ab; integration
vendor/0.32.4 d5cc882a2 (tree 7f35b83e, same as a745bbd80); SDK r4.
