# MLX bug #8: fused kernels sharing one name (2026-11)

Open since 2026-08-05 (`parity-whitelist-report.md`, class Q); root cause
found and fixed 2026-11-12. Logs: `~/.cache/metaljax-bench/logs/jax0120/fuse8/`
(investigation and independent check: `README.txt` there; the fix:
`fix/`).

## Symptom

After one specific earlier program in the same process, a plain f32
scatter-add dropped most of its updates. Upstream
`sparse_bcoo_bcsr_test.py::BCOOTest::test_bcoo_spdot_general0` and `6`
failed with wrong values after `test_bcoo_concatenate5`, and passed alone.
`METALJAX_VERIFY_COMPILE` named one executable, a one-op `jit_scatter-add`
on a 22x5 operand: the compiled answer kept the updates in rows 0-2 and
zeroed everything after; the op-by-op walk was right. `no_fuse`,
`no_simplify`, `MLX_DISABLE_COMPILE=1` and `METALJAX_COMPILE=0` all cured it;
command-buffer budgets and the buffer cache did not. Bit-identical on the
v0.32.0 and v0.32.4 forks.

## Root cause (MLX, `mlx/compile.cpp`, `Compiled::Compiled`)

MLX names a fused (Compiled) kernel after its tape, the constant/scalar/
vector pattern of its inputs and their dtypes, plus `std::hash` of its
inlined constants' text, and caches the kernel library BY THAT NAME:
`metal::Device::get_library` keeps one per name for the life of the process
and never rebuilds on a hit (the CPU backend also keeps
`$TMPDIR/mlx/<version>/cpu/lib<name>.so` on disk, the CUDA backend PTX).
Two parts of the name were ambiguous:

1. **Constants**: printed back to back with no separator and no dtype, so
   (2, 14) and (21, 4) both hashed "214".
2. **Wiring**: each node's inputs listed by name (A..Z, AA, AB, ...) back to
   back, so with more than 26 named arrays `Add(A, AB)` and `Add(AA, B)`
   both read "AddAAB".

Through the plugin, the colliding kernel was the scatter's out-of-bounds
drop mask. `ops_index.cc` (`read_index_plan`) builds XLA's drop predicate
`(i0 < 0) | (i0 > top0) | (i1 < 0) | (i1 > top1)` with `top = dim - 1`;
under `mx::compile`, simplify merges the two zeros and fusion makes one
kernel with constants (0, top0, top1). `bcoo_concatenate`'s todense
scatter-add (operand 3x15) gives "0214"; the victim's 22x5 gives "0214"
too. The victim therefore ran the 3x15 mask, which calls every row > 2 out
of bounds, and the "neutral" drop strategy replaced those updates by 0.

## Why it was position dependent

The library cache is process-wide and the first kernel built under a name
wins. The victim alone builds its own (right) library; only a process that
ran a colliding program FIRST serves it the wrong one. Every earlier
observation follows: `no_fuse`/`MLX_DISABLE_COMPILE`/`METALJAX_COMPILE=0`
build no Compiled kernel; `no_simplify` keeps both zeros, so the texts
become "02014" vs "02104"; command-buffer budgets and `set_cache_limit` do
not touch the library cache; the shapes that were clean (11x10 "0109",
23x5 "0224", 8x8 "077") spell different digits.

## Fix

MLX fork branch 31 `fix-0.32.4/compiled-constant-names` (ce4e8d36a, one
commit cut from v0.32.4; `notes/patches/31-compiled-constant-names*`): the
readable part of the name is unchanged and the hash now covers a
description with explicit separators -- every tape node's name, dtype,
output flag, primitive and inputs, every input's kind and dtype, and each
constant's dtype and the literal written into the source. Equal names then
mean equal kernel sources (up to a 64-bit hash collision). No generated code
changes; the name is built once per traced graph. Upstream main
(fc344c986, 2026-11-06) has the same code; the PR is Oleg's to send.

No plugin change was needed: the plugin uses `mx::compile` as intended. The
vendored integration is vendor/0.32.4 a745bbd80 (SDK `mlx-rebase-sdk-r3`,
plugin arm R5).

## Tests

* MLX: `test_compile.py::test_compile_kernels_differing_only_in_constants`
  and `..._differing_only_in_wiring` -- FAIL on vanilla v0.32.4 on the GPU and
  the CPU device, pass on the branch built alone.
* Plugin: `tests/test_fused_kernel_names.py` -- scatter-add and scatter-max
  after a scatter whose bounds spell the same digits (both orders, a
  three-component case) and the wiring collision through jax. Each case
  checks the trigger AND the victim against CPU. On R4 all 9 fail; on R5 all
  pass. Plain jnp elementwise programs with colliding constants ((x + 2) * 14
  then (x + 21) * 4 and five more patterns) did not collide through the
  plugin even on R4, so they are not in the file.

## Reach

Any two fused elementwise kernels in one process with the same ops, dtypes
and input pattern whose constants concatenate to the same text, or whose
input lists split alike. Not specific to scatter or to integers (float
constants like 3/10.5 vs 31/0.5 collide). Through the plugin, every scatter
that uses the neutral drop mask over two or more index components was
exposed (add and max measured, in both orders and with three index
components); scatter SET (dummy-pad
strategy), dynamic_slice clamps, negative-index wrap and gather were clean in
the shapes probed (their kernels carry a single bound). The sibling caches
were checked: custom Metal kernels (msl_scan's) hash their full source into
the library name; gather/scatter/slice-update names are separated
`fmt::format` fields; hadamard's n*m determines (n, m); `jit_kernels.cpp` is
not compiled in our builds (`MLX_METAL_JIT=OFF`).
