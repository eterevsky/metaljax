# Branch `fix-0.32.5/gather-front-whole-row`

Head: cf7b8d0ca on v0.32.5 (cfc675e9).  Patch: `32-gather-front-whole-row.patch` (one commit; it applies
on v0.32.5 and reproduces the branch tree, dac9e371).  Integration: vendor/0.32.5 = 0866dfbd (tree eecf562f),
the previous integration 20a5624e + one `--no-ff` merge of this branch (32 merges).
Evidence files named below are under `~/.cache/metaljax-bench/logs/jax0121/gatherfront/`.

## What is wrong

`Gather::eval_gpu` (mlx/backend/metal/indexing.cpp, since #2552) dispatches the `gather_front` kernel when

    src.flags().row_contiguous && nidx == 1 && axes_[0] == 0 &&
    inputs[1].flags().row_contiguous && slice_size == src.strides()[0]

`gather_front` (mlx/backend/metal/kernels/indexing/gather_front.h) copies, for index `idx`, the `stride`
elements starting at `src + stride * idx`: row `idx` of the source.  That equals the gather only when the
slice is that row, i.e. `slice_sizes == {1, src.shape(1), ..., src.shape(ndim - 1)}`.  The condition checks
the slice's element count only, so any other slice with a row's element count also takes the kernel and
gets row `idx` back:

* `{4, 1}` of a `{4, 4}` source (a column window), `{2, 2}` of `{N, 4}`, `{2, 3}` / `{3, 2}` of `{N, 6}`;
* `{2, 1, 2}` / `{2, 2, 1}` of `{N, 2, 2}`, `{3, 1, 4}` of `{N, 3, 4}`.

All dtypes (the kernel is type-generic), single or batched indices, any index dtype.  A non-row-contiguous
source never takes the kernel.  The result is wrong silently (no error).

## Minimal reproducer (C++)

    auto x = reshape(arange(16), {4, 4});
    auto out = gather(x, array({0}, uint32), 0, {4, 1});
    // GPU: [[0], [1], [2], [3]]  (row 0);  CPU: [[0], [4], [8], [12]]  (column 0)

## Reachability

* The C++ `gather(a, indices, axes, slice_sizes)` with general slice sizes (and anything built on it: a
  C/Swift binding that exposes slice sizes, an imported graph holding such a Gather).
* Not from MLX's own Python API: every Gather it builds on axis 0 with one index array has whole-row
  slices (`take` sets slice size 1 on the axis and the full extent elsewhere; indexing (`mlx_gather_nd`)
  likewise; `Gather::vmap` inserts a full-size slice for the mapped source axis; the
  scatter vjps gather whole rows; `diagonal` and `einsum` index two or more axes; `take_along_axis` is
  `GatherAxis`).  Thirteen indexing / take / vmap / grad forms run on v0.32.5's GPU all matched numpy
  (`probes/mlx_python_forms.py`, `probes/mlx_python_forms-vanilla.out`).

## Fix

The shortcut also requires `slice_sizes[0] == 1` and `slice_sizes[i] == src.shape(i)` for every other axis
(the existing element-count and contiguity conditions stay).  Whole-row gathers keep `gather_front`.

## Test

tests/ops_tests.cpp, `TEST_CASE("test gather slices with a row's size")`: a `{4, 1}` and a `{2, 2}` window
of a `{4, 4}` source, a `{2, 1, 2}` window of an `{8, 2, 2}` source, and whole rows of the `{4, 4}`
source (the shortcut's case, unchanged).

## Neighbouring paths read

* Metal `Scatter::eval_gpu`: no shortcut; one general kernel over the update shape.  `GatherAxis`,
  `ScatterAxis`, `MaskedScatter`, `SliceUpdate`: no element-count test of this kind.
* CPU `gather` (mlx/backend/cpu/indexing.cpp): its contiguous-copy test walks the slice's non-unit dims
  against the source strides (since #3647, which fixed the same class of mistake there); correct for these
  slices (the test above passes on the CPU of v0.32.5).
* CUDA `Gather::eval_gpu`: no front shortcut (one general kernel).
* Compiled graphs: Gather is not fusable (`is_fusable` = unary / binary / ternary / broadcast), so
  compiled code reaches the same `eval_gpu`.

## Built and run (2026-12-11)

* Builds (offline, 0 warnings): branch alone on v0.32.5 (`build-gfb`, no Python), integration
  (`build-gf`, with Python bindings); `mlx.metallib` byte-identical to vendor/0.32.5's (host-side change).
* The C++ test: doctest is a FetchContent download (no network here), so MLX's `tests` binary was not
  built; the TEST_CASE body was extracted verbatim from tests/ops_tests.cpp and run under a minimal
  CHECK / CHECK_EQ stand-in (`cpptest/stub_main.cpp`, `cpptest/case.inc`), linked against each build:
  v0.32.5 GPU 3 of 8 checks fail (the three windows), CPU 0; the branch and the integration 0 of 8 on GPU
  and CPU (`cpptest/results.txt`).
* Kernel choice (`cpptest/kernel_probe.cpp`, a {50000, 1024} source, 4096 int32 indices): whole rows
  f32 / bf16 build `gather_front` on v0.32.5 and on the integration; a `{2, 512}` window builds
  `gather_front` on v0.32.5 and the general `gather` kernel on the integration
  (`cpptest/kernel_probe.txt`).
* MLX Python tests (test_ops, test_array, test_autograd, test_vmap, test_compile, test_export_import),
  `mlxpy/`: integration CPU 469 ok / 0 fail.  Integration GPU and v0.32.5 GPU: test_ops was killed by the
  harness's 16 GB memory guard at `test_sort_rows_past_2_31` on both arms; its remaining 38 tests (the
  `*past_2_3*` / `*large*` ones left out; test_take and test_take_along_axis among them) were rerun
  per test: integration 38/38 ok, v0.32.5 37/38 (test_view_misaligned_offset, a vendor/0.32.5 fork fix).
  Before the kill and in the other modules the GPU arms differ only by vendor/0.32.5's fork fixes
  (v0.32.5 also fails test_complex_power_zero_base, test_scans_nan, test_compile_kernels_differing_only_in_*;
  the `*past_2_3*` sort/compile tests fail or are killed on v0.32.5 only).  test_vmap_conv / _inverse / _svd
  fail on both GPU arms alike.  No test fails on the integration that passes on v0.32.5.
