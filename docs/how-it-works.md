# How it works

From JAX's point of view it is a regular PJRT backend: `jax.devices()`
reports a `METAL` device, and `jit`, `grad`, `vmap`, `lax.scan`,
`jax.random` (threefry), optax training loops, etc. all work. Under the
hood a native plugin lowers the compiled StableHLO programs onto
[MLX](https://github.com/ml-explore/mlx) arrays, which execute on the GPU
via Metal. The wheel carries its own patched MLX runtime, so nothing else
needs installing.

```
jax.jit(f)(x)
  │  StableHLO (serialized portable artifact)
  ▼
libmetal_pjrt_native.dylib    ── the plugin: an xla::PjRtClient, with
  │  plugin-native/metal/        XLA's pjrt_c_api_wrapper_impl making the
  │                              PJRT C API around it. No Python, no GIL.
  │  compile: parse + lower StableHLO to a tape, decide what to fuse
  │  execute: replay the tape on device buffers
  ▼
plugin-native/runtime/        ── the executor: op emitters, MSL kernel
  │                              codegen, control flow, host LAPACK
  ▼
libmlx_metaljax.dylib         ── our vendored, privately install-named
                                 MLX: lazy Metal arrays, unified memory
```

- The plugin is self-contained: LLVM/MLIR/StableHLO/absl are linked in and
  private, and exactly three symbols are exported (`GetPjrtApi`, a
  callback bridge and a garbage-collector hook), so it coexists with
  TensorFlow-class carriers in one process.
- Registration happens through the `jax_plugins` namespace package
  (`src/jax_plugins/metal/`), at **priority −1**: CPU stays the default
  backend unless you opt in via `JAX_PLATFORMS`. That module also bridges
  jax's host callbacks (`jax.debug.print`, `pure_callback`, `io_callback`):
  it emits them through jax's own lowering rules, the executables own the
  callables (as on CPU), and the plugin calls back through one C function
  pointer.
- Python appears nowhere on the execute path.
- Before the first program runs, the plugin lowers what it can into fused
  forms: quantized matmuls, mixture-of-expert dispatches, softmax
  attention, norms, rope, sibling projection and per-layer stack packs,
  and — for recurrent scan bodies — generated Metal kernels. Each
  recognizer has an off switch (see [environment variables](configuration.md)), and each is
  checked against the literal graph by the differential suites.
