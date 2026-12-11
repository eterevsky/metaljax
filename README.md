# metaljax: a Metal backend for JAX

metaljax runs ordinary JAX code on the GPU of an Apple-silicon Mac. It
is a plugin: once it is installed, JAX sees a `METAL` device, and `jit`,
`grad`, `vmap`, `lax.scan`, `jax.random` and optax training loops run
there without code changes. It is for people who use JAX on a Mac and
want the GPU instead of the CPU, whether to train small and mid-sized
models or to run language models locally.

**Status:** beta. Current release: **0.12.0**, for jax 0.12.0.x (tested
with jax 0.12.0.1). Needs an Apple-silicon Mac, macOS 26.5 or newer and
Python 3.12 or newer.

## Install

```bash
pip install metaljax
```

pip also installs the matching jax and jaxlib. Nothing else is needed:
the wheel carries its own copy of [MLX](https://github.com/ml-explore/mlx),
Apple's Metal array library, and does not conflict with a separately
installed `mlx`. To stay on jax 0.11, install `metaljax==0.11.9`.

## First example

Select the backend with `JAX_PLATFORMS`:

```console
$ JAX_PLATFORMS=metal python -c \
    "import jax.numpy as jnp; a = jnp.array([1, 2, 3]); print(2 * a, (2*a).device)"
[2 4 6] MetalDevice(id=0)
```

The CPU stays the default backend when `JAX_PLATFORMS` is unset, so
installing metaljax does not change existing programs. Use
`JAX_PLATFORMS=metal,cpu` if your code uses host callbacks
(`jax.debug.print`, `pure_callback`, `io_callback`): they need the CPU
device listed, as on any accelerator.

## What works

- Most of JAX: 99.58 % of the jax 0.12.0.1 test suite passes on the Metal
  device (29,582 passed, 126 failed; every failure is examined and listed).
- Data types: float32, bfloat16, float16, integers, bool, complex64;
  int4/uint4 and the float8 types are emulated.
- Sorting, convolutions, gather/scatter, pooling, FFT, random numbers
  (bit-exact against the CPU backend), single-device `pmap`/`shard_map`.
- Linear algebra (QR, eigh, SVD, LU, Cholesky and others) runs on the CPU
  through LAPACK; with unified memory the data needs no copy.
- Code that the plugin cannot run fails at compile time with the operation
  named. Nothing falls back to the CPU silently.

## Gaps against upstream JAX

- **No float64 or complex128.** Metal GPUs have no 64-bit floats. A
  program that uses them raises at compile time instead of silently
  running in float32. Keep `jax_enable_x64` off.
- **One device.** There is no multi-GPU sharding (single-device `pmap`
  and `shard_map` work).
- **No persistent compilation cache for Metal programs.**
  `jax_compilation_cache_dir` does not store them.
  `jax.experimental.serialize_executable` works, but loading compiles the
  program again, and programs with host callbacks cannot be serialized.
- **No Pallas.** Pallas kernels have no Metal lowering.
- **Floating-point corners.** Subnormal floats flush to zero, a NaN
  produced by arithmetic loses its sign and payload, and `x.at[i].set(v)`
  with duplicate indices may keep a different update than the CPU does
  (JAX leaves that order unspecified).
- **Memory limits.** To keep macOS from freezing when memory runs out,
  the plugin may refuse a program or transfer with `RESOURCE_EXHAUSTED`,
  sometimes when it would still have fit. The limits can be raised (see
  Settings).
- **`jax.block_until_ready` does not wait** on this backend. To time code,
  convert the result with `np.asarray`.

Full lists: [coverage and known gaps](https://github.com/eterevsky/metaljax/blob/main/docs/coverage.md)
and [known limitations](https://github.com/eterevsky/metaljax/blob/main/docs/limitations.md).

## Performance

Twenty real models (language-model decoding, a vision encoder,
diffusion, LoRA and full training) are measured on every release. A few
results for 0.12.0 on an M5 Max (lower is better):

| workload | metaljax | comparison |
|---|---:|---:|
| Qwen3-0.6B MaxText training step | 369.5 ms | 818 ms (PyTorch MPS) |
| LoRA training step, gemma4-E2B | 116.5 ms | 135.6 ms (PyTorch MPS) |
| SD 3.5 Large, 1024², per diffusion step | 2089 ms | 3078 ms (PyTorch MPS) |
| Llama-3.1-8B bf16 decode, per token | 34.5 ms | 29.2 ms (llama.cpp) |
| gemma4-12B bf16 decode, per token | 57.9 ms | 44.2 ms (llama.cpp) |

Training and diffusion are faster than PyTorch's MPS backend. Decoding is
1.1–1.9× slower than the dedicated Metal inference tools (mlx-lm,
llama.cpp); prefill and model loading trail by more. On the models that
JAX's own CPU backend can also run, the GPU is several times faster (the
MaxText training step: 369.5 ms against 2001 ms). All tables:
[benchmarks](https://github.com/eterevsky/metaljax/blob/main/docs/benchmarks.md).

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `JAX_PLATFORMS` | *(unset)* | `metal` or `metal,cpu` selects the backend; unset keeps the CPU as default. |
| `METALJAX_MATMUL_PRECISION` | `high` | `high`: float32 matrix products are exact; bf16, f16 and quantized ones use the GPU's neural accelerators. `highest`: no neural accelerators for any type. `default`: float32 on them too (faster, about 8e-4 error against float64). |
| `METALJAX_MEM_BUDGET_MB` | ¾ of RAM | How much memory this process may use before work is refused. |
| `METALJAX_MEM_SYS_MB` | ¾ of RAM | How much memory the whole machine may have in use before work is refused. |
| `METALJAX_MEM_GOVERNOR` | `1` | `0` turns the memory protection off. |

All variables: [environment variables](https://github.com/eterevsky/metaljax/blob/main/docs/configuration.md).

## Release highlights

- 0.12.0 is the first release for jax 0.12; it no longer supports jax 0.11.
- 0.12.0 fixes an MLX bug that could make two different fused kernels
  share a name and return wrong values.

Everything else: [changelog](https://github.com/eterevsky/metaljax/blob/main/CHANGELOG.md).

## Learn more

- [How it works](https://github.com/eterevsky/metaljax/blob/main/docs/how-it-works.md):
  how JAX programs reach the GPU.
- [Developing metaljax](https://github.com/eterevsky/metaljax/blob/main/docs/developing.md):
  building from source, running the tests, using a local checkout from
  another project.
- [Model results](https://github.com/eterevsky/metaljax/blob/main/STATUS.md)
  and [results per release](https://github.com/eterevsky/metaljax/blob/main/PROGRESS.md).

If a Metal backend ever lands upstream in the JAX ecosystem, this package
will be deprecated in its favor.

## License

Apache-2.0. An experimental personal project, built on the public JAX
and OpenXLA interfaces and on Apple's MLX.
