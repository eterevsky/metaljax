# Developing metaljax

## Requirements

- Apple-silicon Mac (developed on an M5 Max with 128 GiB, macOS 27.2.1,
  Xcode 27.2, where the 0.12.0 release gate ran; macOS 26.6.2 ran the
  alpha and the development builds of 0.12.0 but not its release gate,
  and a Mac mini M4 on macOS 26.6.2 ran this repository's tests from the
  wheel — any arm64 Mac on macOS 26.5 or newer with a recent Xcode should
  work).
- [uv](https://docs.astral.sh/uv/) (only for creating the venv).
- Python **3.12+** (the development venv below uses 3.14) and the
  jax/jaxlib release the checkout is pinned to (on `main` today: 0.12.1,
  the pin of the next release; the plugin is built against that jax's XLA
  commit).

## Developing from source

```bash
git clone https://github.com/eterevsky/metaljax && cd metaljax
uv venv --python 3.14 .venv
uv pip install -p .venv/bin/python jax numpy pytest
uv pip install -p .venv/bin/python -e .
./scripts/vendor_mlx.sh                        # build + stage the MLX runtime
cd plugin-native && bazel build //metal:libmetal_pjrt_native.dylib && cd ..
cp plugin-native/bazel-bin/metal/libmetal_pjrt_native.dylib src/metaljax/lib/
```

(The first bazel build is ~7 minutes; after that it is seconds. An
editable install loads the dylib out of `src/metaljax/lib/`, and
`METALJAX_PLUGIN_PATH` overrides it with any build you want to measure.)

Keep the plugin and the loader (`src/jax_plugins/metal/`) of one version
together when `jax_compilation_cache_dir` is set. A plugin from 0.12.1 on
serializes executables, and only the 0.12.1+ loader keeps Metal programs
out of jax's persistent cache. A serializing plugin under an older loader
lets jax store Metal programs once CPU compiled first, and each cache "hit"
compiles the program again.

Verify:

```bash
JAX_PLATFORMS=metal .venv/bin/python -c "import jax; print(jax.devices())"
```

should print `[MetalDevice(id=0)]`.

CPU remains the default backend when `JAX_PLATFORMS` is unset, so
installing metaljax does not change existing workflows. metaljax ships as
a wheel only: the plugin is built against a pinned XLA workspace with
bazel, which is not something an sdist can compile at install time.

## Running the tests

The pytest suite runs everything through the real plugin — `jax.jit` on
the Metal device, or `compile_and_load` for hand-written StableHLO — and
compares against the JAX CPU backend:

```bash
.venv/bin/python -m pytest tests/ -q
```

Current suite: about 6,000 tests (6,070 at 0.12.0: 5,930 passed and 140
expected failures; the counts per release and alpha are in
[`PROGRESS.md`](../PROGRESS.md)) across
elementwise/transcendental ops,
shapes and broadcasting, `dot_general`/einsum, reductions and cumulative
ops, control flow (`while`/`cond`/`scan`), gather/scatter, sorting,
convolutions, linalg, complex, RNG, sub-byte and bf16/f16 dtypes, the
quantized-matmul / MoE / attention recognizers, the generated scan
kernels, donation, buffer pointers, concurrency and the Metal
command-buffer canaries.

The plugin has its own differential suites, which compare it against
jax-CPU expression by expression and on whole models:

```bash
.venv/bin/python plugin-native/execute_test.py     # vs jax-CPU
.venv/bin/python plugin-native/ingest_test.py      # host->device transfer path
.venv/bin/python plugin-native/texmo_gate.py       # whole-model training
cd plugin-native && bazel test //...               # C++ unit tests
```

End-to-end smoke test (device buffers, compile, execute, PJRT events):

```bash
JAX_PLATFORMS=metal .venv/bin/python -c "
import jax, jax.numpy as jnp
g = jax.jit(jax.grad(lambda x: jnp.sum(jnp.tanh(x) ** 2)))(jnp.arange(4.0))
print(g, g.device)"
```

## Using metaljax from another project

Add `metaljax` to your dependencies (it declares `jax` itself; the bound
below keeps you on the jax 0.12.0 line, and admits metaljax's own
releases on it, 0.12.0.1 and later; use the bounds of the release you
install):

```toml
[project]
dependencies = ["metaljax>=0.12.0,<0.12.1"]
```

and set `JAX_PLATFORMS=metal,cpu` (or
`jax.config.update("jax_platforms", "metal,cpu")` before first use):
metal is the default device, and host callbacks have the CPU device jax
places their arguments on. `JAX_PLATFORMS=metal` alone works for
everything else, but there host callbacks (`jax.debug.print`,
`jax.debug.callback`, `pure_callback`, `io_callback`) raise jax's own
"failed to find a local CPU device" error, as they do on any accelerator
listed without cpu. (checkify's runtime errors place nothing on a device,
so they work either way.)

To develop against a local checkout instead, use a path source:

```toml
[tool.uv.sources]
metaljax = { path = "../metaljax", editable = true }
```

(with an editable install, build the plugin once in the checkout — see
*Developing from source* above).

## Repository layout

```
CLAUDE.md                  project decisions/status (kept current)
models.md                  the 21-row model ledger (per-release columns)
STATUS.md                  current model cells + cross-framework comparators
PROGRESS.md                test counts + performance per release and alpha
pyproject.toml             python package + jax_plugins entry point
plugin-native/             THE ENGINE (bazel workspace)
  metal/                   the PJRT plugin: xla::PjRtClient, StableHLO
                           ingest, lowering, the recognizers and packs
  runtime/                 the executor: op emitters, MSL kernel codegen,
                           control flow, host LAPACK, memory governor
  third_party/mlx/         our vendored MLX, linked privately
  execute_test.py          differential suite vs jax-CPU
  texmo_gate.py            whole-model training gate vs jax-CPU
src/jax_plugins/metal/     backend registration (priority -1) + the
                           host-callback registry the plugin calls into
src/metaljax/              __version__, and lib/ where the plugin dylib
                           and the vendored MLX runtime land
tests/                     pytest suite (Metal vs CPU, through PJRT)
notes/                     investigation notes, env-flags, gate records
scripts/                   benchmark, gate & release drivers
  model_bench/             the 21-row model battery + its manifest
  vendor_mlx.sh            build + stage the vendored MLX runtime
  build_native_wheel.sh    build + verify the release wheel
```
