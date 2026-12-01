# Benchmark stack versions — lock file

Every number the model benchmark suite publishes is a claim about *these*
versions. Regenerate this file whenever any venv is rebuilt; a results file
without a matching lock entry is not publishable.

Recorded **2026-08-02**. Machine: Apple **M5 Max**, 137.4 GB unified memory
(128 GiB), macOS **26.5.2** (build 25F84), Xcode 26.6.

## jax 0.12.1 move (2026-12-01) -- current

Host at the move: macOS **27.2.1** (build 26B131), Xcode **27.2** (27B52).

Every benchmark venv the gate runs is now on **jax/jaxlib 0.12.1**, with
metaljax installed editable from `/Users/oleg/metaljax` (the 0.12.1 loader).
`bench` and `gemma` moved in place (`uv pip install --no-deps jax==0.12.1
jaxlib==0.12.1`: jax 0.12.1's requirements -- ml_dtypes >= 0.5.0, numpy >=
2.2, opt_einsum, scipy >= 1.15 -- were already met, so nothing else moved);
maxtext got a new venv, `maxtext/venv0121`, built from
`constraints_maxtext.txt` (block 2 unchanged), so it differs from
`maxtext/venv012` in jax and jaxlib only. Freezes before and after:
`~/.cache/metaljax-bench/logs/jax0121/venv-move/` (`*.freeze.txt`,
`*.after.txt`).

`maxtext/venv0121` was built with `setup_maxtext.sh`'s commands, offline,
except its first one: the editable metaljax install was written by hand
(`logs/jax0121/bench-stack/mk_editable.py`: a `.pth` naming the checkout's
`src/`, and venv012's dist-info with the version, requirements and README of
the checkout's `pyproject.toml`), because `uv pip install -e` runs `hatch_build.py`, which
writes into the checkout's `src/metaljax/lib/` (and builds with bazel when no
dylib is there) while another job was rebuilding it. Its `uv pip freeze`
matches venv012's line for line apart from jax and jaxlib -- and, since the
qwix bump below, qwix.

| venv (under `~/.cache/metaljax-bench/`) | python | jax | changed in the move | other pins |
|---|---|---|---|---|
| `venvs/bench` | 3.13.5 | 0.12.1 | jax, jaxlib (from 0.12.0.1) | as in the jax 0.12 table below |
| `venvs/gemma` | 3.13.5 | 0.12.1 | jax, jaxlib (from 0.12.0.1) | as below; the kauldron hand patch is still in place |
| `maxtext/venv0121` | 3.13.5 | 0.12.1 | new venv: jax, jaxlib 0.12.1; qwix 0.1.8 -> 0.1.10 (below); every other package as `maxtext/venv012` | `constraints_maxtext.txt` |
| `maxtext/venv012` | 3.13.5 | **0.12.0.1** | unchanged: kept as the jax-0.12.0.1 comparison arm | flax 0.12.12, drjax 0.2.1 |
| `maxtext/venv` | 3.13.5 | **0.11.0** | unchanged: the jax-0.11 comparison arm | flax 0.12.8, drjax 0.2.0 |
| `venvs/gemma0120` | 3.13.5 | **0.12.0.1** | new: an APFS clone of `venvs/gemma` as it was before the move, with jax / jaxlib put back to 0.12.0.1 (freeze identical to the pre-move one); the jax-0.12.0.1 comparison arm | as `venvs/gemma`; run it with `PYTHONPATH=~/.cache/metaljax-bench/provenance/v0120/src` (the v0.12.0 loader, `git archive v0.12.0 src`) |

The editable installs in `bench` and `gemma` still carry the metadata of
the metaljax 0.12.0 install (`metaljax-0.12.0.dist-info`, requiring jax
< 0.12.1), so `uv pip check` reports metaljax's jax/jaxlib requirement as
unmet there; the code they import is the checkout's (the 0.12.1 loader).
Reinstalling the editable refreshes it, but runs `hatch_build.py` against
the checkout.

Checked after the move (plugin pinned to the jax-0.12.1 bundle
`frozen-j0121-int2-9707130c`; logs `~/.cache/metaljax-bench/logs/jax0121/bench-stack/validate/`):
each of the three venvs imports the loader from the checkout's `src/`, runs
`2 * jnp.array([1, 2, 3])` on the metal device and a jit(grad) that matches
CPU (1.6e-6). `bench`: the gemma4-e2b-bf16 metal cell gives the same 64
token ids and 103 output tokens as the 0.12.0 gate's record. `maxtext/venv0121`:
the qwen3-06b-maxtext metal decode gives the same 64-token text as the 0.12.0
gate. `gemma` (every battery row there is over 20 GiB, so none was run): the
tiny gemma-lib probe's bf16 logits on CPU are bit-identical to the jax-0.12.0.1
record; its f32 logits move by 8.8e-6 (scale 2).

The same probe on Metal, released 0.12.0 stack against this candidate
(`venvs/gemma0120` + the v0.12.0 loader + `frozen-0120rc2-07ccf7b6` against
`venvs/gemma` + `frozen-j0121-int2-9707130c`; `logs/jax0121/gemma-bf16-baseline/`):
the bf16 and the f32 logits are bit-identical between the two stacks, at 6
layers and at 2, and repeat runs are bit-identical. Against CPU, Metal's f32
logits agree to 1.2e-5 and its bf16 logits differ by up to 0.33 (mean 0.016,
median one bf16 ulp) on both stacks alike: the spread of a random-weights
model, which grows with depth (0.17 at 2 layers); CPU's own bf16 result is
0.39 from its f32 one.

### qwix 0.1.8 -> 0.1.10 in `maxtext/venv0121` (2026-12-01)

jax 0.12.1's `jnp.dot` passes `reduction_order=` to `lax.dot_general`;
qwix 0.1.8's `QtProvider.dot_general` rejects it, so `maxtext-qwix-int8`
(row 14) and `qwix-int8-qwen3-8b` (row 15) failed before reaching the plugin
(README_maxtext.md, blocker 9). qwix 0.1.10 accepts it. Its requirements
were already met (`uv pip install --dry-run` against the venv: only qwix
changes), so it was installed with `uv pip install --no-deps qwix==0.1.10`,
the one file fetched (`qwix-0.1.10-py3-none-any.whl`); `uv pip freeze`
before and after differs in that line only
(`logs/jax0121/venv-move/maxtext-venv0121.qwix-{before,after}.txt`).
qwix is now a block-1 pin of `constraints_maxtext.txt` and asserted by
`setup_maxtext.sh`. Only `maxtext/venv0121` carries qwix among the
benchmark venvs; `maxtext/venv012` keeps 0.1.8.

Row 14, `final_run.sh`'s maxtext cell (`MAXTEXT_PREFILL_LEN=64`,
`--decode-tokens 64`), INDICATIVE (machine lock held, no other heavy process
inside it, but another agent was running model rows between cells;
`logs/jax0121/pregate/qwix/`). The 0.12.0 gate's record (qwix 0.1.8):
Metal 25.61 ms/token decode, CPU 104.99, the same 64-token text on both.

| stack | qwix | platform | decode ms/token | prefill ms | text vs the 0.12.0 gate |
|---|---|---|---|---|---|
| jax 0.12.1, `frozen-0121rc1-f537ce54` | 0.1.10 | metal, 3 draws | 26.21 / 26.20 / 26.19 | 31.5-31.7 | identical |
| jax 0.12.1 | 0.1.10 | cpu, 2 draws | 137.4 / 138.0 | 175-177 | identical |
| jax 0.12.0.1, `frozen-0120rc2-07ccf7b6`, v0.12.0 loader (`venv012`) | 0.1.8 | metal, 2 draws | 26.24 / 26.24 | 31.5-31.6 | identical |
| same, APFS clone of `venv012` with only qwix changed | 0.1.10 | metal, 2 draws | 26.29 / 26.18 | 31.5-31.7 | identical |
| `venv012` | 0.1.8 | cpu | 106.8 | 148 | identical |
| clone of `venv012` | 0.1.10 | cpu | 110.5 | 153 | identical |

So qwix 0.1.10 changes neither text nor Metal decode time on the 0.12.0
stack, and the row's baseline (25.61, 10 % line 28.17) stays comparable;
today's machine reads ~26.2 for the released stack too. CPU decode is ~29 %
slower on jax 0.12.1 than on 0.12.0.1 with either qwix (jax/XLA:CPU, not
qwix, not the plugin). Peak footprint (`/usr/bin/time -l`): 16.6 GiB on the
jax 0.12.1 stack against 10.1 GiB on the 0.12.0 stack with either qwix,
so the growth follows the stack (jax 0.12.1 and/or the rc1 plugin), not
qwix; the plain `qwen3-06b-maxtext` row reads 17.8 GiB on 0.12.1 too.

## jax 0.12 move (2026-10-28)

Host at the move: macOS **26.6.2** (build 25G83), Xcode **27.2** (27B52; the
plugin is built with it from metaljax 0.12.0 on).

Every benchmark venv now runs **jax/jaxlib 0.12.0.1** with metaljax 0.12.0
installed editable from `/Users/oleg/metaljax`. Only jax/jaxlib moved in
`bench` and `gemma` (in place, `uv pip install jax==0.12.0.1
jaxlib==0.12.0.1`); maxtext got a new venv. Full `uv pip freeze` of each venv,
before and after, is under `~/.cache/metaljax-bench/logs/jax0120/`
(`venv-snapshots/`, `envs/freeze-*.txt`).

| venv (under `~/.cache/metaljax-bench/`) | python | jax | changed in the move | other pins |
|---|---|---|---|---|
| `venvs/bench` | 3.13.5 | 0.12.0.1 | jax, jaxlib (from 0.11.2) | keras 3.15.1, keras-hub 0.30.0, mlx 0.32.0, mlx-lm 0.31.3, transformers 5.14.1, ml_dtypes 0.5.4, numpy 2.5.1 |
| `venvs/gemma` | 3.13.5 | 0.12.0.1 | jax, jaxlib (from 0.11.2) | gemma 4.0.1, flax 0.12.8, kauldron 1.4.2 (**hand-patched**, below), orbax-checkpoint 0.12.1, grain 0.2.18, ml_dtypes 0.5.4 |
| `maxtext/venv012` | 3.13.5 | 0.12.0.1 | new venv: jax, jaxlib, flax 0.12.8 -> 0.12.12, drjax 0.2.0 -> 0.2.1 | everything else as `maxtext/venv`, pinned by `constraints_maxtext.txt` (tokamax 0.0.12, qwix 0.1.8, orbax-checkpoint 0.12.1, grain 0.2.18, transformers 5.14.1, mlx 0.32.0) |
| `maxtext/venv` | 3.13.5 | **0.11.0** | unchanged: kept as the jax-0.11 comparison arm | flax 0.12.8, drjax 0.2.0 |
| `venvs/jax0112` | -- | **0.11.2** | unchanged: jax-0.11.2 arm for plugin A/B | -- |

**MaxText source**: `maxtext/repo` is the main-branch tarball fetched
2026-08-02 (maxtext 0.2.3, no git metadata). All 1310 files carry mtime
2026-08-02T02:53:44Z, the committer date of
`9f9ac051647f0f03eb93b64329802e5ecc1d3e37` (merge of #4626), which
`setup_maxtext.sh` now fetches by default. Content fingerprint (sha256 of the
sorted per-file sha256 list, `__pycache__` excluded):
`51ca55064cf94608ffa4b7c90893c1cf265e2b35ad13ddd0f30ef7d03ee6bc51`.

**Hand patch in `venvs/gemma` -- a rebuild loses it.** kauldron 1.4.2 (and
1.4.4, the latest) has `float128 = NpDType(np.float128)` at
`kauldron/ktyping/dtypes.py:136`, which raises `AttributeError: module 'numpy'
has no attribute 'float128'` on macOS/arm64 the moment `gemma.gm.nn.gemma4`
is imported. The venv carries this edit (the only file in any bench venv
whose hash differs from its wheel RECORD, checked 2026-10-28):

```python
float128 = NpDType(np.float128) if hasattr(np, 'float128') else None
```

Upgrade the gemma venv in place, or re-apply the line after any rebuild.

Checked after the move: plugin loads from the editable install and passes a
metal smoke in `bench`, `gemma` and `maxtext/venv012`; scout E's CPU probes
reproduce bit for bit (keras tiny probe 28/28 outputs identical to scout E's
jax-0.12 run; gemma-lib tiny logits identical to jax 0.11.2; qwen3-06b-keras
and gemma4-e2b-bf16 CPU token ids identical to scout E's jax-0.12 records;
maxtext decode/qwix-int8/train/tiny-DeepSeek CPU outputs identical to scout
E's). Logs: `~/.cache/metaljax-bench/logs/jax0120/envs/`.

The sections below are the original 2026-08-02 record, kept as history.

## Host / OS

| item | value |
| --- | --- |
| chip | Apple M5 Max |
| unified memory | 137.4 GB (128 GiB) |
| macOS | 26.5.2 (25F84) |
| metaljax git | `0c5b144` (2026-08-02) |

## `bench-venv` — metaljax / cpu / mlx legs (Python 3.14.4)

The suite venv did not exist yet when this file was written; the versions
below are what the repo currently pins and what PyPI served on 2026-08-02.
**Replace the "resolved" column with `uv pip freeze` output the moment
`bench-venv` is built** — an unconfirmed row must not back a published
number.

| package | pinned / resolved | source of truth |
| --- | --- | --- |
| python | 3.14.4 | existing `.venv` (texmo needs PEP-649) |
| jax | 0.11.0 | installed in `.venv`; metaljax pins `>=0.11,<0.12` |
| jaxlib | 0.11.0 | installed in `.venv` |
| mlx | 0.32.0 | installed in `.venv` (PyPI latest, 2026-07-07) |
| metaljax | 0.11.0 dist / 0.11.1 in `pyproject.toml` | editable install from `/Users/oleg/metaljax/src`; the installed dist metadata is stale — reinstall before the campaign so the recorded version is real |
| numpy | 2.5.1 | installed in `.venv` |
| mlx-lm | **0.31.3** *(unconfirmed — not installed anywhere yet)* | PyPI latest, 2026-04-22 |
| keras | **3.15.1** *(unconfirmed)* | PyPI latest, 2026-07-29 |
| keras-hub | **0.30.0** *(unconfirmed)* | PyPI latest, 2026-07-24 |
| gemma (DeepMind lib) | **4.0.1** *(unconfirmed)* | PyPI latest, 2026-05-20 |

Regenerate with:

```sh
bench-venv/bin/python -c "import importlib.metadata as m; \
  [print(p, m.version(p)) for p in \
   ('jax','jaxlib','mlx','mlx-lm','metaljax','keras','keras-hub','numpy','gemma')]"
```

## `torch-venv` — torch-MPS leg (Python 3.13.5) — CONFIRMED

Built and validated 2026-08-02 (`uv venv torch-venv --python 3.13`; see
`requirements-torch-mps.txt`). `torch.backends.mps.is_available()` → `True`.

| package | version |
| --- | --- |
| python | 3.13.5 (uv cpython-3.13.5-macos-aarch64-none) |
| torch | **2.13.0** (build `cf30153c4c13`, PyPI 2026-07-08) |
| transformers | **5.14.1** |
| accelerate | **1.14.0** |
| safetensors | **0.8.0** |
| huggingface-hub | **1.26.0** |
| tokenizers | 0.22.2 |
| numpy | 2.5.1 |
| hf-xet | 1.5.2 |
| jinja2 | 3.1.6 |

Full freeze: `uv pip freeze --python torch-venv/bin/python`.

Notes that matter for reproduction:

- Plain PyPI `torch` on macOS/arm64 carries MPS. No extra index.
- `PYTORCH_ENABLE_MPS_FALLBACK` must be **unset**; `adapter_torch_mps.py`
  raises at import if it is set. See `README_comparisons.md`.
- transformers 5.x renamed `torch_dtype` → `dtype` in `from_pretrained`.
- torch never shares a process with jax/mlx.

## Checkpoints

Shared HF cache: `~/.cache/huggingface` (366 GB as of 2026-08-02).
Benchmarks run with `HF_HUB_OFFLINE=1` where possible so a silent
re-resolution cannot swap a revision mid-campaign.

Revisions pinned for the quantized comparison rows are tabulated in
`README_comparisons.md`. Downloaded on 2026-08-02:

| repo | revision | on-disk |
| --- | --- | --- |
| `mlx-community/Qwen3-8B-4bit` | `545dc4251c05440727734bcd94334791f6ab0192` | 4.3 GB |
| `mlx-community/Meta-Llama-3.1-8B-Instruct-4bit` | `241a666dad6cb93c8ff213d39a7f34a36bf26db4` | 4.2 GB |

## Chat templates

**mlx-community mirrors snapshot the upstream chat template at conversion
time and never re-sync it.** All `mlx-community` gemma-4 repos (bf16 *and*
4-bit) ship template sha256 `36e3a42e5cf14cd0` (17466 B) where
`google/gemma-4-*-it` now ships `ae53464bf3be2580` (18681 B) — Google's
carries the header *"Published: 2026-07-09 … Fixed tool-calling loops, turn
closures, and thinking content-ordering"*. `mlx-community/Qwen3-8B-4bit`
is likewise behind `Qwen/Qwen3-8B` (`87a2728cb8dc9fe4` vs
`a55ee1b1660128b7`). Llama-3.1-8B and Qwen3.6-35B-A3B mirrors match
upstream exactly.

Measured consequence for the current suite: **none**. For a single user
message with no system prompt, no tools and thinking off, upstream and
mirror templates render byte-identical text and identical ids (gemma-4-12B
63 tok, gemma-4-E2B 59 tok, Qwen3-8B 59 tok — all `same_text=true,
same_ids=true`). Every diff sits in a branch this prompt never enters.

That is a property of the prompt, so it is pinned rather than trusted. The
mechanism (proposed for `run_bench.py`; `adapter_torch_mps.py` already
implements the rendering half as `render_prompt(...)` +
`METALJAX_BENCH_CHAT_TEMPLATE`):

1. each manifest row names a `template_source` (the upstream `google/…`,
   `Qwen/…` repo);
2. the runner renders the prompt **once** with that template and the
   benchmarked repo's vocabulary, then passes **token ids** — never text —
   to every adapter (mlx-lm, transformers and the JAX/Keras paths all accept
   ids);
3. the template's sha256 goes into every result line, so a mirror that
   re-syncs mid-campaign shows up as a hash change rather than as an
   unexplained shift in prompt length.

Passing ids beats pinning `--chat-template` per stack: it takes the template
out of the runtime entirely, so no stack can disagree about
`add_generation_prompt`, BOS, or trailing whitespace. (`mlx_lm.generate`
suppresses a duplicate BOS only by the heuristic `not
prompt.startswith(tokenizer.bos_token)`; a template emitting BOS at any
other offset still double-counts a prompt token.)

Separately — and more urgently — the current `run_bench.py` legs disagree
about templating at all: `run_gemma_lib` templates via `sampler.chat`,
while `run_mlx` and `run_keras_lm` pass the raw manifest prompt. See
`README_comparisons.md`.
