# Persistent compilation cache on Metal: the plan

2026-11-30. Written from the six notes in this directory (readers: `jax-side.md`, `pjrt-side.md`,
`plugin-cost.md`; designs: `design-minimal.md`, `design-tape.md`, `design-full.md`). I re-read the
claims that decide the recommendation and the places where the notes disagree; those checks are
cited as file:line and marked **[checked]**. Nothing was built, run or measured for this plan.
Paths are relative to `/Users/oleg/metaljax` unless absolute. `J` = `jax-v0.12.1/`.

---

## 1. Recommendation

**Build first: a correctness cache, not a speed cache.** Each executable already keeps its
StableHLO module as MLIR bytecode (`plugin-native/metal/metal_client.cc:1274-1282` [checked]).
- **Serialize** that module and the compile options behind a checked header: magic, format,
  build identity, lengths and a CRC.
- **Load** by parsing the module and running the plugin's own compile on it again.
- **Admit `metal` to jax's cache** with a guarded loader patch.
- **Put the build identity in jax's key** (through `platform_version`) **and in the blob**.

This makes `jax_compilation_cache_dir` and `jax.experimental.serialize_executable` work on Metal.
It also turns 5 new jax 0.12.1 failures green, plus about 28 of the 33 cache tests that are hidden
today. **It saves no compile time, and it must say so.**

**Then measure before building anything that claims to save time.** In every record the cold
first call is spent in Metal compiling kernel sources at the first execute: 1.7-6.3 s per process.
No jax cache entry reaches that work. The plugin's whole compile is 0.22-0.37 s per process. If
any later stage saves time, it is:
- most likely, a **kernel store below jax**: an MLX fork change for parallel library builds, plus
  a prebuild that is verified against the source;
- possibly, **Metal 4 archives**, if a small probe shows they skip the shader front end.

It is not a serialized tape.

**Do not build:**
- the tape codec;
- a FoldConstants memo;
- caching of qmm/MoE weight packs;
- MLX `export_function` of compiled graphs;
- the offline `metal` toolchain.

Each is either capped by the records at a few hundred milliseconds or not cacheable by program
(section 3, "Not built").

**0.12.1 or later.** My answer:
- Build Stages 1-2 now, beside the port. Ship them in **0.12.1 only if they are reviewed and
  green on a frozen bundle before the 0.12.1 gate freezes**; otherwise ship them in **0.12.1.1**.
  Never hold the release for them: they save no time, and the 5 aot failures can be whitelisted
  with a reason.
- Ship Stage 0 (one honest warning) in 0.12.1 either way.
- **The fact that would change this:** whether Stages 1-2 are green before the freeze. The only
  change Stage 1 makes to the shared compile path is moving code out of `CompileAndLoad`. The
  port is editing the same two files (`addressable_device_logical_ids` now returns `StatusOr`,
  `pjrt-side.md` section 1), so Stage 1 should be merged after the port's edits there.
- For the later stages, the deciding facts are two unmeasured numbers: how much faster Metal
  compiles sources in parallel (E2), and how often real first calls meet a cold OS shader cache
  (E3).

---

## 2. The feature, and what is missing today

jax's persistent compilation cache writes each compiled executable to a directory and reloads it
in later processes. It writes `zstd(4-byte compile seconds ‖ executable.serialize())`
(`jax-side.md` section 5). On Metal two things block it:

1. **jax admits a hard-coded platform list.**
   - The list is `["tpu", "gpu", "cpu", "neuron"]` (`J/jax/_src/compilation_cache.py:89`
     [checked]).
   - The decision is made once per process, for every backend (`:57-59, :77-99` [checked]). So
     with `JAX_PLATFORMS=metal` the cache is silently off, CPU included.
   - jax's own TODO admits the silence: "add warning when initializing cache on unsupported
     default platform" (`:87-88`).
   - The test class has a second list of its own (`J/tests/compilation_cache_test.py:145-150`
     [checked]).
2. **The plugin implements no serialization.**
   - `MetalExecutable` has no `SerializeExecutable` and `MetalClient` has no
     `LoadSerializedExecutable` (`metal_client.h:192-194`; `pjrt-side.md` section 5). The error
     text is XLA's default, "SerializeExecutable is not implemented." (`pjrt_executable.h:467`).
   - When CPU compiles first, a Metal compile of 1 s or more therefore reaches `serialize()`, and
     jax prints a warning. Under `jax_raise_persistent_cache_errors` the user's call fails
     instead (`jax-side.md` section 10). Faster compiles skip the write silently.
   - So "prints nothing" (`notes/gap-vs-jax-0.12.0.1-2026-11-11.md:150`) holds only for
     metal-first processes and fast compiles.

**What it costs in tests:**
- **5 new failures on jax 0.12.1:** `tests/aot_test.py` `test_deserialize_version_1_legacy` and
  `test_serialize_with_constants` ×4 (`J/tests/aot_test.py:371, 399` [checked]). They were
  recorded as "5 SerializeExecutable (new aot tests)" in the first 0.12.1 run of the 0.12.0
  binary (`PROGRESS.md:67` [checked]).
- **`CompilationCacheTest` cannot run:** 31 functions, 33 ids (`jax-side.md` section 8).
  - **The "32 skipped" of the gap note (`:77`) and the audit (conclusion 5) are 32 of these same
    33 ids** [checked: `~/.cache/metaljax-bench/logs/jax0120/release/post0120/audit/skipped-tests.tsv`].
    One row there gives 32 skipped on Metal only. The other gives 1, `test_jit_sharded`, which
    skips on CPU too: "Test requires N global devices".
    **The counts overlap. Do not add them.** None of the three designs had resolved this.
  - The skips also leave 34 teardown ERROR nodes, from the setUp cache leak (audit table row 1).
    That is what the upstream setUp patch fixes, not this feature.

**What the cache key cannot tell apart today:**
- `platform_version` is the constant `"metaljax-native-p0"` (`plugin-native/metal/metal_names.h:29-33`
  [checked]), and `device_kind` is `"Apple GPU"` (`:21`).
- So two metaljax builds, or an M4 and an M5, on the same jaxlib get the same key
  (`jax-side.md` section 4).
- Nothing below the plugin checks versions. IFRT's check returns Unimplemented and is swallowed
  (`pjrt-side.md` section 3).

---

## 3. The staged plan

### 3.1 How the three designs compare, and why the base is the minimal one

| design | its strongest objection | what the other two get right that it misses |
|---|---|---|
| **minimal** (the program is the executable; re-lower on load) | **It saves no time.** At jax's 1 s threshold it writes almost nothing. Below that threshold each hit is a small net loss: a full compile plus the read. It also leaves out a size cap, even though jax reads and decompresses the whole file before the plugin sees it, and macOS 27.2.1 has frozen after very large frees. Its identity hashes 282 MB per process, while `VENDOR_STAMP` already holds the metallib's sha256 (`src/metaljax/lib/mlx/VENDOR_STAMP:10` [checked]) and LC_UUIDs cost microseconds. | **full:** LC_UUID plus stamp identity; an exported capability symbol, so a stale `METALJAX_PLUGIN_PATH` binary is never admitted; a size cap with governor admission on save and load; `FingerprintExecutable`; a bitwise-equal-to-fresh test over every op family. **tape:** a bounds-checked reader with a corruption fuzz test; the rule that the key fence equals the blob fence, because jax never overwrites an entry (`J/jax/_src/lru_cache.py:124-147` [checked]); a Stage 0 warning that ships even if nothing else does. |
| **tape** (serialize the lowered tape) | **The most code (~1,800 lines in its Stage 2) for the smallest prize.** At best it saves LowerModule, which is part of a backend_compile of at most 0.161 s per program and 0.22-0.37 s per process on record. It also opens a new silent-wrong-result channel: process-unique identifiers carried across processes. One case is confirmed: `mjn_scan_N` kernel names come from a process counter, and MLX caches kernels by name (`plugin-native/metal/metal_msl.cc:3989-3994` [checked]). The identity must then also cover every knob, the OS and the GPU. The design itself recommends not building the codec without a measurement. | **minimal:** the signature check between the reloaded boundary and IFRT's stored header; the honesty log line; using the suite mode as a round-trip fuzz. **full:** the measured fact that the time is in Metal library compiles, which no tape reaches; verify-by-source as the way to make a store that cannot change results. |
| **full** (J blob + kernel store K + Metal research) | **K's value rests on two unmeasured numbers**: Metal's real parallel speed-up for source compiles, and how often real runs meet a cold OS cache. Its cost is the largest. It needs a locking change in MLX's hottest path (`get_library` compiles inside an exclusive lock, `mlx-src/mlx/backend/metal/device.cpp:1088-1094` [checked]), a store with a pruner, compiler-service memory the governor cannot see, gate pinning of store state, and a store directory under `~/Library/Caches` that the user never asked for. Even at best K only parallelizes compiles: it still compiles. | **minimal:** the signature check; the honesty log line; recording the cache identity in the gate MANIFEST. **tape:** the stuck-entry argument; the decision rule tied to the measurement; the cache-independent first-execute saving (`recognizers_empty`). |

**The base:** minimal's model (module plus options, re-lowered on load) for the correctness stages.
All three designs pick it for J, and the plugin already relies on it:
- every first execute re-parses the kept bytecode into a fresh `MLIRContext`
  (`metal_executable.cc:863-871` [checked]; it is skipped only under `METALJAX_RECOGNIZE=0` or
  when no bytecode was kept);
- the compile comment states that "lowering is a pure function of the module, which it does not
  modify" (`metal_client.cc:1196-1197` [checked]).

full's K and its Metal experiments are the candidates for later stages, conditional on
measurement. The tape codec is dropped unless a measurement revives it.

### 3.2 The stages

Each stage ships on its own. Sizes are the designs' estimates in lines.

#### Stage 0: say it out loud (0.12.1, either way)

- **What it does.** When `jax_compilation_cache_dir` is set and metal is not admitted, the loader
  logs one WARNING per process: "metaljax: the persistent compilation cache is not supported by
  this build". It uses `logging`, not `warnings.warn`, so jax's warnings-as-errors test settings
  are unaffected (design-minimal section 7). Stage 2's guard reuses the same line.
- **Buys.** The silent half of gap 4.1. No tests change. No time.
- **Size.** About 20 lines of Python.
- **Risk.** None beyond the wording.

#### Stage 1: the J blob, executable serialization (0.12.1 if green before the freeze, else 0.12.1.1)

**Status (2026-12-11): implemented** (`plugin-native/metal/metal_serialize.{h,cc}`,
`MetalExecutable::SerializeExecutable`, `MetalClient::LoadSerializedExecutable`,
`tests/test_serialize.py`). How it differs from the plan below:
- the identity is the plugin image's LC_UUID plus the VHLO and PJRT C API versions, not
  section 4's full cache identity;
- the stored compile options are cut down to what the compile reads (argument and result
  layouts, replica and partition counts, option overrides), and a load checks and cuts them
  down again before XLA's `FromProto` (which allocates from a device assignment's declared
  size before validating it);
- caps (identity 4 KiB, options 1 MiB, signature 4 MiB) instead of a whole-blob cap; the
  module must be MLIR bytecode and is parsed first, so the stored options are bounded by the
  program (a byte budget per argument and result) and their layouts checked structurally
  against `@main` before XLA builds anything from them;
- a save runs the load's own acceptance (the same functions) on what it is about to write
  and refuses what a load would refuse, so the caller's `compiler_options` must fit the
  program's budget (64 KiB plus 256 bytes per argument and result and 32 per dimension,
  1 MiB at most);
- the callback decline uses an exact list of targets and runs at load as well as at save;
- no `FingerprintExecutable`, and no save-side governor refusal of about 5x: a blob of 64 MiB
  or more is admitted as 2x its size;
- the threat model is stated in `metal_serialize.h`: the CRC detects damage and does not
  authenticate.
Stage 2's admission is not built: the loader keeps Metal programs out of jax's cache.

**What it does:**
- **`MetalExecutable::SerializeExecutable`** writes `MJXEXEC\0`, then a u32 format version, then
  flags. Then come the cache identity (section 4), the lengths and a CRC32C. Then the
  deterministically serialized `CompileOptionsProto`, the kept MLIR bytecode, and the boundary
  signature.
  - Plain framing, not protobuf, so there is no 2 GiB cap (`pjrt-side.md` section 7).
  - Nothing time- or pid-dependent goes in, so `jax_compilation_cache_check_contents` can
    byte-compare.
- **`MetalClient::LoadSerializedExecutable`** works in this order:
  1. size check;
  2. header and identity;
  3. CRC;
  4. options: the given override, else the stored ones, so the option-less deserialize in
     `serialize_executable.py:150-153` [checked] loads;
  5. `ParseMlirModuleString`;
  6. the **shared compile body**;
  7. the signature compare.
- **The shared compile body** is `CompileAndLoad` (`metal_client.cc:1119-1302`) split at the
  parsed module, as a pure move. It contains `ApplyAllOptionOverrides`, the one-device check,
  `BindThread`, lowering under the submission lock, the buffer-cap gc retry, layouts, the
  bytecode write and construction. A load is therefore a compile, by construction.
- **Grafted from minimal: the signature.** On load IFRT takes output dtypes, shapes, layouts,
  memory kinds and donation from the *saver's* header, not from the plugin (`pjrt-side.md`
  section 3). The blob therefore carries a text of the boundary: parameter and result types and
  dims, layouts, memory kinds, donated indices, aliases. A reload whose boundary differs declines
  by name.
- **Declines at save, each a named status:**
  - a program containing `metaljax_callback`. Its `backend_config` is an index into the loader's
    process-global registry (`src/jax_plugins/metal/__init__.py:367-373, 845, 857-859` [checked]).
    A blob loaded in another process could call an unrelated live callable;
  - empty bytecode;
  - a blob over the cap (section 4);
  - a governor refusal of about 5× the blob, for the host copies made on the save path
    (`governor_admit` / `MemWhere::kCopy`, `plugin-native/runtime/program.h:809, 821` [checked]).
- **Grafted from tape: a bounds-checked reader** in which no declared length is allocated before
  it is checked against the buffer, plus a C++ corruption fuzz test.
- **Grafted from full, optional: `FingerprintExecutable`.** A hash of identity, options and
  bytecode, computed once at compile. The wrapper calls it at every `PJRT_Executable`
  construction (`pjrt-side.md` section 7). It makes `test_backend_serialization_deserialization`
  compare real values instead of None with None. K would need it later.
- **Not implemented:**
  - `GetAbiVersion` / the AbiVersion extension. IFRT rejects unknown platform ids
    (`pjrt-side.md` section 3), so shipping it would break deserialization.
  - `DeserializeExecutable` and `Load`. The wrapper never calls them.

**What it buys:**
- **Tests:** the 5 aot ids pass in the headline suite, with no forcing [inferred, not run]. The
  hoist=False cases need the 1024-element constant, which the bytecode carries
  (`J/tests/aot_test.py:399-426` [checked]).
- **User-visible:** `jax.experimental.serialize_executable` works on Metal for programs without
  host callbacks. Callback programs are refused with a message.
- **Time:** none.

**Size:** about 410 lines of C++ (minimal) to 700-1,000 (full, comments included), plus about 400
lines of tests. BUILD gains a CRC dependency and a SHA one: nothing in `plugin-native/metal` uses
crc32c or CommonCrypto today (grep [checked]). `xla/tsl/lib/hash/crc32c.h` is in the pinned XLA
tree (design-tape section 3.1).

**Tests (union of the designs):**
- an in-process round trip with and without options. It covers f32, bf16, f16, i32, bool, an
  emulated dtype, c64 and scan, plus donation, a `pinned_host` output and a custom layout. The
  result must be bitwise equal to a fresh compile and must match CPU;
- `serialize_executable` with hoisted and embedded constants;
- byte determinism, in one process and across two;
- every malformed-header case: truncation at 50 offsets, a declared length of 2^60, a flipped
  byte, a foreign identity, a version bump. Each must give its named status, no crash and no large
  allocation;
- the callback decline;
- a governor refusal.

**Risks:**
- The `CompileAndLoad` split runs on every compile. Review it as a pure move, with `tests/` and
  texmo_gate as coverage.
- Bytecode determinism is not established. If it fails, `check_contents` raises
  `CacheVerificationError`. The determinism test settles it in Stage 1.
- jax reads and decompresses whole files before the plugin sees them (`jax-side.md` section 11.6).
  The cap at save bounds what this plugin writes, but not a file put there by someone else.

#### Stage 2: admission, key fence and honesty (with Stage 1, or right after it)

**What it does:**
- **The loader patch.** Beside the donation patch (`__init__.py:719-720` [checked]), the loader
  replaces `jax._src.compilation_cache.is_cache_used`. For `backend.platform == "metal"` the
  wrapper calls the original through a proxy whose `.platform` is `"cpu"`. That keeps jax's memo,
  its mutex and its monitoring events. jax resolves the name through the module at call time
  (`J/jax/_src/compiler.py:634` [checked]), so the replacement takes effect.
- **Grafted from full: the capability probe.** The patch is installed only if the dylib exports
  `metaljax_serialization_version()` (a ctypes lookup, as for the trampoline setter,
  `__init__.py:355-361`).
- **The guard** checks the original's shape and logs the Stage 0 line on any mismatch.
- **Grafted from minimal: a pytest tripwire.** It asserts that a metal compile with a cache dir
  writes an entry. It catches an import-time binding, which the static guard cannot see.
- **The opt-out** is `METALJAX_COMPILATION_CACHE=0`.
- **The key fence.** `platform_version` becomes `"metaljax-native-p0 build=<16 hex>"`.
  - The prefix stays, so `plugin-native/smoke_test.py:67` and `wheel_poc_test.py:79` still match
    [checked].
  - Hex digits cannot spell the `cuda`/`rocm`/`oneapi` substrings jax tests for
    (`J/jax/_src/array.py:463-478`, `test_util.py:394-400` [checked]).
- **The honesty line.** Once, when metal is first admitted: INFO, or WARNING under
  `jax_explain_cache_misses`. It says that an entry stores the program and a hit compiles again,
  and that the first-call time is Metal kernel compilation, which macOS caches itself.
- **The gate tie.** `plugin_identity.py freeze` records the cache identity in MANIFEST.
  verify-wheel checks it, and checks the stamp's metallib line against the metallib's real
  sha256. A smoke test compares it with the running `platform_version`. There are gatetools_test
  cases.

**What it buys:**
- **User-visible:**
  - Entries, hit and miss events and `jax_explain_cache_misses` work on Metal.
  - A metal-first process no longer turns the cache off for CPU as well. This follows from jax's
    single per-process decision (`compilation_cache.py:77-99`).
  - Every bad entry gives a named warning and a correct recompile.
- **Tests:** none by itself. The class still skips on its own platform list. Stage 3 runs it.
- **Time:** none. With the 1 s default threshold almost nothing is written. Users who lower the
  threshold get hits that each cost a compile plus the read.

**Size:** about 60 lines of Python, 15 of C++, 30-80 in `plugin_identity.py`, and a README
section.

**Tests:**
- cross-process: a subprocess writes, another hits (jax's `cache_hits` event, and no
  `compile_after_persistent_compilation_miss`), with results equal to CPU;
- the corrupt-file cases through jax (warning, then a correct recompile; a raise under the flag);
- identity equal to MANIFEST;
- the opt-out leaves CPU caching on;
- a metal-first process writes CPU entries.

**Risks:**
- The patch depends on a private function's shape (section 6).
- `platform_version` changes from a constant, so anything matching it exactly would break. Only
  substring matches are known in-tree.
- **A cost no design counted.** With admission, every Metal compile in a process that sets a
  cache dir computes a key. That means cloning the module, running `strip-debuginfo`, writing its
  bytecode and hashing it (`J/jax/_src/cache_key.py:244-262` [checked]). For modules with large
  embedded constants this is new work, unmeasured. CPU-first processes pay it already today.
  Measure it in Stage 2 (M7).

#### Stage 3: suite coverage (after Stage 2; needs the audit's forced pass in the runner)

**What it does:**
- Adds the 33 `CompilationCacheTest` ids to the audit's mechanism-A list: a committed id list run
  as a second pass with `force_cpu_tag.py`
  (`~/.cache/metaljax-bench/logs/jax0120/release/post0120/audit/force/force_cpu_tag.py`
  [checked]). That pass is not in `scripts/run_jax_tests.py` yet (design-minimal section 8.1).
- Lists the expected failures with their reasons.
- Changes `notes/data/pinned-<pin>-failures.txt` in a reviewed commit.

**Two corrections to the designs:**
- **The forced pass does not need the upstream setUp patch.** The leak happens only when `setUp`
  raises SkipTest after `super().setUp()` has swapped the cache (`compilation_cache_test.py:126-150`
  [checked]). With the cpu tag forced, `setUp` does not skip. tape and full said the patch must
  land first.
- **The forced tag flips nothing else in this file.** Line 147 is the only `test_device_matches`
  call. The only other device gate is a `skip_on_devices("tpu")` at `:704` [checked]. All three
  designs had left this "not checked".

**What it buys** [inferred from `jax-side.md` section 8; none run]:

| outcome | ids |
|---|---|
| expected to pass | 28 (design-minimal section 8.1 lists them) |
| unknown | 2: `test_pmap` and `test_pmap_with_consts`. They assume exactly one compile per pmap call on one device (`:216-243` [checked]) |
| expected failure | 2: `test_jit_with_host_callback` (callback decline, and each lowering gets a fresh registry index, so a fresh key); `test_dump_on_cache_hit` (the plugin writes no XLA dumps) |
| skip | 1: `test_jit_sharded` (2 devices) |

These are the 32 skipped ids of the gap note and the audit, plus `test_jit_sharded`.

**A one-off check per release, not a gate step:** a shard of the pinned suite under
`JAX_TEST_WITH_PERSISTENT_COMPILATION_CACHE=1` (`J/jax/_src/test_util.py:111-113`). It is a free
round-trip fuzz of Stage 1. The known noise is callback tests and 5 api/pjit explain-miss counts
(`jax-side.md` section 8).

**Size:** the id list, the whitelist and the runner pass (the last is an audit item of its own).

**Risk:** the id list has to be rebuilt at each pin move (audit, "Enable now").

#### Stage 4: measure (after 0.12.1 lands; the decision point for Stages 5-6)

**What it does:**
- Adds scoped timers behind `METALJAX_TIMING` inside `CompileAndLoad` and `Tape`. None exists
  today (`plugin-cost.md` section 4). This is about 100-300 lines of instrumentation and bench
  scripts.
- Runs the battery in section 5, plus E1, a small Objective-C++ probe of Metal 4 archives.
- Commits the results as a note.

**Buys:** the numbers that decide Stages 5 and 6. Instrumentation only, no behaviour change.

**Risks:**
- GPU time on the main machine; big rows go under the machine lock and the memory guard.
- The cold arm salts sources (`MTLSPY_SALT`), which writes new entries into the user's OS shader
  cache and evicts others (`plugin-cost.md` section 5). Deleting the system cache is not part of
  this plan.

#### Stage 5 (conditional): the kernel store K and parallel prebuild (0.12.1.T or 0.12.2)

Built only if section 5's rule for it passes. This is design-full sections 5 and 10, with three
parts:

- **S3a, MLX fork branch `fix-0.32.x/concurrent-library-builds`.**
  - What: an in-flight map from library name to a shared future, so a build runs outside
    `library_mtx_` / `kernel_mtx_`. Different names compile concurrently, and lookups that hit
    never wait.
  - Size: about 150-250 lines plus a threaded stress test.
  - Upstreamable on its own.
- **S3b, MLX fork branch `feat-0.32.x/library-prebuild`.**
  - What: `prebuild_library` with **verify-by-source**. The first real request still generates
    its source and adopts the prebuilt library only if the sha256 is equal. An observer hook
    records what each program requested.
  - Size: about 200-300 lines.
- **S4, plugin `runtime/kernel_store.{h,cc}`.**
  - What: a per-program manifest of library names and source hashes, and content-addressed
    sources. Writes are atomic (a temporary, then rename). The store is capped at 256 MiB and
    pruned. At compile, a bounded prebuild pool starts, and it stops under memory pressure.
  - Size: about 700-900 lines.
  - **S5:** prebuild the plugin's own generated MSL, about 100 lines.

**What it buys:**
- **Cold OS cache:** the serial library compile S becomes roughly S / P_eff, and it starts at
  compile time.
  - S on record is 1.7-6.3 s per process: qwen3-0.6B 1.70, gemma4-e2b 2.58, siglip 3.58,
    gemma4-12b 4.40, LoRA 6.30, texmo tc047 5.33 (`plugin-cost.md` section 3.2).
  - At P_eff = 4 that would save 1.3-4.7 s per process. This is arithmetic, not a measurement.
- **Warm OS cache:** about 0. A cached library costs about 0.5 ms (siglip: 52 in 28 ms).
- **Tests:** none in jax. Its own T9-T14 (design-full section 10.1).

**Correctness exposure:** none by construction, apart from a bug in the verify path, which T11
tests directly.

**Risks:**
- concurrency code in MLX's hottest path;
- MTLCompilerService memory that the governor cannot see;
- gate first-call numbers that depend on the store's state (the gate must pin
  `METALJAX_KERNEL_STORE` per step and add it to the env allowlist);
- K finds jax's directory through `xla_gpu_per_fusion_autotune_cache_dir`. jax sets that field
  for every platform when the cache is on (`J/jax/_src/compiler.py:315-336` [checked]), but it is
  an XLA:GPU field that could be renamed.

**If E1 is positive** (an `MTL4Archive` creates pipelines without a source-built library), the
store holds binaries instead. Its namespace then gains the OS build and the GPU family, and it
saves all of S, not only the parallel share.

#### Stage 6 (conditional, expected not to be built): the tape codec

This is design-tape Stage 2: about 1,800 lines plus 500 of tests.

**Build it only if** section 5's E0 shows that the summed LowerModule is at least 0.5 s per
process on the texmo 51-config sweep, or that any panel compile takes at least 1 s. That is tape's
own rule. Records put the ceiling at the whole backend_compile: 0.22-0.37 s per process on five
rows; texmo's share is not recorded.

**Preconditions, if it is ever built:**
- tape's structured-binding field census;
- canonical msl kernel names (`metal_msl.cc:3993-3994`) and an audit of every other
  process-unique name;
- a whole-environment knob digest plus GPU arch and OS build in **both** fences;
- the `METALJAX_CACHE_ROUNDTRIP=1` mode as a release-gate step.

**Independent of the cache: tape's Stage 3 (`recognizers_empty`).** It runs the pure half of the
recognizer analysis at compile and skips `Tape()`'s re-parse when nothing is recognized. That saves
part of the first execute's `tape=` time (66-79 ms on siglip, `plugin-cost.md` section 3.1) in
every process, cache or not. E0 sizes it. It is about 150 lines.

#### Not built (each judged in the designs against the records)

| item | reason |
|---|---|
| FoldConstants memo | Unverifiable without recomputing it, and up to 256 MB per program. Revisit only if E5 shows fold evaluation of at least 0.5 s on a panel row (row 15t folds 224 MB, its time unknown). |
| qmm/MoE/proj packs | They depend on argument values and are keyed by argument identity (`plugin-cost.md` section 1 row 5). gpt-oss-20b's ~43 s of unattributed warm-up is inferred to be pack waves, which no program-keyed cache can skip. |
| MLX `export_function` | An imported graph is compiled by mx::compile again; tapes also hold control flow and host ops. |
| offline `metal` toolchain | Users may lack it, its compiler version can differ from the runtime's, and it puts a subprocess on the compile path. |
| `MTLBinaryArchive` alone | Skips only the backend: 0.16-0.30 s of pipelines per process before parallelism. E1 subsumes it. |
| module-local callback binding | No channel is known. jaxlib hands `host_callbacks` to IFRT, which keeps them; the C struct has no field for them (`pjrt-side.md` section 3). Left as an open question (section 8). |

---

## 4. Safety rules for every stage

1. **One identity, in both fences.** The cache identity is sha256 over the lines below. It goes
   into jax's key through `platform_version` and into the blob header. jax never replaces an
   existing file (`lru_cache.py:124-147` [checked]), so anything the plugin would decline on must
   already change the key. Otherwise the entry is stuck: every process warns until the user
   deletes it.
   - **The lines:** the plugin's LC_UUID, libmlx's LC_UUID, the metallib's sha256 from
     `VENDOR_STAMP` (`src/metaljax/lib/mlx/VENDOR_STAMP:10` [checked];
     `scripts/build_native_wheel.sh` references the stamp, but whether the wheel ships it was not
     checked), and the format version. If there is no stamp (a dev tree), hash the metallib once.
   - **For J blobs**, the knobs, the OS build and the GPU are deliberately left out. A load
     re-lowers under the loading process's environment, so it is what a fresh compile there
     would be.
   - **K's namespace** adds the GPU arch and a knob digest. **A tape, if ever built,** adds the
     whole environment and the OS build.
2. **Never load a foreign or damaged blob.** Every check runs before any parse: size, magic,
   format, identity, lengths, then CRC. Each failure is a named status: INVALID_ARGUMENT,
   FAILED_PRECONDITION, DATA_LOSS. The MLIR bytecode reader never sees bytes that failed the CRC.
   The trust model is "the user's own directory", as for every backend: the CRC is for torn
   writes and bit rot, not for attackers.
3. **Every failure falls back to compiling.** jax catches the plugin's error, warns once and
   compiles. Under `jax_raise_persistent_cache_errors` it raises instead (`compiler.py:789-872`;
   `jax-side.md` section 2). A wrong answer is never an outcome:
   - A J load is a compile.
   - A K prebuild is adopted only if its source is identical.
   - A reloaded boundary that differs from IFRT's header is declined (the signature).
4. **No-panic.**
   - The save path makes about 4-5 host copies outside the governor (`pjrt-side.md` section 7).
     So the plugin admits about 5× the blob through `governor_admit` and refuses with
     RESOURCE_EXHAUSTED.
   - A blob size cap applies (owner decision 6). Over the cap the program is declined with a
     message, never truncated.
   - A load lowers under the same governor admits and the same buffer-cap retry as a compile.
   - K stops prebuilding under memory pressure. It never allocates GPU buffers, and it never reads
     a file over 4 MiB.
5. **Host callbacks are never serialized** until a binding that does not depend on the process
   exists.
6. **What the user is told.**
   - A cache dir set while unsupported: one warning (Stage 0).
   - The cache admitted: one line saying that hits save no compile time and where the first-call
     time goes.
   - A declined entry: jax's warning, carrying the plugin's named reason. For a corrupt file the
     reason adds "delete the entry".
   - The README's gap list moves this item from "has no effect" to "works, saves no time, here is
     why".
   - Release notes never credit J with speed. K is credited only with measured cold-cache
     savings, and never with the macOS 27 slow-first-reading effect unless E3 links the two.

---

## 5. What to measure before choosing Stage 5 or 6

### 5.1 Known already (all on macOS 26.6.2 unless stated)

| what | value | source (date, binary) |
|---|---|---|
| siglip2-so400m first call, phase split | trace 0.213-0.225 s, MLIR 0.038-0.041, backend_compile 0.039-0.042, first-execute `tape=` 66-79 ms, `run=` 2.86-3.01 s cold vs 0.084-0.097 warm; first call 3.30-3.42 s cold vs 0.476-0.496 warm | `plugin-cost.md` section 3.1; 2026-11-22, `frozen-0120a1-2efd079f` (arm A) and 0.11.9 `frozen-0119wheel-c8577cab` |
| whole-process library compiles, cold (count, s) and pipelines | qwen3-0.6B 30, 1.70; gemma4-e2b 45, 2.58; siglip 52, 3.58; gemma4-12b 76, 4.40; LoRA 95, 6.30; texmo tc047 98, 5.33; tc050 85, 4.56; pso 0.16-0.30 s | `plugin-cost.md` section 3.2; 2026-11-22, MLX runtime c0b31bc2 (shipped in 0.12.0), plugin b2219fd |
| backend_compile per process (summed) / largest single | 0.22-0.37 s / 0.161 s (LoRA), then 0.097 (e2b), 0.069 (qwen3), 0.043 (siglip). All under jax's 1 s write threshold (`J/jax/_src/config.py:1576-1581` [checked]) | same |
| jax trace + MLIR per process | 0.6-2.0 s; no backend cache skips it | same |
| texmo 223-config sweep, warm-up | median 0.471 s, sum 135 s of 842 s; warm-up minus one chunk sums to 69 s | `plugin-cost.md` section 3.3; macOS 27.2.1, `frozen-0120rc2-07ccf7b6` (0.12.0) |
| OS shader cache behaviour | identical source about 0.5 ms per library; compiling the other arm's 7 kernels evicted every entry; "7 new evicted 7", "1 other evicted none"; a same-arm siglip process found all 52 cached; policy not established | `~/.cache/metaljax-bench/logs/jax0120/firstcall/firstcall-investigation.md:182-194` [checked] |
| gpt-oss-20b warm-up | 49.09 s; the plugin's execute wall sums to 6.8 s; ~43 s inferred to be pack waves | `plugin-cost.md` section 3.4; macOS 27.2.1, rc2 |

**Not known:**
- anything inside `CompileAndLoad` (no timer exists);
- the split of `run=` for any row but siglip;
- any of these splits on macOS 27;
- texmo's backend_compile;
- how often real runs meet a cold OS cache.

### 5.2 The battery (designed in `plugin-cost.md` section 5 and design-full section 12; nothing run)

**Bundle and conditions:**
- One frozen bundle of the 0.12.1 line, with the Stage 4 timers. Record its identity, `sw_vers`
  and the jax version.
- Each reading is a fresh process, 3 processes per arm, rotating arm order. Record what ran
  before each process.

**Arms:**

| arm | how |
|---|---|
| **C**, cold | `MTLSPY_SALT=1` interposer |
| **W**, warm | an identical process run immediately before; check with the interposer, about 0.5 ms per library |
| **W2** | the same program compiled again in the same process after `jax.clear_caches()`: the floor of any cross-process cache |
| **NB** | the same bundle re-frozen under a new path: the macOS 27 first-reading effect |

Interposed runs set DYLD_* and so cannot be gate steps.

**Programs:**
- texmo tc047, tc000-w5, tc116-w571, and the 51-config sweep;
- qwen3-0.6B-keras, gemma4-e2b (row 4), siglip (row 16), gemma4-12b (row 2), LoRA row 18;
- row 15t (the 224 MB fold) and gpt-oss-20b (row 7), under the guard.

**Per program, record:**
- jax events (trace, MLIR, backend_compile);
- the new timers: parse, `Lowering::Run`, CSE, FoldConstants evaluation, DCE, layouts, bytecode
  write, `Tape` re-parse, analysis, packs, second Run;
- `METALJAX_TIMING` for the first two executes;
- interposer library and pipeline counts and ms, inside and outside the first call;
- the stat delta of `$(getconf DARWIN_USER_CACHE_DIR)com.apple.metal/*/libraries*.list`;
- `warmup_s` and the steady metric;
- peak memory.

**The separate measurements:**

| id | measurement | decides |
|---|---|---|
| **E0** | the phase split above, arms C, W and W2 | Stage 6: build it only if the summed LowerModule is at least 0.5 s per process on the texmo sweep, or any single compile takes at least 1 s. Also sizes `recognizers_empty` (tape= minus packs, warm). |
| **E2** | parallel compile scaling. Take sources recorded with `MTLSPY_DUMP` from tc047, gemma4-12b and LoRA, and compile them standalone (`compile_bench.m`) at 1, 2, 4, 8 and 16 threads, salted and unsalted. Record wall time; `maximumConcurrentCompilationTaskCount` with and without `shouldMaximizeConcurrentCompilation`; and MTLCompilerService peak RSS. | Stage 5. Build S3a+S3b+S4 only if S·(1 − 1/P_eff) is at least 1 s per process on at least three panel rows, at a compiler-service peak the governor's floor can absorb, **and** E3 holds. |
| **E3** | cold-cache frequency in real use. Log the stat delta of the OS cache files around every first call over a day of texmo search, over one gate, after a reboot and after alternating builds. In one sweep, count interposer misses. | Stage 5, together with E2. My threshold: cold first calls in at least 1 in 5 search-worker or gate processes. The owner sets the real share. |
| **E1** | probe: create pipelines from a Metal 4 archive (`MTL4Archive`) with `library = nil` or a 1-line stub library, in a fresh process; dispatch and compare the output. | If it works and dispatches correctly, Stage 5 stores binaries (which saves all of S); otherwise the store holds sources only. |
| **E5** | FoldConstants evaluation time on row 15t and the panel | the fold memo: never, unless at least 0.5 s on a panel row |
| **E7** | bytecode byte stability for equal modules across processes | Stage 1 correctness (`check_contents`). This is a Stage 1 test, not a battery item. |
| **E8** | J load time and peak host memory against a fresh compile, on a large-constant module | the honest "small net loss" sentence and the cap value |
| **M6** | LC_UUID behaviour: a one-line change moves it, an identical rebuild keeps it | the identity's fallback; a random UUID is still sound, it just separates identical rebuilds |
| **M7** | compile wall time with and without a cache dir in a metal-first process, per panel program | Stage 2's per-compile key cost; documented, or a reason for an opt-in default |

---

## 6. The jax-side admission and its fragility

**The patch.** The loader replaces `jax._src.compilation_cache.is_cache_used` with a wrapper. The
wrapper delegates through a proxy that reads `.platform` as `"cpu"`. This is variant A2 of
`jax-side.md` section 3, and all three designs chose it.
- It keeps jax's memo, its mutex and its monitoring events, and it never names metal inside jax.
- It is installed only when the dylib reports serialization support.
- The opt-out is `METALJAX_COMPILATION_CACHE=0`.

**Ways it can break at a future jax release, and what catches each:**

| change in jax | effect | caught by |
|---|---|---|
| `compiler.py` binds `is_cache_used` at import (today it resolves it through the module at `:634` [checked]) | the cache is silently lost | the pytest tripwire (the static guard cannot see it) |
| the function becomes per-backend, gets a new signature, or reads other backend attributes (for example `platform_version`) | the patch no longer fits | the guard (Stage 0 warning) and the tripwire |
| the hard-coded list is replaced by a capability check | the patch is no longer needed | the upstream proposal below; drop the patch when it lands |
| the test class's own list changes, or tests are added | the forced id list goes stale | rebuild the list at each pin move |
| IFRT envelope or C-API serialization changes | none between d8679698 and 97b8433b (`pjrt-side.md` section 8, diffed) | re-diff at each pin |

The global memo is a side effect worth stating: once metal is admitted, a metal-first process caches
CPU too. That is a fix, not a regression (section 3.2, Stage 2).

**Worth proposing upstream.** None of these names metal, and upstream main was not checked:
1. **The setUp-leak fix** (`notes/patches-jax/01-compilation-cache-setup-skip.patch`). This is the
   audit's first patch, grade A, and it is the one being sent now.
2. **A capability gate.** `is_cache_used`, and the test class's `setUp`, would admit any client
   that reports executable-serialization support instead of consulting a list. The
   `supports_executable_serialization` attribute is already read, but only as a veto
   (`compilation_cache.py:95` [checked]). This fits `J/docs/about.md:118-123`. Send it after (1)
   lands. It retires the loader patch and the forced pass for this class.
3. **jax's own TODO at `compilation_cache.py:87-88`:** a warning when the cache is enabled on an
   unsupported platform. Small and grade A. It would have made this gap visible on any
   out-of-tree backend.
4. **Atomic `LRUCache.put`**, writing a temporary file and then `os.replace`. Today it is a plain
   `write_bytes` (`lru_cache.py:154` [checked]), so a crashed writer leaves a truncated entry that
   is never replaced.
5. **A bug report: on Python 3.14 the key says "zlib" while the data is zstd.**
   `compression.zstd` is used and `zstandard` is forced to None (`compilation_cache.py:26-39`
   [checked]), and the key records `"zstandard" if zstandard is not None else "zlib"`
   (`:416-426` [checked]). [inferred] A 3.13 venv without `zstandard` keys "zlib" and writes zlib,
   so a cache directory shared across Python versions fails to decompress.

---

## 7. Decisions for the owner

1. **Release:** Stages 1-2 in 0.12.1 or later? **Recommend:** build them now; ship in 0.12.1 only
   if green on a frozen bundle before the freeze, else 0.12.1.1. Stage 0 goes in 0.12.1 either
   way.
2. **Admission default:** on whenever the user sets a cache dir (with the honesty line and an
   opt-out), or opt-in only? **Recommend:** on. The user asked for the cache, and the alternative
   leaves a documented jax setting silently ignored. Revisit if M7 shows a noticeable per-compile
   key cost.
3. **Host-callback programs:** decline serialization, or bind callbacks per module first?
   **Recommend:** decline. No channel for per-module binding is known, and the persistent-cache
   path never saved time for these programs anyway.
4. **Identity:** LC_UUIDs plus the stamp's metallib sha, or a full content hash of about 282 MB per
   process (45.8 + 22.0 + 214.3 MB)? **Recommend:** LC_UUIDs plus the stamp. Fall back to hashing
   only if M6 shows the UUIDs are unstable in a harmful way.
5. **`platform_version`:** may it change from the constant to `"metaljax-native-p0 build=<hex16>"`?
   **Recommend:** yes. Only substring matches are known in-tree.
6. **Blob size cap:** none (minimal), 256 MiB (tape) or 1 GiB (full)? **Recommend:** 256 MiB by
   default, with a knob to raise it. jax 0.12.1 hoists closed-over constants as arguments by
   default (`J/CHANGELOG.md:125` [checked]), so typical blobs are small. A cap keeps a big write
   and free away from the macOS 27.2.1 freeze class. E8 can revise it.
7. **Fund the Stage 4 battery** (GPU time, salted OS cache)? **Recommend:** yes, after 0.12.1
   ships. It is the only way to decide Stages 5-6, and E1 is cheap.
8. **If Stage 5 is built: is K on by default, and where?** **Recommend:** on only inside jax's
   cache dir when the user enabled jax's cache, or wherever `METALJAX_KERNEL_STORE` points.
   Do not create a store directory the user never asked for. The gate pins the store state per
   step and adds the variable to the env allowlist.
9. **Upstream:** send items 2-4 of section 6 after the setUp patch lands, and file item 5 as an
   issue? **Recommend:** yes, in that order. They are Oleg's PRs; nothing here is pushed.

### 7.1 Decided (Oleg, 2026-11-30)

Four of these were put to him; his reply, verbatim: "1. yes 2. why do we need to make this
decision? How does it work on other platforms? 3. agree 4. sure".

- **Decision 1 (release):** yes, as recommended. Stage 0 goes in 0.12.1. Stages 1-2 start once the
  jax 0.12.1 port's code settles and ship in 0.12.1 only if reviewed and green on a frozen bundle
  before the freeze, else in the next small release. The release never waits for them.
- **Decision 2 (admission default):** not a decision. On cpu, gpu and tpu there is no per-platform
  opt-in: jax uses the cache whenever `jax_compilation_cache_dir` is set
  (`jax_enable_compilation_cache` defaults to True) and writes entries only for compiles of at
  least `jax_persistent_cache_min_compile_time_secs` (default 1.0;
  `jax/_src/compilation_cache.py:68-99`). Metal does the same: on when the user sets a cache
  directory, one log line saying that a hit saves no compile time on this backend,
  `METALJAX_COMPILATION_CACHE=0` to turn it off. M7 (the per-compile key cost) is still measured;
  a noticeable cost goes back to him.
- **Decision 3 (host-callback programs):** agreed, serialization is declined for them.
- **Decision 7 (the Stage 4 battery):** yes, after 0.12.1 ships.

Not put to him, so still the plan's recommendations and his to overrule: 4 (identity), 5
(`platform_version`), 6 (blob cap 256 MiB), 8 (kernel store default) and 9 (upstream order). The
same day, on patches that add `metal` to jax's platform lists: "at some point when we implement
features that have platform opt-ins, we should also send patches to enable them for metal. But
pls don't send them without my explicit approval". So an upstream patch for the admission (the
capability gate of section 6, or `metal` in `supported_platforms`) is prepared alongside Stage 2
and sent by him, each one only after his approval.

---

## 8. What this plan did not establish

- **Nothing was run.** Every test outcome above is inferred: the 5 aot ids, the 28 / 2 / 2 / 1
  split, both pmap tests.
- **Determinism:** whether `mlir::writeBytecodeToFile` is byte-stable across processes (Stage 1's
  `check_contents` precondition).
- **The identity's building blocks:**
  - whether the bazel link's LC_UUID is derived from content;
  - whether the wheel ships `VENDOR_STAMP` beside libmlx (a grep shows `build_native_wheel.sh`
    references it; I did not read how);
  - how the plugin locates the metallib at run time.
- **Hidden process state in custom calls:** loader-emitted custom calls carry plain flags (linalg)
  or the callback index only (`__init__.py:558-572, 855-859` [checked]). Whether any
  plugin-internal lowering embeds process state in a module was not checked. An allow set of
  process-independent targets, kept in the plugin's dispatch table, is the safer form of the
  decline.
- **Lowering inputs outside the module:** whether any lowering decision reads run-time state such
  as the governor or probe outcomes. The signature check catches boundary effects only.
- **Callbacks:** whether jaxlib could pass `host_callbacks` to a C-API plugin by any route.
- **K's prerequisites:** whether debug options reach the plugin through the C-API wrapper (K's
  location channel), and whether MLX encodes on the calling thread (K's recorder).
- **Metal itself:**
  - Metal's real parallel source-compile speed-up;
  - the OS shader cache's eviction policy;
  - how often caches are cold in real use;
  - whether an `MTL4Archive` skips the front end (design-full read the SDK headers; I did not
    re-read them).
- **Costs not measured:**
  - Stage 2's per-compile key cost;
  - J load time and peak memory;
  - the 5× governor factor against real allocations.
- **The jax suite:** whether any pinned-suite test outside `compilation_cache_test.py` enables the
  cache itself and would change outcome once metal is admitted. The release gate's full suite run
  on the Stage 2 bundle answers it.
- **Upstream main:** not checked (offline) for any of the section 6 proposals.
