/* metaljax: fully-native PJRT plugin for Apple-silicon GPUs (Stage 2).

Licensed under the Apache License, Version 2.0.
==============================================================================*/

#include "metal/metal_client.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <unistd.h>

#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <sys/sysctl.h>   // hw.memsize: the footprint target's denominator

#include "absl/algorithm/container.h"
#include "absl/functional/any_invocable.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Bytecode/BytecodeWriter.h"
#include "mlir/Support/LogicalResult.h"
#include "metal/metal_attempt.h"
#include "metal/metal_buffer.h"
#include "metal/metal_dtypes.h"
#include "metal/metal_executable.h"
#include "metal/metal_lowering.h"
#include "metal/metal_serialize.h"
#include "metal/metal_stream.h"
#include "stage_pool.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "xla/pjrt/mlir_to_hlo.h"
#include "mlx/mlx.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/pjrt/maybe_owning_mlir_module.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/runtime/device_id.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/fingerprint.h"

namespace metaljax {

namespace mx = mlx::core;

// METALJAX_DEBUG=1: narrate compiles.  Read here rather than through
// `g_cfg.debug` because it gates messages from `ConfigureFromEnv` itself.
const bool kDebug = [] {
  const char* v = std::getenv("METALJAX_DEBUG");
  return v != nullptr && std::string(v) == "1";
}();

namespace {

// The runtime cadences, from the environment (`ConfigureFromEnv` below).
//
// Stage 1 parses these in Python and copies them across through
// `metaljax::configure` -- so that two engines in ONE process cannot hold two
// opinions about a number the MLX command-buffer lottery is pinned to
// (notes/mlx-command-buffer-split.md).  This plugin is the only engine in its
// process: nothing Python-side is even imported, so there is no second reader
// to drift from, and leaving the cadences at their compiled-in defaults is
// what would drift -- from every documented default the retired Stage 1
// engine established and this plugin inherited.
//
// The defaults and the arithmetic below are copied from the module that owned
// each one, and the comment there is the explanation.  They are not
// preferences: the loop clear cadence is what keeps Metal's ~499k live-buffer
// limit at bay in a multi-hour loop (CLAUDE.md items 11/14), which is a
// correctness property of exactly the workloads Stage 2 exists for.
int64_t EnvInt(const char* name, int64_t fallback) {
  const char* v = std::getenv(name);
  if (v == nullptr || *v == '\0') return fallback;
  char* end = nullptr;
  const long long parsed = std::strtoll(v, &end, 10);
  // Python's `int(os.environ[...])` raises on anything else; a plugin cannot
  // usefully raise from a static initializer, so garbage keeps the default and
  // says so under METALJAX_DEBUG.
  if (end == v || *end != '\0') {
    if (kDebug)
      std::fprintf(stderr, "[metaljax-native] ignoring %s=%s (not an integer)\n",
                   name, v);
    return fallback;
  }
  return static_cast<int64_t>(parsed);
}

bool EnvFlag(const char* name) {
  const char* v = std::getenv(name);
  return v != nullptr && std::string(v) == "1";
}

// MLX's own budgets.  THIS FILE OWNS THEM (0.11.6): they used to be pinned
// by src/metaljax/__init__.py for the Stage 1 engine, which was retired
// along with the rest of that package.
//
// MLX commits a Metal command buffer once the current one holds
// `MLX_MAX_OPS_PER_BUFFER` kernels or `MLX_MAX_MB_PER_BUFFER` megabytes, and
// the GPU runs a committed buffer while the CPU encodes the next -- so the
// cadence is what decides how much of an eval's CPU encode is hidden behind
// its device work.  MLX's own defaults for this chip class are 50/50
// (`mlx/backend/metal/device.cpp`, arch suffix 's'; unchanged in v0.32.4 and
// v0.32.5).
//
//  * `MLX_MAX_OPS_PER_BUFFER` = 800, RETAINED PENDING A DECISION.  It is a
//    PERFORMANCE number now, not a correctness one (see HISTORY below), and
//    the 2026-09-03 sweep says a lower cadence pays on host-overlap-bound
//    decode: row 11 keras (Qwen3-0.6B, one compiled whole-model body per
//    token, ~2.7 ms/token of CPU encode against ~6.3 ms of device) reads
//    9.1 ms/token at 800, 7.2 at 100 (saturating by ~200; 100 beat 200 on an
//    interleaved 4+4 tie-break), with nothing heavier paying for the extra
//    commits: gemma4-12B decode 60.3 -> 59.3, maxtext 0.6B train 447.7 ->
//    449.2, the 8B bf16 prefill canary 394.5 -> 381.3.  BUT the texmo
//    suite-106 pays: geomean -1.0 % at 100, one config (mid14 lrnn.512.2
//    b64 l128, the big-recurrent-chunk family) -7.0 % on a clean monotone
//    ladder (200: -3.9 %).  A regression on the acceptance workload is
//    Oleg's call (release rule 2), so 800 stays until he picks; flipping it
//    is this one line.  Logs: ~/.cache/metaljax-bench/logs/row11-overlap/.
//  * `MLX_MAX_MB_PER_BUFFER` = 512 is unchanged, and it is the value the
//    NO-PANIC contract was measured at: it bounds how much unpageable
//    transient intermediate one command buffer can accumulate (above ~2048
//    the SD3.5 MMDiT at 1024^2 panicked the machine, twice).
//
//  * HISTORY -- why these were 800/512 and called CORRECTNESS until now.
//    Splitting one eval across command buffers used to corrupt results in
//    MLX 0.32, silently and differently on every call
//    (notes/mlx-command-buffer-split.md): at MLX's own 40 MB budget a
//    `bytes|gru.512` training chunk computed weights ~1e-2 off jax-CPU on 2
//    of 5 runs, and 400 ops exactly was a corrupting alignment for a
//    28-layer init scan.  `notes/mlx-patch-diagnosis.md` located the defect
//    -- `compute_dynamic_offset` registering an array that aliases the
//    caller's index buffer as a command-encoder temporary, which
//    `end_encoding()` then erases from the cross-encoder fence bookkeeping,
//    so a dynamic slice runs at a stale offset whenever a command-buffer
//    boundary falls between producer and consumer -- and the vendored fork
//    carried the fix (upstream 7e8b4ccc / PR #4099, released in v0.32.1 and
//    so part of the v0.32.4 base since the 0.12.0 rebase).  The
//    2026-09-03 canary battery re-swept every budget on the fork and found
//    NO corrupting one: `tests/test_command_buffer.py`'s three detectors
//    clean at 25/50/100/200/400/800 ops and at 40/64/128 MB, and the 8B
//    bf16 prefill canary -- which on stock MLX failed FAIL(5), norm
//    1.000e+00, at BOTH 800/512 and 40 MB -- now returns one answer
//    (max_abs_err 9.277e-03, the known benign bf16-vs-CPU residual) at
//    800/512, 100/512, 25/512 and 800/40 alike.  So the cadence is a
//    tuning knob again, and `tests/test_command_buffer.py` keeps watching.
//  * `MLX_ENABLE_TF32` = 0 (the METALJAX_MATMUL_PRECISION default, "high"):
//    the M5's f32 GEMM goes through the neural accelerators (NAX,
//    `mpp::tensor_ops`) at ~4e-3 relative error, and MLX gates exactly that
//    -- f32 on NAX -- behind `MLX_ENABLE_TF32` (matmul.cpp `use_nax`,
//    quantized.cpp, scaled_dot_product_attention.cpp: `enable_tf32() ||
//    dtype != float32`; re-read on v0.32.4, whose new NAX paths -- the
//    affine qmm, the D=512 and VJP attention kernels -- carry the same
//    gate, and on v0.32.5, whose new ones -- the staged qmm_t with split-K,
//    the head-dim 256/512 attention routes -- do too; the ungated ones are
//    f16/bf16-only (affine qmv_nax, the D=72/80 attention padding), or
//    gated_delta_update, which the plugin never calls).  With it off, f32 stays on the simdgroup kernels
//    (the pinned arch's ~1e-6 class, measured over a shape sweep in
//    `notes/env-flags.md`) while bf16/f16 GEMM, attention and quantized
//    matmul keep the NAX kernels and the native arch's Max-class tile
//    parameters.
//    HISTORY: through the 0.11.7 gate this was a whole-arch pin,
//    `MLX_METAL_GPU_ARCH=applegpu_g16g` -- one generation back, which turns
//    NAX off for EVERY dtype and picks the "small device" GEMM tiles
//    (`GEMM_TPARAM_MACRO` keys on the arch string's last letter).  Rows
//    16 (SigLIP2 forward, bf16) and 18 (LoRA E2B train, bf16) paid 2x for
//    it: 86.8 -> 42.2 ms and 338 -> 194 ms/step on the native arch
//    (`~/.cache/metaljax-bench/logs/gap-rows/{row16,row18}/report.md`,
//    the 3-arm A/B in `logs/t1-archpin/findings.txt`).
//    `METALJAX_MATMUL_PRECISION=highest` restores that pin verbatim (for
//    an A/B, or if a NAX kernel ever misbehaves); `=default` is MLX's own
//    default (native arch, TF32 on: f32 GEMM at ~4e-3, the fast path).
//    `src/jax_plugins/metal/__init__.py` applies the same rule before
//    dlopening us (earlier, and visible from Python); setting it here too
//    keeps a C++ embedder (`//metal:runtime_gil_free_test`, anything linking
//    this dylib directly) from silently getting the fast, inaccurate path.
//
// WHEN MLX READS THEM (v0.32.5).  Since #4647 every variable set here but
// MLX_METAL_GPU_ARCH goes through `mlx::core::config::get`, which reads the
// environment once per name, at that name's FIRST lookup, and keeps the value
// for the process: MLX_MAX_OPS_PER_BUFFER / MLX_MAX_MB_PER_BUFFER (and the
// fork's MLX_MAX_MB_TRANSIENT_ONLY) at the first `CommandEncoder::
// needs_commit`, after the first GPU primitive an eval encodes;
// MLX_ENABLE_TF32 at the first matmul / quantized-matmul / attention routing
// decision.  MLX_METAL_GPU_ARCH is still a function-local static, read when
// MLX builds its Metal device.  All of those happen at an `mx::` call inside
// this plugin, after this static initializer has run (dyld runs libmlx's
// initializers before ours, and none of them reads a configuration), so it
// lands early enough; a later setenv is ignored, as before.
// `config::update` / `scoped_update` could now change them at run time;
// nothing here does.  For a variable left UNSET, vanilla v0.32.5's
// `config::get` keeps the first caller's default for every later caller
// (it matters where the default depends on the call: MLX_SDPA_PAD_HEAD_DIM,
// long unmasked attention); the vendored fork (series 27,
// config-default-per-call) returns each call's own default.  None of the
// variables set here has a call-dependent default.
// For the command-buffer budgets `overwrite = 0` (Python's
// `os.environ.setdefault`): a value the user exported still wins -- tests
// and A/B probes set them on purpose.  The precision variables do NOT work
// that way since 2026-11-30: `ApplyMatmulPrecision` below.
// METALJAX_MATMUL_PRECISION is THE switch between exact f32 and the neural
// accelerators' f32 path; MLX_ENABLE_TF32 / MLX_METAL_GPU_ARCH are details
// of the current engine, not an interface (Oleg, 2026-11-30: "the fact that
// we are using MLX is an implementation detail").  The same rule as the
// loader's `_apply_matmul_precision` (src/jax_plugins/metal/__init__.py),
// which normally runs first and leaves nothing for this to change:
//   high (unset / unrecognised): MLX_ENABLE_TF32=0, overriding an export;
//   highest: MLX_METAL_GPU_ARCH=applegpu_g16g and MLX_ENABLE_TF32=0, both
//            overriding exports;
//   default: MLX_ENABLE_TF32=1 unless exported (MLX's own behaviour).
// METALJAX_PRECISION_APPLIED ("<pid>:K=V,...", the two precision variables)
// records what METALJAX wrote (this process, plus an ancestor's entries still
// unchanged), never a user's export: a value equal to the record was set by
// metaljax, so overriding it is silent.  Nothing is ever erased: an
// inherited value stricter than the mode asks for is kept, with one note.
// The override is process-wide (any other MLX loaded into the process sees
// it).
// An exported value that DISAGREES with the mode is overridden with one
// line on stderr -- here only when no loader handled it (a C++ embedder);
// under the loader the user got its `logging` warning instead.
void ApplyMatmulPrecision() {
  const char* mode_env = std::getenv("METALJAX_MATMUL_PRECISION");
  std::string mode = mode_env ? mode_env : "high";
  if (mode != "highest" && mode != "default") mode = "high";
  static constexpr const char* kVars[] = {"MLX_ENABLE_TF32",
                                          "MLX_METAL_GPU_ARCH"};
  // "<pid>:K=V,..." -- what METALJAX wrote (this process, or an ancestor's
  // entries still unchanged).  A record without "<pid>:" is ignored; only
  // the two precision variables are read; it decides only whether to warn
  // or note: nothing is ever erased.
  std::map<std::string, std::string> recorded;
  bool own_record = false;
  if (const char* rec = std::getenv("METALJAX_PRECISION_APPLIED")) {
    absl::string_view r(rec);
    const size_t colon = r.find(':');
    if (colon != absl::string_view::npos) {
      own_record = r.substr(0, colon) == absl::StrCat(::getpid());
      r.remove_prefix(colon + 1);
      for (absl::string_view kv : absl::StrSplit(r, ',')) {
        const size_t eq = kv.find('=');
        if (eq == absl::string_view::npos) continue;
        const std::string k(kv.substr(0, eq));
        if (k == kVars[0] || k == kVars[1])
          recorded[k] = std::string(kv.substr(eq + 1));
      }
    }
  }
  auto from_metaljax = [&](const std::string& k) {
    const char* v = std::getenv(k.c_str());
    auto it = recorded.find(k);
    return v != nullptr && it != recorded.end() && it->second == v;
  };
  std::map<std::string, std::string> applied;
  if (mode == "default") {
    if (std::getenv("MLX_ENABLE_TF32") == nullptr)
      applied["MLX_ENABLE_TF32"] = "1";
  } else {
    applied["MLX_ENABLE_TF32"] = "0";
    if (mode == "highest") applied["MLX_METAL_GPU_ARCH"] = "applegpu_g16g";
  }
  // Notes (a stricter value inherited from a metaljax ancestor, kept) are
  // the loader's when it ran in this process (the record is then ours).
  if (!own_record) {
    if (mode == "default" && !applied.count("MLX_ENABLE_TF32") &&
        from_metaljax("MLX_ENABLE_TF32") &&
        std::atoi(std::getenv("MLX_ENABLE_TF32")) == 0) {
      std::fprintf(stderr,
                   "metaljax: note: keeping MLX_ENABLE_TF32=%s inherited from "
                   "a metaljax parent process: under "
                   "METALJAX_MATMUL_PRECISION=default f32 matmuls still stay "
                   "off the neural accelerators (exact, slower). Unset "
                   "MLX_ENABLE_TF32 in this process's environment for MLX's "
                   "default.\n",
                   std::getenv("MLX_ENABLE_TF32"));
    }
    if (mode != "highest" && from_metaljax("MLX_METAL_GPU_ARCH")) {
      std::fprintf(stderr,
                   "metaljax: note: keeping MLX_METAL_GPU_ARCH=%s inherited "
                   "from a metaljax parent process "
                   "(METALJAX_MATMUL_PRECISION=highest there): under =%s bf16 "
                   "/ f16 / quantized matmuls also stay off the neural "
                   "accelerators (slower). Unset MLX_METAL_GPU_ARCH in this "
                   "process's environment for this mode's kernels.\n",
                   std::getenv("MLX_METAL_GPU_ARCH"), mode.c_str());
    }
  }
  for (const auto& [k, v] : applied) {
    const char* user = std::getenv(k.c_str());
    const bool same =
        user == nullptr || from_metaljax(k) ||
        (k == "MLX_ENABLE_TF32" ? std::atoi(user) == std::atoi(v.c_str())
                                : v == user);
    if (!same) {
      std::fprintf(stderr,
                   "metaljax: ignoring %s=%s: METALJAX_MATMUL_PRECISION=%s "
                   "sets %s=%s (f32 matmuls %s), for this whole process -- "
                   "any other MLX loaded into it too. MLX_* variables are not "
                   "a metaljax interface; use METALJAX_MATMUL_PRECISION="
                   "default for MLX's faster, less precise f32 path, or "
                   "=highest for no accelerator kernels.\n",
                   k.c_str(), user, mode.c_str(), k.c_str(), v.c_str(),
                   mode == "highest" ? "with no accelerator kernels"
                                     : "exact, off the neural accelerators");
    }
  }
  std::map<std::string, std::string> record;
  for (const auto& [k, v] : recorded)
    if (!applied.count(k) && from_metaljax(k)) record[k] = v;
  for (const auto& [k, v] : applied) {
    ::setenv(k.c_str(), v.c_str(), /*overwrite=*/1);
    record[k] = v;
  }
  std::string text = absl::StrCat(::getpid(), ":");
  bool first = true;
  for (const auto& [k, v] : record) {
    absl::StrAppend(&text, first ? "" : ",", k, "=", v);
    first = false;
  }
  ::setenv("METALJAX_PRECISION_APPLIED", text.c_str(), /*overwrite=*/1);
}

[[maybe_unused]] const bool kMlxEnvPinned = [] {
  // METALJAX_MLX_COMPILE_MODE=no_fuse|no_simplify|disabled: MLX's own compiler
  // mode, which has no environment variable of its own (`MLX_DISABLE_COMPILE`
  // is all it reads).  A diagnostic, not a setting -- but the one that
  // ATTRIBUTES a compiled-vs-eager divergence to MLX's kernel FUSION rather
  // than to this tape, which is how the tracked-open sparse `spdot_general`
  // pair was placed (`no_fuse` makes both rows pass; see the notes).
  if (const char* m = std::getenv("METALJAX_MLX_COMPILE_MODE")) {
    const std::string v(m);
    if (v == "no_fuse") {
      mx::set_compile_mode(mx::CompileMode::no_fuse);
    } else if (v == "no_simplify") {
      mx::set_compile_mode(mx::CompileMode::no_simplify);
    } else if (v == "disabled") {
      mx::set_compile_mode(mx::CompileMode::disabled);
    }
  }
  ::setenv("MLX_MAX_OPS_PER_BUFFER", "800", /*overwrite=*/0);
  ::setenv("MLX_MAX_MB_PER_BUFFER", "512", /*overwrite=*/0);
  // METALJAX_CBUF_BYTES=transient|inputs (default `inputs`): WHICH bytes the
  // 512 MB budget above counts.
  //
  // MLX charges the budget for each distinct INPUT a command buffer reads
  // (`CommandEncoder::set_input_array` adds the whole `data_size()`), so a
  // program with big RESIDENT weights ends a command buffer at every weight
  // read.  Row 10 (DeepSeek-V2-Lite decode) spends 52 of its 149 command
  // buffers per token on exactly that: the routed-expert slab is 9.6 GB, so
  // each routed `gather_mm` trips the budget on its own and two of the 149
  // buffers per layer hold a single dot (~0.59 ms/token of device idle plus
  // per-buffer overhead) -- for memory that was resident before the buffer
  // opened and is still resident after it completes.
  //
  // `transient` switches the vendored MLX (fork branch
  // `fix/transient-byte-cadence`) to charging the budget for what a command
  // buffer ALLOCATES -- the arrays it writes -- which is the quantity the
  // 512 was chosen to bound: how much UNPAGEABLE transient intermediate one
  // in-flight command buffer is responsible for.  The bound on transients is
  // identical under both modes; what goes away is splitting on inputs the
  // buffer neither allocates nor frees.
  //
  // WHY THE DEFAULT IS STILL `inputs`.  512 is a NO-PANIC number (a 2048
  // budget kernel-panicked the machine at an LLM checkpoint load, the
  // wired-memory class: notes/mlx-command-buffer-split.md, panic #4), and
  // moving what it counts changes which programs it stops --
  // upward for anything that reads more than it writes.  That is Oleg's
  // call, not this file's, and it wants the cadence canary battery
  // (~/.cache/metaljax-bench/logs/row11-overlap/) plus the big-model rows
  // re-run before it flips.  Until then this is an A/B knob.
  if (const char* b = std::getenv("METALJAX_CBUF_BYTES")) {
    if (std::string(b) == "transient") {
      ::setenv("MLX_MAX_MB_TRANSIENT_ONLY", "1", /*overwrite=*/0);
    }
  }
  ApplyMatmulPrecision();
  return true;
}();

// The default footprint target: the share of THIS machine's memory an eager
// MAIN may push the process to before its buffer pool is trimmed (P27,
// notes/cpp-p27-flush-pressure.md).  A fraction rather than a constant
// because the number it qualifies is a footprint, which only means anything
// against the memory the machine has -- 3/8 of 128 GB = 48 GB here, which is
// what the ladder was measured at: the maxtext training row's ~26 GB pool
// sits inside it with its 18.6 GB live set (bound 29 GB, 0 trims, 464
// ms/step), and it leaves 22 GB of headroom under that row's own 70 GB-class
// guards for the load transients no flush cadence controls.
// METALJAX_FLUSH_FOOTPRINT_MB overrides it; 0 disables the pressure half,
// leaving the main gate and the cap.
int64_t DefaultFootprintMb() {
  uint64_t mem = 0;
  size_t len = sizeof(mem);
  if (sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) != 0 || mem == 0)
    return 49152;                       // 48 GB: the 128 GB machine's share
  return static_cast<int64_t>((mem >> 20) * 3 / 8);
}

void ConfigureFromEnv() {
  const int64_t flush_mb = EnvInt("METALJAX_EAGER_FLUSH_MB", 1024);
  configure(
      /*eager_flush_bytes=*/std::max<int64_t>(flush_mb, 0) * (int64_t{1} << 20),
      /*flush_sync_every=*/EnvInt("METALJAX_EAGER_FLUSH_SYNC", 1),
      // The CAP on the flush-point trim, and the three numbers that decide
      // how much of it a given flush may spend (runtime.cc `flush_bound`).
      // P25 shipped the cap alone at 2048 MB and measured what the rest of
      // the range is worth: 32768 is where the maxtext training row reaches
      // its 0.11.3 anchor (464 vs 834 ms/step), and the other two are what
      // make it safe to raise -- the LoRA row, which guard-killed at 68 GB
      // when 32768 was handed to every program, keeps the 2048 MB floor
      // through its load, because the load's flushes belong to programs that
      // never become eager mains and because its live set has spent the
      // footprint target by the time they would.
      /*flush_clear_bytes=*/EnvInt("METALJAX_FLUSH_CLEAR_MB", 32768) *
          (int64_t{1} << 20),
      /*flush_footprint_bytes=*/
      EnvInt("METALJAX_FLUSH_FOOTPRINT_MB", DefaultFootprintMb()) *
          (int64_t{1} << 20),
      /*flush_floor_bytes=*/EnvInt("METALJAX_FLUSH_FLOOR_MB", 2048) *
          (int64_t{1} << 20),
      /*flush_main_flushes=*/EnvInt("METALJAX_FLUSH_MAIN_FLUSHES", 8),
      // ...and the third rule, the BENEFIT gate (P28): a program may keep
      // this many times the live-set swing it has demonstrated. 2 because a
      // flush point lands at an arbitrary phase of the program's allocation
      // cycle, so the swing between two of them understates it -- measured,
      // the maxtext training row's pool peaks at 1.58 swings. 0 restores
      // P27's two-rule bound, which is what the two maxtext DECODE rows were
      // guard-killed by: past the gate, footprint to spare, and 14 GB of
      // freed checkpoint weights standing in a pool nothing ever reads.
      /*flush_earn_mult=*/EnvInt("METALJAX_FLUSH_EARN_MULT", 2),
      /*loop_clear_cost=*/EnvInt("METALJAX_LOOP_CLEAR_COST", 500000),
      // METALJAX_INGEST_CLEAR_MB is this plugin's own (there is no Stage 1
      // module to copy it from): the reclamation cadence of the TRANSFER
      // path, in megabytes of device memory taken in, 0 to disable. The
      // default is the number the bench harness has been giving Stage 1's
      // big loads all along --
      // scripts/model_bench/adapter_keras_extra.py's BENCH_STREAM_CLEAR_GB=8
      // -- because a plugin cannot depend on its embedder for it. See
      // runtime.cc `ingest_account` for what it does and does not reclaim.
      /*ingest_clear_bytes=*/EnvInt("METALJAX_INGEST_CLEAR_MB", 8192) *
          (int64_t{1} << 20),
      /*while_pipeline=*/EnvInt("METALJAX_WHILE_PIPELINE", 1),
      /*chunk_inflight=*/EnvInt("METALJAX_CHUNK_INFLIGHT", 4),
      // B4 (gap-rows item 8): submit iteration t+1 of a pipelined dynamic
      // while before t's condition is read; the copy cap is per step, in
      // MB of carries the speculation cannot write in place.
      /*while_submit_ahead=*/EnvInt("METALJAX_WHILE_SUBMIT_AHEAD", 1),
      /*while_ahead_copy_bytes=*/EnvInt("METALJAX_WHILE_AHEAD_COPY_MB", 128) *
          (int64_t{1} << 20),
      // The loop IN-FLIGHT budget (control.cc `LoopWindow`): the device
      // bytes a loop's submitted-but-unfinished iterations may hold before
      // the host waits for the oldest.  0 restores the op-count cadence
      // alone.
      /*loop_inflight_bytes=*/
      std::max<int64_t>(EnvInt("METALJAX_LOOP_INFLIGHT_MB", 1024), 0) *
          (int64_t{1} << 20),
      /*debug=*/EnvFlag("METALJAX_DEBUG"),
      /*memdbg=*/EnvFlag("METALJAX_MEMDBG"));

  // The memory governor (runtime/memory.cc), whose knobs are this plugin's
  // own -- Stage 1 has none, and every default here is a FRACTION of this
  // machine's memory rather than a constant.
  //
  //  * the budget and the ceiling are the two hard lines. 3/4 of hw.memsize
  //    (96 GB here) sits under the bench guard's own GUARD_SYS_GB=100 on
  //    purpose: the governor must act while the guard is still watching, so
  //    that a governor failure is a guard kill and not a machine wedge.
  //  * the free floor is the SOFT line, and it is the panic signature: at
  //    both wedges the machine's free list was drained while its page cache
  //    held tens of GB and every metaljax number looked healthy. 1/16 of
  //    memory (8 GB) is where a load starts being paced instead of refused.
  //  * the pace, 1 GB/s, is a SAFETY VALVE rather than the mechanism, and
  //    the numbers say why: panic #7's load filled at 1.2 GB/s and panic #9's
  //    was already externally throttled to 0.30 GB/s, so no rate is "the"
  //    safe one.  What it buys is a reclaimer that is not racing a streamer
  //    while the free list is on the floor, and it engages only there; the
  //    page-cache discipline above is what keeps the free list off the floor
  //    in the first place.
  //  * the advise threshold is the page-cache discipline's: a range smaller
  //    than this is not worth a syscall, and a checkpoint tensor is never
  //    that small.
  const int64_t mem = machine_memory();
  const int64_t mem_mb = mem > 0 ? (mem >> 20) : 131072;
  configure_governor(
      /*on=*/EnvInt("METALJAX_MEM_GOVERNOR", 1) != 0,
      /*budget_bytes=*/EnvInt("METALJAX_MEM_BUDGET_MB", mem_mb * 3 / 4) *
          (int64_t{1} << 20),
      /*sys_bytes=*/EnvInt("METALJAX_MEM_SYS_MB", mem_mb * 3 / 4) *
          (int64_t{1} << 20),
      /*free_floor_bytes=*/EnvInt("METALJAX_MEM_FREE_FLOOR_MB", mem_mb / 16) *
          (int64_t{1} << 20),
      /*stall_ms=*/EnvInt("METALJAX_MEM_STALL_MS", 5000),
      /*sample_us=*/EnvInt("METALJAX_MEM_SAMPLE_US", 20000),
      /*advise_min_bytes=*/EnvInt("METALJAX_INGEST_ADVISE_KB", 1024) *
          (int64_t{1} << 10),
      // ...and the sweep's own threshold: the smallest mapping worth
      // invalidating.  64 MB is above every resource file a framework maps
      // and far below a checkpoint shard (2-5 GB).  0 turns the sweep off,
      // which is the control arm the ingest test runs.
      /*sweep_min_bytes=*/EnvInt("METALJAX_INGEST_SWEEP_MB", 64) *
          (int64_t{1} << 20),
      /*throttle_kbps=*/EnvInt("METALJAX_MEM_THROTTLE_KBPS", 1024 * 1024));

  // The host-transfer staging pool (runtime/stage_pool.h): where a
  // transfer's staging block comes from at and above the threshold, and how
  // much it keeps for the next transfer of a size it fits.  The governor sees
  // all of it and unmaps it at its hard line and squeeze, and the pool gives
  // it back on its own after the idle limit and under system memory
  // pressure, so the bounds are about what a process keeps while it works,
  // not about safety.
  //  * the threshold, 2048 KB, is where macOS's allocator starts keeping
  //    freed blocks in its huge cache (xzone, 2 MiB): under it malloc's own
  //    reuse costs the footprint little and is left as it was.
  //  * the byte cap, 4096 MB, is the largest block that allocator's cache
  //    keeps (UINT32_MAX), so a put-then-delete loop over one size up to
  //    4 GB still reuses its block.  A loop whose arrays together exceed the
  //    cap does not: six 1 GB arrays put and deleted per round pay 1.75x
  //    (the allocator kept up to 64 blocks of any size up to 4 GB, with no
  //    byte cap).  0 turns the pool off: every staging block comes from
  //    malloc, as through 0.12.0a1 -- the switch for staging blocks that
  //    MallocLargeCache=0 is for the allocator (the pool does not read that
  //    variable).
  //  * the entry cap, 64, is the allocator's own count, so a loop over up to
  //    64 distinct sizes still reuses its blocks (at 16, a loop over 20
  //    sizes missed on every put: 2.9x).  Searching it is one pass over at
  //    most 64 entries per transfer of 2 MiB or more.
  //  * the idle limit, 10000 ms: a block not reused for that long is
  //    unmapped, so a process that stops transferring gives the pool back
  //    (the allocator's blocks went back when the kernel trimmed them:
  //    15-20 s into light activity, never in a fully idle process).  A
  //    transfer that comes later than that maps a fresh block, which costs
  //    it about 33 ms a GB -- under 0.4 % of the 10 s it waited.  0 keeps
  //    blocks however long they sit.
  // Measurements: notes/staging-pool-2026-11.md.
  configure_stage_pool(
      /*min_bytes=*/EnvInt("METALJAX_STAGE_POOL_MIN_KB", 2048) *
          (int64_t{1} << 10),
      /*max_bytes=*/EnvInt("METALJAX_STAGE_POOL_MB", 4096) *
          (int64_t{1} << 20),
      /*max_entries=*/EnvInt("METALJAX_STAGE_POOL_ENTRIES", 64),
      /*idle_ms=*/EnvInt("METALJAX_STAGE_POOL_IDLE_MS", 10000));
}

}  // namespace

// ------------------------------------------------------------- description

MetalDeviceDescription::MetalDeviceDescription(int id, int process_index)
    : id_(id),
      process_index_(process_index),
      debug_string_(absl::StrFormat("MetalDevice(id=%d)", id)),
      to_string_(absl::StrFormat("MetalDevice(id=%d)", id)) {
  memory_space_ptrs_.push_back(&memory_space_);
  memory_space_ptrs_.push_back(&host_memory_space_);
}

// ------------------------------------------------------------ memory space

MetalMemorySpace::MetalMemorySpace(xla::PjRtClient* client, int id,
                                   absl::string_view kind, int kind_id)
    : client_(client),
      id_(id),
      kind_(kind),
      kind_id_(kind_id),
      debug_string_(absl::StrFormat("MetalMemory(id=%d, kind=%s)", id, kind)),
      // PJRT C API 0.118's PJRT_Memory.local_device_id / memory_kind_id: the
      // one device (local id 0) and this space's own kind id (1 for
      // pinned_host).  Nothing in jaxlib reads them at XLA 97b8433b (only the
      // stream-executor client fills and reads its own); published right so a
      // later reader is not handed -1 / 0.
      capi_delegator_(this, /*local_device_id=*/0, kind_id) {}

absl::Span<xla::PjRtDevice* const> MetalMemorySpace::devices() const {
  return client_->devices();
}

// ------------------------------------------------------------------ device

MetalDevice::MetalDevice(xla::PjRtClient* client, int id, int process_index)
    : client_(client), description_(id, process_index) {}

absl::Status MetalDevice::TransferToInfeed(const xla::LiteralSlice& literal) {
  return absl::UnimplementedError("metaljax does not support infeed.");
}

absl::Status MetalDevice::TransferFromOutfeed(
    xla::MutableBorrowingLiteral literal) {
  return absl::UnimplementedError("metaljax does not support outfeed.");
}

absl::Span<xla::PjRtMemorySpace* const> MetalDevice::memory_spaces() const {
  return client_->memory_spaces();
}

absl::StatusOr<xla::PjRtMemorySpace*> MetalDevice::default_memory_space()
    const {
  absl::Span<xla::PjRtMemorySpace* const> spaces = client_->memory_spaces();
  if (spaces.empty()) {
    return absl::InternalError("metaljax: device has no memory space.");
  }
  return spaces.front();
}

absl::StatusOr<xla::PjRtMemorySpace*> MetalDevice::memory_space_by_kind(
    absl::string_view memory_space_kind) const {
  for (xla::PjRtMemorySpace* space : client_->memory_spaces()) {
    if (space->kind() == memory_space_kind) {
      return space;
    }
  }
  return absl::InvalidArgumentError(
      absl::StrCat("metaljax: no memory space of kind ", memory_space_kind));
}

// ------------------------------------------------------------------ client

MetalClient::MetalClient() {
  // Once, here: the client is built when jax first asks for the platform, and
  // every execute in the process runs under these cadences.
  ConfigureFromEnv();
  // One GPU; multi-device is out of scope.  Two memory SPACES over the one
  // unified pool: the default "device", and "pinned_host" for the placements
  // jax spells (see metal_names.h -- same physics, honest metadata).  Order
  // matters: `default_memory_space` is the first.
  owned_memory_spaces_.push_back(std::make_unique<MetalMemorySpace>(
      this, /*id=*/0, kMemoryKind, /*kind_id=*/0));
  owned_memory_spaces_.push_back(std::make_unique<MetalMemorySpace>(
      this, /*id=*/1, kHostMemoryKind, /*kind_id=*/1));
  owned_devices_.push_back(
      std::make_unique<MetalDevice>(this, /*id=*/0, /*process_index=*/0));
  for (auto& space : owned_memory_spaces_) {
    memory_spaces_.push_back(space.get());
  }
  for (auto& device : owned_devices_) {
    devices_.push_back(device.get());
  }
}

xla::PjRtPlatformId MetalClient::platform_id() const {
  static const uint64_t kId = tsl::Fingerprint64(kPlatformName);
  return kId;
}

absl::StatusOr<xla::PjRtDevice*> MetalClient::LookupDevice(
    xla::GlobalDeviceId global_device_id) const {
  for (xla::PjRtDevice* device : devices_) {
    if (device->global_device_id() == global_device_id) {
      return device;
    }
  }
  return absl::InvalidArgumentError(absl::StrCat(
      "metaljax: no device with global id ", global_device_id.value()));
}

absl::StatusOr<xla::PjRtDevice*> MetalClient::LookupAddressableDevice(
    xla::LocalDeviceId local_device_id) const {
  for (xla::PjRtDevice* device : devices_) {
    if (device->local_device_id() == local_device_id) {
      return device;
    }
  }
  return absl::InvalidArgumentError(absl::StrCat(
      "metaljax: no addressable device with local id ",
      local_device_id.value()));
}

namespace {

// The odometer behind `StridedGather`: `runs` blocks of `run_bytes` each,
// one per step of an odometer over the `outer` (leading) dims, packed back
// to back into `dst`.  `kRun` is the run length when it is a compile-time
// constant (an element gather: the copy is then one load and one store) and
// 0 for a variable one.  The offset is carried, not recomputed: a step adds
// the stride of the dim it advances, a wrap takes that dim's whole extent
// back off.
template <size_t kRun>
void GatherRuns(const char* base, char* dst, absl::Span<int64_t const> dims,
                absl::Span<int64_t const> strides, size_t outer, int64_t runs,
                size_t run_bytes) {
  const size_t len = kRun != 0 ? kRun : run_bytes;
  std::vector<int64_t> idx(outer, 0);
  int64_t off = 0;
  for (int64_t n = 0; n < runs; n++) {
    std::memcpy(dst + n * len, base + off, len);
    for (size_t i = outer; i-- > 0;) {
      if (++idx[i] < dims[i]) {
        off += strides[i];
        break;
      }
      off -= (dims[i] - 1) * strides[i];
      idx[i] = 0;
    }
  }
}

// Gather a strided host view into contiguous wire-format storage, in RUNS
// (the retired native/ engine's element-at-a-time `strided_gather` was the
// model, and this function's shape until jax 0.12): the innermost dims
// whose strides are already dense (a size-1 dim's stride is irrelevant)
// collapse into one block, copied with one memcpy, and only the outer dims
// step an odometer (`GatherRuns`).  A dense row-major view -- what jax hands
// over for almost every host array, explicit byte strides included -- is ONE
// run, i.e. one memcpy; a row slice is a memcpy per row; only a view whose
// innermost dim is itself strided (a transposed or `[:, ::2]` view) copies
// element by element.  The element loop used to run for every transfer
// (4 MB of f32 in ~2.4 ms, of int8 in ~7.5 ms, now ~0.09 ms for both), and
// its speed moved +-5 % with code placement between builds whose loop was
// byte-identical (logs/jax0120/layouts/timing/ab.jsonl,
// layouts/round3/timing/ab.jsonl).  `base` may sit in the MIDDLE of the host
// allocation -- a flipped numpy view has negative strides and its logical
// [0,...,0] is not its lowest address -- which the runs handle like any
// other stride.  Returns the run length in bytes (== the whole transfer for
// a dense view).
size_t StridedGather(const char* base, char* dst,
                     absl::Span<int64_t const> dims,
                     absl::Span<int64_t const> strides, size_t item) {
  // The dense suffix: dims [outer, rank) form one contiguous block.
  size_t outer = dims.size();
  int64_t block = static_cast<int64_t>(item);
  while (outer > 0) {
    const size_t d = outer - 1;
    if (dims[d] != 1 && strides[d] != block) break;
    block *= dims[d];
    outer--;
  }
  int64_t runs = 1;
  for (size_t i = 0; i < outer; i++) runs *= dims[i];
  const size_t run_bytes = static_cast<size_t>(block);
  if (outer == 0) {
    std::memcpy(dst, base, run_bytes);
    return run_bytes;
  }
  switch (run_bytes) {
    case 1: GatherRuns<1>(base, dst, dims, strides, outer, runs, 1); break;
    case 2: GatherRuns<2>(base, dst, dims, strides, outer, runs, 2); break;
    case 4: GatherRuns<4>(base, dst, dims, strides, outer, runs, 4); break;
    case 8: GatherRuns<8>(base, dst, dims, strides, outer, runs, 8); break;
    default:
      GatherRuns<0>(base, dst, dims, strides, outer, runs, run_bytes);
      break;
  }
  return run_bytes;
}

// A caller's layout as this backend can honour it: a dense PERMUTATION of a
// rank-`rank` value's dims, kept as metadata (MetalBuffer::Physical lays the
// bytes out that way when they leave as bytes).  The shared reader
// (metal_lowering.h DensePermutationLayout), so a device_put buffer and a
// program's `mhlo.layout_mode` always agree -- nullopt for the default
// row-major order, a sub-byte E(bits) normalized away, and what has no
// dense-permutation meaning declined by name.  A memory space spelled inside
// the layout is placement, which the caller's memory space already says, so
// the host and default spaces are accepted and dropped -- PjRtLayout drops
// it too -- and any other declines.
absl::StatusOr<std::optional<xla::Layout>> DenseLayout(
    const xla::Layout& requested, size_t rank, absl::string_view what) {
  absl::StatusOr<std::optional<xla::Layout>> dense =
      DensePermutationLayout(requested, rank, /*host_space_ok=*/true);
  if (!dense.ok()) {
    return absl::UnimplementedError(absl::StrCat(
        "metaljax-native: a ", what, " of ", requested.ToString(),
        " for a rank-", rank, " value (", dense.status().message(), ")"));
  }
  return dense;
}

// Layouts given in the COMPILE OPTIONS rather than the module -- what a PJRT
// caller that is not jax uses: `CompileOptions.argument_layouts` and
// `ExecutableBuildOptions.result_layout`.  XLA:CPU's rule, followed exactly
// (cpu_client.cc SetupMlirCompilation): argument layouts given means the
// compile-option path -- every parameter takes its given layout (default
// where a shape has none), the result takes `result_layout` if set and the
// default otherwise, and the module's `mhlo.layout_mode`s are ignored.
// Without argument layouts the module decides and `result_layout` is
// overwritten by its layout modes (LayoutModesToXla), so it is ignored here
// too.  Same dense-permutation rule as everywhere else.
absl::Status ApplyCompileOptionLayouts(const xla::CompileOptions& options,
                                       LoweredProgram& lowered) {
  if (!options.argument_layouts.has_value()) return absl::OkStatus();
  auto apply = [](const xla::Shape& given, ValueSpec& spec,
                  absl::string_view what) -> absl::Status {
    if (spec.type == xla::TOKEN) return absl::OkStatus();
    if (!given.IsArray() || given.element_type() != spec.type ||
        !absl::c_equal(given.dimensions(), spec.dims)) {
      return absl::InvalidArgumentError(absl::StrCat(
          "metaljax-native: the compile options give ", what, " the shape ",
          xla::ShapeUtil::HumanStringWithLayout(given), ", the program has ",
          xla::ShapeUtil::HumanString(spec.shape())));
    }
    spec.layout.reset();
    if (!given.has_layout()) return absl::OkStatus();
    ASSIGN_OR_RETURN(spec.layout,
                     DenseLayout(given.layout(), spec.dims.size(),
                                 absl::StrCat(what, " layout")));
    return absl::OkStatus();
  };
  const std::vector<xla::Shape>& args = *options.argument_layouts;
  if (args.size() != lowered.parameters.size()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "CompileOptions specify %d argument layouts, but computation has %d "
        "arguments",
        args.size(), lowered.parameters.size()));
  }
  for (size_t i = 0; i < args.size(); i++)
    RETURN_IF_ERROR(apply(args[i], lowered.parameters[i],
                          absl::StrCat("argument ", i)));
  for (ValueSpec& r : lowered.results) r.layout.reset();
  const xla::Shape* result =
      options.executable_build_options.result_layout();
  if (result == nullptr) return absl::OkStatus();
  // The program's result is the TUPLE of main's results (GetOutputShapes);
  // a lone array names a single result.
  if (result->IsTuple()) {
    if (result->tuple_shapes().size() != lowered.results.size()) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "metaljax-native: the compile options' result layout has %d "
          "elements, the program has %d results",
          result->tuple_shapes().size(), lowered.results.size()));
    }
    for (size_t j = 0; j < lowered.results.size(); j++)
      RETURN_IF_ERROR(apply(result->tuple_shapes(j), lowered.results[j],
                            absl::StrCat("result ", j)));
    return absl::OkStatus();
  }
  if (lowered.results.size() != 1) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "metaljax-native: the compile options' result layout is one array, "
        "the program has %d results",
        lowered.results.size()));
  }
  return apply(*result, lowered.results[0], "result 0");
}

// The staging block this thread is handing MLX's alien-buffer constructor
// right now, and whether the constructor already released it -- through
// the deleter `ReleaseStage` makes -- before it threw
// (BufferFromHostBuffer, "WHO OWNS THE STAGING BLOCK").  The deleter runs
// on whatever thread drops the array's last reference, later; only a
// release of the block in flight on THIS thread, inside the constructor, is
// noted.
thread_local void* t_stage_in_flight = nullptr;
thread_local bool t_stage_freed = false;

// The deleter a transfer's array is given: its staging block goes back to
// where it came from -- the staging pool for a mapped block, which keeps it
// for the next transfer of its size within the pool's bounds, `free` for a
// malloc'd one (runtime/stage_pool.h `stage_return`).  It carries the block
// by value, `touched` (the bytes written into it) and `used` (the array's
// bytes) included, so the pool knows how much of it a reuse finds resident
// and what it counted as the array's.
std::function<void(void*)> ReleaseStage(const StageBlock& block) {
  return [block](void* p) {
    if (p == t_stage_in_flight) t_stage_freed = true;
    stage_return(block);
  };
}

}  // namespace

absl::StatusOr<std::unique_ptr<xla::PjRtBuffer>>
MetalClient::BufferFromHostBuffer(
    const void* data, xla::PrimitiveType type, absl::Span<int64_t const> dims,
    std::optional<absl::Span<int64_t const>> byte_strides,
    HostBufferSemantics host_buffer_semantics,
    absl::AnyInvocable<void() &&> on_done_with_host_buffer,
    xla::PjRtMemorySpace* memory_space, const xla::Layout* device_layout) {
  std::optional<WireType> wire = WireTypeOf(type);
  if (!wire.has_value()) {
    return absl::UnimplementedError(
        absl::StrCat("metaljax-native: no host transfer for ",
                     xla::PrimitiveType_Name(type)));
  }
  // A requested DEVICE layout is honoured as metadata, like a program's
  // `mhlo.layout_mode` (metal_lowering.cc ReadLayoutMode): the bytes still
  // land as the dense row-major logical value every execute reads, and the
  // buffer reports the layout and lays its bytes out that way only when they
  // leave as bytes (MetalBuffer::Physical).
  std::optional<xla::Layout> layout;
  if (device_layout != nullptr) {
    ASSIGN_OR_RETURN(layout,
                     DenseLayout(*device_layout, dims.size(), "device layout"));
  }
  if (byte_strides.has_value() && byte_strides->size() != dims.size()) {
    return absl::InvalidArgumentError(
        "metaljax: byte_strides rank does not match dims.");
  }

  // A thread's first entry can be refused its MLX stream (metal_stream.h
  // BindThread: Metal would not make a command queue).  That is the machine
  // saying no, not a bad argument, so it runs the callback as the governor's
  // refusal and the staging failures below do -- the caller's host buffer is
  // no longer ours to read, though nothing was copied -- where an argument
  // error (above, and the dimension check below) returns without it.
  if (absl::Status bound = BindThread(); !bound.ok()) {
    if (on_done_with_host_buffer) std::move(on_done_with_host_buffer)();
    return bound;
  }
  SubmissionGuard submission = SubmissionLock();
  mx::Shape shape;
  shape.reserve(dims.size());
  int64_t total = 1;
  for (int64_t d : dims) {
    if (d < 0 || d > std::numeric_limits<mx::ShapeElem>::max()) {
      return absl::InvalidArgumentError(
          absl::StrCat("metaljax: dimension out of range: ", d));
    }
    shape.push_back(static_cast<mx::ShapeElem>(d));
    total *= d;
  }

  xla::PjRtMemorySpace* space =
      memory_space != nullptr ? memory_space : memory_spaces_.front();
  // THE MLX WORK, and what it throws (the no-panic contract).  Making the
  // array allocates -- the staged path's fallback copy below, `mx::zeros`'s
  // scalar -- so at Metal's live-buffer cap, or on a machine whose newBuffer
  // refuses, MLX throws; and an exception out of here crosses the PJRT C API,
  // which does not catch (jax raised a bare `RuntimeError: [malloc] Unable to
  // allocate 256 bytes.` for a 64-element device_put:
  // logs/jax0120/donfollow/p1/allocprobe.log).  So the array is made in one
  // guarded step and settled in another (metal_attempt.h `Attempted`: the
  // mapping every byte exit uses, RESOURCE_EXHAUSTED for the machine saying
  // no), because the two failures own the staging block differently -- see
  // the staged path at the end.  The callback runs exactly once on every way
  // out from here on; only the argument errors above return without it.
  //
  // The governor's admit (below) is not undone on a failure: the admitted
  // bytes over-state until the next reading, which is bookkeeping only and
  // the documented behaviour of a failed copy (program.h `governed_copy`).
  std::optional<mx::array> array;
  auto wrap = [&]() -> absl::StatusOr<std::unique_ptr<xla::PjRtBuffer>> {
    absl::Status settled = Attempted("a host transfer", [&] {
      array->eval();  // honestly ready before the buffer is handed out
      // ...and the governor told: a big transfer is read again now that it
      // is resident (runtime/memory.cc `governor_resident`, which names
      // every admit site and why this one is not `governed_copy`).
      governor_resident(static_cast<int64_t>(array->nbytes()));
      // Every transfer this plugin makes funnels through here, which is what
      // makes this the honest place to charge the ingest cadence (runtime.cc
      // `ingest_account`): the bytes counted are the ones the device is now
      // holding, after the wire has been narrowed or a grid decoded. The
      // staging block is already gone or already the array's storage by now
      // -- and there is nothing lazy left to pin it, since the eval above is
      // the one every ingest path takes.  Inside the guard with the eval:
      // the cadence clears MLX's cache and sweeps the page cache, and
      // nothing it might throw may cross the C API either.
      ingest_account(static_cast<int64_t>(array->nbytes()));
    });
    if (!settled.ok()) {
      // The array OWNS its storage by now (the staging block wrapped, or
      // already copied and freed by MLX), so dropping it is the whole
      // release -- after `Attempted` retired what the eval left encoded,
      // with the array still alive.
      array.reset();
      if (on_done_with_host_buffer) std::move(on_done_with_host_buffer)();
      return settled;
    }
    if (on_done_with_host_buffer) std::move(on_done_with_host_buffer)();
    xla::Shape buffer_shape = xla::ShapeUtil::MakeShape(type, dims);
    if (layout.has_value()) *buffer_shape.mutable_layout() = *layout;
    return std::make_unique<MetalBuffer>(this, space, devices_.front(),
                                         std::move(buffer_shape),
                                         *std::move(array));
  };

  if (data == nullptr || total == 0) {
    // Never touch a data pointer for an empty transfer: MLX 0.32 can hand out
    // null-backed zero-size buffers whose access segfaults.  `zeros` still
    // allocates (its scalar), so it can be refused like any other array.
    absl::Status made = Attempted("a host transfer", [&] {
      array.emplace(mx::zeros(shape, wire->device));
    });
    if (!made.ok()) {
      if (on_done_with_host_buffer) std::move(on_done_with_host_buffer)();
      return made;
    }
    return wrap();
  }

  // Stage into wire-format contiguous memory (gathering strides if any), then
  // narrow in place if the wire is wider than the device dtype.  The staging
  // block becomes the array's own storage -- one allocation, one copy, given
  // back by MLX's deleter when the array dies (to the staging pool, below).
  // Ingest COPIES: PJRT only guarantees the host memory for the duration of
  // this call.
  const size_t item = wire->host_item;
  const size_t nbytes = static_cast<size_t>(total) * item;
  // The governor gate (the no-panic contract, runtime/memory.cc): a model
  // load is thousands of these and nothing else, so this is where a load that
  // cannot fit has to be told so -- BEFORE the staging block is allocated,
  // while the answer is still a clean error rather than a machine under a
  // reclaim storm.  Under pressure it paces the caller here instead; past the
  // hard line it throws, and the catch below is what makes that a
  // RESOURCE_EXHAUSTED status.
  //
  // What it is asked for is the transfer's PEAK: the staging block, plus --
  // for an emulated grid, whose one-byte codes are decoded into a separate
  // f16/f32 block before the staging one is freed -- that decoded block too.
  // Admitting only the wire bytes undercounted an f8 transfer 2x for what
  // stays resident and 3x at its peak (1 byte staged + 2 decoded), which the
  // fast path's count then carried as headroom it did not have: an f8 load
  // of 16 MB pieces ended 194 MB past the budget at a long sample window
  // (logs/jax0120/ingest/review1-semantics/gov-probes.log).  The count
  // over-states afterwards (the staging block is gone once the transfer
  // returns), which only brings a sample forward.
  const size_t decoded_bytes =
      wire->emulated >= 0 ? static_cast<size_t>(total) * wire->device.size()
                          : 0;
  const int64_t peak =
      static_cast<int64_t>(nbytes) + static_cast<int64_t>(decoded_bytes);
  // THE STAGING POOL (runtime/stage_pool.h): a block of 2 MiB or more comes
  // from the plugin's own pool, which keeps the blocks of dead transfers for
  // the next transfer of their size.  A kept block is ALREADY in the
  // footprint the governor reads, so the bytes of it this transfer reuses
  // are taken off what it admits -- without that, a same-size re-put after a
  // delete was counted twice and refused under a budget it fits in
  // (notes/staging-pool-2026-11.md).  So the blocks are taken out of the
  // pool BEFORE the admit: a hard line inside it unmaps the rest of the pool
  // (memory.cc `reclaim_hard`), never a block this transfer has counted on.
  // What is new -- the block's pages never written, or a block mapped
  // below -- is admitted in full.  Under the threshold this finds nothing
  // and the admit is the whole peak, as before.
  StageBlock stage = stage_reuse(nbytes);
  StageBlock out = stage_reuse(decoded_bytes);
  const int64_t reused =
      static_cast<int64_t>(std::min(stage.touched, nbytes) +
                           std::min(out.touched, decoded_bytes));
  try {
    governor_admit(peak - reused, MemWhere::kIngest);
  } catch (const std::exception& e) {
    // Refused past a hard line: the reserved blocks are unmapped rather than
    // kept, since the process is over a line now.
    stage_drop(stage);
    stage_drop(out);
    if (on_done_with_host_buffer) std::move(on_done_with_host_buffer)();
    return absl::ResourceExhaustedError(e.what());
  }
  if (stage.ptr == nullptr) stage = stage_fresh(nbytes);
  if (stage.ptr == nullptr) {
    stage_drop(out);
    // The callback still runs: the caller's host buffer is no longer ours to
    // read whether or not we managed to copy it.
    if (on_done_with_host_buffer) std::move(on_done_with_host_buffer)();
    return absl::ResourceExhaustedError(
        absl::StrCat("metaljax: could not stage ", nbytes, " host bytes"));
  }
  stage_touch(stage, nbytes);
  const char* src = static_cast<const char*>(data);
  // Where the caller's bytes actually live: `data` and `nbytes` for a
  // contiguous transfer, and for a strided one the bounding box of the view
  // -- which starts BELOW `data` when a stride is negative (a flipped numpy
  // view's logical first element is not its lowest address; the same fact
  // `StridedGather` exists for).  jax hands this plugin explicit byte strides
  // for most host arrays, so the strided arm is not the exotic one.
  const char* span_lo = src;
  const char* span_hi = src + nbytes;
  if (byte_strides.has_value()) {
    int64_t lo = 0, hi = static_cast<int64_t>(item);
    for (size_t i = 0; i < dims.size(); i++) {
      const int64_t reach = (dims[i] - 1) * (*byte_strides)[i];
      if (reach < 0) lo += reach; else hi += reach;
    }
    span_lo = src + lo;
    span_hi = src + hi;
  }
  const size_t run_bytes =
      byte_strides.has_value()
          ? StridedGather(src, stage.ptr, dims, *byte_strides, item)
          : (std::memcpy(stage.ptr, src, nbytes), nbytes);
  if (kDebug) {
    // What tests/test_ingest.py::test_ingest_copy_shape_is_the_one_taken
    // reads: which copy shape the transfer took (one memcpy, a memcpy per
    // run, or per element).  The first `kNarrated` transfers of each shape
    // and then one line saying the rest go unsaid: a model load is thousands
    // of transfers, nearly all of one shape, and which shape that is the
    // first few already answer.
    constexpr int64_t kNarrated = 16;
    static std::atomic<int64_t> narrated[3];
    static const char* const kShapes[3] = {"one memcpy", "run gather",
                                           "element gather"};
    const int shape = run_bytes == nbytes ? 0 : run_bytes == item ? 2 : 1;
    const int64_t n = narrated[shape].fetch_add(1, std::memory_order_relaxed);
    if (n < kNarrated) {
      std::fprintf(stderr,
                   "[metaljax-native] ingest %s %zu bytes: %s (%zu-byte "
                   "runs)\n",
                   xla::PrimitiveType_Name(type).c_str(), nbytes,
                   kShapes[shape], run_bytes);
    } else if (n == kNarrated) {
      std::fprintf(stderr,
                   "[metaljax-native] ingest: further %s transfers are not "
                   "narrated\n",
                   kShapes[shape]);
    }
    std::fflush(stderr);
  }
  // The copy is made, so the caller's pages have done their job.  If they are
  // a mapped checkpoint -- which `release_page_cache` establishes from the VM
  // itself, not from anything the caller said -- hand them back now instead
  // of leaving 65 GB of consumed file pages behind a load for the reclaimer to
  // fight over under the next one.  A no-op for host buffers that are not
  // mapped files, which is every other transfer this plugin makes.
  //
  // A SPARSE view is left alone: its bounding box holds bytes this transfer
  // never read, and dropping a neighbour's cached pages to save its own is
  // not a trade this can make without knowing what the neighbour is.  Half
  // the box is the line, which every contiguous or nearly-contiguous view
  // clears.
  const int64_t span = static_cast<int64_t>(span_hi - span_lo);
  if (span > 0 && span <= 2 * static_cast<int64_t>(nbytes))
    release_page_cache(span_lo, span);
  if (wire->widen) {
    // f64 wire -> f32 device (or c128 -> c64): narrow in place.  Same
    // rounding as numpy's astype (C double->float, round-to-nearest-even).
    const double* from = reinterpret_cast<const double*>(stage.ptr);
    float* to = reinterpret_cast<float*>(stage.ptr);
    const int64_t scalars = total * wire->lanes;
    for (int64_t i = 0; i < scalars; i++) to[i] = static_cast<float>(from[i]);
  }
  if (wire->emulated >= 0) {
    // An emulated grid: the wire byte is the type's own encoding and the
    // device holds the VALUE in a wider dtype, so this is a decode and not a
    // copy.  Written straight into the storage the device will read (never
    // staged through a wider float and cast on the GPU: that would be a
    // kernel per transfer, and for float16 storage it would round twice).
    const int kind = wire->emulated;
    // The decoded block: from the pool like the staging one (reserved before
    // the admit, above, when one fit), and the array's storage from here on.
    if (out.ptr == nullptr) out = stage_fresh(decoded_bytes);
    // Every return from here on runs the callback, as the staging failure
    // above does: the caller's host buffer is not ours to read any more.
    if (out.ptr == nullptr) {
      stage_drop(stage);
      if (on_done_with_host_buffer) std::move(on_done_with_host_buffer)();
      return absl::ResourceExhaustedError("metaljax: could not stage a "
                                          "sub-byte host buffer");
    }
    stage_touch(out, decoded_bytes);
    const auto* codes = reinterpret_cast<const uint8_t*>(stage.ptr);
    const std::vector<uint32_t>* table = EmulatedDecodeTable(kind);
    if (table != nullptr) {
      // A float grid: the plugin's one decode table (metal_dtypes.h), which
      // a device-side bitcast_convert reads too -- every value exact in the
      // storage, every NaN code's payload kept, so the byte comes back out
      // as the byte that went in.  Its storage is float16, or float32 for
      // f8E8M0FNU.
      if (wire->device != mx::float32 && wire->device != mx::float16) {
        stage_return(out);
        stage_return(stage);
        if (on_done_with_host_buffer) std::move(on_done_with_host_buffer)();
        return absl::InternalError("metaljax: a narrow float grid in an "
                                   "unexpected storage dtype");
      }
      for (int64_t i = 0; i < total; i++) {
        const uint32_t bits = (*table)[codes[i]];
        if (wire->device == mx::float32) {
          reinterpret_cast<uint32_t*>(out.ptr)[i] = bits;
        } else {
          reinterpret_cast<uint16_t*>(out.ptr)[i] =
              static_cast<uint16_t>(bits);
        }
      }
    } else {
      // An integer grid: the value, in int8 or uint8.
      if (wire->device != mx::int8 && wire->device != mx::uint8) {
        stage_return(out);
        stage_return(stage);
        if (on_done_with_host_buffer) std::move(on_done_with_host_buffer)();
        return absl::InternalError("metaljax: a sub-byte integer grid in an "
                                   "unexpected storage dtype");
      }
      for (int64_t i = 0; i < total; i++) {
        const float v = EmulatedDecode(kind, codes[i]);
        if (wire->device == mx::int8) {
          reinterpret_cast<int8_t*>(out.ptr)[i] = static_cast<int8_t>(v);
        } else {
          reinterpret_cast<uint8_t*>(out.ptr)[i] = static_cast<uint8_t>(v);
        }
      }
    }
    // The one-byte codes are decoded: their block goes back to the pool (a
    // mapped one is kept for the next transfer of its size).
    stage_return(stage);
    stage = out;
    out = StageBlock();
  }
  // WHO OWNS THE STAGING BLOCK when MLX throws.  MLX's alien-buffer
  // constructor (mlx/array.cpp, `array(void*, Shape, Dtype, deleter)`, the
  // same in vendor/0.32.4 and vendor/0.32.5) first tries to wrap the block as
  // a no-copy Metal buffer (`allocator::make_buffer`, which does not check the
  // live-buffer limit -- and since #4883, v0.32.5, does not put the wrap in
  // MLX's residency sets, which changes nothing here, where no wired limit
  // is set: on macOS 26.5 the wrap takes even a small, unaligned block, and is
  // refused when the machine refuses buffers, as on 2026-11-07); refused,
  // it allocates a buffer of its own (`allocator::malloc`, which throws at
  // the limit and when newBuffer fails), copies, and only then calls the
  // deleter.  So:
  //   * the constructor threw -- `array` is still empty, and in every throw
  //     the tests reach (the fallback's malloc refused) MLX never ran the
  //     deleter: the block is ours to free (else every refused transfer
  //     leaks it);
  //   * it returned -- `array` holds the block (wrapped) or has already freed
  //     it (copied): from then on, a failure in `wrap` releases it through
  //     the array, and freeing it here too would be a double free.
  // The one throw in which MLX HAS freed the block: a bad_alloc in the
  // wrapped arm's `set_data`, making the shared record.  Since the owning
  // `allocator::Data` (#4634, vendor/0.32.4) the record's Data -- whose
  // destructor runs the deleter -- is built before that allocation, so the
  // unwind releases the wrap and frees the block (on vendor/0.32.0 the Data
  // was built inside the allocation, and a throw there freed nothing).  So
  // the deleter itself says (`ReleaseStage`: a release of the block in
  // flight on this thread), never the message.  That arm is read from
  // mlx/array.cpp and mlx/allocator.h, not reached by a test (it needs a
  // ~100-byte allocation to fail).
  //
  // "Free" above means GIVEN BACK (runtime/stage_pool.h `stage_return`): a
  // mapped block returns to the staging pool, a malloc'd one is freed.  Who
  // gives it back is unchanged by where it came from: the deleter (the
  // array's death, MLX's fallback copy, the unwind above), or this function
  // when the constructor threw without running it -- exactly once either
  // way.  A block the pool keeps is unmapped later by the pool's bounds or
  // the governor's reclaim, never by its last user.
  //
  // The block is marked as the storage of an array of the device dtype's
  // bytes (what MLX counts as the array's memory) before the deleter takes
  // its copy: whatever of the block is resident past that -- the tail of a
  // reused, longer block -- the governor's refusal then names as the pool's
  // (runtime/stage_pool.h `stage_held_bytes`), not as memory nobody holds.
  stage_wrap(stage, static_cast<size_t>(total) * wire->device.size());
  t_stage_in_flight = stage.ptr;
  t_stage_freed = false;
  absl::Status made = Attempted("a host transfer", [&] {
    array.emplace(static_cast<void*>(stage.ptr), shape, wire->device,
                  ReleaseStage(stage));
  });
  const bool freed_by_mlx = t_stage_freed;
  t_stage_in_flight = nullptr;
  if (!made.ok()) {
    if (!freed_by_mlx) stage_return(stage);
    if (on_done_with_host_buffer) std::move(on_done_with_host_buffer)();
    return made;
  }
  return wrap();
}

absl::StatusOr<std::unique_ptr<xla::PjRtLoadedExecutable>>
MetalClient::CompileAndLoad(xla::MaybeOwningMlirModule module,
                            xla::CompileOptions options) {
  // The C-API wrapper hands us a PARSED module: `stablehlo.*`, already
  // upgraded from the VHLO portable artifact, so nothing here touches
  // serialization (which the retired Stage 1 engine did by hand).
  mlir::ModuleOp mlir_module = module.mlir_module();
  if (!mlir_module) {
    return absl::InvalidArgumentError(
        "metaljax-native: CompileAndLoad received no module.");
  }
  ASSIGN_OR_RETURN(std::unique_ptr<MetalLoadedExecutable> executable,
                   CompileModule(mlir_module, std::move(options)));
  return executable;
}

absl::StatusOr<std::unique_ptr<xla::PjRtLoadedExecutable>>
MetalClient::LoadSerializedExecutable(absl::string_view serialized,
                                      std::optional<xla::CompileOptions> options,
                                      const xla::LoadOptions& load_options) {
  // Nothing is parsed before the framing, the caps, the CRC and the identity
  // have passed (metal_serialize.h, which also states the threat model: the
  // CRC detects damage, it does not authenticate -- a load compiles a program
  // supplied by whoever stored the bytes, and must do no worse than the
  // ordinary compile of it would).
  ASSIGN_OR_RETURN(SerializedParts parts,
                   DecodeExecutable(serialized, SerializationIdentity()));
  // The module FIRST: the stored options are checked against it.  The
  // context lives as long as the compile: the executable keeps no MLIR (the
  // compile writes the module back to bytecode, as for any compile).  The
  // module is bytecode (DecodeExecutable checked its magic): MLIR's text
  // parser recurses per nesting level without bound, and a crafted text
  // module crashed it.  The bytecode reader can still throw on crafted bytes
  // (LLVM's "SmallVector unable to grow"): every throw becomes a status.
  mlir::MLIRContext context;
  absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> module = [&] {
    using Result = absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>>;
    try {
      return xla::ParseMlirModuleString(parts.module, context);
    } catch (const std::exception& e) {
      return Result(absl::DataLossError(
          absl::StrCat(kLoadRefused, "its program does not parse: ", e.what())));
    } catch (...) {
      return Result(absl::DataLossError(
          absl::StrCat(kLoadRefused, "its program does not parse")));
    }
  }();
  if (!module.ok()) {
    if (absl::StartsWith(module.status().message(), kLoadRefused))
      return EscapedStatus(module.status());
    return absl::DataLossError(
        absl::StrCat(kLoadRefused, "its program does not parse: ",
                     EscapeForStatus(module.status().message())));
  }
  // A host callback binds this process: refused at load as at serialize
  // (the same exact predicate), before anything compiles it.  A blob written
  // by SerializeExecutable never has one; crafted bytes might, and the load
  // would bind the stored registry index to whatever callable this process
  // registered under it.
  if (const std::string bound = ProcessLocalCustomCall(**module);
      !bound.empty()) {
    return absl::FailedPreconditionError(absl::StrCat(
        kLoadRefused, "its program calls a host callback (custom call '",
        EscapeForStatus(bound, 256),
        "'), which binds the process that compiled it"));
  }
  if (!options.has_value()) {
    ASSIGN_OR_RETURN(ProgramRanks ranks, MainRanks(**module));
    absl::StatusOr<xla::CompileOptionsProto> proto =
        HonouredOptions(parts.options, ranks);
    if (!proto.ok()) return EscapedStatus(proto.status());
    absl::StatusOr<xla::CompileOptions> from = [&] {
      try {
        return xla::CompileOptions::FromProto(*proto);
      } catch (const std::exception& e) {
        return absl::StatusOr<xla::CompileOptions>(absl::DataLossError(
            absl::StrCat(kLoadRefused, "its compile options: ", e.what())));
      } catch (...) {
        return absl::StatusOr<xla::CompileOptions>(absl::DataLossError(
            absl::StrCat(kLoadRefused, "its compile options throw")));
      }
    }();
    if (!from.ok()) return EscapedStatus(from.status());
    options = *std::move(from);
  }
  absl::StatusOr<std::unique_ptr<MetalLoadedExecutable>> compiled = [&] {
    using Result = absl::StatusOr<std::unique_ptr<MetalLoadedExecutable>>;
    try {
      return CompileModule(**module, *std::move(options));
    } catch (const std::exception& e) {
      return Result(absl::InternalError(absl::StrCat(
          kLoadRefused, "compiling its program threw: ", e.what())));
    } catch (...) {
      return Result(absl::InternalError(
          absl::StrCat(kLoadRefused, "compiling its program threw")));
    }
  }();
  if (!compiled.ok()) return EscapedStatus(compiled.status());
  std::unique_ptr<MetalLoadedExecutable> executable = *std::move(compiled);
  if (const std::string here = executable->Signature();
      here != parts.signature) {
    return absl::FailedPreconditionError(absl::StrCat(
        kLoadRefused,
        "its program lowers to another boundary in this process than in the "
        "one that saved it (the environment differs?)\n  saved:\n",
        EscapeForStatus(parts.signature), "  here:\n",
        EscapeForStatus(here)));
  }
  return executable;
}

absl::StatusOr<std::unique_ptr<MetalLoadedExecutable>>
MetalClient::CompileModule(mlir::ModuleOp mlir_module,
                           xla::CompileOptions options) {
  // The caller's `compiler_options` (jax's `lowered.compile(compiler_options=)`)
  // are XLA debug-option overrides, and XLA validates them against the flag
  // registry -- an unknown name or an unparseable value is the caller's error,
  // reported by name.  This plugin runs none of them, but a backend that
  // accepted `{"invalid_key": ...}` in silence would be lying about what it
  // was asked to do.
  RETURN_IF_ERROR(options.ApplyAllOptionOverrides());
  const xla::ExecutableBuildOptions& build = options.executable_build_options;
  if (build.num_replicas() != 1 || build.num_partitions() != 1) {
    return absl::UnimplementedError(absl::StrCat(
        "metaljax-native: one device only, asked for ", build.num_replicas(),
        " replicas x ", build.num_partitions(), " partitions"));
  }

  // BOUND FIRST, as every entry point that touches MLX is (metal_stream.h
  // BindThread), and its refusal returned before the lowering starts.  A
  // compile is often a thread's first MLX work, and on a never-bound thread
  // the lowering's MLX work ran on MLX's lazily made default stream: a
  // thread-LOCAL one (`mx::new_stream`, in that thread's own encoder map),
  // so a lazy array the lowering kept was evaluable on that thread only (the
  // residual source of "There is no Stream(gpu, N) in current thread",
  // notes/bindthread-race-2026-11.md); and with queues refused the compile
  // asked Metal for two (the lowering's stream, then `retire_after_throw`'s
  // synchronize making another), left two dead stream entries and returned
  // INTERNAL ("lowering failed: ... Failed to make new command queue").
  // Bound, the lowering builds on the thread's cross-thread stream, and a
  // refusal is the bind's own RESOURCE_EXHAUSTED with one queue asked.  The
  // price is the bind's: a stream (and a command queue) for every thread
  // that compiles, kept for the process like every bound thread's.
  //
  // Lock order: this thread holds no plugin lock here (CompileAndLoad takes
  // the submission lock only inside each lowering, below).  A first bind
  // takes the submission lock itself and gives it back before it returns --
  // the same acquire-and-release every other entry point's bind makes --
  // and a bound thread's call is a thread_local test that takes nothing.
  // Every path that takes the submission lock binds first (or is the first
  // bind), so a thread arriving here with the lock held -- none is known: a
  // compile nested in a host callback runs with it yielded, and is bound by
  // the execute it is nested in -- would be a bound one, taking nothing; the
  // lock is recursive besides.
  RETURN_IF_ERROR(BindThread());

  // The lowering EVALUATES (the constant fold, the payloads it settles to
  // leaves, kernel probes): MLX work like any other, so it runs under the
  // submission lock like every other path that drives evaluation
  // (metal_stream.h SubmissionLock).  Without it, a compile on a thread that
  // was bound earlier looks its stream up in MLX's process-wide encoder map
  // while another thread's first `BindThread` inserts into it (the
  // 2026-11 race, notes/bindthread-race-2026-11.md).  The lowering only: the
  // collection point below must hold no plugin lock, so each lowering takes
  // the lock and gives it back.
  auto lower = [&mlir_module] {
    SubmissionGuard submission = SubmissionLock();
    return LowerModule(mlir_module);
  };
  const int64_t lowerings_before = LoweringsOnThisThread();
  absl::StatusOr<LoweredProgram> lowered_or = lower();
  if (!lowered_or.ok() && absl::IsResourceExhausted(lowered_or.status()) &&
      absl::StrContains(lowered_or.status().message(), "Resource limit")) {
    // Metal's live-buffer cap, met by the lowering's own allocations (its
    // constant payloads, the fold's evaluation): an execute recovers from it
    // by collecting the dead Python cycles that pin buffers, and so does a
    // compile -- a config sweep's per-config program compiles at its first
    // call, and the call that crosses the cap is as likely to be the compile
    // as the execute (logs/jax0120/donfollow/review3-semantics/chaos-*.out).
    // One more lowering, after a collection; the failed one's leftovers are
    // already committed and its arrays gone (LowerModule), and lowering is a
    // pure function of the module, which it does not modify.
    //
    // A COLLECTION POINT (runtime/program.h `gc_collect`), by the same lock
    // inventory as an execute's (runtime/host.cc).  The compiling thread
    // holds no plugin lock here: CompileAndLoad holds the submission lock
    // only inside each lowering (`lower`, released by now), no MetalBuffer
    // state, and no `fuse_mu_` (only `Tape` holds that,
    // and it lowers through LowerModuleFused, never through here); the
    // kernel-build mutexes the lowering takes are released with it.  Nested
    // in a host callback it holds the calling run's `lock_`, with the
    // submission lock yielded -- exactly the state of an execute nested
    // there, which is a collection point already.  The GIL: jaxlib releases
    // it around CompileAndLoad (py_client.cc, `gil_scoped_release`).  What
    // the caller holds of its own -- a jax-level lock -- a finalizer that
    // needs it waits for, and the compile with it, at most
    // METALJAX_GC_TIMEOUT_MS, as an execute's recovery does.
    //
    // The second lowering only once a COLLECTION RAN for the round
    // (kCollected).  A round that timed out (a finalizer blocked) freed
    // nothing it was asked to, and a compile -- unlike an execute's rung,
    // whose retry is one evaluation -- would lower the whole module again to
    // fail the same way (logs/jax0120/donfollow/pr1-semantics/cap2.log:
    // 2.01 s, then the same RESOURCE_EXHAUSTED).  A round the hook answered
    // without collecting (kDeclined) is the same: above all a compile from a
    // finalizer of its OWN thread's collection -- an explicit gc.collect()
    // or an automatic one -- which frees the dead cycles' arrays only after
    // this compile returns (pr2-semantics/battery1.log, pb_owncompile: two
    // lowerings, the same RESOURCE_EXHAUSTED).  No round at all (on a
    // collector thread, a finalizer that compiles there; the collection off)
    // is no retry either: MLX's malloc already released its whole cache
    // before it refused, so a clear alone frees nothing.  A collection that
    // freed nothing (the cap held by LIVE arrays) still lowers once more, on
    // a path that is failing anyway: which buffers a collection released is
    // not something the compile can see apart from another thread's.
    GcRound round = GcRound::kNone;
    {
      GcCollectPoints points(true);
      round = gc_collect_round();
    }
    if (round == GcRound::kCollected) {
      {
        SubmissionGuard submission = SubmissionLock();
        mx::clear_cache();
        g_stats.limit_retries++;   // g_stats is the submission lock's
      }
      if (kDebug) {
        std::fprintf(stderr,
                     "[metaljax-native] Metal buffer limit hit compiling; "
                     "a collection ran, cleared the cache, lowering again\n");
        std::fflush(stderr);
      }
      lowered_or = lower();
    } else if (kDebug) {
      std::fprintf(stderr,
                   "[metaljax-native] Metal buffer limit hit compiling; %s, "
                   "not lowering again\n",
                   gc_round_name(round));
      std::fflush(stderr);
    }
    if (kDebug) {
      // Counted where the lowering is entered, not by the messages above:
      // what tests/test_gc_hook.py's compile cases read.
      std::fprintf(stderr,
                   "[metaljax-native] compile at Metal's buffer cap: "
                   "lowerings=%lld round=%s result=%s\n",
                   static_cast<long long>(LoweringsOnThisThread() -
                                          lowerings_before),
                   round == GcRound::kCollected  ? "collected"
                   : round == GcRound::kDeclined ? "declined"
                   : round == GcRound::kTimedOut ? "timed-out"
                                                 : "none",
                   lowered_or.ok() ? "lowered" : "failed");
      std::fflush(stderr);
    }
  }
  ASSIGN_OR_RETURN(LoweredProgram lowered, std::move(lowered_or));
  RETURN_IF_ERROR(ApplyCompileOptionLayouts(options, lowered));
  // Keep the program this executable runs, so that PJRT's `OptimizedProgram`
  // can hand it back (`MetalExecutable::GetHloModules`).  Bytecode, written
  // once here: the module belongs to this call, and printing it as text would
  // spell out every baked constant.
  {
    llvm::raw_string_ostream os(lowered.stablehlo);
    if (mlir::failed(mlir::writeBytecodeToFile(mlir_module, os)))
      lowered.stablehlo.clear();  // no text view; not a compile failure
  }
  std::string name = "main";
  if (auto sym = mlir_module.getSymName(); sym.has_value())
    name = sym->str();
  if (kDebug) {
    std::fprintf(stderr,
                 "[metaljax-native] lowered %s: %lld entries, %zu args, "
                 "%zu results, %lld output copies, %zu donated (of %lld "
                 "declared), compiled=%d\n",
                 name.c_str(), static_cast<long long>(lowered.num_entries),
                 lowered.parameters.size(), lowered.results.size(),
                 static_cast<long long>(lowered.num_copies),
                 lowered.donated_parameters.size(),
                 static_cast<long long>(lowered.declared_donors),
                 static_cast<int>(lowered.compiled));
    std::fflush(stderr);
  }
  return std::make_unique<MetalLoadedExecutable>(
      this, devices_.front(), memory_spaces_.front(), std::move(lowered),
      std::move(options), std::move(name));
}

absl::StatusOr<xla::Layout> MetalClient::GetDefaultLayout(
    xla::PrimitiveType element_type, absl::Span<const int64_t> dims) {
  ASSIGN_OR_RETURN(xla::Shape shape,
                   xla::ShapeUtil::MakeValidatedShape(element_type, dims));
  return xla::LayoutUtil::GetDefaultLayoutForShape(shape);
}

std::unique_ptr<xla::PjRtClient> CreateMetalClient() {
  return std::make_unique<MetalClient>();
}

}  // namespace metaljax
