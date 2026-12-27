// metaljax native engine — the tape and its interface (Stage 2).
//
// In Stage 1, src/metaljax/tape.py (deleted 0.11.6, ef5774d) lowered an
// analyzed executable's main block into one of these Programs; today
// metal/metal_lowering.cc writes the same format: a flat op tape with SSA
// slots resolved to indices,
// attributes decoded to integers, and constants already sitting on the
// device. `run` then walks it with no MLIR, no Python and no GIL — the
// point of the milestone, since decode is Python-dispatch-bound (~120 ms
// per token at gemma-31B scale, notes/cpp-migration-plan.md).
//
// The op set is small and grows monotonically. Anything tape.py could not
// lower declined the WHOLE program, which then ran on the Python engine
// exactly as before, so a missing op was a performance question and never a
// correctness one. Every handler here is a transliteration of the Python
// handler in src/metaljax/ops/: where those carried a dtype branch or a
// zero-size guard, so does this file, because the differential test
// compares output BYTES and both engines call the same MLX kernels.
//
// C++ owns the opcode enum. The tape builder asks for it by name (Stage 1's
// Python via `opcodes()`, metal_lowering.cc via `Opcode`) and an op
// name that is not in the table declines — so adding an op here is what
// makes it reachable, and there is no second table to forget.
//
// --- where the code lives -------------------------------------------------
//
// This header is the line a phase-2 native plugin builds against: the opcode
// enum, the entry format, the `Program` that replays it, and the runtime
// disciplines a replay runs under. It names no Python, and neither does any
// translation unit below it except `bindings.cc` and `metaljax_native.cc` --
// the tape is a plain C++ library that a process without an interpreter links
// and runs. Everything else is one translation unit per concern, and the op
// families mirror Stage 1's src/metaljax/ops/ (deleted 0.11.6, ef5774d) one
// for one -- the handlers ARE transliterations of those modules, so keeping
// the split identical is what let a reader put the two engines side by side:
//
//   program.cc          Program itself: slots, the environment, the walk
//                       over the tape, and the recovery that wraps a run
//   config.cc           the registries and the cadences: the op-name table,
//                       `configure`, the counters, the recovery hook
//   bindings.cc         the nanobind adapter: the ONLY file besides
//                       metaljax_native.cc that knows Python exists
//   dtypes.cc           dtypes.py: the element-type table, the predicates
//                       handlers branch on, weak literals, complex64
//   runtime.cc          the cadences of interpreter.py + ops/control.py:
//                       eager flush, loop flush, host reads, recovery
//   compile.cc          the mx::compile integration and output anchoring
//   ops_elementwise.cc  ops/elementwise.py       (+ compare/select/convert)
//   ops_shape.cc        ops/shape.py             (+ constants)
//   ops_reduce.cc       ops/reduction.py         (reduce, argmax pair,
//                                                 general bodies, windows)
//   ops_index.cc        ops/gather.py + ops/sort.py
//   ops_linalg.cc       ops/linalg.py
//   ops_rng.cc          ops/rng.py
//   ops_conv.cc         ops/conv.py
//   emits.cc            the M4 recognizer emits: qmm, sdpa, moe
//   control.cc          ops/control.py: while/if/case and the body runners
//   msl.cc, msl.h       msl_scan.py's generated kernels (M5b)
//   host.cc             ops/callbacks.py: the entries that leave the tape
//
// `Program::step` owns no handler of its own: it offers the entry to one
// `step_*` per family until one claims it, so the partition of the opcode
// space over the files above is checked by the single `throw` at the end of
// that chain rather than by a table that could disagree with a switch.

#ifndef METALJAX_PROGRAM_H_
#define METALJAX_PROGRAM_H_

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <mlx/mlx.h>

// METALJAX_MLX_HAS_FMA: stablehlo.fma's kFmaMlx path (FmaMode below) is
// compiled in exactly when the MLX headers declare the fusing `mx::fma` --
// the vendored fork's mlx/ops.h defines MLX_HAS_FMA beside the declaration
// (fix-0.32.5/fma-primitive) -- so a build against an MLX without the
// primitive falls back to the plugin's kernel by itself.  Defined here, the
// one place, for every unit that includes this header; `-DMETALJAX_MLX_HAS_FMA=0`
// still compiles the path out, and METALJAX_FMA=kernel bypasses it at run
// time (an A/B needs no rebuild).
#if !defined(METALJAX_MLX_HAS_FMA) && defined(MLX_HAS_FMA) && MLX_HAS_FMA
#define METALJAX_MLX_HAS_FMA 1
#endif

namespace mx = mlx::core;

namespace metaljax {

// --------------------------------------------------------------------------
// opcodes
// --------------------------------------------------------------------------

// A new opcode is NOT a lazy fold reader until it is listed in
// metal_lowering.cc `FoldLazyElementwise` (an explicit case list: read the
// handler -- does it read a zero-stride operand in place? -- before adding).
enum Op : int {
  // unary
  kAbs = 0, kCbrt, kCeil, kCos, kErf, kErfInv, kExp, kExpm1, kFloor,
  kIsFinite, kLog, kLog1p, kLogistic, kNegate, kNot, kRoundAfz, kRoundEven,
  kRsqrt, kSign, kSin, kSqrt, kTan, kTanh, kSquare,
  // StableHLO 1.23 (jax 0.12.1 emits them for lax.exp2 / lax.log2)
  kExp2, kLog2,
  // chlo.cosh / sinh / acos / asin composites as one op (metal_lowering.cc
  // `LowerDirectComposite`), real types only
  kCosh, kSinh, kAcos, kAsin,
  // binary
  kAdd, kMultiply, kSubtract, kMaximum, kMinimum, kAnd, kOr, kXor,
  kDivide, kRemainder, kPower, kAtan2,
  kShiftLeft, kShiftRightLogical, kShiftRightArithmetic,
  // selection
  kCompare, kSelect, kClamp,
  // ternary arithmetic: StableHLO 1.24's single-rounding fused multiply-add
  // (jax 0.12.1's lax.fma / lax.fmuladd, so every float lax.polynomial,
  // erf_inv and therefore jax.random.normal).  attrs[0] is the FmaMode the
  // lowering chose (below).
  kFma,
  // dtype
  kConvert, kReducePrecision,
  // complex64 (ops/elementwise.py _real / _imag / _complex / _fft)
  kReal, kImag, kMakeComplex, kFft,
  // bit counting (SWAR, ops/elementwise.py)
  kPopcnt, kClz,
  // shape
  kReshape, kTranspose, kBroadcastInDim, kSlice, kConcatenate, kIota, kPad,
  kReverse,
  // data / structured
  kConstant, kReduce, kArgReduce, kGenericReduce, kReduceWindow, kDotGeneral,
  kBitcastConvert, kDynamicSlice, kDynamicUpdateSlice, kSort, kLexSort, kTopK,
  kApproxTopK,
  kGather, kScatter, kSelectAndScatter, kRng, kConv,
  // control flow (M3): each carries its regions as sub-Programs
  kWhile, kIf, kCase,
  // recognizer emits (M4): a REWRITTEN program's roots. These are not
  // StableHLO ops — src/metaljax/tape.py resolved the recognizer's plan
  // (metaljax.interpreter._rewrite_plan) at lowering time and asked for
  // them by the pseudo-names below, exactly as it did for the argmax
  // reduce. The absorbed ops never reach the tape at all.
  kQmm, kSdpa, kSdpaMask,
  kMoeEIdx, kMoeTIdx, kMoeGather, kMoeConcat, kMoeView, kMoeDot, kMoeTail,
  // The ragged-dot expert dispatch (metal_ragged.cc): jax's non-TPU
  // `lax.ragged_dot` lowering — broadcast every row to all `g` groups, mask
  // by the cumsum(group_sizes) intervals, contract over (group, k) — becomes
  // one `gather_mm` over the rows' own groups.
  kRaggedDot,
  // Its decode form's shared index vector (metal_ragged.cc, "the decode
  // form"): `take(ids, perm) * L + layer` as uint32 -- the matrix index per
  // sorted row, computed once per layer and read by every ragged dot of it.
  kRaggedIdx,
  // The stacked-weight dot (metal_stacked.cc): a dot whose weight is
  // `dynamic_index_in_dim(stack, layer)` over a loop-invariant layer stack —
  // jax's scanned-layer form — becomes one `gather_mm` reading matrix
  // `layer` straight out of the stack (a strided view; MLX's dynamic slice
  // is a copy because the offset is data).
  kStackedDot,
  // The multi-span decode attention (metal_mla.cc): maxtext's MLA decode —
  // per-cache-span masked softmax partials joined by the flash-style
  // renormalization — becomes concat + ONE fused
  // `fast::scaled_dot_product_attention` over the joined spans (the joint
  // softmax over concatenated scores is what the combine computes).
  kMlaSdpa,
  // The RMS norm (metal_norm.cc): jax's spelled-out root-mean-square norm
  // becomes MLX's fused `fast::rms_norm(x, w, eps)`.
  kRmsNorm,
  // The layer norm (metal_norm.cc): flax/NNX's spelled-out LayerNorm --
  // the mean subtracted, the variance as a clamped moment difference --
  // becomes MLX's fused `fast::layer_norm(x, w, b, eps)`.
  kLayerNorm,
  // The gated-delta-net decode step (metal_gdn.cc): the Qwen3.5 linear-
  // attention layer at seq_len 1 -- the delta-rule recurrence, the two
  // `_l2norm`s and the layout glue -- as ONE generated Metal kernel that
  // reads the [B, Hv, Dk, Dv] f32 state once and writes it once.  The only
  // emit with TWO results: the output, and the new recurrent state, which
  // the layer writes back into its cache.
  kGdnStep,
  // The KV in-place rewrite (metal_lowering.cc `KvInplace`): a while body
  // that rebuilds a stacked cache carry from per-layer slices of it, each
  // with a window replaced, becomes a chain of window writes ON the carry
  // -- `kv_starts` builds every update's start vector in one small fused
  // kernel, `kv_update` is one `mx::slice_update` on the chain, and
  // `depends` orders the chain after the readers of its previous state.
  kKvStarts, kKvUpdate, kDepends,
  // M5b: a counted loop msl_scan planned into one generated Metal kernel,
  // and a site where the handler computes on the HOST. Both were lowered by
  // src/metaljax/tape.py; the pseudo-names below are how it asked for them.
  kMslScan, kHostCall,
  // Ordered-effect tokens: no data, only order (dtypes.token_value).
  kToken,
  // A narrow float grid's codec (metal_lowering.cc `LowerNarrowBitcast`):
  // the f8/f6/f4 storage holds VALUES, so a bitcast_convert at such an end
  // ENCODES the value to its code (ahead of the bitcast) or DECODES a code to
  // the value (after it), through the plugin's own tables.
  kNarrowCodec,
};

// --------------------------------------------------------------------------
// dtypes (dtypes.cc)
// --------------------------------------------------------------------------
//
// The table itself is dtypes.cc's; what crosses is the decode and the
// predicates the handlers branch on. `weak`/`weak_int` are the reason a
// literal in a ported handler never spells `mx::array(0.5)`: MLX's python
// bindings give a scalar the ARRAY's dtype, and matching that is what keeps
// the two engines' result BITS equal.

mx::Dtype dtype_of(int64_t code);

// The emulated grids (dtypes.py `EMULATED`): i4/ui4, i2/ui2 and the f8/f6/f4
// formats, whose values live EXACTLY in a wider storage dtype (`dtype_of`
// returns that storage, so every handler that builds a result of the declared
// type gets it right without knowing the grid exists). What the grid is
// needed for is two things and only two: rounding a value onto the grid, and
// knowing that the code names one at all. The LOGICAL bit width
// bitcast_convert reads (handed over in its attributes) and the host
// transfer's encode/decode are the tape BUILDER's, and live there.
bool is_emulated(int64_t code);
mx::array quantize_emulated(const mx::array& x, int64_t code);
// float32 bits (uint32) -> f8E8M0FNU code (uint32): XLA's / ml_dtypes' rule,
// the device twin of metal_dtypes.h `E8m0Code` (kNarrowCodec mode 1 and
// quantize_emulated's E8M0 arm).
mx::array e8m0_code(const mx::array& u);

// stablehlo.remainder on f32/f16/bf16 runs as a small kernel of its own
// (ops_elementwise.cc `float_remainder` says why).  Build and probe it for
// `dt`, synchronously, once per dtype, and remember the verdict: the lowering
// calls this, outside any trace, for every float remainder it emits.  False
// when it would not build or answered wrong -- the handler then runs the
// fused-op spelling, which is exact only where MLX does not fuse it.
bool prove_float_remainder(mx::Dtype dt);
// complex64 tanh (tan = true: tan) as one kernel, built and proven once at
// lowering (ops_elementwise.cc); false = the fused-op spelling runs.
bool prove_complex_tanh(bool tan);
// Synchronously check the selection kernels outside any MLX trace.
bool prove_small_top_k(mx::Dtype dtype, int width, int k, int rows);

// kFma's attrs[0]: how the single-rounding multiply-add is computed.  The
// lowering (metal_lowering.cc `LowerFma`) picks it once per entry.
//
// Switching kFmaMlx on (the MLX fork's fusing primitive), what the drop-in
// needs -- nothing else in the plugin changes:
//   * the symbol: `mlx::core::array fma(const array& a, const array& b,
//     const array& c, StreamOrDevice s = {})` in mlx/ops.h, a Primitive that
//     mx::compile fuses (compile.cpp `is_fusable`) and whose fused-kernel
//     spelling AND standalone kernel are `metal::fma` in the operand type
//     (half fma native for f16, never through float), with broadcasting
//     like the other ternary ops;
//   * the guard: METALJAX_MLX_HAS_FMA, derived from MLX's own MLX_HAS_FMA
//     at the top of this header (mlx/ops.h defines it beside the
//     declaration, so the symbol and the switch cannot disagree);
//     METALJAX_FMA=kernel takes the kernel path at run time instead;
//   * the paths that change: `LowerFma` takes kFmaMlx for f32 once
//     `prove_mlx_fma` has proven mx::fma (standalone and fused inside an
//     mx::compile graph), else falls back to the kernel and its proof (f16
//     stays on kFmaKernel until a probe of mx::fma on half, inside an
//     mx::compile graph, shows one rounding);
//     `step_elementwise` kFma calls mx::fma; msl_scan is unchanged (its
//     kernels spell `metal::fma` themselves).  Expected gain: every fma of
//     a jax 0.12.1 polynomial (erfc 10, exact gelu 10, erf_inv 8, ndtr 27,
//     i0e 11, polyval one per coefficient) stops being its own dispatch.
//   kFmaMlx     MLX's own fused primitive `mx::fma` -- compiled in only with
//               METALJAX_MLX_HAS_FMA (the vendored MLX's fma branch); it
//               fuses into mx::compile graphs like any elementwise op.
//   kFmaUnfused a * b + c, two roundings (METALJAX_FMA=unfused): NOT
//               XLA:CPU's answer; up to 1 ULP per op, so jax.random.normal
//               and every polynomial special function stop being
//               bit-identical to the CPU backend.
//   kFmaKernel  the plugin's own one-op Metal kernel (`metal::fma`), exact,
//               f32 and (native half) f16, proven per dtype at lowering
//               (`prove_fma_kernel`); one dispatch per op that does not fuse
//               with its neighbours.
enum FmaMode : int64_t { kFmaMlx = 0, kFmaUnfused = 1, kFmaKernel = 2 };
// Build and probe the exact fma kernel for `dt` (f32 / f16; bf16 is never a
// candidate), synchronously, once per dtype, outside any trace.  kFailed: it
// would not build or did not round once (cached; the lowering declines, or
// takes the unfused spelling only when METALJAX_FMA=unfused asked for it).
// kOom: the probe ran out of memory -- NOT cached, and the lowering answers
// RESOURCE_EXHAUSTED, never a decline.
enum class FmaProof { kProven, kFailed, kOom };
FmaProof prove_fma_kernel(mx::Dtype dt);
// kFmaMlx's first-use proof (ops_elementwise.cc): MLX's `mx::fma` on f32,
// standalone AND fused inside an mx::compile graph, once per process, outside
// any trace; the same three outcomes (kFailed cached: the lowering falls back
// to the kernel and its proof; kOom not cached: RESOURCE_EXHAUSTED).  Always
// kFailed in a build without METALJAX_MLX_HAS_FMA (an MLX without
// MLX_HAS_FMA), and for any dtype but f32 (it never reads METALJAX_FMA:
// under =kernel LowerFma does not call it)
// (f16 stays on the kernel).
FmaProof prove_mlx_fma(mx::Dtype dt);

bool is_bool(const mx::Dtype& d);
bool is_float(const mx::Dtype& d);
bool is_complex(const mx::Dtype& d);
bool is_unsigned(const mx::Dtype& d);
bool is_int(const mx::Dtype& d);
mx::Dtype unsigned_of(const mx::Dtype& d);
mx::Dtype signed_of(const mx::Dtype& d);
mx::array weak(double v, const mx::array& a);
mx::array weak_int(int64_t v, const mx::array& a);
// where(cond, a, a), moving BITS for every dtype (a float select is float
// arithmetic to the Metal compiler: bf16 -NaN came back +NaN). dtypes.cc.
mx::array bitwise_where(const mx::array& cond, const mx::array& a);
mx::array fresh_copy(const mx::array& a);
// mx::scatter_add, with 16-bit float operands accumulated in f32: MLX's
// Metal kernels have no bf16/f16 atomic add (only f32), and the emulated
// path is ~33x slower under contention -- an embedding table's backward is
// EXACTLY that (every token's gradient lands on one of a few rows).  The op
// is order-nondeterministic on GPU for floats anyway (like jax-CUDA), so no
// bit contract is broken; one rounding at the end is strictly more accurate
// than rounding per colliding update.  METALJAX_SCATTER_ADD_F32=0 restores
// the native-dtype path.
mx::array scatter_add_wide(const mx::array& a,
                           const std::vector<mx::array>& idx,
                           const mx::array& u, const std::vector<int>& axes);
mx::array total_order_key(const mx::array& x);
// An integer index (gather / scatter start component, dynamic-slice start)
// as int32 for the clamps and bounds tests that follow it, with every value
// outside int32's range SATURATED rather than wrapped: a uint32 / uint64
// index >= 2^31 becomes INT32_MAX (past every bound, so a gather clamps it to
// the last element and a scatter drops it, as XLA does), an int64 one beyond
// either end its end.  int32 and the narrower types are the plain cast, the
// node the hot path always had (ops_index.cc).
mx::array index_as_int32(const mx::array& v);

// The complex64 rearrangements (C99 Annex G where MLX's kernels are naive).
mx::array make_complex(mx::array re, mx::array im);
mx::array cabs(const mx::array& z);
mx::array expm1_f32(const mx::array& x);
mx::array expm1_accurate(const mx::array& x);
mx::array csqrt(const mx::array& z);
// (re, im) of tanh(a + ib), a and b f32 (XLA:CPU's formulation).
std::pair<mx::array, mx::array> ctanh_parts(const mx::array& a,
                                            const mx::array& b);

// --------------------------------------------------------------------------
// runtime disciplines (M3)
// --------------------------------------------------------------------------
//
// Every cadence below is a MEASURED value with a crash or a corruption story
// behind it (src/metaljax/interpreter.py and ops/control.py, deleted with
// Stage 1, owned the comments). None of them is re-derived here: `configure`
// copies them in from the tape builder that parses the environment, so the
// two sides can never drift apart on a number the command-buffer lottery is
// pinned to.

struct Config {
  int64_t eager_flush_bytes = 1024LL << 20;   // METALJAX_EAGER_FLUSH_MB
  int64_t flush_sync_every = 1;               // METALJAX_EAGER_FLUSH_SYNC
  // METALJAX_FLUSH_CLEAR_MB: the CAP on the watermark an eager flush TRIMS
  // MLX's buffer pool back to (P25: it used to dump the pool instead -- see
  // `program.cc::eager_flush` and `runtime.cc::trim_cache`). Negative
  // disables the trim, i.e. lets the pool grow to MLX's own cache limit.
  // What the flush actually trims to is `runtime.cc::flush_bound`, which
  // spends this cap only where the process has the room for it (P27).
  int64_t flush_clear_bytes = 32768LL << 20;
  // METALJAX_FLUSH_FOOTPRINT_MB / METALJAX_FLUSH_FLOOR_MB: the two halves of
  // that "room". The footprint target is the whole-process footprint the
  // eager path aims to stay under -- the same number the bench guard reads
  // and every budget in STATUS.md is written in -- and the floor is the
  // watermark it falls back to when a program's own live set has already
  // spent it (2048 MB: what P25 shipped for every program, so no program can
  // be trimmed harder than it was). 0 in the target disables the pressure
  // half, leaving the fixed watermark P25 shipped.
  int64_t flush_footprint_bytes = 49152LL << 20;
  int64_t flush_floor_bytes = 2048LL << 20;
  // METALJAX_FLUSH_MAIN_FLUSHES: how many hard flushes a program must have
  // taken before it is treated as an eager MAIN and allowed past the floor
  // at all (`runtime.cc::flush_bound`). 0 gives every program the pressure
  // rule from its first flush.
  int64_t flush_main_flushes = 8;
  // METALJAX_FLUSH_EARN_MULT: the BENEFIT gate (P28), the third rule over
  // the floor. A trim can only ever cost a program the memory it has to
  // re-acquire AFTER the trim, and across a flush point that is bounded by
  // how far its own live set falls and rises -- so a program may keep this
  // many times the live-set SWING it has demonstrated, and no more. 0
  // disables the rule, restoring P27's two-rule bound exactly.
  int64_t flush_earn_mult = 2;
  int64_t loop_clear_cost = 500000;           // METALJAX_LOOP_CLEAR_COST
  int64_t ingest_clear_bytes = 8LL << 30;     // METALJAX_INGEST_CLEAR_MB
  int64_t while_pipeline = 1;                 // METALJAX_WHILE_PIPELINE
  // T4: how many submitted K-chunks of one counted loop may be in flight
  // before the host waits for the oldest (control.cc `run_chunked`, where
  // the reason is written out). 1 = one chunk at a time.
  int64_t chunk_inflight = 4;                 // METALJAX_CHUNK_INFLIGHT
  // B4: a pipelined dynamic while submits iteration t+1 BEFORE it reads
  // t's condition back, and drops the work if the loop stops (control.cc
  // `run_while`, where the contract is written out). 0 = read first.
  int64_t while_submit_ahead = 1;             // METALJAX_WHILE_SUBMIT_AHEAD
  // ...and the most a speculative iteration may have to COPY per step: the
  // bytes of the carries it cannot update in place because the loop still
  // holds them (a KV cache root). Past this cap the bubble it hides is
  // worth less than the copy, and the loop reads first.
  int64_t while_ahead_copy_bytes = 128LL << 20;  // METALJAX_WHILE_AHEAD_COPY_MB
  // The IN-FLIGHT budget of one loop: the device bytes its submitted but
  // not yet completed iterations may hold (control.cc `LoopWindow`, where
  // the reason is written out).  MLX allocates every intermediate of a
  // submission when it ENCODES it and frees it only when the command buffer
  // completes, so a host that runs ahead of the device holds every queued
  // iteration's transients at once -- 5 GB for a 0.3 GB training step on
  // the texmo 10k-weight train chunk.  0 = the op-count cadence alone.
  int64_t loop_inflight_bytes = 1024LL << 20;  // METALJAX_LOOP_INFLIGHT_MB
  bool debug = false;                         // METALJAX_DEBUG
  bool memdbg = false;                        // METALJAX_MEMDBG
};

// The values, set once by `configure` (config.cc); the disciplines that
// spend them are runtime.cc's.
extern Config g_cfg;

void configure(int64_t eager_flush_bytes, int64_t flush_sync_every,
               int64_t flush_clear_bytes, int64_t flush_footprint_bytes,
               int64_t flush_floor_bytes, int64_t flush_main_flushes,
               int64_t flush_earn_mult,
               int64_t loop_clear_cost, int64_t ingest_clear_bytes,
               int64_t while_pipeline, int64_t chunk_inflight,
               int64_t while_submit_ahead, int64_t while_ahead_copy_bytes,
               int64_t loop_inflight_bytes, bool debug, bool memdbg);

struct Stats {
  int64_t flushes = 0;         // eager byte-denominated sync points
  int64_t cache_trims = 0;     // ...that trimmed the pool back to its bound
                               // (the excess only -- P25; this used to be
                               // `cache_clears`, a whole-pool dump)
  int64_t loop_flushes = 0;    // loop sync points
  int64_t loop_clears = 0;     // ...that cleared on the op-unit cadence
  int64_t ingest_bytes = 0;    // device bytes taken in by transfers
  int64_t ingest_clears = 0;   // ...reclamation points the ingest cadence hit
  int64_t limit_retries = 0;   // Metal buffer-limit recoveries
  int64_t compiled_calls = 0;  // replays of a compiled tape (main or body)
  int64_t compiles = 0;        // mx::compile traces built
  int64_t compile_drops = 0;   // compiled paths abandoned after a failure
  int64_t chunk_drops = 0;     // chunked loop replays abandoned
  // P49, loop-position specialization (on unless METALJAX_LOOP_SPECIALIZE=0).
  int64_t spec_variants = 0;   // position-specialized body traces built
  int64_t spec_calls = 0;      // ...replays of one (a chunk, or a tail step)
  int64_t spec_folds = 0;      // dynamic slice/update starts resolved on the
                               // host, summed over the variants built
  int64_t spec_declines = 0;   // loops that asked and were declined
  int64_t unrolls = 0;         // counted loops unrolled into a trace
  int64_t pipelined_loops = 0;  // dynamic whiles that ran pipelined
  int64_t pipelined_steps = 0;  // ...iterations they retired that way
  int64_t ahead_steps = 0;      // ...of which were SUBMITTED before their
                                // predecessor's condition was read (B4)
  int64_t ahead_declines = 0;   // ahead steps withheld: no headroom, or a
                                // submission that failed to allocate
  int64_t serial_loops = 0;     // dynamic whiles that could not pipeline
  int64_t msl_launches = 0;     // generated persistent kernels launched
  int64_t msl_failures = 0;     // ...plans retired to their loops
  int64_t host_calls = 0;       // entries that reacquired the GIL
  // The memory governor (memory.cc, the no-panic contract).
  int64_t mem_reclaims = 0;     // ladder step 1: pool dumped under pressure
  int64_t mem_degrades = 0;     // ...admissions that ran degraded
  int64_t mem_throttles = 0;    // ladder step 2: transfers paced
  int64_t mem_throttle_ns = 0;  // ...for this long in total
  int64_t mem_stalls = 0;       // ladder step 3: waits that cleared
  int64_t mem_stall_ns = 0;     // ...time spent waiting (cleared or not)
  int64_t mem_refusals = 0;     // ladder step 4: clean OOM errors raised
  int64_t mem_samples = 0;      // machine readings the governor took
  int64_t mem_samples_new = 0;  // ...that brought a NEW copy of the kernel's
                                // page counters (it rate-limits them)
  int64_t mem_pending_rereads = 0;  // ...taken again because the bytes
                                    // admitted since a cached one put a
                                    // pressured want over a hard line
  // Past a hard line the governor settles the device before it clears
  // (memory.cc `reclaim_hard`): the time those settles took, and what the
  // clears after them handed back from MLX's pool.
  int64_t mem_settle_ns = 0;
  int64_t mem_cleared_bytes = 0;
  // ...and what the governor's reclaims unmapped from the host-transfer
  // staging pool (stage_pool.h) -- the hard line's and the squeeze's.
  int64_t mem_pool_unmapped_bytes = 0;
  int64_t pages_released = 0;   // page-cache bytes invalidated after ingest
  int64_t pages_deactivated = 0;  // ...and bytes only deactivated (COW maps)
  int64_t page_sweeps = 0;      // sweeps of this process's own mappings
  // METALJAX_TIMING=1 (dev-only diagnosis): time spent BLOCKED at the two
  // sync-point families a tape walk reaches, so a per-execute report can
  // split "building the graph" from "waiting for the device".  Counted
  // unconditionally (two clock reads per flush, noise), printed only when
  // the timing report is on.
  int64_t flush_eval_ns = 0;    // inside eager-flush evals/submits
  int64_t loop_eval_ns = 0;     // inside loop sync evals
  // XLA's no-alias contract on the STORAGE (metal_executable.cc
  // `DealiasOutputs`): executes whose outputs had to be looked up in the
  // holder table (an output's allocation had another holder), the outputs
  // copied because their bytes overlapped a live argument's, or those of an
  // output kept on the same allocation (a donated identity, or a larger
  // output -- the first among equals), or because a pack or a held constant
  // is on their allocation -- and the held outputs alone on an allocation
  // nothing jax can reach holds (an encoder's temporary, another stream's
  // pin), which keep it.  Disjoint pieces of one allocation keep it too
  // (next to a live sibling as well), and count in neither.
  int64_t dealias_checks = 0;
  int64_t dealias_copies = 0;
  int64_t dealias_internal = 0;
};

extern Stats g_stats;

// --------------------------------------------------------------------------
// runtime disciplines (runtime.cc, host.cc)
// --------------------------------------------------------------------------

bool is_resource_limit(const std::exception& e);

// After an eval THREW -- Metal's buffer cap, a kernel MLX could not build --
// what that eval had already encoded is still in this thread's OPEN command
// buffer, and the arrays it encoded for are marked evaluated: some held by
// the caller (they will be read), some dropped with the failed attempt,
// their buffers back in MLX's cache while that command buffer will still
// write them.  Freeing the cache before it is committed -- `mx::clear_cache`
// in a recovery, or MLX's own malloc at the cap -- releases buffers it
// references, and Metal then fails the WHOLE buffer at execution
// (kIOGPUCommandBufferCallbackErrorInvalidResource): every array in it holds
// whatever its fresh buffer held, and MLX's encoder drops that error at the
// next new encoder, so a retry that then succeeded returned those values
// silently (a while loop whose carries came back zero:
// logs/jax0120/donfollow/r2/wloop*.log; before the gc hook such a retry
// failed again, and the buffer's failure surfaced as the INTERNAL "Invalid
// Resource" instead of RESOURCE_EXHAUSTED).  So every recovery from a failed
// eval RETIRES it first (memory.cc): commit, wait, wait for the completion
// handlers -- before it frees, collects or retries anything.  Returns false
// if a command buffer failed anyway: what it computed is lost, and a rung
// that would read those arrays again must not retry in place but escalate
// (`throw_cap_poisoned`) to one that starts over from the program's inputs.
// In every mode, METALJAX_CONCURRENT_EXECUTE=1 included: there the
// submission lock serializes nothing and another thread may be encoding into
// this stream -- the hazard that mode's every eval here carries already
// (metal/metal_stream.h) -- while a failed eval left open poisons the next
// one silently (memory.cc has the measurement).
bool retire_failed_eval();
// The same at a boundary that turns a failed eval into a status or carries on
// with something else (a recognizer's next candidate, a pack wave's next
// match, a kernel probe's fallback, a compile's literal tape): commit what the
// throw left encoded before the next eval appends to that command buffer or
// anything frees what it references, never throwing.  Whether it failed is
// narrated, not returned: the callers read nothing the failed eval computed.
// `where` names the caller in that narration.  `lock` takes the embedder's
// submission lock for the commit (`g_submission_yield.hold`), for a caller
// that may hold none -- the lowerings, whose usual caller (CompileAndLoad,
// RunOnce) already holds it, so the take is recursive there -- and holds no
// other plugin mutex a holder of that lock could be waiting for; a kernel
// probe (gdn.cc, mla.cc, ops_elementwise.cc), which holds its build mutex,
// commits under exactly the locks its eval ran under.  Where it can, a caller
// keeps what the failed eval encoded for alive across the call (its operands
// and outputs declared outside the `try`, as the kernel probes and the
// constant fold do), so that nothing another thread allocates meanwhile --
// the allocator is not the submission lock's -- can be one of those buffers;
// a pack's unwind cannot (its arrays are gone with the frames), and commits
// what then references nothing anyone reads.  noexcept: one caller is a
// destructor during an unwind (metal_qmm.cc `~NoCache`).
void retire_after_throw(const char* where, bool lock = false) noexcept;
// The escalation: a resource-limit error (`is_resource_limit` matches it) the
// in-place rungs rethrow (`is_cap_poisoned`) and `run_recovering` reruns.
bool is_cap_poisoned(const std::exception& e);
[[noreturn]] void throw_cap_poisoned(const char* where);

// A host CALLBACK's failure (host_callback.cc): the embedder's handler raised,
// and the message is `kHostCallbackFailed` followed by the embedder's text --
// for jax, a whole Python traceback, source lines and chained causes
// included, which may say anything at all ("Resource limit" in a comment, a
// nested program's "metaljax out of memory").  So it is told apart FIRST, by
// that prefix (no RTTI here; `is_resource_limit` and `is_oom` set the
// precedent), and is never a resource limit nor a governor refusal whatever
// it contains: XLA:CPU reports a failing callback as INTERNAL, and a retry
// would run the user's Python again.
extern const char kHostCallbackFailed[];
bool is_host_callback_error(const std::exception& e);

// How many host CALLBACKS this thread has entered (the embedder's trampoline,
// host_callback.cc), counted BEFORE the call so that one that raised counts.
// Every recovery that would run part of a program again -- `run_recovering`'s
// rerun, a while body's retry (control.cc `BodyRunner`), a failed chunk's
// single-step redo -- reads it before the attempt and does not retry once it
// has moved: the callback's effects (a print, an io_callback's write, any side
// effect of the user's Python) have already happened, and a rerun would
// repeat them.  XLA:CPU never runs a program twice; settle_msl's `has_host`
// rule is the same answer for a failed kernel.  A host LAPACK call is a
// kHostCall too, but pure, and is not counted -- its programs keep their
// retries.
int64_t host_callbacks_entered();

// Monotonic nanoseconds (steady_clock), for the METALJAX_TIMING counters.
int64_t timing_now_ns();

// METALJAX_DEBUG=1: the vendored MLX's dispatch / command-buffer accounting
// (`mx::metal::dispatch_stats`, fork patch notes/patches/03-dispatch-
// counter.patch) as one narration fragment for the window two snapshots
// bracket -- how many kernels the device was handed, in how many command
// buffers, and how much of the window's wall time it spent running them.
// `steps` > 0 (a decode loop's iterations) adds per-step figures.  Read
// only under the debug flag: the counters cost nothing to keep and nothing
// to leave unread.
std::string DispatchDelta(const mx::metal::DispatchStats& before,
                          const mx::metal::DispatchStats& after,
                          int64_t steps = 0);
// A snapshot for the END of a window: waits (bounded, 5 ms) for the
// completion handlers of every committed command buffer, so the GPU times
// of the last buffer -- finished on the device by the time a blocking eval
// returns, but booked on a Metal queue thread a few microseconds later --
// are in.  Debug-only, like every reader of these counters.
mx::metal::DispatchStats DispatchSnapshotSettled();

// Breaking reference cycles before a buffer-limit retry is an embedder's
// business, not the tape's: what pins the buffers mx::clear_cache cannot free
// is dead Python objects in refcycles (CLAUDE.md item 19) -- a config sweep's
// dropped model managers, each holding its parameters' device arrays -- and
// Python's cycle collector reaches them late: measured on CPython 3.14.4,
// whose old generation is collected incrementally, a 2M-object heap left 331
// such managers (~497k buffers) uncollected until Metal's cap refused the next
// execute (logs/jax0120/donfollow/gc-*.log).  The loader installs a hook that
// runs a full gc.collect (src/jax_plugins/metal/__init__.py, through the
// plugin's `metaljax_native_set_gc_hook`, metal/metal_c_pjrt.cc) and clears it
// at interpreter exit; with no hook -- a process with no interpreter, or a
// loader that predates the setter -- `gc_collect` is a no-op, which is the
// correct behaviour there: there are no cycles to break.  A plain function
// pointer, atomic because the exit-time clear may race a round; its argument
// is the requesting thread (`pthread_self`, which is what Python's
// `threading.get_ident()` returns on this platform), so that a hook can tell
// a request from inside that thread's own collection.  It returns nonzero
// when a full collection begun after the call has finished -- its own or
// another thread's -- and 0 when it returned without one: collection off,
// a forked child whose collector state died with its parent's threads, the
// asking thread's own collection running (which cannot end while that
// thread waits), or its own wait run out.  A caller whose retry is expensive
// tells those apart (`GcRound` below).
using GcHook = int (*)(uint64_t requester);
extern std::atomic<GcHook> g_gc_hook;
// host.cc: have the hook run, and say whether a collection was asked for
// (`gc_collect_round` below says how the round ended).  It
// runs only at a COLLECTION POINT (`GcCollectPoints` below), with a hook
// installed, and NEVER ON THE CALLING THREAD: one of the plugin's collector
// threads calls the hook for this request (ctypes takes the GIL there) while
// the caller waits for it with the submission lock yielded, for at most
// METALJAX_GC_TIMEOUT_MS
// (10 s; 0 turns the collection off), then goes on whether or not it
// finished.  The caller holds its program's run lock, and the collection
// runs arbitrary finalizers: one that blocked on a lock held by a thread
// waiting for this run wedged both threads for good when it ran here
// (host.cc has the lock analysis).
//
// Where that is -- inside an execute (metal_executable.cc `RunOnce`), and one
// compile point:
//   * Metal's live-buffer cap, at every rung that recovers from it -- the
//     tape's ladder (program.cc `run_recovering`), the eager and loop flushes
//     (runtime.cc `flush_eval`, `loop_eval`), a while body's and an msl
//     plan's retries (control.cc, msl.cc), RunOnce's evaluation of the outputs
//     and its dealias copies (`EvalRecovering`, `CopyApart`'s retry).  The
//     failure CLAUDE.md item 19 is about, and where a collection is the one
//     rung that can free what is pinned;
//   * the memory governor's HARD line, when an execute reaches it (its entry
//     admission, a hard flush, a loop sync point, the dealias copies' admit):
//     at most once a second, stall included (memory.cc `reclaim_hard`) -- a
//     run about to stall or be refused is where dead cycles' device memory is
//     worth a collection's 15-80 ms;
//   * a compile whose lowering met Metal's cap (metal_client.cc
//     `CompileAndLoad`: one more lowering after the collection), which holds
//     no plugin lock there -- the same inventory as an execute's.
// Nowhere else.  Not the governor's soft line (memory.cc `reclaim`) nor the
// ingest cadence (runtime.cc `ingest_account`): those are a step's and a
// transfer's own paths, and a collection there cost 8% of a pressured decode
// step and 10-25% of a 256 MB transfer loop
// (logs/jax0120/donfollow/review1-semantics/squeeze.log,
// review1-regression/ab-summary.txt).  And not outside those collection
// points -- a transfer, a MetalBuffer relayout or copy, a pack wave (`Tape`,
// and the fused lowering it runs) -- whose callers keep state of their own
// under the submission lock (MetalBuffer's fields; the executable's
// `fuse_mu_`, held across the pack wave), which a yield would hand to another
// thread mid-change: two threads repacking one projection pack under a tight
// budget deadlocked on exactly that
// (logs/jax0120/donfollow/review1-semantics/dl-FIX.sample.txt).  A
// collection point is a place `Program::run`'s design already yields the
// lock -- a host callback's -- or, the compile, one that holds nothing to
// yield, and nothing else.
//
// One collector thread per concurrent request: the pool grows with the
// requests (host.cc, THE ROUNDS), so a request from inside the collection
// other rounds are waiting out is answered at once however many wait.
bool gc_collect();
// The same round, saying how it ended: kNone -- no request was posted (not
// a collection point, no hook, METALJAX_GC_TIMEOUT_MS=0, a collector's own
// thread, or a round already past the bound); kTimedOut -- posted, and not
// answered inside the bound (a finalizer blocked: whatever it was to free
// is still pinned); kDeclined -- the hook returned 0 for it, having run no
// collection (`GcHook`: above all, a finalizer of the asking thread's own
// collection reached this point, and that collection frees nothing until
// the asking thread lets it finish); kCollected -- the hook returned once a
// full collection begun after the request had finished.  `gc_collect` is
// `!= kNone`, which is what a recovery rung that clears and retries anyway
// needs; a caller whose retry is expensive (a compile's second lowering)
// waits for kCollected.
enum class GcRound { kNone, kTimedOut, kDeclined, kCollected };
GcRound gc_collect_round();
const char* gc_round_name(GcRound round);

// The collector pool's lifecycle, for its native test
// (metal/gc_collector_test.cc) only: how long a collector thread beyond the
// kept ones idles before it exits (30 s), and what the pool holds now --
// threads running, of those idle, the slots ever made and the ones free,
// and the slots whose thread is inside a call (`busy`).
void gc_collector_set_idle_exit_for_test(std::chrono::milliseconds idle);
struct GcCollectorState {
  int threads = 0;
  int idle = 0;
  int slots = 0;
  int free_slots = 0;
  int busy = 0;
};
GcCollectorState gc_collector_state_for_test();

// Whether `gc_collect` may run on this thread: off unless a scope turns it
// on.  RunOnce turns it on for its entry admission and from the run onward
// (not for the arguments, MetalBuffer state, or the tape, `fuse_mu_`); a host
// callback turns it off for the user's handler, whose own calls into the
// plugin decide for themselves.  Each scope restores what it found, so a
// RunOnce nested in a callback composes.
class GcCollectPoints {
 public:
  explicit GcCollectPoints(bool on);
  ~GcCollectPoints();
  void set(bool on);
  GcCollectPoints(const GcCollectPoints&) = delete;
  GcCollectPoints& operator=(const GcCollectPoints&) = delete;

 private:
  bool saved_;
};

// The embedder's SUBMISSION lock, given up for the stretches of a run that
// wait on something other than MLX (the plugin's `SubmissionLock`,
// metal/metal_stream.h, serializes every MLX evaluation in the process).
// Four such waits yield it (host.cc's lock inventory, at `gc_collect`, is the
// whole picture), and holding the lock across any of them is a deadlock or,
// for the bounded one, a stall:
//   * a host callback (host_callback.cc): the embedder's handler takes the
//     GIL, and a thread that holds the GIL -- jaxlib converting a device
//     array to numpy holds it across the PJRT call -- may be waiting on the
//     submission lock (lock-order GIL -> submission vs submission -> GIL);
//   * `Program::run` waiting for ANOTHER thread's run of the same program,
//     which may be inside such a callback and need the lock back to finish;
//   * `gc_collect` (host.cc) waiting for the plugin's collector thread, whose
//     finalizers release metal arrays and may execute programs, which take
//     the lock (bounded by METALJAX_GC_TIMEOUT_MS);
//   * `Tape` (metal_executable.cc) waiting on a busy `fuse_mu_`, whose holder
//     may need the lock back -- in the shipped configuration it cannot be
//     busy there (its holder holds the submission lock), and the yield keeps
//     it so should anything inside ever yield.
// `release` gives up every level the calling thread holds and returns how
// many (0: it held none, or the lock is off); `reacquire` takes that many
// back.  `hold` / `unhold` take and give back ONE level (recursively: a
// thread that holds the lock already just counts one more), for a runtime
// path reached from outside any entry point that holds it
// (`retire_after_throw`'s `lock`).  Installed once, before any program runs;
// unset in an embedder with no such lock, where yielding is a no-op.  Nothing
// in a yielded stretch may evaluate MLX on this thread except through an
// entry point that takes the lock itself.
struct SubmissionYieldHooks {
  int (*release)() = nullptr;
  void (*reacquire)(int) = nullptr;
  void (*hold)() = nullptr;
  void (*unhold)() = nullptr;
};
extern SubmissionYieldHooks g_submission_yield;

class SubmissionYield {
 public:
  SubmissionYield()
      : held_(g_submission_yield.release != nullptr
                  ? g_submission_yield.release()
                  : 0) {}
  ~SubmissionYield() {
    if (held_ > 0) g_submission_yield.reacquire(held_);
  }
  SubmissionYield(const SubmissionYield&) = delete;
  SubmissionYield& operator=(const SubmissionYield&) = delete;

 private:
  int held_;
};
void trim_cache(int64_t bytes);   // bound MLX's pool without dumping it
int64_t phys_footprint();         // this process's footprint, or -1

// Everything a flush point knows about the PROGRAM it is inside -- the two
// counters `flush_bound`'s rules are written over, kept per program (not per
// call) so a main pays its introductory trims once in its life rather than at
// every step. Racy under METALJAX_CONCURRENT_EXECUTE in exactly the way
// `g_stats` is, and as harmlessly: these decide a watermark.
struct FlushState {
  // P27: how many HARD eager flushes this program has taken -- what separates
  // an eager MAIN (maxtext's training step: one call, hundreds of flushes, a
  // live set a fraction of its traffic) from the small one-flush programs a
  // model load is thousands of.
  int64_t flushes = 0;
  // P28: the high and low water of the program's own LIVE set, sampled at its
  // hard flushes (`mx::get_active_memory`, i.e. what the program HOLDS, never
  // what the pool caches -- so it is independent of the bound being decided,
  // which is what makes it usable as evidence for that bound). Monotone: they
  // only ever move apart, so the grant they imply cannot oscillate. -1 until
  // the first flush has been seen.
  int64_t live_hi = -1;
  int64_t live_lo = -1;

  void observe_live(int64_t live) {
    if (live < 0) return;
    live_hi = live_hi < 0 ? live : std::max(live_hi, live);
    live_lo = live_lo < 0 ? live : std::min(live_lo, live);
  }
  // What this program has proven it cycles: 0 until two different live-set
  // readings have been seen.
  int64_t swing() const {
    return (live_hi < 0 || live_lo < 0) ? 0 : live_hi - live_lo;
  }
  // ...and the most it has ever held at once, which is the other half of what
  // it can be cycling. 0 until the first reading.
  int64_t peak_live() const { return live_hi < 0 ? 0 : live_hi; }
};

// What a flush may leave cached: `cache_now` is the pool it found, `st` the
// program's own counters (see FlushState).
int64_t flush_bound(int64_t cache_now, const FlushState& st);
void debug_line(const std::string& line);
void debug_print(const std::string& msg);
void flush_eval(const std::vector<mx::array>& arrays, bool hard);
void loop_eval(const std::vector<mx::array>& arrays);
void loop_submit(const std::vector<mx::array>& arrays);
void loop_account(int64_t cost_units);
void loop_flush(const std::vector<mx::array>& arrays, int64_t cost_units);
void ingest_account(int64_t bytes);
int64_t item_int(const mx::array& a);
bool item_bool(const mx::array& a);
bool loop_item_bool(const mx::array& a);

// --------------------------------------------------------------------------
// the memory governor (memory.cc — the no-panic contract)
// --------------------------------------------------------------------------
//
// Everything above bounds what METALJAX holds. This bounds what the MACHINE
// is asked to hold, because both kernel panics happened with every metaljax
// number healthy: a full page cache, a drained free list and a load still
// pulling pages in. The governor reads the machine (`host_statistics64`, the
// kernel pressure level) as well as the process, degrades first (trim, pace,
// stall) and refuses last, and it hands consumed checkpoint pages back to the
// OS instead of leaving them for a reclaimer to fight over.

struct MemSample {
  int64_t footprint = -1;   // this process (task_info), or -1
  int64_t total = 0;        // hw.memsize
  int64_t free = 0;         // free pages, speculative NOT counted
  int64_t file = 0;         // file-backed (the page cache)
  int64_t claimed = 0;      // wired + anonymous + compressor: unreclaimable
  int64_t purgeable = 0;
  int pressure = 1;         // 1 normal, 2 warning, 4 critical
  uint64_t stamp_ns = 0;
  // Which copy of the kernel's page counters this reading started from (a
  // hash of host_statistics64's answer, 0 if it failed): the kernel
  // rate-limits that call and hands back an identical cached copy, so an
  // unchanged signature means "not a new answer" (memory.cc `read_machine`).
  uint64_t counters_sig = 0;
  // Whether `free`, `file` and `purgeable` are the LIVE counts and `claimed`
  // the copy's moved by them (memory.cc `read_machine`), and by how much
  // that moved `claimed` from the copy's own figure.
  bool live = false;
  int64_t copy_lag = 0;
};

struct MemGovernor {
  bool on = true;               // METALJAX_MEM_GOVERNOR=0 turns it all off
  int64_t budget = 0;           // METALJAX_MEM_BUDGET_MB (this process)
  int64_t sys_ceiling = 0;      // METALJAX_MEM_SYS_MB (machine, claimed)
  int64_t free_floor = 0;       // METALJAX_MEM_FREE_FLOOR_MB (soft line)
  int64_t stall_ms = 5000;      // METALJAX_MEM_STALL_MS before refusing
  int64_t sample_ns = 20000000; // METALJAX_MEM_SAMPLE_US between samples
  int64_t advise_min = 0;       // METALJAX_INGEST_ADVISE_KB (0 = off)
  int64_t sweep_min = 0;        // METALJAX_INGEST_SWEEP_MB (0 = off): the
                                // smallest mapping the ingest sweep touches
  int64_t throttle_bps = 0;     // METALJAX_MEM_THROTTLE_KBPS under pressure
};

extern MemGovernor g_gov;

// Where a governor admit comes from, which is also what its refusal names
// ("metaljax out of memory at <where>").  kCopy is a buffer copy outside any
// execute (MetalBuffer: CopyToMemorySpace -- device_put(may_alias=False), the
// memory-kind moves -- and a layout's relayout): bulk bytes like a transfer's,
// and paced like one under pressure, but not a transfer from the host.
enum class MemWhere { kIngest, kFlush, kExecute, kCopy };

void configure_governor(bool on, int64_t budget_bytes, int64_t sys_bytes,
                        int64_t free_floor_bytes, int64_t stall_ms,
                        int64_t sample_us, int64_t advise_min_bytes,
                        int64_t sweep_min_bytes, int64_t throttle_kbps);
int64_t machine_memory();          // hw.memsize
int memory_pressure_level();       // the kernel's own ladder
MemSample read_machine();          // one uncached reading
MemSample governor_sample(bool force);   // ...the cached one
bool governor_pressured();         // the cached verdict (the ingest pacer)
bool governor_squeezed();          // ...the harder one (the flush's veto)
void governor_admit(int64_t want, MemWhere where);
// ...and the bytes it admitted are resident now: a big admit takes a reading
// (bookkeeping only, never refuses; memory.cc `governor_resident`).
void governor_resident(int64_t bytes);
// A second copy of `bytes` coming into being -- a pack, a relayout, a copy to
// a fresh buffer: `governor_admit` first, then `make` (which evaluates the
// bytes, leaving them resident -- or reports its own failure in a status of
// its own, as Relaid and CopyToMemorySpace do; the admitted bytes then
// over-state until the next reading, bookkeeping only), then
// `governor_resident`.  The refusal comes back as its text, and then `make`
// never ran -- so a caller can turn it into a status without also catching
// what `make` throws, which propagates as it would have; nullopt when the
// copy was admitted and made.
template <typename Make>
std::optional<std::string> governed_copy(int64_t bytes, MemWhere where,
                                         Make&& make) {
  try {
    governor_admit(bytes, where);
  } catch (const std::exception& e) {
    return std::string(e.what());
  }
  std::forward<Make>(make)();
  governor_resident(bytes);
  return std::nullopt;
}
// The question without the ladder: would `want` more resident bytes stay
// under both hard lines and off the squeeze line RIGHT NOW? Reads the cached
// sample; never reclaims, stalls or refuses -- for an OPTIMIZATION that has
// a cheaper shape to fall back to (the submit-ahead step, control.cc).
bool governor_fits(int64_t want);
int64_t release_page_cache(const void* data, int64_t bytes);
// ...and the same for every large read-only file mapping THIS PROCESS holds,
// which is what a loader that copies before `device_put` needs.
int64_t sweep_page_cache(int64_t min_region_bytes);
// A governor refusal, told apart from every other failure by its message (the
// plugin builds without RTTI, and `is_resource_limit` sets the precedent).
bool is_oom(const std::exception& e);

// A permutation that changes nothing; gather, scatter and msl all ask.
inline bool is_identity_perm(const std::vector<int>& p) {
  for (size_t i = 0; i < p.size(); i++)
    if (p[i] != static_cast<int>(i)) return false;
  return true;
}

// --------------------------------------------------------------------------
// the tape
// --------------------------------------------------------------------------
//
// Attribute layouts, by opcode (all int64; shapes/perms carry their own
// rank so a reader never needs the IR again):
//
//   unary / binary / select / clamp   (none)
//   kCompare            [direction]            0=EQ 1=NE 2=LT 3=LE 4=GT 5=GE
//   kConvert            [dtype, complex->real?]
//   kReducePrecision    [arm, exponent_bits, mantissa_bits]
//                       arm: 0 identity, 1 via bf16, 2 via f16, 3 general
//                       (the general arm's f16/bf16 operands compute in f32
//                       and cast back, which is where `orig` comes from)
//   kReshape            [rank, shape...]
//   kTranspose          [rank, perm...]
//   kBroadcastInDim     [transpose?, in_rank, perm...,
//                        out_rank, interim..., out_shape...]
//   kSlice              [rank, start..., stop..., strides...]
//   kConcatenate        [axis]
//   kIota               [dim, ramp_dtype, dtype, rank, shape...]
//   kConstant           (none, or [rank0_buffer]) — the value rides in
//                       `payload`; the flag says it is a one-element buffer
//                       standing in for a rank-0 f32 MLX would otherwise
//                       bake into Metal source as a lossy %.7g literal
//   kReduce             [kind, ndims, dims...]  kind: 0 sum 1 prod 2 max
//                                               3 min 4 any 5 all
//   kArgReduce          [is_max, dim]           two results: (value, index)
//   kShift*             [static?, amount, bits] see shift_guard
//   kDotGeneral         [lrank, lperm..., rrank, rperm..., B, M, K, N,
//                        out_dtype, out_rank, out_shape..., kind, chunk,
//                        batch side, batch groups, batch tail]
//                       kind: 0 float matmul, 1 exact-f32 K-chunks,
//                             2 int64 outer product, 3 the same in bool
//                       batch side selects the MIDDLE-contracted arm, which
//                       reads that operand where it lies instead of copying
//                       it into the plain merge: 0 off, 1 the rhs (viewed
//                       [B, G, K, Ntail]), 2 the lhs ([B, G, Mtail, K])
//   kBitcastConvert     [dtype, kind]           kind: 0 same width,
//                                               1 narrowing, 2 widening
//                       [dtype, kind, rank, out shape..., bits] for a
//                       sub-byte (i4/ui4, i2/ui2, and the codes of an
//                       f4/f6 end) end: kind 3 in place, 4 pack,
//                       5 unpack, 6 empty; kind 7 (two sub-byte ends of
//                       different widths) appends [in bits, out bits]
//   kNarrowCodec        [mode, out dtype]       mode 0: encode float16
//                       storage through ins[1] (65536 uint8 codes, indexed
//                       by the storage bits); 1: encode E8M0's float32
//                       storage (arithmetic on the bits, no table);
//                       2: decode uint8 codes through ins[1] (256 storage
//                       bit patterns, uint16 or uint32) and view the result
//                       as `out dtype`
//   kDynamicSlice       [rank, clamp bounds..., sizes..., <start plan>]
//   kDynamicUpdateSlice [rank, clamp bounds..., <start plan>]
//                       (sizes = update's shape)
//                       <start plan> = [nstart, (axis, is_const, value)
//                       x nstart]: the axes that get a start at all, with
//                       a constant one already clamped.  Every other axis
//                       starts at zero, which is what MLX does with an axis
//                       outside the list -- see metal_lowering.cc
//                       `AppendStartPlan` for why the zeros are worth not
//                       building.
//   kGather             [empty?, out dtype, [out shape],
//                        [batch shape], split?, index_vector_dim,
//                        [slice sizes], <index plan>, [reshape], [perm]]
//                       empty? stops the attrs right there: the result is
//                       zeros of the declared shape
//   kScatter            [method, strategy, [batch shape], split?,
//                        index_vector_dim, <index plan>,
//                        [update slice shape], [updates perm],
//                        [updates shape],
//                        strategy 1: [mask shape] (the neutral value is in
//                                    `payload`)
//                        strategy 2: pad position, pad width, extent
//                        strategies 3 and 4: nothing]
//                       method: 0 set 1 add 2 mul 3 max 4 min 5 sub
//                               6 complex multiply, as gather-multiply-set
//                               7 an APPLY body under `unique_indices`,
//                                 likewise: gather the current values, run
//                                 region 0 on (old, update), set
//                               8 the same body with NO promise: one update
//                                 at a time, in row-major update order
//                       strategy: the OOB-drop rule — 0 none, 1 neutral
//                       value, 2 dummy pad, 3 and 4 the single-window SET
//                       (`mx::slice_update`, whose one pass replaces the pad's
//                       three): 3 when the start is provably in bounds so the
//                       drop cannot fire, 4 when it is not and the drop is a
//                       window-sized read-back (METALJAX_SCATTER_APPEND).
//                       Second, ahead of everything
//                       variable-length, so it can be read at a glance.
//                       methods 7 and 8 append [ncaps] right after [updates
//                       shape]
//                       and ahead of the strategy's own extras, which is
//                       where the handler's cursor is when it needs it; its
//                       captures are the trailing `ins`, after the three
//                       scatter operands.
//   kSelectAndScatter   [rank, window dims..., strides..., pad lo/hi pairs...,
//                        is_max, comb, fold, slab dim, slab rows]
//                       comb: 0 add 1 or 2 and; fold: 1 / 2 = the select
//                       folded over the window offsets sequentially / one
//                       dimension at a time, 0 = an argmax over the
//                       materialized windows, in slabs along `slab dim`
//                       (-1: one piece; metal_lowering.cc `DecideWindow`)
//                       (the select is a compare, the scatter an add/or/and:
//                        both bodies are read structurally at lowering, as
//                        ops/reduction.py read them)
//   <index plan>        n, then n quads (kind, a, b, operand axis):
//                       kind 0 = index-vector component `a`, clamped to
//                       [0, b]; kind 1 = an iota of length `a` at batch
//                       position `b`; kind 2 = a constant zero
//   kWhile              [ncarry, ncond_caps, nbody_caps, counted, k,
//                        bound_kind, bound, cost, period, chunkable, kmax,
//                        body_compile_max, body_bytes]
//                       body_bytes: the lowering's estimate of the device
//                       bytes one iteration materializes, net of its
//                       write-only accumulators (the gate's `real=`); the
//                       loop in-flight bound's static half. Optional: a tape
//                       without it (12 attrs) never engages that bound.
//                       regions [cond, body]; ins [carry..., cond caps...,
//                       body caps...]; bound_kind 0 static N, 1 carry index,
//                       2 index into the cond's captures
//   kIf / kCase         [ncaps_0, ncaps_1, ...] one per region
//                       regions = the branches; ins [pred/index, caps...]
//   kConv               documented beside its handler (ops_conv.cc): three
//                       layout permutations, the window attributes, and the
//                       arm the result dtype selected
//   kQmm/kSdpa/kMoe*    documented beside their handlers — the M4 emits'
//                       layouts are long enough to want reading in place,
//                       and they are read with a Cursor, not by index
//   kKvStarts           [D]; ins [const_m, bound_m, sel_m, raw_0..raw_D-1]
//                       (three int32 [n, rank] payload constants); result
//                       int32 [n, rank], row i = the start vector of the
//                       i-th in-place cache update: const_m + sum_d
//                       where(sel_m == d+1, clip(raw_d, 0, bound_m), 0)
//   kKvUpdate           [row, rank, axes...]; ins [cache, update, starts]:
//                       mx::slice_update(cache, update, starts[row], axes)
//                       -- the update already has the cache's rank
//   kDepends            []; ins [x, dep...]: x, ordered after every dep
//                       (mx::depends) -- no data moves
//
// A region is a Program of its own, whose arguments are the region block's
// arguments followed by its CAPTURES -- the values it reads from enclosing
// scopes, resolved to parent slots at lowering. That is the whole of the
// nesting: no environment is shared, so a sub-program is compiled, replayed
// and reasoned about exactly like a top-level one.

class Program;
class MslPlan;

// The handler of an op that computes off the device (LAPACK, jax's callbacks:
// ops/callbacks.py). The tape holds it as an opaque callable and knows nothing
// about what is on the other side -- in Stage 1 the nanobind adapter wrapped a
// Python handler into one of these and took the GIL INSIDE the wrapper, which
// was the whole of what a host call cost the interpreter-free core.
using HostFn =
    std::function<std::vector<mx::array>(const std::vector<mx::array>&)>;

struct Entry {
  int op;
  std::vector<int> ins;
  std::vector<int> outs;
  std::vector<int64_t> attrs;
  // Float attributes. Only the recognizer emits have any: an attention's
  // scale and a mask sentinel are real numbers, and squeezing them through
  // the integer vector would be a bit-pattern encoding nobody could read.
  std::vector<double> fattrs;
  std::optional<mx::array> payload;  // kConstant only
  // An emulated dtype code whose grid every result of this entry is rounded
  // onto, or -1. Applied by `Program::step`, once, AFTER the family handler
  // has written its results -- deliberately not inside the handlers. The
  // Python engine spent this rule at three sites (the unary wrapper, the
  // binary wrapper and `_convert`, ops/elementwise.py `_regrid` and
  // `_maybe_wrap4`), and a per-site flag here would be a rule a new handler
  // can forget: forgetting it is a WRONG ANSWER, not a decline, since the
  // storage dtype is legal either way. One site cannot be forgotten.
  int64_t regrid = -1;
  std::vector<int> drops;            // slots whose last use is this op
  std::vector<std::shared_ptr<Program>> regions;  // control flow only
  int64_t bytes = 0;  // estimated result bytes, for the eager flush cadence
  // M5b. `msl`: a generated persistent kernel for this loop (the entry
  // still carries the interpreted loop in `regions`, as the fallback).
  // `host`: the handler of an op that computes on the host, the one place a
  // native run leaves the tape (empty for every other opcode).
  std::shared_ptr<MslPlan> msl;
  HostFn host;
};

// Sequential reader for the attribute vectors the M4 emits carry: they are
// long enough (three shape recipes for one attention) that positional
// indices would be unreadable on both sides. The layouts are documented
// beside each handler; tape.py wrote them in this order, and
// metal_lowering.cc still does.
class Cursor {
 public:
  explicit Cursor(const std::vector<int64_t>& at) : at_(at) {}
  int64_t next() {
    if (p_ >= at_.size()) throw std::invalid_argument("tape: attrs underrun");
    return at_[p_++];
  }
  bool flag() { return next() != 0; }
  std::vector<int> vec() {
    int64_t n = next();
    std::vector<int> v(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; i++) v[i] = static_cast<int>(next());
    return v;
  }
  std::vector<int64_t> vec64() {   // strides, which are int64 in MLX
    int64_t n = next();
    std::vector<int64_t> v(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; i++) v[i] = next();
    return v;
  }
  bool done() const { return p_ >= at_.size(); }
  mx::Shape shp() {
    int64_t n = next();
    mx::Shape s(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; i++)
      s[i] = static_cast<mx::ShapeElem>(next());
    return s;
  }

 private:
  const std::vector<int64_t>& at_;
  size_t p_ = 0;
};

// Plans this thread has traced into a compiled graph and never proven. The
// list lives across the whole of one Program::run, which settles the call
// synchronously while it is non-empty; thread-local because a trace happens
// on the calling thread and two threads may run different executables at
// once.  A run reached from inside another -- a host callback calling a
// different program on the same thread -- starts an empty list of its own,
// and the outer run gets its own back when the inner one returns or throws
// (Program::run's `KeepPending`).
extern thread_local std::vector<MslPlan*> t_msl_pending;

// --------------------------------------------------------------------------
// P49: LOOP-POSITION SPECIALIZATION (default ON; METALJAX_LOOP_SPECIALIZE=0 off)
// --------------------------------------------------------------------------
//
// A counted loop's body is compiled ONCE and replayed at every position, so
// the layer index is a loop-carried VALUE and every read of a per-layer stack
// is a DYNAMIC slice: `compute_dynamic_offset` (a kernel) plus the window
// copy, and likewise for the `dynamic_update_slice` writes into the stacked
// accumulators a scan carries.  On the DeepSeek-V2-Lite decode step that is
// 1,188 dispatches per token, 36 % of everything, for index arithmetic whose
// answer the chunk plan already knows: chunk i of a `trip=26 K=2` replay runs
// exactly positions `start + 2i` and `start + 2i + 1`.
//
// So: compile the body once PER CHUNK, with the start indices of the slices
// whose starts depend only on the counter resolved on the HOST.  Those become
// `mx::slice(a, Shape, Shape)` -- `shared_buffer_slice`, a VIEW, zero
// dispatches -- and `mx::slice_update(a, upd, Shape, Shape)`, which keeps the
// same donation test and the same window copy and drops only the offset
// kernel.  Bit-identical by construction: the value folded is the one the
// handler's own `clip(astype(x, int32), 0, bound)` computes, evaluated
// eagerly by MLX rather than on the device, and the copy that moves the bytes
// is the same one.
//
// The counter chain is LEFT IN THE GRAPH.  The body still returns
// `add(counter, 1)` at the counter's carry position, so no carry output
// becomes a baked constant (the 0.2.2 equal-constant-output hazard is not
// touched), the recognizer emits that take the index as a gather operand
// (`stacked_dot`, `ragged_idx`) still read it, and no fused elementwise
// kernel gains a new rank-0 constant -- which is what keeps MLX's
// `build_lib_name` from multiplying the generated Metal libraries by the
// variant count.  The fold reaches slice SPELLINGS and nothing else.

// The resolved start indices of one loop body's dynamic slice/update entries
// at ONE loop position.  Built by `Program::loop_spec`, cached per position
// for the life of the program (a decode loop replays the same positions once
// per token).
struct LoopSpec {
  int64_t pos = 0;
  // Entry -> one resolved start per START PLAN axis, in plan order. Keyed by
  // the Entry's address, which is stable: `ops_` is filled at build time and
  // never touched again, and the table is built from the same vector the
  // walk reads. (Never id()-keyed transients -- CLAUDE.md item 16.)
  std::unordered_map<const Entry*, std::vector<int32_t>> starts;
  int64_t nslice = 0;    // folded dynamic_slice entries
  int64_t nupdate = 0;   // folded dynamic_update_slice entries
  int64_t ntotal = 0;    // DS/DUS entries in the body, folded or not
  int64_t folded() const { return nslice + nupdate; }
};

// The body whose SPECIALIZED variant this thread is tracing, and the table
// its dynamic slices read.  Thread-local because a trace happens on the
// calling thread; `prog` makes it inert for every other program, so a nested
// region walked inside the same trace (an inner while's body, a reduce's
// fold) sees no frame of its own and keeps the dynamic spelling.
struct SpecFrame {
  const Program* prog = nullptr;
  const LoopSpec* spec = nullptr;
};
extern thread_local const SpecFrame* t_spec_frame;

// Is the rewrite enabled at all (default on since 2026-09-21;
// METALJAX_LOOP_SPECIALIZE=0 turns it off), and how many variants may one
// loop build (METALJAX_LOOP_SPECIALIZE_MAX, 32)?  Read as static locals
// rather than `Config` fields: the loader passes `configure` a fixed
// argument list, and a perf knob has no business changing it.
bool LoopSpecializeEnabled();
int64_t LoopSpecializeMax();

class Program {
 public:
  explicit Program(int num_slots, int num_args);
  ~Program();

  Program(const Program&) = delete;
  Program& operator=(const Program&) = delete;

  void add(int op, std::vector<int> ins, std::vector<int> outs,
           std::vector<int64_t> attrs, std::optional<mx::array> payload,
           std::vector<int> drops,
           std::vector<std::shared_ptr<Program>> regions, int64_t bytes,
           std::vector<double> fattrs, std::shared_ptr<MslPlan> msl,
           HostFn host, int64_t regrid = -1);

  // `copies` are output POSITIONS whose array may not be handed out as it
  // is: it could be one of the program's own constants (which the Program
  // holds for the life of the executable, so two calls would share a
  // buffer) or an input's array reaching an output through no-ops. Which
  // ones those are is a static property tape.py worked out; making the copy
  // here is XLA's no-alias contract, the half object identity cannot
  // express across the language boundary.
  void set_outputs(std::vector<int> outs, std::vector<int> copies);

  // Whether this program's tape is traced through mx::compile, and which of
  // its outputs need anchoring when it is. BOTH decided by the tape builder:
  // the cost and byte estimators that gate compilation live there (Stage 1's
  // ops/control.py, now metal_lowering.cc), and re-deriving them here would
  // be a second opinion nothing keeps in step with the first.
  void set_compile(bool on, std::vector<int> anchors, int64_t max_repeat);

  std::vector<mx::array> run(std::vector<mx::array> inputs);

  // One call of this program's tape: the compiled graph when it has one,
  // the op-by-op walk otherwise. `in_trace` says an enclosing mx::compile
  // is already tracing us, which forbids both a nested compile and any
  // sync point (there is nothing to evaluate: the values are tracers).
  std::vector<mx::array> call(const std::vector<mx::array>& inputs,
                              bool in_trace);

  // `repeat` applications of this program's tape as one compiled graph.
  // Bodies are compiled per repeat count (one chunked replay of K
  // iterations is a different graph from a single step), and each variant
  // gets a cache id of its own.
  const std::function<std::vector<mx::array>(const std::vector<mx::array>&)>&
  compiled(int repeat);

  bool may_compile(int repeat) const;

  // A compiled path failed at CALL time. Every such failure is permanent
  // for this program (MLX will reject the same graph again), so drop the
  // compiled variants and never build another.
  void drop_compiled();

  // Settle the FIRST call of a compiled variant, once, with a blocking eval
  // (compile.cc). A compiled call only BUILDS a graph; MLX generates the
  // fused Metal kernels -- and any msl kernel traced into it -- at EVAL. So
  // until one call has been evaluated, the variant may still fail to build,
  // and WHERE that failure surfaces is the whole point: raised from a
  // blocking eval it is an exception the recovery ladder catches, raised
  // from `mx::async_eval` it leaves MLX's per-stream events attached to
  // every array the abandoned walk had already visited and never signals
  // them, so the next blocking eval of one of those arrays waits forever
  // (`Event::wait` -> `waitUntilSignaledValue(..., -1)`). That is the 0.11.6
  // wedge, and this is the rule that makes it unreachable: nothing unproven
  // is ever submitted asynchronously (runtime.cc `loop_submit`).
  //
  // Costs one host-device sync per variant per program LIFETIME -- an
  // executable's shapes are fixed, so one buildable call proves every later
  // one, and the steady state runs the `proven` compare and nothing else.
  void prove_compiled(int repeat, const std::vector<mx::array>& outs);

  bool compiled_dropped() const { return compile_disabled_; }
  bool no_chunk() const { return no_chunk_; }
  void set_no_chunk() { no_chunk_ = true; }

  // --- P49, loop-position specialization (see LoopSpec above) -------------

  // The start indices this body's dynamic slices/updates take at loop
  // position `pos`, or nullptr if nothing there can be folded.  `counter`
  // is the loop's counter carry as the caller holds it -- its DTYPE, not
  // its value: the position is `start + j`, which `AnalyzeCounted` proved.
  //
  // How the values are found, and why they are the ones the traced body
  // would compute: seed the counter's slot with `pos`, forward-propagate
  // through the entries whose inputs are ALL seeded (constants included) and
  // whose opcode is one of the small integer ops a start index is spelled
  // with, running each through `Program::step` -- the real handlers, so no
  // folding semantics are written twice -- then evaluate each slice's start
  // with the handler's own clip expression and read the integer back.  An
  // entry that throws, or that produces anything but a small integer array,
  // is simply not static and its slice keeps the dynamic spelling.
  const LoopSpec* loop_spec(int counter_slot, mx::Dtype counter_dtype,
                            int64_t pos);

  // `repeat` applications of this body as one compiled graph, with the
  // slices of application r folded to `specs[r]`.  Keyed by (repeat, pos0):
  // a variant is only ever called at the position it was built for, which
  // `run_chunked` computes from the same `start` the spec did.
  const std::function<std::vector<mx::array>(const std::vector<mx::array>&)>&
  compiled_spec(int repeat, int64_t pos0,
                const std::vector<const LoopSpec*>& specs);
  void prove_spec(int repeat, int64_t pos0,
                  const std::vector<mx::array>& outs);

  // Specialization state, one-way like every other compiled-path decision:
  // 0 undecided, 1 specializing, 2 declined for the life of the program.
  int spec_state() const { return spec_state_; }
  void set_spec_state(int s) { spec_state_ = s; }
  // A specialized variant failed at build or call time. Drop every one of
  // them and never build another; the generic variant is always correct.
  void drop_spec();

  // Should `run_chunked` narrate its schedule for this (trip, K)?  True the
  // first time a body runs chunked with a given pair -- a decode loop
  // replays the same plan once per token, and one line says it.  Debug
  // only (control.cc `run_chunked`); the state moves whenever the plan does,
  // so a loop whose trip count comes from a carry narrates each new one.
  bool narrate_chunk_plan(int64_t trip, int64_t k) {
    if (chunk_plan_trip_ == trip && chunk_plan_k_ == k) return false;
    chunk_plan_trip_ = trip;
    chunk_plan_k_ = k;
    return true;
  }

  // The same, for the loop in-flight window a run of this body settled on
  // (control.cc `LoopWindow`): one line per distinct (group or K, keep).
  bool narrate_window(int64_t group, int64_t keep) {
    if (window_group_ == group && window_keep_ == keep) return false;
    window_group_ = group;
    window_keep_ = keep;
    return true;
  }

  size_t num_ops() const { return ops_.size(); }
  int num_slots() const { return nslots_; }
  int num_args() const { return nargs_; }

  // opcode -> how many entries carry it, THIS program and its regions.
  // For the tests: it is what says a recognizer's root really became its
  // fused op on the tape rather than the literal chain it replaces —
  // including inside a decode loop's body, which is its own Program.
  void tally(std::map<int, int64_t>& counts) const;

  // Does running this program read anything back to the HOST? Every
  // control-flow op does: a while reads its trip count or its condition, an
  // if/case its predicate. So does a host call: it hands its operands to a
  // handler off the device, and whatever that handler does (print, callback)
  // is done by the time the entry returns. Structure, not policy -- read off
  // the tape itself so it cannot drift from what the tape actually holds.
  //
  // It is what says whether a loop body may be BUILT ahead of the condition
  // that decides whether it runs (run_while's pipelined path). Building a
  // graph is free and pure; a nested host read is neither -- it would
  // evaluate real work at a carry the loop may be about to abandon, which
  // for a nested dynamic while is not even guaranteed to terminate, and for
  // an effect it would be a second print of a line the program never asked
  // for.
  bool reads_host() const;

  // Whether anything in this program (or its regions) leaves the tape for a
  // host call (a callback, or host LAPACK). Structure, not policy -- read off
  // the tape, like reads_host. Public for METALJAX_VERIFY_COMPILE's second
  // walk (metal_executable.cc), which must not run callbacks twice.
  bool has_host() const;

  // The storage this program HOLDS for its whole life: every kConstant
  // payload's buffer, here and in every region, as the `array::Data` it lives
  // in (sorted, distinct).  An output on one of them would be handed out
  // again by the next call -- two live jax arrays on one buffer, XLA's
  // no-alias contract broken -- which is what the executable's output check
  // compares against (metal_executable.cc `DealiasOutputs`): the static copy
  // rule (`set_outputs`' copies) knows a constant only through the ops it
  // calls views, and a handler that hands its operand straight back (a zero
  // pad, a reverse of unit axes, an exact reduce_precision) is not one.
  // Built once, on first use: payloads are settled leaves from lowering on
  // (metal_lowering.cc `Finish`), so their storage never moves, and the
  // Program keeps every one of them alive -- no address here is recycled
  // while it lives.
  const std::vector<const void*>& held_storage() const;

  // The op-by-op walk. `in_trace` is threaded rather than stored: the same
  // Program is walked both ways (a counted loop unrolls its body into an
  // enclosing trace and replays it eagerly on the next call), and a stored
  // flag would make that a race with itself.
  std::vector<mx::array> interpret(const std::vector<mx::array>& inputs,
                                   bool in_trace);

  // Peak number of slots the environment holds at once, from the drop
  // lists alone. The tests assert on it: it is what says liveness pruning
  // is really running, and a chain whose intermediates are not dropped
  // shows up here as a count that grows with the chain.
  int max_live() const;

 private:
  void check_slot(int s) const;

  // One entry, applied to the environment: hand it to each family in turn
  // (program.cc), then release the slots whose last use it was.
  void step(const Entry& e, std::vector<std::optional<mx::array>>& env,
            bool in_trace) const;

  // The op families. Each switches on the opcodes it owns, returns false
  // for everything else, and lives in the file named beside it; between
  // them they partition the enum above, which is what the `throw` at the
  // end of `step` asserts.
  bool step_elementwise(const Entry& e,
                        std::vector<std::optional<mx::array>>& env,
                        bool in_trace) const;   // ops_elementwise.cc
  bool step_shape(const Entry& e,
                  std::vector<std::optional<mx::array>>& env,
                  bool in_trace) const;   // ops_shape.cc
  bool step_linalg(const Entry& e,
                   std::vector<std::optional<mx::array>>& env,
                   bool in_trace) const;   // ops_linalg.cc
  bool step_reduce(const Entry& e,
                   std::vector<std::optional<mx::array>>& env,
                   bool in_trace) const;   // ops_reduce.cc
  bool step_index(const Entry& e,
                  std::vector<std::optional<mx::array>>& env,
                  bool in_trace) const;   // ops_index.cc
  bool step_emit(const Entry& e,
                 std::vector<std::optional<mx::array>>& env,
                 bool in_trace) const;   // emits.cc
  bool step_control(const Entry& e,
                    std::vector<std::optional<mx::array>>& env,
                    bool in_trace) const;   // control.cc
  bool step_rng(const Entry& e,
                std::vector<std::optional<mx::array>>& env,
                bool in_trace) const;   // ops_rng.cc
  bool step_conv(const Entry& e,
                 std::vector<std::optional<mx::array>>& env,
                 bool in_trace) const;   // ops_conv.cc
  bool step_host(const Entry& e,
                 std::vector<std::optional<mx::array>>& env,
                 bool in_trace) const;   // host.cc

  // A reduce whose fold is an arbitrary body, run pairwise over whole
  // arrays; the schedule is documented at the definition (ops_reduce.cc).
  std::vector<mx::array> generic_reduce(
      const std::vector<mx::array>& inputs,
      const std::vector<mx::array>& inits,
      const std::vector<mx::array>& caps, const std::vector<int>& keep,
      const std::vector<int>& dims, Program* body, bool in_trace,
      const mx::array* valid = nullptr) const;

  // A counted loop msl_scan planned into one generated kernel, and the
  // loop it falls back to when the kernel dies (msl.cc, control.cc).
  void run_msl(const Entry& e, std::vector<std::optional<mx::array>>& env,
               bool in_trace) const;
  void run_while(const Entry& e, std::vector<std::optional<mx::array>>& env,
                 bool in_trace) const;

  static void write_results(const Entry& e,
                            std::vector<std::optional<mx::array>>& env,
                            const std::vector<mx::array>& vals);

  // Settle a call that traced a kernel MLX has never built, and retire
  // the plan if it cannot be (msl.cc).
  void settle_msl(const std::vector<mx::array>& inputs,
                  std::vector<mx::array>& outs);

  // ...and, when a SECOND kernel fails on the very run that was recovering
  // from the first, retire every plan this program holds: with no Python
  // engine underneath, that is what makes the ladder terminate (msl.cc).
  void disable_msl_deep();

  // Drop every compiled graph here and in the regions (compile.cc).
  void drop_compiled_deep();

  // Erase every variant in `compiled_` and `spec_compiled_` from every MLX
  // compile cache that traced it, and clear both maps (compile.cc).
  void erase_compiled();
  void erase_spec_compiled();

  struct Compiled;
  // mx::detail::compile, wrapped to note each calling thread's cache.
  static void make_compiled(
      Compiled& c,
      std::function<std::vector<mx::array>(const std::vector<mx::array>&)>
          traced);

  // engine.execute's recovery policy, on the native side of the boundary:
  // a compiled path that fails hands the program to the eager one (which
  // is always correct), and buffer exhaustion clears and retries once.
  // Programs are pure, so a rerun is safe.
  std::vector<mx::array> run_recovering(
      const std::vector<mx::array>& inputs);

  // Readers for the shape and axis vectors an entry's attrs carry.
  static mx::Shape shape(const std::vector<int64_t>& at, size_t off,
                         int64_t n);
  static std::vector<int> axes(const std::vector<int64_t>& at, size_t off,
                               int64_t n);

  // The MLX compile caches (one PER THREAD since MLX 0.32.1, #4248) a
  // compiled variant has been traced into. compile.cc.
  struct CompileCaches;

  struct Compiled {
    std::uintptr_t id = 0;
    // Every thread that calls `fn` traces into its OWN MLX cache, so the
    // wrapper notes each one and erasing the variant erases from all of them
    // (compile.cc `erase_compiled`). Shared with `fn`'s closure.
    std::shared_ptr<CompileCaches> caches;
    std::function<std::vector<mx::array>(const std::vector<mx::array>&)> fn;
    // Has one call of this variant been SETTLED by a blocking eval? Until it
    // has, the graph is only built, never run: MLX generates the fused Metal
    // kernels at eval, so a library that will not build is still ahead of us.
    // See prove_compiled -- the rule is what keeps such a failure out of an
    // ASYNC submission, where it wedges the process rather than reporting.
    bool proven = false;
  };

  int nslots_;
  int nargs_;
  std::vector<Entry> ops_;
  std::vector<int> outputs_;
  std::vector<int> copies_;
  // M3: the compiled path. `compile_` and `anchors_` are Python's decision
  // (see set_compile); everything else is run-time state that only ever
  // moves one way -- toward the eager path, which is always correct.
  bool compile_ = false;
  bool compile_disabled_ = false;
  bool compile_probe_ = true;   // settle the first compiled call (run_recovering)
  bool no_chunk_ = false;
  int64_t chunk_plan_trip_ = -1;   // last narrated chunk plan (debug only)
  int64_t chunk_plan_k_ = -1;
  int64_t window_group_ = -1;      // last narrated in-flight window (debug)
  int64_t window_keep_ = -1;
  // P27 + P28: what this program's own flush history has established about
  // it -- the hard-flush count and the live-set water marks `flush_bound`'s
  // three rules read. See FlushState.
  FlushState flush_;
  mutable int reads_host_ = -1;   // lazily derived, never un-derived
  mutable std::once_flag held_once_;            // held_storage, once
  mutable std::vector<const void*> held_;
  void collect_held(std::vector<const void*>& out) const;
  int64_t max_repeat_ = 1;
  std::vector<int> anchors_;
  std::map<int, Compiled> compiled_;
  // P49. The specialized variants, keyed by (repeat, first position), and
  // the per-position start tables they were traced with -- which must
  // outlive the variants that captured them, so they are held here by
  // pointer and never rebuilt for a position already resolved.
  int spec_state_ = 0;
  int spec_counter_ = -1;   // the counter slot the cache was built for
  std::map<int64_t, std::unique_ptr<LoopSpec>> spec_cache_;
  std::map<std::pair<int, int64_t>, Compiled> spec_compiled_;
  // `run` mutates all of the run-time state above -- the compiled-graph
  // cache above all -- so two threads calling the SAME executable would race
  // on it (jax lets one jitted function be called from any number of
  // threads). One lock per program serializes those and nothing else;
  // distinct executables still run concurrently. An embedder that holds an
  // interpreter lock must drop it before calling `run`, never after: a
  // waiter here holding the GIL would deadlock against the holder's host
  // callbacks, which take it (the trampoline) while this lock is held -- and
  // would stall the holder's recovery collections, which need it on the
  // collector thread while the holder waits (`gc_collect`, bounded).  jaxlib
  // does: its execute releases the GIL around the PJRT call.
  //
  // A waiter gives up the embedder's submission lock while it waits
  // (`SubmissionYield`): the holder may be inside a host callback, which runs
  // with that lock yielded and must take it back to finish.  `run_owner_`
  // names the thread inside `run`, so that a callback re-entering the very
  // program that called it -- the one wait that can never end -- is an error
  // instead of a hang.  jax reaches it through an AOT `Compiled` object called
  // from its own callback, which XLA:CPU runs re-entrantly (program.cc
  // `run`: a documented divergence); a recursive jax.jit call compiles a
  // second executable and never gets here.
  std::mutex lock_;
  std::atomic<std::thread::id> run_owner_{};
};

// The registries a tape builder reads (config.cc, dtypes.cc): a name absent
// from either declines the program rather than guessing. Plain pairs, in
// table order; bindings.cc is what turns them into the dicts Python sees.
std::vector<std::pair<std::string, int>> opcodes();
std::vector<std::pair<std::string, int>> dtype_codes();

}  // namespace metaljax

#endif  // METALJAX_PROGRAM_H_
