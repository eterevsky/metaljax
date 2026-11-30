/* metaljax: fully-native PJRT plugin for Apple-silicon GPUs (Stage 2).

The recognizers, as passes over the parsed StableHLO.

Stage 1 rewrote three graph shapes into one MLX call each -- a dequantize-
then-matmul chain into `quantized_matmul`, a softmax attention into
`fast::scaled_dot_product_attention`, an expert dispatch into `gather_qmm` --
and `src/metaljax/{qmm,sdpa,moe}.py` (deleted 0.11.6, ef5774d) were the
specification of what may be rewritten.  This header is the phase-2 shape of
that: the ANALYSIS produces a plan of absorbed ops and roots, the lowering
consults the plan, and the executor's M4 emits (runtime/emits.cc) run what
comes out.  Nothing about the rewrite was re-invented here; while both
engines lived, where this and the Python could drift, the Python was the
specification; `runtime/emits.cc`'s `Cursor` reads remain the ground truth
for the encoding.

Two rules the whole file exists to keep:

* A half-matched pattern lowers as ORDINARY ops.  Every rejection was a
  `_Reject` in the Python and is a `nullopt`/skip here, and the consequence is a
  correct slow program -- never a wrong fused one.
* Packing needs concrete buffers, so it happens once, at the first execute,
  and the packed arrays travel as trailing INPUTS of the tape (never as
  constants a compiled graph could bake by value).

Licensed under the Apache License, Version 2.0.
==============================================================================*/

#ifndef METALJAX_PLUGIN_NATIVE_METAL_METAL_RECOGNIZE_H_
#define METALJAX_PLUGIN_NATIVE_METAL_METAL_RECOGNIZE_H_

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlx/mlx.h"
#include "program.h"

namespace metaljax {

namespace mx = mlx::core;

// --------------------------------------------------------------------------
// qmm (src/metaljax/qmm.py `Match`)
// --------------------------------------------------------------------------

struct QmmMatch {
  // The op whose result the fused call produces, and the activation it reads.
  mlir::Operation* root = nullptr;
  mlir::Value lhs;
  // The three operand subtrees, as the multiply saw them (all of the weight's
  // pre-`post` shape, so one recipe re-shapes all three).  `zero` is null when
  // the quantization has no zero point, and in the MXFP4 form `codes` holds
  // the DECODED values -- the grid is non-uniform, so its codes have become
  // floats by the time the scale is applied.
  mlir::Value codes;
  mlir::Value zero;
  mlir::Value scale;
  // MLX's native affine form is `scales * q + biases` with an ARBITRARY float
  // bias per group, not `scale * (q - zero)` with an integer zero point -- and
  // the two are not interchangeable: matching slopes forces `zero = -bias/
  // scale`, which is not an integer, and rounding it costs up to half a
  // quantization step.  When this is set, `zero` holds that bias MAP instead
  // of a zero point: it is the same shape, rides the same blocking/regrouping
  // machinery, and only the two places that interpret it differ (the
  // integrality checks are skipped and the pack's biases are the map itself,
  // shifted by whatever offset made the codes unsigned).
  bool add_bias = false;
  // The reshape/transpose chain between the reconstruction and the dot.
  std::vector<mlir::Operation*> post;
  // The per-channel form: the graph divides the OUTPUT by a broadcast scale.
  bool recip = false;
  std::vector<int64_t> bcast_dims;

  // dot_general, resolved (qmm.py `_finish`).
  std::vector<int64_t> lperm, rperm;
  std::vector<int64_t> rshape, bshape, mshape, nshape;
  int64_t B = 1, M = 0, K = 0, N = 0;
  int out_dtype = 0;          // the tape's dtype code
  bool swapped = false;       // the weight was the dot's LHS
  int mode = 0;               // 0 affine, 1 mxfp4
  // The (lo, hi) an integer `codes - zero` is computed in, when the graph does
  // that subtraction in integer arithmetic (which wraps and the rewrite does
  // not).  Absent when the subtraction is done in floating point.
  bool has_sub_range = false;
  int64_t sub_lo = 0, sub_hi = 0;
  std::string name;

  // The ops this match absorbs (they never reach the tape), and the ones that
  // MUST be absorbed for the rewrite to be a win (`_prune`).
  std::vector<mlir::Operation*> ops;
  std::vector<mlir::Operation*> required;
  // Which of @main's arguments the reconstruction reads.  The pack is a pure
  // function of exactly these buffers, which is what makes it cacheable and
  // what says when it has to be rebuilt.
  std::vector<int> arg_indices;
  // Just the CODES subtree's arguments.  A checkpoint that already ships
  // MLX's packing (mlx-community's, say) is unpacked in the graph only so the
  // recognizer can verify it, and repacks to bytes identical to the argument
  // it came from; when that is provably so the pack aliases the argument
  // instead of allocating a second copy of the whole model.
  std::vector<int> code_args;
  // Likewise for the scale and zero/bias subtrees.  These packs are a
  // sixteenth of the codes but they are RETAINED for the life of the
  // executable, which at 235B parameters is 7 GB apiece.
  std::vector<int> scale_args;
  std::vector<int> zero_args;

  // Filled by the pack build, on concrete buffers.
  int64_t gs = 0, bits = 0;
  bool has_perm = false;
  int slot = -1;              // index of the first pack array in `packs`
  int nvals = 0;              // how many of them this match owns
  bool disabled = false;
  // Set when an expert-gather rewrite takes this dot over: the weight is
  // still packed here, but the dense `quantized_matmul` is never emitted --
  // `gather_qmm` replaces it (moe.py, `Match.absorbed`).
  bool absorbed = false;
};

// --------------------------------------------------------------------------
// sdpa (src/metaljax/sdpa.py `Match`)
// --------------------------------------------------------------------------

// sdpa.py `_apply`: an optional transpose then an optional reshape, which is
// how an operand of whatever layout the graph used reaches the [B, H, T, D]
// MLX's fused kernel wants.
struct Rec {
  bool has_perm = false;
  std::vector<int64_t> perm;
  bool has_shape = false;
  std::vector<int64_t> shape;
};

struct SdpaMatch {
  // The op whose result the fused attention produces: the probabilities-times
  // -values dot.
  mlir::Operation* root = nullptr;
  mlir::Value q, k, v;
  Rec q_rec, k_rec, v_rec;
  double scale = 1.0;

  // The mask, when the logits carry one.  `kind` 0 is a boolean SELECT (the
  // graph selects between the logits and a sentinel) and 1 an ADDITIVE mask;
  // `base` is the value the additive form is built from, and the two
  // constants are the sentinel and the scale folded into it.
  bool has_mask = false;
  int mask_kind = 0;
  mlir::Value mask_base;
  double mask_const = 0.0;
  double mask_mul = 1.0;
  Rec mask_rec;

  // A SECOND mask on the same logits path -- gpt-oss' sliding-window layers
  // chain `where(causal, where(sliding, L, C), C)`.  Two additive masks
  // compose by MINIMUM once each is laid out -- 0 where both keep and exactly
  // the sentinel where either drops, which is `select(p1 AND p2, L, C)`, the
  // function the chained selects compute.  (A SUM would give 2C where both
  // drop, and a row with every key masked would then not come out uniform
  // the way the literal chain does.)  `metal_sdpa.cc` pairs two masks only
  // when both are selects emitting the same sentinel, which is what makes
  // the minimum the AND of the two predicates.
  bool has_mask2 = false;
  int mask2_kind = 0;
  mlir::Value mask2_base;
  double mask2_const = 0.0;
  double mask2_mul = 1.0;
  Rec mask2_rec;

  // Attention sinks (gpt-oss): a learned per-query-head logit that the graph
  // concatenates onto the key axis before the softmax and slices back off
  // after it, so the row sums to less than one.  MLX's kernel takes it as
  // `sinks` -- a bare `[N]` vector -- and joins and drops its own column, so
  // the concat, the slice, and the wider softmax all disappear.
  bool has_sinks = false;
  mlir::Value sinks;
  Rec sink_rec;

  // The output recipe: reshape, transpose, reshape (sdpa.py `_out_recipe`).
  bool has_pre = false;
  std::vector<int64_t> pre;
  bool has_out_perm = false;
  std::vector<int64_t> out_perm;
  bool has_post = false;
  std::vector<int64_t> post;

  // The dtype the three operands are cast to, and the root's own.  Tape dtype
  // codes (metal_dtypes.h `TapeDtypeCode`).
  int dtype = 0;
  int out_dtype = 0;

  // Grouped-query attention with the KV head repeat ABSORBED (metal_sdpa.cc,
  // "grouped-query attention"): `k` / `v` are then the un-repeated cached
  // heads and their recipes lay them out as `[B, Hkv, T, D]`, which MLX's
  // kernel takes directly (query head h reads kv head h / G).  `gqa_h` is
  // the repeated head extent the graph spelled and `gqa_hkv` the one the
  // kernel receives; `gqa_why` says why a repeat that WAS found stayed
  // materialized (empty when there was none, or it was absorbed).
  bool gqa = false;
  int64_t gqa_h = 0;
  int64_t gqa_hkv = 0;
  std::string gqa_why;

  // The ops this match absorbs: the whole softmax chain, which never reaches
  // the tape.
  std::vector<mlir::Operation*> ops;
  std::string name;
};

// --------------------------------------------------------------------------
// moe (src/metaljax/moe.py: the pair-space plan)
// --------------------------------------------------------------------------

// One node of the plan `moe.emit` interprets.  The dense `(expert, token)`
// grid collapses onto the `P = T * K` selected pairs, so every node's value
// is `[P] + (its dense shape without the expert and token axes)`.  `ea` / `ta`
// are the axes of the DENSE shape that carry the expert and the token
// dimension, or -1 (Python's None).
struct MoeNode {
  enum Kind { kExt, kElem, kView, kDot };
  Kind kind = kExt;
  int ea = -1, ta = -1;
  std::vector<int64_t> shape;

  // kExt: a value computed outside the region and gathered on the way in,
  // or -- when `op` is set -- a nullary op bound inside a callee, which the
  // tape emits as the op it is.
  mlir::Value value;
  mlir::Operation* op = nullptr;

  // kElem: the op, over sources that are indices into `MoeMatch::order`.
  std::vector<int> srcs;

  // kView: squeeze / reorder / reshape / broadcast of the trailing axes.
  int src = -1;
  int view = 0;   // 0 bcast, 1 perm, 2 reshape, 3 slice, 4 dotperm
  std::vector<int64_t> keep;         // bcast: destination per source axis, -1
  std::vector<int64_t> trailing;     // bcast / reshape / dotperm
  std::vector<int64_t> order;        // perm / dotperm
  std::vector<int64_t> slices;       // slice: (start, stop, stride) triples

  // kDot: one per-expert matmul, `gather_qmm` when its weight was packed by
  // the quantized-matmul recognizer and `gather_mm` when it stays float.
  int data = -1;
  mlir::Value weight;
  QmmMatch* pack = nullptr;
  int64_t M = 0, N = 0, K = 0;
  std::vector<int64_t> mshape, nshape;
  int out_dtype = 0;
  bool n_first = false;
};

struct MoeMatch {
  mlir::Operation* root = nullptr;   // the weighted sum over the expert axis
  // The router's two tensors, both read at run time: `[T, K]` each.
  mlir::Value indices, weights;
  std::vector<MoeNode> order;        // the plan, in dependency order
  int out = -1;                      // which node is the region's output
  int64_t E = 0, T = 0, K = 0, P = 0;
  int64_t out_axis = 0;
  std::vector<int64_t> out_shape;
  int out_dtype = 0, sum_dtype = 0;
  std::vector<mlir::Operation*> ops; // the ops this match absorbs
  std::string name;

  // What the first-execute check reads: the rank-3 routing-score operand of
  // the product, and where its three axes are.  `moe.py` verified the same
  // identity on SYNTHETIC logits; this plugin has no way to substitute an
  // input into a callee's frame, so it checks the same identity on the REAL
  // ones -- see `VerifyMoe`.
  mlir::Value score3;
  int64_t e_ax = 0, t_ax = 0;
  // The top-k's input, and its element type: what the check substitutes.
  // Null when the top-k sits inside a callee, whose values a cone cannot
  // bind -- the match is then left unverified and falls back.
  mlir::Value logits;
  int logits_dtype = 0;
  bool disabled = false;
};

// --------------------------------------------------------------------------
// ragged dot (metal_ragged.cc): jax's `lax.ragged_dot` dense fallback
// --------------------------------------------------------------------------

// The graph shape jax emits for `lax.ragged_dot` on every backend without a
// native lowering (jax _ragged_dot_general_impl, "ragged_to_dense"): the
// [m, k] rows are broadcast to [g, m, k], masked by the half-open intervals
// a cumsum of `group_sizes` defines, and contracted against the [g, k, n]
// group weights over BOTH g and k.  That computes each row against its own
// group's matrix while streaming — and, at maxtext's 512-row padding,
// computing — all `g` of them.  The rewrite runs the row-vs-own-group form
// literally: one `gather_mm` whose per-row group index is derived from the
// same cumsum.  No runtime verification is needed; the equivalence is
// structural (see metal_ragged.cc for the two documented deviations:
// non-finite values in never-selected groups, and non-partition
// `group_sizes` no bincount can produce).
struct RaggedMatch {
  mlir::Operation* root = nullptr;  // the dot_general
  mlir::Value x;      // [m, k]: the real rows (the absorbed pad's input)
  mlir::Value w;      // [g, k, n]: the group weights, as the dot read them
  mlir::Value ends;   // [g]: cumsum(group_sizes), already in the graph
  int64_t g = 0, m = 0, M = 0, k = 0, n = 0;   // M = padded rows at the root
  int out_dtype = 0;
  // The stacked-weights form (maxtext's scan over layers): `w` was a
  // dynamic-index-in-dim out of a pass-through loop carry whose init is a
  // [1,0,2,3] transpose of a [g, L, k, n] stack.  MLX's dynamic slice is a
  // COPY (the offset is data), which re-materialized 100s of MB of weights
  // per layer per token; the gather reads the ORIGINAL buffer instead, at
  // matrix index `group * L + layer` — the transpose composed with the
  // row-major flattening.  When set, `w` is unused and the helper call that
  // computed it is absorbed; `w_stack` is the carried [L, g, k, n] view and
  // `layer` the loop counter the slice took.
  bool stacked = false;
  mlir::Value w_stack;
  mlir::Value layer;
  int64_t L = 0;
  // The helper call the stacked form absorbs.  AnalyzeRagged reverts the
  // match to the sliced form if the use-count fixpoint could not absorb it
  // (the slice would then run anyway, and the fused op must read its
  // result rather than gather a second copy of the same weights).
  mlir::Operation* helper_call = nullptr;
  // The DECODE form (row 10 rewrite 1): the dispatch is proven to be ONE
  // token's, the rows' expert ids are proven in range, and the group index
  // per sorted row is then `take(ids, perm)` -- the ascending argsort of the
  // ids the graph already computes for the row permutation -- instead of
  // the `#(cummax(ends) <= i)` prefix recomputed per dot (cummax, arange,
  // compare, sum, minimum, where, and a pad to the tiling that its readers
  // slice straight back).  `decode` 1: the rows are ONE replicated activation
  // (`x0`; jax's `repeat` + gather-by-perm at T = 1), and the gather chain
  // is absorbed -- the emit reads row 0 of `x0` for every dispatched row.
  // `decode` 2: real rows (the down projection reads the swiglu output).
  // `nopad`: every reader of the root is a `slice[0:m, 0:n]`, absorbed
  // (`row_slices`, aliased to the [m, n] output) -- the pad is never made.
  // Bit-identical to the base form by construction: the same gather_mm
  // kernel over the same rows against the same matrices in the same order
  // (see metal_ragged.cc, "the decode form").
  int decode = 0;
  mlir::Value x0;
  mlir::Value ids;    // [m] int: the expert id per (unsorted) routed row
  mlir::Value perm;   // [m] int: the stable ascending argsort of `ids`
  bool nopad = false;
  std::vector<mlir::Operation*> row_slices;
  std::vector<mlir::Operation*> ops;  // the ops this match absorbs
  std::string name;
};

// --------------------------------------------------------------------------
// stacked-weight dot (metal_stacked.cc): jax's scanned-layer weight reads
// --------------------------------------------------------------------------

// `dot_general(x, w)` where `w = dynamic_index_in_dim(stack, layer)` — the
// form every scanned-layer jax model (maxtext, flax scan) reads a layer's
// weights in.  MLX's dynamic slice is a COPY (the offset is data), so a
// 28-layer decode re-materialized every weight every token; the rewrite
// reads matrix `layer` straight out of the stack with `gather_mm`, whose
// kernels take the batch and leading strides from the array (no copy at
// all).  The geometry is proven at analysis: the stack (behind an optional
// loop-invariant transpose, carried or not) is contiguous, and the
// contracted / free axes collapse to an [L, K, N] `as_strided` view with
// the free stride 1 — anything else Bails to the ordinary slice chain.
struct StackedDotMatch {
  mlir::Operation* root = nullptr;  // the dot_general
  mlir::Value x;        // the activation, as the dot read it
  mlir::Value w_carry;  // the helper's stack operand (possibly a carried
                        // transposed view; the emit transposes it back)
  mlir::Value layer;    // the helper's index operand
  mlir::Operation* helper_call = nullptr;
  // Inverse of the transpose between `w_carry` and the contiguous stack
  // (identity when the stack is carried untransposed).
  std::vector<int64_t> back_perm;
  // The [L, K, N] view of the CONTIGUOUS stack, in elements.
  int64_t L = 0, K = 0, N = 0;
  int64_t sl = 0, sk = 0, sn = 0;
  int64_t M = 0;                    // product of the lhs free dims
  int out_dtype = 0;
  std::vector<int64_t> out_shape;   // the root's declared result shape
  // The RELAYOUT form (B3: row 10's attention out-projection).  maxtext's
  // param_scan_axis puts the LAYER axis between the two contracted axes of
  // the original buffer -- [heads, L, head_dim, model] -- so no [L, K, N]
  // view of THAT buffer exists, but one of the CARRIED (transposed) layout
  // does.  The pack wave (`BuildStackedPacks`) materializes the carried
  // layout ONCE per executable, keyed by the argument's identity exactly like
  // a quantized pack (a different buffer repacks, `Tape`), and the emit
  // gathers from the pack in place: the per-layer 8.4 MB dynamic-slice copy
  // -- 218 MB/token on row 10 -- becomes one 218 MB copy per model load.
  // Numerics: the emit is a `gather_mm` (metal_stacked.cc), the arm it
  // replaces -- the slice chain, also what METALJAX_STACKED_RELAYOUT=0 runs
  // -- a plain matmul `gemv_t`; on MLX v0.32.5 + fork the two tile
  // differently (#4850's few-simdgroup retiling and fork 02's occupancy
  // floor exist in gemv_axbpy, not in gather_mv), so they agree to the f32
  // reorder class, not bit for bit (execute_test `_p41_stacked_relayout`
  // holds both to an f64 bound).  The relayout's own bits did not change
  // with the rebase: gather_mv is v0.32.4's.  DECODE-ONLY (M == 1): at
  // M > 1 gather_mm and the slice chain's
  // matmul take different steel paths, and on row 11's prefill (M = 64)
  // that measured slower than the copy it saves -- a multi-row read keeps
  // its slice chain.  Costs the stack's size in device memory for the
  // executable's life (METALJAX_STACKED_RELAYOUT_MB caps the total; =0 /
  // METALJAX_STACKED_RELAYOUT=0 declines the form, and the slice chain
  // runs).
  bool relayout = false;
  int origin_arg = -1;                 // the @main argument the stack hoists to
  std::vector<int64_t> relayout_perm;  // carried axis i = original axis perm[i]
  int64_t relayout_bytes = 0;          // the pack's size
  int pack_slot = -1;                  // index into plan->packs, once built
  std::vector<mlir::Operation*> ops;  // the ops this match absorbs
  std::string name;
};

// --------------------------------------------------------------------------
// the stacked-projection PACK (metal_stacked.cc): sibling stacked dots
// --------------------------------------------------------------------------

// B6 for the dots the stacked recognizer owns.  A scanned-layer decode step
// reads ONE post-norm activation against several per-layer stacks -- row 10's
// q and kv_a over the attention norm, its router and the two shared-expert
// gates over the MLP norm -- and each is its own `gather_mm` over an
// [L, K, N] view.  Packing concatenates those views along N ONCE per
// executable into a contiguous [L, K, n_total] array (the relayout's wave,
// `BuildStackedPacks`, its budget and its governor admission), so the group
// becomes ONE gather_mm plus per-member last-axis slices, which at M == 1 are
// views of a row-contiguous [.., n_total].
//
// What it is worth, measured (`row10-scout/analysis/profile-findings.md`
// sections 3 and 10): a dispatch-count and command-buffer-count win only.
// The pair-overlap upside B6 found on rows 7/11 is REFUTED here -- the pairs
// a pack would fuse either already share a barrier group or, where they
// straddle one (q/kv_a), are bandwidth-bound rather than latency-bound.
//
// Numerics.  The pack is the members' own [L, K, N] layout concatenated on
// the free axis, so the packed dot is the same `gemv_t` over the same values;
// only N changes.  Its kernel is `gemv_t_gather`, whose per-output K order
// depends on (BM, SM, TM) (gemv.h), and under
// `gemv_t_gather`'s own tile rule (matmul.cpp `gather_mv`, byte-identical in
// v0.32.4 and v0.32.5: sm 8 / sn 4, sm 4 / sn 8 at K >= 8192 and N >= 2048,
// bn 16 / 4 / 2, bm 1; no #4850 retiling and no fork-02 floor)
// BM is always 1 and SM depends on N only across N = 2048 at K >= 8192.
// Bit-identical below K = 8192, and verified by stream identity on row 10.
// (The plain `gemv_t` the PROJ pack runs is different: #4850 makes its BM
// depend on N -- metal_proj.cc Numerics.)
//
// DECODE-ONLY (M == 1), the relayout's rule for the relayout's reason.  A
// RELAID member never joins a group: its own pack is materialized first and
// packing it again would hold the stack twice.  METALJAX_STACKED_PACK=0
// declines every group (the members keep their own gather_mm).
struct StackedPackMatch {
  // The member matches, moved out of `plan->stacked` in BLOCK order;
  // members[0]->root is the plan root and the only dispatched one.  A group
  // whose pack cannot be built moves them back.
  std::vector<std::unique_ptr<StackedDotMatch>> members;
  mlir::Value x;      // the activation every member reads (the same Value)
  mlir::Value layer;  // the index every member reads (the same Value)
  int64_t L = 0, K = 0, M = 1;
  int64_t n_total = 0;
  std::vector<int64_t> out_band;  // the lhs free dims ++ [n_total]
  int64_t elem_bytes = 0;
  int64_t pack_bytes = 0;   // L * K * n_total * elem
  int pack_slot = -1;       // index into plan->packs, once built
  std::vector<mlir::Operation*> ops;  // members[1..]->root + every member's
  std::string name;
  mlir::Operation* root() const {
    return members.empty() ? nullptr : members.front()->root;
  }
};

// --------------------------------------------------------------------------
// multi-span decode attention (metal_mla.cc): maxtext's MLA/GQA decode
// --------------------------------------------------------------------------

// maxtext's decode attention computes each cache span (prefill,
// autoregressive) as a separate masked softmax with running max/sum, then
// joins them with the flash-attention renormalization:
//   m = max(m_p, m_ar);  l = exp(m_p-m)*l_p + exp(m_ar-m)*l_ar
//   out = (exp(m_p-m)/l)*o_p + (exp(m_ar-m)/l)*o_ar
// which IS the softmax over the concatenated scores.  The rewrite emits
// concat(K), concat(V), one additive mask from the segment ids, and ONE
// `fast::scaled_dot_product_attention` — ~80 tape entries per layer become
// one, and the two-dot chain becomes the fused decode kernel (the vendored
// MLX supports the 192/128 MLA head geometry in its vector kernel, and
// grouped query attention -- H query heads over Hkv KV heads -- in that
// same one).  The probabilities move from the literal bf16
// max-subtract/exp chain into the kernel's f32 arithmetic: same class of
// reduction-order change as any fused attention, tolerance-level vs CPU,
// greedy near-ties may flip.
struct MlaSpan {
  mlir::Value k;    // [B, T, Hkv, D], as the scores dot read it
  mlir::Value v;    // [B, T, Hkv, Dv]
  mlir::Value seg;  // [B, T] integer segment ids
  int64_t T = 0;
};

struct MlaMatch {
  mlir::Operation* root = nullptr;  // the final combine add, [B, 1, H, Dv]
  mlir::Value q;                    // [B, 1, H, D], pre-scaled by the graph
  std::vector<MlaSpan> spans;
  int64_t B = 0, H = 0, D = 0, Dv = 0;
  // Grouped query attention: H query heads over Hkv KV heads, H % Hkv == 0
  // (MLA is Hkv == H).  The emit needs no separate handle on it -- MLX's
  // sdpa reads both counts off the arrays and repeats the KV heads itself
  // -- but the matcher checks every shape against it, and the narration
  // names it.
  int64_t Hkv = 0;
  int64_t seg_val = 1;              // the id the mask compares EQ against
  double mask_true = 0.0;           // the additive mask's two values
  double mask_false = 0.0;          // (0 and the -2.38e38 sentinel)
  int dtype = 0, out_dtype = 0;     // tape dtype codes
  std::vector<mlir::Operation*> ops;  // the ops this match absorbs
  std::string name;
};

// --------------------------------------------------------------------------
// rms norm (metal_norm.cc): the spelled-out root-mean-square norm
// --------------------------------------------------------------------------

// jax spells one RMS norm as ~13 ops (upcast, square, sum/N, +eps, rsqrt,
// scale, downcast, weight apply); the rewrite is MLX's fused
// `fast::rms_norm(x, w, eps)`, which accumulates in f32.  Each library
// spells the chain differently -- the square as a multiply or a `power`,
// the upcast before or after it, the eps add in f32 or the model dtype, the
// weight applied by a batching dot or a broadcast multiply, and sometimes no
// weight at all -- so metal_norm.cc reads BACKWARDS from one of three roots.
// The fused-vs-literal difference is 1 bf16 ULP for the keras families and 2
// for gemma's (whose chain rounds the mean to bf16, making the kernel the
// more accurate side); both measured, see metal_norm.cc.
struct RmsNormMatch {
  // The transpose (maxtext's dot form), multiply (broadcast weight apply, or
  // the bare normalize when there is no weight), or convert (keras' downcast)
  // the fused op takes the place of.
  mlir::Operation* root = nullptr;
  mlir::Value x;                    // [.., N], the normed input
  mlir::Value w;                    // [N] learned scale; null = no scale
  // A genuine LayerNorm -- flax's, the mean actually subtracted -- and its
  // optional [N] bias.  `fast::layer_norm` instead of `fast::rms_norm`; the
  // bias is null (and meaningless) when `layer` is false.
  mlir::Value b;
  bool layer = false;
  double eps = 0.0;
  // A splat folded off the weight -- maxtext's `w + 0`, gemma 2/3's and
  // keras' `1 + w`.  The emit forms `w + offset` once, [N] wide.
  double offset = 0.0;
  // ... in f32 rather than the weight's own dtype, when that is where the
  // chain formed it (keras' Qwen3.5 norms add their 1 to `convert(w)`).
  // The emit casts first, so the [N] arithmetic is the chain's.
  bool offset_f32 = false;
  std::vector<mlir::Operation*> ops;
  std::string name;
};

// --------------------------------------------------------------------------
// gated delta net decode step (metal_gdn.cc)
// --------------------------------------------------------------------------

// The Qwen3.5 family's linear-attention layer (keras-hub
// `qwen3_5_gated_delta_net.py`, `_recurrent_gated_delta_rule`) at
// `seq_len == 1`: every `else` branch is taken and `for t in range(seq_len)`
// unrolls to ONE step, so there is no scan and no chunked recurrence -- just
// ~220 straight-line ops per layer, of which the delta rule proper is
//
//     S <- S * exp(g)                       [B, Hv, Dk, Dv]
//     kv <- sum_dk S[dk, dv] * k[dk]        [B, Hv, Dv]
//     d  <- (v - kv) * beta                 [B, Hv, Dv]
//     S  <- S + k[dk] * d[dv]               the new recurrent cache
//     o  <- sum_dk S[dk, dv] * q[dk]        [B, Hv, Dv]
//
// spelled with the [B, Hv, Dk, Dv] state BROADCAST against rank-3 vectors, so
// the 2.1 MB f32 state is materialised FIVE times per layer per token (~0.63
// GB/token on row 8's 30 GDN layers).  The rewrite runs the whole step as one
// generated Metal kernel that reads the state once and writes it once, with
// the two `_l2norm`s -- which `AnalyzeNorm` declines, the mean not being a
// divide -- and the layout/dtype glue folded into the same kernel.
//
// MULTI-OUTPUT.  The new state escapes (it is the layer's recurrent cache),
// so this is the one recognizer whose fused entry has two results: the
// output at `root` and the new state at `state_root`.  Both ops are absorbed
// and both are bound by `LowerGdn`; the escape fixpoint is told about both,
// and `state_root` is required to precede `root` with every outside user of
// its result after `root`, which is what makes one entry able to define it.
//
// Numerics.  The kernel does exactly the chain's arithmetic, element for
// element, and replays the dtype NARROWINGS the matcher observed (the
// bf16-rounded `_l2norm` result, the state's dead bf16 round trip) so the
// only difference is the ORDER of the two dk reductions -- the same class of
// change as any fused attention, and a tighter one.  A half-matched pattern
// lowers as ordinary ops (the recognizer file rule above).
struct GdnMatch {
  mlir::Operation* root = nullptr;        // the reduce that produces `o`
  mlir::Operation* state_root = nullptr;  // the add that produces the new S

  // The operands, as far back as the peel could bind them.  q and k carry
  // `Hk` heads (`Hv / Hk` value heads share one key head, keras' `ops.repeat`
  // -- absorbed, the kernel indexes `hk = hv / (Hv / Hk)`); the emit reshapes
  // each to its canonical rank-3 form, which is what it already is in memory.
  mlir::Value q;      // [B, Hk, Dk]
  mlir::Value k;      // [B, Hk, Dk]
  mlir::Value v;      // [B, Hv, Dv]
  mlir::Value g;      // [B, Hv]   log-space decay (the kernel exps it)
  mlir::Value beta;   // [B, Hv]   write gate
  mlir::Value state;  // [B, Hv, Dk, Dv]

  int64_t B = 0, Hv = 0, Hk = 0, Dk = 0, Dv = 0;

  // The pre-scale the graph folded onto q (`1 / sqrt(Dk)`), applied after
  // the norm exactly as the chain does.
  double scale = 1.0;
  // The `_l2norm` chains, when the peel absorbed them.  `narrow` is the tape
  // dtype code the chain rounded the rsqrt and the normalized product to, or
  // -1 when it stayed in f32.
  bool l2q = false, l2k = false;
  double eps_q = 0.0, eps_k = 0.0;
  int narrow_q = -1, narrow_k = -1;
  // The state's convert(f32 -> T) -> convert(T -> f32) round trip, when the
  // peel absorbed it: keras autocasts the layer's cache operand and converts
  // straight back, which is 2 entries and 2 x 2.1 MB of pure waste -- but it
  // ROUNDS, so the kernel rounds too.
  int narrow_state = -1;

  // Tape dtype codes for the six operands and the two results.
  int q_dtype = 0, k_dtype = 0, v_dtype = 0, g_dtype = 0, beta_dtype = 0;
  int state_dtype = 0, out_dtype = 0, new_state_dtype = 0;

  std::vector<mlir::Operation*> ops;  // the ops this match absorbs
  std::string name;
};

// --------------------------------------------------------------------------
// the rotate-half rope apply as a view (metal_rope.cc)
// --------------------------------------------------------------------------

// `x * cos + rotate_half(x) * sin`, rooted at the add.  The emit
// (`Lowering::LowerRopeView`) reads x, cos and sin and writes the root:
// x seen as [.., 2, h], the rotated half as that view with its pair axis
// reversed (a stride -1 slice, no kernel), the sign folded onto the sin
// table through a [-1, +1] constant -- one fused elementwise kernel in
// place of a negate, two concatenate copies and the fused multiply-add.
// Bit-exact: the same products and the same sum on the same values.
struct RopeMatch {
  mlir::Operation* root = nullptr;  // the add
  mlir::Value x;                    // [.., 2h]
  mlir::Value cos;                  // [.., 2h], right-aligned broadcastable
  mlir::Value sin;                  // likewise
  int64_t h = 0;                    // half the rotary width
  const char* form = "";            // "stacked" (keras) or "concat"
  std::vector<mlir::Operation*> ops;  // the ops this match absorbs
  std::string name;
};

// --------------------------------------------------------------------------
// the projection pack (metal_proj.cc): sibling decode projections, one dot
// --------------------------------------------------------------------------

// N `dot_general`s in one block that read the SAME activation against
// distinct, loop-invariant weights -- a transformer's q/k/v (or k/v, or a
// gate/up pair) at decode -- become ONE dot over the weights concatenated
// along the output axis, materialized once per executable exactly like the
// stacked dot's relayout pack (`BuildProjPacks` after `BuildStackedPacks`),
// and per-consumer `slice`s of the packed output that are VIEWS at M == 1.
// Every member's [2880 -> 512] bf16 gemv is latency-bound (b5-row7
// findings §9: 41 us alone, 66 us for the overlapped pair); the packed
// [2880 -> 1024] gemv has no partner to overlap and runs in about one
// member's time.  Row-major [K, n_total] is consumed in place by MLX's
// `check_transpose`, so the pack runs the SAME `gemv_t` kernel the members
// ran; it is bit-identical to the literal dots only where the members' and
// the pack's ORDER KEYS ((bm, sm) for gemv_t, (bn, sn) for gemv; metal_proj.cc
// Numerics) match.  On v0.32.5 they do not at exactly this shape: #4850
// makes each [2880 -> 512] member bm4 and the [2880 -> 1024] pack bm1, so
// a member below N = 1024 packed to N >= 1024 at K >= 256 reorders K
// (f32 5.07e-7 relative; tolerance-level, reported by execute_test).  DECODE-ONLY (M == 1, mirroring the relayout's rule):
// at M > 1 the slices are strided and MLX's split-K partition count changes
// with N.  `roots[0]` is the plan root (earliest in block order); `roots[1..]`
// are ABSORBED but their results are BOUND by `Lowering::LowerProjPack`, the
// GDN precedent.  Costs the pack's size in device memory for the
// executable's life (METALJAX_PROJ_PACK_MB caps the total; METALJAX_PROJ_PACK
// =0 declines every group).
struct ProjPackMatch {
  std::vector<mlir::Operation*> roots;   // block order; roots[0] = plan root
  mlir::Value lhs;                       // the shared activation (peeled)
  std::vector<mlir::Value> rhs;          // each weight, behind its aliases
  std::vector<int> origin_args;          // @main arg per weight, -1 = constant
  // The dot's dimension numbers, identical across the group, in the pair
  // order the lowering canonicalizes them to (`DotAttrsFor`).
  std::vector<int64_t> lb, rb, lc, rc;
  std::vector<int64_t> lhs_dims;
  std::vector<int64_t> kdims;            // contracted extents, pair order
  int64_t K = 0, M = 1;
  std::vector<int64_t> n;                // per member: product of rhs free
  int64_t n_total = 0;
  std::vector<std::vector<int64_t>> rhs_dims;   // each rhs's declared shape
  std::vector<std::vector<int64_t>> out_shapes; // each root's declared result
  int64_t elem_bytes = 0;
  int64_t pack_bytes = 0;
  // The pack's layout, from the weights' STORAGE order (part of the group
  // key, so every member agrees): false = row-major [K, n_total], the
  // `gemv_t` a [K, N] weight runs; true = row-major [n_total, K] contracted
  // on its dim 1, which MLX reads as transposed -- the non-T `gemv` an
  // [N, K] weight (`x @ W.T`) runs.  Either way the packed dot is the
  // members' own kernel.  METALJAX_PROJ_PACK_LAYOUT=kn|nk forces one on
  // every group (the A/B arm for the other kernel; not bit-identical).
  bool nk = false;
  int pack_slot = -1;                    // index into plan->packs, once built
  std::vector<mlir::Operation*> ops;     // absorbed: roots[1..] + aliases
  std::string name;
};

// --------------------------------------------------------------------------
// the plan
// --------------------------------------------------------------------------

struct RewritePlan {
  std::vector<std::unique_ptr<QmmMatch>> qmm;
  std::vector<std::unique_ptr<SdpaMatch>> sdpa;
  std::vector<std::unique_ptr<MoeMatch>> moe;
  std::vector<std::unique_ptr<RaggedMatch>> ragged;
  std::vector<std::unique_ptr<StackedDotMatch>> stacked;
  std::vector<std::unique_ptr<StackedPackMatch>> stacked_pack;
  std::vector<std::unique_ptr<MlaMatch>> mla;
  std::vector<std::unique_ptr<GdnMatch>> gdn;
  std::vector<std::unique_ptr<RmsNormMatch>> norm;
  std::vector<std::unique_ptr<RopeMatch>> rope;
  std::vector<std::unique_ptr<ProjPackMatch>> proj;

  // Ops a recognizer absorbed: no entry, no slot, never executed.
  llvm::DenseSet<mlir::Operation*> skip;
  // Ops that lower to a fused call instead of themselves.
  llvm::DenseMap<mlir::Operation*, QmmMatch*> qmm_roots;
  llvm::DenseMap<mlir::Operation*, SdpaMatch*> sdpa_roots;
  llvm::DenseMap<mlir::Operation*, MoeMatch*> moe_roots;
  llvm::DenseMap<mlir::Operation*, RaggedMatch*> ragged_roots;
  llvm::DenseMap<mlir::Operation*, StackedDotMatch*> stacked_roots;
  // members[0]->root; every other member is absorbed and BOUND by the root's
  // emit (the GDN/B6 precedent).
  llvm::DenseMap<mlir::Operation*, StackedPackMatch*> stacked_pack_roots;
  llvm::DenseMap<mlir::Operation*, MlaMatch*> mla_roots;
  llvm::DenseMap<mlir::Operation*, GdnMatch*> gdn_roots;
  llvm::DenseMap<mlir::Operation*, RmsNormMatch*> norm_roots;
  llvm::DenseMap<mlir::Operation*, RopeMatch*> rope_roots;
  llvm::DenseMap<mlir::Operation*, ProjPackMatch*> proj_roots;  // roots[0]

  // The packed arrays, in the order the tape's trailing inputs take them.
  std::vector<mx::array> packs;
  // The @main arguments the packs were built from, and the identity of the
  // arrays they held when they were built: a later execute that hands over
  // different buffers has to repack (qmm.py `_Pack.matches`).
  std::vector<int> pack_args;
  std::vector<std::uintptr_t> pack_arg_ids;
  // ...and the subset of `pack_args` ONLY the projection packs (B6) read: a
  // change on one of these costs the executable its projection packs and
  // nothing else (metal_executable.cc `Tape`, `kMaxProjRepacks`).
  std::vector<int> proj_only_args;

  bool empty() const {
    return qmm_roots.empty() && sdpa_roots.empty() && moe_roots.empty() &&
           ragged_roots.empty() && stacked_roots.empty() &&
           stacked_pack_roots.empty() &&
           mla_roots.empty() && gdn_roots.empty() && norm_roots.empty() &&
           rope_roots.empty() && proj_roots.empty();
  }
  // Recompute `skip` and the root maps from the matches that are still live.
  void rebuild();
  bool absorbed(mlir::Operation* op) const {
    return op != nullptr && skip.contains(op);
  }
};

// Evaluate operand subtrees on the concrete arguments of this execute.  The
// lowering supplies it (it is the only thing that can build a tape), and the
// pack build is written against this one capability.
// `bound` pins values in the MIDDLE of the graph to arrays of the caller's
// choosing: the cone then stops there instead of walking on into a loop
// carry.  It is what lets the router check run on SYNTHETIC logits, which is
// the only way to reach a dispatch inside a decode loop -- everything below
// the top-k depends on nothing else.
using SubtreeEval = std::function<absl::StatusOr<std::vector<mx::array>>(
    const std::vector<mlir::Value>& roots,
    const std::vector<std::pair<mlir::Value, mx::array>>& bound)>;

// P19: the same cone, NARROWED to one block of the weight's rows (qmm.py
// `_Source`).  `blocked` names every value of the cone whose leading axis IS
// the weight's row axis; the Program that comes back declares those values
// with `c` rows instead of the full extent, so running it on @main's
// arguments -- with every blocked ARGUMENT sliced to the same `c` rows --
// computes exactly that slice of the root.  Which values may be blocked is
// decided by the caller (`RowSource`, whose rules are qmm.py `_Source._op`'s);
// this builder only follows the set it is handed.
//
// It hands back the Program rather than its outputs because one Program
// serves every block of the same width: the blocks of a weight differ only in
// which rows the leaf slices name.
using BlockedConeBuilder =
    std::function<absl::StatusOr<std::shared_ptr<Program>>(
        const std::vector<mlir::Value>& roots,
        const llvm::DenseSet<mlir::Value>& blocked, int64_t c)>;

// Everything the pack build needs from the lowering that asked for it.
struct PackContext {
  // @main's single block, and this execute's buffers for its arguments.
  mlir::Block* main = nullptr;
  const std::vector<mx::array>* args = nullptr;
  // The module, for the fingerprint's callee lookup (a call is serialized
  // through its BODY: jax renumbers private helpers per program).
  mlir::ModuleOp module;
  SubtreeEval eval;
  BlockedConeBuilder blocked_cone;
};

// Structural analysis of one module: never touches a value.  Fills `plan`
// with the matches that are worth rewriting, in the order the walk found
// them.  `donated` are the argument positions the caller may reuse -- a
// quantized weight among them cannot be packed once and kept.
void AnalyzeQmm(mlir::func::FuncOp fn, const absl::flat_hash_set<int>& donated,
                RewritePlan* plan);

// The same for the fused attentions (src/metaljax/sdpa.py `analyze`).  Runs
// AFTER `AnalyzeQmm` and is disjoint from it by construction: a candidate
// that would absorb an op a quantized matmul already claimed is dropped, so
// no op has two owners.  Needs no buffers -- an attention has nothing to pack
// -- so this one runs at compile time as well.
void AnalyzeSdpa(mlir::func::FuncOp fn, RewritePlan* plan);

// The expert dispatches (src/metaljax/moe.py `analyze`).  Runs AFTER
// `AnalyzeQmm`, whose matches it may take over: a per-expert dot whose weight
// was packed there is dispatched by `gather_qmm` instead of by the dense
// `quantized_matmul`, and that match is marked `absorbed` rather than emitted.
void AnalyzeMoe(mlir::func::FuncOp fn, RewritePlan* plan);

// The ragged-dot dispatches (metal_ragged.cc).  Runs AFTER `AnalyzeMoe` and
// claims only dots no other recognizer did.  Purely structural — nothing to
// pack, nothing to verify at run time — so it runs at compile time like
// `AnalyzeSdpa`.  METALJAX_RAGGED=0 disables it.
void AnalyzeRagged(mlir::func::FuncOp fn, RewritePlan* plan);

// The stacked-weight dots (metal_stacked.cc).  Runs after AnalyzeRagged and
// claims only dots no other recognizer did.  Purely structural, like
// AnalyzeRagged.  METALJAX_STACKED_DOT=0 disables it.
void AnalyzeStackedDot(mlir::func::FuncOp fn, RewritePlan* plan);

// The projection packs (metal_proj.cc).  Runs after AnalyzeStackedDot and
// claims only dots no other recognizer did.  Structural, except that the
// weights must be @main arguments (or constants) that are neither donated
// nor updated by the program (a result of the weight's type derived from
// it) -- a pack is keyed by their identity, and such a weight repacks every
// call.  METALJAX_PROJ_PACK=0 disables it; `all` packs every eligible
// member (the default policy `kv` leaves the wide q alone).
void AnalyzeProjPack(mlir::func::FuncOp fn,
                     const absl::flat_hash_set<int>& donated,
                     RewritePlan* plan);

// The multi-span decode attentions (metal_mla.cc).  Roots at the combine
// ADD, which no dot-rooted recognizer claims.  Purely structural.
// METALJAX_MLA=0 disables it.
void AnalyzeMla(mlir::func::FuncOp fn, RewritePlan* plan);

// The gated-delta-net decode steps (metal_gdn.cc).  Runs BEFORE
// `AnalyzeNorm`, which is the point: the two `_l2norm` chains inside the
// block are norms the fused kernel computes itself, and whichever recognizer
// runs first owns them.  Purely structural.  METALJAX_GDN=0 disables it.
void AnalyzeGdn(mlir::func::FuncOp fn, RewritePlan* plan);

// The RMS norms (metal_norm.cc).  Runs LAST; roots at the weight-apply
// transpose.  Purely structural.  METALJAX_NORM=0 disables it.
void AnalyzeNorm(mlir::func::FuncOp fn, RewritePlan* plan);

// The rotate-half rope applies (metal_rope.cc).  Runs AFTER the norms, and
// reads only what the others left: its root is an add no other recognizer
// claims, and it declines an apply whose x, cos or sin another match
// absorbed.  Purely structural.  METALJAX_ROPE_VIEW=0 disables it.
void AnalyzeRope(mlir::func::FuncOp fn, RewritePlan* plan);

// The first-execute check of a match's router, on the buffers of this
// execute: the scores must BE the top-k weights scattered at the matched
// indices, and no token may have more than K of them.  A match that fails is
// disabled and its dense dispatch runs.  METALJAX_MOE_VERIFY=0 skips it.
absl::Status VerifyMoe(RewritePlan* plan, const SubtreeEval& eval);

// Verify and repack every live match, at the first execute.  A match whose
// weight fails any exactness check is DISABLED (its chain then lowers
// literally) rather than packed approximately; `plan->packs` comes back
// holding the arrays the tape's trailing inputs take.
absl::Status BuildQmmPacks(RewritePlan* plan, const PackContext& ctx);

// The stacked-dot RELAYOUT packs (metal_stacked.cc), at the first execute,
// after the quantized packs: every `relayout` match gets its carried layout
// materialized from this execute's buffers and appended to `plan->packs`
// (its argument joins `pack_args`, so a later call with different weights
// repacks); a match whose pack cannot be built -- the governor refuses the
// bytes, the budget is spent -- is DROPPED, and its slice chain lowers
// literally.
absl::Status BuildStackedPacks(RewritePlan* plan, const PackContext& ctx);

// The projection packs (metal_proj.cc), at the first execute, AFTER the
// stacked relayouts (and so after `BuildQmmPacks`, which clears
// `plan->packs`): smallest pack first, each weight viewed as [K, n_i] and
// concatenated along n, governor-admitted; a pack that cannot be built --
// the budget, a governor refusal, any exception -- DROPS its match and every
// member lowers literally (the no-panic contract prefers a slower program
// to a RESOURCE_EXHAUSTED from a pack).
absl::Status BuildProjPacks(RewritePlan* plan, const PackContext& ctx);

// Would `reshape(transpose(x, perm), target)` hand back a VIEW, for a
// row-contiguous `x` of shape `src`?  Mirrors MLX's `prepare_reshape`
// (mlx/backend/common/common.cpp): collapse the input's contiguous runs, then
// factor the target's dims out of them.  Used by the dot lowering to price
// its own merge (a divergence from MLX costs or saves an optimization, never
// a result) and by the projection-pack analysis to prove a weight reads in
// place.  Defined in metal_proj.cc.
bool ReshapeIsView(const std::vector<int64_t>& src,
                   const std::vector<int64_t>& perm,
                   const std::vector<int64_t>& target);

// The cross-executable build cache's counters (P19), for the tests: a pack is
// a pure function of the reconstruction and the buffers it reads, so two
// EXECUTABLES over one model share it.  `blocked` counts the weights that
// packed one row block at a time and `whole` the ones that fell back.
struct PackStats {
  int64_t build_hits = 0;      // a pack another executable had already built
  int64_t build_misses = 0;    // ...and one this process built here
  int64_t build_declines = 0;  // a reconstruction the fingerprint cannot cover
  int64_t blocked = 0;
  int64_t whole = 0;
  int64_t entries = 0;         // how many packs the cache holds right now
  // The highest CLAIMED device memory any one pack wave reached, read from
  // the plugin's own libmlx (the host process's `mlx.core` is a different
  // runtime and reads zero).  This is the figure row-blocking bounds.
  uint64_t peak_bytes = 0;
};
PackStats QmmPackStats();
void ResetQmmPackStats();

// P19: the ops a row-blocked prologue may narrow (qmm.py `_ROW_LOCAL` plus
// the five whose row-locality is a rule about their dimension attributes).
// The pack build decides which VALUES are narrowed; the lowering asserts
// against this that nothing outside the set ever is.
const absl::flat_hash_set<std::string>& RowLocalOps();

// The environment knobs, read once (METALJAX_QMM, METALJAX_SDPA,
// METALJAX_RECOGNIZE).
bool QmmEnabled();
bool SdpaEnabled();
bool RecognizeEnabled();

// qmm.py `_hoist`: follow a value out of the loops that merely carry it
// around.  jax lowers a while_loop's closed-over constants as loop-carried
// state rather than as region captures, so a decode loop's weights arrive as
// body block arguments and the value that is constant for the whole loop --
// the one a prologue can evaluate -- is the while's initial operand.
mlir::Value HoistInvariant(mlir::Value v);

}  // namespace metaljax

#endif  // METALJAX_PLUGIN_NATIVE_METAL_METAL_RECOGNIZE_H_
