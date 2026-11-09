// metaljax native engine — msl_scan launches (ported from Stage 1's
// src/metaljax/msl_scan.py, deleted 0.11.6, ef5774d).
//
// The planning -- pattern match, mode choice, MSL generation -- is compile
// time work and lives in the tape builder (Stage 1's msl_scan.py, now
// metal/metal_msl*.cc); what lives here is the LAUNCH and the
// recipe that turns a kernel's outputs back into the loop's carries
// (MslPlan), the tape entry that dispatches one (Program::run_msl, which
// falls back to the interpreted loop the entry still carries), and the
// synchronous settling a traced kernel needs before its Metal library is
// known to build (Program::settle_msl).

#include "msl.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <tuple>

namespace metaljax {

// The pending list program.h declares.
thread_local std::vector<MslPlan*> t_msl_pending;

namespace {

int64_t shape_prod(const mx::Shape& s, const std::vector<int>& idx) {
  int64_t p = 1;
  for (int i : idx) p *= s[static_cast<size_t>(i)];
  return p;
}

}  // namespace

MslPlan::MslPlan(std::string name, std::string source, std::string header,
                 std::vector<std::string> input_names,
                 std::vector<std::string> output_names,
                 std::vector<std::vector<int>> out_shapes,
                 std::vector<int> out_dtypes, std::vector<int64_t> layout)
    : name_(std::move(name)), source_(std::move(source)),
      header_(std::move(header)), in_names_(std::move(input_names)),
      out_names_(std::move(output_names)) {
  for (const auto& s : out_shapes)
    out_shapes_.push_back(mx::Shape(s.begin(), s.end()));
  for (int c : out_dtypes) out_dtypes_.push_back(dtype_of(c));
  if (out_shapes_.size() != out_dtypes_.size() ||
      out_shapes_.size() != out_names_.size())
    throw std::invalid_argument("msl: output spec mismatch");
  // MJDBG_MSL_DUMP=<dir>: write every generated kernel to <dir>/<name>.msl.
  // A generated kernel that differs by one index expression is silent
  // wrongness, so being able to READ the shader is the first move of any
  // msl investigation -- it is what found the nested-scan P0 (twelve
  // unrolled steps all loading one hoisted window).
  if (const char* dir = std::getenv("MJDBG_MSL_DUMP")) {
    std::string path = std::string(dir) + "/" + name_ + ".msl";
    if (FILE* f = std::fopen(path.c_str(), "w")) {
      std::fprintf(f, "// inputs:");
      for (const std::string& n : in_names_) std::fprintf(f, " %s", n.c_str());
      std::fprintf(f, "\n// outputs:");
      for (const std::string& n : out_names_) std::fprintf(f, " %s", n.c_str());
      std::fprintf(f, "\n%s\n/* ---- source ---- */\n%s\n", header_.c_str(),
                   source_.c_str());
      std::fclose(f);
    }
  }
  parse(layout);
}

std::vector<mx::array> MslPlan::run(const std::vector<mx::array>& carries,
                                    const std::vector<mx::array>& srcs,
                                    bool in_trace,
                                    std::vector<MslPlan*>& pending) {
  if (carries.size() != static_cast<size_t>(ncarry_))
    throw std::runtime_error("msl: wrong carry count");
  if (srcs.size() != norms_.size())
    throw std::runtime_error("msl: wrong source count");
  build();

  // `Plan.run`'s `bufs`: a weight whose layout was canonicalized at plan
  // time is materialized here, per call, exactly as it is there (the
  // backward pass reads W^T, which is uncoalesced without this).
  std::vector<mx::array> bufs;
  bufs.reserve(srcs.size());
  for (size_t i = 0; i < srcs.size(); i++) {
    const Norm& n = norms_[i];
    mx::array b = srcs[i];
    if (n.on) {
      mx::array v = mx::as_strided(srcs[i], n.shape, n.strides, n.offset);
      b = mx::contiguous(mx::transpose(v, n.perm));
    }
    // A source the kernel expects f32 (a bf16 weight, `conv_f32_`): EXACT,
    // and paid once per call instead of per element per timestep in the
    // kernel's dot loops.
    if (b.dtype() != mx::float32 &&
        std::find(conv_f32_.begin(), conv_f32_.end(), static_cast<int>(i)) !=
            conv_f32_.end())
      b = mx::astype(b, mx::float32);
    bufs.push_back(std::move(b));
  }

  // ...and its `feed`: the unpacked sources, then one pooled buffer per
  // dtype (the 0.4.3 input packing, whose element offsets are already
  // baked into the generated source), then the state initializers.
  std::vector<mx::array> feed;
  feed.reserve(unpacked_.size() + packs_.size() + state_pos_.size());
  for (int sid : unpacked_) feed.push_back(bufs[static_cast<size_t>(sid)]);
  for (const Pack& p : packs_) {
    std::vector<mx::array> parts;
    parts.reserve(p.sids.size());
    for (int sid : p.sids)
      parts.push_back(mx::astype(
          mx::reshape(bufs[static_cast<size_t>(sid)], mx::Shape{-1}),
          p.dtype));
    feed.push_back(mx::concatenate(parts, 0));
  }
  for (int pos : state_pos_)
    feed.push_back(carries[static_cast<size_t>(pos)]);
  if (feed.size() != in_names_.size())
    throw std::runtime_error("msl: input count does not match the kernel");

  // Once per plan (the first launch), like msl_scan's own narration: the
  // binding order is what a mis-encoded recipe gets wrong, and it does
  // not change from call to call.
  if (g_cfg.debug && !narrated_) {
    narrated_ = true;
    std::string msg = "[metaljax] msl " + name_ +
                      ": grid=" + std::to_string(N_) +
                      " tg=" + std::to_string(tg_) + " in";
    for (size_t i = 0; i < feed.size(); i++) {
      msg += " " + in_names_[i] + "(";
      for (auto d : feed[i].shape()) msg += std::to_string(d) + ",";
      msg += std::to_string(feed[i].itemsize()) + "B)";
    }
    debug_line(msg);
  }
  std::vector<mx::array> outs = kernel_(
      feed, out_shapes_, out_dtypes_,
      std::tuple<int, int, int>{static_cast<int>(N_), 1, 1},
      std::tuple<int, int, int>{static_cast<int>(tg_), 1, 1}, {},
      std::nullopt, false, {});
  g_stats.msl_launches++;

  if (!validated_) {
    if (!in_trace) {
      // The first call proves the kernel: MLX generates the Metal library
      // at EVAL, and a build error raised on an async worker aborts the
      // process. Synchronous here, so the caller's catch can retire the
      // plan to the interpreted loop instead.
      mx::eval(outs);
      validated_ = true;
    } else {
      // Traced into an enclosing mx::compile graph: there is nothing to
      // evaluate here (these are tracers). The plan is unproven until the
      // whole call is settled, which Program::run does synchronously
      // while this list is non-empty -- msl_scan's own contract, and
      // engine.execute's `_msl_pending`.
      bool known = false;
      for (MslPlan* p : pending) known = known || p == this;
      if (!known) pending.push_back(this);
    }
  }

  if (outs.size() != out_shapes_.size())
    throw std::runtime_error("msl: kernel returned the wrong output count");
  std::vector<mx::array> vals(carries);
  const size_t ns = stacked_pos_.size();
  for (size_t q = 0; q < ns; q++)
    vals[static_cast<size_t>(stacked_pos_[q])] = outs[q];
  for (size_t j = 0; j < state_pos_.size(); j++)
    vals[static_cast<size_t>(state_pos_[j])] =
        outs[ns + static_cast<size_t>(nhidden_) + j];
  for (const auto& c : counters_) {
    const mx::array& x = carries[static_cast<size_t>(c.first)];
    vals[static_cast<size_t>(c.first)] =
        mx::add(x, weak_int(c.second * trip_, x));
  }
  std::vector<mx::array> folded;
  for (size_t ai = 0; ai < acc_.size(); ai++) {
    const auto& a = acc_[ai];
    const mx::array& x = carries[static_cast<size_t>(a.first)];
    if (!acc_groups_[ai].empty()) {
      vals[static_cast<size_t>(a.first)] =
          exact_accumulate(x, a.second, acc_groups_[ai], outs, ns, srcs);
      folded.push_back(vals[static_cast<size_t>(a.first)]);
      continue;
    }
    std::optional<mx::array> total;
    for (const AccNode& spec : a.second) {
      mx::array t = mx::sum(stacked_of(spec, outs, ns, srcs),
                            std::vector<int>{0});
      t = mx::reshape(t, x.shape());
      total = total ? mx::add(*total, t) : t;
    }
    if (!total) throw std::runtime_error("msl: accumulator with no terms");
    // A bf16 accumulator's hidden stacks are f32 (the kernel upconverts at
    // the store), so the total arrives f32; land it back on the carry's own
    // dtype or the loop's next iteration sees a promoted carry.  f32 plans
    // never take the astype.
    if (total->dtype() != x.dtype()) total = mx::astype(*total, x.dtype());
    vals[static_cast<size_t>(a.first)] = mx::add(x, *total);
  }
  // The fold kernels are proven the way the main one is: synchronously on
  // the first untraced call (a build error on an async worker aborts).
  if (!folds_validated_ && !folded.empty() && !in_trace) {
    mx::eval(folded);
    folds_validated_ = true;
  }
  return vals;
}

// The exact accumulation of a bf16 or f16 carry (the only dtypes the
// planner routes here; f32 and integer carries keep the one sum above):
// what the program computes per step, in its order.  Each dot term's
// per-step value is the f32 batched matmul `stacked_of` already returns,
// rounded ONCE onto the carry's dtype (XLA's dot: f32 products and
// accumulation, one rounding); a reduce term is folded as XLA:CPU folds it
// (`exact_term`: sequential up to 32 elements, a 32-wide tree past that); a
// group's items add left to right in that dtype; and the groups add onto
// the carry one step at a time, each add rounding -- `carry = (carry +
// G1[t]) + G2[t]` for t = 0, 1, ...  The f32 path's one sum over all steps rounds once at the
// end instead, which for bf16 is a different number (a T=256 bf16 weight
// gradient read 1784 where XLA:CPU and the interpreted body say 1952).
//
// The steps are ONE generated kernel per accumulator (after the reduce
// terms' own fold kernels, `seq_fold`): a thread per carry
// element, the time loop inside (it is sequential by definition), reading
// the per-step terms as they are -- the rounding of an f32 dot is the cast
// at the load, the adds are spelled `a = a + b` on the dtype exactly as
// MLX's own Add kernel is (so each is the interpreted body's add bit for
// bit), and the loads of 16 steps are issued ahead of their dependent adds:
// with as few threads as a small weight has elements, the chain is
// load-latency bound otherwise (measured n=16 x T=32768: 1.26 -> 0.76 ms).
mx::array MslPlan::exact_accumulate(const mx::array& x,
                                    const std::vector<AccNode>& terms,
                                    const std::vector<std::vector<int>>& groups,
                                    const std::vector<mx::array>& outs,
                                    size_t ns,
                                    const std::vector<mx::array>& srcs) {
  const mx::Dtype dt = x.dtype();
  const int64_t n = static_cast<int64_t>(x.size());
  if (n == 0 || trip_ == 0) return x;
  const std::string ty = dt == mx::bfloat16  ? "bfloat16_t"
                         : dt == mx::float16 ? "half"
                                             : "";
  if (ty.empty())
    throw std::runtime_error("msl: exact accumulation of an unsupported dtype");
  const mx::Shape tn{static_cast<mx::ShapeElem>(trip_),
                     static_cast<mx::ShapeElem>(n)};
  std::vector<mx::array> ins{
      mx::reshape(x, mx::Shape{static_cast<mx::ShapeElem>(n)})};
  std::vector<std::string> in_names{"acc"};
  // The kernel's name carries everything its source bakes in.
  std::string sig = ty + "_" + std::to_string(n) + "_" + std::to_string(trip_);
  size_t k = 0;
  for (const std::vector<int>& items : groups) {
    sig += "_g";
    for (int it : items) {
      if (it == 0) {
        sig += "z";
        continue;
      }
      mx::array d = mx::reshape(exact_term(terms[k++], dt, outs, ns, srcs), tn);
      sig += d.dtype() == mx::float32 ? "f" : (d.dtype() == dt ? "t" : "x");
      if (d.dtype() != mx::float32 && d.dtype() != dt) d = mx::astype(d, mx::float32);
      in_names.push_back("in" + std::to_string(ins.size() - 1));
      ins.push_back(d);
    }
  }
  const std::string name = "mj_accfold_" + sig;
  auto it = folds_.find(name);
  if (it == folds_.end()) {
    const std::string N = std::to_string(n) + "u";
    const int64_t U = 16;
    // One step's adds, reading term j's value for step-offset `u` from
    // `x<j>_<u>` (the unrolled body) or straight from memory (the tail).
    auto step = [&](const std::string& u, bool loaded) {
      std::string out;
      size_t j = 0;
      for (const std::vector<int>& items : groups) {
        out += "  { " + ty + " g = ";
        for (size_t q = 0; q < items.size(); q++) {
          std::string v;
          if (items[q] == 0) {
            v = "(" + ty + ")0";
          } else {
            v = loaded ? "x" + std::to_string(j) + "_" + u
                       : "in" + std::to_string(j) + "[(t + " + u + "u) * " + N +
                             " + i]";
            v = "(" + ty + ")(" + v + ")";
            j++;
          }
          out += q == 0 ? v + ";" : " g = g + " + v + ";";
        }
        out += " a = a + g; }\n";
      }
      return out;
    };
    std::string src =
        "uint i = thread_position_in_grid.x;\n"
        "if (i >= " + N + ") return;\n" + ty + " a = acc[i];\n"
        "uint t = 0;\n"
        "for (; t + " + std::to_string(U) + "u <= " + std::to_string(trip_) +
        "u; t += " + std::to_string(U) + "u) {\n";
    const size_t nterms = ins.size() - 1;
    for (int64_t u = 0; u < U; u++)
      for (size_t j = 0; j < nterms; j++)
        src += "  auto x" + std::to_string(j) + "_" + std::to_string(u) +
               " = in" + std::to_string(j) + "[(t + " + std::to_string(u) +
               "u) * " + N + " + i];\n";
    for (int64_t u = 0; u < U; u++) src += step(std::to_string(u), true);
    src += "}\nfor (; t < " + std::to_string(trip_) + "u; t++) {\n" +
           step("0", false) + "}\nout[i] = a;\n";
    it = folds_.emplace(name, mx::fast::metal_kernel(name, in_names, {"out"},
                                                     src, ""))
             .first;
  }
  const int tg = static_cast<int>(std::min<int64_t>(n, 256));
  std::vector<mx::array> r = it->second(
      ins, {mx::Shape{static_cast<mx::ShapeElem>(n)}}, {dt},
      std::tuple<int, int, int>{static_cast<int>(n), 1, 1},
      std::tuple<int, int, int>{tg, 1, 1}, {}, std::nullopt, false, {});
  return mx::reshape(r[0], x.shape());
}

// One accumulator term's per-step value, (trip, *shape): a reduce folded
// in `dt` as XLA:CPU folds it (`xla_cpu_reduce`), anything else as
// `stacked_of` computes it (f32 for a dot).
mx::array MslPlan::exact_term(const AccNode& s, mx::Dtype dt,
                              const std::vector<mx::array>& outs, size_t ns,
                              const std::vector<mx::array>& srcs) {
  // A dot (or a buffer) as it is: the fold kernel rounds it at the load.
  if (s.kind != 2) return stacked_of(s, outs, ns, srcs);
  // A cross-lane reduce (a bias gradient), rounding each partial sum to the
  // dtype -- not the f32 sum `stacked_of` takes.  The kept dims (the step
  // first) become rows, the reduced dims go last, in order.
  mx::array a = stacked_of(s.kids[0], outs, ns, srcs);
  if (a.dtype() != dt) a = mx::astype(a, dt);   // exact: bf16 values in f32
  std::vector<int> kept{0}, red;
  for (int i = 1; i < static_cast<int>(a.ndim()); i++) {
    if (std::find(s.dims.begin(), s.dims.end(), i - 1) != s.dims.end())
      red.push_back(i);
    else
      kept.push_back(i);
  }
  std::vector<int> order(kept);
  order.insert(order.end(), red.begin(), red.end());
  mx::Shape kshape;
  for (int i : kept) kshape.push_back(a.shape()[static_cast<size_t>(i)]);
  int64_t rows = 1;
  for (auto d : kshape) rows *= d;
  mx::Shape xs{static_cast<mx::ShapeElem>(rows)};
  std::vector<int64_t> d;
  for (int i : red) {
    d.push_back(a.shape()[static_cast<size_t>(i)]);
    xs.push_back(a.shape()[static_cast<size_t>(i)]);
  }
  mx::array r = xla_cpu_reduce(mx::reshape(mx::transpose(a, order), xs),
                               std::move(d), dt);
  r = mx::reshape(r, kshape);
  if (!is_identity_perm(s.perm)) {
    std::vector<int> p{0};
    for (int d : s.perm) p.push_back(d + 1);
    r = mx::transpose(r, p);
  }
  mx::Shape want{static_cast<mx::ShapeElem>(trip_)};
  for (auto d : s.shape) want.push_back(d);
  return mx::reshape(r, want);
}

// XLA:CPU's reduce-sum of `x` (R, d_1, ..., d_k) over every dim but the
// first, in `dt` from a +0 init, each add rounding.  It is NOT one
// sequential fold past 32 elements: cpu_compiler.cc runs
// TreeReductionRewriter (xla/hlo/transforms/simplifiers/
// tree_reduction_rewriter.cc, window 32), which leaves a reduce whose
// reduced extents are all <= 32 alone -- the CPU emitter then folds it in
// row-major index order -- and rewrites any other into a reduce_window
// (window = stride = min(d_i, 32) on each reduced dim, kSame padding: the
// ceil(d/w)*w - d pad split low = half, high = the rest; each window folded
// row-major from the init) and the same reduce of the window results, which
// it rewrites again while an extent is above 32.  A padded position is
// skipped (elemental_ir_emitter.cc: `in_bounds`); here it is a +0 added onto
// a partial that started from +0, the same number (such a partial is never
// -0).  CPU-only model check, bf16: 406/406 outputs over 17 shapes, n = 33
// ... 5000, several reduced dims and kept dims between them included
// (~/.cache/metaljax-bench/logs/jax0120/mslbits/r2/out/cpu_tree_model.txt);
// one sequential fold matched 8/16 at n = 33, 0 at n >= 1000.  f16
// single-dim reduces match too; an f16 reduce over SEVERAL dims does not
// always (XLA:CPU's native-f16 loop, not modelled; notes/msl-dtype-semantics).
mx::array MslPlan::xla_cpu_reduce(mx::array x, std::vector<int64_t> d,
                                  mx::Dtype dt) {
  constexpr int64_t kWindow = 32;
  const auto R = static_cast<mx::ShapeElem>(x.shape()[0]);
  for (int64_t e : d)
    if (e == 0) return mx::zeros(mx::Shape{R}, dt);   // the init
  if (d.empty()) {
    d = {1};
    x = mx::reshape(x, mx::Shape{R, 1});
  }
  while (true) {
    int64_t n = 1;
    bool small = true;
    for (int64_t e : d) {
      n *= e;
      small = small && e <= kWindow;
    }
    if (small) {
      // seq_fold folds down COLUMNS: one thread per column.
      mx::array cols = mx::reshape(x, mx::Shape{R, static_cast<mx::ShapeElem>(n)});
      return seq_fold(mx::transpose(cols, {1, 0}), dt);
    }
    const size_t k = d.size();
    std::vector<int> axes;
    mx::Shape lo, hi, split{R}, os{R};
    std::vector<int64_t> o(k);
    bool padded = false;
    int64_t W = 1, O = 1;
    for (size_t i = 0; i < k; i++) {
      const int64_t w = std::min(d[i], kWindow);
      o[i] = (d[i] + w - 1) / w;
      const int64_t tot = o[i] * w - d[i];
      axes.push_back(static_cast<int>(i) + 1);
      lo.push_back(static_cast<mx::ShapeElem>(tot / 2));
      hi.push_back(static_cast<mx::ShapeElem>(tot - tot / 2));
      padded = padded || tot > 0;
      split.push_back(static_cast<mx::ShapeElem>(o[i]));
      split.push_back(static_cast<mx::ShapeElem>(w));
      os.push_back(static_cast<mx::ShapeElem>(o[i]));
      W *= w;
      O *= o[i];
    }
    if (padded) x = mx::pad(x, axes, lo, hi, mx::array(0.0f, dt));
    // (R, o_1, w_1, ..., o_k, w_k) -> (w_1..w_k | R, o_1..o_k): a window's
    // elements row-major down a column, one column per (row, window).
    std::vector<int> perm;
    for (size_t i = 0; i < k; i++) perm.push_back(2 + 2 * static_cast<int>(i));
    perm.push_back(0);
    for (size_t i = 0; i < k; i++) perm.push_back(1 + 2 * static_cast<int>(i));
    mx::array cols = mx::reshape(
        mx::transpose(mx::reshape(x, split), perm),
        mx::Shape{static_cast<mx::ShapeElem>(W),
                  static_cast<mx::ShapeElem>(static_cast<int64_t>(R) * O)});
    x = mx::reshape(seq_fold(cols, dt), os);
    d = std::move(o);
  }
}

// `cols` is (m, n): for every column j, a sequential fold down its m rows in
// `dt` from a +0 start (a reduce's init), each add rounding --
// `((0 + c[0][j]) + c[1][j]) + ...` -- spelled `a = a + x` on the dtype,
// exactly as MLX's own Add kernel is, so each add is the interpreted body's
// bit for bit.  One thread per column, the fold inside: a small generated
// kernel (MLX has no sequential reduction).
mx::array MslPlan::seq_fold(const mx::array& cols_in, mx::Dtype dt) {
  const int64_t m = cols_in.shape()[0];
  const int64_t n = cols_in.shape()[1];
  const std::string ty = dt == mx::bfloat16  ? "bfloat16_t"
                         : dt == mx::float16 ? "half"
                                             : "";
  if (ty.empty())
    throw std::runtime_error("msl: exact accumulation of an unsupported dtype");
  const std::string name = "mj_seqfold_" + ty + "_" + std::to_string(m) +
                           "_" + std::to_string(n);
  auto it = folds_.find(name);
  if (it == folds_.end()) {
    const std::string N = std::to_string(n) + "u";
    const std::string src =
        "uint j = thread_position_in_grid.x;\n"
        "if (j >= " + N + ") return;\n" + ty + " a = (" + ty + ")0;\n" +
        "for (uint k = 0u; k < " + std::to_string(m) +
        "u; k++) a = a + cols[k * " + N + " + j];\n"
        "out[j] = a;\n";
    it = folds_.emplace(name, mx::fast::metal_kernel(name, {"cols"}, {"out"},
                                                     src, ""))
             .first;
  }
  mx::array cols = mx::contiguous(cols_in);
  if (cols.dtype() != dt) cols = mx::astype(cols, dt);
  const int tg = static_cast<int>(std::min<int64_t>(n, 256));
  std::vector<mx::array> r = it->second(
      {cols}, {mx::Shape{static_cast<mx::ShapeElem>(n)}}, {dt},
      std::tuple<int, int, int>{static_cast<int>(n), 1, 1},
      std::tuple<int, int, int>{tg, 1, 1}, {}, std::nullopt, false, {});
  return r[0];
}

// Layout, in the order metaljax.tape._lower_msl writes it:
//   N, threadgroup, trip, start, nsources, nhidden, ncarry
//   per source: on?, [shape], [strides], offset, [perm]   (weight norm)
//   [unpacked sids]
//   npacks, then per pack: dtype, [sids]
//   [state carry positions], [stacked carry positions], [pass-throughs]
//   ncounters, then per counter: position, per-iteration delta
//   naccumulators, then per one: position, nterms, term trees
void MslPlan::parse(const std::vector<int64_t>& layout) {
  Cursor c(layout);
  N_ = c.next();
  tg_ = c.next();
  trip_ = c.next();
  start_ = c.next();
  const int64_t nsrc = c.next();
  nhidden_ = static_cast<int>(c.next());
  ncarry_ = static_cast<int>(c.next());
  for (int64_t i = 0; i < nsrc; i++) {
    Norm n;
    n.on = c.flag();
    if (n.on) {
      n.shape = c.shp();
      std::vector<int64_t> st = c.vec64();
      n.strides = mx::Strides(st.begin(), st.end());
      n.offset = static_cast<size_t>(c.next());
      n.perm = c.vec();
    }
    norms_.push_back(std::move(n));
  }
  unpacked_ = c.vec();
  int64_t npacks = c.next();
  for (int64_t i = 0; i < npacks; i++) {
    Pack p;
    p.dtype = dtype_of(c.next());
    p.sids = c.vec();
    packs_.push_back(std::move(p));
  }
  state_pos_ = c.vec();
  stacked_pos_ = c.vec();
  passthrough_ = c.vec();
  int64_t ncnt = c.next();
  for (int64_t i = 0; i < ncnt; i++) {
    int pos = static_cast<int>(c.next());
    counters_.emplace_back(pos, c.next());
  }
  int64_t nacc = c.next();
  for (int64_t i = 0; i < nacc; i++) {
    int pos = static_cast<int>(c.next());
    int64_t nterms = c.next();
    std::vector<AccNode> terms;
    for (int64_t t = 0; t < nterms; t++) terms.push_back(parse_node(c));
    acc_.emplace_back(pos, std::move(terms));
  }
  // Optional tail (the native lowering, and only when non-empty): sources
  // the kernel expects converted to f32.  Stage 1's writer ends above.
  if (!c.done()) conv_f32_ = c.vec();
  // ...then, only when some accumulator carry is not f32 (and with the list
  // above written even if empty): per accumulator [ngroups, then per group
  // nitems, items...], the exact per-step chain its terms form (metal_msl.cc
  // `MatchAccumExact`: item 1 the next term, 0 a +0).
  acc_groups_.assign(acc_.size(), {});
  if (!c.done()) {
    std::vector<int> g = c.vec();
    size_t k = 0;
    auto next = [&]() {
      if (k >= g.size()) throw std::invalid_argument("msl: bad accumulator groups");
      return g[k++];
    };
    for (size_t i = 0; i < acc_.size(); i++) {
      const int ngroups = next();
      size_t nterms = 0;
      for (int j = 0; j < ngroups; j++) {
        const int nitems = next();
        if (nitems < 1) throw std::invalid_argument("msl: bad accumulator groups");
        std::vector<int> items;
        for (int q = 0; q < nitems; q++) {
          const int it = next();
          if (it != 0 && it != 1)
            throw std::invalid_argument("msl: bad accumulator groups");
          nterms += static_cast<size_t>(it);
          items.push_back(it);
        }
        acc_groups_[i].push_back(std::move(items));
      }
      if (ngroups != 0 && nterms != acc_[i].second.size())
        throw std::invalid_argument("msl: accumulator groups do not cover its terms");
    }
    if (k != g.size()) throw std::invalid_argument("msl: bad accumulator groups");
  }
  if (!c.done()) throw std::invalid_argument("msl: layout has trailing data");
  if (out_shapes_.size() !=
      stacked_pos_.size() + static_cast<size_t>(nhidden_) +
          state_pos_.size())
    throw std::invalid_argument("msl: output count does not match the plan");
  // Every index the recipe will subscript with, checked once, here.
  auto carry = [&](int p) {
    if (p < 0 || p >= ncarry_)
      throw std::invalid_argument("msl: carry index out of range");
  };
  auto source = [&](int s) {
    if (s < 0 || static_cast<size_t>(s) >= norms_.size())
      throw std::invalid_argument("msl: source index out of range");
  };
  for (int p : state_pos_) carry(p);
  for (int p : stacked_pos_) carry(p);
  for (int p : passthrough_) carry(p);
  for (const auto& c2 : counters_) carry(c2.first);
  for (const auto& a : acc_) carry(a.first);
  for (int s : unpacked_) source(s);
  for (const Pack& p : packs_)
    for (int s : p.sids) source(s);
  for (int s : conv_f32_) source(s);
}

AccNode MslPlan::parse_node(Cursor& c) {
  AccNode n;
  n.kind = static_cast<int>(c.next());
  switch (n.kind) {
    case 0:
      n.idx = static_cast<int>(c.next());
      break;
    case 1:
      n.idx = static_cast<int>(c.next());
      n.a = c.next();
      n.b = c.next();
      n.shape = c.shp();
      break;
    case 2:
      n.kids.push_back(parse_node(c));
      n.dims = c.vec();
      n.perm = c.vec();
      n.shape = c.shp();
      break;
    case 3:
      n.kids.push_back(parse_node(c));
      n.kids.push_back(parse_node(c));
      n.lb = c.vec();
      n.rb = c.vec();
      n.lc = c.vec();
      n.rc = c.vec();
      n.perm = c.vec();
      n.lshape = c.shp();
      n.rshape = c.shp();
      break;
    default:
      throw std::invalid_argument("msl: bad accumulator node");
  }
  return n;
}

void MslPlan::build() {
  if (built_) return;
  kernel_ = mx::fast::metal_kernel(name_, in_names_, out_names_, source_,
                                   header_);
  built_ = true;
}

// `Plan.run`'s `stacked`: the (L, *per-step) array an accumulator term
// contributes, either straight out of the kernel, straight out of a
// device buffer, or reduced/contracted after it (loop fission -- a
// cross-lane dot cannot run per lane, so the kernel stacks its operands
// and one batched matmul finishes the job here).
mx::array MslPlan::stacked_of(const AccNode& s,
                             const std::vector<mx::array>& outs, size_t ns,
                             const std::vector<mx::array>& srcs) const {
  // Bounds are checked rather than trusted: an index the lowering got
  // wrong reads whatever is next in memory, which is a NaN or a crash
  // depending on the day (it was both, before the source count and the
  // accumulator recipes were made to agree).
  switch (s.kind) {
    case 0: {
      const size_t i = ns + static_cast<size_t>(s.idx);
      if (s.idx < 0 || i >= outs.size())
        throw std::runtime_error("msl: hidden stack out of range");
      return outs[i];
    }
    case 1: {
      if (s.idx < 0 || static_cast<size_t>(s.idx) >= srcs.size())
        throw std::runtime_error("msl: accumulator source out of range");
      const mx::array& src = srcs[static_cast<size_t>(s.idx)];
      const int64_t b2 = s.a * start_ + s.b;
      mx::Shape start(src.ndim(), 0), stop(src.shape());
      mx::array sl = src;
      if (s.a == 1) {
        start[0] = static_cast<mx::ShapeElem>(b2);
        stop[0] = static_cast<mx::ShapeElem>(b2 + trip_);
        sl = mx::slice(src, start, stop);
      } else {
        start[0] = static_cast<mx::ShapeElem>(b2 - trip_ + 1);
        stop[0] = static_cast<mx::ShapeElem>(b2 + 1);
        sl = mx::flip(mx::slice(src, start, stop), 0);
      }
      mx::Shape want{static_cast<mx::ShapeElem>(trip_)};
      for (auto d : s.shape) want.push_back(d);
      return mx::reshape(sl, want);
    }
    case 2: {
      mx::array a = stacked_of(s.kids[0], outs, ns, srcs);
      std::vector<int> axes;
      for (int d : s.dims) axes.push_back(d + 1);
      a = mx::sum(a, axes);
      if (!is_identity_perm(s.perm)) {
        std::vector<int> p{0};
        for (int d : s.perm) p.push_back(d + 1);
        a = mx::transpose(a, p);
      }
      mx::Shape want{static_cast<mx::ShapeElem>(trip_)};
      for (auto d : s.shape) want.push_back(d);
      return mx::reshape(a, want);
    }
    case 3: {
      mx::array A = stacked_of(s.kids[0], outs, ns, srcs);
      mx::array B = stacked_of(s.kids[1], outs, ns, srcs);
      // Hidden stacks may have been unit-squeezed at plan time; restore
      // the operand's exact rank (free -- all the dropped dims are 1).
      A = with_lead(A, s.lshape);
      B = with_lead(B, s.rshape);
      const int lrank = static_cast<int>(s.lshape.size());
      const int rrank = static_cast<int>(s.rshape.size());
      std::vector<int> zb_l{0}, zb_r{0}, c_l, c_r, f_l, f_r;
      for (int d : s.lb) zb_l.push_back(d + 1);
      for (int d : s.rb) zb_r.push_back(d + 1);
      for (int d : s.lc) c_l.push_back(d + 1);
      for (int d : s.rc) c_r.push_back(d + 1);
      auto has = [](const std::vector<int>& v, int x) {
        return std::find(v.begin(), v.end(), x) != v.end();
      };
      for (int i = 0; i <= lrank; i++)
        if (!has(zb_l, i) && !has(c_l, i)) f_l.push_back(i);
      for (int i = 0; i <= rrank; i++)
        if (!has(zb_r, i) && !has(c_r, i)) f_r.push_back(i);
      std::vector<int> pl(zb_l), pr(zb_r);
      pl.insert(pl.end(), f_l.begin(), f_l.end());
      pl.insert(pl.end(), c_l.begin(), c_l.end());
      pr.insert(pr.end(), c_r.begin(), c_r.end());
      pr.insert(pr.end(), f_r.begin(), f_r.end());
      mx::array At = mx::transpose(A, pl);
      mx::array Bt = mx::transpose(B, pr);
      const int64_t bsz = shape_prod(A.shape(), zb_l);
      const int64_t m = shape_prod(A.shape(), f_l);
      const int64_t kk = shape_prod(A.shape(), c_l);
      const int64_t n2 = shape_prod(B.shape(), f_r);
      mx::array out = mx::matmul(
          mx::reshape(At, mx::Shape{static_cast<mx::ShapeElem>(bsz),
                                    static_cast<mx::ShapeElem>(m),
                                    static_cast<mx::ShapeElem>(kk)}),
          mx::reshape(Bt, mx::Shape{static_cast<mx::ShapeElem>(bsz),
                                    static_cast<mx::ShapeElem>(kk),
                                    static_cast<mx::ShapeElem>(n2)}));
      mx::Shape want;
      for (int i : zb_l) want.push_back(A.shape()[static_cast<size_t>(i)]);
      for (int i : f_l) want.push_back(A.shape()[static_cast<size_t>(i)]);
      for (int i : f_r) want.push_back(B.shape()[static_cast<size_t>(i)]);
      mx::array arr = mx::reshape(out, want);
      if (!is_identity_perm(s.perm)) {
        std::vector<int> p{0};
        for (int d : s.perm) p.push_back(d + 1);
        arr = mx::transpose(arr, p);
      }
      return arr;
    }
    default:
      throw std::runtime_error("msl: bad accumulator node");
  }
}

// `x` reshaped to (L, *want) when its trailing dims are not already that.
mx::array MslPlan::with_lead(const mx::array& x, const mx::Shape& want) {
  if (x.ndim() == want.size() + 1) {
    bool same = true;
    for (size_t i = 0; i < want.size(); i++)
      same = same && x.shape()[i + 1] == want[i];
    if (same) return x;
  }
  mx::Shape s{x.shape()[0]};
  for (auto d : want) s.push_back(d);
  return mx::reshape(x, s);
}

// A counted loop msl_scan planned into one generated kernel. The entry is
// a kWhile in every other respect -- same attrs, same carries, the same
// cond/body sub-programs when they lowered -- with the kernel's launch
// recipe and the arrays it reads appended. So a plan that dies falls back
// to the loop it was standing in for, in this very call: the carries are
// untouched (the kernel writes only its own outputs), and the Python
// engine does exactly this when `try_run` raises.
void Program::run_msl(const Entry& e,
                      std::vector<std::optional<mx::array>>& env,
                      bool in_trace) const {
  auto in = [&](size_t i) -> const mx::array& {
    const auto& v = env[e.ins[i]];
    if (!v) throw std::runtime_error("tape: read of a dropped slot");
    return *v;
  };
  MslPlan* plan = e.msl.get();
  if (plan != nullptr && !plan->dead()) {
    const int64_t ncarry = e.attrs[0];
    const size_t base = e.ins.size() - plan->num_sources();
    std::vector<mx::array> carries, srcs;
    for (int64_t i = 0; i < ncarry; i++) carries.push_back(in(i));
    for (size_t i = base; i < e.ins.size(); i++) srcs.push_back(in(i));
    std::exception_ptr err;
    try {
      std::vector<mx::array> vals =
          plan->run(carries, srcs, in_trace, t_msl_pending);
      write_results(e, env, vals);
      return;
    } catch (const std::exception& ex) {
      if (is_cap_poisoned(ex)) throw;   // control.cc BodyRunner::step
      err = std::current_exception();
    }
    // Outside the handler, holding none of the failed launch's arrays, and
    // with what it left encoded committed (program.h `retire_failed_eval`):
    // the loop below reads the same carries.
    // msl_scan.try_run's policy: whatever went wrong, this kernel is not
    // going to work, so the loop stops asking for it.
    if (!retire_failed_eval()) throw_cap_poisoned("an msl_scan launch");
    plan->kill();
    g_stats.msl_failures++;
    if (e.regions.size() < 2) {
      // Nothing to fall back to (the body is outside the native op set):
      // the caller retires the tape and the Python engine runs the
      // program, kernel recovery and all.
      std::rethrow_exception(err);
    }
    debug_print("msl_scan kernel failed; running the loop instead");
  }
  run_while(e, env, in_trace);
}

// engine.execute's msl recovery, on the native side of the boundary: a
// generated kernel that was TRACED into a compiled graph has never been
// built, so the call is settled here, synchronously, while any such plan
// is unproven -- a Metal build error surfacing later, on an async worker,
// aborts the process. On a failure the plans that could be at fault are
// retired (they fall back to their interpreted loops), the compiled
// graphs that embedded their kernels go with them, and the program is run
// again. Once, and only for programs with no host call in them: a rerun
// repeats whatever the first attempt already did to the world.
void Program::settle_msl(const std::vector<mx::array>& inputs,
                         std::vector<mx::array>& outs) {
  if (t_msl_pending.empty()) return;
  // Bounded, and it has to be: the rerun can REACH a plan the first attempt
  // never launched. A loop whose kernel is retired runs its body instead, and
  // the body may hold a loop of its own -- so a nested scan hands back a
  // second unproven plan on the very run that was recovering from the first
  // (P21: found by METALJAX_MSL_FORCE_BUILD_FAIL over execute_test's "msl
  // nested unrolled loop"). Stage 1 answered this by disabling the whole
  // persistent-kernel path for the program and letting the interpreter run it
  // (engine.execute's `_no_msl`); with no Python engine underneath, the same
  // answer is: retire EVERY plan this program holds and run it once more,
  // after which no kernel can fail because none is left.
  for (int round = 0; !t_msl_pending.empty(); round++) {
    std::exception_ptr err;
    try {
      mx::eval(outs);
      for (MslPlan* p : t_msl_pending) p->validate();
      t_msl_pending.clear();
      return;
    } catch (const std::exception& ex) {
      // A governor refusal says the machine is out of memory, not that this
      // kernel is unbuildable: retiring a plan over it would cost the program
      // its kernels for the rest of the process (see run_recovering).
      if (is_oom(ex)) throw;
      err = std::current_exception();
    }
    // What the failed settle left encoded, committed before anything is
    // freed (program.h `retire_failed_eval`); the rerun below starts over
    // from `inputs`, so a buffer that failed anyway loses nothing it reads.
    retire_failed_eval();
    for (MslPlan* p : t_msl_pending) p->kill();
    g_stats.msl_failures++;
    t_msl_pending.clear();
    // A rerun repeats whatever the first attempt already did to the world, so
    // a program holding a host call keeps the failure.
    if (has_host() || round >= 1) {
      if (has_host() || round >= 2) std::rethrow_exception(err);
      // Second failure: no more one-plan-at-a-time recovery.
      debug_print("a second msl_scan kernel failed to build; retiring every "
                  "kernel in this program");
      disable_msl_deep();
    } else {
      debug_print("a traced msl_scan kernel failed to build; dropping it and "
                  "rerunning the program");
    }
    drop_compiled_deep();
    gc_collect();
    mx::clear_cache();
    outs = run_recovering(inputs);
  }
}

// Every generated kernel this program (or any region of it) holds, retired.
// The entries fall back to the interpreted loops they carry alongside, which
// is what makes the recovery above terminate.
void Program::disable_msl_deep() {
  for (Entry& e : ops_) {
    if (e.msl) e.msl->kill();
    for (const auto& r : e.regions) r->disable_msl_deep();
  }
}

}  // namespace metaljax
