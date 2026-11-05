// metaljax native engine — reductions (ported from Stage 1's
// src/metaljax/ops/reduction.py, deleted 0.11.6, ef5774d).
//
// Four shapes of the same op. A monoid reduce goes straight to MLX; the
// (values, indices) pair jax lowers argmax/argmin to carries XLA's NaN rule,
// which is why it is not just an argmax call; a body neither table
// recognizes runs pairwise over whole arrays through `generic_reduce`; and
// reduce_window is the cumulative peephole or one strided view of every
// window fed to any of the three.

#include "program.h"

#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace metaljax {

namespace {

// Reduce monoids, resolved at lowering time from the body op and the input
// element type (ops/reduction.py picked _BOOL_REDUCERS vs _REDUCERS on the
// dtype, which is static in the IR).
mx::array reduce_apply(int64_t kind, const mx::array& x,
                       const std::vector<int>& axes) {
  mx::array out = [&]() -> mx::array {
    switch (kind) {
      case 0: return mx::sum(x, axes);
      case 1: return mx::prod(x, axes);
      case 2: return mx::max(x, axes);
      case 3: return mx::min(x, axes);
      case 4: return mx::any(x, axes);
      case 5: return mx::all(x, axes);
      default: throw std::invalid_argument("tape: bad reduce kind");
    }
  }();
  // MLX's sum and prod ACCUMULATE WIDER, the way numpy does: an int8 sum
  // comes back int32, a uint8 one uint32 (min/max/any/all do not, and no
  // float type does). A StableHLO reduce returns the operand's element
  // type, which is what the executable declares, so fold the accumulator
  // back to it. The value is XLA's: two's-complement arithmetic is a ring
  // homomorphism, so one truncation at the end is the same answer as the
  // wrap XLA takes at every step. Stage 1 never saw this because its
  // to_host casts a result to the declared dtype on the way out -- which
  // does nothing for a reduce feeding more ops on the device.
  if ((kind == 0 || kind == 1) && out.dtype() != x.dtype())
    out = mx::astype(out, x.dtype());
  return out;
}

mx::array reduce_combine(int64_t kind, const mx::array& a,
                         const mx::array& b) {
  switch (kind) {
    case 0: return mx::add(a, b);
    case 1: return mx::multiply(a, b);
    case 2: return mx::maximum(a, b);
    case 3: return mx::minimum(a, b);
    case 4: return mx::logical_or(a, b);
    case 5: return mx::logical_and(a, b);
    default: throw std::invalid_argument("tape: bad reduce kind");
  }
}

// The identity of reduce kind `kind` in storage dtype `dt`: what a hole of a
// window holds when holes are SKIPPED rather than read as the init (the
// METALJAX_REDUCE_WINDOW_SKIP_HOLES prototype, metal_lowering.cc
// `kSkipWindowHoles`).  An emulated type's storage is wider than the type,
// and its extremes (-inf in an f16 holding an f8 grid, -128 in an int8
// holding an int4) are outside the grid -- harmless, since an identity never
// wins a fold unless the whole window is holes, and then the init is what
// comes back.
mx::array monoid_identity(int64_t kind, mx::Dtype dt) {
  switch (kind) {
    case 0: return mx::zeros({}, dt);
    case 1: return mx::ones({}, dt);
    case 4: return mx::array(false);
    case 5: return mx::array(true);
    case 2:
    case 3: {
      const bool lowest = kind == 2;
      if (is_bool(dt)) return mx::array(!lowest);
      if (is_float(dt))
        return mx::array(lowest ? -std::numeric_limits<float>::infinity()
                                : std::numeric_limits<float>::infinity(),
                         dt);
      const mx::iinfo info(dt);
      return lowest ? mx::array(info.min, dt) : mx::array(info.max, dt);
    }
    default: throw std::invalid_argument("tape: bad reduce kind");
  }
}

// --------------------------------------------------------------------------
// reduce_window (src/metaljax/ops/reduction.py `_extract_windows`)
// --------------------------------------------------------------------------
//
// Base-dilate with the init, pad with the init, then read every window out
// of ONE strided view. Every shape here is static and tape.py resolved it;
// what is left is the four MLX calls, in the handler's order — including
// the materialization at the end, which is not an optimization but a
// workaround: MLX 0.32 reductions over a strided view read stale device
// memory once the reshape folds the window block into a non-unit stride.

struct WindowPlan {
  struct Dil {
    int axis;
    int b;
    mx::Shape shape;   // the array's shape with this axis dilated
    int end;           // ...and the extent kept after the holes are cut
  };
  std::vector<Dil> dils;
  bool padded = false;
  std::vector<int> lo, hi;
  mx::Shape view_shape;
  mx::Strides view_strides;
  mx::Shape flat;      // out_sizes + [prod(window)]
  bool empty = false;
  mx::Shape out_sizes;
};

WindowPlan read_window_plan(Cursor& c) {
  WindowPlan p;
  int64_t ndil = c.next();
  for (int64_t i = 0; i < ndil; i++) {
    WindowPlan::Dil d;
    d.axis = static_cast<int>(c.next());
    d.b = static_cast<int>(c.next());
    d.shape = c.shp();
    d.end = static_cast<int>(c.next());
    p.dils.push_back(std::move(d));
  }
  p.padded = c.flag();
  p.lo = c.vec();
  p.hi = c.vec();
  p.view_shape = c.shp();
  std::vector<int64_t> st = c.vec64();
  p.view_strides = mx::Strides(st.begin(), st.end());
  p.flat = c.shp();
  p.empty = c.flag();
  p.out_sizes = c.shp();
  return p;
}

mx::array extract_windows(const WindowPlan& p, mx::array x,
                          const mx::array& init) {
  for (const WindowPlan::Dil& d : p.dils) {
    // Holes of the init value, the operand written into every b-th slot.
    mx::array holes =
        mx::contiguous(mx::broadcast_to(mx::astype(init, x.dtype()), d.shape));
    mx::Shape start(d.shape.size(), 0), strides(d.shape.size(), 1);
    strides[static_cast<size_t>(d.axis)] = d.b;
    holes = mx::slice_update(holes, x, start, d.shape, strides);
    mx::Shape stop = d.shape;
    stop[static_cast<size_t>(d.axis)] = d.end;
    x = mx::slice(holes, start, stop);
  }
  if (p.padded) {
    std::vector<int> ax(p.lo.size());
    for (size_t i = 0; i < ax.size(); i++) ax[i] = static_cast<int>(i);
    x = mx::pad(x, ax, mx::Shape(p.lo.begin(), p.lo.end()),
                mx::Shape(p.hi.begin(), p.hi.end()),
                mx::astype(init, x.dtype()), "constant");
  }
  x = mx::contiguous(x);   // as_strided needs row-contiguous storage
  return mx::contiguous(
      mx::reshape(mx::as_strided(x, p.view_shape, p.view_strides, 0), p.flat));
}

}  // namespace

bool Program::step_reduce(const Entry& e,
                          std::vector<std::optional<mx::array>>& env,
                          bool in_trace) const {
  auto in = [&](size_t i) -> const mx::array& {
    const auto& v = env[e.ins[i]];
    if (!v) throw std::runtime_error("tape: read of a dropped slot");
    return *v;
  };
  const std::vector<int64_t>& at = e.attrs;

  switch (e.op) {
    case kReduce: {
      // ops/reduction.py _reduce, single-operand monoid form.
      const mx::array& x = in(0);
      const mx::array& init = in(1);
      int64_t kind = at[0];
      int64_t ndims = at[1];
      std::vector<int> dims = axes(at, 2, ndims);
      bool empty = false;
      for (auto s : x.shape()) if (s == 0) empty = true;
      if (empty) {
        // MLX reducers crash on zero-size inputs (mx.max raises; a
        // zero-size uint32 sum aborts in a missing Metal kernel). An
        // empty fold is well defined: the init value.
        mx::Shape out;
        for (size_t i = 0; i < x.shape().size(); i++) {
          bool reduced = false;
          for (int d : dims) if (static_cast<size_t>(d) == i) reduced = true;
          if (!reduced) out.push_back(x.shape()[i]);
        }
        bool reduced_empty = false;
        for (int d : dims) if (x.shape()[d] == 0) reduced_empty = true;
        env[e.outs[0]] =
            reduced_empty
                ? mx::broadcast_to(mx::astype(init, x.dtype()), out)
                : mx::zeros(out, x.dtype());
        break;
      }
      mx::array out = dims.empty() ? x : reduce_apply(kind, x, dims);
      env[e.outs[0]] = reduce_combine(kind, out, init);
      break;
    }

    case kArgReduce: {
      // ops/reduction.py _reduce, the (values, indices) form jax lowers
      // argmax/argmin to. Ties resolve to the lowest index, which is
      // MLX's first-occurrence answer; the NaN rules are XLA's, not
      // MLX's, and are the reason this is not just an argmax call.
      const mx::array& x = in(0);
      const mx::array& ids = in(1);
      bool is_max = at[0] != 0;
      int d = static_cast<int>(at[1]);
      bool empty = false;
      for (auto s : x.shape()) if (s == 0) empty = true;
      if (empty) {
        // Only BATCH dims can be zero here (jax forbids argmax over an
        // empty reduced axis) and MLX's reducers crash on empties.
        mx::Shape out;
        for (size_t i = 0; i < x.shape().size(); i++)
          if (static_cast<int>(i) != d) out.push_back(x.shape()[i]);
        env[e.outs[0]] = mx::zeros(out, x.dtype());
        env[e.outs[1]] = mx::zeros(out, ids.dtype());
        break;
      }
      mx::array val = is_max ? mx::max(x, d) : mx::min(x, d);
      mx::array arg = is_max ? mx::argmax(x, d) : mx::argmin(x, d);
      if (is_float(x.dtype())) {
        // XLA/numpy: a NaN wins argmax AND argmin, and the FIRST one's
        // index is the answer. MLX skips NaNs entirely.
        mx::array nans = mx::isnan(x);
        mx::array has_nan = mx::any(nans, std::vector<int>{d});
        mx::array first_nan = mx::argmax(nans, d);
        arg = mx::where(has_nan, first_nan, arg);
        val = mx::where(
            has_nan,
            mx::array(std::numeric_limits<double>::quiet_NaN(), val.dtype()),
            val);
      }
      mx::array idx = mx::take_along_axis(ids, mx::expand_dims(arg, d), d);
      env[e.outs[0]] = val;
      env[e.outs[1]] = mx::squeeze(idx, d);
      break;
    }

    case kGenericReduce: {
      // ops/reduction.py _reduce's last arm. Operands are the n inputs,
      // the n inits, then the body's captures.
      Cursor c(at);
      size_t n = static_cast<size_t>(c.next());
      std::vector<int> keep = c.vec();
      std::vector<int> dims = c.vec();
      int64_t ncaps = c.next();
      std::vector<mx::array> inputs, inits, caps;
      for (size_t i = 0; i < n; i++) inputs.push_back(in(i));
      for (size_t i = 0; i < n; i++) inits.push_back(in(n + i));
      for (int64_t i = 0; i < ncaps; i++) caps.push_back(in(2 * n + i));
      std::vector<mx::array> outs = generic_reduce(
          inputs, inits, caps, keep, dims, e.regions[0].get(), in_trace);
      if (outs.size() != e.outs.size())
        throw std::runtime_error("tape: generic reduce result count");
      for (size_t i = 0; i < outs.size(); i++) env[e.outs[i]] = outs[i];
      break;
    }

    case kReduceWindow: {
      // ops/reduction.py _reduce_window: the cumulative peephole, or one
      // windowed reduction whose fold is a monoid, a single compare
      // (select_and_gather_add), or the body itself.
      Cursor c(at);
      if (c.next() == 0) {
        // The scan, in ReduceKind's numbering (a predicate's or / and are
        // its max / min, which keep the dtype where MLX's cumsum would
        // widen it), then the init folded in ONCE when it is not the
        // identity (metal_lowering.cc `LowerReduceWindow`).
        int64_t kind = c.next();
        int ax = static_cast<int>(c.next());
        bool rev = c.flag();
        bool fold = c.flag();
        const mx::array& x = in(0);
        mx::array out = [&]() -> mx::array {
          switch (kind) {
            case 0: return mx::cumsum(x, ax, rev, true);
            case 1: return mx::cumprod(x, ax, rev, true);
            case 2:
            case 4: return mx::cummax(x, ax, rev, true);
            case 3:
            case 5: return mx::cummin(x, ax, rev, true);
            default: throw std::invalid_argument("tape: bad scan kind");
          }
        }();
        if (out.dtype() != x.dtype()) out = mx::astype(out, x.dtype());
        if (fold) {
          const mx::array& init = in(1);
          out = reduce_combine(kind, out,
                               init.dtype() == x.dtype()
                                   ? init
                                   : mx::astype(init, x.dtype()));
        }
        env[e.outs[0]] = out;
        break;
      }
      size_t n = static_cast<size_t>(c.next());
      WindowPlan plan = read_window_plan(c);
      if (plan.empty) {
        for (size_t i = 0; i < n; i++)
          env[e.outs[i]] = mx::broadcast_to(
              mx::astype(in(n + i), in(i).dtype()), plan.out_sizes);
        break;
      }
      // Modes 0-2 read a window's holes (padding, base-dilation gaps) as
      // init values, the StableHLO spec's reading; 3 and 4 are the
      // METALJAX_REDUCE_WINDOW_SKIP_HOLES prototype's monoid and generic
      // arms, which skip them as XLA:CPU does (metal_lowering.cc
      // `kSkipWindowHoles`; never emitted by default).
      const int64_t mode = c.next();
      const int last = static_cast<int>(plan.flat.size()) - 1;
      if (mode == 3) {
        int64_t kind = c.next();
        mx::array w = extract_windows(
            plan, in(0), monoid_identity(kind, in(0).dtype()));
        env[e.outs[0]] = reduce_combine(
            kind, reduce_apply(kind, w, std::vector<int>{last}), in(n));
        break;
      }
      std::vector<mx::array> wins;
      wins.reserve(n);
      for (size_t i = 0; i < n; i++)
        wins.push_back(extract_windows(plan, in(i), in(n + i)));
      if (mode == 0) {
        // Monoid: reduce the flattened window axis, then fold the init.
        int64_t kind = c.next();
        env[e.outs[0]] = reduce_combine(
            kind, reduce_apply(kind, wins[0], std::vector<int>{last}),
            in(n));
      } else if (mode == 1) {
        // select_and_gather_add: the compare picks ONE window element and
        // every output is read at that position.
        bool is_max = c.flag();
        mx::array arg =
            is_max ? mx::argmax(wins[0], last) : mx::argmin(wins[0], last);
        mx::array idx = mx::expand_dims(arg, last);
        for (size_t i = 0; i < n; i++)
          env[e.outs[i]] =
              mx::squeeze(mx::take_along_axis(wins[i], idx, last), last);
      } else {
        size_t bn = static_cast<size_t>(c.next());
        std::vector<int> keep = c.vec();
        std::vector<int> dims = c.vec();
        int64_t ncaps = c.next();
        std::vector<mx::array> inits, caps;
        for (size_t i = 0; i < bn; i++) inits.push_back(in(n + i));
        for (int64_t i = 0; i < ncaps; i++)
          caps.push_back(in(2 * n + static_cast<size_t>(i)));
        // Mode 4: which window positions hold an operand element -- the
        // same extraction run over an all-true array, its holes false.
        std::optional<mx::array> valid;
        if (mode == 4)
          valid = extract_windows(plan, mx::ones(in(0).shape(), mx::bool_),
                                  mx::array(false));
        std::vector<mx::array> outs = generic_reduce(
            wins, inits, caps, keep, dims, e.regions[0].get(), in_trace,
            valid.has_value() ? &*valid : nullptr);
        if (outs.size() != e.outs.size())
          throw std::runtime_error("tape: reduce_window result count");
        for (size_t i = 0; i < outs.size(); i++) env[e.outs[i]] = outs[i];
      }
      break;
    }

    case kSelectAndScatter: {
      // ops/reduction.py `_select_and_scatter`: max/min-pool backward. Each
      // source element is routed to the position its select chose inside the
      // window, and the routed values are combined there.
      //
      // The combine is a scatter over indices that OVERLAP whenever the
      // windows do, so on the GPU its result is order-nondeterministic in
      // the last bits (like jax-CUDA's, and like every scatter-add this
      // engine runs); the tests that cover it compare with a tolerance
      // rather than pinning bytes.
      Cursor c(at);
      const int64_t rank = c.next();
      std::vector<int> wd = c.vec();
      std::vector<int> strides = c.vec();
      std::vector<int> lo = c.vec(), hi = c.vec();
      const bool is_max = c.flag();
      const int64_t comb = c.next();   // 0 add, 1 or, 2 and
      const mx::array& operand = in(0);
      const mx::Dtype dt = operand.dtype();
      bool padded = false;
      for (int64_t i = 0; i < rank; i++)
        padded = padded || lo[static_cast<size_t>(i)] != 0 ||
                 hi[static_cast<size_t>(i)] != 0;

      mx::array x = operand;
      if (padded) {
        // The select's identity: a window position that is pure padding must
        // never win, so the pad is -inf for a maximum and +inf for a minimum
        // (False / True on bool, where or/and are the same two extremes).
        mx::array fill =
            is_bool(dt)
                ? mx::array(!is_max, dt)
                : mx::array(is_max ? -std::numeric_limits<float>::infinity()
                                   : std::numeric_limits<float>::infinity(),
                            dt);
        std::vector<int> ax(static_cast<size_t>(rank));
        for (size_t i = 0; i < ax.size(); i++) ax[i] = static_cast<int>(i);
        x = mx::pad(x, ax, mx::Shape(lo.begin(), lo.end()),
                    mx::Shape(hi.begin(), hi.end()), fill, "constant");
      }
      x = mx::contiguous(x);   // as_strided needs row-contiguous storage
      std::vector<int64_t> elem_strides(static_cast<size_t>(rank));
      int64_t acc = 1;
      for (int64_t i = rank - 1; i >= 0; i--) {
        elem_strides[static_cast<size_t>(i)] = acc;
        acc *= x.shape()[static_cast<size_t>(i)];
      }
      const int64_t total = acc;
      mx::Shape out_sizes;
      mx::Shape view_shape;
      mx::Strides view_strides;
      int64_t wflat = 1;
      for (int64_t i = 0; i < rank; i++) {
        const size_t k = static_cast<size_t>(i);
        out_sizes.push_back(static_cast<mx::ShapeElem>(std::max<int64_t>(
            0, (x.shape()[k] - wd[k]) / strides[k] + 1)));
        wflat *= wd[k];
      }
      view_shape = out_sizes;
      for (int64_t i = 0; i < rank; i++)
        view_shape.push_back(static_cast<mx::ShapeElem>(wd[
            static_cast<size_t>(i)]));
      for (int64_t i = 0; i < rank; i++)
        view_strides.push_back(elem_strides[static_cast<size_t>(i)] *
                               strides[static_cast<size_t>(i)]);
      for (int64_t i = 0; i < rank; i++)
        view_strides.push_back(elem_strides[static_cast<size_t>(i)]);
      mx::Shape flat_shape = out_sizes;
      flat_shape.push_back(static_cast<mx::ShapeElem>(wflat));
      mx::array win = mx::contiguous(mx::reshape(
          mx::as_strided(x, view_shape, view_strides, 0), flat_shape));
      const int last = static_cast<int>(win.ndim()) - 1;
      // First hit wins, which is what XLA's in-order GE/LE select does.
      mx::array arg = is_max ? mx::argmax(win, last) : mx::argmin(win, last);

      // The winner's absolute flat position in the padded array.
      mx::array flat = mx::zeros(out_sizes, mx::int64);
      mx::array rem = mx::astype(arg, mx::int64);
      auto i64 = [](int64_t v) { return mx::array(v, mx::int64); };
      for (int64_t i = rank - 1; i >= 0; i--) {
        const size_t k = static_cast<size_t>(i);
        mx::array off = mx::remainder(rem, i64(wd[k]));
        rem = mx::floor_divide(rem, i64(wd[k]));
        mx::Shape view(static_cast<size_t>(rank), 1);
        view[k] = out_sizes[k];
        mx::array pos = mx::reshape(
            mx::multiply(mx::arange(static_cast<double>(out_sizes[k]),
                                    mx::int64),
                         i64(strides[k])),
            view);
        flat = mx::add(flat, mx::multiply(mx::add(pos, off),
                                          i64(elem_strides[k])));
      }

      mx::array src = mx::reshape(mx::astype(in(1), dt), mx::Shape{-1});
      mx::array idx = mx::reshape(flat, mx::Shape{-1});
      mx::array upd = mx::reshape(src, mx::Shape{src.shape()[0], 1});
      // or == elementwise maximum, and == minimum (jax emits `or` for PRED
      // pooling gradients), so the identity is the combiner's own.
      const mx::Shape flat_total{static_cast<mx::ShapeElem>(total)};
      mx::array base = comb == 2 ? mx::ones(flat_total, dt)
                                 : mx::zeros(flat_total, dt);
      std::vector<mx::array> idxs{idx};
      std::vector<int> sax{0};
      base = comb == 0   ? scatter_add_wide(base, idxs, upd, sax)
             : comb == 1 ? mx::scatter_max(base, idxs, upd, sax)
                         : mx::scatter_min(base, idxs, upd, sax);
      base = mx::reshape(base, x.shape());
      if (padded) {
        mx::Shape start(static_cast<size_t>(rank), 0), stop = x.shape();
        for (int64_t i = 0; i < rank; i++) {
          const size_t k = static_cast<size_t>(i);
          start[k] = lo[k];
          stop[k] = lo[k] + operand.shape()[k];
        }
        base = mx::slice(base, start, stop);
      }
      mx::array init = mx::astype(in(2), dt);
      env[e.outs[0]] =
          comb == 0
              ? mx::add(base, init)
              : (comb == 1 ? (is_bool(dt) ? mx::logical_or(base, init)
                                          : mx::maximum(base, init))
                           : (is_bool(dt) ? mx::logical_and(base, init)
                                          : mx::minimum(base, init)));
      break;
    }

    default:
      return false;
  }
  return true;
}

// ops/reduction.py `_generic_reduce`: any associative body, any number of
// operands. The reduced dims move to one trailing axis and the body runs
// on the two halves of it until one element is left, carrying an odd
// level's last element up unchanged; the init is folded in ONCE, at the
// end, as the left (accumulator) argument.  XLA leaves the order
// unspecified; the tree keeps the elements in order, so for an associative
// body it is a re-bracketing of XLA's left-to-right fold from the init.
// XLA:CPU folds the init once, first, over up to 32 elements -- past that
// its TreeReductionRewriter may tile the reduce by 32, as measured for
// every int32 extent and f32 up to 1000, and then folds a non-identity init
// in once per tile and once more; not reproduced, tests/test_reduction.py
// test_xla_cpu_graph_rewrites_not_reproduced.
// The body is a sub-Program whose arguments are the 2n operands and whose
// trailing arguments are the values it captures from the enclosing block.
// A body need not combine its arguments elementwise: one that returns its
// accumulator (`lambda a, b: a`, the init at the final fold) or a captured
// or constant value comes back rank-0, and `run_body` broadcasts every
// level's results and the final ones to the shape they stand for (a no-op
// for the usual body; such a reduce used to fail with "result 0 came back
// as []").
//
// `valid` (the METALJAX_REDUCE_WINDOW_SKIP_HOLES prototype, off by default)
// says which elements exist at all, shaped like the inputs: a pair folds
// only where both halves exist and otherwise passes the existing one on,
// and an output none of whose elements exists is the init.  That is two
// selects per operand and two logical ops per element per level -- the
// measured cost of matching XLA:CPU's hole-skipping reduce_window.
std::vector<mx::array> Program::generic_reduce(
    const std::vector<mx::array>& inputs, const std::vector<mx::array>& inits,
    const std::vector<mx::array>& caps, const std::vector<int>& keep,
    const std::vector<int>& dims, Program* body, bool in_trace,
    const mx::array* valid) const {
  const size_t n = inputs.size();
  int64_t r = 1;
  for (int d : dims) r *= inputs[0].shape()[d];
  std::vector<int> perm = keep;
  perm.insert(perm.end(), dims.begin(), dims.end());
  mx::Shape kept;
  for (int i : keep) kept.push_back(inputs[0].shape()[i]);
  mx::Shape flat = kept;
  flat.push_back(static_cast<mx::ShapeElem>(r));
  std::vector<mx::array> xs;
  xs.reserve(n);
  for (const mx::array& x : inputs)
    xs.push_back(mx::reshape(mx::transpose(x, perm), flat));
  if (r == 0) {
    std::vector<mx::array> outs;
    outs.reserve(n);
    for (const mx::array& init : inits)
      outs.push_back(mx::broadcast_to(init, kept));
    return outs;
  }
  std::optional<mx::array> ok;
  if (valid != nullptr) ok = mx::reshape(mx::transpose(*valid, perm), flat);
  // The body is scalar code run on whole arrays, so an output that does not
  // depend on the array arguments -- `max(a, a)` folding in the rank-0 init,
  // a body returning a constant -- comes back at the shape of what it does
  // read.  Every element's answer is that same value: broadcast it.
  auto run_body = [&](std::vector<mx::array> args, const mx::Shape& shape) {
    args.insert(args.end(), caps.begin(), caps.end());
    std::vector<mx::array> out = body->call(args, in_trace);
    if (out.size() != n)
      throw std::runtime_error("tape: reduce body result count mismatch");
    for (mx::array& o : out)
      if (o.shape() != shape) o = mx::broadcast_to(o, shape);
    return out;
  };
  // x[..., off::2]
  auto half = [](const mx::array& x, int off) {
    mx::Shape start(x.ndim(), 0), stop = x.shape(), strides(x.ndim(), 1);
    start.back() = off;
    strides.back() = 2;
    return mx::slice(x, start, stop, strides);
  };
  // x[..., lo:hi]
  auto span = [](const mx::array& x, int64_t lo, int64_t hi) {
    mx::Shape start(x.ndim(), 0), stop = x.shape();
    start.back() = static_cast<mx::ShapeElem>(lo);
    stop.back() = static_cast<mx::ShapeElem>(hi);
    return mx::slice(x, start, stop);
  };
  while (r > 1) {
    // An odd level's last element has no partner: it is CARRIED up a level
    // unchanged (and pairs at a later one), never padded with the init.
    // Through 0.11.9 it was padded, which folds the init in again as an
    // ELEMENT, on the right, once per odd level -- harmless only for a
    // two-sided identity: lax.reduce([1, 2, 3], 5, a custom add) gave 16
    // where XLA gives 11, the variadic (primal, tangent) reduce jax's JVP of
    // a reduce_window runs disagreed with the plain window's monoid arm the
    // same way, `max(b, b)` with init -inf returned the init where XLA
    // returns the last element, and a GE select-gather body with a NaN init
    // (jax's max-pool JVP on an infinity-free f8 grid, if it reaches this
    // fold) returned the init's tangent for every odd window, since
    // `GE(k, NaN)` is false.  Carrying keeps the elements in order and lets
    // the init enter exactly once, as the accumulator on the left (below)
    // -- where XLA folds it.  Static, and a little cheaper than the padding.
    std::vector<mx::array> tail;
    std::optional<mx::array> tail_ok;
    if (r % 2) {
      tail.reserve(n);
      for (size_t j = 0; j < n; j++) {
        tail.push_back(span(xs[j], r - 1, r));
        xs[j] = span(xs[j], 0, r - 1);
      }
      if (ok) {
        tail_ok = span(*ok, r - 1, r);
        ok = span(*ok, 0, r - 1);
      }
      r -= 1;
    }
    std::vector<mx::array> args;
    args.reserve(2 * n);
    for (size_t j = 0; j < n; j++) args.push_back(half(xs[j], 0));
    for (size_t j = 0; j < n; j++) args.push_back(half(xs[j], 1));
    const mx::Shape shape = args[0].shape();
    // The halves again, for the validity mask only (the prototype).
    const std::vector<mx::array> halves =
        ok ? args : std::vector<mx::array>{};
    xs = run_body(std::move(args), shape);
    if (ok) {
      const mx::array va = half(*ok, 0), vb = half(*ok, 1);
      const mx::array both = mx::logical_and(va, vb);
      for (size_t j = 0; j < n; j++)
        xs[j] = mx::where(
            both, xs[j],
            mx::astype(mx::where(va, halves[j], halves[n + j]),
                       xs[j].dtype()));
      ok = mx::logical_or(va, vb);
    }
    r /= 2;
    if (!tail.empty()) {
      for (size_t j = 0; j < n; j++)
        xs[j] = mx::concatenate(
            {xs[j], mx::astype(tail[j], xs[j].dtype())}, -1);
      if (ok) ok = mx::concatenate({*ok, *tail_ok}, -1);
      r += 1;
    }
  }
  for (size_t j = 0; j < n; j++) xs[j] = mx::squeeze(xs[j], -1);
  std::vector<mx::array> args(inits.begin(), inits.end());
  args.insert(args.end(), xs.begin(), xs.end());
  std::vector<mx::array> outs = run_body(std::move(args), kept);
  if (ok) {
    const mx::array any = mx::squeeze(*ok, -1);
    for (size_t j = 0; j < n; j++)
      outs[j] = mx::where(
          any, outs[j],
          mx::broadcast_to(mx::astype(inits[j], outs[j].dtype()),
                           outs[j].shape()));
  }
  return outs;
}

}  // namespace metaljax
