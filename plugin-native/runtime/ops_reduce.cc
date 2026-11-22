// metaljax native engine — reductions (ported from Stage 1's
// src/metaljax/ops/reduction.py, deleted 0.11.6, ef5774d).
//
// Four shapes of the same op. A monoid reduce goes straight to MLX; the
// (values, indices) pair jax lowers argmax/argmin to is MLX's arg
// reduction, whose NaN rule (the first NaN wins) is XLA's since v0.32.3; a
// body neither table recognizes runs pairwise over whole arrays through
// `generic_reduce`; and reduce_window is the cumulative peephole or one
// strided view of every window fed to any of the three.

#include "program.h"

#include <cstdlib>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace metaljax {

namespace {

// The window SELECT of select_and_gather_add / select_and_scatter over a
// MATERIALIZED window (the arms that run when a select does not fold: a
// window dimension past METALJAX_WINDOW_FOLD_MAX, or every fold turned off):
// MLX's argmax / argmin over the window copy.  On ordered data that is the
// folds' winner, the first maximum (minimum): XLA's loop keeps the selection
// wherever GE (LE) holds, and -0 / +0 compare equal, so the first of tied
// elements wins on both.
//
// A NaN NEVER WINS: `select_keys` copies a float window with every NaN
// replaced by the select's losing extreme (-inf for a maximum, +inf for a
// minimum).  That is the rule the v0.32.0 build's arg reductions had (they
// skipped NaN), kept on an MLX whose arg reductions pick the first NaN
// (#4291, v0.32.3): the selection is that build's, bit for bit.  A window
// holding nothing above the losing extreme (only NaN and -inf for a
// maximum) selects its FIRST element, whatever it holds.  XLA's loop
// differs on windows holding a NaN (a NaN takes the selection, the element
// after it takes it back): NaN-in-window exactness of the pooling selects is
// deferred past 0.12.0, as it is for the separable folds (tests/
// test_pooling.py's strict xfails).  A closed form of XLA's loop ran here
// for one port round (2026-11-21) and was withdrawn for its cost
// (notes/pooling-size-cap-2026-11.md, last section).
//
// `view` is the unmaterialized [out..., window...] strided view, and the
// NaN replacement IS the copy.  In a compiled trace MLX's elementwise
// fusion should merge the isnan and the select into one pass over the
// window (expected, not checked); op by op an isnan mask is written first.  These arms measured 1.025-1.19x of the
// v0.32.0 build's, one forced-off cell 1.42x in a slow mode (the pooling
// note); the strided select kernel in place of MLX's copy kernel is the
// suspected cost, not confirmed.
// Returns the copy, reshaped to `flat`.
mx::array select_keys(const mx::array& view, const mx::Shape& flat,
                      bool is_max) {
  if (!is_float(view.dtype()))
    return mx::contiguous(mx::reshape(view, flat));
  const mx::array lose(is_max ? -std::numeric_limits<float>::infinity()
                              : std::numeric_limits<float>::infinity(),
                       view.dtype());
  return mx::contiguous(
      mx::reshape(mx::where(mx::isnan(view), lose, view), flat));
}

// The winner's window index (uint32) in `select_keys`' copy.
mx::array select_arg(const mx::array& keys, int axis, bool is_max) {
  return is_max ? mx::argmax(keys, axis) : mx::argmin(keys, axis);
}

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
//
// That materialization is [out..., window] elements.  A monoid window and
// select_and_gather_add's select do not materialize at all where the
// lowering chose the FOLD (mode 5, `window_fold`; mode 1 with a fold,
// `select_gather_fold`), and past the one-piece cap the rest runs in SLABS
// along one output dimension (metal_lowering.cc `DecideWindow`,
// `PlanSlabs`), each slab a view of the same padded operand at an offset,
// evaluated before the next is built (`over_slabs`).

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
  std::vector<int> wd, st, wdl;   // window dims, strides, window dilations
  int slab_dim = -1;              // -1: one piece
  int64_t slab_rows = 0;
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
  p.wd = c.vec();
  p.st = c.vec();
  p.wdl = c.vec();
  p.slab_dim = static_cast<int>(c.next());
  p.slab_rows = c.next();
  return p;
}

// The operand as the windows see it: base-dilated (holes of the init), then
// padded with the init -- a NEGATIVE width cropping that side first, which
// mx::pad cannot do.  Not made contiguous: the fold slices it as it is.
mx::array prepare_windows(const WindowPlan& p, mx::array x,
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
    std::vector<int> lo = p.lo, hi = p.hi;
    bool crop = false;
    for (size_t i = 0; i < lo.size(); i++)
      crop = crop || lo[i] < 0 || hi[i] < 0;
    if (crop) {
      mx::Shape start(lo.size(), 0), stop = x.shape();
      bool grow = false;
      // A crop past the whole axis into the far side's positive pad (size
      // 10, pad (-12, +5)) leaves that pad longer than the plan's extent
      // (5 vs 3): harmless, every element along that axis is the init.
      for (size_t i = 0; i < lo.size(); i++) {
        start[i] = std::max(0, -lo[i]);
        stop[i] = std::max(start[i], stop[i] - std::max(0, -hi[i]));
        lo[i] = std::max(0, lo[i]);
        hi[i] = std::max(0, hi[i]);
        grow = grow || lo[i] > 0 || hi[i] > 0;
      }
      x = mx::slice(x, start, stop);
      if (!grow) return x;
    }
    std::vector<int> ax(lo.size());
    for (size_t i = 0; i < ax.size(); i++) ax[i] = static_cast<int>(i);
    x = mx::pad(x, ax, mx::Shape(lo.begin(), lo.end()),
                mx::Shape(hi.begin(), hi.end()), mx::astype(init, x.dtype()),
                "constant");
  }
  return x;
}

// The windows of output indices [r0, r1) along the slab dimension (all of
// them when the plan has none), materialized: a view of the contiguous
// prepared operand at the slab's offset, so every slab shares the plan's
// strides.
// `window_strided` is the view before the copy, with the copy's shape in
// `flat` (the select's keys are copied by `select_keys`).
mx::array window_strided(const WindowPlan& p, const mx::array& xc, int64_t r0,
                         int64_t r1, mx::Shape* flat) {
  *flat = p.flat;
  if (p.slab_dim < 0)
    return mx::as_strided(xc, p.view_shape, p.view_strides, 0);
  const size_t d = static_cast<size_t>(p.slab_dim);
  mx::Shape shape = p.view_shape;
  shape[d] = (*flat)[d] = static_cast<mx::ShapeElem>(r1 - r0);
  const int64_t off = r0 * p.view_strides[d];
  return mx::as_strided(xc, shape, p.view_strides, static_cast<size_t>(off));
}

mx::array window_view(const WindowPlan& p, const mx::array& xc, int64_t r0,
                      int64_t r1) {
  mx::Shape flat;
  const mx::array v = window_strided(p, xc, r0, r1, &flat);
  return mx::contiguous(mx::reshape(v, flat));
}

// Every window's FIRST position (window offset 0 in every window
// dimension) of a `window_strided` view: an output-sized read, shaped
// `flat` without its window axis.
mx::array window_first(const mx::array& view, const mx::Shape& flat) {
  const size_t nout = flat.size() - 1;
  mx::Shape stop = view.shape();
  for (size_t i = nout; i < stop.size(); i++) stop[i] = 1;
  const mx::array s = mx::slice(view, mx::Shape(stop.size(), 0), stop);
  return mx::reshape(s, mx::Shape(flat.begin(), flat.begin() + nout));
}

// `per_slab(r0, r1)` once per slab, each of its results joined along the
// slab dimension; once, over everything, for a plan without slabs.  The
// slabs are SEQUENTIAL in memory: each one's results are evaluated before
// the next slab is built, so only one slab's window copy is ever alive
// (its buffer goes back to MLX's cache for the next).  A slabbed entry is
// impure at lowering (metal_lowering.cc `WindowIsSlabbed`), so it is never
// traced; were one ever traced the slabs would still be correct, only all
// alive at once.
template <typename F>
std::vector<mx::array> over_slabs(int dim, int64_t rows, int64_t total,
                                  bool in_trace, F&& per_slab) {
  if (dim < 0) return per_slab(0, total);
  std::vector<std::vector<mx::array>> parts;
  for (int64_t r0 = 0; r0 < total; r0 += rows) {
    std::vector<mx::array> part = per_slab(r0, std::min(r0 + rows, total));
    if (!in_trace) mx::eval(part);
    parts.push_back(std::move(part));
  }
  std::vector<mx::array> outs;
  for (size_t j = 0; j < parts[0].size(); j++) {
    std::vector<mx::array> cat;
    cat.reserve(parts.size());
    for (const auto& part : parts) cat.push_back(part[j]);
    outs.push_back(mx::concatenate(cat, dim));
  }
  return outs;
}

// The strided slice of `x` that window offset `off` (per dimension) reads
// for every output at once: x[off*wdil :: stride], out_sizes long.
mx::array offset_slice(const mx::array& x, const std::vector<int>& off,
                       const std::vector<int>& wdl, const std::vector<int>& st,
                       const mx::Shape& out) {
  const size_t r = off.size();
  mx::Shape start(r), stop(r), strides(r);
  for (size_t i = 0; i < r; i++) {
    start[i] = off[i] * wdl[i];
    stop[i] = start[i] + (out[i] - 1) * st[i] + 1;
    strides[i] = st[i];
  }
  return mx::slice(x, start, stop, strides);
}

// `x` cut to [start, start + len) along `axis`.
mx::array axis_slice(const mx::array& x, size_t axis, int64_t start,
                     int64_t len) {
  mx::Shape a(x.ndim(), 0), b = x.shape();
  a[axis] = static_cast<mx::ShapeElem>(start);
  b[axis] = static_cast<mx::ShapeElem>(start + len);
  return mx::slice(x, a, b);
}

// One window dimension of a monoid fold by DOUBLING: S_m[j], the fold of m
// consecutive (dilation-spaced) elements from j, gives S_2m[j] = S_m[j] .
// S_m[j + m*dl]; the result folds in the S_m of every set bit of w, lowest
// first, each shifted past what is already covered.  2 log2(w) combines in
// place of w, at stride 1 along `axis` (the window stride is taken by one
// slice at the end), never more than three arrays of `acc`'s size alive.
mx::array doubling_fold(int64_t kind, const mx::array& acc, size_t axis,
                        int64_t w, int64_t dl, int64_t st, int64_t out) {
  const int64_t len = static_cast<int64_t>(acc.shape()[axis]);
  const int64_t keep = len - (w - 1) * dl;   // the stride-1 window starts
  std::optional<mx::array> r;
  mx::array s = acc;
  int64_t m = 1, covered = 0;
  for (int64_t bits = w;;) {
    if (bits & 1) {
      mx::array piece = axis_slice(s, axis, covered * dl, keep);
      r = r.has_value() ? reduce_combine(kind, *r, piece) : piece;
      covered += m;
    }
    bits >>= 1;
    if (bits == 0) break;
    const int64_t sl = static_cast<int64_t>(s.shape()[axis]) - m * dl;
    s = reduce_combine(kind, axis_slice(s, axis, 0, sl),
                       axis_slice(s, axis, m * dl, sl));
    m *= 2;
  }
  if (st == 1 && keep == out) return *r;
  mx::Shape a(acc.ndim(), 0), b = r->shape(), strides(acc.ndim(), 1);
  b[axis] = static_cast<mx::ShapeElem>((out - 1) * st + 1);
  strides[axis] = static_cast<mx::ShapeElem>(st);
  return mx::slice(*r, a, b, strides);
}

// Mode 5, the fold: a monoid window as a combine over its offsets, never
// materializing [out x window].  `sequential` combines the offsets in
// row-major window order from the first -- bit for bit what the
// materializing arm's MLX row reduce computed (XLA:CPU's own order depends
// on the shape; notes/pooling-size-cap-2026-11.md), except a complex
// product's rounding and WHICH zero a float max / min returns when a window
// holds both -0 and +0 (equal values; tests/test_pooling.py
// `test_eager_one_piece_signed_zeros`); otherwise one
// window dimension at a time (separable: sum(wd) combines, not prod(wd)),
// the dimension that shrinks the most first, a dimension longer than
// `lin_max` by doubling (`doubling_fold`).  The init is folded in once,
// last, as the windowed arm folds it.  Every type folds in its own
// precision, as XLA:CPU's window sum of an f16 / bf16 rounds per step.
mx::array window_fold(const WindowPlan& p, int64_t kind, bool sequential,
                      int64_t lin_max, const mx::array& x,
                      const mx::array& init) {
  mx::array P = prepare_windows(p, x, init);
  const size_t r = p.wd.size();
  mx::array acc = P;
  if (sequential) {
    std::vector<int> off(r, 0);
    std::optional<mx::array> a;
    int64_t wflat = 1;
    for (int w : p.wd) wflat *= w;
    for (int64_t k = 0; k < wflat; k++) {
      mx::array s = offset_slice(P, off, p.wdl, p.st, p.out_sizes);
      a = a.has_value() ? reduce_combine(kind, *a, s) : s;
      for (size_t i = r; i-- > 0;) {   // row-major increment
        if (++off[i] < p.wd[i]) break;
        off[i] = 0;
      }
    }
    acc = *a;
  } else {
    std::vector<size_t> order(r);
    for (size_t i = 0; i < r; i++) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      return static_cast<int64_t>(P.shape()[a]) * p.out_sizes[b] >
             static_cast<int64_t>(P.shape()[b]) * p.out_sizes[a];
    });
    for (size_t i : order) {
      if (p.wd[i] == 1 && p.st[i] == 1 && acc.shape()[i] == p.out_sizes[i])
        continue;
      if (p.wd[i] > lin_max) {
        acc = doubling_fold(kind, acc, i, p.wd[i], p.wdl[i], p.st[i],
                            p.out_sizes[i]);
        continue;
      }
      std::vector<int> off(r, 0), wdl(r, 1), st(r, 1);
      mx::Shape out = acc.shape();
      out[i] = p.out_sizes[i];
      wdl[i] = p.wdl[i];
      st[i] = p.st[i];
      std::optional<mx::array> a;
      for (int k = 0; k < p.wd[i]; k++) {
        off[i] = k;
        mx::array s = offset_slice(acc, off, wdl, st, out);
        a = a.has_value() ? reduce_combine(kind, *a, s) : s;
      }
      acc = *a;
    }
  }
  return reduce_combine(kind, acc, init);
}

// What a window position that is not data (padding, a base-dilation gap)
// holds for a SELECT fold: a key no element ever loses to -- -inf for a
// maximum, +inf for a minimum (every float key, the emulated grids
// included, is stored in a type that has them; bool's two extremes), and
// for an integer key the init, which `MatchSelectGather` proved the order
// identity.  So a hole never wins against data, which is XLA:CPU's reading
// (it skips holes) for every window but one whose data ends in a NaN.
mx::array select_loser(bool is_max, mx::Dtype dt, const mx::array& init) {
  if (is_bool(dt)) return mx::array(!is_max, dt);
  if (mx::issubdtype(dt, mx::floating))
    return mx::array(is_max ? -std::numeric_limits<float>::infinity()
                            : std::numeric_limits<float>::infinity(),
                     dt);
  return mx::astype(init, dt);
}

// select_and_gather_add as XLA folds jax's reducer: the accumulator pair
// starts at the inits, and a candidate replaces it wherever
// `compare(GE|LE, acc_key, key)` does NOT hold -- so the first of equal
// maxima wins, and a NaN key gives way to the next element.  `sequential`:
// every offset in row-major window order (exact).  Otherwise one window
// dimension at a time, the LAST first, from each row's first element, the
// inits folded last (they come first in XLA's order, and win only where
// GE / LE holds against the window's winner): the same winner on ordered
// data, the first maximum in row-major order.  O(operand + result), never
// [out x window].
std::pair<mx::array, mx::array> select_gather_fold(
    const WindowPlan& p, bool is_max, bool sequential, const mx::array& key,
    const mx::array& val, const mx::array& kinit, const mx::array& vinit) {
  const mx::array k0 = mx::astype(kinit, key.dtype());
  const mx::array v0 = mx::astype(vinit, val.dtype());
  const mx::array K = prepare_windows(p, key, select_loser(is_max, key.dtype(),
                                                           k0));
  const mx::array V = prepare_windows(p, val, v0);
  const size_t r = p.wd.size();
  auto holds = [&](const mx::array& a, const mx::array& b) {
    return is_max ? mx::greater_equal(a, b) : mx::less_equal(a, b);
  };
  if (sequential) {
    mx::array bk = k0, bv = v0;
    std::vector<int> off(r, 0);
    int64_t wflat = 1;
    for (int w : p.wd) wflat *= w;
    for (int64_t k = 0; k < wflat; k++) {
      mx::array ck = offset_slice(K, off, p.wdl, p.st, p.out_sizes);
      mx::array cv = offset_slice(V, off, p.wdl, p.st, p.out_sizes);
      mx::array keep = holds(bk, ck);
      bk = mx::where(keep, bk, ck);
      bv = mx::where(keep, bv, cv);
      for (size_t i = r; i-- > 0;) {   // row-major increment
        if (++off[i] < p.wd[i]) break;
        off[i] = 0;
      }
    }
    return {mx::broadcast_to(bk, p.out_sizes), mx::broadcast_to(bv, p.out_sizes)};
  }
  mx::array bk = K, bv = V;
  for (size_t i = r; i-- > 0;) {
    if (p.wd[i] == 1 && p.st[i] == 1 && bk.shape()[i] == p.out_sizes[i])
      continue;
    std::vector<int> off(r, 0), wdl(r, 1), st(r, 1);
    mx::Shape out = bk.shape();
    out[i] = p.out_sizes[i];
    wdl[i] = p.wdl[i];
    st[i] = p.st[i];
    std::optional<mx::array> nk, nv;
    for (int k = 0; k < p.wd[i]; k++) {
      off[i] = k;
      mx::array ck = offset_slice(bk, off, wdl, st, out);
      mx::array cv = offset_slice(bv, off, wdl, st, out);
      if (!nk.has_value()) {
        nk = ck;
        nv = cv;
      } else {
        mx::array keep = holds(*nk, ck);
        nk = mx::where(keep, *nk, ck);
        nv = mx::where(keep, *nv, cv);
      }
    }
    bk = *nk;
    bv = *nv;
  }
  mx::array init_wins = holds(k0, bk);
  return {mx::where(init_wins, k0, bk), mx::where(init_wins, v0, bv)};
}

// The transient bytes one window entry builds, admitted to the memory
// governor before an EAGER evaluation (a traced one has no arrays yet) when
// it is large enough to matter: an over-the-line request surfaces as a clean
// RESOURCE_EXHAUSTED instead of an allocation the machine cannot back.
void admit_window_transient(bool in_trace, int64_t bytes) {
  if (!in_trace && bytes >= (int64_t{64} << 20))
    governor_admit(bytes, MemWhere::kExecute);
}

int64_t nbytes_of(const mx::Shape& shape, mx::Dtype dt) {
  int64_t n = static_cast<int64_t>(dt.size());
  for (auto s : shape) n *= s;
  return n;
}

// The shape `prepare_windows` gives `shape`, from the plan alone (no arrays
// built): each base-dilated axis cut to its kept extent, then each side
// cropped (negative) or padded (positive).
mx::Shape prepared_shape(const WindowPlan& p, mx::Shape s) {
  for (const WindowPlan::Dil& d : p.dils)
    s[static_cast<size_t>(d.axis)] = d.end;
  if (p.padded)
    for (size_t i = 0; i < s.size() && i < p.lo.size(); i++) {
      const int64_t start = std::max(0, -p.lo[i]);
      const int64_t stop =
          std::max<int64_t>(start, s[i] - std::max(0, -p.hi[i]));
      s[i] = static_cast<mx::ShapeElem>(stop - start + std::max(0, p.lo[i]) +
                                        std::max(0, p.hi[i]));
    }
  return s;
}

// An EAGER sequential monoid fold dispatches one slice and one combine per
// window offset (18 kernels for 3x3); the materializing arm's ~4 are cheaper
// op by op while the window copy is small.  The sequential fold computes the
// same VALUES as that arm's MLX row reduce, bit for bit apart from the sign
// of a zero a float max / min picks among -0 and +0
// (notes/pooling-size-cap-2026-11.md), so op by op a window copy up to this
// many bytes is materialized in one piece; a compiled graph always folds
// (MLX fuses the combines there).  The cost walk charges the fold either
// way (conservative).
int64_t eager_one_piece_bytes() {
  static const int64_t v = [] {
    const char* e = std::getenv("METALJAX_WINDOW_EAGER_ONE_PIECE_BYTES");
    return e != nullptr && *e != 0 ? std::atoll(e) : int64_t{8} << 20;
  }();
  return v;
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
      // MLX's first-occurrence answer.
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
      // XLA/numpy: a NaN wins argmax AND argmin, and the FIRST one's index
      // is the answer -- MLX's own since #4291 (v0.32.3; arg_reduce.metal
      // lets a NaN replace a number and the lower index win between NaNs).
      // Through v0.32.2 MLX skipped NaNs and a first-NaN override ran here
      // (an isnan, an any and a second argmax over x); on v0.32.4 it was
      // bit-identical to the plain call (notes/mlx-vendoring-plan.md
      // section 7).  The VALUE (MLX's max / min) is never read:
      // `MatchArgMinMax` takes the reduction only when nothing reads it.
      mx::array val = is_max ? mx::max(x, d) : mx::min(x, d);
      mx::array arg = is_max ? mx::argmax(x, d) : mx::argmin(x, d);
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
      // Modes 0-2 and 5 read a window's holes (padding, base-dilation gaps)
      // as init values, the StableHLO spec's reading; 3 and 4 are the
      // METALJAX_REDUCE_WINDOW_SKIP_HOLES prototype's monoid and generic
      // arms, which skip them as XLA:CPU does (metal_lowering.cc
      // `kSkipWindowHoles`; never emitted by default).
      const int64_t mode = c.next();
      const int last = static_cast<int>(plan.flat.size()) - 1;
      const int64_t total =
          plan.slab_dim < 0
              ? 0
              : plan.out_sizes[static_cast<size_t>(plan.slab_dim)];
      // The transient, for the memory governor (`admit_window_transient`):
      // every operand as the windows see it (dilated, padded), the results,
      // and -- for the materializing modes -- the window copy of ONE slab
      // (the slabs are evaluated one after the other, `over_slabs`) or of
      // the whole view.
      int64_t prep_bytes = 0, out_bytes = 0, win_bytes = 0;
      for (size_t i = 0; i < n; i++) {
        prep_bytes += nbytes_of(prepared_shape(plan, in(i).shape()),
                                in(i).dtype());
        out_bytes += nbytes_of(plan.out_sizes, in(i).dtype());
        win_bytes += nbytes_of(plan.flat, in(i).dtype());
      }
      if (plan.slab_dim >= 0)
        win_bytes = win_bytes / std::max<int64_t>(1, total) * plan.slab_rows;
      if (mode == 5) {
        // The fold (metal_lowering.cc `DecideWindow`): the accumulators,
        // and a doubling fold's two partials.
        const int64_t kind = c.next();
        const bool sequential = c.next() == 1;
        const int64_t lin_max = c.next();
        // (Not a complex product: MLX's prod rounds it differently from the
        // sequential multiply -- tests/test_pooling.py
        // `test_eager_one_piece_is_the_fold_bitwise`.  Float max / min stay:
        // the two differ only in which of -0 / +0 they return, an equal
        // value -- `test_eager_one_piece_signed_zeros`.)
        if (!in_trace && sequential && plan.slab_dim < 0 &&
            win_bytes <= eager_one_piece_bytes() &&
            !(kind == 1 && mx::issubdtype(in(0).dtype(), mx::complexfloating))) {
          // Op by op and small: mode 0's materializing arm, one piece
          // (`eager_one_piece_bytes`).
          const mx::array xc =
              mx::contiguous(prepare_windows(plan, in(0), in(n)));
          env[e.outs[0]] = reduce_combine(
              kind,
              reduce_apply(kind, window_view(plan, xc, 0, 0),
                           std::vector<int>{last}),
              in(n));
          break;
        }
        admit_window_transient(in_trace, 3 * prep_bytes + 3 * out_bytes);
        env[e.outs[0]] =
            window_fold(plan, kind, sequential, lin_max, in(0), in(n));
        break;
      }
      // select_and_gather_add (mode 1): the compare picks ONE window element
      // and every output is read at that position.
      bool sg_is_max = false;
      if (mode == 1) {
        sg_is_max = c.flag();
        const int64_t fold = c.next();
        const bool is_max = sg_is_max;
        if (fold != 0) {
          // XLA's select loop over the offsets (metal_lowering.cc
          // `DecideWindow`): the keys' and values' prepared copies, the
          // accumulators and a mask.
          admit_window_transient(in_trace, 2 * prep_bytes + 3 * out_bytes);
          std::pair<mx::array, mx::array> kv = select_gather_fold(
              plan, is_max, fold == 1, in(0), in(1), in(2), in(3));
          env[e.outs[0]] = kv.first;
          env[e.outs[1]] = kv.second;
          break;
        }
      }
      // A generic body run op by op holds ~8 window-copy-sized temporaries
      // at once (logaddexp measured: 8.0x the slab past the prepared
      // operand and the results, notes/pooling-size-cap-2026-11.md); the
      // monoid reduce and the argmax read the copy once.
      admit_window_transient(
          in_trace, prep_bytes + (mode == 2 || mode == 4 ? 8 : 2) * win_bytes +
                        2 * out_bytes);
      if (mode == 3) {
        int64_t kind = c.next();
        const mx::array xc = mx::contiguous(prepare_windows(
            plan, in(0), monoid_identity(kind, in(0).dtype())));
        env[e.outs[0]] = over_slabs(
            plan.slab_dim, plan.slab_rows, total, in_trace,
            [&](int64_t r0, int64_t r1) {
              return std::vector<mx::array>{reduce_combine(
                  kind,
                  reduce_apply(kind, window_view(plan, xc, r0, r1),
                               std::vector<int>{last}),
                  in(n))};
            })[0];
        break;
      }
      std::vector<mx::array> prepped;
      prepped.reserve(n);
      // as_strided needs row-contiguous storage
      for (size_t i = 0; i < n; i++) {
        // select_and_gather_add's keys: a hole holds the key no element
        // loses to, as in the fold (`select_loser`), not the init.
        const mx::array fill =
            mode == 1 && i == 0
                ? select_loser(sg_is_max, in(0).dtype(),
                               mx::astype(in(n), in(0).dtype()))
                : in(n + i);
        prepped.push_back(mx::contiguous(prepare_windows(plan, in(i), fill)));
      }
      if (mode == 0) {
        // Monoid: reduce the flattened window axis, then fold the init.
        int64_t kind = c.next();
        env[e.outs[0]] = over_slabs(
            plan.slab_dim, plan.slab_rows, total, in_trace,
            [&](int64_t r0, int64_t r1) {
              return std::vector<mx::array>{reduce_combine(
                  kind,
                  reduce_apply(kind, window_view(plan, prepped[0], r0, r1),
                               std::vector<int>{last}),
                  in(n))};
            })[0];
      } else if (mode == 1) {
        // The select over the materialized windows (fold 0: a select with a
        // window dimension past the fold's cap, or every fold turned off),
        // in `select_gather_fold`'s order: the window's winner first (the
        // first maximum, `select_arg`; holes hold `select_loser`), then the
        // inits, which come first in XLA's loop and so keep the selection
        // wherever GE / LE holds against the winner's key -- e.g. an all
        // -inf window of a max pool returns the inits' pair, as on XLA:CPU.
        //
        // The pick is made on the NaN-mapped copy (`select_keys`: a NaN
        // never wins), but the inits compete against the winner's RAW key,
        // and the key output is that raw key, as on the v0.32.0 build.  The
        // two differ only where the mapped winner is the losing extreme:
        // the window holds nothing above it (NaN, -inf and holes only, for
        // a maximum), every mapped key ties, and MLX's argmax (argmin)
        // returns the first of tied keys -- position 0, whose raw key
        // `window_first` reads.  So a window whose pick is a NaN keeps it
        // (GE / LE against a NaN is false, as in XLA's loop): the v0.32.0
        // build's pair, and XLA:CPU's where that NaN is the window's only
        // data element.  A pick that is a hole gives way to the inits, as
        // on the v0.32.0 build (whose holes held the inits), and so does a
        // real -inf -- also when NaNs follow it in the window, where the
        // v0.32.0 build returned that -inf's pair and XLA's loop a later
        // element's: under a constant tangent both of those return the
        // tangent and this arm the inits' 0.  Telling that window from an
        // all -inf one takes a pass over the window; it is part of the
        // deferred NaN-in-window exactness.
        const bool is_max = sg_is_max;
        std::vector<mx::array> outs = over_slabs(
            plan.slab_dim, plan.slab_rows, total, in_trace,
            [&](int64_t r0, int64_t r1) {
              std::vector<mx::array> wins;
              mx::Shape flat;
              const mx::array kview =
                  window_strided(plan, prepped[0], r0, r1, &flat);
              wins.push_back(select_keys(kview, flat, is_max));
              for (size_t i = 1; i < n; i++)
                wins.push_back(window_view(plan, prepped[i], r0, r1));
              mx::array arg = select_arg(wins[0], last, is_max);
              mx::array idx = mx::expand_dims(arg, last);
              std::vector<mx::array> got;
              for (size_t i = 0; i < n; i++)
                got.push_back(mx::squeeze(
                    mx::take_along_axis(wins[i], idx, last), last));
              if (is_float(got[0].dtype())) {
                const mx::array lose(
                    is_max ? -std::numeric_limits<float>::infinity()
                           : std::numeric_limits<float>::infinity(),
                    got[0].dtype());
                got[0] = mx::where(
                    mx::logical_and(mx::equal(got[0], lose),
                                    mx::equal(arg, mx::array(0, arg.dtype()))),
                    window_first(kview, flat), got[0]);
              }
              const mx::array k0 = mx::astype(in(n), got[0].dtype());
              const mx::array init_wins = is_max
                                              ? mx::greater_equal(k0, got[0])
                                              : mx::less_equal(k0, got[0]);
              for (size_t i = 0; i < n; i++)
                got[i] = mx::where(init_wins,
                                   mx::astype(in(n + i), got[i].dtype()),
                                   got[i]);
              return got;
            });
        for (size_t i = 0; i < n; i++) env[e.outs[i]] = outs[i];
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
          valid = mx::contiguous(prepare_windows(
              plan, mx::ones(in(0).shape(), mx::bool_), mx::array(false)));
        std::vector<mx::array> outs = over_slabs(
            plan.slab_dim, plan.slab_rows, total, in_trace,
            [&](int64_t r0, int64_t r1) {
              std::vector<mx::array> wins;
              for (size_t i = 0; i < n; i++)
                wins.push_back(window_view(plan, prepped[i], r0, r1));
              std::optional<mx::array> v;
              if (valid.has_value()) v = window_view(plan, *valid, r0, r1);
              return generic_reduce(wins, inits, caps, keep, dims,
                                    e.regions[0].get(), in_trace,
                                    v.has_value() ? &*v : nullptr);
            });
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
      // The window strategy (metal_lowering.cc `LowerSelectAndScatter`):
      // fold the select over the offsets, or materialize for an argmax,
      // in slabs along `slab_dim` when that is set.
      const int64_t fold = c.next();
      const int slab_dim = static_cast<int>(c.next());
      const int64_t slab_rows = c.next();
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
      // as_strided needs row-contiguous storage (the folds slice x as is)
      if (fold == 0) x = mx::contiguous(x);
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
      // Which window element each output's select chose, as a row-major
      // window index.
      std::optional<mx::array> arg_opt;
      bool empty_out = false;
      for (auto o : out_sizes) empty_out = empty_out || o == 0;
      if (fold == 2 && !empty_out) {
        // One window dimension at a time, the LAST first, each folded as
        // XLA's loop folds the whole window (GE / LE keeps the selection),
        // carrying the row-major window index of each partial winner: the
        // last dimension's pass picks the first maximum of every row, each
        // earlier one the first row whose maximum is the maximum -- the
        // first maximum in row-major order, the sequential fold's winner on
        // ordered data (a NaN may select differently: the sequential arm is
        // exact there, and this one runs only past its window cap).
        mx::array best = x;
        mx::array which = mx::array(0, mx::int32);
        int64_t mult = 1;
        for (int64_t i = rank; i-- > 0;) {
          const size_t q = static_cast<size_t>(i);
          std::vector<int> off(static_cast<size_t>(rank), 0);
          std::vector<int> ones(static_cast<size_t>(rank), 1);
          std::vector<int> st1(static_cast<size_t>(rank), 1);
          st1[q] = strides[q];
          mx::Shape out = best.shape();
          out[q] = out_sizes[q];
          which = mx::broadcast_to(which, best.shape());
          std::optional<mx::array> b, w;
          for (int k = 0; k < wd[q]; k++) {
            off[q] = k;
            mx::array cv = offset_slice(best, off, ones, st1, out);
            mx::array cw = offset_slice(which, off, ones, st1, out);
            if (k > 0)
              cw = mx::add(cw, mx::array(static_cast<int>(k * mult),
                                         mx::int32));
            if (!b.has_value()) {
              b = cv;
              w = cw;
            } else {
              mx::array keep = is_max ? mx::greater_equal(*b, cv)
                                      : mx::less_equal(*b, cv);
              b = mx::where(keep, *b, cv);
              w = mx::where(keep, *w, cw);
            }
          }
          best = *b;
          which = *w;
          mult *= wd[q];
        }
        arg_opt = which;
        admit_window_transient(in_trace, 4 * x.nbytes());
      } else if (fold == 1 && !empty_out) {
        // XLA's own loop: the first element is selected, and a candidate
        // replaces the selection wherever `select(selected, candidate)`
        // (GE for a max, LE for a min) does NOT hold -- so the first of
        // equal maxima wins, and a NaN gives way to the next element, as
        // on XLA:CPU.  O(result) transient, no [out x window] view.
        std::vector<int> off(static_cast<size_t>(rank), 0);
        std::vector<int> ones(static_cast<size_t>(rank), 1);
        std::optional<mx::array> best;
        mx::array which = mx::array(0, mx::int32);
        for (int64_t k = 0; k < wflat; k++) {
          mx::array cand = offset_slice(x, off, ones, strides, out_sizes);
          if (!best.has_value()) {
            best = cand;
          } else {
            mx::array keep = is_max ? mx::greater_equal(*best, cand)
                                    : mx::less_equal(*best, cand);
            best = mx::where(keep, *best, cand);
            which = mx::where(keep, which,
                              mx::array(static_cast<int>(k), mx::int32));
          }
          for (int64_t i = rank; i-- > 0;) {   // row-major increment
            const size_t q = static_cast<size_t>(i);
            if (++off[q] < wd[q]) break;
            off[q] = 0;
          }
        }
        arg_opt = mx::broadcast_to(which, out_sizes);
        admit_window_transient(in_trace, 4 * nbytes_of(out_sizes, dt) +
                                             3 * x.nbytes());
      } else {
        const int64_t per_win = nbytes_of(flat_shape, dt);
        const int64_t total =
            slab_dim < 0 ? 0 : out_sizes[static_cast<size_t>(slab_dim)];
        admit_window_transient(
            in_trace,
            (slab_dim < 0 ? per_win
                          : per_win / std::max<int64_t>(1, total) * slab_rows) +
                3 * x.nbytes());
        arg_opt = over_slabs(
            slab_dim, slab_rows, total, in_trace,
            [&](int64_t r0, int64_t r1) {
              mx::Shape vs = view_shape, fs = flat_shape;
              int64_t off = 0;
              if (slab_dim >= 0) {
                const size_t d = static_cast<size_t>(slab_dim);
                vs[d] = fs[d] = static_cast<mx::ShapeElem>(r1 - r0);
                off = r0 * view_strides[d];
              }
              mx::array win = select_keys(
                  mx::as_strided(x, vs, view_strides,
                                 static_cast<size_t>(off)),
                  fs, is_max);
              const int last = static_cast<int>(win.ndim()) - 1;
              // The first maximum, a NaN never winning (`select_arg`).
              return std::vector<mx::array>{select_arg(win, last, is_max)};
            })[0];
      }
      mx::array arg = *arg_opt;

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
