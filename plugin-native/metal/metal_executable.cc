/* metaljax: fully-native PJRT plugin for Apple-silicon GPUs (Stage 2).

Licensed under the Apache License, Version 2.0.
==============================================================================*/

#include "metal/metal_executable.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <dlfcn.h>
#include <mach-o/loader.h>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/match.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/strip.h"
#include "absl/types/span.h"
#include "metal/metal_attempt.h"
#include "metal/metal_buffer.h"
#include "metal/metal_names.h"
#include "metal/metal_recognize.h"
#include "metal/metal_serialize.h"
#include "metal/metal_stream.h"
#include "stablehlo/dialect/Version.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/tsl/lib/strings/proto_serialization.h"
#include "mhlo/transforms/passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributeInterfaces.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "mlx/mlx.h"
#include "program.h"
#include "stablehlo/transforms/Passes.h"
#include "stablehlo/transforms/optimization/Passes.h"
#include "xla/debug_options_flags.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/translate/mhlo_to_hlo/module_attributes_exporter.h"
#include "xla/hlo/translate/stablehlo.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/mlir/utils/error_util.h"
#include "xla/mlir_hlo/stablehlo_ext/transforms/passes.h"
#include "xla/pjrt/mlir_to_hlo.h"
#include "xla/pjrt/pjrt_layout.h"
#include "xla/pjrt/utils.h"
#include "xla/primitive_util.h"
#include "xla/service/call_inliner.h"
#include "xla/service/computation_layout.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_module_config.h"
#include "xla/shape_layout.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/statusor.h"

namespace metaljax {

namespace {

namespace mx = mlx::core;

bool SameShape(const mx::array& a, const ValueSpec& spec) {
  if (a.shape().size() != spec.dims.size()) return false;
  for (size_t i = 0; i < spec.dims.size(); i++)
    if (static_cast<int64_t>(a.shape()[i]) != spec.dims[i]) return false;
  return true;
}

std::string ShapeString(const mx::array& a) {
  std::string s = "[";
  for (size_t i = 0; i < a.shape().size(); i++)
    absl::StrAppend(&s, i ? "," : "", a.shape()[i]);
  return absl::StrCat(s, "]");
}

// METALJAX_DEBUG=1 reports what one execute spent of the runtime's cadences.
// The counters are the executor's own (native/program.h `g_stats`), so this
// is the only window a process with no interpreter in it has on them -- and
// the loop counters are what say the flush discipline a long loop depends on
// really engaged.  Process-wide and unsynchronized, like the counters
// themselves: with two executes in flight the delta below attributes some of
// the other one's work, which is a diagnostic's business and not a run's.
const bool kDebug = [] {
  const char* v = std::getenv("METALJAX_DEBUG");
  return v != nullptr && std::string(v) == "1";
}();

// METALJAX_TIMING=1 (dev-only diagnosis): per-execute phase report on
// stderr -- where one PJRT execute's wall time went, split into argument
// wrap, tape selection, the tape walk (itself split into graph building vs
// blocking at sync points, via the g_stats wait counters), the final eval,
// the contiguity fixups and the result wrap.  The decode-floor probe this
// was built for is notes/row10 phase 2.
const bool kTiming = [] {
  const char* v = std::getenv("METALJAX_TIMING");
  return v != nullptr && std::string(v) == "1";
}();

// METALJAX_VERIFY_COMPILE=1 compares the two paths; =dump also prints the
// arguments and both answers of whatever diverged.
const char* const kVerifyCompileEnv = std::getenv("METALJAX_VERIFY_COMPILE");
const bool kVerifyCompile = kVerifyCompileEnv != nullptr;
const bool kVerifyDump =
    kVerifyCompile && std::string(kVerifyCompileEnv) == "dump";

std::string StatsDelta(const Stats& before, const Stats& after) {
  return absl::StrFormat(
      // `trim` is how many hard flushes trimmed MLX's pool back to
      // `METALJAX_FLUSH_CLEAR_MB` -- the excess only, where this used to
      // read `clear` and dump the whole pool (P25).
      "flushes=%d(+trim %d) loop_flushes=%d(+clear %d) ingest=%dMB(+clear %d) "
      "limit_retries=%d "
      "serial_loops=%d pipelined_loops=%d pipelined_steps=%d"
      "(+ahead %d, declined %d) "
      "compiles=%d compiled_calls=%d unrolls=%d drops=%d/%d "
      "dealias=%d(+checked %d, internal %d) "
      "spec=%d/%d(+folds %d, declined %d)",
      after.flushes - before.flushes,
      after.cache_trims - before.cache_trims,
      after.loop_flushes - before.loop_flushes,
      after.loop_clears - before.loop_clears,
      // Not this execute's work -- transfers happen BETWEEN executes -- but
      // the delta says how much a load moved since the last program ran,
      // which is the only place a flight log can read it.
      (after.ingest_bytes - before.ingest_bytes) >> 20,
      after.ingest_clears - before.ingest_clears,
      after.limit_retries - before.limit_retries,
      after.serial_loops - before.serial_loops,
      after.pipelined_loops - before.pipelined_loops,
      after.pipelined_steps - before.pipelined_steps,
      // B4: how many of those steps were submitted before the previous
      // condition was read, and how many the governor (or a failed
      // submission) held back.
      after.ahead_steps - before.ahead_steps,
      after.ahead_declines - before.ahead_declines,
      // P5: the compiled path is otherwise invisible in a process with no
      // interpreter -- `compiles` counts traces BUILT, `compiled_calls`
      // replays (main, a while body, one chunk), and `drops` the two ways a
      // compiled path retires (compile_drops / chunk_drops).
      after.compiles - before.compiles,
      after.compiled_calls - before.compiled_calls,
      after.unrolls - before.unrolls,
      after.compile_drops - before.compile_drops,
      after.chunk_drops - before.chunk_drops,
      // XLA's no-alias contract on the storage (`DealiasOutputs`): outputs
      // copied because their bytes overlapped a live argument's or another
      // kept output's, or a pack or held constant was on their allocation
      // (the executable would hand it out again); whether this
      // execute had to look at all; and the held outputs alone on storage
      // nothing jax can reach.  Ahead of `spec`, whose field execute_test.py
      // reads up to the dispatch stats.
      after.dealias_copies - before.dealias_copies,
      after.dealias_checks - before.dealias_checks,
      after.dealias_internal - before.dealias_internal,
      // P49 (default on; METALJAX_LOOP_SPECIALIZE=0 off): position-
      // specialized body traces BUILT, replays of one, dynamic slice/update
      // starts they resolved on the host, and loops that asked and were
      // declined.
      after.spec_variants - before.spec_variants,
      after.spec_calls - before.spec_calls,
      after.spec_folds - before.spec_folds,
      after.spec_declines - before.spec_declines);
}

// One argument as RunOnce took it, recorded at ENTRY: what `DealiasOutputs`
// asks about the caller's holders.  Recorded, not read from the MetalBuffers
// after the run, because those can change while it runs: a host callback
// yields the submission lock (runtime/host_callback.cc), and another thread
// -- or the callback itself -- may meanwhile DONATE an argument this run
// takes undonated, deleting its buffer and handing its storage to that
// program's output.  The run still reads the argument, and a view of it
// among this run's outputs would then overlap that other output (logs/
// jax0120/viewalias/review3-semantics/r3race2.py; XLA:CPU orders the
// donation after the run).  So an argument live at entry stays live here.
// Raw pointers, no refcounts: the run's inputs keep each Data alive until
// the outputs exist, so a stale `data` could only match a newer allocation
// (a conservative copy, never a miss).  `id` is compared only for a DONATED
// argument, whose descriptor its buffer or the run's inputs hold until the
// run returns; only an array made after that (the materialization's
// `contiguous`, the retraction's copy) can reuse the address -- fresh
// storage, so such a match skips a check on bytes nobody else holds.
struct ArgEntry {
  const mx::array::Data* data;   // its storage (nullptr: none)
  std::uintptr_t id;             // the array: a donated identity output IS it
  int64_t begin, end;            // the bytes of `data` it covers
  bool donated;                  // donated by this call (not taken back)
};

ArgEntry EntryOf(const mx::array& a, bool donated) {
  const int64_t begin = a.offset();
  // An argument's array is dense (an ingest, a materialized output, a copy),
  // and then its bytes are exactly nbytes; `data_size` widens the span for
  // any array that is not, so it can only over-cover (a conservative copy).
  const int64_t bytes = static_cast<int64_t>(
      std::max(a.nbytes(), a.data_size() * a.itemsize()));
  return ArgEntry{a.data_shared_ptr().get(), a.id(), begin, begin + bytes,
                  donated};
}

// Where RunOnce keeps that record: one list per NESTING LEVEL of this
// thread, reused call to call (no allocation once warm).  Per level because a
// host callback can run another execute on this very thread (a pure_callback
// that calls jax), which must not overwrite the record of the run it sits in.
// A deque, so a deeper level's first use never moves a shallower one's list.
thread_local std::deque<std::vector<ArgEntry>> t_entries;
thread_local size_t t_entry_depth = 0;

class EntryRecord {
 public:
  explicit EntryRecord(size_t n) : level_(t_entry_depth++) {
    if (t_entries.size() <= level_) t_entries.emplace_back();
    list_ = &t_entries[level_];
    list_->clear();
    list_->reserve(n);
  }
  ~EntryRecord() { t_entry_depth--; }
  EntryRecord(const EntryRecord&) = delete;
  EntryRecord& operator=(const EntryRecord&) = delete;
  std::vector<ArgEntry>& list() { return *list_; }

 private:
  size_t level_;
  std::vector<ArgEntry>* list_;
};

// The "nearest kept neighbour" questions of `DealiasOutputs`' greedy pass,
// over positions 0..m-1 with marks added one at a time: a Fenwick tree of
// mark counts, O(log m) per question and per mark, reused call to call.
class MarkSet {
 public:
  void reset(size_t m) {
    m_ = m;
    total_ = 0;
    tree_.assign(m + 1, 0);
    top_ = 1;
    while (top_ * 2 <= m_) top_ *= 2;
  }
  void mark(size_t p) {
    total_++;
    for (size_t i = p + 1; i <= m_; i += i & (~i + 1)) tree_[i]++;
  }
  // The nearest marked position before p, or -1.
  int64_t before(size_t p) const {
    const int32_t c = count_below(p);
    return c == 0 ? -1 : static_cast<int64_t>(kth(c));
  }
  // The nearest marked position after p, or -1.
  int64_t after(size_t p) const {
    const int32_t c = count_below(p + 1);
    return c == total_ ? -1 : static_cast<int64_t>(kth(c + 1));
  }

 private:
  int32_t count_below(size_t p) const {   // marks in [0, p)
    int32_t s = 0;
    for (size_t i = p; i > 0; i -= i & (~i + 1)) s += tree_[i];
    return s;
  }
  size_t kth(int32_t k) const {           // the k-th mark (1-based)
    size_t pos = 0;
    for (size_t step = top_; step > 0; step >>= 1)
      if (pos + step <= m_ && tree_[pos + step] < k) {
        pos += step;
        k -= tree_[pos];
      }
    return pos;
  }
  size_t m_ = 0, top_ = 1;
  int32_t total_ = 0;
  std::vector<int32_t> tree_;
};

// The half of XLA's no-alias contract only the STORAGE can answer: an
// output's BYTES may overlap nothing the caller still holds -- not a live
// argument's, not another output's of the same call, not those of a buffer
// the executable keeps and would hand out again -- except a DONATED
// argument's, which may back one output each (that is what donation
// licenses, and it stays zero-copy).  XLA:CPU never hands out anything else.
//
// The lowering's copy rule (`Lowering::Run`, the `copies` Program::run makes)
// catches, statically, the outputs that ARE an argument's array and the views
// of a held constant along the ops it calls views.  What it cannot see is
// everything that hands storage on without being one of those: MLX evaluates
// reshape, a contiguous slice (any offset), a bitcast, a unit-dim transpose
// or broadcast, expand/squeeze as `copy_shared_buffer` -- the result shares
// its operand's `array::Data`, offset included -- and handlers hand an
// operand straight back where the op changes nothing (a zero pad, a reverse
// of unit axes, an exact reduce_precision, a tile by one, a reduce that keeps
// every element, a unit window), through every region, call and barrier
// around them; whether storage is shared at all is often a RUNTIME fact (a
// reshape of a non-contiguous array copies).  So it is decided here, on the
// evaluated arrays: before this, a view of a live argument handed jax that
// argument's storage (a raw-pointer write through `jit(reshape)(x)` changed
// `x`), two outputs where one viewed the other shared theirs, and a zero pad
// of a constant handed out the executable's own payload on every call.
//
// The cost where nothing aliases is a few loads per output: MLX's own
// sole-holder test, `array::is_donatable` -- one handle on the descriptor (an
// output that IS an argument's or a constant's array shares the descriptor,
// not just the Data) and no other descriptor on the Data (a view shares the
// Data).  In its fork form (`through_stream_pins`), because every output IS
// held a moment longer: `mx::eval` evaluates a Synchronizer whose inputs are
// the outputs, which pins each of them until its command buffer's completion
// handler runs -- usually just after the wait returns (measured: the first
// output of every execute still had the pin).  A pin keeps the storage alive
// but is not an array anyone holds, so the test sees through pins on THIS
// thread's stream (`BoundStreamIndex`, the one the outputs were built on),
// and only those: a pin from another stream, or a word that saturated, makes
// it say "held".  It reads the holder count before the pin word, and nothing
// can pin the storage in between (the submission lock is held), so a skew
// only ever makes it say "held".  Only an output it cannot clear builds the
// holder table, once per execute.
//
// A DONATED identity -- an output that IS a donated argument's array, the
// LoRA row's 2,255 of them -- is cleared without the table: the lowering
// names the one donated argument each such output may be
// (`LoweredProgram::output_donor`), and the array's identity at entry says it
// is.  That rests on an invariant this function keeps: no two live buffers'
// BYTES overlap (two may share an allocation -- disjoint pieces of one value,
// below -- but never a byte), so a donated argument's bytes are its own and
// handing them out overlaps nothing jax holds.  A zero-copy import that put
// two buffers on the same bytes would break it.  Any other output on those
// bytes is then a second one on them, which the table sees (with the
// identity's bytes already taken).
//
// The table, then: the held outputs' byte spans, one row per allocation they
// are on, and on each row the bytes no output may overlap -- the LIVE
// arguments' (the entry record's: a live argument's bytes are its own by the
// same invariant, so a view of a donated piece next to its live sibling
// overlaps nothing and stays on the donated bytes) and the donated
// identities' (kept already).  A row a pack (the tape keeps those for every
// later call) or a held constant (`Program::held_storage`) is on is copied
// whole: those are the executable's own, and a view of any part of one would
// be handed out again.  On every other row an output keeps its storage unless
// its bytes overlap one of those or an output kept before it -- the largest
// first (the first of equals).  Disjoint pieces of one value (`jnp.split`, an
// unstack, `unravel_pytree`'s parameters) all keep it -- the value's one
// allocation, as before this check: copying them apart would leave one piece
// pinning the whole allocation next to copies of the rest, up to twice the
// memory and a copy per call for bytes nobody else reaches
// (review2-regression/mem2.log, unravel.jsonl).
//
// The cost of a table is linear in the held outputs where nothing on a row
// overlaps -- the pieces case, which builds one on every call: their spans
// are gathered once (no pointer chasing after that), a check that they are
// already in offset order (they are, for every split, unstack and unravel)
// stands in for the sort, and one sweep finds no overlap and keeps them all.
// Only a row where bytes DO overlap runs the largest-first pass, and only
// over each connected stretch of overlapping bytes, O(k log k) for a stretch
// of k with `MarkSet` (a sorted insert over the whole row was quadratic:
// 3,000 unravel leaves spent 451 us per call in it, review3-regression/
// timing.log; now 31 us, against 10 us of materialization check before this
// change, logs/jax0120/viewalias/r4/timing-FINAL.log).  The copies
// themselves are `CopyApart`'s.  Empty outputs have no storage to share and
// are skipped (each empty buffer reports its own MetalBuffer's address as its
// pointer: metal_buffer.cc `MetalExternalReference`).
//
// `copy` receives the positions to copy, in order; the return value is
// their bytes.
int64_t DealiasOutputs(const std::vector<mx::array>& outs,
                       absl::Span<const ArgEntry> args,
                       const LoweredProgram& tape,
                       std::vector<size_t>* copy) {
  // The outputs some other array may hold, gathered with their bytes: an
  // output's are [offset, offset + nbytes) of its allocation (RunOnce's
  // materialization made every output row-contiguous over exactly its own
  // elements), and gathering them here touches each descriptor once.
  // `is_donatable(true)` reads the eval context the Metal backend sets around
  // a primitive's eval (array.h `EvalContext`): set it to this thread's
  // stream for the length of the test, and put it back -- nothing below
  // evaluates (and the flag a see-through donation raises there is the
  // backend's, so it goes back too).  The scratch lists are this thread's,
  // reused call to call (no allocation once warm; nothing below re-enters).
  struct Span {
    const mx::array::Data* data;
    int64_t begin, end;
    size_t j;
  };
  static thread_local std::vector<Span> spans;     // the held outputs
  // The donated identities, by the argument each is: its entry has the
  // storage and the bytes, so neither this nor the table touches the
  // output's descriptor (the LoRA row returns 2,255 of them every call).
  static thread_local std::vector<size_t> taken;
  spans.clear();
  taken.clear();
  {
    mx::detail::EvalContext& ctx = mx::detail::eval_context();
    const mx::detail::EvalContext saved = ctx;
    ctx.stream = BoundStreamIndex();
    const size_t ndonor = tape.output_donor.size();
    for (size_t j = 0; j < outs.size(); j++) {
      const mx::array& a = outs[j];
      if (j < ndonor && tape.output_donor[j] >= 0) {
        // The tape named this argument for this output only because it is
        // one of the tape's donated parameters, so what is left to ask is
        // whether this call kept the donation and the output is its array.
        const size_t i = static_cast<size_t>(tape.output_donor[j]);
        if (i < args.size() && args[i].donated && args[i].id == a.id()) {
          taken.push_back(i);
          continue;
        }
      }
      if (a.size() == 0 || a.data_shared_ptr() == nullptr) continue;
      if (a.is_donatable(/*through_stream_pins=*/true)) continue;
      spans.push_back({a.data_shared_ptr().get(), a.offset(),
                       a.offset() + static_cast<int64_t>(a.nbytes()), j});
    }
    ctx = saved;
  }
  if (spans.empty()) return 0;
  g_stats.dealias_checks++;

  // ...by allocation and then offset (they come in that order for every
  // split, unstack and unravel, so the check stands in for the sort).
  const std::less<const mx::array::Data*> before_data;
  auto by_place = [&](const Span& a, const Span& b) {
    if (a.data != b.data) return before_data(a.data, b.data);
    if (a.begin != b.begin) return a.begin < b.begin;
    return a.j < b.j;
  };
  if (!std::is_sorted(spans.begin(), spans.end(), by_place))
    std::sort(spans.begin(), spans.end(), by_place);

  // The rows: runs of one allocation in `spans`.  `whole`: a pack or a held
  // constant is on it; `args`: an argument is (live or donated).
  struct Row {
    const mx::array::Data* data;
    size_t first, last;   // its spans: [first, last)
    bool whole, args;
  };
  static thread_local std::vector<Row> rows;
  rows.clear();
  for (size_t k = 0; k < spans.size(); k++) {
    if (k == 0 || spans[k].data != spans[k - 1].data)
      rows.push_back({spans[k].data, k, k, false, false});
    rows.back().last = k + 1;
  }
  auto row_of = [&](const mx::array::Data* d) -> Row* {
    if (d == nullptr) return nullptr;
    auto it = std::lower_bound(
        rows.begin(), rows.end(), d,
        [&](const Row& r, const mx::array::Data* x) {
          return before_data(r.data, x);
        });
    return it != rows.end() && it->data == d ? &*it : nullptr;
  };

  // The bytes no output may overlap, by row: the live arguments' and the
  // donated identities'.  A look-up per argument and per pack, nothing
  // inserted for those on no row: the cost grows with the HELD outputs, not
  // with the arguments (a donated view next to 2,000 donated identities).
  struct Block {
    size_t row;
    int64_t begin, end;
  };
  static thread_local std::vector<Block> blocked;
  blocked.clear();
  for (const ArgEntry& e : args) {
    Row* r = row_of(e.data);
    if (r == nullptr) continue;
    r->args = true;
    if (!e.donated && e.end > e.begin)
      blocked.push_back({static_cast<size_t>(r - rows.data()), e.begin, e.end});
  }
  for (size_t i : taken) {
    const ArgEntry& e = args[i];
    if (e.end <= e.begin) continue;   // an empty identity: no bytes
    if (Row* r = row_of(e.data))
      blocked.push_back({static_cast<size_t>(r - rows.data()), e.begin, e.end});
  }
  for (const mx::array& p : tape.packs)
    if (Row* r = row_of(p.data_shared_ptr().get())) r->whole = true;
  // The next call would hand a constant's storage out again.
  const std::vector<const void*>& constants = tape.program->held_storage();
  for (Row& r : rows)
    if (!r.whole && std::binary_search(constants.begin(), constants.end(),
                                       static_cast<const void*>(r.data)))
      r.whole = true;
  auto by_row_begin = [](const Block& a, const Block& b) {
    return a.row != b.row ? a.row < b.row : a.begin < b.begin;
  };
  if (!std::is_sorted(blocked.begin(), blocked.end(), by_row_begin))
    std::sort(blocked.begin(), blocked.end(), by_row_begin);
  // ...merged into disjoint runs per row (one argument passed twice blocks
  // the same bytes twice; a conservative span may reach into a neighbour's),
  // which is what the greedy pass's neighbour questions rely on.
  {
    size_t w = 0;
    for (size_t k = 0; k < blocked.size(); k++) {
      if (w > 0 && blocked[w - 1].row == blocked[k].row &&
          blocked[k].begin < blocked[w - 1].end) {
        blocked[w - 1].end = std::max(blocked[w - 1].end, blocked[k].end);
        continue;
      }
      blocked[w++] = blocked[k];
    }
    blocked.resize(w);
  }

  // Which outputs keep their storage, row by row.
  //
  // A row with no overlap at all -- no output's bytes on another's, none on
  // blocked bytes -- keeps every output: one merged sweep in offset order.
  // Otherwise the outputs go largest first (the first of equals), each kept
  // unless its bytes overlap blocked bytes or an output kept before it.
  // Largest first copies the least wherever one output spans the others:
  // `(y[-1], y)` copies the row, not y -- first-come copied y and left the
  // row holding y's whole allocation, twice the time and the memory of the
  // run that produced it (logs/jax0120/viewalias/review1-regression/
  // order_cost.log) -- and a donated `(t[0], t.reshape(-1))` keeps the
  // reshape on the donated buffer.  (Not the least copy for every tangle of
  // partial overlaps -- that is weighted interval scheduling -- but those are
  // a slice pattern's corner, and any choice here is correct.)  The kept and
  // blocked spans are disjoint, so in offset order their ends rise with their
  // begins, and a span overlaps one of them exactly when it overlaps its
  // nearest marked neighbour on either side.
  struct Place {
    int64_t begin, end;
    size_t span;   // its index in `spans`, or kBlocked
  };
  constexpr size_t kBlocked = static_cast<size_t>(-1);
  static thread_local std::vector<Place> places;
  static thread_local std::vector<size_t> by_size;   // positions in `places`
  static thread_local MarkSet marks;
  int64_t bytes = 0;
  int64_t internal = 0;
  auto copy_out = [&](size_t j) {
    copy->push_back(j);
    bytes += static_cast<int64_t>(outs[j].nbytes());
    g_stats.dealias_copies++;
  };
  size_t blk = 0;
  for (size_t r = 0; r < rows.size(); r++) {
    const Row& row = rows[r];
    while (blk < blocked.size() && blocked[blk].row < r) blk++;
    size_t blk_end = blk;
    while (blk_end < blocked.size() && blocked[blk_end].row == r) blk_end++;
    if (row.whole) {
      for (size_t k = row.first; k < row.last; k++) copy_out(spans[k].j);
      continue;
    }
    // The sweep: an output overlaps what came before it in offset order when
    // it begins before the furthest end so far (outputs' or blocked); blocked
    // bytes only count against outputs.
    bool overlap = false;
    {
      int64_t out_reach = INT64_MIN, blk_reach = INT64_MIN;
      size_t k = row.first, b = blk;
      while (!overlap && (k < row.last || b < blk_end)) {
        if (b == blk_end ||
            (k < row.last && spans[k].begin <= blocked[b].begin)) {
          if (spans[k].begin < std::max(out_reach, blk_reach)) overlap = true;
          out_reach = std::max(out_reach, spans[k].end);
          k++;
        } else {
          if (blocked[b].begin < out_reach) overlap = true;
          blk_reach = std::max(blk_reach, blocked[b].end);
          b++;
        }
      }
    }
    if (!overlap) {
      // Alone on storage nothing jax can reach: the sole-holder test failed
      // for a reason outside this table (an encoder's temporary, another
      // stream's pin).
      if (!row.args && row.last - row.first == 1) internal++;
      continue;
    }
    // The greedy pass, on this row's outputs and blocked runs merged in
    // offset order (blocked first on ties: they are marked from the start),
    // one connected stretch of overlapping bytes at a time -- a stretch of
    // one output overlaps nothing and keeps its storage, so the pass costs
    // what the overlaps cost (`(*pieces, a view of one piece)` decides a
    // stretch of two), not what the row's other pieces would.
    places.clear();
    {
      size_t k = row.first, b = blk;
      while (k < row.last || b < blk_end) {
        if (b < blk_end &&
            (k == row.last || blocked[b].begin <= spans[k].begin)) {
          places.push_back({blocked[b].begin, blocked[b].end, kBlocked});
          b++;
        } else {
          places.push_back({spans[k].begin, spans[k].end, k});
          k++;
        }
      }
    }
    for (size_t c0 = 0; c0 < places.size();) {
      int64_t reach = places[c0].end;
      size_t c1 = c0 + 1;
      while (c1 < places.size() && places[c1].begin < reach) {
        reach = std::max(reach, places[c1].end);
        c1++;
      }
      if (c1 - c0 > 1) {
        marks.reset(c1 - c0);
        by_size.clear();
        for (size_t p = c0; p < c1; p++) {
          if (places[p].span == kBlocked)
            marks.mark(p - c0);
          else
            by_size.push_back(p);
        }
        std::sort(by_size.begin(), by_size.end(), [&](size_t a, size_t b) {
          const int64_t na = places[a].end - places[a].begin;
          const int64_t nb = places[b].end - places[b].begin;
          if (na != nb) return na > nb;
          return spans[places[a].span].j < spans[places[b].span].j;
        });
        for (size_t p : by_size) {
          const Place& s = places[p];
          const int64_t lo = marks.before(p - c0), hi = marks.after(p - c0);
          const bool hit =
              (lo >= 0 && places[c0 + static_cast<size_t>(lo)].end > s.begin) ||
              (hi >= 0 && places[c0 + static_cast<size_t>(hi)].begin < s.end);
          if (hit)
            copy_out(spans[s.span].j);
          else
            marks.mark(p - c0);
        }
      }
      c0 = c1;
    }
  }
  std::sort(copy->begin(), copy->end());
  g_stats.dealias_internal += internal;
  return bytes;
}

// The copies `DealiasOutputs` asked for, made: each output at `which` gets
// storage of its own holding the same bits.
//
// A small one is a HOST copy.  The storage is unified memory, the source is
// settled (RunOnce's eval waited for it) and dense (its materialization pass
// made every output row-contiguous over exactly its own elements), so a
// fresh buffer from MLX's allocator filled by `memcpy` is that output, byte
// for byte -- every dtype, NaN payloads, -0, the wide storage of an emulated
// grid -- without a second trip through the stream.  That trip is what a
// device copy costs here: ~150 us of eval round trip on this machine, as
// much as a whole small execute (measured with device copies only: decode-
// shaped q/k/v projections returned as outputs 172 -> 336 us, jit(reshape)
// of 4 MB 29 -> 177 us), against ~13 us per MB of memcpy (70-80 GB/s; the
// same reshape 29 -> 86 us, the projections back at 171).  A buffer MLX's
// allocator hands out is idle: it reaches the cache only when its last
// holder -- the pins of the command buffers that used it included -- is gone.
//
// The outputs are taken in order, each on the host while the host total
// stays within `kHostCopyBytes` and on the device otherwise (so a small one
// after a large one can still be a host copy).  The device copies run in ONE
// eval: `fresh_copy` (runtime/dtypes.cc: a select over unsigned-integer
// views, bit-exact for every dtype, whose two operands are one array so it
// can never donate either), where the GPU's bandwidth wins (256 MB: ~3.8 ms
// of memcpy against ~1.3 ms on the device).
//
// ...except a source at a byte offset that is not a multiple of its element
// size -- a bitcast view of a byte slice at an odd offset,
// `bitcast_convert_type(t[1:n+1].reshape(-1, 4), uint32)` -- which is a host
// copy at ANY size, and outside the host total.  MLX's View shares a buffer
// at any byte offset, and a Metal kernel binds such an array at the
// aligned-down address: `fresh_copy` of it read the wrong bytes (12 MB of
// them: logs/jax0120/viewalias/review3-semantics/r3mis2-*.out), where
// `memcpy` reads the array's own.  (Keeping such a view as an output is the
// vendored MLX's View to fix, not this copy's.)
//
// Whatever MLX throws -- Metal's live-buffer cap, an allocation it cannot
// make -- propagates to RunOnce, which maps it.  Outside `run_recovering`'s
// ladder on purpose: most of its rungs would buy nothing here.  Its rerun
// frees what a FAILED attempt held, and these copies hold nothing but their
// own results (dropped with the error); its cache clear is what MLX's malloc
// already did before it threw at the cap (allocator.cpp: at `resource_limit_`
// it releases the cached buffers first).  The one rung that can is the
// cycle collection (`gc_collect`: buffers dead Python cycles pin), so at the
// cap RunOnce collects and copies once more, from the same sources -- narrated
// and counted (`limit_retries`) like every other rung
// (tests/test_gc_hook.py's dealias-copy case is where it is met).
constexpr int64_t kHostCopyBytes = int64_t{8} << 20;

// RunOnce's evaluation of a run's outputs, with the recovery Metal's buffer
// cap gets wherever a run evaluates (runtime.cc `loop_eval`, `flush_eval`):
// collect the dead Python cycles (`gc_collect`), clear MLX's cache, and
// evaluate once more.  An eval that threw at the cap left what it never
// reached pending and what it had reached encoded on the stream, so the
// second one finishes the same graph -- no rerun, so no host callback runs
// twice.  Needed here because a compiled tape (and an eager one's tail)
// comes back from `Program::run` LAZY: its outputs are allocated by this
// eval, outside `run_recovering`'s ladder, and that is where a sweep's dead
// cycles meet the cap (logs/jax0120/donfollow/gc-*.log).
void EvalRecovering(const std::vector<mx::array>& outs) {
  try {
    mx::eval(outs);
    return;
  } catch (const std::exception& e) {
    if (!is_resource_limit(e)) throw;
  }
  // ...after what that eval encoded is committed: the second eval reads it,
  // and a clear before the commit fails its command buffer (program.h
  // `retire_failed_eval`).  If it failed anyway, those outputs are lost --
  // the call fails cleanly, as it did before there was a collection.
  if (!retire_failed_eval()) throw_cap_poisoned("the outputs");
  debug_print("Metal buffer limit hit evaluating the outputs; collecting, "
              "clearing the cache and evaluating again");
  g_stats.limit_retries++;
  gc_collect();
  mx::clear_cache();
  mx::eval(outs);
}

void CopyApart(std::vector<mx::array>& outs, const std::vector<size_t>& which) {
  int64_t host = 0;
  std::vector<mx::array> device;
  for (size_t j : which) {
    const mx::array src = outs[j];
    const int64_t n = static_cast<int64_t>(src.nbytes());
    const bool misaligned =
        src.offset() % static_cast<int64_t>(src.itemsize()) != 0;
    if (misaligned || host + n <= kHostCopyBytes) {
      if (!misaligned) host += n;
      mx::allocator::Data data = mx::allocator::malloc(static_cast<size_t>(n));
      if (data.buffer().ptr() == nullptr)
        throw std::runtime_error(absl::StrCat(
            "[malloc] Unable to allocate ", n, " bytes for an output copy"));
      mx::array dst(std::move(data), src.shape(), src.dtype());
      std::memcpy(dst.data<char>(), src.data<char>(), static_cast<size_t>(n));
      outs[j] = std::move(dst);
    } else {
      outs[j] = fresh_copy(src);
      device.push_back(outs[j]);
    }
  }
  if (!device.empty()) mx::eval(device);
}

}  // namespace

MetalLoadedExecutable::MetalLoadedExecutable(
    xla::PjRtClient* client, xla::PjRtDevice* device,
    xla::PjRtMemorySpace* memory_space, LoweredProgram lowered,
    xla::CompileOptions options, std::string name)
    : client_(client),
      device_(device),
      memory_space_(memory_space),
      lowered_(std::make_shared<const LoweredProgram>(std::move(lowered))),
      name_(std::move(name)),
      executable_(std::make_unique<MetalExecutable>(lowered_,
                                                    std::move(options), name_)),
      device_assignment_(/*replica_count=*/1, /*computation_count=*/1) {
  // The space a result annotated `mhlo.memory_kind = "pinned_host"` is handed
  // back on.  Same unified pool as `memory_space_`, so this is which SPACE the
  // buffer names and nothing else; if the client has no such space the result
  // stays where every other one goes.
  absl::StatusOr<xla::PjRtMemorySpace*> host =
      device->memory_space_by_kind(kHostMemoryKind);
  host_memory_space_ = host.ok() ? *host : memory_space;
  // PjRtDevice::id() is gone at XLA 97b8433b; it was global_device_id().value().
  device_assignment_(0, 0) = device->global_device_id().value();
  logical_ids_.push_back(LogicalDeviceIds{/*replica=*/0, /*partition=*/0});
  devices_.push_back(device);
}

std::shared_ptr<const LoweredProgram> MetalLoadedExecutable::Tape(
    const std::vector<mx::array>& inputs) const {
  // `fuse_mu_` is held across the pack wave, which runs under the submission
  // lock too -- so nothing in here may yield that lock (no collection point:
  // program.h `gc_collect`), or a second caller could take it, block on this
  // mutex while holding it, and leave this one unable to take it back (two
  // threads repacking a projection pack under a tight budget hung on exactly
  // that: logs/jax0120/donfollow/review1-semantics/dl-FIX.sample.txt).  And
  // a caller that finds the mutex busy waits WITHOUT the submission lock, as
  // a waiter on a program's run lock does (program.cc `run`): in the shipped
  // configuration the holder has the submission lock and the mutex cannot be
  // busy, so this is the rule that keeps it so should anything inside ever
  // yield -- a waiter on `fuse_mu_` never holds the lock its holder needs.
  // Nothing in here runs Python or re-enters this executable, so the holder
  // is never this thread.
  GcCollectPoints no_collection(false);
  std::unique_lock<std::mutex> lock(fuse_mu_, std::try_to_lock);
  if (!lock.owns_lock()) {
    SubmissionYield yielded;
    lock.lock();
  }
  if (fused_ != nullptr) {
    // The pack is a pure function of the buffers its reconstruction read: a
    // call that hands over the same arrays reuses it, and one that does not
    // has to repack (Stage 1 qmm.py `_Pack.matches`).
    // Identity is the descriptor's address AND the buffer behind it: the
    // address alone is recyclable (metal_lowering.h `pack_arg_data`), so
    // the buffer the pack was built from must still be alive and must be
    // the buffer this call hands over.
    // Every key is checked (not just the first miss) so a miss can be
    // attributed: one confined to the projection packs' own weights costs
    // those packs, not the tape.
    bool same = true;
    bool proj_only = true;
    int missed = -1;
    for (size_t i = 0; i < fused_->pack_args.size(); i++) {
      const int a = fused_->pack_args[i];
      bool ok = a < static_cast<int>(inputs.size()) &&
                inputs[a].id() == fused_->pack_arg_ids[i];
      if (ok && i < fused_->pack_arg_raw.size() &&
          fused_->pack_arg_raw[i] != nullptr) {
        std::shared_ptr<mx::array::Data> live = fused_->pack_arg_data[i].lock();
        const std::shared_ptr<mx::array::Data>& now =
            inputs[a].data_shared_ptr();
        ok = live != nullptr && live.get() == fused_->pack_arg_raw[i] &&
             now != nullptr && now.get() == fused_->pack_arg_raw[i];
      }
      if (ok) continue;
      same = false;
      if (missed < 0) missed = a;
      if (!std::binary_search(fused_->proj_only_args.begin(),
                              fused_->proj_only_args.end(), a))
        proj_only = false;
    }
    if (same) return fused_;
    fused_ = nullptr;
    if (proj_only && !proj_off_) {
      // Only projection-pack weights changed (B6).  A bounded number of
      // repacks, then the tape is re-lowered WITHOUT the projection packs:
      // every other recognizer stays, and there is no key left to miss.
      if (++proj_repacks_ > kMaxProjRepacks) {
        proj_off_ = true;
        if (kDebug) {
          std::fprintf(stderr,
                       "[metaljax-native] %s: the projection packs' weights "
                       "changed %d times (argument %d): re-lowering without "
                       "them, the other recognizers stay\n",
                       name_.c_str(), proj_repacks_, missed);
          std::fflush(stderr);
        }
      } else if (kDebug) {
        std::fprintf(stderr,
                     "[metaljax-native] %s: the projection packs' weights "
                     "changed (argument %d): repacking (%d of %d)\n",
                     name_.c_str(), missed, proj_repacks_, kMaxProjRepacks);
        std::fflush(stderr);
      }
    } else if (++repacks_ > kMaxRepacks) {
      // Weights being trained, or a "scale" that is really per-call data.
      if (kDebug) {
        std::fprintf(stderr,
                     "[metaljax-native] %s: the packed weights changed %d "
                     "times (argument %d): the fused tape is retired\n",
                     name_.c_str(), repacks_, missed);
        std::fflush(stderr);
      }
      fuse_done_ = true;
      return lowered_;
    }
  } else if (fuse_done_) {
    return lowered_;
  }
  fuse_done_ = true;
  if (!RecognizeEnabled() || lowered_->stablehlo.empty()) return lowered_;
  // The module the compile was handed is long gone (it belongs to that call),
  // so the program is re-read from the bytecode this executable kept.  The
  // context lives only as long as the lowering: a tape holds no MLIR.
  mlir::MLIRContext context;
  absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> module =
      xla::ParseMlirModuleString(lowered_->stablehlo, context);
  if (!module.ok()) return lowered_;
  absl::StatusOr<LoweredProgram> fused;
  try {
    fused = LowerModuleFused(**module, inputs, /*proj_packs=*/!proj_off_);
  } catch (const std::exception& e) {
    // The plain tape runs next, on this stream: what a failed eval of the
    // pack wave left encoded is committed first (program.h
    // `retire_after_throw`).
    retire_after_throw("the recognizers");
    std::fprintf(stderr, "[metaljax-native] %s: recognizers failed (%s)\n",
                 name_.c_str(), e.what());
    std::fflush(stderr);
    return lowered_;
  }
  if (!fused.ok()) {
    if (kDebug && !absl::IsNotFound(fused.status())) {
      std::fprintf(stderr, "[metaljax-native] %s: no fused tape (%s)\n",
                   name_.c_str(),
                   std::string(fused.status().message()).c_str());
      std::fflush(stderr);
    }
    return lowered_;
  }
  // The fused tape must present the same boundary as the plain one: it is the
  // SAME program, and jax has already been told what this executable takes and
  // returns.  A disagreement would be a lowering bug, and handing back the
  // plain tape is the safe half of it.
  if (fused->parameters.size() != lowered_->parameters.size() ||
      fused->results.size() != lowered_->results.size())
    return lowered_;
  // ...including the layouts it reported: the re-lowering reads the module's
  // `mhlo.layout_mode`s again, but a compile-option layout
  // (metal_client.cc ApplyCompileOptionLayouts) lives only on lowered_, and
  // the output buffers take theirs from whichever tape ran.
  for (size_t i = 0; i < fused->parameters.size(); i++)
    fused->parameters[i].layout = lowered_->parameters[i].layout;
  for (size_t j = 0; j < fused->results.size(); j++)
    fused->results[j].layout = lowered_->results[j].layout;
  fused->stablehlo = lowered_->stablehlo;
  if (kDebug) {
    std::fprintf(stderr,
                 "[metaljax-native] %s: %lld fused quantized matmul(s), "
                 "%lld gathered expert dispatch(es), %lld ragged "
                 "dispatch(es) (%lld decode), %lld stacked dot(s) (%lld "
                 "in packs), %lld "
                 "fused attention(s), %lld gated delta step(s), %lld rope "
                 "view(s), %lld projection pack(s), %zu packed arrays\n",
                 name_.c_str(), static_cast<long long>(fused->num_qmm),
                 static_cast<long long>(fused->num_moe),
                 static_cast<long long>(fused->num_ragged),
                 static_cast<long long>(fused->num_ragged_decode),
                 static_cast<long long>(fused->num_stacked),
                 static_cast<long long>(fused->num_stacked_pack),
                 static_cast<long long>(fused->num_sdpa),
                 static_cast<long long>(fused->num_gdn),
                 static_cast<long long>(fused->num_rope),
                 static_cast<long long>(fused->num_proj), fused->packs.size());
    std::fflush(stderr);
  }
  fused_ = std::make_shared<const LoweredProgram>(std::move(*fused));
  fuse_done_ = false;
  return fused_;
}

absl::StatusOr<std::vector<std::unique_ptr<xla::PjRtBuffer>>>
MetalLoadedExecutable::RunOnce(
    absl::Span<xla::PjRtBuffer* const> argument_handles,
    const xla::ExecuteOptions& options) const {
  if (deleted_) {
    return absl::FailedPreconditionError(
        "metaljax-native: the executable has been deleted.");
  }
  if (argument_handles.size() != lowered_->parameters.size()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "metaljax-native: %s takes %d arguments, got %d", name_,
        lowered_->parameters.size(), argument_handles.size()));
  }
  const int64_t t_entry = kTiming ? timing_now_ns() : 0;
  RETURN_IF_ERROR(BindThread());
  SubmissionGuard submission = SubmissionLock();
  const int64_t t_lock = kTiming ? timing_now_ns() : 0;
  // This execute's collection points (program.h `gc_collect`): the entry
  // admission and, from the run on, everything that recovers from Metal's
  // buffer cap or reaches the governor's hard line -- the places that yield
  // the submission lock as a host callback does.  Not the arguments (their
  // MetalBuffer state is the submission lock's to guard) and not `Tape`
  // (`fuse_mu_`).  Restored on every way out.
  GcCollectPoints gc_points(true);

  // The governor's look at the machine before a program is entered (the
  // no-panic contract, runtime/memory.cc).  Sampled, so a decode loop paying
  // it once per token pays a compare; what it catches is the process that is
  // ALREADY past a hard line -- refusing to start is the difference between
  // an error and a program that allocates its way into a wedge with no sync
  // point in reach.  `want` is 0 because a tape's peak is not knowable here:
  // its flushes carry the check from then on.
  try {
    governor_admit(0, MemWhere::kExecute);
  } catch (const std::exception& e) {
    return absl::ResourceExhaustedError(e.what());
  }
  gc_points.set(false);   // the arguments and the tape

  // XLA's donation contract is per CALL, not only per buffer: a caller that
  // hands the same buffer to a donated and to a plain position has asked for
  // an argument to be both consumed and read.  Every PjRtClient refuses that
  // (`f(donate(a), a)`), and this plugin used to accept it and delete the
  // buffer out from under the second use.  XLA's own bookkeeping is called
  // here, so the three messages are word for word the ones jax users see on
  // cpu/cuda/tpu.  "Donated" is what this execute CONSUMES
  // (`LoweredProgram::donated_parameters`), as it is for XLA:CPU's check: a
  // declared donor XLA's alias pass kept is read like any other argument, so
  // passing it twice is no clash there either.
  absl::flat_hash_map<const void*, std::pair<bool, int>> donation_clashes;
  donation_clashes.reserve(argument_handles.size());
  const absl::flat_hash_set<int> donated(lowered_->donated_parameters.begin(),
                                         lowered_->donated_parameters.end());

  std::vector<mx::array> inputs;
  inputs.reserve(argument_handles.size());
  // ...and what each argument was when the run took it (`ArgEntry`).
  EntryRecord entry(argument_handles.size());
  // The donated arguments are this run's once taken (MetalBuffer
  // `donation_in_flight`): deleted after a run that succeeds (which disarms
  // this), the caller's again after one that fails or is refused -- which is
  // what this puts back, for every argument taken so far.
  struct DonationsInFlight {
    absl::Span<xla::PjRtBuffer* const> handles;
    const std::vector<ArgEntry>& entries;
    bool any = false;
    ~DonationsInFlight() {
      if (!any) return;
      for (size_t i = 0; i < entries.size(); i++)
        if (entries[i].donated)
          static_cast<const MetalBuffer*>(handles[i])
              ->set_donation_in_flight(false);
    }
  } in_flight{argument_handles, entry.list()};
  for (size_t i = 0; i < argument_handles.size(); i++) {
    xla::PjRtBuffer* handle = argument_handles[i];
    if (handle == nullptr || handle->client() != client_) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "metaljax-native: argument %d is not a buffer of this client", i));
    }
    // Safe without RTTI: this client hands out nothing but MetalBuffers, and
    // the client identity above is what says the buffer came from here.
    const auto* buffer = static_cast<const MetalBuffer*>(handle);
    if (!buffer->array().has_value()) {
      return absl::FailedPreconditionError(absl::StrFormat(
          "metaljax-native: argument %d has been deleted", i));
    }
    // A laid-out buffer whose physical bytes a pointer reader holds reads
    // its value back from them (MetalBuffer `physical_out`: a raw write must
    // reach the program, as on XLA:CPU).  One flag load on every other one.
    if (buffer->physical_out()) {
      absl::StatusOr<mx::array> logical = buffer->Logical();
      if (!logical.ok()) return logical.status();
    }
    const mx::array& a = *buffer->array();
    const ValueSpec& spec = lowered_->parameters[i];
    // The ELEMENT TYPE is checked as well as the storage, because several
    // wire types share one: an int1 buffer holds its value in an int8, as
    // int2/int4 do, so storage alone would let an s1[n] into an s8[n]
    // parameter.  (Into a pred one the int8-vs-bool storage catches it.)
    // XLA:CPU refuses such pairs only when their BYTE sizes differ -- n >= 2
    // after its sub-byte packing -- and runs an s1/s2/s4[1] buffer through
    // an s8[1] parameter as the packed byte; this checks the element type
    // outright.  A deliberate divergence, stricter than CPU and never
    // silent, on raw PJRT calls jax never makes (it checks avals first); the
    // same goes for the other byte-size coincidences CPU accepts -- s1[1]
    // into pred[], s1[2..8] into pred[1].  Tokens are exempt either way
    // round: jax hands a TOKEN parameter the empty pred array `kTokenShape`
    // describes, and a token this plugin returned is that same array under
    // a token shape.
    const xla::PrimitiveType given = handle->on_device_shape().element_type();
    const bool token = spec.type == xla::TOKEN || given == xla::TOKEN;
    // jnp.int1 / jnp.uint1 lower to the PREDICATE (metal_dtypes.cc
    // `wire_only`), so jax hands an s1/u1 buffer to a pred parameter.
    // XLA:CPU's argument check compares on-device BYTE SIZES, and it packs
    // int1 eight elements to a byte: an s1/u1 buffer of at most one element
    // is exactly the size of the pred one, so CPU runs it, reading the bit as
    // the predicate (that is how jnp.zeros/ones/full(..., int1) and a 0-d
    // numpy int1 argument work there -- the fill value is a 0-d int1
    // argument), and refuses two or more.  The same here: the bit is the
    // stored value's != 0.  (Which makes int1(-1).astype(int32) a 1 on both
    // backends -- the predicate's answer, not the int's: CPU's semantics,
    // copied on purpose; accepted by Oleg, 2026-11-03.)
    const bool int1_as_pred = spec.type == xla::PRED &&
                              (given == xla::S1 || given == xla::U1) &&
                              a.size() <= 1 && SameShape(a, spec);
    if (!int1_as_pred &&
        (a.dtype() != spec.dtype || !SameShape(a, spec) ||
         (!token && given != spec.type))) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "metaljax-native: argument %d is %s%s, the program expects %s", i,
          xla::primitive_util::LowercasePrimitiveTypeName(given),
          ShapeString(a), xla::ShapeUtil::HumanString(spec.shape())));
    }
    // The argument's LAYOUT is not compared with the parameter's: every
    // buffer holds its dense row-major LOGICAL value whatever layout it
    // reports (MetalBuffer::Physical), so any layout computes the same thing.
    // Matching layouts is jax's job and it does it before calling (a
    // mismatched array is relaid by a device_put first).
    const bool must_donate =
        donated.contains(static_cast<int>(i)) &&
        !options.non_donatable_input_indices.contains(static_cast<int>(i));
    RETURN_IF_ERROR(xla::TestBufferDonationClashes(
        handle, donation_clashes, must_donate, static_cast<int>(i),
        /*replica=*/0, /*partition=*/0));
    // ...and across calls: a buffer another execute is donating right now
    // (paused in a host callback, it yielded the lock) is that run's.
    // Donating it here too put both runs' outputs on its bytes
    // (logs/jax0120/viewalias/r4/dbldon-*.out); XLA:CPU deleted it at the
    // first call.
    if (must_donate && buffer->donation_in_flight()) {
      return absl::FailedPreconditionError(absl::StrFormat(
          "metaljax-native: argument %d is donated to an execute that is "
          "still running",
          i));
    }
    entry.list().push_back(EntryOf(a, must_donate));
    if (must_donate) {
      buffer->set_donation_in_flight(true);
      in_flight.any = true;
    }
    if (int1_as_pred) {
      // The one MLX work in this loop, and it is outside the run's own
      // exception mapping below: a refusal here (the governor's, or Metal's
      // resource limit) must come back as a status like one there, never
      // escape Execute -- XLA's C-API wrapper does not catch, and an escape
      // is std::terminate.
      try {
        mx::array bit = mx::not_equal(a, mx::zeros({}, a.dtype()));
        bit.eval();   // a settled input, like every other one a tape sees
        inputs.push_back(std::move(bit));
      } catch (const std::exception& e) {
        retire_after_throw("an argument's conversion");   // as RunOnce's below
        if (is_oom(e)) return absl::ResourceExhaustedError(e.what());
        if (IsMachineRefusal(e))   // metal_attempt.h, as RunOnce's below
          return absl::ResourceExhaustedError(absl::StrCat(
              "metaljax-native: ", name_, " argument ", i, ": ", e.what()));
        return absl::InternalError(absl::StrCat(
            "metaljax-native: ", name_, " argument ", i, ": ", e.what()));
      }
    } else {
      inputs.push_back(a);
    }
  }

  const int64_t t_args = kTiming ? timing_now_ns() : 0;

  // Which tape runs, and the packed weights it takes after the caller's own
  // arguments (P17).  The packs are INPUTS rather than constants: mx::compile
  // bakes a captured constant by value, and a repack would then never be seen.
  // A COPY of the pointer, not a reference to the member: a host callback in
  // this run yields the submission lock (runtime/host_callback.cc), and
  // another thread's `Tape` may retire `fused_` meanwhile -- the run in
  // progress must keep the tape it started on alive.
  const std::shared_ptr<const LoweredProgram> tape = Tape(inputs);
  for (const mx::array& pack : tape->packs) inputs.push_back(pack);
  const int64_t t_tape = kTiming ? timing_now_ns() : 0;
  gc_points.set(true);    // the run, its outputs' evaluation, the dealias
  int64_t t_run = 0, t_eval = 0, t_contig = 0;

  std::vector<mx::array> outs;
  const Stats before = g_stats;
  // The vendored MLX's dispatch accounting for the same window (debug only:
  // the snapshot is a handful of atomic loads, and nothing reads it
  // otherwise).
  const mx::metal::DispatchStats dispatch_before =
      kDebug ? mx::metal::dispatch_stats() : mx::metal::DispatchStats{};
  try {
    const std::vector<mx::array> kept =
        kVerifyCompile ? inputs : std::vector<mx::array>{};
    outs = tape->program->run(std::move(inputs));
    if (kTiming) t_run = timing_now_ns();
    // The half of the no-alias contract only a CALL can decide: an output the
    // lowering left uncopied because every argument it aliases is donated has
    // to be copied after all when this call takes the donation back
    // (`non_donatable_input_indices`).  Nothing to walk on the usual path --
    // jax passes the set empty, and a program that donates nothing has no
    // exemptions at all.
    if (!options.non_donatable_input_indices.empty()) {
      for (const auto& ex : tape->donated_output_aliases) {
        bool retracted = false;
        for (int a : ex.second)
          if (options.non_donatable_input_indices.contains(a)) {
            retracted = true;
            break;
          }
        if (retracted && ex.first >= 0 &&
            static_cast<size_t>(ex.first) < outs.size())
          outs[ex.first] = fresh_copy(outs[ex.first]);
      }
    }
    // P2 executes SYNCHRONOUSLY: correctness before pipelining.  Settling
    // here is what makes every buffer this returns honestly ready, and it is
    // the one thing to revisit first when the plugin is measured -- the Stage
    // 1 engine hands out lazy arrays and submits with async_eval instead.
    EvalRecovering(outs);
    if (kTiming) t_eval = timing_now_ns();
    // ...and MATERIALIZED.  A tape's output can be an MLX VIEW whose buffer is
    // smaller than the array says it is -- the plain case is a broadcast, which
    // comes back as 110 elements over a buffer of ONE (`strides=[0,0]`,
    // `data_size=1`).  That is fine inside MLX, which reads the strides, and it
    // is not fine as a PJRT buffer: this thing is handed to jax, kept, and
    // passed back as the ARGUMENT of the next executable, where its consumer
    // may be a kernel that reads it as dense memory.  `mx::scatter` under
    // `mx::compile` is one such consumer, and it silently dropped updates
    // (metaljax's tracked-open sparse `spdot_general` pair: the failure needed
    // one earlier program in the process to put such a buffer in jax's hands,
    // so it looked positional rather than structural).  `unsafe_buffer_pointer`
    // has the same stake -- P12 kept a settled view for it because a
    // re-gathered broadcast handed out a new address every call.
    //
    // The flags are only meaningful AFTER the eval above (M5c's `to_host`
    // reads them in the same order), and only the offenders pay.  It must be
    // `mx::contiguous` and not `fresh_copy`: the select `fresh_copy` builds
    // keeps the broadcast's strides, so it de-aliases (which is its job in
    // `Program::run`) without ever widening the buffer -- measured, the
    // `data_size` comes back 1.  `contiguous` is a pure re-layout, so bits
    // move unchanged and -0 and NaN payloads survive it.
    bool refreshed = false;
    for (mx::array& a : outs) {
      if (a.data_size() != a.size() || !a.flags().row_contiguous) {
        a = mx::contiguous(a);
        refreshed = true;
      }
    }
    if (refreshed) EvalRecovering(outs);
    // ...and OWNED: no output's bytes overlap a live argument's (live when
    // the run took it: `entry`), a pack's, a constant's the executable holds
    // or another output's, and a donated argument's bytes back one output
    // each (`DealiasOutputs`).  After the
    // materialization above, so what is compared is the storage jax will be
    // handed.  The copies are real allocations of known size, so the
    // governor admits them before they are made (the no-panic contract), like
    // the copies MetalBuffer makes; what MLX throws making them (Metal's
    // live-buffer cap) is caught below like any failure of the run.
    //
    // A refusal here comes AFTER the run -- after its host callbacks and
    // ordered effects (an io_callback's write, a print) -- and a caller that
    // retries runs them again; XLA:CPU allocates its results before it
    // executes, so its OOM never follows an effect.  Accepted: the
    // materialization eval above allocates after the run as well, the copy
    // is only refused at the governor's hard line, and admitting it there
    // unchecked would trade the no-panic contract for the ordering.
    {
      std::vector<size_t> copy;
      const int64_t bytes = DealiasOutputs(outs, entry.list(), *tape, &copy);
      if (!copy.empty()) {
        // What a retry at Metal's buffer cap copies from (CopyApart replaces
        // each output as it goes).  Only an execute that copies pays for it.
        std::vector<mx::array> sources;
        sources.reserve(copy.size());
        for (size_t j : copy) sources.push_back(outs[j]);
        std::optional<std::string> refused;
        bool at_cap = false;
        try {
          refused = governed_copy(bytes, MemWhere::kExecute,
                                  [&] { CopyApart(outs, copy); });
        } catch (const std::exception& e) {
          if (!is_resource_limit(e)) throw;
          at_cap = true;
        }
        if (at_cap) {
          // Outside the handler, as every recovery here is (program.cc
          // `run_recovering`).
          for (size_t k = 0; k < copy.size(); k++) outs[copy[k]] = sources[k];
          // The failed copies' leftovers committed before anything is freed
          // (program.h `retire_failed_eval`); the copies are rebuilt from
          // `sources`, evaluated before any of them, so a buffer that failed
          // anyway loses nothing read again.
          retire_failed_eval();
          debug_print("Metal buffer limit hit copying outputs apart; "
                      "collecting, clearing the cache and copying again");
          g_stats.limit_retries++;
          gc_collect();
          mx::clear_cache();
          refused = governed_copy(bytes, MemWhere::kExecute,
                                  [&] { CopyApart(outs, copy); });
        }
        if (refused) return absl::ResourceExhaustedError(*refused);
      }
    }
    if (kTiming) t_contig = timing_now_ns();
    // METALJAX_VERIFY_COMPILE=1: run the tape a SECOND time op by op and
    // compare.  The compiled path is the only place this plugin can be right
    // in one mode and wrong in the other, and a divergence is silent by
    // construction -- so the diagnostic that finds it lives here, next to the
    // one call that has both paths in reach.  Off by default and never taken
    // by a normal run; the sparse `spdot_general` pair was found with it.
    // Never for a program with host calls: the second walk would run its
    // callbacks again (program.h `host_callbacks_entered`).  That skips the
    // host-LAPACK programs too, which are pure and could be walked twice:
    // `has_host` does not tell the two kinds of host entry apart, and a
    // debug flag losing coverage of them is the cheaper side of that trade.
    if (kVerifyCompile && !tape->program->has_host()) {
      std::vector<mx::array> eager = tape->program->interpret(kept, false);
      mx::eval(eager);
      for (size_t j = 0; j < outs.size() && j < eager.size(); j++) {
        if (outs[j].shape() != eager[j].shape()) continue;
        mx::array d = mx::sum(mx::astype(
            mx::not_equal(mx::astype(outs[j], mx::float32),
                          mx::astype(eager[j], mx::float32)), mx::int32));
        mx::eval(d);
        if (d.item<int>() != 0) {
          std::fprintf(stderr,
                       "[metaljax-native] VERIFY %s result %zu: %d of %zu "
                       "elements differ between the compiled and the eager "
                       "walk\n",
                       name_.c_str(), j, d.item<int>(), (size_t)outs[j].size());
          if (kVerifyDump) {
            auto dump = [](const char* tag, const mx::array& a) {
              std::fprintf(stderr, "  %s %s ds=%zu rowc=%d: ", tag,
                           ShapeString(a).c_str(), (size_t)a.data_size(),
                           (int)a.flags().row_contiguous);
              mx::array f = mx::astype(mx::reshape(a, mx::Shape{-1}), mx::float32);
              mx::eval(f);
              for (int q = 0; q < f.size() && q < 60; q++)
                std::fprintf(stderr, "%g ", f.data<float>()[q]);
              std::fprintf(stderr, "\n");
            };
            for (const mx::array& in : kept) dump("in", in);
            dump("compiled", outs[j]);
            dump("eager", eager[j]);
          }
          std::fflush(stderr);
        }
      }
    }
  } catch (const std::exception& e) {
    // Whatever failed last -- a rung's final eval, a retried copy -- may have
    // left work encoded in this thread's open command buffer: committed
    // before the next eval on the stream (the caller's next call, a host
    // read) appends to it or a clear frees what it references (program.h
    // `retire_after_throw`).
    retire_after_throw("an execute");
    // A governor refusal is not an internal failure: it is the machine
    // saying no, and jax's users read the status code.  RESOURCE_EXHAUSTED
    // is what XLA's own backends raise for it (jax turns it into
    // `XlaRuntimeError: RESOURCE_EXHAUSTED: ...`), and the message names what
    // was needed, what was there and which variable moves the line.
    if (is_oom(e)) return absl::ResourceExhaustedError(e.what());
    // ...and so are MLX's own allocation failures when they survive the
    // runtime's clear-and-retry (program.cc `run_recovering`): Metal's
    // live-buffer limit (`is_resource_limit`) and an allocation the
    // allocator refused ("[malloc] Unable to allocate", a buffer over the
    // device's maximum) -- and a kernel object Metal would not make: the
    // shared event every MLX eval makes before its tape ("[Event::Event]
    // Failed to create Metal shared event."; a command queue too, though a
    // bound thread's run makes none).  The machine
    // saying no, not a bug: the one rule every entry point maps by
    // (metal_attempt.h `IsMachineRefusal`, which `Attempted` and the
    // compile's mapper use too).  Only the live-buffer limit is cleared and
    // retried by its text (`run_recovering`); what the ladders that retire a
    // compiled graph or a kernel do with the others, metal_attempt.h says.
    // Never a host callback's failure, whose text is the user's (program.h
    // `is_host_callback_error`).
    if (!is_host_callback_error(e) && IsMachineRefusal(e))
      return absl::ResourceExhaustedError(
          absl::StrCat("metaljax-native: ", name_, " failed: ", e.what()));
    return absl::InternalError(
        absl::StrCat("metaljax-native: ", name_, " failed: ", e.what()));
  }
  gc_points.set(false);   // what follows wraps and deletes MetalBuffers
  if (kDebug) {
    // ...and, LAST on the line (parsers read the fields before it as one
    // run), the memory governor's machine readings (memory.cc
    // `governor_sample`): the fast path admits inside a sample window
    // without one, so a program entry normally takes none -- and `new` is
    // how many brought a new copy of the kernel's rate-limited counters.
    std::fprintf(stderr,
                 "[metaljax-native] %s: %s %s gov_samples=%lld(+new %lld)\n",
                 name_.c_str(), StatsDelta(before, g_stats).c_str(),
                 DispatchDelta(dispatch_before, DispatchSnapshotSettled())
                     .c_str(),
                 static_cast<long long>(g_stats.mem_samples -
                                        before.mem_samples),
                 static_cast<long long>(g_stats.mem_samples_new -
                                        before.mem_samples_new));
    std::fflush(stderr);
  }

  if (outs.size() != tape->results.size()) {
    return absl::InternalError(absl::StrFormat(
        "metaljax-native: %s returned %d values, the module declares %d",
        name_, outs.size(), tape->results.size()));
  }
  std::vector<std::unique_ptr<xla::PjRtBuffer>> buffers;
  buffers.reserve(outs.size());
  for (size_t j = 0; j < outs.size(); j++) {
    const ValueSpec& spec = tape->results[j];
    // A mismatch here would be a lowering bug handing back the wrong bytes
    // under the right shape, which is the one failure mode this plugin must
    // never have: check it on every call rather than trusting the tape.
    if (outs[j].dtype() != spec.dtype || !SameShape(outs[j], spec)) {
      return absl::InternalError(absl::StrFormat(
          "metaljax-native: %s result %d came back as %s, the module declares "
          "%s",
          name_, j, ShapeString(outs[j]),
          xla::ShapeUtil::HumanString(spec.shape())));
    }
    buffers.push_back(std::make_unique<MetalBuffer>(
        client_, spec.host_memory ? host_memory_space_ : memory_space_, device_,
        spec.shape(), outs[j]));
  }

  // The donation contract (P13), collected only after a run that succeeded:
  // an argument this executable consumes (`donated_parameters`: the
  // `tf.aliasing_output` ones and the `jax.buffer_donor` ones XLA:CPU's alias
  // pass pairs with an output -- a donor it keeps stays the caller's, live
  // through the whole run and after, as on XLA:CPU) is the caller's to hand
  // over, and XLA's rule is that they may not touch it again.  Its storage
  // may now back ONE output, zero-copy (a donated identity, or a view or a
  // reduce fold of it: `DealiasOutputs`; a computed output never lands on
  // it, since the buffer holds its array through the run), and the buffer
  // itself is released -- deleted here, so a reuse raises, and storage no
  // output kept goes back to MLX's pool one execute earlier than the caller's
  // own reference would have freed it.  A run that fails leaves it the
  // caller's.  `non_donatable_input_indices` is the caller taking the promise
  // back for one call, and it wins: the arguments the entry record took as
  // donated are the consumed parameters this call did not take back.
  const std::vector<ArgEntry>& took = entry.list();
  for (size_t i = 0; i < took.size(); i++)
    if (took[i].donated && argument_handles[i] != nullptr)
      argument_handles[i]->Delete();
  in_flight.any = false;   // Delete cleared each flag with its buffer
  if (kTiming) {
    const int64_t t_end = timing_now_ns();
    std::fprintf(
        stderr,
        "[metaljax-timing] %s: lock=%lld args=%lld tape=%lld run=%lld "
        "(flushwait=%lld loopwait=%lld) eval=%lld contig=%lld wrap=%lld "
        "total=%lld us nargs=%zu\n",
        name_.c_str(), (t_lock - t_entry) / 1000, (t_args - t_lock) / 1000,
        (t_tape - t_args) / 1000, (t_run - t_tape) / 1000,
        (g_stats.flush_eval_ns - before.flush_eval_ns) / 1000,
        (g_stats.loop_eval_ns - before.loop_eval_ns) / 1000,
        (t_eval - t_run) / 1000, (t_contig - t_eval) / 1000,
        (t_end - t_contig) / 1000, (t_end - t_entry) / 1000,
        argument_handles.size());
    std::fflush(stderr);
  }
  return buffers;
}

absl::StatusOr<std::vector<std::vector<std::unique_ptr<xla::PjRtBuffer>>>>
MetalLoadedExecutable::Execute(
    absl::Span<const std::vector<xla::PjRtBuffer*>> argument_handles,
    const xla::ExecuteOptions& options,
    std::optional<std::vector<xla::Future<>>>& returned_futures) const {
  if (argument_handles.size() != 1) {
    return absl::UnimplementedError(absl::StrFormat(
        "metaljax-native: one device, got %d argument lists",
        argument_handles.size()));
  }
  ASSIGN_OR_RETURN(std::vector<std::unique_ptr<xla::PjRtBuffer>> buffers,
                   RunOnce(argument_handles[0], options));
  std::vector<std::vector<std::unique_ptr<xla::PjRtBuffer>>> result;
  result.push_back(std::move(buffers));
  if (returned_futures.has_value()) {
    // The run above already settled: the execution really is complete, so a
    // ready future is the truth and not a shortcut.
    returned_futures->clear();
    returned_futures->push_back(xla::Future<>(absl::OkStatus()));
  }
  return result;
}

absl::StatusOr<std::vector<std::unique_ptr<xla::PjRtBuffer>>>
MetalLoadedExecutable::ExecuteSharded(
    absl::Span<xla::PjRtBuffer* const> argument_handles,
    xla::PjRtDevice* device, const xla::ExecuteOptions& options,
    std::optional<xla::Future<>>& returned_future, bool fill_future) const {
  if (device != device_) {
    return absl::InvalidArgumentError(
        "metaljax-native: the executable is loaded on a different device.");
  }
  ASSIGN_OR_RETURN(std::vector<std::unique_ptr<xla::PjRtBuffer>> buffers,
                   RunOnce(argument_handles, options));
  if (fill_future) returned_future = xla::Future<>(absl::OkStatus());
  return buffers;
}

absl::StatusOr<std::vector<std::unique_ptr<xla::PjRtBuffer>>>
MetalLoadedExecutable::ExecutePortable(
    absl::Span<xla::PjRtBuffer* const> argument_handles,
    xla::PjRtDevice* device, const xla::ExecuteOptions& options,
    std::optional<xla::Future<>>& returned_future, bool fill_future) const {
  return ExecuteSharded(argument_handles, device, options, returned_future,
                        fill_future);
}

// --------------------------------------------------------------------------
// the metadata half (see the header: the C-API wrapper asks THIS object)
// --------------------------------------------------------------------------

absl::StatusOr<std::vector<xla::Shape>> MetalExecutable::GetOutputShapes()
    const {
  std::vector<xla::Shape> shapes;
  shapes.reserve(lowered_->results.size());
  for (const ValueSpec& spec : lowered_->results) shapes.push_back(spec.shape());
  // One program, whose result is the TUPLE of the function's results: that is
  // the shape XLA's own implementations read out of an HloModule, and what the
  // element-type and dimension queries below are consistent with.
  return std::vector<xla::Shape>{xla::ShapeUtil::MakeTupleShape(shapes)};
}

absl::StatusOr<std::vector<std::vector<xla::PrimitiveType>>>
MetalExecutable::GetOutputElementTypes() const {
  std::vector<xla::PrimitiveType> types;
  types.reserve(lowered_->results.size());
  for (const ValueSpec& spec : lowered_->results) types.push_back(spec.type);
  return std::vector<std::vector<xla::PrimitiveType>>{std::move(types)};
}

absl::StatusOr<std::vector<std::vector<xla::DimensionVector>>>
MetalExecutable::GetOutputDimensions() const {
  std::vector<xla::DimensionVector> dims;
  dims.reserve(lowered_->results.size());
  for (const ValueSpec& spec : lowered_->results)
    dims.push_back(xla::DimensionVector(spec.dims.begin(), spec.dims.end()));
  return std::vector<std::vector<xla::DimensionVector>>{std::move(dims)};
}

absl::StatusOr<absl::flat_hash_map<std::string, xla::PjRtValueType>>
MetalExecutable::GetCostAnalysis() const {
  auto bytes = [](const std::vector<ValueSpec>& specs) {
    int64_t total = 0;
    for (const ValueSpec& spec : specs)
      total += spec.element_count() *
               static_cast<int64_t>(spec.dtype.size());
    return total;
  };
  // FLOAT, every one of them: the C API carries a cost property as a float and
  // `PJRT_Executable_GetCostAnalysis` CHECKs the variant's alternative, so an
  // int64 here aborts the process inside jaxlib rather than raising.
  return absl::flat_hash_map<std::string, xla::PjRtValueType>{
      {"metaljax_tape_entries", static_cast<float>(lowered_->num_entries)},
      {"metaljax_argument_bytes",
       static_cast<float>(bytes(lowered_->parameters))},
      {"metaljax_result_bytes", static_cast<float>(bytes(lowered_->results))},
      {"metaljax_output_copies", static_cast<float>(lowered_->num_copies)},
      {"metaljax_compiled", lowered_->compiled ? 1.0f : 0.0f},
  };
}

namespace {

// The HLO view's entry layout is the executable's own I/O contract: each
// parameter's and result's layout as Get{Parameter,Output}Layouts report it,
// plus the host memory space (XLA's `S(5)`) for a pinned_host value.  The
// converter leaves the default layout everywhere -- it reads no
// `mhlo.layout_mode` or `mhlo.memory_kind` -- so without this the text view
// of a non-default executable would describe a different program.
void SetEntryLayouts(const std::vector<ValueSpec>& params,
                     const std::vector<ValueSpec>& results,
                     xla::HloModule& hlo) {
  auto spec_layout = [](const ValueSpec& spec) {
    xla::Layout layout =
        spec.layout.has_value()
            ? *spec.layout
            : xla::LayoutUtil::GetDefaultLayoutForShape(spec.shape());
    if (spec.host_memory) layout.set_memory_space(xla::Layout::kHostMemorySpace);
    return layout;
  };
  xla::ComputationLayout* entry = hlo.mutable_entry_computation_layout();
  for (size_t i = 0; i < params.size(); i++) {
    if (params[i].type == xla::TOKEN ||
        static_cast<int>(i) >= entry->parameter_count())
      continue;
    xla::ShapeLayout* p = entry->mutable_parameter_layout(i);
    if (p->shape().IsArray()) p->ResetLayout(spec_layout(params[i]));
  }
  xla::ShapeLayout* r = entry->mutable_result_layout();
  if (r->shape().IsTuple()) {
    if (r->shape().tuple_shapes().size() != results.size()) return;
    for (size_t j = 0; j < results.size(); j++) {
      if (results[j].type == xla::TOKEN ||
          !r->shape().tuple_shapes(j).IsArray())
        continue;
      r->ResetLayout(spec_layout(results[j]), {static_cast<int64_t>(j)});
    }
  } else if (results.size() == 1 && r->shape().IsArray() &&
             results[0].type != xla::TOKEN) {
    r->ResetLayout(spec_layout(results[0]));
  }
}

std::vector<std::shared_ptr<const xla::PjRtLayout>> SpecLayouts(
    const std::vector<ValueSpec>& specs) {
  // What the module asked for (`mhlo.layout_mode`, read by the lowering), and
  // dense row-major where it asked for nothing, "default" or "auto".  jax
  // compares these against the layouts it requested ("Unexpected XLA layout
  // override") and gives every non-default output array this layout, which
  // is also the layout the output BUFFER reports (`ValueSpec::shape`).
  std::vector<std::shared_ptr<const xla::PjRtLayout>> layouts;
  layouts.reserve(specs.size());
  for (const ValueSpec& spec : specs) {
    layouts.push_back(std::make_shared<xla::PjRtLayout>(
        spec.layout.has_value()
            ? *spec.layout
            : xla::LayoutUtil::GetDefaultLayoutForShape(spec.shape())));
  }
  return layouts;
}

// The jax name of the first constant element type in `module` that XLA's HLO
// exporter cannot spell, if any.
//
// That is float6_e2m3fn and float6_e3m2fn (at XLA d8679698), for two
// independent reasons, either of which kills the process instead of failing
// the conversion:
//  - `mhlo::CreateLiteralFromAttribute` (literal_exporter.cc) treats an f6
//    element as a whole byte -- XLA's bit width for F6 is sizeof() -- and reads
//    it through `DenseElementsAttr::getValues<tsl::float6_*>()`, which MLIR
//    refuses for a 6-bit element type (isValidIntOrFloat: 6 != 8), and the
//    exporter iterates the failed FailureOr anyway: a dense constant SIGSEGVs
//    there; a splat one reads its one value through it and dies at the
//    next point instead;
//  - `LiteralBase::Piece::WriteToProto` has no F6 case (literal.cc:2746,
//    LOG(FATAL) "Unhandled primitive type F6E2M3FN"), and an HLO constant is a
//    literal proto twice over: XlaBuilder::ConstantLiteral serializes it, and
//    so does PJRT's OptimizedProgram (ToProtoWithConfig) on the way to jaxlib.
// XLA:CPU compiles through the same exporter (MlirToXlaComputation) and dies
// the same way on these modules, so there is no text of its to match.
//
// Every ElementsAttr counts, not only `stablehlo.constant`'s: the exporter
// also builds literals from a custom call's `mhlo.literal`.
std::optional<std::string> UnexportableConstantType(mlir::ModuleOp module) {
  std::optional<std::string> found;
  module->walk([&](mlir::Operation* op) {
    for (const mlir::NamedAttribute& attr : op->getAttrs()) {
      auto elements = mlir::dyn_cast<mlir::ElementsAttr>(attr.getValue());
      if (!elements) continue;
      mlir::Type type = elements.getElementType();
      if (mlir::isa<mlir::Float6E2M3FNType>(type)) {
        found = "float6_e2m3fn";
      } else if (mlir::isa<mlir::Float6E3M2FNType>(type)) {
        found = "float6_e3m2fn";
      }
      if (found.has_value()) return mlir::WalkResult::interrupt();
    }
    return mlir::WalkResult::advance();
  });
  return found;
}

// `xla::ConvertStablehloToHlo`, in its two halves, with the module the HLO
// exporter is about to read checked in between (UnexportableConstantType).
// The check has to sit THERE, after XLA's own pre-export passes, not on the
// module as compiled: the optimizer among them folds constants, so a program
// holding no f6 constant at all -- `asarray(f32 constant).astype(f6)` -- has
// one by the time the exporter runs.
//
// The first half is ConvertStablehloToHlo's `StablehloToMhlo(module,
// /*run_canonicalizer=*/true)` (xla/hlo/translate/stablehlo.cc, anonymous
// there), pass for pass; the second is XLA's public converter with the
// optimizer OFF (ConvertStablehloWithManyArgsToHloProto), which repeats the
// list's unconditional part -- CHLO recomposition, symbol DCE, the two CHLO
// legalizations and constant sinking, no-ops on a module that has just been
// through them -- so the exporter sees exactly the module checked.  That holds
// as long as the unconditional part creates no constants; if an XLA bump
// moves a folding pass into it, the folded-f6 case of tests/test_hlo_text.py
// aborts.  Compare the list with stablehlo.cc at every XLA bump.  Then
// ConvertStablehloToHloInternal's tail: the module config from the proto plus
// the module's own attributes.
//
// The optimizer folds finite-only float types (f4e2m1fn, f6*) through APFloat,
// which has no NaN or Inf for them: a fold that produces one is UB upstream
// (it comes out 0 in this -c opt build), so for those corner values the text
// can differ from what the executable computes.
absl::StatusOr<std::unique_ptr<xla::HloModule>> ExportCheckedHloModule(
    mlir::ModuleOp module, bool* refused) {
  *refused = false;
  mlir::MLIRContext* context = module->getContext();
  {
    mlir::PassManager pm(context);
    // XLA verifies only in debug builds (tsl::kIsDebugBuild); this plugin
    // builds -c opt.
    pm.enableVerifier(false);
    pm.addNestedPass<mlir::func::FuncOp>(
        mlir::stablehlo_ext::createChloRecomposeOpsPass());
    pm.addPass(mlir::createSymbolDCEPass());
    // XLA 97b8433b passes options here (cosh/sinh kept as mhlo ops); the
    // second half below runs the same call, so mirror it exactly.
    pm.addNestedPass<mlir::func::FuncOp>(
        mlir::mhlo::createChloLegalizeToHighLevelMhloPass(
            mlir::mhlo::getDefaultChloToHighLevelMhloOptions()));
    pm.addNestedPass<mlir::func::FuncOp>(
        mlir::stablehlo::createChloLegalizeToStablehloPass());
    pm.addNestedPass<mlir::func::FuncOp>(
        mlir::stablehlo::createStablehloTargetIndependentOptimizationPass({
            /*assumeNoUndeclaredSideEffects=*/true,
        }));
    pm.addPass(mlir::stablehlo_ext::
                   createStablehloSanitizeDiscardableAttributesPass());
    pm.addNestedPass<mlir::func::FuncOp>(
        mlir::stablehlo_ext::createSinkConstantsToControlFlowPass());
    mlir::BaseScopedDiagnosticHandler diagnostic_handler(context);
    if (mlir::failed(pm.run(module))) return diagnostic_handler.ConsumeStatus();
  }
  if (std::optional<std::string> type = UnexportableConstantType(module)) {
    *refused = true;
    return absl::UnimplementedError(absl::StrCat(
        "it holds a ", *type,
        " constant, which XLA's HLO literals cannot encode (the exporter and "
        "the literal proto have no ", *type,
        " path; XLA:CPU aborts on the same module)"));
  }
  xla::HloProto hlo_proto;
  ABSL_RETURN_IF_ERROR(xla::ConvertStablehloWithManyArgsToHloProto(
      module, &hlo_proto, /*use_tuple_args=*/false));
  const xla::HloModuleProto& module_proto = hlo_proto.hlo_module();
  ABSL_ASSIGN_OR_RETURN(xla::HloModuleConfig config,
                        xla::HloModule::CreateModuleConfigFromProto(
                            module_proto, xla::GetDebugOptionsFromFlags()));
  mlir::mhlo::ExportHloModuleConfig(config, module);
  return xla::HloModule::CreateFromProto(module_proto, config);
}

}  // namespace

absl::StatusOr<std::vector<std::shared_ptr<const xla::PjRtLayout>>>
MetalExecutable::GetParameterLayouts() const {
  return SpecLayouts(lowered_->parameters);
}

absl::StatusOr<std::vector<std::shared_ptr<const xla::PjRtLayout>>>
MetalExecutable::GetOutputLayouts() const {
  return SpecLayouts(lowered_->results);
}

absl::StatusOr<std::vector<std::shared_ptr<xla::HloModule>>>
MetalExecutable::GetHloModules() const {
  std::lock_guard<std::mutex> lock(hlo_mu_);
  if (hlo_ == nullptr) {
    if (lowered_->stablehlo.empty()) {
      return absl::UnimplementedError(
          "metaljax-native: this executable kept no program text.");
    }
    mlir::MLIRContext context;
    absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> module =
        xla::ParseMlirModuleString(lowered_->stablehlo, context);
    if (!module.ok()) {
      return absl::UnimplementedError(absl::StrCat(
          "metaljax-native: cannot re-read this executable's program: ",
          module.status().message()));
    }
    bool refused = false;
    absl::StatusOr<std::unique_ptr<xla::HloModule>> hlo =
        ExportCheckedHloModule(**module, &refused);
    if (!hlo.ok() && !refused) {
      // Shardy ops (`sdy.sharding_constraint`, which jax 0.12 puts into
      // single-device programs too) have no HLO form; XLA's own compile
      // exports them first (mlir_to_hlo.cc MlirToXlaComputation).  Only on
      // this retry, because the plain conversion suffices for most programs
      // and the export pipeline costs ~15us per op.  (jaxlib no longer asks
      // for this module at compile time: the shardings it used to derive
      // from it are answered through the Shardings extension,
      // metal_c_pjrt.cc -- this runs when a caller asks for the program
      // itself, OptimizedProgram: `compiled.as_text()`.)
      // Re-read, since the failed conversion may have left the module half
      // legalized.  (Not after a refused constant: exporting Shardy cannot
      // change a constant's type, so that answer is final.  A refusal on the
      // retry replaces the Shardy error, since it names the real reason.)
      mlir::MLIRContext retry_context;
      absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> fresh =
          xla::ParseMlirModuleString(lowered_->stablehlo, retry_context);
      absl::Status exported =
          fresh.ok() ? xla::ExportShardyForHloRoundTrip(**fresh)
                     : fresh.status();
      if (exported.ok()) {
        absl::StatusOr<std::unique_ptr<xla::HloModule>> again =
            ExportCheckedHloModule(**fresh, &refused);
        if (again.ok() || refused) hlo = std::move(again);
      }
    }
    if (!hlo.ok()) {
      return absl::UnimplementedError(absl::StrCat(
          "metaljax-native: this executable's program has no HLO form: ",
          hlo.status().message()));
    }
    SetEntryLayouts(lowered_->parameters, lowered_->results, **hlo);
    // XLA:CPU's compiled module carries the buffer donors its alias pass
    // paired with an output as input/output ALIASES (and no longer as
    // donors); so does this one (`LoweredProgram::donor_aliases`), so
    // `compiled.as_text()` names the same donation on both backends.
    xla::HloModule& exported = **hlo;
    for (const auto& [param, out] : lowered_->donor_aliases) {
      const xla::ShapeIndex index = exported.result_shape().IsTuple()
                                        ? xla::ShapeIndex{out}
                                        : xla::ShapeIndex{};
      if (exported.input_output_alias_config()
              .SetUpAlias(index, param, xla::ShapeIndex{})
              .ok())
        exported.buffer_donor_config()
            .RemoveBufferDonor(param, xla::ShapeIndex{})
            .IgnoreError();
    }
    // The lowering inlines every call it meets (a callee is lowered in place
    // at each call site), so the text says what runs only once the calls are
    // inlined here too -- XLA's own call inliner, default policy: what
    // XLA:CPU's early inlining does, keeping the calls jax marks
    // `inlineable = "xla_late"` as XLA:CPU keeps them.  Whenever it inlined
    // something it also runs HloDCE (call_inliner.cc).  The text grows with
    // the inlined program (fan^depth for nested jits).  Text only: nothing
    // executes this module.  Each inlining preserves the program, so a
    // failure part-way leaves a correct, less-inlined text.
    xla::CallInliner().Run(&exported).IgnoreError();
    hlo_ = std::shared_ptr<xla::HloModule>(std::move(*hlo));
  }
  return std::vector<std::shared_ptr<xla::HloModule>>{hlo_};
}

absl::StatusOr<std::vector<std::vector<absl::string_view>>>
MetalExecutable::GetParameterMemoryKinds() const {
  std::vector<absl::string_view> kinds;
  kinds.reserve(lowered_->parameters.size());
  for (const ValueSpec& spec : lowered_->parameters)
    kinds.push_back(spec.host_memory ? kHostMemoryKind : kMemoryKind);
  return std::vector<std::vector<absl::string_view>>{std::move(kinds)};
}

absl::StatusOr<std::vector<std::vector<absl::string_view>>>
MetalExecutable::GetOutputMemoryKinds() const {
  // What the MODULE asked for, per result, which is what jax turns into the
  // output shardings' `memory_kind`.  One unified pool underneath, so the
  // answer is metadata -- but it is the caller's own annotation coming back,
  // rather than "device" for everything.
  std::vector<absl::string_view> kinds;
  kinds.reserve(lowered_->results.size());
  for (const ValueSpec& spec : lowered_->results)
    kinds.push_back(spec.host_memory ? kHostMemoryKind : kMemoryKind);
  return std::vector<std::vector<absl::string_view>>{std::move(kinds)};
}

namespace {

// The LC_UUID of the Mach-O image holding this function: the plugin dylib (or
// a test binary that links the plugin statically).  "none" if dyld cannot say.
std::string ThisImageUuid() {
  Dl_info info{};
  if (dladdr(reinterpret_cast<const void*>(&ThisImageUuid), &info) == 0 ||
      info.dli_fbase == nullptr)
    return "none";
  const auto* header = static_cast<const mach_header_64*>(info.dli_fbase);
  if (header->magic != MH_MAGIC_64) return "none";
  const auto* cmd = reinterpret_cast<const load_command*>(header + 1);
  for (uint32_t i = 0; i < header->ncmds; i++) {
    if (cmd->cmd == LC_UUID) {
      const auto* u = reinterpret_cast<const uuid_command*>(cmd);
      std::string out;
      for (int b = 0; b < 16; b++) {
        absl::StrAppendFormat(&out, "%02X", u->uuid[b]);
        if (b == 3 || b == 5 || b == 7 || b == 9) out += "-";
      }
      return out;
    }
    cmd = reinterpret_cast<const load_command*>(
        reinterpret_cast<const char*>(cmd) + cmd->cmdsize);
  }
  return "none";
}

}  // namespace

// Custom-call targets whose backend_config binds something of THIS process:
// the loader's `metaljax_callback` (an index into its callback registry,
// metal_lowering.cc kCallbackTarget), and jax's own python-callback targets
// (jax/_src/callback.py, jaxlib), should one ever reach this plugin.
bool IsProcessLocalTarget(absl::string_view target) {
  static constexpr absl::string_view kTargets[] = {
      "metaljax_callback",
      "xla_python_cpu_callback",
      "xla_python_gpu_callback",
      "xla_ffi_python_cpu_callback",
      "xla_ffi_python_gpu_callback",
      "xla_ffi_partitioned_python_cpu_callback",
      "xla_ffi_partitioned_python_gpu_callback",
      "xla_buffer_python_cpu_callback",
      "xla_buffer_python_gpu_callback",
      "xla_buffer_python_gpu_callback_cmd_buffer",
  };
  for (absl::string_view t : kTargets)
    if (target == t) return true;
  return false;
}

std::string ProcessLocalCustomCall(mlir::ModuleOp module) {
  std::string bound;
  module->walk([&bound](mlir::Operation* op) {
    if (op->getName().getStringRef() != "stablehlo.custom_call")
      return mlir::WalkResult::advance();
    auto target = op->getAttrOfType<mlir::StringAttr>("call_target_name");
    if (target && IsProcessLocalTarget(target.getValue())) {
      bound = target.getValue().str();
      return mlir::WalkResult::interrupt();
    }
    return mlir::WalkResult::advance();
  });
  return bound;
}

namespace {

// One stored layout against the program value it is for: an array shape (no
// tuple, no nested shape) with at most `rank` dims, dynamic-dim flags and
// minor_to_major entries, and none of the layout parts the compile refuses
// anyway (DensePermutationLayout: no tiles, split configs or physical
// shape).  Checked on the proto, before xla::Shape::FromProto builds
// anything from it.
absl::Status CheckStoredLayout(const xla::ShapeProto& shape, int64_t rank,
                               absl::string_view what) {
  auto refuse = [&](absl::string_view why) {
    return absl::DataLossError(absl::StrCat(
        kLoadRefused, "its compile options give ", what, " (rank ", rank,
        ") ", why));
  };
  if (shape.element_type() == xla::TUPLE || shape.tuple_shapes_size() > 0)
    return refuse("a tuple layout");
  if (shape.dimensions_size() > rank ||
      shape.is_dynamic_dimension_size() > rank) {
    return refuse(absl::StrCat("a layout of ", shape.dimensions_size(),
                               " dims"));
  }
  if (shape.has_layout()) {
    const xla::LayoutProto& layout = shape.layout();
    if (layout.minor_to_major_size() > rank ||
        layout.dim_level_types_size() > rank ||
        layout.dim_unique_size() > rank || layout.dim_ordered_size() > rank) {
      return refuse(absl::StrCat("a layout of ", layout.minor_to_major_size(),
                                 " minor_to_major entries (or more "
                                 "per-dim entries than dims)"));
    }
    if (layout.tiles_size() > 0 || layout.split_configs_size() > 0 ||
        layout.has_physical_shape()) {
      return refuse("a tiled, split or physical-shape layout");
    }
  }
  return absl::OkStatus();
}

}  // namespace

// The ranks of @main's arguments and results: what the stored layouts must
// describe.  A token (or anything unranked) counts as rank 0.
absl::StatusOr<ProgramRanks> MainRanks(mlir::ModuleOp module) {
  auto main = module.lookupSymbol<mlir::func::FuncOp>("main");
  if (!main) {
    return absl::DataLossError(
        absl::StrCat(kLoadRefused, "its program has no @main"));
  }
  auto rank = [](mlir::Type type) -> int64_t {
    auto ranked = mlir::dyn_cast<mlir::RankedTensorType>(type);
    return ranked ? ranked.getRank() : 0;
  };
  ProgramRanks ranks;
  for (mlir::Type t : main.getFunctionType().getInputs())
    ranks.arguments.push_back(rank(t));
  for (mlir::Type t : main.getFunctionType().getResults())
    ranks.results.push_back(rank(t));
  return ranks;
}

// The stored compile options, checked against the program and cut down to
// what this plugin honours BEFORE xla::CompileOptions::FromProto sees them.
// FromProto allocates from declared sizes before validating them --
// DeviceAssignment::Deserialize zero-fills replica_count x computation_count
// first (xla/service/device_assignment.cc), so 13 bytes asked for 1.6 GiB --
// and builds an xla::Shape for every layout it is given (a crafted 1 MiB
// options region of empty result-layout tuple elements once loaded and
// pinned ~400 MB).  So, in order:
//   * the bytes are bounded by the program (StoredOptionsBudget), before
//     protobuf's parse, which allocates a message per repeated element;
//   * no replica, partition or device assignment but 1 x 1;
//   * the layouts are checked STRUCTURALLY against @main: no argument
//     layouts or exactly one per argument; a result layout only with argument
//     layouts (the compile ignores it otherwise, ApplyCompileOptionLayouts),
//     and then one shape or a tuple of exactly one per result; every shape
//     an array of AT MOST its value's rank (CheckStoredLayout: a bound on
//     what FromProto builds; the compile then requires exactly the value's
//     element type and dims, ApplyCompileOptionLayouts);
//   * only the honoured fields are copied on: argument_layouts,
//     result_layout, num_replicas, num_partitions, env_option_overrides --
//     what a serialize writes (SerializeExecutable).  Anything else is
//     dropped unread.
// The same function judges a blob at save (SerializeUnguarded) and at load.
absl::StatusOr<xla::CompileOptionsProto> HonouredOptions(
    absl::string_view bytes, const ProgramRanks& ranks) {
  // The codec's cap too (DecodeExecutable checks it first at load), so the
  // limit a refusal names is the one that holds.
  const uint64_t budget = std::min(StoredOptionsBudget(ranks), kMaxOptions);
  if (bytes.size() > budget) {
    return absl::DataLossError(absl::StrCat(
        kLoadRefused, "its compile options are ", bytes.size(),
        " bytes; a serialized executable holds at most ", budget,
        " for this program (64 KiB plus 256 bytes per argument and result "
        "and 32 per dimension, 1 MiB at most: ",
        ranks.arguments.size(), " arguments, ", ranks.results.size(),
        " results)"));
  }
  xla::CompileOptionsProto stored;
  // The size fits an int: the budget is far below 2 GiB.
  if (!stored.ParseFromArray(bytes.data(), static_cast<int>(bytes.size()))) {
    return absl::DataLossError(
        absl::StrCat(kLoadRefused, "its compile options do not parse"));
  }
  const xla::ExecutableBuildOptionsProto& build =
      stored.executable_build_options();
  bool one = build.num_replicas() == 1 && build.num_partitions() == 1;
  if (build.has_device_assignment()) {
    const xla::DeviceAssignmentProto& da = build.device_assignment();
    one = one && da.replica_count() <= 1 && da.computation_count() <= 1 &&
          da.computation_devices_size() <= 1;
    for (const auto& comp : da.computation_devices())
      one = one && comp.replica_device_ids_size() <= 1;
  }
  if (!one) {
    return absl::DataLossError(absl::StrCat(
        kLoadRefused, "its compile options ask for ", build.num_replicas(),
        " replicas x ", build.num_partitions(), " partitions",
        build.has_device_assignment()
            ? absl::StrCat(" and a device assignment of ",
                           build.device_assignment().replica_count(), " x ",
                           build.device_assignment().computation_count())
            : "",
        "; a serialize writes exactly 1 x 1 and no assignment"));
  }
  const int args = stored.argument_layouts_size();
  if (args != 0 && args != static_cast<int>(ranks.arguments.size())) {
    return absl::DataLossError(absl::StrCat(
        kLoadRefused, "its compile options give ", args,
        " argument layouts; the program has ", ranks.arguments.size(),
        " arguments"));
  }
  for (int i = 0; i < args; i++) {
    RETURN_IF_ERROR(CheckStoredLayout(stored.argument_layouts(i),
                                      ranks.arguments[i],
                                      absl::StrCat("argument ", i)));
  }
  const bool keep_result = args > 0 && build.has_result_layout();
  if (keep_result) {
    const xla::ShapeProto& result = build.result_layout();
    if (result.element_type() == xla::TUPLE) {
      if (result.tuple_shapes_size() !=
          static_cast<int>(ranks.results.size())) {
        return absl::DataLossError(absl::StrCat(
            kLoadRefused, "its compile options give a result layout of ",
            result.tuple_shapes_size(), " elements; the program has ",
            ranks.results.size(), " results"));
      }
      if (result.dimensions_size() > 0 || result.has_layout()) {
        return absl::DataLossError(absl::StrCat(
            kLoadRefused,
            "its compile options give a result tuple with dims or a layout"));
      }
      for (int j = 0; j < result.tuple_shapes_size(); j++) {
        RETURN_IF_ERROR(CheckStoredLayout(result.tuple_shapes(j),
                                          ranks.results[j],
                                          absl::StrCat("result ", j)));
      }
    } else {
      if (ranks.results.size() != 1) {
        return absl::DataLossError(absl::StrCat(
            kLoadRefused, "its compile options give one result layout; the "
            "program has ", ranks.results.size(), " results"));
      }
      RETURN_IF_ERROR(CheckStoredLayout(result, ranks.results[0], "result 0"));
    }
  }
  xla::CompileOptionsProto honoured;
  *honoured.mutable_argument_layouts() = stored.argument_layouts();
  *honoured.mutable_env_option_overrides() = stored.env_option_overrides();
  xla::ExecutableBuildOptionsProto* out =
      honoured.mutable_executable_build_options();
  out->set_device_ordinal(-1);
  out->set_num_replicas(1);
  out->set_num_partitions(1);
  if (keep_result) *out->mutable_result_layout() = build.result_layout();
  return honoured;
}

const std::string& SerializationIdentity() {
  static const std::string* identity = [] {
    return new std::string(absl::StrCat(
        "metaljax-native plugin=", ThisImageUuid(),
        " stablehlo=", mlir::vhlo::Version::getCurrentVersion().toString(),
        " pjrt-c-api=", PJRT_API_MAJOR, ".", PJRT_API_MINOR));
  }();
  return *identity;
}

std::string BoundarySignature(const LoweredProgram& lowered) {
  std::string out;
  auto spec = [&out](absl::string_view what, size_t i, const ValueSpec& v) {
    absl::StrAppend(&out, what, " ", i, ": ",
                    xla::primitive_util::LowercasePrimitiveTypeName(v.type),
                    "[", absl::StrJoin(v.dims, ","), "]",
                    v.host_memory ? " pinned_host" : "");
    if (v.layout.has_value()) absl::StrAppend(&out, " ", v.layout->ToString());
    out += "\n";
  };
  for (size_t i = 0; i < lowered.parameters.size(); i++)
    spec("in", i, lowered.parameters[i]);
  for (size_t i = 0; i < lowered.results.size(); i++)
    spec("out", i, lowered.results[i]);
  absl::StrAppend(&out, "donated: ",
                  absl::StrJoin(lowered.donated_parameters, ","), "\n");
  absl::StrAppend(&out, "aliases:");
  for (const auto& [param, result] : lowered.donor_aliases)
    absl::StrAppend(&out, " ", param, "->", result);
  out += "\n";
  return out;
}

absl::StatusOr<std::string> MetalExecutable::SerializeExecutable() const {
  // Nothing thrown here may cross the C API (the wrapper does not catch): an
  // allocation failure while the blob is built is RESOURCE_EXHAUSTED, any
  // other throw INTERNAL.
  try {
    return SerializeUnguarded();
  } catch (const std::bad_alloc&) {
    return absl::ResourceExhaustedError(
        "metaljax: out of host memory while serializing this executable");
  } catch (const std::exception& e) {
    return absl::InternalError(absl::StrCat(
        "metaljax: serializing this executable threw: ", e.what()));
  } catch (...) {
    return absl::InternalError("metaljax: serializing this executable threw");
  }
}

namespace {

// A save that a load would refuse: the load's own reason, as the save's.
absl::Status SaveRefused(const absl::Status& load) {
  absl::string_view why = load.message();
  absl::ConsumePrefix(&why, kLoadRefused);
  return absl::FailedPreconditionError(
      absl::StrCat("metaljax: this executable cannot be serialized: ", why));
}

}  // namespace

absl::StatusOr<std::string> MetalExecutable::SerializeUnguarded() const {
  if (lowered_->stablehlo.empty()) {
    return absl::FailedPreconditionError(
        "metaljax: this executable kept no program to serialize (writing its "
        "module as bytecode failed at compile)");
  }
  // The module is read back from the kept bytecode (the compile's own module
  // is long gone) -- the bytes a blob stores, judged as a load judges them.
  // Only a serialize pays this, never a compile.
  mlir::MLIRContext context;
  absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> module =
      xla::ParseMlirModuleString(lowered_->stablehlo, context);
  if (!module.ok()) {
    return absl::InternalError(absl::StrCat(
        "metaljax: cannot re-read this executable's program to serialize "
        "it: ",
        module.status().message()));
  }
  // A host callback binds this process: refused, by name (the load refuses
  // it with the same predicate).
  if (const std::string bound = ProcessLocalCustomCall(**module);
      !bound.empty()) {
    return absl::FailedPreconditionError(absl::StrCat(
        "metaljax: a program with a host callback (custom call '", bound,
        "') cannot be serialized: the callback is bound by an index into "
        "this process's callback registry, which a load in another process "
        "could resolve to an unrelated function"));
  }
  // Only what the compile honours (MetalClient::CompileModule and
  // ApplyCompileOptionLayouts read nothing else): the argument and result
  // layouts, the replica and partition counts, and the option overrides
  // (validated against XLA's flag registry at load as at compile).  No
  // device assignment, no debug options, no environments: a load rebuilds
  // nothing it would not read (HonouredOptions cuts stored options down to
  // the same list before XLA's FromProto).
  // The result layout only with argument layouts: without them the compile
  // ignores it (ApplyCompileOptionLayouts, XLA:CPU's rule) and a load drops
  // it, so serialize(load(blob)) writes the same bytes.
  // A token's layout is written as the token shape, whatever the caller
  // gave: the compile ignores a token's layout (ApplyCompileOptionLayouts
  // returns before looking at it), and a load refuses an array layout on a
  // rank-0 value.
  // Two fields XLA's wrapper fills are dropped deliberately:
  // compile_portable_executable (a portable executable is one without a
  // device assignment; this plugin has one device and IFRT binds the
  // loaded executable to the devices the load names) and
  // parameter_is_tupled_arguments (jax never sets it, and the compile does
  // not read it: arguments are main's parameters as given).  Neither changes
  // what the compile does, so neither changes what a load compiles.
  xla::CompileOptions honoured;
  honoured.argument_layouts = options_.argument_layouts;
  honoured.env_option_overrides = options_.env_option_overrides;
  honoured.executable_build_options.set_num_replicas(
      options_.executable_build_options.num_replicas());
  honoured.executable_build_options.set_num_partitions(
      options_.executable_build_options.num_partitions());
  auto is_token = [](const std::vector<ValueSpec>& specs, size_t i) {
    return i < specs.size() && specs[i].type == xla::TOKEN;
  };
  const xla::Shape* result =
      options_.executable_build_options.result_layout();
  if (honoured.argument_layouts.has_value() &&
      !honoured.argument_layouts->empty()) {
    std::vector<xla::Shape>& args = *honoured.argument_layouts;
    for (size_t i = 0; i < args.size(); i++)
      if (is_token(lowered_->parameters, i))
        args[i] = xla::ShapeUtil::MakeTokenShape();
    if (result != nullptr) {
      xla::Shape written = *result;
      if (written.IsTuple()) {
        for (size_t j = 0; j < written.tuple_shapes().size(); j++)
          if (is_token(lowered_->results, j))
            *written.mutable_tuple_shapes(j) = xla::ShapeUtil::MakeTokenShape();
      } else if (lowered_->results.size() == 1 &&
                 is_token(lowered_->results, 0)) {
        written = xla::ShapeUtil::MakeTokenShape();
      }
      honoured.executable_build_options.set_result_layout(written);
    }
  }
  ASSIGN_OR_RETURN(xla::CompileOptionsProto proto, honoured.ToProto());
  std::string options;
  if (!tsl::SerializeToStringDeterministic(proto, &options)) {
    return absl::InternalError(
        "metaljax: cannot serialize this executable's compile options");
  }
  // What a load would accept, decided by the load's own code (MainRanks,
  // HonouredOptions and FromProto here; DecodeExecutable once the blob
  // exists): a save never writes what a load refuses.
  {
    absl::StatusOr<ProgramRanks> ranks = MainRanks(**module);
    if (!ranks.ok()) return SaveRefused(ranks.status());
    absl::StatusOr<xla::CompileOptionsProto> loaded =
        HonouredOptions(options, *ranks);
    if (!loaded.ok()) return SaveRefused(loaded.status());
    absl::StatusOr<xla::CompileOptions> from =
        xla::CompileOptions::FromProto(*loaded);
    if (!from.ok()) return SaveRefused(from.status());
  }
  const std::string& identity = SerializationIdentity();
  const std::string signature = BoundarySignature(*lowered_);
  const int64_t bytes = static_cast<int64_t>(
      kSerializedHeader + identity.size() + options.size() +
      lowered_->stablehlo.size() + signature.size());
  std::string blob;
  // A large blob is admitted by the memory governor first: the blob, and the
  // copy the C API wrapper hands jaxlib (which makes more of its own, outside
  // what this plugin can see).  Small ones are host strings like any other.
  // The governor is entered as every caller enters it: bound, under the
  // submission lock (runtime/memory.cc, THE STREAM).
  // Every admitted byte reaches governor_resident once it exists
  // (runtime/program.h governed_copy, whose pattern this is).
  if (bytes >= (int64_t{64} << 20)) {
    RETURN_IF_ERROR(BindThread());
    SubmissionGuard submission = SubmissionLock();
    std::optional<std::string> refused =
        governed_copy(2 * bytes, MemWhere::kCopy, [&] {
          blob = EncodeExecutable(identity, options, lowered_->stablehlo,
                                  signature);
        });
    if (refused.has_value()) return absl::ResourceExhaustedError(*refused);
  } else {
    blob = EncodeExecutable(identity, options, lowered_->stablehlo, signature);
  }
  // The codec's checks on the finished bytes (caps, CRC, bytecode magic,
  // printable signature, identity), as a load runs them.
  if (absl::StatusOr<SerializedParts> parts =
          DecodeExecutable(blob, identity);
      !parts.ok()) {
    return SaveRefused(parts.status());
  }
  return blob;
}

}  // namespace metaljax
