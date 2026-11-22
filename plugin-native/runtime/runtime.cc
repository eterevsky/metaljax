// metaljax native engine — the runtime disciplines.
//
// Every cadence here has a crash or a corruption story behind it, and every
// NUMBER behind it belongs to Python (config.cc copies them in): what lives
// in this file is the mechanism -- when a replay blocks, what it evaluates,
// when it hands buffers back to the OS, and how it recovers from Metal's
// live-buffer limit. Stage 1's src/metaljax/interpreter.py and ops/control.py
// (deleted 0.11.6, ef5774d) owned the comments that explained the values
// themselves.

#include "program.h"

#include <chrono>
#include <string>
#include <thread>
#include <vector>

#include <algorithm>
#include <cstdio>

#include <mach/mach.h>       // phys_footprint: the guard's own metric
#include <mach/task_info.h>

#include <mlx/allocator.h>   // trim_cache pokes the allocator directly

namespace metaljax {

namespace {

// The op-unit budget the loop cadence below spends.
int64_t g_flushed_cost = 0;

// The byte budget the ingest cadence below spends (see `ingest_account`).
int64_t g_ingested_since_clear = 0;

}  // namespace

bool is_resource_limit(const std::exception& e) {
  // A host callback's text is the user's, not Metal's (program.h).
  if (is_host_callback_error(e)) return false;
  return std::string(e.what()).find("Resource limit") != std::string::npos;
}

namespace {
constexpr const char kCapPoisoned[] =
    "a command buffer failed at Metal's live-buffer cap";
}  // namespace

bool is_cap_poisoned(const std::exception& e) {
  if (is_host_callback_error(e)) return false;
  return std::string(e.what()).find(kCapPoisoned) != std::string::npos;
}

void throw_cap_poisoned(const char* where) {
  // "Resource limit" in the text: the tape's ladder (program.cc
  // `run_recovering`) reruns the program from its inputs on it, and the PJRT
  // boundary maps it to RESOURCE_EXHAUSTED, like the allocator's own refusal.
  throw std::runtime_error(
      std::string("[metal::malloc] Resource limit: ") + kCapPoisoned +
      " (in " + where + "); the values it computed are lost");
}

int64_t timing_now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

mx::metal::DispatchStats DispatchSnapshotSettled() {
  mx::metal::DispatchStats s = mx::metal::dispatch_stats();
  const int64_t t0 = timing_now_ns();
  while (s.completed_command_buffers < s.command_buffers &&
         timing_now_ns() - t0 < 5'000'000) {
    std::this_thread::sleep_for(std::chrono::microseconds(20));
    s = mx::metal::dispatch_stats();
  }
  return s;
}

std::string DispatchDelta(const mx::metal::DispatchStats& a,
                          const mx::metal::DispatchStats& b, int64_t steps) {
  const unsigned long long dispatches = b.dispatches - a.dispatches;
  const unsigned long long cbufs = b.command_buffers - a.command_buffers;
  const unsigned long long empty =
      b.empty_command_buffers - a.empty_command_buffers;
  // What the completion handlers had booked by the second snapshot; the
  // buffers still in flight are `pending`, and their GPU time is not here.
  const unsigned long long pending =
      b.command_buffers - b.completed_command_buffers;
  const double wall_ms = static_cast<double>(b.now_ns - a.now_ns) * 1e-6;
  // `span` merges overlapping buffers, so wall - span is the device's idle
  // time in the window; `sum` is the plain per-buffer total (equal unless
  // two queues overlapped); `gap` the idle between consecutive buffers;
  // `queue` the total commit-to-GPU-start latency.
  const double busy_ms = static_cast<double>(b.gpu_span_ns - a.gpu_span_ns) * 1e-6;
  const double sum_ms = static_cast<double>(b.gpu_busy_ns - a.gpu_busy_ns) * 1e-6;
  const double gap_ms = static_cast<double>(b.gpu_gap_ns - a.gpu_gap_ns) * 1e-6;
  const double queue_ms = static_cast<double>(b.queue_ns - a.queue_ns) * 1e-6;
  const double idle_ms = std::max(wall_ms - busy_ms, 0.0);
  // Slice updates that wrote into their operand's buffer vs copied it
  // first (the KV in-place rewrite's donation, metal_lowering.cc kv::).
  const unsigned long long kv_donated =
      b.slice_update_donated - a.slice_update_donated;
  const unsigned long long kv_copied =
      b.slice_update_copied - a.slice_update_copied;
  char buf[640];
  int n = std::snprintf(
      buf, sizeof buf,
      "dispatches=%llu cbufs=%llu(+empty %llu) gpu_busy_ms=%.2f(sum %.2f) "
      "gpu_idle_ms=%.2f gap_ms=%.2f queue_ms=%.2f wall_ms=%.2f pending=%llu "
      "slice_update_donated=%llu slice_update_copied=%llu",
      dispatches, cbufs, empty, busy_ms, sum_ms, idle_ms, gap_ms, queue_ms,
      wall_ms, pending, kv_donated, kv_copied);
  if (steps > 0 && n > 0 && static_cast<size_t>(n) < sizeof buf) {
    const double st = static_cast<double>(steps);
    std::snprintf(buf + n, sizeof buf - static_cast<size_t>(n),
                  " per_step: dispatches=%.1f cbufs=%.2f gpu_busy_ms=%.3f "
                  "gpu_idle_ms=%.3f wall_ms=%.3f",
                  dispatches / st, cbufs / st, busy_ms / st, idle_ms / st,
                  wall_ms / st);
  }
  return std::string(buf);
}

// Narration. Deliberately not routed through Python: these fire from paths
// that have released the GIL, some of them while recovering from an
// allocation failure.
void debug_line(const std::string& line) {
  fputs((line + "\n").c_str(), stdout);
  fflush(stdout);
}

// METALJAX_DEBUG.
void debug_print(const std::string& msg) {
  if (g_cfg.debug) debug_line("[metaljax] " + msg);
}

// interpreter.flush_eval: settle `arrays`, recovering once from Metal buffer
// exhaustion. Programs are pure, so clearing and retrying is safe.
void flush_eval(const std::vector<mx::array>& arrays, bool hard) {
  const int64_t t0 = timing_now_ns();
  struct Charge {
    int64_t t0;
    ~Charge() { g_stats.flush_eval_ns += timing_now_ns() - t0; }
  } charge{t0};
  try {
    if (hard) {
      mx::eval(arrays);
    } else {
      // ...through the submission rule, not straight to `mx::async_eval`:
      // an eager main can reach this flush holding a kernel traced into a
      // compiled REGION, which is unproven until the call settles. See
      // loop_submit.
      loop_submit(arrays);
    }
    return;
  } catch (const std::exception& e) {
    if (!is_resource_limit(e)) throw;
  }
  // What the failed eval encoded, committed before anything is freed -- the
  // arrays evaluated again below include it (program.h `retire_failed_eval`).
  if (!retire_failed_eval()) throw_cap_poisoned("an eager flush");
  debug_print("Metal buffer limit hit at eager flush; clearing cache and "
              "retrying");
  g_stats.limit_retries++;
  gc_collect();
  mx::clear_cache();
  mx::eval(arrays);
}

// Bound MLX's buffer pool to `bytes` WITHOUT dumping it (P25).
//
// `mx::clear_cache()` returns the WHOLE pool to the OS, so the allocations
// that follow are cold Metal buffers; on an eager program whose traffic
// dwarfs its live set that cost the maxtext training row ~70 ms per clear,
// 7 clears a step. What is wanted at the same point is a trim: reclaim the
// excess, keep the rest reusable.
//
// MLX has no "trim to N" call -- it has a cache LIMIT, and reclaims down to
// it "on the next allocation" (mlx/memory.h). So the trim is: set the limit,
// poke the allocator, put the limit back. The poke is an allocator call and
// not a kernel (microseconds, and it takes the mutex the reclaim needs
// anyway); the limit is restored immediately, which is what keeps this a
// property of the FLUSH POINT rather than a global bound on every path --
// the global variant was measured and it costs 2.35x on a compiled decode
// row (see config.cc).
//
// That a ONE-BYTE allocation is enough to make MLX reclaim is a contract, not
// an assumption: `execute_test`'s "the pool stays under its bound" holds the
// pool at 255 MB of a 256 MB watermark through 552 flushes and 18 GB of
// traffic, and reads 4025 MB with the trim disabled. If MLX ever routes small
// allocations past the reclaim, that test says so.
//
// Concurrency (METALJAX_CONCURRENT_EXECUTE=1 only): another thread
// allocating inside this window sees the temporary limit and does the same
// reclaim, which is the reclaim we asked for; another thread's `NoCache`
// (metal_qmm.cc) overlapping it can end up restored one step late, and it
// restores itself on scope exit either way. Both are benign, and both are
// serialized away in every other configuration by the submission lock.
void trim_cache(int64_t bytes) {
  if (bytes < 0) return;
  const size_t prev = mx::set_cache_limit(static_cast<size_t>(bytes));
  // An owned allocator::Data frees through the allocator when it dies
  // (MLX 0.32.4, #4634: malloc returns the owning record, free is gone).
  { mx::allocator::Data poke = mx::allocator::malloc(1); }
  mx::set_cache_limit(prev);
}

// This process's PHYSICAL FOOTPRINT, or -1 if the kernel will not say.
//
// Deliberately the SAME metric the bench guard kills on
// (scripts/model_bench/mem_guard.sh samples `top -l 1 -o mem`, whose MEM
// column is this field) and therefore the metric every budget in STATUS.md
// is written in. It counts the wired Metal buffers MLX holds -- active AND
// cached, since a cached buffer is still an allocation the OS has handed
// out -- plus everything else the process owns; it does NOT count the
// mapped, clean checkpoint pages a streaming load reads through (those are
// RSS, which the guard caps separately).
//
// Two alternatives were rejected. `mx::get_active_memory()` sees only what
// MLX allocated, and the transfer path adopts its staging blocks through
// MLX's alien-buffer constructor (notes/ingest-cadence-2026-08-12.md §3), so
// a 10 GB checkpoint can be resident with MLX reporting almost none of it --
// exactly the phase where the bound has to be tight. `hw.memsize` minus free
// pages is the machine's number, not the process's, and would make one
// benchmark's discipline depend on another process's residency.
//
// task_info(TASK_VM_INFO) is a Mach call into the task's own accounting, a
// few microseconds, and it runs at most once per hard flush.
int64_t phys_footprint() {
  task_vm_info_data_t info;
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  const kern_return_t rc =
      task_info(mach_task_self(), TASK_VM_INFO,
                reinterpret_cast<task_info_t>(&info), &count);
  if (rc != KERN_SUCCESS || count < TASK_VM_INFO_REV1_COUNT) return -1;
  return static_cast<int64_t>(info.phys_footprint);
}

// How much MLX may keep cached at THIS flush point (P27,
// notes/cpp-p27-flush-pressure.md).
//
// P25 left ONE watermark doing two jobs, and its sweep showed them pulling
// apart: the maxtext training row reaches its 0.11.3 anchor only with a
// ~26 GB pool (464 ms/step against 834 at 2 GB -- its step is ~105 GB of
// eager traffic over an 18 GB live set, so every megabyte the pool keeps is
// a Metal buffer it does not re-allocate from the OS), while handing that
// same watermark to every program guard-kills the LoRA row at 68 GB.
//
// WHAT THE LoRA ROW ACTUALLY DOES, measured with this file's meter: its
// blowout is not a pool at all. Somewhere in the keras build/convert phase
// its LIVE set goes 19.6 -> 37.5 -> 46.5 GB in three flushes (about a
// second), and the watermark decides only how much DEAD pool is standing
// beside that spike when it lands: 1.5 GB at P25's shipped 2048 (peak
// footprint 48.5 GB, survives) against 16.2 GB at 32768 (63.2 GB and rising
// when the guard fired). The pool it is standing on is genuinely being
// reused up to that point -- active and cache trade places while the
// footprint sits flat at 16.8 GB for 250 flushes -- so nothing about that
// phase looks wrong until the spike arrives, and no watermark that is high
// enough for the training row is low enough to make the spike safe.
//
// So the bound is not one number. Two things decide it:
//
//  1. WHOSE FLUSH IT IS. Only a program that has already taken
//     `flush_main_flushes` hard flushes -- an eager MAIN, whose traffic
//     dwarfs its live set and which therefore reuses a pool -- is allowed
//     past the floor at all. maxtext's training step qualifies inside its
//     first call (410 hard flushes per step). A program that has just
//     started does not, and on the LoRA row that is the load's own
//     protection: measured, the spike lands inside a program on its
//     SEVENTH flush, so the pool beside it is 1.5 GB rather than 16.2.
//  2. WHAT IT WOULD COST. Even for a main, the pool may claim only what the
//     footprint target has left after the program's own live set is paid
//     for:
//
//         bound = clamp(footprint_target - (footprint - cache), floor, cap)
//
//     `footprint - cache` rather than `footprint`, because the cache is what
//     this function is about to bound: charging a program for the pool it is
//     being asked to shrink makes the bound collapse the moment it is
//     granted (the first big bound would be the last one).
//
// Neither rule subsumes the other, and the LoRA row needs both within four
// flushes: rule 1 keeps the pool small where the spike lands, and rule 2 is
// what catches the same program two flushes later, when it IS past the gate
// and its live set has reached 38 GB -- the bound it gets there is 11.1 GB,
// then 2.2, and the 19.5 GB the spike frees is returned rather than held.
//
//  3. WHETHER IT IS EARNING IT (P28, notes/cpp-p28-benefit-gate.md). Rules 1
//     and 2 between them ask whether a program MAY have a big pool; neither
//     asks whether it is doing anything with one. The two maxtext DECODE rows
//     are where that shows: measured with the meter below, each spends its
//     whole life at a 2.4-3.0 GB pool and then, at the last one to four
//     flushes of its checkpoint load, has 14 GB of freed weights land in the
//     pool at once -- which rules 1 and 2 both wave through (the load is one
//     program taking 134 flushes in a single call, so it is past the gate by
//     flush 8, and its live set is ~2 GB, so the room is the whole cap). The
//     pool is then dead weight: nothing ever takes it out again, the program
//     ends, and the process carries 17 GB / 11 GB of extra footprint into a
//     decode phase that never reaches an eager flush at all. Both rows
//     guard-killed at budgets they had never come near.
//
//     What separates them from the training row is not the flush count, the
//     call count or the traffic -- all three say "eager main" for the load --
//     but the program's own LIVE SET:
//
//       maxtext train step   live 6.9 -> 20.5 GB, swinging every flush,
//                            pool 11.7 GB p50 sustained over 352 flushes
//       maxtext ckpt load    live ~2 GB flat, pool 2.4 GB p50 over 133
//                            flushes and 19.6 GB on the 134th
//       maxtext decode step  live 1.2 GB flat, pool at the floor, 71 calls
//
//     And the live set is the right question to ask, not merely a
//     discriminator that happens to work: a trim can only ever cost a program
//     the memory it has to RE-ACQUIRE after the trim, and across a flush
//     point that is bounded by how far its live set falls and rises. A
//     program whose live set is flat at its flush points loses nothing when
//     the pool is taken -- whatever it churns BETWEEN two flushes is served
//     from the pool with no trim in the way. So:
//
//         earned = min(flush_earn_mult * (live_hi - live_lo), live_hi)
//
//     over the program's own flushes. The multiplier is 2 because a flush
//     point lands at an arbitrary phase of the program's cycle and the swing
//     seen between two of them is a lower bound on it: measured, the training
//     row's pool peaks at 1.58 swings.
//
//     The high-water clamp is the half that measurement added, and the row
//     that earned it is row 11. Twice the swing is still too generous for a
//     checkpoint load, which cycles ~2.8 GB of staging buffers through a
//     3.1 GB live set and was handed a 7.1 GB pool for it. That row's peak is
//     not the pool at all -- its restore crest is a LIVE transient of ~17 GB,
//     present under every policy including P25's -- but whatever the pool
//     holds stands beside that crest, and 7.1 GB of it put the guard at 22 GB
//     against a 20 GB budget on one run in three (2.0 GB under P25: 9/16/17
//     GB over three runs, no kill). A pool larger than the program's own
//     high-water cannot be one it is cycling: at that high-water it held that
//     much and no more, so anything past it was never in flight at once. The
//     training row loses nothing to the clamp -- its high-water is 20.5 GB
//     against a pool that peaks at 18.8 -- and the two loads fall to
//     3.1-3.6 GB, the P25-class crest their budgets were written for.
//
// The floor -- P25's shipped 2048 MB -- is the no-regression anchor: it is
// what every program got before, so no program can be trimmed HARDER than it
// was, and all three rules above can only ever hand memory back. Rule 3 in
// particular enters as one more `min`, so every bound it decides is <= the
// bound P27 decided and >= the floor P25 shipped: no program that was safe
// under either becomes unsafe under this.
//
// The floor is clamped by the cap, not the other way round, so a caller that
// asks for a SMALL cap still gets it: `execute_test`'s "the pool stays under
// its bound" runs at 256 MB and must stay there.
int64_t flush_bound(int64_t cache_now, const FlushState& st) {
  const int64_t cap = g_cfg.flush_clear_bytes;
  if (cap < 0) return cap;                     // METALJAX_FLUSH_CLEAR_MB=-1
  const int64_t floor = std::min(g_cfg.flush_floor_bytes, cap);
  // The governor's veto (the no-panic contract): while the MACHINE is being
  // squeezed -- the free list at a quarter of the governor's floor, or the
  // kernel itself reporting pressure -- no program keeps a pool for
  // convenience, whatever the rules below would have granted it. The HARD
  // line deliberately, not the soft one the ingest pacer uses: a warm page
  // cache puts free under the soft line routinely and this must not cost a
  // training step its pool for that (memory.cc `being_squeezed`). Cached, so
  // it costs a load and a branch; it can only ever LOWER the bound.
  if (governor_squeezed()) return floor;
  if (st.flushes < g_cfg.flush_main_flushes) return floor;   // rule 1
  int64_t bound = cap;
  if (g_cfg.flush_footprint_bytes > 0) {                     // rule 2
    const int64_t foot = phys_footprint();
    if (foot < 0) return floor;   // no reading: the conservative half of P25
    const int64_t live = std::max<int64_t>(foot - cache_now, 0);
    bound = std::min(bound, g_cfg.flush_footprint_bytes - live);
  }
  if (g_cfg.flush_earn_mult > 0)                             // rule 3
    bound = std::min(bound, std::min(g_cfg.flush_earn_mult * st.swing(),
                                     st.peak_live()));
  return std::min(cap, std::max(floor, bound));
}

// ops.control._loop_flush: a sync point inside a loop. Evaluates pending
// work, keeps the Metal buffer COUNT bounded (MLX's cache is bounded by
// bytes only, and long loops over small models accumulate tiny buffers until
// metal::malloc dies), and recovers once if the limit is hit anyway.
// The blocking half: settle `arrays`, recovering once from exhaustion.
void loop_eval(const std::vector<mx::array>& arrays) {
  const int64_t t0 = timing_now_ns();
  struct Charge {
    int64_t t0;
    ~Charge() { g_stats.loop_eval_ns += timing_now_ns() - t0; }
  } charge{t0};
  bool retry = false;
  try {
    mx::eval(arrays);
  } catch (const std::exception& e) {
    if (!is_resource_limit(e)) throw;
    retry = true;
  }
  if (retry) {
    // Committed before anything is freed (program.h `retire_failed_eval`).
    if (!retire_failed_eval()) throw_cap_poisoned("a loop flush");
    debug_print("Metal buffer limit hit at loop flush; clearing cache and "
                "retrying");
    g_stats.limit_retries++;
    gc_collect();  // dead refcycles pin buffers clear_cache cannot free
    mx::clear_cache();
    mx::eval(arrays);
  }
}

// The NON-blocking half, and the one place a submission decides to block.
//
// `mx::async_eval` walks the graph attaching a per-stream event to every
// array it visits and signals those events only in a tail loop AFTER the
// walk. An exception thrown mid-walk -- a generated kernel whose Metal
// library will not build is the case on file -- escapes before that tail, so
// every array already visited keeps an attached event that nothing will ever
// signal, and the next blocking eval of one of them waits forever
// (`Event::wait` -> `waitUntilSignaledValue(..., -1)`: no timeout). A
// reportable error becomes a process wedge, which the no-panic contract
// forbids as squarely as a panic.
//
// Everything that CAN fail to build is proven by a blocking eval before it
// gets here (`Program::prove_compiled`, `BodyRunner`'s probe, `MslPlan::run`'s
// first launch) -- except a kernel TRACED into a compiled graph, which cannot
// be evaluated where it is traced and stays unproven until `settle_msl`
// settles the call. While one of those is outstanding this submits
// synchronously: a blocking eval attaches no events (MLX's attachment is
// `if (async)`-guarded), so a build failure raised from it is an exception
// and nothing more.
//
// The cost on the happy path is `empty()` on a thread-local vector. The list
// is non-empty only between tracing a NEW kernel and settling it -- once per
// plan per process, since `settle_msl` validates it -- so a steady state
// never blocks here.
void loop_submit(const std::vector<mx::array>& arrays) {
  if (!t_msl_pending.empty()) {
    loop_eval(arrays);
    return;
  }
  mx::async_eval(arrays);
}

// The bookkeeping half: charge a sync point's work against the op-unit
// budget and return cached buffers to the OS when it is spent. Split out
// because a pipelined loop's blocking point is a HOST READ of the condition
// rather than an eval of the carry -- a different array to wait on, the same
// iteration of work to charge, and the same cadence either way.
void loop_account(int64_t cost_units) {
  // A multi-hour loop is the one execution shape that can walk the machine
  // into pressure without ever reaching a transfer or an eager flush, so the
  // governor is asked here too (sampled: the fast path is a compare).
  governor_admit(0, MemWhere::kFlush);
  g_stats.loop_flushes++;
  g_flushed_cost += cost_units;
  if (g_cfg.loop_clear_cost > 0 && g_flushed_cost >= g_cfg.loop_clear_cost) {
    g_flushed_cost = 0;
    g_stats.loop_clears++;
    mx::clear_cache();
    if (g_cfg.memdbg)
      debug_line("[metaljax-mem] loop clear: active=" +
                 std::to_string(mx::get_active_memory()) + "B cache=" +
                 std::to_string(mx::get_cache_memory()) + "B");
  }
}

void loop_flush(const std::vector<mx::array>& arrays, int64_t cost_units) {
  loop_eval(arrays);
  loop_account(cost_units);
}

// The INGEST cadence: a reclamation point every `ingest_clear_bytes` taken in
// by transfers (metal_client.cc `BufferFromHostBuffer`, and
// `MetalBuffer::CopyToMemorySpace`, which really allocates). The callers
// charge the bytes the DEVICE ends up holding, which is what the cadence is
// about; a wire that is wider than the device dtype (f64 -> f32, an emulated
// grid) moves more host bytes than it charges, transiently.
//
// WHY IT IS ITS OWN CADENCE. Every other reclamation point above is reached
// by EXECUTING something. A model load executes almost nothing: it is
// thousands of host->device transfers, tens of GB of them, with a handful of
// tiny programs in between -- so a process streaming a 65 GB checkpoint can
// run for minutes without crossing a single flush or loop boundary, while
// the OS page cache is simultaneously saturated by the mapped checkpoint
// (the VM-pressure wedge class: CLAUDE.md item 21 and the panic ledger in
// TASKS.md). Stage 1's big loads got a reclamation point from the BENCH
// HARNESS -- scripts/model_bench/adapter_keras_extra.py `_stream_clear`,
// gc.collect() + mx.clear_cache() every BENCH_STREAM_CLEAR_GB (8) of
// assigned weights, 16 of them in the R1-Distill-32B load -- and a plugin
// cannot depend on its embedder for a discipline the embedder does not know
// it is providing. The default is that harness's number.
//
// WHAT IT RECLAIMS, measured (2026-08-12, notes/data/ingest-cadence-*):
// MLX's cache holds NOTHING from the transfers themselves. The staging
// block becomes the array's storage through MLX's alien-buffer path, so it
// is freed to the C allocator and never enters the buffer cache -- probed at
// 4 KB, 256 KB and 256 MB per transfer, `mx::get_cache_memory()` stays at 0
// through 16 GB of churn. What it does reclaim is what the work AROUND the
// transfers left cached (a loader's casts and copies). Cheap: an empty
// `clear_cache` is microseconds, and at 8 GB the cadence fires ~8 times in a
// 65 GB load.
//
// No Python collection here, unlike the Stage 1 harness's (`gc_collect`,
// program.h): the cadence fires inside a transfer, on that transfer's own
// path, and a collection there -- 16-35 ms per 8 GB, against the ~130 ms the
// 8 GB take to move -- slowed a loop of 256 MB device_puts by 10% at a bare
// jax heap and 15-25% at 0.3-1M objects
// (logs/jax0120/donfollow/review1-regression/ab-summary.txt, the put_stream
// cells; ab-put-summary.txt there has the 16 and 64 MB pieces, 11-16%).
// Dead cycles holding a loader's arrays are the collection points' to free: a
// buffer-cap recovery or the governor's hard line inside the next execute.
//
// The budget is a plain counter, like `g_flushed_cost`: both of this
// function's callers hold the plugin's submission lock, so it is serialized
// in every configuration but `METALJAX_CONCURRENT_EXECUTE=1`, where a racing
// transfer can cost the cadence a clear -- the same benign inexactness every
// other counter in `g_stats` has.
// NB the memory governor is NOT called from here, deliberately: this runs
// after the bytes are already resident, and both of its callers gate the
// transfer with `governor_admit` BEFORE staging it -- where a refusal is
// still a status a caller can be handed rather than an exception escaping
// through the PJRT C boundary.
void ingest_account(int64_t bytes) {
  if (bytes <= 0) return;
  g_stats.ingest_bytes += bytes;
  if (g_cfg.ingest_clear_bytes <= 0) return;   // METALJAX_INGEST_CLEAR_MB=0
  g_ingested_since_clear += bytes;
  if (g_ingested_since_clear < g_cfg.ingest_clear_bytes) return;
  g_ingested_since_clear = 0;
  g_stats.ingest_clears++;
  const int64_t cache_before = mx::get_cache_memory();
  // ...and the page cache the load has filled on its way here (the no-panic
  // contract). This cadence is the right one for it: it is denominated in
  // transferred bytes, which is exactly what a streaming load produces file
  // pages in proportion to, and the sweep costs one pass over this process's
  // VM regions per 8 GB moved.
  sweep_page_cache(g_gov.sweep_min);
  mx::clear_cache();
  if (g_cfg.debug || g_cfg.memdbg)
    debug_line("[metaljax-mem] ingest clear #" +
               std::to_string(g_stats.ingest_clears) + ": ingested=" +
               std::to_string(g_stats.ingest_bytes >> 20) + "MB active=" +
               std::to_string(mx::get_active_memory() >> 20) + "MB cache=" +
               std::to_string(cache_before >> 20) + "->" +
               std::to_string(mx::get_cache_memory() >> 20) + "MB" +
               // ...and the page-cache discipline's own meter (memory.cc):
               // how much of what has been read through a mapping was handed
               // straight back, which is the number a load's flight log is
               // argued on.
               " released=" + std::to_string(g_stats.pages_released >> 20) +
               "MB deactivated=" +
               std::to_string(g_stats.pages_deactivated >> 20) + "MB" +
               // ...and the governor's machine readings so far: a load takes
               // one per 256 MB it admits (memory.cc `governor_admit`), not
               // one per transfer; `reread` counts the ones a pressured
               // admit took because what was admitted since a cached sample
               // reached a hard line (memory.cc `admit_checked`).
               " gov_samples=" + std::to_string(g_stats.mem_samples) +
               "(+new " + std::to_string(g_stats.mem_samples_new) +
               ", reread " + std::to_string(g_stats.mem_pending_rereads) +
               ")");
}

// The loop counter / branch index of a control-flow op, on the host. Reading
// one is a sync point, exactly as the Python handlers' `.item()` is.
int64_t item_int(const mx::array& a) {
  mx::array v = mx::astype(a, mx::int64);
  v.eval();
  return v.item<int64_t>();
}

bool item_bool(const mx::array& a) {
  mx::array v = mx::astype(a, mx::bool_);
  v.eval();
  return v.item<bool>();
}

// A loop condition's host read. Same value as item_bool, but the wait goes
// through the loop's recovery path: on a pipelined loop this IS the sync
// point, so it is where Metal's buffer limit would surface.
bool loop_item_bool(const mx::array& a) {
  mx::array v = mx::astype(a, mx::bool_);
  loop_eval({v});
  return v.item<bool>();
}

}  // namespace metaljax
