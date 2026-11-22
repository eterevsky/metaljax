// metaljax native engine -- the host-transfer staging pool (stage_pool.h).
//
// THE BLOCKS.  Anonymous private mappings, page-aligned and a whole number of
// pages long, tagged so `vmmap` names them (VM_MEMORY_APPLICATION_SPECIFIC_1
// + 7, "Memory Tag 247").  A mapping's pages are zero-fill on demand, so a
// block costs the footprint only what has been written into it -- which for
// a staging block is everything up to the transfer's size, as the copy
// writes all of it.  Metal's no-copy wrap (MLX `allocator::make_buffer`)
// takes the block's address and the ARRAY's byte count, as it took a malloc
// block's; the pages past that count in a reused, bigger block are never
// read.
//
// REUSE.  The smallest kept block at least as long as the request (rounded
// up to a page) and shorter than twice it: the window the allocator's cache
// this replaces reuses in (measured on macOS 26.6: a freed 8, 64 or 512 MB
// block is reused for any request over half its size and for none of half or
// less, nor for a larger one; logs/jax0120/stagepool/round2/xzwindow.log).
// So a reused block can carry up to its own half again as slack -- resident
// pages no array reads, while that array lives -- as a reused malloc block
// did; the governor's refusal counts that slack as the pool's
// (`stage_held_bytes`).  A window of an eighth, this pool's first draft,
// missed most reuses of a loop over random sizes (put+delete of 2-64 MB:
// 1.72x slower than malloc; logs/jax0120/stagepool/review-regression/
// bench2-summary.txt, "randsz").
//
// THE BOUNDS.  At most `max_entries` blocks and `max_bytes` bytes kept; a
// block given back past either unmaps the OLDEST kept blocks until both hold
// (the order they were given back in), and a block longer than `max_bytes`
// on its own is never kept.  Defaults and why: notes/staging-pool-2026-11.md
// and metal_client.cc where the knobs are read.
//
// GIVING BLOCKS BACK ON ITS OWN.  The allocator's cache handed its blocks to
// the kernel's deferred-reclaim ring, which the kernel empties under memory
// pressure and during sustained allocation, with no call from the process.
// The pool's anonymous mappings have no such path: only an munmap from this
// process frees them.  So the pool does it itself, from two handlers on a
// dispatch queue (no thread of its own, nothing running while it is empty):
//  * IDLE: a block kept `idle_ms` without being reused is unmapped.  The
//    list is oldest first, so one deferred check per idle period (scheduled
//    when a block is kept into an empty schedule, re-armed for the next
//    block due) unmaps a prefix of it.
//  * PRESSURE: the system's memory-pressure notification
//    (DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, warning or critical) unmaps the
//    whole pool, as the governor's hard line does.

#include "stage_pool.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <mutex>
#include <vector>

#include <dispatch/dispatch.h>
#include <mach/vm_statistics.h>
#include <sys/mman.h>
#include <unistd.h>

namespace metaljax {

namespace {

struct Kept {
  char* ptr;
  size_t mapped;
  size_t touched;
  int64_t since_ns;   // when it was given back (steady clock)
};

// The configuration: written at client creation, before any transfer
// (metal_client.cc), and read without the lock.  Defaults equal the
// documented ones, so a process that never configures (a C++ test) gets the
// shipped pool.
std::atomic<int64_t> g_min_bytes{int64_t{2} << 20};
std::atomic<int64_t> g_max_bytes{int64_t{4096} << 20};
std::atomic<int64_t> g_max_entries{64};
std::atomic<int64_t> g_idle_ms{10000};

// The kept list and the idle check's schedule.  On the heap and never
// destroyed: an array's deleter can run during exit, after the static
// destructors (a Metal completion handler dropping the last reference, a
// daemon thread's transfer), and a destroyed mutex or vector there would
// abort or corrupt where std::free, before the pool, was always safe.  MLX's
// own allocator lives on the heap for the same reason.
struct State {
  std::mutex mu;               // guards the rest; a leaf lock (see the header)
  std::vector<Kept> kept;      // oldest first
  bool idle_check_scheduled = false;
};
State& state() {
  static State* s = new State;
  return *s;
}

// Mirrors and counters, readable without the lock (atomics: trivially
// destructible, safe at exit).
std::atomic<int64_t> g_kept_bytes{0};
std::atomic<int64_t> g_kept_blocks{0};
std::atomic<int64_t> g_out_bytes{0};
std::atomic<int64_t> g_out_blocks{0};
std::atomic<int64_t> g_out_touched{0};   // sum of `touched` handed out
std::atomic<int64_t> g_out_used{0};      // sum of `used` handed out
std::atomic<int64_t> g_hits{0}, g_misses{0}, g_maps{0}, g_unmaps{0},
    g_evictions{0}, g_trims{0}, g_trimmed{0}, g_aged_blocks{0},
    g_aged_bytes{0}, g_pressure_events{0}, g_pressure_bytes{0};
std::atomic<bool> g_pressure_armed{false};

int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

size_t page_size() {
  static const size_t page = [] {
    const long p = sysconf(_SC_PAGESIZE);
    return p > 0 ? static_cast<size_t>(p) : size_t{16384};
  }();
  return page;
}

size_t round_to_pages(size_t bytes) {
  const size_t page = page_size();
  return (bytes + page - 1) / page * page;
}

// A size the pool serves (and maps): at or above the threshold, pool on.
bool pooled_size(size_t bytes) {
  const int64_t max_bytes = g_max_bytes.load(std::memory_order_relaxed);
  return max_bytes > 0 &&
         static_cast<int64_t>(bytes) >=
             g_min_bytes.load(std::memory_order_relaxed);
}

void unmap(char* ptr, size_t mapped) {
  munmap(ptr, mapped);
  g_unmaps.fetch_add(1, std::memory_order_relaxed);
}

// Handed out -> no longer handed out.
void retire_out(const StageBlock& b) {
  g_out_bytes.fetch_sub(static_cast<int64_t>(b.mapped),
                        std::memory_order_relaxed);
  g_out_blocks.fetch_sub(1, std::memory_order_relaxed);
  g_out_touched.fetch_sub(static_cast<int64_t>(b.touched),
                          std::memory_order_relaxed);
  g_out_used.fetch_sub(static_cast<int64_t>(b.used),
                       std::memory_order_relaxed);
}

// Kept -> gone: the list entries [0, n) leave the pool (caller holds the
// lock and unmaps them after releasing it).
void take_prefix(State& st, size_t n, std::vector<Kept>* victims) {
  if (n == 0) return;
  int64_t bytes = 0;
  for (size_t i = 0; i < n; i++) bytes += static_cast<int64_t>(st.kept[i].mapped);
  victims->insert(victims->end(), st.kept.begin(),
                  st.kept.begin() + static_cast<std::ptrdiff_t>(n));
  st.kept.erase(st.kept.begin(), st.kept.begin() + static_cast<std::ptrdiff_t>(n));
  g_kept_bytes.fetch_sub(bytes, std::memory_order_relaxed);
  g_kept_blocks.fetch_sub(static_cast<int64_t>(n), std::memory_order_relaxed);
}

dispatch_queue_t handler_queue() {
  return dispatch_get_global_queue(QOS_CLASS_UTILITY, 0);
}

void idle_check(void*);

void schedule_idle_check(int64_t delay_ns) {
  dispatch_after_f(dispatch_time(DISPATCH_TIME_NOW, std::max<int64_t>(delay_ns, 0)),
                   handler_queue(), nullptr, &idle_check);
}

// THE IDLE HANDLER: unmap every block kept for `idle_ms` or longer, and come
// back when the next one is due (or stop, the pool empty).
void idle_check(void*) {
  State& st = state();
  std::vector<Kept> victims;
  int64_t next_ns = -1;
  {
    std::lock_guard<std::mutex> lock(st.mu);
    const int64_t idle_ns =
        g_idle_ms.load(std::memory_order_relaxed) * int64_t{1000000};
    if (idle_ns > 0) {
      const int64_t now = now_ns();
      size_t n = 0;
      while (n < st.kept.size() && now - st.kept[n].since_ns >= idle_ns) n++;
      take_prefix(st, n, &victims);
      if (!st.kept.empty())
        next_ns = st.kept.front().since_ns + idle_ns - now;
    }
    st.idle_check_scheduled = next_ns >= 0;
  }
  for (const Kept& v : victims) {
    unmap(v.ptr, v.mapped);
    g_aged_blocks.fetch_add(1, std::memory_order_relaxed);
    g_aged_bytes.fetch_add(static_cast<int64_t>(v.mapped),
                           std::memory_order_relaxed);
  }
  if (next_ns >= 0) schedule_idle_check(next_ns);
}

// THE PRESSURE HANDLER's dispatch end: the source's data is the level it
// fired for.
void pressure_event(void* ctx) {
  const unsigned long level =
      dispatch_source_get_data(static_cast<dispatch_source_t>(ctx));
  if (level & (DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL))
    stage_pool_memory_pressure();
}

// Register the pressure notification, once per process: at configuration,
// or at the first block kept by a process that never configured.  Never
// released (it lives as long as the pool).
void arm_pressure() {
  static std::once_flag once;
  std::call_once(once, [] {
    dispatch_source_t src = dispatch_source_create(
        DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
        DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL,
        handler_queue());
    if (src == nullptr) return;
    dispatch_set_context(src, src);
    dispatch_source_set_event_handler_f(src, &pressure_event);
    dispatch_resume(src);
    g_pressure_armed.store(true, std::memory_order_relaxed);
  });
}

}  // namespace

void configure_stage_pool(int64_t min_bytes, int64_t max_bytes,
                          int64_t max_entries, int64_t idle_ms) {
  g_min_bytes.store(std::max<int64_t>(min_bytes, 0),
                    std::memory_order_relaxed);
  g_max_bytes.store(std::max<int64_t>(max_bytes, 0),
                    std::memory_order_relaxed);
  g_max_entries.store(std::max<int64_t>(max_entries, 0),
                      std::memory_order_relaxed);
  g_idle_ms.store(std::max<int64_t>(idle_ms, 0), std::memory_order_relaxed);
  arm_pressure();
  // Anything kept under the old bounds is not kept under the new ones.
  stage_pool_trim();
}

StageBlock stage_reuse(size_t bytes) {
  if (bytes == 0 || !pooled_size(bytes)) return {};
  const size_t need = round_to_pages(bytes);
  const size_t most = 2 * need - page_size();   // shorter than twice `need`
  StageBlock b;
  {
    State& st = state();
    std::lock_guard<std::mutex> lock(st.mu);
    size_t best = st.kept.size();
    for (size_t i = 0; i < st.kept.size(); i++) {
      const size_t len = st.kept[i].mapped;
      if (len >= need && len <= most &&
          (best == st.kept.size() || len < st.kept[best].mapped))
        best = i;
    }
    if (best == st.kept.size()) {
      g_misses.fetch_add(1, std::memory_order_relaxed);
      return {};
    }
    b.ptr = st.kept[best].ptr;
    b.mapped = st.kept[best].mapped;
    b.touched = st.kept[best].touched;
    st.kept.erase(st.kept.begin() + static_cast<std::ptrdiff_t>(best));
    g_kept_bytes.fetch_sub(static_cast<int64_t>(b.mapped),
                           std::memory_order_relaxed);
    g_kept_blocks.fetch_sub(1, std::memory_order_relaxed);
  }
  g_out_bytes.fetch_add(static_cast<int64_t>(b.mapped),
                        std::memory_order_relaxed);
  g_out_blocks.fetch_add(1, std::memory_order_relaxed);
  g_out_touched.fetch_add(static_cast<int64_t>(b.touched),
                          std::memory_order_relaxed);
  g_hits.fetch_add(1, std::memory_order_relaxed);
  return b;
}

StageBlock stage_fresh(size_t bytes) {
  StageBlock b;
  if (!pooled_size(bytes)) {
    // Exactly the pre-pool staging: one malloc (of at least one byte, so a
    // zero-byte request still has a block to hand MLX and to free).
    b.ptr = static_cast<char*>(std::malloc(bytes > 0 ? bytes : 1));
    return b;
  }
  const size_t len = round_to_pages(bytes);
  void* p = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON,
                 VM_MAKE_TAG(VM_MEMORY_APPLICATION_SPECIFIC_1 + 7), 0);
  if (p == MAP_FAILED) return {};
  b.ptr = static_cast<char*>(p);
  b.mapped = len;
  g_maps.fetch_add(1, std::memory_order_relaxed);
  g_out_bytes.fetch_add(static_cast<int64_t>(len), std::memory_order_relaxed);
  g_out_blocks.fetch_add(1, std::memory_order_relaxed);
  return b;
}

void stage_touch(StageBlock& b, size_t bytes) {
  if (bytes <= b.touched) return;
  if (b.mapped > 0)
    g_out_touched.fetch_add(static_cast<int64_t>(bytes - b.touched),
                            std::memory_order_relaxed);
  b.touched = bytes;
}

void stage_wrap(StageBlock& b, size_t bytes) {
  if (b.mapped > 0)
    g_out_used.fetch_add(static_cast<int64_t>(bytes) -
                             static_cast<int64_t>(b.used),
                         std::memory_order_relaxed);
  b.used = bytes;
}

void stage_drop(const StageBlock& b) {
  if (b.ptr == nullptr) return;
  if (b.mapped == 0) {
    std::free(b.ptr);
    return;
  }
  retire_out(b);
  unmap(b.ptr, b.mapped);
}

void stage_return(const StageBlock& b) {
  if (b.ptr == nullptr) return;
  if (b.mapped == 0) {
    std::free(b.ptr);
    return;
  }
  retire_out(b);
  const int64_t max_bytes = g_max_bytes.load(std::memory_order_relaxed);
  const size_t max_entries = static_cast<size_t>(
      g_max_entries.load(std::memory_order_relaxed));
  if (static_cast<int64_t>(b.mapped) > max_bytes || max_entries == 0) {
    unmap(b.ptr, b.mapped);
    return;
  }
  arm_pressure();
  const int64_t idle_ns =
      g_idle_ms.load(std::memory_order_relaxed) * int64_t{1000000};
  // Victims are collected under the lock and unmapped after it: munmap of a
  // gigabyte takes milliseconds, and the lock is a leaf held for list work
  // only.
  std::vector<Kept> victims;
  bool schedule = false;
  {
    State& st = state();
    std::lock_guard<std::mutex> lock(st.mu);
    // The clock is read under the lock, so the list stays in `since` order
    // (oldest first) for the idle check.
    st.kept.push_back(Kept{b.ptr, b.mapped, b.touched, now_ns()});
    const int64_t kept = g_kept_bytes.fetch_add(static_cast<int64_t>(b.mapped),
                                                std::memory_order_relaxed) +
                         static_cast<int64_t>(b.mapped);
    g_kept_blocks.fetch_add(1, std::memory_order_relaxed);
    size_t drop = 0;
    int64_t left = kept;
    while (drop < st.kept.size() &&
           (st.kept.size() - drop > max_entries || left > max_bytes)) {
      left -= static_cast<int64_t>(st.kept[drop].mapped);
      drop++;
    }
    take_prefix(st, drop, &victims);
    if (idle_ns > 0 && !st.idle_check_scheduled && !st.kept.empty()) {
      st.idle_check_scheduled = true;
      schedule = true;
    }
  }
  for (const Kept& v : victims) {
    unmap(v.ptr, v.mapped);
    g_evictions.fetch_add(1, std::memory_order_relaxed);
  }
  if (schedule) schedule_idle_check(idle_ns);
}

int64_t stage_pool_trim() {
  std::vector<Kept> victims;
  {
    State& st = state();
    std::lock_guard<std::mutex> lock(st.mu);
    take_prefix(st, st.kept.size(), &victims);
  }
  int64_t bytes = 0;
  for (const Kept& v : victims) {
    unmap(v.ptr, v.mapped);
    bytes += static_cast<int64_t>(v.mapped);
  }
  if (bytes > 0) {
    g_trims.fetch_add(1, std::memory_order_relaxed);
    g_trimmed.fetch_add(bytes, std::memory_order_relaxed);
  }
  return bytes;
}

int64_t stage_pool_memory_pressure() {
  const int64_t bytes = stage_pool_trim();
  g_pressure_events.fetch_add(1, std::memory_order_relaxed);
  g_pressure_bytes.fetch_add(bytes, std::memory_order_relaxed);
  return bytes;
}

int64_t stage_pool_bytes() {
  return g_kept_bytes.load(std::memory_order_relaxed);
}

int64_t stage_held_bytes() {
  return std::max<int64_t>(
      0, g_out_touched.load(std::memory_order_relaxed) -
             g_out_used.load(std::memory_order_relaxed));
}

StagePoolStats stage_pool_stats() {
  StagePoolStats s;
  s.kept_bytes = g_kept_bytes.load(std::memory_order_relaxed);
  s.kept_blocks = g_kept_blocks.load(std::memory_order_relaxed);
  s.out_bytes = g_out_bytes.load(std::memory_order_relaxed);
  s.out_blocks = g_out_blocks.load(std::memory_order_relaxed);
  s.held_bytes = stage_held_bytes();
  s.hits = g_hits.load(std::memory_order_relaxed);
  s.misses = g_misses.load(std::memory_order_relaxed);
  s.maps = g_maps.load(std::memory_order_relaxed);
  s.unmaps = g_unmaps.load(std::memory_order_relaxed);
  s.evictions = g_evictions.load(std::memory_order_relaxed);
  s.trims = g_trims.load(std::memory_order_relaxed);
  s.trimmed_bytes = g_trimmed.load(std::memory_order_relaxed);
  s.aged_blocks = g_aged_blocks.load(std::memory_order_relaxed);
  s.aged_bytes = g_aged_bytes.load(std::memory_order_relaxed);
  s.pressure_events = g_pressure_events.load(std::memory_order_relaxed);
  s.pressure_bytes = g_pressure_bytes.load(std::memory_order_relaxed);
  s.pressure_armed = g_pressure_armed.load(std::memory_order_relaxed);
  s.min_bytes = g_min_bytes.load(std::memory_order_relaxed);
  s.max_bytes = g_max_bytes.load(std::memory_order_relaxed);
  s.max_entries = g_max_entries.load(std::memory_order_relaxed);
  s.idle_ms = g_idle_ms.load(std::memory_order_relaxed);
  return s;
}

}  // namespace metaljax
