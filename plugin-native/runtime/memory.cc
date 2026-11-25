// metaljax native engine — the memory governor (the no-panic contract).
//
// THE CONTRACT (Oleg, 2026-08-17, after kernel panic #9): metaljax must never
// panic the machine. Preferred behaviour under memory pressure is to DEGRADE
// -- trim, pace, stall; acceptable is a clean OOM error that surfaces as
// RESOURCE_EXHAUSTED through the PJRT boundary; a machine wedge is neither.
//
// WHY THE EXISTING DISCIPLINES ARE NOT ENOUGH. Everything else in this
// runtime bounds what METALJAX holds: `trim_cache` bounds MLX's pool at a
// flush, `ingest_account` reclaims per 8 GB of transfer, `flush_bound` (P27)
// spends the pool cap only where the process footprint has room. All of them
// read numbers that were HEALTHY at both machine-wedge panics:
//
//   panic #7 (row 8, 2026-08-04): footprint 53 GB, claimed 58.8 GB, every
//     guard sample "ok", watchdogd starved 91 s. RSS 101.9 GB -- the mapped
//     checkpoint.
//   panic #9 (row 9, 2026-08-17): footprint 53 GB, claimed 59.0 GB, guard
//     budget 80 GB, ingest already throttled to 0.30 GB/s, every sample "ok".
//     LAST row of a 34-row battery -- the page cache full of the previous
//     rows' checkpoints.
//
// Neither process was near any budget it was measured against. What both had
// is a machine whose physical memory was FULL of file-backed pages while a
// streaming load kept demanding more, i.e. a sustained reclaim storm. So the
// governor reads two things this runtime never read before -- the machine's
// own page counters (`host_statistics64`) and the kernel's pressure level --
// and it owns a lever nothing here had: it hands the pages of a consumed
// checkpoint range back to the OS (`release_page_cache`) instead of leaving
// them for the reclaimer to fight over.
//
// MEASURED, on this machine (macOS 26.5, 16 KB pages,
// ~/.cache/metaljax-bench/logs/no-panic-governor/{pagecache,region}_probe.c):
//
//   msync(MS_INVALIDATE) on a read-only MAP_SHARED file mapping DROPS the
//     pages: file-backed 16.39 -> 12.67 GB for a 3.72 GB shard, RSS 3.72 -> 0.
//   madvise(MADV_DONTNEED) only DEACTIVATES: file-backed unchanged, the
//     pages move to the inactive queue (+3.6 GB) -- worth doing where the
//     invalidate cannot be, since the reclaimer takes them first.
//   MADV_FREE_REUSABLE returns EPERM on a file mapping.
//   msync(MS_INVALIDATE) on a MAP_PRIVATE (copy-on-write) file mapping
//     returns 0 and drops nothing -- hence the share-mode test below.
//   msync(MS_INVALIDATE) on ANONYMOUS memory returns 0 and leaves the
//     contents intact (checked byte for byte), so a misfire on a staged host
//     copy would be harmless -- but the region test makes it impossible
//     anyway, because a WRITABLE file mapping is the one case where dropping
//     cached pages could lose data.

#include "free_terms.h"
#include "program.h"
#include "stage_pool.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

#include <fcntl.h>
#include <libproc.h>          // proc_regionfilename: the shadow window's path
#include <mach/mach.h>
#include <mach/mach_host.h>
#include <mach/mach_vm.h>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>

#include <set>
#include <vector>

#include <mlx/mlx.h>

namespace metaljax {

namespace {

// The governor's own state. Guarded by `g_mu` on the slow path; the fast path
// reads `g_last_ns`, `g_pressured` and the two allowance counters without it.
// `governor_sample` publishes a sample's verdict and allowance BEFORE its
// stamp (a release store the fast path pairs with an acquire load), so a
// fast path that sees the new stamp sees the allowance that goes with it.
// What is still inexact, and only under METALJAX_CONCURRENT_EXECUTE=1 (the
// shipped configuration admits under the submission lock): an admit that
// races a sample can be dropped from the count, at most one in-flight admit
// per thread, and two threads can both take the sample a window asks for.
std::mutex g_mu;
std::atomic<uint64_t> g_last_ns{0};   // when the machine was last sampled
MemSample g_sample;              // ...and what it said
std::atomic<bool> g_pressured{false};   // the verdict the ingest pacer asks
std::atomic<bool> g_squeezed{false};    // ...and the harder one the flush asks
std::atomic<int64_t> g_headroom{0};   // bytes that sample leaves to a line
std::atomic<int64_t> g_admitted{0};   // ...and bytes admitted since it
// Which copy of the kernel's page counters the last reading got (only to
// count the readings that brought a new one, `Stats::mem_samples_new`).
// Under `g_mu`.
uint64_t g_counters_sig = 0;
uint64_t g_throttle_ns = 0;      // the ingest pacer's deadline (see below)
uint64_t g_reclaim_ns = 0;       // when the ladder last reclaimed
uint64_t g_sweep_ns = 0;         // ...and last swept the page cache
double g_page = 16384.0;

uint64_t now_ns() {
  return clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
}

int64_t sysctl_i64(const char* name, int64_t fallback) {
  int64_t v = 0;
  size_t len = sizeof(v);
  if (sysctlbyname(name, &v, &len, nullptr, 0) == 0 && len == sizeof(v))
    return v;
  int32_t v32 = 0;
  len = sizeof(v32);
  if (sysctlbyname(name, &v32, &len, nullptr, 0) == 0 && len == sizeof(v32))
    return v32;
  return fallback;
}

}  // namespace

// hw.memsize: the denominator of every default below.
int64_t machine_memory() {
  static const int64_t kMem = sysctl_i64("hw.memsize", 0);
  return kMem;
}

// The kernel's own opinion: kVMPressureNormal(1) / Warning(2) / Critical(4),
// the same ladder `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` delivers. Read by
// sysctl rather than by a dispatch source because the governor is called from
// paths that have released the GIL and must not depend on a run loop, and
// because a level that is polled at the decision point cannot be stale by a
// queue hop. It is a LAGGING signal on this class of failure (it read 1
// throughout the runs this file exists for), which is why it is one input of
// four rather than the trigger.
int memory_pressure_level() {
  return static_cast<int>(
      sysctl_i64("kern.memorystatus_vm_pressure_level", 1));
}

// The machine's page counters. `free` deliberately excludes speculative
// (read-ahead) pages: they are the page cache's own, and counting them as
// free would hide exactly the read-ahead a streaming load generates.
//
// `claimed` is wired + anonymous + compressor -- the memory that CANNOT be
// reclaimed by dropping a cache, and the same figure `mem_guard.sh` samples
// as "system used" (it learned in 2026-08-03 that top's PhysMem includes the
// file cache and false-tripped on a 60 GB checkpoint read).
//
// THOSE COUNTERS ARE RATE-LIMITED. For a process that is not an Apple
// platform binary the kernel answers `host_statistics64` afresh only a few
// times per one-second window -- XNU's `rate_limit_host_statistics`, 2 to 10
// answers at random per window -- and every other call gets a byte-identical
// copy of the last fresh answer. The window and the copy are MACHINE-wide:
// two processes polling together get the same copies, and one of them can be
// handed the other's answer from milliseconds earlier. Measured: a 1 ms
// poll for 3 s saw 13 distinct answers, in bursts at 0.0, 1.0 and 2.0 s; a
// 50 ms poll 1-3 per window; two 1 ms pollers the same 9-10 copies
// (logs/jax0120/ingest/fix1/probe/hostrate-1ms.log, hsvssysctl.log,
// shared-a.log, shared-b.log). So at the governor's 20 ms sample window most
// readings get a copy up to a second old, and a load that moves gigabytes a
// second would be invisible to the copy's `claimed` and `free` for that long.
// `counters_sig` tells a copy from a new answer. `vm_stat` is a platform
// binary and is NOT limited (twelve runs, twelve answers:
// fix1/probe/vmstat-fresh.log), which is why the tests read it.
//
// SO THE GOVERNOR READS THEM LIVE. Three of the kernel's page counts are
// also sysctls, which no rate limit applies to -- vm.page_free_count,
// vm.page_pageable_external_count and vm.page_purgeable_count, the very
// variables the copy is made of: on every fresh answer its `free_count -
// speculative_count`, `external_page_count` and `purgeable_count` equal them
// to the page, where copies had drifted from them by up to 3114, 10 and
// 10217 pages within four idle seconds; 0.4 us a read through a cached MIB,
// against 0.47 us for a `host_statistics64` call that gets a copy
// (logs/jax0120/ingest/fix3/dev/livectr-idle.log). `free` and `file` are
// those. `claimed` has no live counter: the wired count is not a sysctl, and
// the anonymous one alone would be wrong -- a program WIRES the buffers it
// runs on and unwires them after (4.2 GB went from anonymous to wired and
// back across one 2 GB program, fix3/dev/vmk_jax.log), so wired from the
// copy plus anonymous live would lose them for up to a second. What holds
// still is the SUM: wired + anonymous + compressor + free + file-backed is
// every page the kernel counts, and a page that changes state -- wired <->
// anonymous, compressed, freed, faulted in, read ahead, swept -- moves inside
// it. Measured, the sum stayed within 12 MB of where it started through a
// 2 GB host array, a 2 GB transfer, that program, twenty GPU passes over it,
// MLX's pool keeping and dropping them, a mapped file read and handed back
// (fix3/dev/vmk_jax.log), an 8 GB uncached file read
// (fix3/dev/vmk-fileread.jsonl), and a whole gemma-4-12B load and decode --
// claimed 33 -> 61 GB, the wired count up to 30 GB and back -- within 8 MB
// in any second (fix3/dev/vmk-model.jsonl). So
//
//     claimed = claimed(copy) - [(free + file + purgeable)(live)
//                                - (free + file + purgeable)(copy)]
//
// -- the copy's claimed, moved by what the live counts say left or joined
// the reclaimable side since it was taken. That is live whatever made the
// memory resident: this process's transfers, packs and copies, its program
// outputs and host arrays, other processes. What it cannot see is the sum's
// own drift -- pages entering or leaving the states it counts between the
// copy and the reading (pages in flight between queues, say): the few MB
// above, in either direction, and reset by every fresh answer, a second at
// most.
// (Until this, the governor inferred what a copy had not seen from the bytes
// it had admitted since, and could not tell whether a NEW copy already held
// them: one big transfer and then small ones, within one transfer of a line,
// ran a false hard-line reclaim in half of all trials
// -- logs/jax0120/ingest/review3-semantics/residual2-3e721fd9.log,
// residual-floor-3e721fd9.log.)
//
// Should the sysctls ever fail, the reading is the copy's alone (`live`
// false), which is the overshoot class this replaced -- so it is said once
// on stderr, whatever the debug settings.
//
// MACOS 27 SPLIT THE FREE LIST. From Darwin 27 (macOS 27.2.1 measured, on
// the M5's memory-tagging hardware) `vm.page_free_count` is the global free
// queue alone, while the copy's `free_count - speculative_count` -- what
// `vm_stat` prints as "Pages free" -- also counts five more kinds of free
// page, each its own sysctl: the per-CPU free queues
// (`vm.page_free_cpu_count`), free kernel-tagged pages, global and per-CPU
// (`vm.mte.free.kernel_tagged`, `vm.mte.free.cpu_kernel_tagged`), the free
// tag-storage cells (`vm.mte.cell.inactive`) and the tag-storage pages a CPU
// queue holds claimed for data (`vm.mte.free.cpu_claimed`; these last two are
// the copy's own `free_tag_storage_pages`). On fresh answers of the kernel
// the copy's free and page_free_count plus those five agree within a few MB
// -- the pages that move between the answer and the reads: 19 of 31 idle
// answers to the page, the rest within 268 pages (4.2 MB; logs/jax0120/
// release/rc/os27/ingest27/gapprobe3-idle.jsonl); a second probe's median 2
// pages (review/idle.jsonl). page_free_count alone falls short by however
// many tag-storage cells are free, which is not a constant: 0.44 GB measured
// five minutes after the gate's preview (gapprobe-1.jsonl; the preview's own
// -441/-483/-439 MB and its floor ~460 MB early say the same), 1.6-1.7 GB
// three hours later (gapprobe3-idle.jsonl, review/idle.jsonl). Read with
// page_free_count alone, that shortfall lands in `claimed` above: every
// reading that much high, METALJAX_MEM_SYS_MB refusing and the free floor
// engaging that much early -- what ingest_test's "not short of it" checks
// caught on the first macOS 27 run. So from Darwin 27 `free` is the sum.
// Before it (macOS 26.6.2 measured, fix3/dev/livectr-idle.log)
// page_free_count alone matched the copy to the page, and nothing there
// changes. Which terms a kernel gets, and what is said when one is missing,
// is `free_terms::choose` (free_terms.h): the per-CPU queue on any Darwin
// 27+ Mac, the four tag-storage terms only on memory-tagging hardware
// (hw.optional.arm.FEAT_MTE*; an M1-M4 has no tag storage to count), and a
// missing term is left out of the sum -- free low, the safe direction --
// and said once only where it should have existed. METALJAX_MEM_FREE_SYSCTLS
// (comma-separated sysctl names) replaces the list: a way out on a kernel
// this file does not know yet, and how the fallbacks are tested.
//
// WHAT IS NOT GUARDED: one term list serves every Darwin from 27 on
// (`darwin_major >= 27`: 28, 29 and later get Darwin 27's list), and nothing
// checks the sum against the kernel's own free at run time. A later kernel
// can break it in either direction, and neither is reported:
//   - free read HIGH (claimed low: the lines are passed late) -- a term folded
//     back into page_free_count, any two of the six terms coming to overlap,
//     or a term redefined. The free-based lines take that directly and
//     hardest: the free floor, 1/16 of RAM (8 GiB here: the soft line,
//     `headroom_of`), and the squeeze line, a quarter of the floor (2 GiB
//     here: `being_squeezed`, i.e. MLX's pool, and `governor_fits`); claimed
//     moves METALJAX_MEM_SYS_MB (3/4 of RAM, 96 GiB here) by the same
//     amount. A fold-back is what the five extra terms hold: 0.44-1.8 GB
//     measured idle on 27.2.1, ~1.2 GB when this was written (2026-11-26),
//     nearly all of it free tag-storage cells. The two tag-storage terms
//     cannot exceed the tag storage, 1/32 of RAM (the vm.mte.cell.* states
//     sum to 4 GiB here); the other three (per-CPU free, kernel-tagged free
//     global and per-CPU) read 26-35, 23-29 and 8 MB in every sample. From
//     that ~1.2 GB to the bound: 15-50% of the floor and 55-200% of the
//     squeeze line -- past 2 GiB the squeeze line never trips on free at
//     all, and only the kernel's pressure level is left to trip it. Smaller
//     machines keep the ratios: a 16 GB memory-tagging Mac has a 1 GiB
//     floor, a 256 MiB squeeze line and 0.5 GiB of tag storage. An overlap
//     or a redefinition has no such bound.
//   - free read LOW (claimed high: every line early) -- a later kernel that
//     adds a free class this list does not name. That is exactly the macOS
//     27 failure, again with no message: only a NAMED term the kernel lacks
//     is said.
// The Darwin 27 list for a machine without memory tagging (M1-M4: base +
// per-CPU) is inferred from the M5's kernel and has never been measured on
// that hardware. METALJAX_MEM_FREE_SYSCTLS is the way out; a check against
// the kernel's own count is follow-up work.
//
// Page counts above, file-backed: Darwin 27 also has
// `vm.page_cpu_pageable_external_count` (file-backed pages on per-CPU
// queues). It read 0 in every sample on 27.2.1 -- idle, and all 293 of a
// 2 GB uncached file read's (ingest27/round2/m4-fileread.jsonl) -- while the
// copy's `external_page_count` matched `vm.page_pageable_external_count`
// alone, to the page on every new answer, so it is not added; were it ever
// nonzero and part of the copy's count, `file` would read low and claimed
// high by it -- early.
namespace {

// The live counts: the free terms (`free_terms::choose`) summed, then
// file-backed, then purgeable.
struct LiveTerm {
  int mib[CTL_MAXNAME] = {};
  u_int len = 0;
};

struct LiveCounts {
  bool ok = false;
  std::vector<LiveTerm> free;   // summed
  LiveTerm file, purgeable;
};

int darwin_major() {
  char rel[32] = {};
  size_t n = sizeof(rel) - 1;
  if (sysctlbyname("kern.osrelease", rel, &n, nullptr, 0) != 0) return 0;
  return std::atoi(rel);
}

bool has_mte() {
  for (const char* name :
       {"hw.optional.arm.FEAT_MTE", "hw.optional.arm.FEAT_MTE2",
        "hw.optional.arm.FEAT_MTE4"})
    if (sysctl_i64(name, 0) != 0) return true;
  return false;
}

bool resolve(const char* name, LiveTerm* t) {
  size_t n = CTL_MAXNAME;
  if (sysctlnametomib(name, t->mib, &n) != 0) return false;
  t->len = static_cast<u_int>(n);
  return true;
}

bool read_one(const LiveTerm& t, int64_t* out) {
  uint64_t v = 0;   // the counts are 4 or 8 bytes wide
  size_t len = sizeof(v);
  if (sysctl(const_cast<int*>(t.mib), t.len, &v, &len, nullptr, 0) != 0 ||
      (len != 4 && len != 8))
    return false;
  *out = len == 4 ? static_cast<int64_t>(static_cast<uint32_t>(v))
                  : static_cast<int64_t>(v);
  return true;
}

const LiveCounts& live_counts() {
  static const LiveCounts kLive = [] {
    LiveCounts c;
    const char* env = std::getenv("METALJAX_MEM_FREE_SYSCTLS");
    LiveTerm probe;
    int64_t trial = 0;
    // A usable term exists AND reads as a 4- or 8-byte count now: a name
    // that resolves to something else (a string, a struct) would fail every
    // later read and switch the live reading off.
    const free_terms::Choice choice = free_terms::choose(
        darwin_major(), has_mte(), env ? env : "",
        [&](const char* name) {
          return resolve(name, &probe) && read_one(probe, &trial);
        });
    for (const std::string& name : choice.terms) {
      LiveTerm t;
      if (resolve(name.c_str(), &t)) c.free.push_back(t);
    }
    if (!choice.warning.empty())
      std::fprintf(stderr, "[metaljax-native] %s\n", choice.warning.c_str());
    c.ok = !c.free.empty() &&
           resolve("vm.page_pageable_external_count", &c.file) &&
           resolve("vm.page_purgeable_count", &c.purgeable);
    return c;
  }();
  return kLive;
}

// The three live counts, in pages: free (the sum of this kernel's free
// terms, above), file-backed, purgeable.
bool read_live(int64_t out[3]) {
  const LiveCounts& c = live_counts();
  if (!c.ok) return false;
  out[0] = 0;
  for (const LiveTerm& t : c.free) {
    int64_t v = 0;
    if (!read_one(t, &v)) return false;
    out[0] += v;
  }
  return read_one(c.file, &out[1]) && read_one(c.purgeable, &out[2]);
}

}  // namespace

MemSample read_machine() {
  MemSample s;
  // Zeroed: the kernel fills only the words it has (62 of this SDK's 104,
  // `count` on return), and the rest must not be stack garbage -- the
  // signature below hashes what came back, and garbage would make every
  // rate-limited copy look new (logs/jax0120/ingest/fix1/probe/hscount.log).
  vm_statistics64_data_t vm{};
  mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
  vm_size_t page = 0;
  host_page_size(mach_host_self(), &page);
  if (page) g_page = static_cast<double>(page);
  const int64_t p = static_cast<int64_t>(page ? page : 16384);
  if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vm,
                        &count) == KERN_SUCCESS) {
    const int64_t anon =
        static_cast<int64_t>(vm.internal_page_count) -
        static_cast<int64_t>(vm.purgeable_count);
    // The copy, in pages...
    const int64_t claimed = static_cast<int64_t>(vm.wire_count) +
                            (anon > 0 ? anon : 0) +
                            static_cast<int64_t>(vm.compressor_page_count);
    int64_t free = static_cast<int64_t>(vm.free_count) -
                   static_cast<int64_t>(vm.speculative_count);
    int64_t file = static_cast<int64_t>(vm.external_page_count);
    int64_t purgeable = static_cast<int64_t>(vm.purgeable_count);
    // ...and the live counts, read straight after it, with claimed moved by
    // their motion since the copy (see above).
    int64_t live[3];
    int64_t now_claimed = claimed;
    if (read_live(live)) {
      now_claimed += (free + file + purgeable) - (live[0] + live[1] + live[2]);
      if (now_claimed < 0) now_claimed = 0;
      free = live[0];
      file = live[1];
      purgeable = live[2];
      s.live = true;
    } else {
      static std::atomic<bool> said{false};
      if (!said.exchange(true))
        std::fprintf(stderr,
                     "[metaljax-native] memory governor: the live page counts "
                     "(the free terms, file-backed and purgeable) are "
                     "unreadable; "
                     "METALJAX_MEM_SYS_MB and the free floor fall back to the "
                     "kernel's rate-limited copy, which can be a second "
                     "late\n");
    }
    s.free = free * p;
    s.file = file * p;
    s.claimed = now_claimed * p;
    s.purgeable = purgeable * p;
    s.copy_lag = (now_claimed - claimed) * p;
    // FNV-1a over the answer -- the `count` words the kernel wrote, no
    // more: two fresh answers differ (the cumulative fault and lookup
    // counters alone move thousands of times a second), and a rate-limited
    // copy is the same bytes.
    uint64_t h = 1469598103934665603ull;
    const auto* b = reinterpret_cast<const unsigned char*>(&vm);
    const size_t n = std::min<size_t>(sizeof(vm), count * sizeof(integer_t));
    for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 1099511628211ull;
    s.counters_sig = h | 1;   // never 0, which means "no counters"
  }
  s.footprint = phys_footprint();
  s.total = machine_memory();
  s.pressure = memory_pressure_level();
  s.stamp_ns = now_ns();
  return s;
}

// --------------------------------------------------------------------------
// the configuration
// --------------------------------------------------------------------------
//
// Defaults are FRACTIONS of hw.memsize, not constants: every number here
// qualifies a footprint, which only means something against the memory the
// machine has. On the 128 GB machine this campaign ran on they are 96 / 96 /
// 8 GB, which sit BELOW the bench guard's own ceilings (GUARD_SYS_GB=100,
// budgets 20-80 GB per row) on purpose -- the governor is supposed to act
// while the guard is still watching, so a governor failure is caught by the
// guard rather than by the machine.

MemGovernor g_gov;

void configure_governor(bool on, int64_t budget_bytes, int64_t sys_bytes,
                        int64_t free_floor_bytes, int64_t stall_ms,
                        int64_t sample_us, int64_t advise_min_bytes,
                        int64_t sweep_min_bytes, int64_t throttle_kbps) {
  g_gov.on = on;
  g_gov.budget = budget_bytes;
  g_gov.sys_ceiling = sys_bytes;
  g_gov.free_floor = free_floor_bytes;
  g_gov.stall_ms = stall_ms;
  g_gov.sample_ns = sample_us * 1000;
  g_gov.advise_min = advise_min_bytes;
  g_gov.sweep_min = sweep_min_bytes;
  g_gov.throttle_bps = throttle_kbps * 1024;
}

// --------------------------------------------------------------------------
// the page-cache discipline
// --------------------------------------------------------------------------
//
// A model load reads its checkpoint through a MAPPING -- safetensors' Rust
// memmap2 and numpy's memmap both take the read-only MAP_SHARED path -- and
// every page it touches stays in the page cache afterwards, whether or not
// anybody will read it again. Nobody will: a checkpoint tensor is copied to
// the device once. Left alone, a 65 GB load leaves 65 GB of file-backed
// pages behind it, which is the condition BOTH machine-wedge panics were in
// (and, at the end of a 34-row battery, the condition row 9 STARTED in).
//
// So the transfer path returns them: after the staging copy, the consumed
// range is invalidated, and the pages go back to the free list instead of
// waiting for a reclaimer to find them under pressure.
//
// THE SAFETY TEST IS THE REGION, NOT THE POINTER. `data` belongs to the
// caller, and a PJRT client may hand us anything -- a numpy array, a staged
// host copy, a mapped shard. `mach_vm_region_recurse` says which: an
// `external_pager` region is file-backed, its `protection` says whether the
// caller could have dirtied it, and `share_mode` separates the MAP_SHARED
// case (where the invalidate works) from the copy-on-write one (where it is
// a no-op and MADV_DONTNEED's deactivation is the best available). A range
// that fails any test is left alone.
//
// Nothing here can change what the caller READS: invalidating a clean file
// page drops a cached copy, and the next reference faults it back from the
// file. The probe checks that too (`PRIVATE reread matches=1`).
int64_t release_page_cache(const void* data, int64_t bytes) {
  // METALJAX_MEMDBG narrates the first few decisions and nothing after: a
  // load makes thousands of these, and what a flight log needs is whether the
  // discipline ENGAGED on this loader's buffers -- which the first transfer
  // already answers. (`released=` on the ingest-clear line carries the total.)
  static int64_t narrated = 0;
  const bool say = g_cfg.memdbg && narrated < 4;
  auto decline = [&](const char* why) -> int64_t {
    if (say) {
      narrated++;
      debug_line("[metaljax-gov] page cache: not released (" +
                 std::string(why) + ")");
    }
    return 0;
  };
  if (!g_gov.on || g_gov.advise_min <= 0 || data == nullptr) return 0;
  if (bytes < g_gov.advise_min) return decline("range under the threshold");
  const uintptr_t page = static_cast<uintptr_t>(g_page > 0 ? g_page : 16384);
  const uintptr_t lo = reinterpret_cast<uintptr_t>(data);
  const uintptr_t hi = lo + static_cast<uintptr_t>(bytes);
  // Whole pages INSIDE the range only: a partial page at either end may hold
  // a neighbouring tensor the loader has not read yet, and dropping it would
  // charge that read a fault for nothing.
  uintptr_t start = (lo + page - 1) & ~(page - 1);
  uintptr_t end = hi & ~(page - 1);
  if (end <= start || static_cast<int64_t>(end - start) < g_gov.advise_min)
    return decline("no whole pages inside the range");

  mach_vm_address_t addr = start;
  mach_vm_size_t size = 0;
  vm_region_submap_info_data_64_t info;
  mach_msg_type_number_t count = VM_REGION_SUBMAP_INFO_COUNT_64;
  natural_t depth = 0;
  if (mach_vm_region_recurse(mach_task_self(), &addr, &size, &depth,
                             reinterpret_cast<vm_region_recurse_info_t>(&info),
                             &count) != KERN_SUCCESS)
    return decline("the VM would not describe the range");
  if (addr > start) return decline("no region at that address");
  if (!info.external_pager) return decline("anonymous memory, not a mapping");
  if (info.protection & VM_PROT_WRITE)
    return decline("the mapping is writable, so its pages may be dirty");
  // Clamp to the region: a caller's tensor never spans two mappings, but the
  // arithmetic must not depend on that.
  const uintptr_t region_end = static_cast<uintptr_t>(addr + size);
  if (end > region_end) end = region_end & ~(page - 1);
  if (end <= start) return decline("the region ends before the range does");

  const size_t len = static_cast<size_t>(end - start);
  void* p = reinterpret_cast<void*>(start);
  if (info.share_mode == SM_COW) {
    // Copy-on-write mapping: the invalidate is a measured no-op here, so ask
    // for the deactivation instead -- the pages stay counted but move to the
    // head of the reclaim queue, which is the difference between a reclaimer
    // that scans and one that takes.
    if (madvise(p, len, MADV_DONTNEED) != 0)
      return decline("madvise(MADV_DONTNEED) failed");
    g_stats.pages_deactivated += static_cast<int64_t>(len);
    return static_cast<int64_t>(len);
  }
  if (msync(p, len, MS_INVALIDATE) != 0)
    return decline("msync(MS_INVALIDATE) failed");
  if (say) {
    narrated++;
    debug_line("[metaljax-gov] page cache: released " +
               std::to_string(len >> 20) + "MB of a mapped range");
  }
  g_stats.pages_released += static_cast<int64_t>(len);
  return static_cast<int64_t>(len);
}

// THE OTHER HALF, and the one the real loaders need: a SWEEP of this
// process's own mappings.
//
// `release_page_cache` above only sees the pages a caller hands to the
// transfer path, and the measured fact is that the loaders do not hand them
// over: keras-hub's converter reads a shard, casts it to the variable's dtype
// and gives `device_put` an ANONYMOUS copy, so the mapping it read through is
// never named at the PJRT boundary. Measured on row 4 (gemma4-E2B, 10.3 GB):
// 8 GB ingested, `released=0MB`, and the machine's file-backed pages up by
// exactly the checkpoint -- 25.9 -> 36.0 GB.
//
// So the governor asks the VM what THIS PROCESS has mapped, and invalidates
// the large read-only file mappings it finds. That is blunt by construction,
// and it is safe by the same argument as above: a clean file page's contents
// are in the file, so dropping it costs a re-fault and nothing else. The
// tests it must pass are the ones that say a re-fault is rare -- a checkpoint
// tensor is read once, and a load that streams 65 GB reads no page twice.
//
// What it skips, and why:
//   * WRITABLE mappings -- their pages may be dirty (data loss);
//   * EXECUTABLE mappings -- the dylibs of this process, whose pages would be
//     re-faulted on the next call into them (the plugin's own text is 46 MB);
//   * copy-on-write mappings, where the invalidate is a measured no-op;
//   * anything under `min_region_bytes` (default 64 MB): a checkpoint shard is
//     gigabytes, and everything smaller is somebody's resource file.
int64_t sweep_page_cache(int64_t min_region_bytes) {
  if (!g_gov.on || min_region_bytes <= 0) return 0;
  // At most once a second: the walk is cheap but not free, and the pages it
  // would find twice in a row are the ones it just invalidated.
  const uint64_t now = now_ns();
  if (now - g_sweep_ns < 1000000000ull) return 0;
  g_sweep_ns = now;
  const int64_t page = static_cast<int64_t>(g_page > 0 ? g_page : 16384);
  mach_vm_address_t addr = 0;
  int64_t total = 0, biggest = 0, regions = 0, mapped = 0;
  std::set<std::string> seen;   // one shadow window per file per sweep
  // `mach_vm_region` with VM_REGION_EXTENDED_INFO, not the recursing variant:
  // the extended info carries exactly the three fields the decision needs
  // (`external_pager`, `share_mode`, `pages_resident`) and the flat walk
  // cannot stall on a submap -- the recursing one did, and stopped 256
  // regions in, before the 4 GB mapping the sweep exists for.
  for (int guard = 0; guard < (1 << 16); guard++) {
    mach_vm_size_t size = 0;
    vm_region_extended_info_data_t info;
    mach_msg_type_number_t count = VM_REGION_EXTENDED_INFO_COUNT;
    mach_port_t object = MACH_PORT_NULL;
    if (mach_vm_region(mach_task_self(), &addr, &size, VM_REGION_EXTENDED_INFO,
                       reinterpret_cast<vm_region_info_t>(&info), &count,
                       &object) != KERN_SUCCESS)
      break;                                   // walked off the end
    regions++;
    const int64_t resident = static_cast<int64_t>(info.pages_resident) * page;
    if (info.external_pager) {
      mapped++;
      if (resident > biggest) biggest = resident;
    }
    const bool candidate =
        info.external_pager &&
        !(info.protection & (VM_PROT_WRITE | VM_PROT_EXECUTE)) &&
        static_cast<int64_t>(size) >= min_region_bytes && resident > 0;
    if (candidate && info.share_mode != SM_COW) {
      // A shared mapping answers for its own pages.  MS_SYNC before the
      // invalidate so that the call is lossless even if some OTHER mapper of
      // the same file has dirty pages: POSIX lets a bare MS_INVALIDATE
      // discard them, and nothing here knows who else has the file open.
      if (msync(reinterpret_cast<void*>(addr), static_cast<size_t>(size),
                MS_SYNC | MS_INVALIDATE) == 0)
        total += resident;
    } else if (candidate) {
      // ...and a COPY-ON-WRITE one does not: measured, MADV_FREE,
      // MADV_DONTNEED and MS_INVALIDATE all return 0 and drop nothing from a
      // MAP_PRIVATE file mapping (`private_probe.c`).  That is the mapping
      // safetensors gives keras-hub, i.e. the one every big load actually
      // uses -- 9.7 GB resident on row 4's 10.3 GB checkpoint.
      //
      // The pages belong to the FILE's object, though, not to the mapping, so
      // a MAP_SHARED window of our own onto the same file can invalidate them
      // and does: file-backed 32.21 -> 29.24 GB and the private reader's
      // residency to zero, with its contents intact and re-faultable
      // (`shadow_probe.c`).  The path comes from the kernel
      // (`proc_regionfilename`), the window is virtual (no read), and each
      // file is done once per sweep.
      char path[PATH_MAX] = {0};
      if (proc_regionfilename(getpid(), addr, path, sizeof(path)) > 0 &&
          seen.insert(std::string(path)).second) {
        const int fd = open(path, O_RDONLY);
        if (fd >= 0) {
          void* win = mmap(nullptr, static_cast<size_t>(size), PROT_READ,
                           MAP_FILE | MAP_SHARED, fd, 0);
          if (win != MAP_FAILED) {
            if (msync(win, static_cast<size_t>(size),
                      MS_SYNC | MS_INVALIDATE) == 0)
              total += resident;
            munmap(win, static_cast<size_t>(size));
          }
          close(fd);
        }
      }
    }
    addr += size;
  }
  if (total > 0) {
    g_stats.pages_released += total;
    g_stats.page_sweeps++;
  }
  if (g_cfg.memdbg)
    debug_line("[metaljax-gov] page cache: swept " +
               std::to_string(total >> 20) + "MB of mapped file pages (" +
               std::to_string(regions) + " regions, " +
               std::to_string(mapped) + " file-backed, biggest resident " +
               std::to_string(biggest >> 20) + "MB)");
  return total;
}

// --------------------------------------------------------------------------
// the ladder
// --------------------------------------------------------------------------

namespace {

std::string gb(int64_t bytes) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.1f", bytes / 1073741824.0);
  return std::string(buf);
}

std::string where_name(MemWhere where) {
  switch (where) {
    case MemWhere::kIngest: return "transfer";
    case MemWhere::kFlush: return "flush";
    case MemWhere::kExecute: return "execute";
    case MemWhere::kCopy: return "buffer copy";
  }
  return "?";
}

void meter(const char* tag, const MemSample& s, int64_t want,
           const std::string& suffix = std::string()) {
  if (!g_cfg.memdbg && !g_cfg.debug) return;
  // `active=`/`cache=` split what `foot=` holds between MLX's live arrays and
  // its buffer pool -- the difference between a process that NEEDS its
  // footprint and one that is merely retaining it.  Appended after `press=`
  // so a reader of the older fields reads them unchanged.
  debug_line("[metaljax-gov] " + std::string(tag) + ": want=" + gb(want) +
             "G foot=" + gb(s.footprint) + "G claimed=" + gb(s.claimed) +
             "G free=" + gb(s.free) + "G file=" + gb(s.file) +
             "G press=" + std::to_string(s.pressure) + " active=" +
             gb(static_cast<int64_t>(mx::get_active_memory())) + "G cache=" +
             gb(static_cast<int64_t>(mx::get_cache_memory())) + "G" +
             // ...and how far the live page counts moved `claimed` from the
             // kernel's rate-limited copy (`read_machine`; "copy" when they
             // could not be read).
             (s.live ? " copy_lag=" + gb(s.copy_lag) + "G" : " copy") +
             // ...and what the host-transfer staging pool keeps
             // (stage_pool.h): resident in `foot=`, held by no array, and
             // unmapped by this ladder's hard line and squeeze (and by the
             // pool itself after its idle limit or on system pressure).
             " pool=" + gb(stage_pool_bytes()) + "G" + suffix);
}

// Reclaim what this process can, at most once every 250 ms: a governor that
// dumped MLX's pool at every admitted transfer would be the P25 regression
// again (a whole-pool dump costs ~70 ms on an eager main).
//
// No Python collection on this line (`gc_collect`, program.h): the squeeze is
// where a steady state brushes the governor -- every admit of a pressured
// decode loop lands here -- and one collection every 250 ms cost such a loop
// 8% per step at a 1M-object heap (15 ms a collection;
// logs/jax0120/donfollow/review1-semantics/squeeze.log), more at a bigger
// one.  The hard line collects (`reclaim_hard`), which is where a run would
// otherwise stall or be refused.
void reclaim(const char* why) {
  const uint64_t now = now_ns();
  if (now - g_reclaim_ns < 250000000ull) return;
  g_reclaim_ns = now;
  g_stats.mem_reclaims++;
  mx::clear_cache();
  // ...and the staging pool (stage_pool.h): blocks kept for the next
  // transfer of their size, which only make that transfer faster.
  g_stats.mem_pool_unmapped_bytes += stage_pool_trim();
  // ...and the page cache this process filled, which on a load is the larger
  // half by far: MLX's pool holds megabytes there, the mapped checkpoint
  // gigabytes.  Same lever as the ingest cadence's, asked for here because
  // pressure can arrive between two transfers (or in a phase that makes none).
  sweep_page_cache(g_gov.sweep_min);
  if (g_cfg.memdbg) debug_line("[metaljax-gov] reclaimed: " + std::string(why));
}

// --------------------------------------------------------------------------
// past the hard line: collect, settle, then reclaim
// --------------------------------------------------------------------------
//
// `reclaim` above is the SOFT line's lever, and both of its properties are
// wrong past a hard line, where the caller is about to stall or fail:
//
//  * its 250 ms rate limit. It exists so a steady state that brushes the
//    squeeze line does not dump MLX's pool at every admit (P25's 70 ms a
//    clear). Past a hard line there is no steady state to protect, and the
//    limit is what refused the texmo train chunk: one loop sync point's
//    hard line reclaimed and stalled until the footprint fell, the NEXT sync
//    point was over the line again inside 250 ms of that reclaim, and its
//    reclaim was skipped -- then five seconds of stall with 5.1 GB in MLX's
//    cache and 0.03 GB live, and a refusal that said the process holds
//    5.4 GB and needs 0.0 GB more.
//  * its timing. A clear can only return buffers that are IN the cache, and
//    at a governor call site they often are not yet: a loop sync point
//    leaves the chunks it submitted asynchronously still running (their
//    transients are ACTIVE), and even after a blocking eval the buffers
//    reach the cache only later -- MLX's blocking eval returns when the
//    device SIGNALS the last command buffer's event, and the buffers are
//    released afterwards, in that buffer's completion handler (control.cc
//    `run_single_bounded` measured the gap: active memory read right after a
//    blocking eval showed 0 MB for a 375 MB iteration). A few milliseconds
//    later the handlers have moved everything into the cache, and nothing
//    was going to clear it again.
//
// So past a hard line the governor SETTLES the device -- waits for the work
// in flight and then for its completion handlers -- and clears after, with no
// rate limit; and it does so again on every stall tick, so that what finishes
// during a stall goes back to the OS at once.  Before the settle, at an
// execute's collection points, it asks for a Python collection, the one step
// that IS rate-limited (once a second: `reclaim_hard`).
//
// THE WAIT, and why it cannot wedge. `mx::synchronize()` commits this
// thread's stream and blocks until its last command buffer completes. It
// waits on a COMMAND BUFFER, never on an array's event: the wedge
// `loop_submit` guards against (an `async_eval` that threw mid-walk leaves
// arrays with events nothing will signal, and `Event::wait` has no timeout)
// is a host-side wait on one of those events, which this is not. Nor can the
// command buffer itself be waiting on one: within a stream MLX orders work by
// position and encodes no event waits; it encodes a GPU-side wait only for an
// input ANOTHER stream produced, whose signal that stream's eval committed
// before it returned. (The exception is the same abandoned walk, an event
// whose signal was never encoded -- and a stream that has encoded a wait on
// one of those is wedged at its next blocking read whatever the governor
// does; the governor cannot turn a healthy stream into that.) The handler
// wait after it is a poll with a cap. control.cc's submit-ahead recovery
// makes the same call for the same reason (retiring whatever an abandoned
// walk encoded).
//
// THE STREAM, and why every caller must hold the submission lock. The stream
// `synchronize` commits is THIS thread's, but a thread-unsafe stream is
// evaluable from any thread (metal_stream.h), and another thread reading one
// of this thread's results encodes into this stream's encoder. Every
// `governor_admit` call site holds `SubmissionLock()`, so in the shipped
// configuration no other thread is encoding:
//   * the transfers (metal_client.cc `BufferFromHostBuffer`; metal_buffer.cc
//     `CopyToMemorySpace`, whose gate moved inside the lock for this);
//   * program entry (metal_executable.cc `RunOnce`), and the pack wave it
//     runs (metal_stacked.cc, metal_proj.cc) -- which also holds the
//     executable's `fuse_mu_`, a lock nothing on the device side takes;
//   * hard flushes (program.cc, right after a blocking eval);
//   * loop sync points (runtime.cc `loop_account`), which on a pipelined or
//     windowed loop run with the loop's own submissions in flight: the
//     settle waits for them, so past a hard line the loop gives up its
//     host/device overlap at that sync point -- the degrade.
// None of them is inside an MLX eval or an `mx::compile` trace. Under
// METALJAX_CONCURRENT_EXECUTE=1 that lock owns nothing, so the governor does
// not commit -- it only polls, bounded, for what is already committed to
// finish -- and a stall tick picks up whatever completes later.
//
// The lock means ONE THREAD IN MLX, not one PROGRAM in flight (0.12.0): a run
// paused inside a host callback has yielded it (program.h `SubmissionYield`),
// and so has one waiting for a Python collection at a collection point
// (program.h `gc_collect`: a cap recovery, or this ladder's hard line reached
// from an execute), so another thread can be admitted and run a whole program
// while the paused run's intermediates stay live.  The admission sees those
// transients in the sample like any other process memory, and a thread
// stalled at a hard line keeps the lock for up to METALJAX_MEM_STALL_MS --
// during which the paused run cannot take it back to finish and release its
// own.  So under pressure, with callbacks on several threads, the stall can
// end in a refusal that strict per-program serialization would have avoided
// by waiting.  Bounded either way: a clean RESOURCE_EXHAUSTED, never a wedge.

// The flag `SubmissionLock` reads (metal_stream.cc), read the same way.
bool submission_serialized() {
  static const bool serialized = [] {
    const char* v = std::getenv("METALJAX_CONCURRENT_EXECUTE");
    return !(v != nullptr && std::string(v) == "1");
  }();
  return serialized;
}

// How long the settle waits for completion handlers once the device is done
// with its buffers (or, under concurrent execute, for committed work at all).
// Handlers run microseconds after the device finishes; the cap is for a
// queue some other thread keeps busy, where waiting for "idle" could last as
// long as that thread runs -- a stall tick settles again 10 ms later.
constexpr uint64_t kSettleCapNs = 50ull * 1000 * 1000;

// Wait for the device: this thread's stream drained (when that is safe, see
// above), then every committed command buffer's completion handler run.
// Returns whether the handlers all ran inside the cap.
bool settle_device() {
  if (submission_serialized()) {
    try {
      mx::synchronize();
    } catch (const std::exception& e) {
      // A command buffer that FAILED reports here -- the device's error, not
      // the governor's, and the events MLX poisoned with it still raise it
      // to whoever waits on that work. The settle has done its job either
      // way: a failed buffer has completed.
      if (g_cfg.memdbg || g_cfg.debug)
        debug_line(std::string("[metaljax-gov] settle: the device reported: ") +
                   e.what());
    }
  }
  const uint64_t t0 = now_ns();
  mx::metal::DispatchStats d = mx::metal::dispatch_stats();
  while (d.completed_command_buffers < d.command_buffers) {
    if (now_ns() - t0 >= kSettleCapNs) return false;
    struct timespec ts = {0, 20000L};   // 20 us, as DispatchSnapshotSettled
    nanosleep(&ts, nullptr);
    d = mx::metal::dispatch_stats();
  }
  return true;
}

// What one hard-line reclaim did, for the narration.
struct HardReclaim {
  int64_t settle_ns = 0;
  bool settled = true;
  int64_t cache_found = 0;     // MLX's cache once the collection (if one ran)
                               // was over: what it freed lands there too
  int64_t cache_settled = 0;   // ...once the device had settled
  int64_t live = 0;            // MLX's active memory after the settle
  int64_t pool = 0;            // the staging pool's blocks unmapped
};

// When the hard line last asked for a Python collection (`reclaim_hard`).
// Atomic, and CLAIMED before the collection rather than stamped after it: a
// thread waits for its collection with the submission lock yielded, so two
// threads can be inside the ladder at once, and a second one arriving during
// the first's collection would otherwise pass the check and ask for a second
// collection right behind it.
std::atomic<uint64_t> g_collect_ns{0};

// Past a hard line, in this order: collect, settle, clear, unmap.  The levers
// `reclaim` pulls (MLX's pool, this process's mapped pages) plus a Python
// collection (`gc_collect`), which frees the device memory dead cycles still
// pin.  The collection is rate-limited where the rest is not, to once a
// second across every hard-line entry and stall tick: it walks the whole heap
// (15-80 ms in a jax process, stopping every other Python thread), a run that
// sits at the line would otherwise pay one per sync point, and what a tick is
// for -- the device's tail reaching MLX's pool -- the clear returns without
// it.  It runs FIRST, because the thread waits for it with the submission
// lock yielded (program.h `gc_collect`): the settle and the clear then run
// with the lock held again, as THE STREAM above requires, and see what the
// collection freed.  Only at an execute's collection points
// (`GcCollectPoints`): a transfer's, a host read's or a pack wave's hard line
// reclaims without it (and gives the claimed second back).
//
// The staging pool (stage_pool.h) is unmapped LAST, after the clear: the
// collection and the settle are what drop the transferred arrays a dead
// cycle or the device's tail still held, and a dropped array gives its
// staging block back to the pool (the array's deleter), so unmapping before
// them would miss exactly those blocks.  Its blocks are host pages no Metal
// buffer wraps any more, so nothing the device runs can be holding them.
// Without this lever a freed transfer's block counted against all three of
// the governor's lines and nothing here could give it back: "put 2 GB,
// delete, put 0.9 GB" was refused under a budget it fits in
// (notes/staging-pool-2026-11.md).
HardReclaim reclaim_hard() {
  HardReclaim r;
  uint64_t last = g_collect_ns.load(std::memory_order_relaxed);
  const uint64_t now = now_ns();
  if (now - last >= 1000000000ull &&
      g_collect_ns.compare_exchange_strong(last, now,
                                           std::memory_order_relaxed)) {
    uint64_t claimed = now;
    if (!gc_collect())
      g_collect_ns.compare_exchange_strong(claimed, last,
                                           std::memory_order_relaxed);
  }
  r.cache_found = static_cast<int64_t>(mx::get_cache_memory());
  const uint64_t t0 = now_ns();
  r.settled = settle_device();
  r.settle_ns = static_cast<int64_t>(now_ns() - t0);
  r.cache_settled = static_cast<int64_t>(mx::get_cache_memory());
  r.live = static_cast<int64_t>(mx::get_active_memory());
  g_reclaim_ns = now_ns();   // ...and the soft line's reclaim has nothing
                             // left to do for the next 250 ms either
  g_stats.mem_reclaims++;
  g_stats.mem_settle_ns += r.settle_ns;
  mx::clear_cache();
  g_stats.mem_cleared_bytes +=
      std::max<int64_t>(0, r.cache_settled -
                               static_cast<int64_t>(mx::get_cache_memory()));
  r.pool = stage_pool_trim();
  g_stats.mem_pool_unmapped_bytes += r.pool;
  sweep_page_cache(g_gov.sweep_min);
  return r;
}

std::string ms(int64_t ns) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.1f", ns / 1e6);
  return std::string(buf);
}

void narrate_reclaim(const std::string& why, const HardReclaim& r) {
  if (!g_cfg.memdbg) return;
  debug_line("[metaljax-gov] reclaimed: " + why + " (settled in " +
             ms(r.settle_ns) + " ms" + (r.settled ? "" : ", handlers pending") +
             "; MLX cache " + gb(r.cache_found) + " GB found, " +
             gb(r.cache_settled) + " GB once settled, cleared to " +
             gb(static_cast<int64_t>(mx::get_cache_memory())) +
             " GB; live " + gb(r.live) + " GB; staging pool " + gb(r.pool) +
             " GB unmapped)");
}

// The hard lines. `want` is what the caller is about to make resident.
bool over_hard_line(const MemSample& s, int64_t want, std::string* why) {
  if (g_gov.budget > 0 && s.footprint > 0 && s.footprint + want > g_gov.budget) {
    if (why)
      *why = "this process would hold " + gb(s.footprint + want) +
             " GB, over the " + gb(g_gov.budget) +
             " GB METALJAX_MEM_BUDGET_MB budget";
    return true;
  }
  if (g_gov.sys_ceiling > 0 && s.claimed + want > g_gov.sys_ceiling) {
    if (why)
      *why = "the machine would have " + gb(s.claimed + want) +
             " GB of unreclaimable memory claimed, over the " +
             gb(g_gov.sys_ceiling) + " GB METALJAX_MEM_SYS_MB ceiling";
    return true;
  }
  return false;
}

// The soft line: the regime both wedges happened in -- physical memory full,
// the free list drained, a load still pulling pages in. Not an error: the
// answer is to slow down and hand pages back.
bool under_pressure(const MemSample& s, int64_t want) {
  if (g_gov.free_floor > 0 && s.free - want < g_gov.free_floor) return true;
  return s.pressure > 1;
}

// ...and the HARDER soft line, for the one degrade step that costs a running
// program rather than a load: giving up MLX's buffer pool (`flush_bound`).
//
// The two are separated because "free is under the floor" is a NORMAL state
// on a machine with a warm page cache -- clean file pages are reclaimable on
// demand, and after a few big loads this machine sits at 50+ GB of them with
// single-digit free. Pacing a LOAD there is cheap and the contract prefers it;
// trimming a training step's pool there would cost the maxtext row 1.8x
// (P27's measurement, in reverse) for a machine that is not actually in
// trouble. So the pool goes back only when the free list is genuinely
// scraping -- a quarter of the floor -- or when the kernel itself says so.
bool being_squeezed(const MemSample& s) {
  if (g_gov.free_floor > 0 && s.free < g_gov.free_floor / 4) return true;
  return s.pressure > 1;
}

// A request this big always takes a fresh sample, and no fast-path
// allowance is ever bigger.
constexpr int64_t kForceSample = 256LL << 20;

// The fast path's allowance on the strength of one sample: the distance from
// `s` to the NEAREST line the slow path enforces -- the budget (against the
// footprint), the ceiling (against claimed) and the soft line (free above
// the floor) -- capped at kForceSample, which is also what it is when no
// line is set.  Each term is the largest `want` that `over_hard_line` /
// `under_pressure` still let through on that sample, so an admit that keeps
// the bytes admitted since it within this is one the slow path would have
// made too.  That holds for the machine lines only because `s`'s `claimed`
// and `free` are the LIVE ones (`read_machine`); on the kernel's copy of the
// counters, which can be a second old, it would not.  Negative past a line,
// NOT clamped to zero: there even a `want` of 0 is the slow path's to
// answer.  (The fourth input, the kernel's own pressure level, has no byte
// distance; it is the `g_pressured` verdict the fast path checks first.)
// The machine lines are shared and the allowance is not: N governed
// processes loading at once against one METALJAX_MEM_SYS_MB can each spend
// it on their own reading, so together they can pass that line by up to N
// times one allowance (two processes of 16 MB puts: +168..+236 MB over
// three runs, where the governor before the allowance and the live counts
// ran +2.4..+2.5 GB past -- logs/jax0120/ingest/review4-semantics/
// twoproc.log).
int64_t headroom_of(const MemSample& s) {
  int64_t room = kForceSample;
  if (g_gov.budget > 0 && s.footprint > 0)
    room = std::min(room, g_gov.budget - s.footprint);
  if (g_gov.sys_ceiling > 0)
    room = std::min(room, g_gov.sys_ceiling - s.claimed);
  if (g_gov.free_floor > 0) room = std::min(room, s.free - g_gov.free_floor);
  return room;
}

// Pace the caller so the reclaimer keeps up. The rate is CUMULATIVE, exactly
// like the bench harness's BENCH_STREAM_THROTTLE_GBPS (which row 9 ran under
// the night it panicked -- at 0.30 GB/s, from OUTSIDE the library, where it
// could not see that the page cache was already full): a caller that is
// already slower than the cap pays nothing, and one that is faster is held to
// it. Engages only while the soft line is crossed.
void pace(int64_t want) {
  if (g_gov.throttle_bps <= 0 || want <= 0) return;
  const uint64_t now = now_ns();
  if (g_throttle_ns < now) g_throttle_ns = now;   // fresh episode
  const uint64_t cost =
      static_cast<uint64_t>(1e9 * static_cast<double>(want) /
                            static_cast<double>(g_gov.throttle_bps));
  g_throttle_ns += cost;
  if (g_throttle_ns <= now) return;
  uint64_t sleep_ns = g_throttle_ns - now;
  if (sleep_ns > 1000000000ull) sleep_ns = 1000000000ull;   // 1 s per call
  struct timespec ts;
  ts.tv_sec = static_cast<time_t>(sleep_ns / 1000000000ull);
  ts.tv_nsec = static_cast<long>(sleep_ns % 1000000000ull);
  nanosleep(&ts, nullptr);
  g_stats.mem_throttle_ns += static_cast<int64_t>(sleep_ns);
  g_stats.mem_throttles++;
}

}  // namespace

// program.h `retire_failed_eval`: committed in EVERY mode.  THE STREAM's
// rule (above) keeps the governor's settle from committing under
// METALJAX_CONCURRENT_EXECUTE=1, where another thread may be encoding into
// this stream -- but a failed eval left in the stream poisons the next eval
// on it SILENTLY (a pack wave's outputs at relative error 1.0, 3 runs of 3:
// logs/jax0120/donfollow/pr1-semantics/pk.log), and a concurrent encoder is
// a hazard that mode's every eval on this stream already carries
// (metal_stream.h).  Wrong values are the worse of the two.
bool retire_failed_eval() {
  bool clean = true;
  auto commit_and_wait = [&clean] {
    try {
      mx::synchronize();
    } catch (const std::exception& e) {
      // The one error a commit-and-wait reports: a command buffer that
      // failed on the device (MLX's encoder, backend/metal/device.cpp).
      if (std::string(e.what()).find("Command buffer execution failed") ==
          std::string::npos)
        throw;
      clean = false;
    }
  };
  commit_and_wait();
  // A buffer's completion handler records its failure, and may run after the
  // wait above returned: wait for every handler (bounded, as the settle
  // does), then look once more -- nothing has encoded since, so MLX has not
  // reset the record (it does at the next new encoder).
  const uint64_t t0 = now_ns();
  mx::metal::DispatchStats d = mx::metal::dispatch_stats();
  while (d.completed_command_buffers < d.command_buffers &&
         now_ns() - t0 < kSettleCapNs) {
    struct timespec ts = {0, 20000L};
    nanosleep(&ts, nullptr);
    d = mx::metal::dispatch_stats();
  }
  commit_and_wait();
  if (!clean && (g_cfg.debug || g_cfg.memdbg))
    debug_line("[metaljax] a command buffer failed on the device after an "
               "eval threw: its values are lost");
  return clean;
}

void retire_after_throw(const char* where, bool lock) noexcept {
  // Never throws (program.h): one caller is a destructor running during an
  // unwind (metal_qmm.cc `~NoCache`), where anything escaping -- a commit's
  // error, or a narration's bad_alloc -- is std::terminate.
  try {
    struct Hold {
      bool on;
      explicit Hold(bool want)
          : on(want && g_submission_yield.hold != nullptr &&
               g_submission_yield.unhold != nullptr) {
        if (on) g_submission_yield.hold();
      }
      ~Hold() {
        if (on) g_submission_yield.unhold();
      }
    } hold(lock);
    bool clean = true;
    try {
      clean = retire_failed_eval();
    } catch (const std::exception& e) {
      // Whatever else the commit reports, this boundary is already on its
      // way out with an error of its own; the device's word is narration.
      if (g_cfg.debug || g_cfg.memdbg)
        debug_line(std::string("[metaljax] retiring after a failed eval (") +
                   where + "): " + e.what());
      return;
    }
    if (!clean && (g_cfg.debug || g_cfg.memdbg))
      debug_line(std::string("[metaljax] the failed eval's command buffer (") +
                 where + ") failed too; nothing reads what it held");
  } catch (...) {
  }
}

bool is_oom(const std::exception& e) {
  // A host callback's text is the user's (program.h): a callback that fails
  // because a program IT ran was refused is still a failed callback --
  // INTERNAL, as on XLA:CPU, not this run's RESOURCE_EXHAUSTED.
  if (is_host_callback_error(e)) return false;
  return std::string(e.what()).find("metaljax out of memory") !=
         std::string::npos;
}

bool governor_fits(int64_t want) {
  if (!g_gov.on) return true;
  const MemSample s = governor_sample(/*force=*/false);
  // ...plus what `governor_admit` has let through since that sample, which
  // the sample cannot have seen: the same view of the machine the fast path
  // admits on (0 on a decode loop, which transfers nothing).
  want += g_admitted.load(std::memory_order_relaxed);
  if (over_hard_line(s, want, nullptr)) return false;
  // The squeeze line with `want` applied, not the soft line: a warm page
  // cache keeps the free list under the floor on a machine that is not in
  // trouble (see `being_squeezed`), and a decode step must not lose its
  // speculation to that.
  if (g_gov.free_floor > 0 && s.free - want < g_gov.free_floor / 4)
    return false;
  return s.pressure <= 1;
}

bool governor_pressured() {
  return g_gov.on && g_pressured.load(std::memory_order_relaxed);
}
bool governor_squeezed() {
  return g_gov.on && g_squeezed.load(std::memory_order_relaxed);
}

MemSample governor_sample(bool force) {
  std::lock_guard<std::mutex> lock(g_mu);
  const uint64_t now = now_ns();
  if (force || now - g_last_ns.load(std::memory_order_relaxed) >=
                   static_cast<uint64_t>(g_gov.sample_ns)) {
    g_sample = read_machine();
    g_stats.mem_samples++;
    if (g_sample.counters_sig != g_counters_sig) {
      g_counters_sig = g_sample.counters_sig;
      g_stats.mem_samples_new++;
    }
    g_pressured.store(under_pressure(g_sample, 0), std::memory_order_relaxed);
    g_squeezed.store(being_squeezed(g_sample), std::memory_order_relaxed);
    // The allowance starts over: this sample has seen every byte admitted
    // before it -- the budget through the footprint, the machine lines
    // through the live page counts (`read_machine`).  (Every caller holds
    // the submission lock from its admit until its bytes are resident, so no
    // admit is between the two when a sample is taken.  The two things that
    // yield the lock never fall inside that stretch: a host callback runs
    // inside a tape, whose admits bring no bytes (`want` 0), and a Python
    // collection runs inside the admit's own ladder -- before its bytes are
    // counted, and followed by a fresh sample -- or at a cap recovery, after
    // a failed allocation whose bytes never became resident: a sample then
    // sees fewer bytes than were admitted, the conservative side.)
    g_headroom.store(headroom_of(g_sample), std::memory_order_relaxed);
    g_admitted.store(0, std::memory_order_relaxed);
    g_last_ns.store(g_sample.stamp_ns, std::memory_order_release);
  }
  return g_sample;
}

namespace {

// The gate. Called before a transfer stages, at every hard flush, at every
// loop sync point and at program entry.
//
//   1. TRIM     -- give back what this process is holding for convenience
//                  (MLX's pool, its mapped pages; past a hard line reached
//                  from an execute, dead Python cycles too), then look again.
//   2. PACE     -- past the soft line, hold the caller to a cumulative rate
//                  so the reclaimer is not racing a 1.2 GB/s streamer. This
//                  is the DEGRADE the contract prefers.
//   3. STALL    -- past a hard line, wait (bounded, narrated) for the
//                  machine to come back: the memory may belong to a phase
//                  that is about to end, and a slow answer beats an error.
//                  Before it and at every tick of it, SETTLE the device and
//                  clear MLX's pool (`reclaim_hard`): what the process is
//                  retaining rather than using goes back first.
//   4. REFUSE   -- still past the hard line: throw, which the PJRT boundary
//                  turns into RESOURCE_EXHAUSTED naming what was needed,
//                  what was available and which variable moves the line.
//
// `admit_checked` is all four; `governor_admit` below puts the fast path in
// front of it.
void admit_checked(int64_t want, MemWhere where, bool force) {
  MemSample s = governor_sample(force);
  // A CACHED sample is judged together with what has been admitted since it
  // was taken, which it cannot have seen (the pressured caller's case: it
  // skips the fast path and arrives here inside the sample window).  If the
  // two together reach a hard line, look again before acting on it -- a
  // fresh sample has seen those bytes, and the ladder below is not cheap.
  // This is what keeps a pressured load's hard-line check from lagging it by
  // one admit: under the soft line every admit lands here, and the soft path
  // below re-reads BEFORE the bytes it lets through exist, so without this
  // the next admit would be judged on a sample short of them (up to one
  // admit under 256 MB past the line).  It is not pinned by a test that
  // fails without it -- at 16 MB pieces one piece is inside the precision
  // bounds -- but its count (`Stats::mem_pending_rereads`, the `reread=` of
  // the refusal's meter line and of the ingest-clear line) is asserted where
  // it must fire: ingest_test.py case 7's paced-ceiling arm.
  const int64_t pending = g_admitted.load(std::memory_order_relaxed);
  if (pending > 0 && over_hard_line(s, want + pending, nullptr)) {
    g_stats.mem_pending_rereads++;
    s = governor_sample(/*force=*/true);
  }
  std::string why;
  if (!over_hard_line(s, want, &why)) {
    if (!under_pressure(s, want)) return;
    // The SOFT line, where the cheap half of the ladder lives -- and where
    // being cheap is the requirement, because a warm page cache puts the free
    // list under the floor on a machine that is not in trouble, and a decode
    // step must not pay for that. So:
    //
    //   * the page-cache sweep always (it costs a region walk and gives the
    //     machine back gigabytes),
    //   * MLX's pool only when genuinely squeezed -- dumping it is P25's
    //     70 ms-a-clear regression if it happens on a steady-state row,
    //   * the pace only on a TRANSFER or a buffer copy, i.e. only a load
    //     (or a loop of device_put copies, which moves as many bytes, or a
    //     host read re-deriving a laid-out buffer) can be slowed -- never an
    //     execute, whose own re-derivations admit as kExecute.
    sweep_page_cache(g_gov.sweep_min);
    if (being_squeezed(s)) reclaim("squeeze");
    s = governor_sample(/*force=*/true);
    if (!under_pressure(s, want)) return;
    g_stats.mem_degrades++;
    meter("pressure", s, want);
    if (where == MemWhere::kIngest || where == MemWhere::kCopy) pace(want);
    return;
  }

  // Hard line. Collect (an execute's, at most once a second), settle and
  // reclaim, then stall -- settling and reclaiming again at every tick --
  // then refuse (see `reclaim_hard` for that order, and why the collection
  // is its one rate-limited step).
  const uint64_t t_hard = now_ns();
  // `cleared=` below counts both levers that give memory back: MLX's pool
  // and the staging pool.
  auto cleared_now = [] {
    return g_stats.mem_cleared_bytes + g_stats.mem_pool_unmapped_bytes;
  };
  const int64_t cleared0 = cleared_now();
  narrate_reclaim("hard line", reclaim_hard());
  s = governor_sample(/*force=*/true);
  if (!over_hard_line(s, want, &why)) {
    g_stats.mem_degrades++;
    meter("hard line cleared", s, want,
          " cleared=" + gb(cleared_now() - cleared0) + "G in " +
              ms(static_cast<int64_t>(now_ns() - t_hard)) + "ms");
    return;
  }
  meter("hard line", s, want);
  const uint64_t deadline = now_ns() +
      static_cast<uint64_t>(g_gov.stall_ms) * 1000000ull;
  uint64_t last_say = 0;
  int64_t ticks = 0;
  auto stalled = [&]() {
    return " stalled=" + ms(static_cast<int64_t>(now_ns() - t_hard)) +
           "ms ticks=" + std::to_string(ticks) + " cleared=" +
           gb(cleared_now() - cleared0) + "G";
  };
  // The tick is 10 ms, not the 100 it was, because the commonest stall is
  // now the governor waiting for ITSELF: a cleared pool leaves the numbers
  // the hard lines read only as the OS takes the released Metal buffers'
  // pages back, which it does asynchronously. Measured (5 GB cleared, three
  // runs): `clear_cache` returns in 0.2 ms, this process's footprint falls
  // 40-250 ms later, and the machine's wired count -- the bulk of `claimed`,
  // which METALJAX_MEM_SYS_MB is read against -- ~1.0 s later. A tick is
  // cheap: a settle with nothing in flight commits one empty command buffer
  // and returns in ~0.1 ms, a clear of an empty pool is microseconds, the
  // page-cache sweep limits itself to once a second, and a sample is a few
  // syscalls.  (A second is also how often the kernel lets this process read
  // a fresh COPY of its page counters -- see `read_machine` -- so that wired
  // count may simply not have been readable sooner; `claimed` is read
  // through the live free count now, which shows a page back the moment it
  // reaches the free list.)
  constexpr uint64_t kTickNs = 10ull * 1000 * 1000;
  while (now_ns() < deadline) {
    const uint64_t t_tick = now_ns();
    const uint64_t left = deadline - t_tick;
    const uint64_t nap = left < kTickNs ? left : kTickNs;
    struct timespec ts = {0, static_cast<long>(nap)};
    nanosleep(&ts, nullptr);
    ticks++;
    // What finished while this thread slept -- the tail of its own stream,
    // or memory another process gave back -- is only returned to the OS if
    // somebody clears MLX's pool, and past the hard line that is the
    // governor.  (Its collection runs at most once a second: `reclaim_hard`.)
    const HardReclaim r = reclaim_hard();
    if (r.cache_settled >= (1LL << 20))
      narrate_reclaim("stall tick " + std::to_string(ticks), r);
    g_stats.mem_stall_ns += static_cast<int64_t>(now_ns() - t_tick);
    s = governor_sample(/*force=*/true);
    if (!over_hard_line(s, want, &why)) {
      g_stats.mem_stalls++;
      meter("stall cleared", s, want, stalled());
      return;
    }
    if (now_ns() - last_say > 1000000000ull) {
      last_say = now_ns();
      debug_line("[metaljax-gov] waiting for memory at " + where_name(where) +
                 ": " + why);
    }
  }
  g_stats.mem_refusals++;
  // ...with the count of re-reads the admits since a cached sample forced
  // (see the top of this function), which ingest_test.py case 7 asserts.
  meter("refused", s, want,
        stalled() + " reread=" + std::to_string(g_stats.mem_pending_rereads));
  // What the process holds, split five ways: MLX's live arrays (what the
  // program really needs, transferred arrays included: their no-copy wraps
  // count there), MLX's buffer pool and the staging pool's kept blocks
  // (retention -- and both just cleared, so a large number in either would
  // be a governor bug), the staging blocks metaljax holds that MLX does not
  // count (a transfer's block taken before its admit, as this one's may be,
  // and the unused tail of a reused block longer than its array:
  // stage_pool.h `stage_held_bytes`), and the rest of the footprint, which
  // nothing here can give back: the runtime itself, the caller's host
  // arrays, and host memory the caller FREED that macOS's allocator keeps.
  // That last part is invisible from inside the process -- the allocator
  // (xzone, macOS 26) keeps freed blocks of 2 MiB to 4 GiB in its "huge
  // cache", counted in the footprint until the kernel takes them back, and
  // `malloc_zone_pressure_relief` returns 0 there -- so the message names
  // the escape hatch, which only works when set before the process starts
  // (notes/staging-pool-2026-11.md).  The sentence is left out when that
  // part is too small to matter.
  const int64_t live = static_cast<int64_t>(mx::get_active_memory());
  const int64_t pool = static_cast<int64_t>(mx::get_cache_memory());
  const int64_t kept = stage_pool_bytes();
  const int64_t held = stage_held_bytes();
  const int64_t other =
      std::max<int64_t>(0, s.footprint - live - pool - kept - held);
  // A transfer that reuses a kept block wants nothing new, and an execute
  // over the line may want only megabytes: say so, rather than "Needed 0.0
  // GB more".
  const std::string needed =
      want <= 0 ? std::string("This step needs no memory the process does "
                              "not already hold: the process is over that "
                              "line already")
      : want < (int64_t{50} << 20)
          ? "Needed " + std::to_string((want + (int64_t{1} << 20) - 1) >> 20) +
                " MB more"
          : "Needed " + gb(want) + " GB more";
  const std::string hidden =
      other >= (int64_t{256} << 20)
          ? " The other " + gb(other) +
                " GB is held by neither MLX nor metaljax: the runtime "
                "itself, host arrays, and host memory the program freed that "
                "macOS's allocator still keeps (freed blocks of 2 MB to 4 GB "
                "stay in the footprint; start the process with "
                "MallocLargeCache=0 in its environment to have them returned "
                "at once)."
          : "";
  throw std::runtime_error(
      "metaljax out of memory at " + where_name(where) + ": " + why + ". " +
      needed + "; the machine has " + gb(s.total) + " GB total, " +
      gb(s.free) + " GB free and " + gb(s.file) +
      " GB in the page cache, and this process holds " + gb(s.footprint) +
      " GB (" + gb(live) + " GB in live MLX arrays, " + gb(pool) +
      " GB in MLX's buffer cache, " + gb(kept) +
      " GB kept in the host-transfer staging pool, " + gb(held) +
      " GB in staging blocks of transfers under way and unused tails of "
      "reused ones, " + gb(other) + " GB other)." + hidden +
      " Raise METALJAX_MEM_BUDGET_MB / METALJAX_MEM_SYS_MB to allow more "
      "(at the risk of paging the machine), or run a smaller model.");
}

}  // namespace

// The fast path: a few loads, at most one atomic add and a compare.
// Sampling every call would put a pair of syscalls (~4 us) on programs whose
// whole execute is 100 us, so a call inside the sample window is answered
// from the last sample -- but only for as many bytes as that sample has ROOM
// for: the bytes admitted since it (`g_admitted`) plus this `want` must stay
// within its headroom to the nearest line (`headroom_of`, at most
// kForceSample).
// Past that the call takes a fresh sample, which resets the count.
//
// The count is what a stale sample used to miss. Without it, every request
// under 256 MB inside the 20 ms window was admitted on the last sample
// alone, and once ingest became a memcpy (metal_client.cc StridedGather) a
// window let hundreds of MB through: a loop of 16 MB device_puts under
// METALJAX_MEM_BUDGET_MB=3072 ended 200-250 MB past the budget, where the
// element-gather ingest and METALJAX_MEM_SAMPLE_US=0 both stopped at it
// (logs/jax0120/layouts/review3-regr/overshoot.log, overshoot2.log;
// ingest_test.py's "small pieces" case is the regression test).  The
// machine lines needed one thing more: a fresh SAMPLE can still carry
// kernel counters a second old, so the count alone let a load run gigabytes
// past METALJAX_MEM_SYS_MB and the free floor
// (logs/jax0120/ingest/review1-semantics/gov-probes3.log); reading the page
// counts LIVE (`read_machine`) is that half -- ingest_test.py's "machine
// lines" case its test, with the "no double count" case for the other
// direction.
//
// It is CONSERVATIVE, and that is what makes it safe to read on behalf of
// a program entry, a hard flush or a loop sync point, which ask with
// `want` = 0 (a tape's peak is not knowable at entry): it counts bytes when
// they are ADMITTED and never takes them back, so a buffer freed, donated or
// churned since the sample still counts as newly resident. It can only
// over-state what the sample has not seen, and the worst it costs one of
// those callers is an early sample. What it does not count -- a running
// program's own growth -- was never the fast path's to see; the flushes and
// loop sync points check that against a fresh sample at the window's pace,
// as before.
void governor_admit(int64_t want, MemWhere where) {
  if (!g_gov.on) return;
  const uint64_t now = now_ns();
  bool recount = false;
  if (want < kForceSample &&
      now - g_last_ns.load(std::memory_order_acquire) <
          static_cast<uint64_t>(g_gov.sample_ns) &&
      !g_pressured.load(std::memory_order_relaxed)) {
    const int64_t before =
        want > 0 ? g_admitted.fetch_add(want, std::memory_order_relaxed)
                 : g_admitted.load(std::memory_order_relaxed);
    if (before + want <= g_headroom.load(std::memory_order_relaxed)) return;
    recount = true;   // the sample has no room left for this: look again
  }
  admit_checked(want, where, /*force=*/recount || want >= kForceSample);
  // Admitted on a sample taken before its bytes exist: they are the first
  // the next fast path has to count.
  if (want > 0) g_admitted.fetch_add(want, std::memory_order_relaxed);
}

// What `governor_admit` let through is now resident.  A big one is read
// again here, so that the cached sample -- the verdicts the pacer and the
// flush's pool veto read without sampling (`governor_pressured`,
// `governor_squeezed`), `governor_fits`, the next allowance -- describes the
// machine WITH it, not the reading taken before its bytes existed, which
// would otherwise stand for the rest of the sample window.  Bookkeeping
// only: no line is checked, nothing is refused (the bytes are in).  One
// reading (a few microseconds) per admit of 256 MB or more, which already
// took one before it.
//
// (In the design this replaced, which inferred unseen growth from admitted
// bytes, this reading also kept a big transfer from being counted twice: a
// build without it refused a program entry, `want` 0, with 1.4 GB of real
// room -- logs/jax0120/ingest/fix2/dev/case9-noresident.log.  The live page
// counts cannot count anything twice.)
//
// Every admit of bytes reaches here:
//   * a second copy of a value -- the stacked relayout and sibling packs
//     (metal_stacked.cc), the projection packs (metal_proj.cc), a buffer
//     laid out physically (metal_buffer.cc `MetalBuffer::Relaid`) and a
//     copy to a fresh buffer (`MetalBuffer::CopyToMemorySpace`) -- through
//     the one helper that admits, makes resident and then calls this
//     (program.h `governed_copy`);
//   * a host transfer (metal_client.cc `BufferFromHostBuffer`) directly,
//     once its array is evaluated: its admit precedes the staging by a
//     gather, a page-cache release and a decode with their own early
//     returns, and what it admits is the transfer's PEAK, not the bytes left
//     resident, so it does not fit the helper's shape.
// The `want` = 0 admits (program entry, hard flushes, loop sync points) bring
// no bytes of their own and have nothing to make resident.
void governor_resident(int64_t bytes) {
  if (!g_gov.on || bytes < kForceSample) return;
  governor_sample(/*force=*/true);
}

}  // namespace metaljax
