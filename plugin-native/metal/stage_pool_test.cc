// The host-transfer staging pool (runtime/stage_pool.h) on its own: which
// sizes it serves, which kept block a request reuses, the count of resident
// bytes no array accounts for (what the governor's refusal names), the two
// bounds and the order it evicts in, the trim the governor's reclaim calls
// (and that the footprint really comes back after it), the idle limit and
// the memory-pressure handler that give blocks back with no call from the
// program, and many threads taking, giving back, dropping and trimming at
// once while the idle handler runs -- the deleter that gives a block back
// runs on whatever thread drops the array's last reference, so it races
// every other use of the pool.
//
// What it does NOT need: a Metal device or a client.  The pool is plain host
// memory; the transfer path that uses it is pinned end to end by
// tests/test_stage_pool.py and, for the refused-transfer ownership, by
// //metal:buffer_layout_test.

#include <mach/mach.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "stage_pool.h"

namespace {

using metaljax::StageBlock;
using metaljax::StagePoolStats;

int failures = 0;
int checked = 0;

void Check(bool ok, const std::string& what) {
  ++checked;
  if (!ok) {
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
  }
}

constexpr size_t kMiB = size_t{1} << 20;

int64_t Footprint() {
  task_vm_info_data_t info{};
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO,
                reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS)
    return -1;
  return static_cast<int64_t>(info.phys_footprint);
}

// A block taken for `bytes`: reused when one fits, mapped (or malloc'd)
// otherwise -- the order the transfer path takes them in.
StageBlock Take(size_t bytes) {
  StageBlock b = metaljax::stage_reuse(bytes);
  if (b.ptr == nullptr) b = metaljax::stage_fresh(bytes);
  if (b.ptr != nullptr) metaljax::stage_touch(b, bytes);
  return b;
}

std::string Mb(int64_t bytes) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.1f MB", bytes / 1048576.0);
  return buf;
}

void Sizes() {
  // Pool on, 2 MiB threshold, 64 MiB and 4 blocks kept at most, no idle
  // limit.
  metaljax::configure_stage_pool(2 * kMiB, 64 * kMiB, 4, 0);
  const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));

  // Under the threshold: malloc, never kept.
  StageBlock small = metaljax::stage_fresh(2 * kMiB - 1);
  Check(small.ptr != nullptr && small.mapped == 0,
        "a block under the threshold comes from malloc");
  Check(metaljax::stage_reuse(2 * kMiB - 1).ptr == nullptr,
        "a size under the threshold is never reused");
  metaljax::stage_return(small);
  Check(metaljax::stage_pool_bytes() == 0,
        "a malloc'd block is freed, not kept");

  // At the threshold: a whole number of pages, page-aligned (Metal's no-copy
  // wrap takes the block's address).
  StageBlock a = metaljax::stage_fresh(5 * kMiB + 3);
  Check(a.ptr != nullptr && a.mapped >= 5 * kMiB + 3 &&
            a.mapped % page == 0 &&
            reinterpret_cast<uintptr_t>(a.ptr) % page == 0,
        "a pooled block is a page-aligned whole number of pages");
  std::memset(a.ptr, 7, 5 * kMiB + 3);
  metaljax::stage_touch(a, 5 * kMiB + 3);
  Check(metaljax::stage_held_bytes() == static_cast<int64_t>(5 * kMiB + 3),
        "a written block not yet wrapped is held: " +
            Mb(metaljax::stage_held_bytes()));
  char* a_ptr = a.ptr;
  metaljax::stage_return(a);
  Check(metaljax::stage_pool_bytes() == static_cast<int64_t>(a.mapped),
        "a pooled block given back is kept");

  Check(metaljax::stage_held_bytes() == 0,
        "a kept block is not held: " + Mb(metaljax::stage_held_bytes()));

  // Reuse: the same size, smaller (down to just over half the block), not
  // half or less, not bigger -- the window of the allocator's cache.
  StagePoolStats s0 = metaljax::stage_pool_stats();
  StageBlock r = metaljax::stage_reuse(5 * kMiB);
  Check(r.ptr == a_ptr && r.touched == 5 * kMiB + 3,
        "a slightly smaller request reuses the kept block, its written bytes "
        "known");
  Check(r.ptr != nullptr && r.ptr[0] == 7,
        "a reused block is the same memory");
  Check(metaljax::stage_pool_bytes() == 0, "a reused block leaves the pool");
  metaljax::stage_return(r);
  StageBlock r3 = metaljax::stage_reuse(3 * kMiB);
  Check(r3.ptr == a_ptr, "a request over half the block reuses it");
  // ...and its resident tail, past the array, is held: what MLX does not
  // count and the governor's refusal names as the pool's.
  metaljax::stage_wrap(r3, 3 * kMiB);
  Check(metaljax::stage_held_bytes() == static_cast<int64_t>(2 * kMiB + 3),
        "the unused tail of a reused block is held: " +
            Mb(metaljax::stage_held_bytes()));
  metaljax::stage_return(r3);
  Check(metaljax::stage_held_bytes() == 0,
        "nothing is held once the block is back: " +
            Mb(metaljax::stage_held_bytes()));
  Check(metaljax::stage_reuse(5 * kMiB / 2).ptr == nullptr,
        "a block twice the request or longer is not reused");
  Check(metaljax::stage_reuse(6 * kMiB).ptr == nullptr,
        "a block smaller than the request is not reused");
  StagePoolStats s1 = metaljax::stage_pool_stats();
  Check(s1.hits - s0.hits == 2 && s1.misses - s0.misses == 2,
        "two hits and two misses counted");

  // Best fit: of 8, 6 and 5 MiB(+) kept, a 5.5 MiB request takes the 6.
  StageBlock b8 = Take(8 * kMiB), b6 = Take(6 * kMiB);
  char* b6_ptr = b6.ptr;
  metaljax::stage_return(b8);
  metaljax::stage_return(b6);
  StageBlock fit = metaljax::stage_reuse(5 * kMiB + kMiB / 2);
  Check(fit.ptr == b6_ptr, "the smallest kept block that fits is reused");
  metaljax::stage_return(fit);
  metaljax::stage_pool_trim();
}

void Bounds() {
  metaljax::configure_stage_pool(2 * kMiB, 64 * kMiB, 4, 0);
  // Five blocks of 8 MiB given back, oldest first: the entry bound keeps the
  // last four and unmaps the first.
  std::vector<StageBlock> blocks;
  for (int i = 0; i < 5; i++) blocks.push_back(Take(8 * kMiB));
  StagePoolStats s0 = metaljax::stage_pool_stats();
  for (const StageBlock& b : blocks) metaljax::stage_return(b);
  StagePoolStats s1 = metaljax::stage_pool_stats();
  Check(s1.kept_blocks == 4 && s1.kept_bytes == 4 * 8 * int64_t{kMiB},
        "the entry bound keeps four blocks: " + std::to_string(s1.kept_blocks));
  Check(s1.evictions - s0.evictions == 1, "one eviction past the entry bound");
  // ...and it was the OLDEST: four reuses of 8 MiB find the last four.
  std::vector<char*> found;
  for (int i = 0; i < 4; i++) found.push_back(metaljax::stage_reuse(8 * kMiB).ptr);
  bool oldest_gone = true;
  for (char* p : found) oldest_gone = oldest_gone && p != blocks[0].ptr && p;
  Check(oldest_gone, "the oldest block was the one unmapped");
  for (int i = 1; i < 5; i++) {
    StageBlock b = blocks[i];
    metaljax::stage_return(b);
  }
  metaljax::stage_pool_trim();

  // The byte bound: three 30 MiB blocks keep two (60 of 64 MiB).
  std::vector<StageBlock> big;
  for (int i = 0; i < 3; i++) big.push_back(Take(30 * kMiB));
  for (const StageBlock& b : big) metaljax::stage_return(b);
  StagePoolStats s2 = metaljax::stage_pool_stats();
  Check(s2.kept_bytes <= 64 * int64_t{kMiB} && s2.kept_blocks == 2,
        "the byte bound: " + Mb(s2.kept_bytes) + " in " +
            std::to_string(s2.kept_blocks) + " blocks kept");
  // A block over the byte bound on its own is mapped and never kept.
  StageBlock huge = Take(100 * kMiB);
  Check(huge.ptr != nullptr && huge.mapped >= 100 * kMiB,
        "a block over the byte bound is still mapped");
  const int64_t kept_before = metaljax::stage_pool_bytes();
  metaljax::stage_return(huge);
  Check(metaljax::stage_pool_bytes() == kept_before,
        "a block over the byte bound is unmapped when given back");
  // stage_drop never keeps.
  StageBlock d = Take(8 * kMiB);
  metaljax::stage_drop(d);
  Check(metaljax::stage_pool_bytes() == kept_before, "a dropped block is not kept");
  metaljax::stage_pool_trim();

  // Pool off: malloc at every size, nothing kept.
  metaljax::configure_stage_pool(2 * kMiB, 0, 4, 0);
  StageBlock off = metaljax::stage_fresh(8 * kMiB);
  Check(off.ptr != nullptr && off.mapped == 0, "the pool off: malloc");
  metaljax::stage_return(off);
  Check(metaljax::stage_pool_bytes() == 0, "the pool off keeps nothing");
}

void TrimAndFootprint() {
  metaljax::configure_stage_pool(2 * kMiB, 256 * kMiB, 16, 0);
  const int64_t base = Footprint();
  // Many put-and-delete cycles of mixed sizes, every block written in full
  // as a transfer writes it.
  std::mt19937 rng(1);
  const size_t sizes[] = {2 * kMiB, 3 * kMiB, 16 * kMiB, 24 * kMiB,
                          64 * kMiB, 100 * kMiB, 300 * kMiB};
  for (int i = 0; i < 300; i++) {
    const size_t n = sizes[rng() % 7];
    StageBlock b = Take(n);
    std::memset(b.ptr, i & 0xff, n);
    metaljax::stage_return(b);
    const StagePoolStats s = metaljax::stage_pool_stats();
    if (s.kept_bytes > s.max_bytes || s.kept_blocks > s.max_entries) {
      Check(false, "a bound was exceeded: " + Mb(s.kept_bytes) + " in " +
                       std::to_string(s.kept_blocks));
      break;
    }
  }
  const StagePoolStats s = metaljax::stage_pool_stats();
  const int64_t held = Footprint() - base;
  std::printf("trim: after 300 mixed cycles %s kept in %lld blocks, "
              "footprint %+.1f MB over base (%lld maps, %lld unmaps, "
              "%lld hits)\n",
              Mb(s.kept_bytes).c_str(), static_cast<long long>(s.kept_blocks),
              held / 1048576.0, static_cast<long long>(s.maps),
              static_cast<long long>(s.unmaps), static_cast<long long>(s.hits));
  Check(s.out_bytes == 0 && s.out_blocks == 0,
        "nothing is handed out after every block was given back");
  Check(held <= s.kept_bytes + 8 * int64_t{kMiB},
        "the footprint holds no more than the pool keeps: " + Mb(held) +
            " over base, " + Mb(s.kept_bytes) + " kept");
  const int64_t kept = s.kept_bytes;
  const int64_t trimmed = metaljax::stage_pool_trim();
  const int64_t after = Footprint() - base;
  std::printf("trim: unmapped %s, footprint %+.1f MB over base\n",
              Mb(trimmed).c_str(), after / 1048576.0);
  Check(trimmed == kept && metaljax::stage_pool_bytes() == 0,
        "the trim unmaps every kept block");
  Check(after <= 8 * int64_t{kMiB},
        "the footprint is back at base after the trim: " + Mb(after));
  const StagePoolStats t = metaljax::stage_pool_stats();
  Check(t.maps == t.unmaps, "every mapping was unmapped: " +
                                std::to_string(t.maps) + " maps, " +
                                std::to_string(t.unmaps) + " unmaps");
}

// Wait up to `ms` for `cond`; whether it came true.
template <typename F>
bool WaitFor(int ms, F cond) {
  const auto end =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
  while (!cond()) {
    if (std::chrono::steady_clock::now() > end) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return true;
}

void Threads() {
  // A 2 ms idle limit: the idle handler, on its dispatch queue, unmaps
  // blocks all the while too.
  metaljax::configure_stage_pool(2 * kMiB, 64 * kMiB, 8, 2);
  // Eight threads take blocks of a few sizes, stamp them, check the stamp
  // survived (no other thread holds the same block), and give them back or
  // drop them; a ninth trims all the while, and the idle handler with it.
  constexpr int kThreads = 8;
  constexpr int kIters = 3000;
  std::atomic<int> clashes{0}, nulls{0};
  std::atomic<bool> done{false};
  std::thread trimmer([&] {
    while (!done.load()) {
      metaljax::stage_pool_trim();
      // Slow enough that blocks outlive the 2 ms limit between trims.
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
  });
  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; t++) {
    threads.emplace_back([&, t] {
      std::mt19937 rng(100 + t);
      const size_t sizes[] = {2 * kMiB, 3 * kMiB, 4 * kMiB, 6 * kMiB, 8 * kMiB};
      for (int i = 0; i < kIters; i++) {
        const size_t n = sizes[rng() % 5];
        StageBlock b = Take(n);
        if (b.ptr == nullptr) {
          nulls++;
          continue;
        }
        const uint64_t stamp = (uint64_t(t) << 32) | uint32_t(i);
        std::memcpy(b.ptr, &stamp, sizeof(stamp));
        std::memcpy(b.ptr + n - sizeof(stamp), &stamp, sizeof(stamp));
        std::this_thread::yield();
        uint64_t head = 0, tail = 0;
        std::memcpy(&head, b.ptr, sizeof(head));
        std::memcpy(&tail, b.ptr + n - sizeof(tail), sizeof(tail));
        if (head != stamp || tail != stamp) clashes++;
        if (rng() % 7 == 0) {
          metaljax::stage_drop(b);
        } else {
          metaljax::stage_return(b);
        }
      }
    });
  }
  for (std::thread& th : threads) th.join();
  done = true;
  trimmer.join();
  const StagePoolStats s = metaljax::stage_pool_stats();
  std::printf("threads: %d x %d takes, %lld hits, %lld maps, %lld evictions, "
              "%lld trims; %s kept in %lld blocks\n",
              kThreads, kIters, static_cast<long long>(s.hits),
              static_cast<long long>(s.maps),
              static_cast<long long>(s.evictions),
              static_cast<long long>(s.trims), Mb(s.kept_bytes).c_str(),
              static_cast<long long>(s.kept_blocks));
  Check(clashes.load() == 0, "two threads held one block at once: " +
                                 std::to_string(clashes.load()) + " clashes");
  Check(nulls.load() == 0, "a take failed");
  Check(s.out_bytes == 0 && s.out_blocks == 0,
        "every block handed out came back");
  Check(s.kept_bytes <= s.max_bytes && s.kept_blocks <= s.max_entries,
        "the bounds held under threads");
  Check(s.hits > 0, "threads reused blocks");
  Check(s.held_bytes == 0, "nothing held once every block came back: " +
                               Mb(s.held_bytes));
  metaljax::stage_pool_trim();
  // An idle check that took its blocks before the trim may still be
  // unmapping them.
  StagePoolStats t;
  WaitFor(2000, [&] {
    t = metaljax::stage_pool_stats();
    return t.maps == t.unmaps;
  });
  std::printf("threads: the idle handler unmapped %lld blocks\n",
              static_cast<long long>(t.aged_blocks));
  Check(t.maps == t.unmaps, "every mapping was unmapped after threads: " +
                                std::to_string(t.maps) + " maps, " +
                                std::to_string(t.unmaps) + " unmaps");
}

// The idle limit: a kept block is unmapped once it has sat unused that long,
// with no call from the program -- never before, and a reuse starts its
// clock again.  Times are measured, so a slow machine can only make a check
// conditional, never make it pass wrongly.
void Idle() {
  constexpr int kIdleMs = 200;
  metaljax::configure_stage_pool(2 * kMiB, 64 * kMiB, 8, kIdleMs);
  using Clock = std::chrono::steady_clock;
  auto since = [](Clock::time_point t0) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() -
                                                                 t0)
        .count();
  };
  const StagePoolStats s0 = metaljax::stage_pool_stats();
  const int64_t base = Footprint();
  StageBlock a = Take(64 * kMiB / 2);
  std::memset(a.ptr, 1, 32 * kMiB);
  char* a_ptr = a.ptr;
  metaljax::stage_return(a);
  auto t0 = Clock::now();
  Check(metaljax::stage_pool_stats().kept_blocks == 1, "the block is kept");
  // Half the limit later it is still there, and reusing it restarts its
  // clock: given back again, it outlives the first deadline.
  std::this_thread::sleep_for(std::chrono::milliseconds(kIdleMs / 2));
  if (since(t0) < kIdleMs - 20) {
    StageBlock again = metaljax::stage_reuse(32 * kMiB);
    Check(again.ptr == a_ptr, "the block is kept at half the idle limit");
    metaljax::stage_return(again);
    t0 = Clock::now();
    std::this_thread::sleep_for(std::chrono::milliseconds(kIdleMs * 3 / 4));
    if (since(t0) < kIdleMs - 20)
      Check(metaljax::stage_pool_stats().kept_blocks == 1,
            "a reuse restarts the idle clock");
  }
  // ...and once it has sat the whole limit, it goes.
  const bool aged = WaitFor(5000, [] {
    return metaljax::stage_pool_stats().kept_blocks == 0;
  });
  const int64_t took = since(t0);
  // The handler takes the block out of the kept list under the lock (what
  // the wait above sees), and unmaps and counts it after releasing it: wait
  // for the count, its last step, before reading the stats and the
  // footprint (under seven tests at once the read came first: 2 of 54
  // checks failed, 2026-11-22).
  WaitFor(5000, [&] {
    return metaljax::stage_pool_stats().aged_bytes - s0.aged_bytes >=
           static_cast<int64_t>(32 * kMiB);
  });
  const StagePoolStats s1 = metaljax::stage_pool_stats();
  std::printf("idle: unmapped %lld ms after it was given back (limit %d ms), "
              "footprint %+.1f MB over base\n",
              static_cast<long long>(took), kIdleMs,
              (Footprint() - base) / 1048576.0);
  Check(aged, "a block idle past the limit is unmapped");
  Check(took >= kIdleMs, "not before the limit: " + std::to_string(took) +
                             " ms");
  Check(s1.aged_blocks - s0.aged_blocks == 1 &&
            s1.aged_bytes - s0.aged_bytes == static_cast<int64_t>(32 * kMiB),
        "one block of 32 MiB counted as aged");
  Check(Footprint() - base <= 8 * int64_t{kMiB},
        "the footprint is back at base: " + Mb(Footprint() - base));
  // Several blocks given back at different times go in that order.
  StageBlock x = Take(4 * kMiB), y = Take(8 * kMiB);
  metaljax::stage_return(x);
  std::this_thread::sleep_for(std::chrono::milliseconds(kIdleMs / 2));
  metaljax::stage_return(y);
  const auto ty = Clock::now();
  const bool x_gone = WaitFor(5000, [] {
    return metaljax::stage_pool_stats().kept_blocks <= 1;
  });
  const bool y_kept = metaljax::stage_pool_bytes() ==
                      static_cast<int64_t>(8 * kMiB);
  Check(x_gone, "the older block goes");
  if (since(ty) < kIdleMs - 20)
    Check(y_kept, "the older block goes first, the newer stays");
  Check(WaitFor(5000, [] { return metaljax::stage_pool_bytes() == 0; }),
        "then the newer one");
  // With the limit off, nothing ages.
  metaljax::configure_stage_pool(2 * kMiB, 64 * kMiB, 8, 0);
  StageBlock z = Take(4 * kMiB);
  metaljax::stage_return(z);
  std::this_thread::sleep_for(std::chrono::milliseconds(kIdleMs * 2));
  Check(metaljax::stage_pool_stats().kept_blocks == 1,
        "the idle limit off: the block is kept");
  metaljax::stage_pool_trim();
}

// The memory-pressure handler: registered at configuration, and what it runs
// (the dispatch source's handler calls exactly this) unmaps the whole pool.
// A real system pressure notification cannot be raised without root.
void Pressure() {
  metaljax::configure_stage_pool(2 * kMiB, 64 * kMiB, 8, 0);
  const StagePoolStats s0 = metaljax::stage_pool_stats();
  Check(s0.pressure_armed, "the memory-pressure notification is registered");
  const int64_t base = Footprint();
  StageBlock a = Take(16 * kMiB), b = Take(8 * kMiB);
  std::memset(a.ptr, 1, 16 * kMiB);
  std::memset(b.ptr, 1, 8 * kMiB);
  metaljax::stage_return(a);
  metaljax::stage_return(b);
  const int64_t kept = metaljax::stage_pool_bytes();
  const int64_t freed = metaljax::stage_pool_memory_pressure();
  const StagePoolStats s1 = metaljax::stage_pool_stats();
  Check(kept == static_cast<int64_t>(24 * kMiB) && freed == kept &&
            s1.kept_bytes == 0,
        "pressure unmaps the whole pool: " + Mb(freed) + " of " + Mb(kept));
  Check(s1.pressure_events - s0.pressure_events == 1 &&
            s1.pressure_bytes - s0.pressure_bytes == kept,
        "the pressure event and its bytes are counted");
  Check(Footprint() - base <= 8 * int64_t{kMiB},
        "the footprint is back at base after pressure: " +
            Mb(Footprint() - base));
}

// The shipped defaults, as a process that never configures sees them.
void Defaults() {
  const StagePoolStats s = metaljax::stage_pool_stats();
  Check(s.min_bytes == int64_t{2} << 20 && s.max_bytes == int64_t{4096} << 20 &&
            s.max_entries == 64 && s.idle_ms == 10000,
        "the defaults: 2 MiB threshold, 4096 MB, 64 entries, 10000 ms");
}

}  // namespace

int main() {
  Defaults();
  Sizes();
  Bounds();
  TrimAndFootprint();
  Threads();
  Idle();
  Pressure();
  std::printf("%s: %d checks, %d failures\n", failures ? "FAIL" : "PASS",
              checked, failures);
  return failures ? 1 : 0;
}
