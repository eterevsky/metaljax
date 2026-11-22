// metaljax native engine -- the host-transfer staging pool.
//
// A host transfer (metal_client.cc `BufferFromHostBuffer`) copies the
// caller's bytes into a staging block that then BECOMES the device array's
// storage (wrapped no-copy as a Metal buffer) and is given back when the
// array dies.  Through 0.12.0a1 that block came from malloc, and on macOS 26
// the allocator (xzone) keeps a freed block of 2 MiB to 4 GiB in its "huge
// cache": still counted in this process's footprint, returned to the kernel
// only under machine pressure, after sustained allocation or on reuse, and
// out of reach of every reclaim step the memory governor has.  So "put 2 GB,
// delete, put 2 GB" was refused under a budget it fits in
// (notes/staging-pool-2026-11.md has the measurements).
//
// Blocks at or above the pool's threshold now come from this pool instead:
// page-aligned anonymous mappings, kept after use for the next transfer of
// a size they fit (the speed the allocator's cache gave a put-then-delete
// loop), bounded in count and bytes, and visible to the governor -- which
// subtracts a block a transfer is about to reuse from what it admits, unmaps
// the pool at its hard line and its squeeze (runtime/memory.cc), and shows
// the pooled bytes on its meter and in its refusal.  The pool also gives its
// blocks back on its own, as the allocator's cache did through the kernel:
// every block kept longer than the idle limit is unmapped, and the whole
// pool is unmapped when the system reports memory pressure (warning or
// critical), whether or not this process is transferring at the time.
// Blocks under the threshold, and every block when the pool is off
// (METALJAX_STAGE_POOL_MB=0), come from malloc as before.
//
// Thread safety: every function may be called from any thread.  One mutex
// guards the kept list; it is a LEAF lock (nothing else is taken while it is
// held, and munmap runs after it is released), so a block can be given back
// from an array's deleter on whatever thread drops the last reference --
// inside another thread's transfer, a governor stall, a Metal completion
// handler, or the pool's own idle and pressure handlers on a dispatch queue
// -- without an order to get wrong.  The pool's state lives on the heap and
// is never destroyed, so a deleter that runs during exit (after static
// destructors) still finds it.

#ifndef METALJAX_RUNTIME_STAGE_POOL_H_
#define METALJAX_RUNTIME_STAGE_POOL_H_

#include <cstddef>
#include <cstdint>

namespace metaljax {

// One staging block.  `mapped` is 0 for a block from malloc (freed with
// std::free); otherwise it is the mapping's length, a multiple of the page
// size.  `touched` is how many of its bytes have ever been written, i.e.
// resident: what a transfer that reuses it does not add to the footprint.
// `used` is the byte count of the array that wraps it (0 until
// `stage_wrap`).  Change `touched` and `used` only through `stage_touch` and
// `stage_wrap`: the pool counts them.
struct StageBlock {
  char* ptr = nullptr;
  size_t mapped = 0;
  size_t touched = 0;
  size_t used = 0;
};

// The bounds (metal_client.cc reads them from METALJAX_STAGE_POOL_MIN_KB,
// METALJAX_STAGE_POOL_MB, METALJAX_STAGE_POOL_ENTRIES and
// METALJAX_STAGE_POOL_IDLE_MS).  `max_bytes` 0 turns the pool off: every
// block comes from malloc.  `idle_ms` 0 keeps blocks however long they sit
// unused (the other bounds and the pressure handler still apply).
void configure_stage_pool(int64_t min_bytes, int64_t max_bytes,
                          int64_t max_entries, int64_t idle_ms);

// A kept block that fits `bytes` (at least `bytes`, and shorter than twice
// it), taken out of the pool; an empty block (`ptr` null) when none fits or
// `bytes` is not a pooled size.
StageBlock stage_reuse(size_t bytes);

// A new block of at least `bytes`: malloc under the threshold (or with the
// pool off), an anonymous mapping at or above it.  `ptr` null when the
// system refused.
StageBlock stage_fresh(size_t bytes);

// `bytes` of `b`, from its start, have been written.
void stage_touch(StageBlock& b, size_t bytes);

// `b` is about to become the storage of an array of `bytes` bytes (what
// MLX counts as that array's memory).  Call it before the block is handed
// to MLX, on the copy its deleter will give back.
void stage_wrap(StageBlock& b, size_t bytes);

// Done with `b`: a mapped block goes back to the pool, the oldest kept
// blocks unmapped as needed to stay within the bounds (or `b` itself, when
// it alone is over them); a malloc'd one is freed.  An empty block is a
// no-op.
void stage_return(const StageBlock& b);

// Done with `b`, and nothing is kept: unmapped (or freed) now.
void stage_drop(const StageBlock& b);

// Unmap every kept block; returns the bytes unmapped.  The governor's hard
// line and squeeze (runtime/memory.cc `reclaim_hard`, `reclaim`).
int64_t stage_pool_trim();

// What the system's memory-pressure notification runs (warning or critical:
// the whole pool unmapped); public so a test can run it.  Returns the bytes
// unmapped.
int64_t stage_pool_memory_pressure();

// Bytes the pool keeps right now (mapped, not handed out): resident memory
// in the footprint that no device array holds.  Lock-free.
int64_t stage_pool_bytes();

// Resident bytes of blocks handed out that MLX does not count as any array's
// memory: blocks of transfers under way (taken, not yet wrapped) and the
// unused tails of reused blocks longer than their arrays.  Lock-free.
int64_t stage_held_bytes();

struct StagePoolStats {
  int64_t kept_bytes = 0;     // kept now
  int64_t kept_blocks = 0;
  int64_t out_bytes = 0;      // mapped and handed out (device arrays' storage)
  int64_t out_blocks = 0;
  int64_t held_bytes = 0;     // `stage_held_bytes`
  int64_t hits = 0;           // stage_reuse found a block
  int64_t misses = 0;         // ...did not, for a pooled size
  int64_t maps = 0;           // fresh mappings
  int64_t unmaps = 0;         // mappings given back to the system
  int64_t evictions = 0;      // ...of them because the pool was over a bound
  int64_t trims = 0;          // stage_pool_trim calls that unmapped anything
  int64_t trimmed_bytes = 0;  // ...and what they unmapped
  int64_t aged_blocks = 0;    // unmapped for sitting unused past the idle limit
  int64_t aged_bytes = 0;
  int64_t pressure_events = 0;   // memory-pressure notifications handled
  int64_t pressure_bytes = 0;    // ...and what they unmapped
  bool pressure_armed = false;   // the notification source is registered
  int64_t min_bytes = 0;      // the configuration
  int64_t max_bytes = 0;
  int64_t max_entries = 0;
  int64_t idle_ms = 0;
};
StagePoolStats stage_pool_stats();

}  // namespace metaljax

#endif  // METALJAX_RUNTIME_STAGE_POOL_H_
