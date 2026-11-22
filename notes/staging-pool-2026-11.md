# The host-transfer staging pool (2026-11, before 0.12.0rc)

Code: `plugin-native/runtime/stage_pool.{h,cc}`, its use in
`plugin-native/metal/metal_client.cc` (`BufferFromHostBuffer`,
`ReleaseStage`), the governor's hooks in `plugin-native/runtime/memory.cc`
(`reclaim_hard`, `reclaim`, `meter`, the refusal text). Tests:
`//metal:stage_pool_test`, the staging-pool case in
`//metal:buffer_layout_test`, `tests/test_stage_pool.py`. Logs and readings:
`~/.cache/metaljax-bench/logs/jax0120/stagepool/` (`runs.log` lists every
run).

## The bug

A host transfer copies the caller's bytes into a staging block that then
becomes the device array's storage (MLX wraps it no-copy as a Metal buffer)
and is given back by the array's deleter when the array dies. Through
0.12.0a1 that block came from `malloc`. On macOS 26 the allocator (xzone)
keeps a freed block of 2 MiB to 4 GiB in its "huge cache" (up to 64
entries). A kept block stays in the process footprint; the kernel takes it
back only under machine memory pressure, after sustained allocation, or when
the process reuses it, and `malloc_zone_pressure_relief` returns 0 under
xzone. The memory governor counts the kept block against all three of its
lines (the budget through the footprint, the machine ceiling through the
anonymous page count, the free floor through free pages), and none of its
reclaim steps can give it back.

Reproduced on b2219fd (frozen-j012-merge19-ec64bf6c) with the q16 probe under
a budget of the calibrated base footprint (2133 MB) + 2560 MB, the machine
lines off (`gov_probe-before.log`):

| step after "put 2 GB, delete" | b2219fd | with the pool |
|---|---|---|
| put 2 GB again | REFUSED after 5026 ms ("would hold 6.2 GB, over the 4.6 GB budget") | admitted, 42 ms, no hard line |
| put 0.9 GB | REFUSED after 5025 ms | admitted, 253 ms (the hard line unmapped 2.0 GB of pool) |
| 1 GB on-device program (`x*2`) | REFUSED at execute after 5042 ms (want 0.0 GB) | ran, 64 ms (the hard line unmapped 2.0 GB) |

(`gov_probe-v1.log`.) The original investigation:
`logs/jax0120/answers-1109/final_results.json` entry 6 and
`answers-1109/q16-allocator/`.

## The design

**Where blocks come from.** A staging block of at least the threshold
(2 MiB) is an anonymous private mapping (`mmap`, tagged
`VM_MEMORY_APPLICATION_SPECIFIC_1 + 7` so `vmmap` shows it as memory tag
247), page-aligned and a whole number of pages long. Smaller blocks come from
`malloc` exactly as before, and so does every block when the pool is off
(`METALJAX_STAGE_POOL_MB=0`). The Metal no-copy wrap is given the block's
address and the array's byte count, as it was given the malloc block's.

**The threshold, 2 MiB**, is where xzone's huge cache starts
(`XZM_LARGE_BLOCK_SIZE_MAX`). Under it malloc's own reuse keeps little in the
footprint, and those transfers (the 64-element and 4 KiB puts) keep their
exact path.

**Reuse.** When a transfer needs a block, the pool hands over the smallest
kept block that is at least the request rounded up to a page and shorter
than twice it. That is the window xzone's cache reuses in: a freed 8, 64 or
512 MB block is reused for any request over half its size, and not for half
or less, nor for a larger request (`round2/xzwindow.c`, `round2/xzwindow.log`;
one question per process). A reused block can therefore carry up to half
its length as slack (resident pages no array reads, while that array lives),
exactly as a reused malloc block did before; the refusal message counts
that slack as metaljax's (below). The pool's first draft reused only within
an eighth, and a loop over random sizes then missed most of its reuses
(review round: `randsz` 1.72x, `review-regression/bench2-summary.txt`). A
request the pool cannot serve maps a fresh block. The block records how many
of its bytes have been written (`touched`), since a mapping is zero-fill on
demand and only written pages are resident, and, once an array wraps it, the
array's byte count (`used`, which MLX counts as that array's memory).

**The bounds.** At most 64 blocks and 4096 MB kept
(`METALJAX_STAGE_POOL_ENTRIES`, `METALJAX_STAGE_POOL_MB`). A block given back
past either bound unmaps the oldest kept blocks, in the order they were given
back, until both hold. A block longer than the byte cap on its own is
unmapped when given back (it is still mapped, never malloc'd, so it never
reaches xzone). Why these numbers:
- 4096 MB is the largest block xzone's cache keeps, so a put-then-delete
  loop over ONE size up to 4 GB still reuses its block (the 1 GB loop:
  15.7 ms before, 15.6 ms after, against 54.6 ms for an mmap+munmap per
  cycle, `poolprobe.log`). A loop whose blocks together exceed the cap does
  not (below).
- 64 entries is xzone's own count (`XZM_HUGE_CACHE_SIZE_ENABLED`), so a loop
  over up to 64 distinct sizes still reuses its blocks. The first draft kept
  16, and a loop over 20 sizes then missed on every put (review round:
  `cyc20` 2.88x per put). Searching 64 entries is one pass per transfer of
  2 MiB or more, nanoseconds against the copy.
- What the byte cap gives up: a working set of re-put blocks bigger than
  4 GB. Six 1 GB puts, all deleted, repeated: 91.9 ms a round before,
  160.6 ms with the 4096 MB cap (four blocks reused, two mapped fresh), and
  92.6 ms with `METALJAX_STAGE_POOL_MB=8192` (`round2/bench-summary.txt`,
  `bench-cap8g-summary.txt`). xzone kept up to 64 such blocks with no byte
  cap at all.

**Giving blocks back with no call from the program.** xzone's cache handed
its kept blocks to the kernel's deferred-reclaim ring, which the kernel
empties under memory pressure and during sustained allocation, without the
process doing anything (measured: a freed 2 GB block left the footprint
15-20 s into light host activity, `round2/rest/r*-before-restact.txt`; in a
fully idle process it stayed for 140 s and more,
`answers-1109/q16-allocator/mprobe2-1x2g-300s.log`). The pool's anonymous
mappings have no such path -- only an `munmap` from the process frees them
-- so the first draft kept up to its cap until the governor of the same
process needed the memory, however idle the process or loaded the machine
(review round: +2163 MB for 40 s where xzone gave it back at 20 s). The pool
now does it itself, from two handlers on a dispatch queue (no thread of its
own; nothing scheduled while the pool is empty):
- **The idle limit** (`METALJAX_STAGE_POOL_IDLE_MS`, 10000; 0 = none): a
  block kept that long without being reused is unmapped. The kept list is
  oldest first, so one deferred check per due time unmaps a prefix of it and
  re-arms for the next block due. After "put 2 GB, delete" the footprint is
  back at base by 15 s, idle or not (`round2/rest/`; xzone: 20 s under
  activity, never when idle). What it costs: a put of a size the pool would
  have served, arriving more than 10 s after the last use of its block, maps
  a fresh one -- 51.1 ms against 17.7 ms for 1 GB (`gap11` below), about
  33 ms a GB, under 0.4 % of the 10 s it waited.
- **System memory pressure** (`DISPATCH_SOURCE_TYPE_MEMORYPRESSURE`, warning
  or critical): the whole pool is unmapped, as the governor's hard line does.
  Registered once, when the client configures the pool. A real notification
  cannot be raised without root, so `//metal:stage_pool_test` runs the
  handler's body (`stage_pool_memory_pressure`) and checks that it is
  registered.
`MallocLargeCache=0` does not reach the pool (it is an allocator variable);
`METALJAX_STAGE_POOL_MB=0` is the same switch for staging blocks. With
`MallocLargeCache=0` alone, "put 2 GB, delete" leaves +2135 MB in the pool
for the idle limit and +86 MB from 15 s on (before: +86 MB at once).

**Thread safety.** One mutex guards the kept list. It is a leaf lock:
nothing else is taken while it is held, and `munmap` runs after it is
released (victims are collected under the lock). The deleter that gives a
block back runs on whatever thread drops the array's last reference --
another thread's transfer, a governor stall, a Metal completion handler,
MLX's fallback copy inside the array constructor -- and takes only this
lock, so it has no order to get wrong against the submission lock or the
governor's `g_mu`; the idle and pressure handlers take it the same way. The
pool's list and lock live in a heap object that is never destroyed (MLX's
allocator does the same), so a deleter that runs during exit, after the
static destructors, still finds them; before the pool it called `free`,
which is always safe there. The counters the governor reads (`stage_pool_bytes`) are
atomics read without the lock. A block can re-enter the pool only through
its array's deleter, which MLX runs after the last command buffer that reads
the array has completed (the completion handlers hold the array), so a
reused block is never one the device still reads -- the same guarantee
`free` relied on.

**Ownership in `BufferFromHostBuffer`.** The transfer takes its blocks out of
the pool BEFORE the governor's admit (the staging block, and for an emulated
narrow float the decoded block too), so a hard line inside the admit unmaps
the rest of the pool but never a block the transfer has counted on. Then:
- the admit refuses: both reserved blocks are unmapped (`stage_drop`; the
  process is past a hard line, so nothing is kept), the callback runs, the
  status is RESOURCE_EXHAUSTED;
- a fresh mapping fails: the other reserved block is unmapped, the callback
  runs, RESOURCE_EXHAUSTED;
- an emulated grid in an unexpected storage dtype (an internal error): both
  blocks go back to the pool;
- the one-byte codes are decoded: their block goes back to the pool and the
  decoded block becomes the staging block;
- MLX's constructor: the deleter it is given (`ReleaseStage`) carries the
  block by value and gives it back with `stage_return` (pool for a mapped
  block, `free` for a malloc'd one). The wrap refused, MLX's fallback copies
  and runs the deleter inside the constructor: the block is back in the pool
  at once. The constructor throws without having run it: this function gives
  it back (`t_stage_freed` says which, as on b2219fd). The settle failing
  after the constructor returned: the array is dropped, and its deleter gives
  the block back.
The callback runs exactly once on every way out, as b2219fd made it; the
pool changes only where a given-back block goes. `buffer_layout_test` pins a
refused transfer of a pooled size at Metal's (lowered) cap: RESOURCE_EXHAUSTED,
one callback, and no block left handed out.

**How the admit accounts a reused block.** A kept block's written pages are
already in the footprint and in the machine's anonymous count, so the
transfer admits `peak - min(touched, bytes)` for each reused block, where
`peak` is what it admitted before (the staging bytes plus, for an emulated
grid, the decoded bytes). A fresh block, and the never-written tail of a
reused one, are admitted in full. Kept blocks the transfer does not reuse
stay in the footprint the governor reads; if they put it over a line, the
hard line unmaps them.

**The governor.**
- `reclaim_hard` (past a hard line, before the stall and at each 10 ms stall
  tick): collect, settle, clear MLX's cache, then unmap the whole pool. Last,
  because the collection and the settle are what drop the transferred arrays
  a dead cycle or the device's tail still held, and a dropped array gives its
  block back to the pool. The narration ends "; staging pool N GB unmapped)",
  and `cleared=` on the meter's stall lines counts MLX's cache and the pool
  together.
- `reclaim` (the squeeze: free pages under a quarter of the floor, or kernel
  pressure, at most every 250 ms): unmaps the pool with MLX's cache.
- The meter line ends with ` pool=<GB>G`, appended after the older fields.
- `Stats::mem_pool_unmapped_bytes` counts what the governor unmapped.
- The ingest cadence (`ingest_account`, every 8 GB transferred) does not
  touch the pool: it is bounded, and it is what keeps a load's re-puts fast.

**The refusal message** now splits the footprint five ways and names the
part nobody in the process can give back:

> ... this process holds 4.1 GB (0.0 GB in live MLX arrays, 0.0 GB in MLX's
> buffer cache, 0.0 GB kept in the host-transfer staging pool, 0.0 GB in
> staging blocks of transfers under way and unused tails of reused ones,
> 4.1 GB other). The other 4.1 GB is held by neither MLX nor metaljax: the
> runtime itself, host arrays, and host memory the program freed that
> macOS's allocator still keeps (freed blocks of 2 MB to 4 GB stay in the
> footprint; start the process with MallocLargeCache=0 in its environment to
> have them returned at once). Raise METALJAX_MEM_BUDGET_MB / ...

The fourth term (`stage_held_bytes`: the written bytes of blocks handed out,
less the bytes of the arrays wrapping them) is what metaljax holds that MLX
does not count: a block a transfer took from the pool before its admit (the
refused transfer's own, when it would have reused one) and the unused tail
of a reused, longer block. The first draft counted both as "other" and
then told the user that part was held by neither MLX nor metaljax (review
round, `review-correctness/msg-reserved.log`: 1.0 GB of the 4.4 GB "other"
was the refused transfer's own block). The "other" sentence is printed only
when that part is 256 MB or more, and a step that wants nothing new (a
transfer reusing a kept block) says so instead of "Needed 0.0 GB more"; one
that wants under 50 MB gives the figure in MB.

The pool cannot reach host arrays the program itself frees (a loader's
numpy arrays): those land in xzone's cache as before. A checkpoint-style
load of 32 tensors (32-320 MB, numpy array dropped after each put, device
arrays kept) still ends 1.5 GB over its live bytes, and that is them.
`tests/test_stage_pool.py::test_refusal_names_the_hidden_footprint` shows
the refusal and then the same steps fitting with `MallocLargeCache=0` (it
skips, with the reason, on an allocator that does not keep a freed 2 GB
block); `test_refusal_counts_a_reserved_staging_block_as_metaljax` pins the
fourth term. `plugin-native/execute_test.py`'s refusal-split regex accepts
the new terms.

**One existing check changed meaning.** `plugin-native/ingest_test.py` case 8
("a load takes one sample per 256 MB it admits") drives a churn of 16 MB puts,
each dropped at once. With the pool every put after the first reuses the
block the previous one gave back and admits nothing new, so the churn took 0
samples over 3584 MB and the check failed (`suite-ingest_test-final-try1.log`).
That is the admit subtraction working: the reused block is resident already.
The check now runs twice: with `METALJAX_STAGE_POOL_MB=0` (the malloc staging
it was written against) it still expects one sample per 256 MB, and with the
pool on it expects none -- the end-to-end pin of the subtraction on the fast
path, which fails on b2219fd.

**What stays with malloc:** blocks under 2 MiB, every block with the pool
off, and nothing else in the plugin -- device arrays are MLX's, MLX's
allocations are Metal buffers. The pool is used only by host transfers.

## Knobs

| variable | default | meaning |
|---|---|---|
| `METALJAX_STAGE_POOL_MB` | 4096 | bytes kept at most; 0 = no pool, malloc as through 0.12.0a1 |
| `METALJAX_STAGE_POOL_ENTRIES` | 64 | blocks kept at most |
| `METALJAX_STAGE_POOL_IDLE_MS` | 10000 | a block unused this long is unmapped; 0 = no idle limit |
| `METALJAX_STAGE_POOL_MIN_KB` | 2048 | the smallest block taken from the pool |

## Measured (the arm after the review round against b2219fd, paired and alternating)

8 rounds, a fresh process per cell, BEFORE and AFTER alternating order each
round (`round2/run.sh`; cells from `bench.py`, the reviewer's
`review-regression/bench2.py` and `round2/gap.py`; readings
`round2/bench/r<round>-<arm>-<cell>.txt`, summary
`round2/bench-summary.txt`). AFTER is frozen-j012-stagepool-r2a-4ce6c593,
which differs from the final arm only in the refusal message's text and in
comments (the final arm's confirmation rounds are below). Medians
[min..max]; ratio = median of the per-round AFTER/BEFORE ratios.

| cell | BEFORE | AFTER | ratio |
|---|---|---|---|
| put+delete 4 MB, steady (median of 30) | 0.078 ms [0.077..0.079] | 0.079 ms [0.078..0.081] | 1.018 |
| put+delete 64 MB, steady | 0.989 ms [0.982..1.019] | 0.986 ms [0.979..1.019] | 0.995 |
| put+delete 1 GB, steady | 15.66 ms [15.45..15.80] | 15.61 ms [15.46..15.83] | 0.997 |
| first put 4 MB (fresh process) | 0.358 ms [0.352..0.367] | 0.359 ms [0.336..0.381] | 1.007 |
| first put 64 MB | 3.82 ms [3.75..4.16] | 3.79 ms [3.66..4.10] | 0.993 |
| first put 1 GB | 48.2 ms [48.0..50.1] | 48.1 ms [47.8..50.5] | 0.998 |
| 6 x 1 GB put, all deleted, a round | 91.9 ms [91.5..94.0] | 160.6 ms [160.3..165.3] | 1.751 |
| ...first round | 295.3 ms | 296.1 ms | 1.000 |
| 20 sizes 2.5-35 MB put+delete in turn, per put | 0.173 ms [0.169..0.181] | 0.175 ms [0.168..0.178] | 1.014 |
| ...per cycle of 20 | 4.59 ms [4.55..4.66] | 4.56 ms [4.52..4.65] | 0.991 |
| 12 sizes, per put | 0.098 ms [0.096..0.101] | 0.098 ms [0.095..0.103] | 0.998 |
| 300 put+delete of random 2-64 MB, total | 180.5 ms [177.8..184.6] | 180.9 ms [179.2..184.0] | 1.000 |
| 300 x 4 MB kept, deleted, put again: the re-put | 54.8 ms [54.1..56.5] | 54.7 ms [54.1..56.2] | 1.000 |
| put 1 GB 1 s after the last delete | 16.04 ms [15.98..16.26] | 16.03 ms [15.93..16.37] | 0.998 |
| put 1 GB 11 s after the last delete (past the idle limit) | 17.66 ms [16.23..18.30] | 51.13 ms [47.77..52.67] | 2.871 |
| checkpoint-style load, 32 tensors, 5.9 GB kept | 405.8 ms [403.3..417.1] | 384.2 ms [382.5..398.5] | 0.948 |
| ...footprint over live bytes after | 1660 MB | 1539 MB | 0.927 |
| put+delete f32[64] (median of 1900) | 13.06 us [12.63..13.25] | 13.13 us [12.58..13.33] | 1.005 |
| put+delete 4 KiB | 12.63 us [12.38..13.13] | 12.56 us [12.38..13.29] | 1.002 |
| put+delete 2 MiB + 16 KiB (just over the threshold) | 0.044 ms | 0.044 ms | 1.014 |
| put+delete 2 MiB - 16 KiB (just under) | 0.041 ms | 0.041 ms | 0.996 |
| f8: 8 M codes put+delete | 2.025 ms [1.99..2.09] | 2.019 ms [1.99..2.09] | 0.995 |
| 64 MB to pinned_host + delete | 0.993 ms | 0.991 ms | 1.003 |
| 16 MB feed: put, jit, read scalar, drop | 0.614 ms [0.613..0.620] | 0.618 ms [0.610..0.877] | 1.002 |
| footprint 0 / 1 / 5 s after "put 2 GB, delete" | +2049 MB | +2049 MB | 1.000 |

The final arm (frozen-j012-stagepool-r2final-ed481336), 4 more paired rounds
of the cells the review round touched, later in the day with another job
taking turns on the machine (`round2/bench-final-summary.txt`): at parity
for 4 MB and 1 GB put+delete (0.984, 1.000), 20 sizes (1.000 a cycle),
random sizes (0.987), 300 x 4 MB (1.003), f32[64] / 4 KiB (1.014 / 0.998),
the 16 MB feed (1.046, BEFORE and AFTER both ranging 0.59-0.86 ms there),
the load 0.905; the two costs measured larger than in the main battery,
6 x 1 GB 183.2 ms against 93.8 ms (1.98x) and the put after 11 s 54.7 ms
against 16.4 ms (3.27x) -- both are fresh mappings, whose page faults cost
more in that machine state (the first put of 1 GB in a fresh process read
51.5 ms in both arms there, against 48.2 ms in the main battery).

Footprint after "put 2 GB, delete" with light host activity (a 3 MB numpy
array made and freed every 100 ms), 2 rounds, readings `round2/rest/`:

| arm | 0-10 s | 15 s | 20-40 s |
|---|---|---|---|
| BEFORE | +2163 MB | +2163 MB | +111 MB |
| AFTER | +2163 MB | +114 MB | +114 MB |
| BEFORE, MallocLargeCache=0 | +86 MB | +86 MB | +86 MB |
| AFTER, MallocLargeCache=0 | +2135 MB | +86 MB | +86 MB |

Two costs remain, both stated for the gate report:
- The 6 x 1 GB row: a re-put working set above the 4096 MB cap, 1.75x. With
  `METALJAX_STAGE_POOL_MB=8192` it is 92.6 ms against 92.5 ms (8 rounds,
  `bench-cap8g-summary.txt`, measured on the first draft, whose 1 GB path is
  the same).
- A put that comes more than the idle limit (10 s) after its block was last
  used maps a fresh block: 2.87x on that one put, +33 ms a GB. Before, xzone
  would have reused its block if the process had been fully idle, and not if
  the kernel had trimmed it meanwhile (15-20 s into light activity).
The cells the review round found slower in the first draft -- 20 sizes
(2.88x a put), random sizes (1.72x in total), 300 x 4 MB (1.10x) -- are at
parity now (64 entries and the allocator's reuse window).
