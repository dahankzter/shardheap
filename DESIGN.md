# shardheap design

A mimalloc-style heap for Rust's stable `Allocator` trait (Rust 1.100), built
shared-nothing first. Phase 1 is a single-threaded heap whose handle cannot leave
its thread.

## Layout

- **Segment:** 1 MiB, aligned to 1 MiB, carved from a shared 64 MiB arena
  (`ShardAlloc`) or mapped directly (`LocalHeap`). Slot 0 holds the header:
  segment links, a 64-bit slot bitmap, owner stamp at offset `0x38`, arena
  provenance (`arena_idx`, `arena_first`), and 64 page descriptors (`pages[64]`,
  each 64 bytes = 1 cache line). The header of any small or medium block is
  `addr & !(1 MiB - 1)`.
- **Slot:** 16 KiB (`64` slots per 1 MiB segment, `63` usable). A page spans
  1 to 32 contiguous slots, found first-fit in the bitmap. Small classes start
  at their base span (`1` slot for `<= 4 KiB`, `2..=32` slots above) and
  adaptively scale `1 -> 2 -> 4` slots (`16 -> 32 -> 64 KiB`) as `class_pages[c]`
  grows, falling back by halves down to `base_k` to fill trailing segment holes.
  Every slot descriptor stores `head_back` (the byte offset back to its span's
  first descriptor), so `segment::page_of` resolves any block in one load and
  subtract.
- **Page:** 64-byte cache-line-aligned descriptor for blocks of one size class.
  Holds `free` (single local free list), a virgin `bump` / `bump_end` tail,
  `used` (`i32`, `-1`-biased so freeing compiles to `decl [mem]; js slow`),
  `sleep_wake` (`u8`, zero-cost waking hysteresis: full pages unlink and wake
  only after `w = (cap / 4).clamp(1, 32)` frees), `block_size`, `capacity`,
  `bump_zero` (for virgin-zero `calloc`), and intrusive queue links. Empty
  queues point to a static read-only `EMPTY_PAGE` sentinel (`free = null`,
  `bump == bump_end == null`) so fast paths need no null check.
- **Size classes & medium spans:** 16 to 128 bytes in steps of 16, then 8
  classes per power of two up to 128 KiB (88 classes, at most 12.5% apart),
  indexed through a `direct[65]` table for `<= 1 KiB` (`align <= 16`). Requests
  from `128 KiB + 1` to `512 KiB` (`align <= 16 KiB`) take in-segment single-block
  *medium spans* (`9..=32` contiguous slots, `MEDIUM_CLASS`), which also support
  in-place `realloc` growth into adjacent free slots.
- **Large:** requests above 512 KiB, or aligned above 16 KiB. For `ShardAlloc`,
  `1..=32 MiB` spans (`align < 1 MiB`) are carved lock-free from shared 64 MiB
  2 MiB-aligned `ArenaPool` arenas (`src/cache.rs`, `AtomicU64` `used`/`zeroed`
  bitmaps) with lock-free in-place growth and shrinking; their `LargeHeader` sits
  at offset 0 of the 1 MiB-aligned span with `LARGE_OWNER_TAG` at
  `segment::OWNER_OFFSET` (`0x38`) so unsized `free()` identifies them without a
  4 KiB alignment branch or `segmap` lookup. Over-aligned (`align >= 1 MiB`),
  `> 32 MiB`, and `LocalHeap` large blocks get direct OS mappings with a
  one-page header before the data. Freed page-aligned mappings go into a per-heap
  cache (`24` entries, `256 MiB`, `LARGE_CACHE_IDLE_MS = 1000 ms`) reused best-fit
  within 2x; without a cached fit, growing uses `mremap` on Linux.

## Arena

`Arena` is a separate type rather than a mode of `LocalHeap`, so `LocalHeap`'s
fast path carries no extra branch.

- **Chunks:** 64 KiB, doubling to 4 MiB; a bigger request gets a chunk of its own
  size. A chunk header links all chunks for `reset` and `Drop`.
- **Chunk source:** any `Allocator`. The default, `Os`, maps each chunk;
  `Arena::new_in(&heap)` takes chunks from a `LocalHeap` instead (64 and 128 KiB
  from size classes, bigger ones from its large path and large-mapping cache). The
  arena then borrows the heap, chunks freed by `reset` stay resident in the heap
  for its other allocations, and `heap.stats()` counts everything. Only the slow
  path changes.
- **Bumps upward.** That costs one alignment computation more than bumpalo's
  downward bump, but it lets the most recent block grow in place without copying.
  bumpalo has to `memmove` it.
- **No "last block" field.** Free and resize receive the `Layout`, so
  `p + size == ptr` identifies the most recent block. A block in an older chunk
  can never end at the current chunk's `ptr`, which lies past that chunk's header.
- **No counter on the fast path:** bytes in use are derived from the bump
  pointers, plus the bytes used in chunks that are no longer current.
- **Reset:** if the round fit in one chunk, it is kept with its pages resident. If
  it spilled over several, they are replaced by a single chunk as large as all of
  them together, so the next round of the same shape needs no system call and
  takes no page faults.

What the benchmarks showed along the way:
- Capping chunks at 4 MiB and keeping only the largest chunk on reset made
  every round of a 6.8 MB batch map fresh chunks: 3x slower than bumpalo.
  Coalescing on reset fixed it.
- A `last` field and a whole-struct counter update per operation made the
  alloc/free loop 40% slower than bumpalo. Removing both made it a tie.

## Region-backed heaps

`LocalHeap::with_region(bytes, huge_pages)` maps one region up front (rounded up
to 1 MiB, 1 MiB-aligned) and takes all memory from it, falling back to the OS
only when it is full. Built for io_uring registered buffers: register
`heap.region()` once, then `heap.in_region(p)` decides between a fixed-buffer
and a regular operation. The same holds for an `Arena` or `Reap` on the heap.

- **Granules:** 16 KiB, tracked in a bitmap (one bit each, 8 KiB of bitmap per
  GiB). Segments take 64 granules at a 1 MiB-aligned position, large blocks a
  first-fit run. Alignment above 1 MiB goes to the OS.
- **Pinned memory is never discarded.** Region memory is not unmapped,
  `madvise(MADV_DONTNEED)`ed or moved with `mremap` while the heap lives:
  registered pages are pinned, and replacing them would leave the device writing
  to the old physical pages. Freed granules only return to the bitmap.
- **Growth without mremap:** a large block grows in place when the granules
  after it are free; otherwise it is copied.
- **Reused memory is not zero:** segment headers are zeroed on reuse, and
  `allocate_zeroed` zeroes reused large blocks.
- **Huge pages:** `Auto` and `Always` advise the whole region `MADV_HUGEPAGE`.
  A registered region is resident anyway, so they cost no memory, and the
  region is pinned as 2 MiB pages. (The effect on pinning time was not
  measured.)

In glommio (`registered-vec` prototype), a `Vec<u8, IoAlloc>` on such a heap,
built with `extend_from_slice` and written with `WRITE_FIXED`, took 62% less
CPU per 1 MiB O_DIRECT write than building a `Vec<u8>` and copying it into a
registered `DmaBuffer`. See glommio's `docs/investigations/registered-vec`.

## Huge pages

Segments are 1 MiB and 1 MiB-aligned. `LocalHeap::with_huge_pages` picks the
policy (`new()` uses `Auto`):

- **Auto:** while the heap is small, the kernel's policy applies (no advice).
  Once it maps 16 MiB, new segments get `MADV_HUGEPAGE`, existing ones are
  re-advised so `khugepaged` collapses them in the background, and large
  mappings of at least 2 MiB are always advised. `MADV_COLLAPSE` is avoided on
  purpose: it collapses synchronously and would stall a reactor thread.
- **ShardAlloc shared arenas (`src/cache.rs`):** `ShardAlloc` packs 1 MiB
  segments and `1..=32 MiB` large spans into shared 64 MiB 2 MiB-aligned arenas
  of two classes: `ArenaKind::NoHuge` (`MADV_NOHUGEPAGE`) and `ArenaKind::Huge`
  (`MADV_HUGEPAGE`, packing two 1 MiB segments per 2 MiB THP across threads).
  The first two thread records (main + single worker) use `Huge` from Segment #0
  to avoid 4 KiB L1 dTLB misses on single-threaded working sets (`alloc-test1`),
  while 3rd+ threads keep Segment #0 `NoHuge` so lean many-thread workloads
  (`glibc-thread`) stay at ~16 MiB instead of faulting a 2 MiB THP per thread;
  2nd+ segments and large spans use `Huge`.
- **Always** / **Never:** `MADV_HUGEPAGE` / `MADV_NOHUGEPAGE` on every mapping.
- **Kernel:** no advice at all.

Measured with `examples/thp.rs` (64-byte boxed nodes linked in one random
cycle; build time includes the page faults) on a Zen 5 Threadripper, kernel
THP policy `always`, best of 3, pinned to one core:

| nodes | build, Never | build, Auto | chase, Never | chase, Auto | RSS, Never | RSS, Auto |
|---|---|---|---|---|---|---|
| 1 MiB | 0.1 ms, 324 faults | 0.1 ms, 68 faults | 4.7 ns/hop | **2.6 ns/hop** | 3 MiB | 4 MiB |
| 16 MiB | 2.5 ms, 4110 faults | **1.1 ms**, 525 faults | 10.6 ns/hop | **8.7 ns/hop** | 23 MiB | 25 MiB |
| 256 MiB | 51.4 ms, 66213 faults | **24.8 ms**, 677 faults | 125.3 ns/hop | **113.9 ns/hop** | 339 MiB | 344 MiB |

The cost is resident memory in 2 MiB steps. In `examples/request_mix.rs`
(`LocalHeap`), RSS with huge pages vs `Never`: 4.0 vs 1.0 MiB with no survivors,
6.1 vs 2.4 MiB at 5% survivors over 64 requests, 14.6 vs 11.6 MiB over 512.
Time per request was unchanged; warm microbenchmarks (`cargo bench`) were also
unchanged, because they reuse memory that is already faulted in.

So huge pages win even for a 1 MiB working set (the L1 TLB covers only 384 KiB
of 4 KiB pages), and the price is 1-3 MiB per heap. `Auto` therefore leaves
small heaps to the deployment's kernel policy instead of refusing, and
guarantees huge pages for big heaps even on `madvise` kernels (Ubuntu's
default). Deployments with many small heaps and tight memory limits should use
`Never`. Not measured: a kernel whose policy is `madvise` (no root on the test
machine); there `Auto` below 16 MiB behaves like the `Never` column.

## Reap

`heap.reap()` returns a `Reap`, a `Copy` handle that borrows only the heap.
Berger, Zorn and McKinley's "reap" (OOPSLA 2002): regions that allow frees.

- **Pages:** single 16 KiB slots claimed from the heap's segments, marked with
  class `REAP_CLASS` and kept out of every class queue. The heap holds one
  current bump page.
- **Allocate:** bump in the current page and increment its `used`. A request
  above 8 KiB or aligned above 4 KiB goes to the heap's size classes; the choice
  depends only on the layout, so free takes the same path.
- **Free:** find the page by masking the address, decrement `used`. If it reaches
  zero, the page goes back to its segment, or, for the current page, the bump
  pointer rewinds to its start. Freeing or shrinking the most recent block gives
  its bytes back, so a `Vec` grows in place.
- **No reset, no scope.** Blocks live as long as the heap. That is the point over
  an arena (survivors need no copy) and the cost: one live block keeps 16 KiB
  resident.

What `examples/request_mix.rs` showed (see the README table): with no survivors
the reap is 18% faster than `LocalHeap`, but each live survivor pins a page, so
memory grows with survival rate times survivor lifetime, and slower once the bump
pointer runs through cold memory. An `Arena` on the same heap, with survivors
copied into the heap, was the fastest at every setting, with about the heap's
footprint.

## Fast paths

- **Allocate:** for `size <= 1024` and `align <= 16`, index `direct[(size + 15) >> 4]`
  directly; larger small classes use `class_for(layout)` into `queues[c]`. Pop
  from `page.free` (or bump the virgin `page.bump` tail if `free` is empty)
  with zero null checks (`EMPTY_PAGE` sentinel has `free = null` and
  `bump == bump_end == null`). `calloc` uses `pop_or_bump_zero_info` to skip
  zeroing virgin OS-zeroed pages and zero only `size` bytes on freelist reuse.
- **Free:** mask the address to find the 1 MiB segment, compute the descriptor
  and subtract `head_back` (`segment::page_of`), push onto `page.free`, and
  decrement `-1`-biased `page.used` (`decl [mem]; js slow`). When `used < 0`,
  `free_small_slow` handles medium-span release, waking a sleeping full page
  (`sleep_wake != 0`, restoring exact `live` count and linking at the back of
  the queue or retiring if `live == 0`), or retiring an empty queued page.
  `LocalHeap` skips the owner check (`!Send` proves the free is local).
- **Slow path** (`pop_or_bump` returns `None`): unlink the full page into
  sleeping state (`sleep_wake = (cap / 4).clamp(1, 32)`, `used = w - 1`) and
  try the next page; else drain remote mail; else claim a page (adapting span
  `1 -> 2 -> 4` slots as `class_pages[c]` grows, falling back down to `base_k`).
  Each slow-path call advances a tick that drives housekeeping.

## Memory return

- **Bounded empty-page retention:** `should_keep_empty(c)` keeps up to 2 empty
  pages for `<= 1 KiB` classes, 1 for `1..=4 KiB`, and 1 for `> 4 KiB` only
  once multi-segment (so single-segment lean threads don't pin multi-slot pages
  and spill into a 2nd segment). Kept empty pages expire after `RETIRE_DELAY`
  (128) ticks; `release_kept_pages` skips classes with `class_pages[c] > 2` in
  O(1) because they can hold no empty pages.
- Cached large mappings idle for `LARGE_CACHE_IDLE_MS` (1000 ms) are unmapped
  (or returned to `ArenaPool`).
- An empty segment is cached (at most `MAX_CACHED_SEGMENTS = 4`); further empty
  segments are returned to `ArenaPool` (`ShardAlloc`) or unmapped (`LocalHeap`).
- **Free slots go back to the OS after a whole idle epoch,** in empty and partly
  used segments alike (the mapping and header stay). Each segment keeps three
  slot bitmaps: *dirty* (freed this epoch), *stale* (freed in an earlier epoch
  and still free) and *purged*. At the end of an epoch, stale slots are
  `madvise(MADV_DONTNEED)`ed and dirty ones become stale. Claiming a slot clears
  it from all three, so a slot is purged only after being free for at least one
  whole epoch.
- **Epochs are wall time:** `EPOCH_MS = 250 ms`, read from
  `CLOCK_MONOTONIC_COARSE` (vDSO, no syscall) once per `HEARTBEAT` (128 refills).
- **Epochs adapt.** Claiming a purged slot is a refault: the purge saved nothing
  and cost a page fault per 4 KiB. An epoch with a refault doubles the epoch
  length, up to 64x (16 s); four clean epochs in a row halve it.
- **Shared `ArenaPool` sweeping (`ShardAlloc`):** `cache::maybe_sweep()` runs
  every `200 ms`, unmapping arenas empty past `ARENA_IDLE_MS` (`1000 ms`) and
  purging dirty free chunks (`2 MiB`-aligned pairs for `Huge` arenas) outside
  all locks.
- `maintain()` runs housekeeping on demand (and drains remote mail for
  `ShardAlloc`). `trim()` releases everything free immediately (including
  `cache::purge_all()` for `ShardAlloc`). `reset(&mut self)` frees all blocks
  at once and keeps up to 4 segments mapped for reuse.

### Fragmentation

`examples/fragmentation.rs`:
1. Fill 256 MiB with 16-1024 B objects.
2. Free 90% of them. Under *random*, survivors are scattered over every page.
   Under *clustered*, runs of 4096 consecutive allocations (about 2 MiB) die
   together.
3. Add 256 MiB of 2-8 KiB objects.
4. Churn: 20 rounds, each replacing half of a 128 MiB live set with sizes from
   a range that drifts every round.

Figures are resident MiB above the baseline, with the best churn time of 3.
Trim means `LocalHeap::trim`, `mi_collect(true)` or `malloc_trim(0)`. AMD
Threadripper PRO 9975WX, THP `always`.

| | glibc | mimalloc | LocalHeap 0.2.0 | LocalHeap `Auto` | LocalHeap `Never` |
|---|---|---|---|---|---|
| clustered, thinned to 33 MiB, then trim | 37 | 54 | 186 | 61 | 58 |
| random, thinned to 26 MiB, then trim | 160 | 283 | 273 | 273 | 268 |
| clustered, 289 MiB live after step 3 | 295 | 338 | 343 | 340 | 329 |
| random, end of churn (128 MiB live) | 242 | 421 | 376 | 376 | 334 |
| random, end of churn, then trim | 193 | 335 | 376 | 326 | 321 |
| random, churn time | 678 ms | 237 ms | 240 ms | 237 ms | 267 ms |

- **When data dies together, its memory now goes back.** 0.2.0 returned only
  wholly empty segments, so after the clustered thinning it kept 186 MiB for
  33 MiB live. It now keeps 61 MiB, close to mimalloc's 54.
- **`Never` returns idle memory as it goes:** 376 to 334 MiB at the end of
  churn without a trim. It pays 4-11% churn time (247 ms in 0.2.0, 256-267 ms
  now, across runs), because purged slots fault back in when reused.
- **`Auto` keeps huge pages whole.** It runs at full speed and returns the rest
  on `trim`.
- **Scattered survivors defeat size classes.** Every page keeps a survivor, so
  neither mimalloc nor `LocalHeap` can return or reuse the space for other
  sizes. glibc coalesces neighbouring free chunks, ends far more compact, and
  runs churn 2.8x slower.

Measurement caveat: `vec_growth_8MiB` swings 16% (248 against 294 µs) between
builds that differ only in unrelated code. With
`-C llvm-args=-align-loops=64`, both run at 247 µs: the swing is the alignment
of the benchmark's push loop, not the heap.

## Thread heaps (`ShardAlloc`)

`ShardAlloc` is a zero-sized allocator value meaning "the current thread's
heap". It is what a global allocator is, in `Allocator` form, and it
implements `GlobalAlloc` too ([below](#global-allocator-and-malloc)).

- **Records.** Each thread's heap lives in a *record* mapped at `RECORD_OFFSET`
  (`0x840`) inside a 16 KiB `os::map_aligned` mapping (never freed; pushed onto
  static `RECORDS`). `new_record()` initializes `inner`, `remote`, `remainder`,
  `local_batches`, and `warm` in place while leaving the all-zero 8 KiB
  `BatchCache` untouched so threads without remote frees never fault its pages.
- **Lookup & empty heap.** A const `thread_local!` `Cell` (`CURRENT`) starts
  pointing at a static read-only `EMPTY` heap whose `direct`/`queues` entries
  all point at `EMPTY_PAGE`. Allocation needs no null check: `EMPTY_PAGE`
  misses straight into `#[cold] #[inline(never)] allocate_slow`, which creates
  or adopts the thread's record. No block is stamped with `EMPTY`'s address, so
  a free through it fails the owner check.
- **Owner stamps.** Every segment header (`0x38`) and large-mapping header holds
  the owning heap's address (`0` for `LocalHeap`). `ShardAlloc::deallocate`
  compares `owner` with `CURRENT` before dereferencing `this`; a mismatch calls
  `remote_free` (`extern "C" fn`), and a zero owner aborts.
- **Unlocked exit & parking.** `ExitGuard` (and pthread `exit_key`) sets
  `CURRENT = torn()` first, flushes outgoing batches, drains its inbox, and
  releases all caches (`local_batches`, kept pages, `large_cache`, and surplus
  empty segments) *completely unlocked* via `park_and_drain_unlocked`.
  `POOL.lock()` is held only for the brief `SeqCst` park/take-inbox handshake
  and warm-flag update (zero syscalls or message drains under `POOL.lock()`).
  `drain_parked` similarly detaches the parked record under `POOL.lock()`,
  drains and releases caches unlocked, then re-parks. Post-exit allocations
  (`torn_allocate`) detach any slabs cached during `record_mail` before dropping
  `POOL.lock()` and return them to `BATCH_POOL` unlocked.

### Results on one thread

Same benchmarks as the README, loop-aligned build (`-C llvm-args=-align-loops=64`),
medians in µs:

| | glibc | mimalloc | `&LocalHeap` | `ShardAlloc` | `Arena` |
|---|---|---|---|---|---|
| `lifo_64B` | 21.7 | 23.7 | **18.3** | **20.0** | **8.3** |
| `batch_mixed` | 520 | 120 | **54.4** | **55.8** | **15.4** |
| `vec_growth_8MiB` | 217 | 319 | 251 | **221** | **212** |
| `tree_32k_nodes` | 779 | 251 | 221 | **216** | **197** |

`ShardAlloc` beats mimalloc on all four single-thread benchmarks (`2.16x` on
`batch_mixed`, `1.44x` on `vec_growth_8MiB`, `1.18x` on `lifo_64B`, `1.16x` on
`tree_32k_nodes`). On `lifo_64B`, the `direct[65]` table, `EMPTY_PAGE` sentinel,
`-1`-biased `used`, constant-threshold `should_keep_empty`, and `RECORD_OFFSET`
brought `LocalHeap` to `18.3 µs` and `ShardAlloc` to `20.0 µs` (~0.17 ns over
`&LocalHeap` for the TLS load and owner check). Marking `allocate_slow`
`#[cold] #[inline(never)]` kept `<ShardAlloc as Allocator>::allocate` compact
without disturbing `batch_mixed`'s register/stack-slot allocation (`55.8 µs`,
within 1.4 µs of `&LocalHeap`).

## Frees from other threads

A block freed on a thread that does not own it travels as a *message* to its
owner's lock-free MPSC inbox (`Remote`, cache-line-aligned):

- **Out-of-band `RemoteBatch` (bit 2, `BATCH_MSG = 4`):** a 4 KiB
  (`align(64)`) pointer array holding `next` (offset 0, for `MsgLink`), `count`,
  and up to `510` small-block pointers (`<= 128 KiB`). The freeing thread
  appends pointers into an L1-hot slab and **never writes into any freed
  block**, eliminating cross-CCD Read-For-Ownership (RFO) cache-line stealing on
  both `remote_free` and the owner's subsequent `malloc`.
- **Small block (untagged) & Group (bit 1, `GROUP_MSG = 2`):** retained as a
  zero-allocation fallback when the slab pool hits its hard cap. Consecutive
  blocks of one 16 KiB slot chain through their first words and splice in O(1).
- **Large block (bit 0, `LARGE_MSG = 1`):** its `LargeHeader` linked via
  `remote_next`, carrying actual mapping size (`map_size - data_off`) for
  byte-budget accounting.

**Bounded striped slab pool (`BATCH_POOL`, `src/cache.rs`):** 32
cache-line-padded spinlocked shards (ABA-free) plus a per-thread `LocalBatches`
cache (`LOCAL_BATCH_CAP = 8`, bulk refill/return `BATCH_BULK = 4`). Slabs are
mapped lazily in 64 KiB (16-slab) OS chunks outside all locks up to a hard cap
of `MAX_BATCH_SLABS = 2048` (`8 MiB` ceiling; `32` slabs / `16 KiB` chunks under
Miri), with a relaxed-count cross-shard steal scan so dedicated producer and
consumer shards balance without stranding slabs.

**Batching & zero-spill leaf `remote_free` (`src/shard.rs`):** each thread keeps
a direct-mapped 128-slot `BatchCache` (`occupied: [u64; 2]` bitmask,
`SLOT_FLUSH_UNITS = 8160` = 127.5 KiB = exact multiple of 510 pointers for every
power-of-two size `16..=256 B`, `BATCH_BUDGET_UNITS = 512 KiB`). Simultaneously
open slabs per thread are capped at `MAX_OPEN_BATCHES = 8`; when a 9th
destination arrives, `evict_fullest_open_batch` flushes the fullest open slot
instead of starving active destinations into intrusive `group_msg`. All cold
transitions tail-call `#[cold] extern "C"` helpers, keeping `remote_free` a
zero-spill 64B-aligned leaf function.

**Owner-side coalesced drain (`Inner::free_remote_batch`, `src/heap.rs`):**
`drain_into` drains `RemoteBatch` slabs using same-page coalescing (maintaining
`(cur_page, cur_head, cur_first, cur_count)` in registers so consecutive
pointers on one page do one `Page::free` splice and one `Page::used` update per
page run) with 8-ahead `prefetchw`, returns each slab to `LocalBatches`, and
charges proportional drain weight (`1 + (count >> 5)`) against `DRAIN_LIMIT = 256`.

Exited threads' records are parked in `POOL` (`park_and_drain_unlocked`). Up to
eight emptied parked heaps stay *warm*, keeping one segment each for fast
adoption; `release_caches_unlocked` returns all `LocalBatches` slabs, kept
pages, and surplus segments before parking. The `SeqCst` park/push handshake is
model-checked by 6 Loom tests (`remote.rs`).

### Results across threads

`cargo bench --bench cross` measures one producer (`producer_consumer`) or four
(`many_to_one`) sending filled buffers (~64 MiB/iter) to one consumer over a
spinning ring (`benches/common/ring.rs`). Unpinned medians on the Threadripper
PRO 9975WX (ratio to mimalloc in brackets):

| case | size | glibc | mimalloc | **ShardAlloc** |
|---|---|---|---|---|
| `producer_consumer` | 64 B | 22.2 ms | 12.1 ms | **2.29 ms (0.19)** |
| | 1 KiB | 18.3 ms | 11.5 ms | **2.55 ms (0.22)** |
| | 16 KiB | 3.15 ms | 1.59 ms | **1.14 ms (0.72)** |
| | 64 KiB | 1.31 ms | 561 µs | **551 µs (0.98)** |
| `many_to_one` | 64 B | 19.5 ms | 17.8 ms | **16.8 ms (0.94)** |
| | 1 KiB | 17.6 ms | 15.6 ms | **13.2 ms (0.85)** |
| | 16 KiB | 2.40 ms | 1.08 ms | **1.03 ms (0.95)** |
| | 64 KiB | 542 µs | 291 µs | **285 µs (0.98)** |

`ShardAlloc` beats both `mimalloc` and `glibc` across all 8 cases (`5.3x` faster
than mimalloc on `producer_consumer/64`; `many_to_one/64` is ~98% ring-buffer
MPSC spin contention).

What moved the numbers, each found with `perf`:

- **Out-of-band `RemoteBatch` vs intrusive `group_msg`:** on `xmalloc-testN`,
  consumer-side `*s.last = m` writes caused 30% of cycles in `remote_free` and
  stalled producer `malloc` on cross-CCD freelist pointer chases (21% of cycles,
  IPC 0.60). Switching to 4 KiB `RemoteBatch` slabs with `evict_fullest_open_batch`
  and `free_remote_batch` jumped IPC `0.60 -> 1.55`, cutting `xmalloc-testN`
  from `0.091 s` to **`0.040 s` (`2.46B frees/s`)** and `producer_consumer/64`
  from `3.75 ms` to **`2.29 ms`**.
- **Drain before a fresh page** reused sent-back memory before touching cold
  pages; **warm parked heaps** eliminated thread-churn refaults.
- **Unlocked exit & `drain_parked`:** removing syscalls and message drains from
  under `POOL.lock()` eliminated multi-thread convoying on `larsonN` and
  `sh8benchN`.
- Tried and dropped: 8-byte minimum size class (`direct[129]` gave 0% on
  `alloc-test1` and regressed `glibc-simple` +3.6%), `xchg`-based Vyukov inbox
  (`xchg` inbox pop was only 0.13% of `xmalloc-testN` cycles).

## Global allocator and `malloc`

`ShardAlloc` implements `GlobalAlloc` over its `Allocator` methods, and
`malloc/` builds the C and C++14/17 allocation API (`malloc`, `free`, `calloc`,
`realloc`, `reallocarray`, `posix_memalign`, `aligned_alloc`, `memalign`,
`valloc`, `pvalloc`, `malloc_usable_size`, `malloc_trim`, and all C++
`operator new`/`delete` overloads including sized, aligned `std::align_val_t`,
and `std::nothrow_t`) as a shared library for `LD_PRELOAD`:

- **Zero-branch unsized `free(p)` & `usable_size(p)`.** Because `ShardAlloc`
  1 MiB-aligned large mappings place `LARGE_OWNER_TAG` (`1`) at
  `segment::OWNER_OFFSET` (`0x38`), `free_unsized` checks only
  `(p & (1 MiB - 1)) == 0` (cold over-aligned `align >= 1 MiB` branch), then
  reads `*(p & !(1 MiB - 1) + 0x38)` and compares with `CURRENT` — a single
  compare distinguishes local small/medium blocks from both remote frees and
  large mappings, with zero `segmap` lookup and zero 4 KiB alignment detour.
- **Zero-spill 64B-aligned leaf fast paths.** `malloc`, `free`, `calloc`,
  `memalign`, `_Znwm`, `_ZdlPvm`, and `remote_free` tail-call `#[cold] #[inline(never)]`
  helpers for slow paths and are built with `-Z tls-model=initial-exec`,
  `-C link-arg=-Wl,-Bsymbolic`, `-C llvm-args=-align-loops=64`, and
  `-C llvm-args=-align-all-functions=6`. `malloc/tests/run.sh` verifies zero
  `__tls_get_addr` calls.
- **C++14/17 exception & POSIX `errno` fidelity.** Throwing `operator new`
  uses `extern "C-unwind"` with `std::get_new_handler` and `RTLD_NEXT`
  delegation to `libstdc++` for `std::bad_alloc` (and `std::nothrow_t` fallback).
  `os::map_aligned`, `os::unmap`, `os::unreserve`, and `os::purge` preserve
  `errno` across internal OS calls (`preserving_errno`) so `free()` and
  `posix_memalign()` never clobber caller `errno` (POSIX.1-2024).
- **Thread exit & re-entrancy.** Both `ExitGuard` and a pthread key destructor
  (`exit_key`) call `exit_thread()`. `CURRENT` switches to `torn()` during
  setup and teardown so re-entrant allocations take `torn_allocate`.
- **`fork`.** `pthread_atfork` handlers take locks in strict global order
  `shard::POOL -> cache::POOL (ArenaPool) -> cache::BATCH_POOL[0..32]` before
  `fork` and release in reverse order in both parent and child (zero syscalls
  under any shard or pool lock; tested by `fork_while_another_thread_holds_the_pool_lock`,
  `t6_fork_while_another_thread_holds_the_cache_lock`, and
  `t7_fork_while_another_thread_holds_batch_pool_lock`).

### mimalloc-bench

[mimalloc-bench](https://github.com/daanx/mimalloc-bench) with each allocator
preloaded (`malloc/bench/run.py`), AMD Ryzen Threadripper PRO 9975WX 32C/64T
(Zen 5, Linux, THP `always`), 64 threads where a benchmark takes a count (128
for `sh6benchN`/`sh8benchN`, 16 for `alloc-testN`), median of three interleaved
runs. Ratios are relative to mimalloc v3.7.0 (`mi3`); `sn` is snmalloc 0.7.6,
`je` is system jemalloc (`xmalloc-testN` comparison).

| benchmark | mimalloc v3.7.0 | snmalloc 0.7.6 | **shardheap** |
|---|---|---|---|
| cfrac | 2.136 s, 13 MiB | 2.134 s (1.00), 13 MiB | **2.117 s (0.99)**, 14 MiB |
| alloc-test1 | 1.909 s, 16 MiB | 1.901 s (1.00), 18 MiB | **1.839 s (0.96)**, 18 MiB |
| alloc-testN | 1.893 s, 32 MiB | 1.904 s (1.01), 36 MiB | **1.874 s (0.99)**, **14 MiB** |
| larsonN | 0.654 s, 558 MiB | 0.696 s (1.06), 808 MiB | **0.577 s (0.88)**, 649 MiB |
| larsonN-sized | 0.626 s, 569 MiB | 0.681 s (1.09), 823 MiB | **0.585 s (0.93)**, 649 MiB |
| sh6benchN | **0.027 s**, 243 MiB | 0.028 s (1.03), 524 MiB | 0.028 s (1.02), 344 MiB |
| sh8benchN | 0.070 s, 337 MiB | 0.069 s (0.98), 446 MiB | **0.060 s (0.86)**, 349 MiB |
| xmalloc-testN | 0.089 s, 103 MiB | 0.089 s (1.00), 302 MiB | **0.040 s (0.45)**, 252 MiB |
| cache-thrashN | 0.035 s, 12 MiB | 0.033 s (0.95), 14 MiB | **0.032 s (0.91)**, 13 MiB |
| cache-scratchN | 0.025 s, 13 MiB | **0.023 s (0.89)**, 12 MiB | **0.023 s (0.91)**, 13 MiB |
| malloc-large | 0.990 s, 588 MiB | 0.995 s (1.00), 676 MiB | **0.984 s (0.99)**, 594 MiB |
| mstressN | 1.073 s, 1123 MiB | **1.048 s (0.98)**, 1644 MiB | 1.073 s (1.00), 1399 MiB |
| rptestN | 0.779 s, 415 MiB | 0.579 s (0.74), 610 MiB | **0.569 s (0.73)**, 432 MiB |
| glibc-simple | 0.766 s, 13 MiB | 0.776 s (1.01), 13 MiB | **0.748 s (0.98)**, 13 MiB |
| glibc-thread | 0.110 s, 171 MiB | 0.111 s (1.00), 73 MiB | **0.109 s (0.99)**, **16 MiB** |

(`xmalloc-testN` vs jemalloc in the same 3-round interleaved run: `shardheap`
**`0.040 s, 252 MiB`** vs `jemalloc` `0.064 s, 510 MiB` — 1.60x faster at half
the RSS. `cache-thrash1` and `cache-scratch1` spend >99.99% of runtime in a
2B-iteration non-allocator loop.)

Key wins over the initial Phase 4 baseline:
- **`xmalloc-testN` (`0.091 -> 0.040 s`, 2.46B frees/s):** out-of-band
  `RemoteBatch` + striped `BatchPool` + `free_remote_batch` eliminated cross-CCD
  RFOs on both consumer `remote_free` and producer `malloc`.
- **`sh8benchN` (`0.295 -> 0.060 s`, 4.9x), `larsonN` (`0.90 -> 0.577 s`),
  `mstressN` (`1.92 -> 1.073 s`), `rptestN` (`0.70 -> 0.569 s`):** 1 MiB
  segments, lock-free 64 MiB `ArenaPool`, unlocked `exit_thread`/`drain_parked`,
  virgin-zero `calloc`, adaptive spans, and `sleep_wake` hysteresis.
- **`alloc-test1` (`2.58 -> 1.839 s`), `glibc-simple` (`1.01 -> 0.748 s`),
  `cfrac` (`2.45 -> 2.117 s`):** zero-spill leaf C/C++ entrypoints, C++14/17
  overrides, `direct[65]`, `-1`-biased `used`, Segment #0 THP for the first two
  records, and 64B loop/function alignment.
- **`glibc-thread` (`0.191 s / 264 MiB -> 0.109 s / 16 MiB`) &
  `cache-scratchN` (`137 -> 13 MiB`):** 3rd+ threads keep Segment #0 in
  `ArenaKind::NoHuge` (4 KiB pages) with immediate release of empty >4 KiB pages
  while single-segment.

## What Rust allows that C does not

- **The size comes with every free.** The class, and the small/large decision,
  come from the `Layout` rather than a metadata read. The allocator contract
  allows any size between the requested size and the returned length on free,
  and every such size maps to the same class.
- **No thread-local lookup:** the heap is passed as the allocator value.
- **No owner check on free:** `!Send` enforced by the compiler.
- **Lifetimes replace runtime checks:** `Vec<T, &LocalHeap>` borrows the heap, so
  the heap cannot be dropped or reset while blocks are live.

## Unsafe surface and checking

All raw-memory logic is in `heap.rs`, `segment.rs`, `cache.rs`, `shard.rs`,
`remote.rs`, and `os.rs`. Free-list links are stored as pointers. As a global
allocator, a pointer handed to `dealloc` or `realloc` comes from std's `Box`
and `Vec`, whose references narrow it to the value (one byte for a `Box<u8>`),
and three rules follow:

- **Metadata is never reached through it.** Reading the segment header or a
  large header through the caller's pointer is undefined behaviour under
  both Stacked and Tree Borrows. Segment and large headers expose their
  provenance when they are mapped; `segment_of` and `large_header` look them
  up with `ptr::with_exposed_provenance`.
- **A block handed out again carries our provenance**, not its last user's:
  a block popped off a free list (`pop_free`, `take_block`) and a block
  resized in place (`own_small`, `resize_large`).
- **A block being freed is written through the caller's pointer.** During
  the free, the caller's tag is protected; a write through any other
  provenance would invalidate it. Tree Borrows allows the write past the
  tag's initial range; Stacked Borrows does not, and no allocator that links
  freed blocks through their own memory can pass it for a `Box<u8>`. The
  global-allocator test runs under Tree Borrows; the rest under both.

Under Miri, `os.rs` maps memory with the system allocator, so Miri checks
everything above the syscalls, with permissive provenance:

```
MIRIFLAGS=-Zmiri-permissive-provenance cargo +nightly miri test --lib --test cross --test model
MIRIFLAGS='-Zmiri-permissive-provenance -Zmiri-tree-borrows' cargo +nightly miri test --test global
```

`tests/model.rs` runs random allocate, free, grow and shrink sequences across
every size range and alignment. It fills each block with a tag, checks the tag on
every free and resize, asserts live blocks are pairwise disjoint, and checks the
byte accounting returns to zero.

## Roadmap

1. **Phase 1 (this crate):** `LocalHeap` (with a huge-page policy, optionally
   over a fixed region), `Arena` (on the OS or on a heap), `Reap` and
   `StackArena`.
2. **Phase 2:** optional glommio integration: a heap per executor,
   `maintain()` from the reactor's idle path, byte accounting per task queue
   feeding the scheduler, allocation sampling on the slow path.
3. **Phase 3:** a `Send` heap handle with remote frees, in two stages
   (`docs/superpowers/specs/2026-11-19-remote-frees-design.md`).
   - **Stage A (done):** thread heaps and `ShardAlloc` on one thread, with the
     owner stamps and the check a global allocator pays; it ties mimalloc on
     `lifo_64B` and beats it on the other three benchmarks.
   - **Stage B (done):** remote frees batched to the owner's inbox (one
     atomic per batch), with group and carrier messages; exited threads' heaps
     parked in a pool and adopted, warm ones first; `ShardAlloc` is
     `Send + Sync`; the handshake checked with Loom.
4. **Phase 4 (done):** `GlobalAlloc` for `ShardAlloc`, zero-branch unsized
   `free`/`usable_size`, re-entrancy, `fork` lock ordering, C and C++14/17
   `malloc/` preload library, 1 MiB segments with adaptive spans & in-segment
   medium spans, shared lock-free 64 MiB `ArenaPool`, out-of-band `RemoteBatch`
   with 32-shard bounded `BatchPool`, and full `mimalloc-bench` & Rust tuning
   (13/15 #1 on `mimalloc-bench`, 12/12 sweep over mimalloc on Rust benches,
   checked with Miri SB/TB and Loom).

## Known limits (phase 1)

- Segregated size classes cannot reuse a hole for a block of another class.
  When survivors are scattered over every page (`fragmentation random`), freed
  memory stays resident until those pages empty, as with mimalloc; glibc
  coalesces neighbouring free chunks and does better there.
- Housekeeping runs from the allocation slow path and `maintain()`; a heap that
  neither allocates nor is maintained keeps its free memory until `trim()`.
- Linux only for real memory (`mmap`); elsewhere `os.rs` uses the system allocator.
- Metadata is found through exposed provenance (see
  [checking](#unsafe-surface-and-checking)), so Miri runs in permissive mode,
  not strict. Carving every segment out of one reserved address range would
  allow `REGION.with_addr(addr)` instead, strict and as cheap; large blocks,
  which grow with `mremap`, would need a way to stay in the range.
- The pool's lock is a spin lock with yield; Loom cannot explore spin loops,
  so under Loom it is Loom's mutex, and the flag itself is checked by a
  native contention test.
