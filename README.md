# shardheap

[![crates.io](https://img.shields.io/crates/v/shardheap.svg)](https://crates.io/crates/shardheap)
[![docs.rs](https://docs.rs/shardheap/badge.svg)](https://docs.rs/shardheap)
[![CI](https://github.com/dahankzter/shardheap/actions/workflows/ci.yml/badge.svg)](https://github.com/dahankzter/shardheap/actions/workflows/ci.yml)
[![MSRV 1.100](https://img.shields.io/badge/rustc-1.100+-blue.svg)](#status)

Shared-nothing allocators for Rust's stable `Allocator` API (Rust 1.100): a
mimalloc-style heap, and bump allocators for objects that die together, all
sharing one pool of memory per thread.

```rust
use shardheap::{Arena, LocalHeap};

let heap = LocalHeap::new();                       // one per thread or executor
let mut cache: Vec<Vec<u8, &LocalHeap>> = Vec::new();

let mut arena = Arena::new_in(&heap);              // request scratch, from the heap
for request in 0..1000u32 {
    let mut body: Vec<u8, &Arena<&LocalHeap>> = Vec::new_in(&arena);
    body.extend_from_slice(b"...parse, transform, render...");
    if request % 100 == 0 {
        let mut keep = Vec::new_in(&heap);         // the few survivors are copied out
        keep.extend_from_slice(&body);
        cache.push(keep);
    }
    drop(body);
    arena.reset();                                 // the rest goes at once
}
println!("{:?}", heap.stats());                    // built-in byte accounting
```

Forgetting to copy a survivor out is a compile error at `reset`, not a dangling
pointer.

## Why

General-purpose allocators pay for things a thread-per-core program does not
need, and cannot use what Rust already knows:

- **Ownership instead of atomics.** `LocalHeap` is `!Send`, so every collection
  allocated from it is too. Every free provably happens on the owning thread:
  no atomics, no owner check.
- **The size comes with every free.** Rust passes the `Layout` to `deallocate`,
  so the size class comes from the layout rather than a metadata lookup.
- **Lifetimes instead of runtime checks.** A `Vec<T, &Arena>` borrows the arena,
  so the arena cannot be reset or dropped while anything still points into it.
- **Pick the allocator per collection.** Long-lived state goes in the heap,
  request scratch in an arena, and both draw from the same resident memory.

## Which one for which objects

| type | allocate | free | for |
|---|---|---|---|
| `LocalHeap` | `direct[65]` table (`<= 1 KiB`) + free-list pop / bump per adaptive 16–64 KiB page, 88 size classes + in-segment medium spans up to 512 KiB | push onto the page's local list (`-1`-biased `used` + `sleep_wake` hysteresis) | objects with independent lifetimes |
| `Arena` (`Arena::new()` or `Arena::new_in(&heap)`) | aligned pointer bump; the newest block grows in place | nothing; `reset` frees all at once | objects that die together: a request, a pass, a frame |
| `Reap` (`heap.reap()`) | pointer bump in 16 KiB heap pages | decrement the page's count; empty pages return to the heap | mostly die together, survivors that cannot be copied out |
| `StackArena` | bump in a stack buffer, then a fallback allocator | newest block only | scratch collections in one function |

Any of them can sit on a heap whose memory is one registered region
(`LocalHeap::with_region`), for I/O buffers that need no copy.

## Registered I/O memory

`LocalHeap::with_region(bytes, HugePages::Auto)` takes all its memory from one
region mapped up front, so every block (and every `Arena` or `Reap` block on
it) lies in a range that can be registered once with io_uring, RDMA or a
shared-memory window:

```rust
use shardheap::{HugePages, LocalHeap};

let heap = LocalHeap::with_region(64 << 20, HugePages::Auto).unwrap();
let region = heap.region().unwrap();       // register this once
let mut payload: Vec<u8, &LocalHeap> = Vec::new_in(&heap);
payload.extend_from_slice(b"built with ordinary std APIs");
payload.resize(64 << 10, 0);
assert!(heap.in_region(payload.as_ptr())); // so: a fixed-buffer write, no copy
```

Region memory is never unmapped, purged or remapped while the heap lives
(registered pages are pinned); large blocks grow in place into free space after
them. When the region is full, the heap falls back to the OS and `in_region`
says so. In a glommio prototype this cut CPU per 1 MiB O_DIRECT write by 62%
against building a `Vec<u8>` and copying it into a registered buffer.

## Huge pages

`LocalHeap::new()` follows the kernel's transparent-huge-page policy while the
heap is small and asks for 2 MiB pages once it maps 16 MiB
(`HugePages::Auto`); `with_huge_pages` selects `Always`, `Never` or `Kernel`.
On Zen 5, huge pages made building 256 MiB of nodes 2.1x faster (98x fewer page
faults) and random pointer chasing 10-45% faster from 1 MiB to 256 MiB working
sets, for 1-3 MiB more resident memory per heap. Details in
[DESIGN.md](DESIGN.md#huge-pages).

## Returning memory

Freed memory stays resident for reuse for one purge epoch (250 ms, doubling up
to 16 s while purged memory keeps being needed again soon after), then goes back
to the OS, including free slots inside segments still in use. `ShardAlloc` also
packs segments and `1..=32 MiB` large spans into shared lock-free 64 MiB arenas
whose empty mappings and 2 MiB-aligned idle pairs are swept in the background.
Housekeeping runs from the allocation slow path, so a heap that goes quiet needs
a nudge: call `heap.maintain()` from an event loop's idle hook, or `heap.trim()`
to return everything free at once.

After freeing 90% of 256 MiB of small objects in runs that die together, then
trimming (`cargo run --release --example fragmentation -- <allocator> clustered`):
glibc keeps 37 MiB resident, mimalloc 54, LocalHeap 61 (0.2.0 kept 186). When
survivors are scattered over every page, no size-class allocator can return
much; see [DESIGN.md](DESIGN.md#fragmentation).

## Benchmarks: one lifetime profile at a time

Median time per iteration through the same `Vec::new_in` / `Box::new_in` code
(`cargo bench` with `RUSTFLAGS='-C llvm-args=-align-loops=64'`, AMD
Threadripper PRO 9975WX, rustc 1.100). Lower is better. Arenas (bumpalo and
`Arena`) are reset inside every iteration, and the reset is part of their time.

| workload | glibc | mimalloc | mimalloc `mi_heap` | **LocalHeap** | **ShardAlloc** | bumpalo | **Arena** |
|---|---|---|---|---|---|---|---|
| alloc/free one 64 B box, 10k times | 21.7 µs | 23.7 µs | 28.2 µs | **18.3 µs** | **20.0 µs** | 8.6 µs | **8.3 µs** |
| 10k mixed-size buffers live, then freed | 520 µs | 120 µs | 120 µs | **54.4 µs** | **55.8 µs** | 14.9 µs | **15.4 µs** |
| grow a `Vec<u64>` to 8 MiB | 217 µs | 319 µs | 319 µs | **251 µs** | **221 µs** | 320 µs | **212 µs** |
| build and drop a 32k-node boxed tree | 779 µs | 251 µs | 251 µs | **221 µs** | **216 µs** | 202 µs | **197 µs** |

`ShardAlloc` finds the current thread's heap through a thread-local and checks
the owner on every free, which is what a global allocator such as mimalloc
does on every `malloc` and `free`. It beats mimalloc on all four workloads
(2.16x faster on `batch_mixed`, 1.44x on `vec_growth_8MiB`, 1.18x on `lifo_64B`);
what it pays over `&LocalHeap` on `lifo_64B` is about 0.17 ns per allocate/free
pair ([DESIGN.md](DESIGN.md#thread-heaps-shardalloc)).

The arenas win by doing almost nothing: allocation is an aligned pointer bump and
freeing is free. That only works when objects die together; `LocalHeap` is the
general-purpose heap that reuses memory block by block.

These are single-thread numbers; frees from other threads, and whole programs
on shardheap as their global allocator, are below.

## Across threads: allocated on one thread, freed on another

`cargo bench --bench cross`: producers allocate filled `Vec<u8, A>`s and send
them over a bounded ring to one consumer that drops them. `producer_consumer`
has one producer, `many_to_one` four. Median time per iteration (about 64 MiB of
buffers), threads unpinned, ratio to mimalloc in brackets:

| | glibc | mimalloc | **ShardAlloc** |
|---|---|---|---|
| producer_consumer, 64 B | 22.2 ms | 12.1 ms | **2.29 ms (0.19)** |
| producer_consumer, 1 KiB | 18.3 ms | 11.5 ms | **2.55 ms (0.22)** |
| producer_consumer, 16 KiB | 3.15 ms | 1.59 ms | **1.14 ms (0.72)** |
| producer_consumer, 64 KiB | 1.31 ms | 561 µs | **551 µs (0.98)** |
| many_to_one, 64 B | 19.5 ms | 17.8 ms | **16.8 ms (0.94)** |
| many_to_one, 1 KiB | 17.6 ms | 15.6 ms | **13.2 ms (0.85)** |
| many_to_one, 16 KiB | 2.40 ms | 1.08 ms | **1.03 ms (0.95)** |
| many_to_one, 64 KiB | 542 µs | 291 µs | **285 µs (0.98)** |

A freed block becomes a message to the heap that made it. The freeing thread
batches small blocks per destination into out-of-band 4 KiB pointer arrays
(`RemoteBatch`, backed by a bounded 32-shard slab pool, with intrusive
same-page `group_msg` as fallback) and pushes each batch onto the owner's inbox
with one compare-and-swap. Because the freeing thread never writes into the
freed objects, their cache lines stay in the owner's cache until the owner
coalesces them back onto its page free lists with 8-ahead `prefetchw`;
`ShardAlloc` beats both `mimalloc` and `glibc` on all eight cases (5.3x faster
than mimalloc on `producer_consumer/64`). See
[DESIGN.md](DESIGN.md#frees-from-other-threads).

## As the global allocator, or `malloc` for any program

```rust
#[global_allocator]
static A: shardheap::ShardAlloc = shardheap::ShardAlloc::new();
```

`malloc/` builds `libshardheap_malloc.so`, the C and C++14/17 allocation API
over the same heaps, for `LD_PRELOAD` (nightly, for `-Z tls-model=initial-exec`;
see [malloc/README.md](malloc/README.md)). Against mimalloc v3.7.0 and snmalloc
0.7.6 on mimalloc-bench (AMD Ryzen Threadripper PRO 9975WX 32C/64T, median of
three interleaved runs, 64 threads where a benchmark takes a count, 128 for
`sh6bench`/`sh8bench`, time relative to mimalloc v3.7.0; full table with RSS in
[DESIGN.md](DESIGN.md#mimalloc-bench)):

| benchmark | mimalloc v3.7.0 | snmalloc 0.7.6 | **shardheap** |
|---|---|---|---|
| cfrac | 2.136 s, 13 MiB | 2.134 s (1.00), 13 MiB | **2.117 s (0.99)**, 14 MiB |
| alloc-test, 1 thread | 1.909 s, 16 MiB | 1.901 s (1.00), 18 MiB | **1.839 s (0.96)**, 18 MiB |
| alloc-test, 16 threads | 1.893 s, 32 MiB | 1.904 s (1.01), 36 MiB | **1.874 s (0.99)**, **14 MiB** |
| larson, 64 threads | 0.654 s, 558 MiB | 0.696 s (1.06), 808 MiB | **0.577 s (0.88)**, 649 MiB |
| larson-sized, 64 threads | 0.626 s, 569 MiB | 0.681 s (1.09), 823 MiB | **0.585 s (0.93)**, 649 MiB |
| sh6bench, 128 threads | **0.027 s**, 243 MiB | 0.028 s (1.03), 524 MiB | 0.028 s (1.02), 344 MiB |
| sh8bench, 128 threads | 0.070 s, 337 MiB | 0.069 s (0.98), 446 MiB | **0.060 s (0.86)**, 349 MiB |
| xmalloc-test, 64 threads | 0.089 s, 103 MiB | 0.089 s (1.00), 302 MiB | **0.040 s (0.45)**, 252 MiB |
| malloc-large | 0.990 s, 588 MiB | 0.995 s (1.00), 676 MiB | **0.984 s (0.99)**, 594 MiB |
| mstress, 64 threads | 1.073 s, 1123 MiB | **1.048 s (0.98)**, 1644 MiB | 1.073 s (1.00), 1399 MiB |
| rptest, 64 threads | 0.779 s, 415 MiB | 0.579 s (0.74), 610 MiB | **0.569 s (0.73)**, 432 MiB |
| glibc-simple | 0.766 s, 13 MiB | 0.776 s (1.01), 13 MiB | **0.748 s (0.98)**, 13 MiB |
| glibc-thread, 64 threads | 0.110 s, 171 MiB | 0.111 s (1.00), 73 MiB | **0.109 s (0.99)**, **16 MiB** |

On `xmalloc-testN`, `shardheap` runs at **2.46B frees/sec (`0.040 s`, 252 MiB)**,
2.23x faster than mimalloc v3.7.0 (`0.089 s`) and snmalloc 0.7.6 (`0.089 s`),
and 1.60x faster than jemalloc (`0.064 s`) at half its resident memory (`510 MiB`).
On `glibc-thread`, keeping each thread's first segment on 4 KiB pages (`NoHuge`)
holds peak RSS to `16 MiB` against mimalloc's `171 MiB` (10.7x lower) while
matching throughput. Overall, `shardheap` places #1 or tied #1 on 13 of 15
benchmarks across the full suite (including `cache-thrashN` and `cache-scratchN`).

## Mixed lifetimes: most objects die with their request, a few survive

`examples/request_mix.rs`: each request fills 500 buffers of mixed sizes
(about 340 KB) and grows an index vector. A share of the buffers survives into a
cache that holds the survivors of the last *window* requests. Time per request
and resident memory at the end (best of 3 runs, one process per allocator). About
5 µs of every request is writing the buffers, the same for all.

| survivors, window | mimalloc | LocalHeap | Reap | Arena on LocalHeap, survivors copied | bumpalo, survivors copied to mimalloc |
|---|---|---|---|---|---|
| none | 7.64 µs, 6.0 MiB | 7.69 µs, 4.0 MiB | 6.34 µs, 2.0 MiB | **5.14 µs**, 2.6 MiB | 5.31 µs, 0.6 MiB |
| 0.2%, 64 | 7.54 µs, 6.0 MiB | 7.57 µs, 4.0 MiB | 6.60 µs, 8.0 MiB | **5.11 µs**, 4.6 MiB | 5.18 µs, 4.7 MiB |
| 1%, 64 | 7.55 µs, 6.1 MiB | 7.29 µs, 4.1 MiB | 7.11 µs, 16.1 MiB | **5.23 µs**, 6.7 MiB | 5.43 µs, 4.7 MiB |
| 5%, 1 | 7.88 µs, 6.1 MiB | 7.85 µs, 4.0 MiB | 6.81 µs, 2.0 MiB | **5.90 µs**, 6.7 MiB | 6.00 µs, 6.7 MiB |
| 5%, 64 | 7.85 µs, 6.1 MiB | 7.60 µs, 6.1 MiB | 7.48 µs, 24.1 MiB | **5.92 µs**, 6.6 MiB | 5.99 µs, 6.7 MiB |
| 5%, 512 | 9.34 µs, 16.6 MiB | 8.89 µs, 14.6 MiB | 17.48 µs, 176.6 MiB | **5.96 µs**, 15.1 MiB | 6.02 µs, 15.1 MiB |

- **An arena plus explicit copying of survivors wins everywhere.** Copying a few
  survivors costs far less than any per-object free. The borrow checker is what
  makes this safe: a survivor that was not copied out is a compile error at
  `reset`, not a dangling pointer.
- **The reap wins only when survivors are rare or short-lived.** Every live
  survivor pins a 16 KiB page (earlier 64 KiB in the table above). At 5%
  survival over 512 requests memory grows with survivor lifetime, and the bump
  pointer then runs through cold memory, so it gets slower too. Use it where
  survivors cannot be copied out: they are decided deep in other code, or
  something depends on their address.
- Survivors' resident memory is the same for every allocator that copies them
  into a general heap, so the footprint is decided by where survivors live, not
  by the arena.


## Status

`LocalHeap`, `Arena`, `Reap`, `StackArena`, `ShardAlloc`, and the `malloc/`
C/C++ preload library are implemented and checked under Miri (Stacked Borrows
and Tree Borrows), Loom, and C/C++ smoke/TSD tests; [DESIGN.md](DESIGN.md)
covers the layout, fast paths, shared arena & batch pools, how memory goes back
to the OS, the unsafe surface, and the roadmap.

- **`LocalHeap` and the arenas are `!Send`.** `ShardAlloc` gives each thread
  its own heap and is `Send + Sync`: its collections can be freed on any
  thread. It also works as `#[global_allocator]`, and as `malloc` / C++
  `operator new`/`delete` through `malloc/`.
- **Rust 1.100 or newer:** the `Allocator` trait was stabilized there.
- **Linux** gets `mmap`, `mremap` and `madvise`. Other platforms, and Miri, take
  memory from the system allocator instead.
- Experimental: the API may change, and it has not run in production.

## Checking

```
cargo test
cargo test --release
MIRIFLAGS=-Zmiri-permissive-provenance cargo +nightly miri test --lib --test cross --test model
MIRIFLAGS='-Zmiri-permissive-provenance -Zmiri-tree-borrows' cargo +nightly miri test --test global
LOOM_MAX_PREEMPTIONS=3 RUSTFLAGS='--cfg loom' cargo test --release --lib remote
cargo bench          # vs glibc, mimalloc, mimalloc first-class heaps, bumpalo
cargo bench --bench cross   # frees on another thread
malloc/tests/run.sh         # the C/C++ preload library (api.c, tsd.c, smoke.cpp, everyday programs)
cargo run --release --example request_mix -- reap 50 64   # allocator, survivors ‰, window
cargo run --release --example thp -- auto                 # huge-page policy
cargo run --release --example fragmentation -- heap clustered  # or glibc, mimalloc; random
```

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
