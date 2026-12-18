//! [`LocalHeap`]: a single-threaded heap implementing [`Allocator`].

use core::alloc::{AllocError, Allocator, Layout};
use core::cell::UnsafeCell;
use core::fmt;
use core::marker::PhantomData;
use core::ptr::{self, NonNull};

use crate::class::{self, DIRECT_SLOTS, NUM_CLASSES};
use crate::os::{self, PAGE};
use crate::region::Region;
use crate::remote::{Link, Msg};
use crate::segmap;
#[cfg(debug_assertions)]
use crate::segment::MAGIC;
use crate::segment::{self, Block, NO_ARENA, Page, SEGMENT_SIZE, SLOT_SIZE, SegAdvice, Segment};

/// Empty segments kept mapped for reuse (~4 MiB of 1 MiB segments); further empty segments are released.
const MAX_CACHED_SEGMENTS: usize = 4;
/// Segments kept by [`LocalHeap::reset`].
const MAX_RESET_SEGMENTS: usize = 4;
/// Slow-path events (page refills) between purge checks (~2 MiB of 16 KiB pages).
const HEARTBEAT: u64 = 128;
/// Milliseconds a cached large mapping is kept idle before it is unmapped.
/// Wall time, as for `EPOCH_MS`: counted in slow-path events, a mapping freed
/// between bursts of small allocations aged out before it could be reused
/// (one map and unmap per large block, 20 000 a run on sh8bench).
const LARGE_CACHE_IDLE_MS: u64 = 1000;
/// Slow-path events the last empty page of a class is kept before its slots go
/// back to the segment (~2 MiB of 16 KiB pages).
const RETIRE_DELAY: u64 = 128;
/// Purge epoch for free slots of segments, in milliseconds: a slot free for a
/// whole epoch is returned to the OS at its end; the mapping stays. Wall time rather
/// than slow-path events, which pass in microseconds under heavy allocation.
const EPOCH_MS: u64 = 250;
/// Longest purge epoch, as a power-of-two multiple of `EPOCH_MS`. The epoch doubles whenever purged slots are claimed again
/// within it (the purge cost a refault and saved nothing) and halves after
/// `CLEAN_EPOCHS` epochs in a row without that.
const MAX_EPOCH_SHIFT: u32 = 6;
/// See `MAX_EPOCH_SHIFT`. Halving after a single clean epoch oscillates: the
/// epoch after a refault purges nothing new, so it is always clean.
const CLEAN_EPOCHS: u32 = 4;
/// Freed large mappings kept per heap for reuse.
const LARGE_CACHE_SLOTS: usize = 24;
/// Upper bound on the bytes held in a heap's large-mapping cache.
const LARGE_CACHE_MAX_BYTES: usize = 256 << 20;
/// Maximum bounded mail-drain rounds before taking a fresh page for an empty class.
const MAX_MAIL_ROUNDS: usize = 16;

/// Under [`HugePages::Auto`], segments ask for huge pages once the heap maps
/// this much (sixteen 1 MiB segments). Huge pages cost about 1-3 MiB of extra
/// resident memory per heap (partly used 2 MiB pages), which multiplies across
/// many-thread workloads if enabled on small per-thread heaps, and triggers
/// synchronous compaction under Linux `defrag=defer+madvise`.
const HUGE_AFTER: usize = 16 << 20;
/// Under [`HugePages::Auto`], large mappings of at least this size ask for huge
/// pages (one 2 MiB huge page).
const HUGE_LARGE_MIN: usize = 2 << 20;

/// How a [`LocalHeap`] uses transparent huge pages (2 MiB pages on x86-64 Linux;
/// elsewhere every setting behaves like `Kernel`).
///
/// Huge pages cut page faults by up to 512x and TLB misses, but memory becomes
/// resident in 2 MiB steps, so a heap holds 1-3 MiB more than it uses. Measured
/// on Zen 5 (see `DESIGN.md`): building 256 MiB of nodes 2.1x faster, random
/// pointer chasing 10-45% faster from 1 MiB to 256 MiB working sets, and a
/// request workload using 1 MiB holding 4 MiB instead of 1.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HugePages {
    /// Follow the kernel's policy while the heap is small; once it maps 16 MiB,
    /// ask for huge pages even where the policy is `madvise`: new segments
    /// immediately, existing ones when `khugepaged` gets to them (in the
    /// background; nothing is collapsed synchronously). Large mappings of at
    /// least 2 MiB always ask. Never refuses huge pages the kernel would give.
    #[default]
    Auto,
    /// Every segment and large mapping asks for huge pages (`MADV_HUGEPAGE`),
    /// including on kernels whose policy is `madvise`.
    Always,
    /// Never use huge pages (`MADV_NOHUGEPAGE`), even where the kernel's policy
    /// is `always`: the leanest choice for many small heaps.
    Never,
    /// Leave the system policy (`/sys/kernel/mm/transparent_hugepage/enabled`)
    /// in charge.
    Kernel,
}

/// A freed large mapping kept mapped (and its pages resident) for reuse.
#[derive(Clone, Copy)]
struct CachedMap {
    base: *mut u8,
    size: usize,
    /// `now_ms()` when it was cached.
    idle_since: u64,
}

const NO_MAP: CachedMap = CachedMap {
    base: ptr::null_mut(),
    size: 0,
    idle_since: 0,
};

/// Counters reported by a [`LocalHeap`] or [`ShardAlloc`](crate::ShardAlloc).
/// Small-block `allocated_bytes` is derived on demand in [`LocalHeap::stats`]
/// so the allocation fast path pays zero counter overhead.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Bytes currently handed out: block sizes plus large mappings.
    pub allocated_bytes: usize,
    /// Bytes currently mapped from the OS.
    pub mapped_bytes: usize,
    /// Segments currently mapped.
    pub segments: usize,
    /// Mapped segments with no pages in use.
    pub empty_segments: usize,
    /// Live large allocations.
    pub large_allocations: usize,
    /// Pages held by the [`Reap`](crate::Reap): the current bump page plus every
    /// earlier one that still has a live block.
    pub reap_pages: usize,
    /// Bytes taken from the heap's region (see [`LocalHeap::with_region`]),
    /// in 16 KiB granules: segments, large blocks and cached large blocks.
    pub region_bytes: usize,
}

/// The purge clock; unit tests freeze it to run epochs by hand, and move it
/// on with `advance_clock` (per test thread: tests run in parallel).
#[cfg(not(all(test, feature = "std")))]
use os::now_ms;
#[cfg(all(test, feature = "std"))]
std::thread_local!(static TEST_NOW: core::cell::Cell<u64> = const { core::cell::Cell::new(0) });
#[cfg(all(test, feature = "std"))]
fn now_ms() -> u64 {
    let _ = os::now_ms; // used outside tests
    TEST_NOW.with(|c| c.get())
}
#[cfg(all(test, feature = "std"))]
fn advance_clock(ms: u64) {
    TEST_NOW.with(|c| c.set(c.get() + ms));
}

/// Sentinel value stored in [`LargeHeader::owner`] (at [`segment::OWNER_OFFSET`])
/// for 1 MiB-aligned `ShardAlloc` large mappings whose header sits at offset 0.
/// Never equals null or any thread record address.
pub(crate) const LARGE_OWNER_TAG: *mut () = ptr::without_provenance_mut(1);

/// Header of every large mapping. Large mappings form an intrusive list so
/// [`LocalHeap::reset`] and `Drop` can release them.
///
/// For `ShardAlloc` large mappings with `align < SEGMENT_SIZE`, the mapping is
/// `SEGMENT_SIZE`-aligned (1 MiB, either carved from a shared 64 MiB arena or
/// mapped directly from the OS) and this header sits at offset 0 (`base`),
/// with `owner` at the exact byte offset of [`Segment::owner`] set to
/// [`LARGE_OWNER_TAG`] so `free_unsized` and `usable_size` distinguish them
/// without a 4 KiB page-alignment branch or `segmap` lookup.
///
/// For `LocalHeap` large mappings and over-aligned `ShardAlloc` large mappings
/// (`align >= SEGMENT_SIZE`, where `p & (SEGMENT_SIZE - 1) == 0`), this header
/// sits one OS page before the data (`p - PAGE`), with `owner == real_owner`.
#[repr(C)]
pub(crate) struct LargeHeader {
    next: *mut LargeHeader,
    prev: *mut LargeHeader,
    map_size: usize,
    map_align: usize,
    data_off: usize,
    /// Owning thread record (`ShardAlloc`), or null for `LocalHeap`.
    real_owner: *mut (),
    /// Link word while the block travels as a remote-free message.
    remote_next: *mut u8,
    /// At `segment::OWNER_OFFSET` (56): `LARGE_OWNER_TAG` when the header sits
    /// at offset 0 of a `SEGMENT_SIZE`-aligned mapping, otherwise equal to `real_owner`.
    owner: *mut (),
    /// Shared arena index (`NO_ARENA` for direct OS / `Region` mappings).
    arena_idx: u16,
    /// First 1 MiB chunk inside the arena (`0..64`), unused when `arena_idx == NO_ARENA`.
    arena_first: u8,
}

const _: () = assert!(core::mem::size_of::<LargeHeader>() <= PAGE);
const _: () = assert!(core::mem::offset_of!(LargeHeader, owner) == segment::OWNER_OFFSET);

/// Pops a block from `page`'s `free` list, or bumps the virgin tail when `free`
/// is empty. Returns null when the page is full (or is the read-only
/// `EMPTY_PAGE` sentinel, which has `free = null` and `bump == bump_end == null`
/// and is therefore never written).
///
/// # Safety
/// `page` is a live page whose heap is in use by this thread only, or the
/// read-only `EMPTY_PAGE` sentinel.
#[inline(always)]
unsafe fn pop_or_bump(page: *mut Page) -> Option<NonNull<u8>> {
    // SAFETY: caller's contract.
    unsafe {
        let b = (*page).free;
        if !b.is_null() {
            // The free list holds pointers as they were freed, with whatever
            // provenance their last user's references narrowed them to; the
            // block handed out carries the page's (the segment's) instead.
            let b = page.cast::<Block>().with_addr(b.addr());
            (*page).free = (*b).next;
            (*page).used += 1;
            return Some(NonNull::new_unchecked(b.cast::<u8>()));
        }
        let p = (*page).bump;
        if p < (*page).bump_end {
            (*page).bump = p.add((*page).block_size as usize);
            (*page).used += 1;
            return Some(NonNull::new_unchecked(p));
        }
        None
    }
}

/// Like [`pop_or_bump`], also returning whether the block is guaranteed all-zero
/// (true only when bumped from the virgin tail of a page with `bump_zero != 0`).
///
/// # Safety
/// As [`pop_or_bump`].
#[inline(always)]
unsafe fn pop_or_bump_zero_info(page: *mut Page) -> Option<(NonNull<u8>, bool)> {
    // SAFETY: caller's contract.
    unsafe {
        let b = (*page).free;
        if !b.is_null() {
            let b = page.cast::<Block>().with_addr(b.addr());
            (*page).free = (*b).next;
            (*page).used += 1;
            return Some((NonNull::new_unchecked(b.cast::<u8>()), false));
        }
        let p = (*page).bump;
        if p < (*page).bump_end {
            (*page).bump = p.add((*page).block_size as usize);
            (*page).used += 1;
            return Some((NonNull::new_unchecked(p), (*page).bump_zero != 0));
        }
        None
    }
}

/// Starts loading the line at `p` for writing (used when draining `RemoteBatch`
/// messages so cross-L3 misses overlap). Never faults.
#[inline(always)]
fn prefetch(p: *const u8) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    // SAFETY: a prefetch is a hint; it never faults, whatever `p` is.
    unsafe {
        core::arch::asm!("prefetchw [{}]", in(reg) p, options(nostack, preserves_flags, readonly));
    }
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    let _ = p;
}

/// Tag bit of a large block's message: the header address with this bit set
/// (headers are page-aligned; small blocks are at least word-aligned, so the bit
/// is free in both).
pub(crate) const LARGE_MSG: usize = 1;

/// The message for the small block at `p`: the block itself, linked through
/// its first word.
///
/// # Safety
/// `p` is a live small block.
#[inline(always)]
pub(crate) unsafe fn small_msg(p: *mut u8) -> Msg {
    p
}

/// The small block at `p` with its segment's provenance instead of its
/// caller's, for a block handed back to a caller (an in-place resize). A
/// pointer a global allocator receives comes from std's references, narrowed
/// to the value they held (one byte for a `Box<u8>`), and the caller's new use
/// needs the whole block. A block being freed is written through the caller's
/// own pointer instead: during the free, the caller's tag is protected, and a
/// write through any other provenance would invalidate it (undefined behaviour
/// under both Stacked and Tree Borrows).
#[inline(always)]
pub(crate) fn own_small(p: *mut u8) -> *mut u8 {
    segment::segment_of(p).cast::<u8>().with_addr(p.addr())
}

/// Tag bit of a group message: several small blocks of one page, sent as one.
/// Blocks are 16-aligned, so the bit is free.
pub(crate) const GROUP_MSG: usize = 2;

/// Tag bit of an out-of-band remote-free batch slab (`RemoteBatch`).
/// Slabs are 64-byte (OS-page) aligned, so the bit is free.
pub(crate) const BATCH_MSG: usize = 4;

/// Tag bits a message may carry.
const MSG_TAGS: usize = LARGE_MSG | GROUP_MSG | BATCH_MSG;

/// Maximum small-block pointers held by one [`RemoteBatch`] slab (`4096 B` total = 1 OS page).
pub(crate) const REMOTE_BATCH_CAP: usize = 510;

/// Out-of-band pointer array carrying remote-freed small blocks to their owner
/// without writing into any freed block's cache line on the freeing thread.
///
/// `next` sits at offset 0 so [`MsgLink`] links `BATCH_MSG`-tagged slabs
/// uniformly alongside `small_msg` and `group_msg`, and so [`crate::cache`]
/// can chain free slabs through the same word.
#[repr(C, align(64))]
pub(crate) struct RemoteBatch {
    /// Next message in a `Remote` inbox, `BatchCache` slot, or slab pool free list.
    pub(crate) next: Msg,
    /// Number of valid block pointers written to `ptrs[..count]`.
    pub(crate) count: usize,
    /// Freed small-block pointers belonging to the destination heap.
    pub(crate) ptrs: [*mut u8; REMOTE_BATCH_CAP],
}

const _: () = assert!(core::mem::size_of::<RemoteBatch>() == PAGE);
const _: () = assert!(core::mem::offset_of!(RemoteBatch, next) == 0);

/// Tags `b` as a `BATCH_MSG` for transmission through a `Remote` inbox.
///
/// # Safety
/// `b` is a live `RemoteBatch` slab owned by the caller with `1 <= (*b).count <= REMOTE_BATCH_CAP`.
#[inline(always)]
pub(crate) unsafe fn batch_msg(b: *mut RemoteBatch) -> Msg {
    b.cast::<u8>().map_addr(|a| a | BATCH_MSG)
}

/// Whether `m` is an out-of-band [`RemoteBatch`] message.
#[inline(always)]
#[cfg_attr(loom, allow(dead_code))]
pub(crate) fn is_batch_msg(m: Msg) -> bool {
    m.addr() & BATCH_MSG != 0
}

/// Strips the [`BATCH_MSG`] tag bit from `m`.
#[inline(always)]
pub(crate) fn untag_batch_msg(m: Msg) -> *mut RemoteBatch {
    m.map_addr(|a| a & !BATCH_MSG).cast()
}

/// The batching key of a small message: blocks with equal keys lie in one
/// slot, hence one page, and may travel as one group (`group_msg`). `None` for
/// a large message.
///
/// # Safety
/// `m` is an untagged small message or a large message.
#[inline(always)]
pub(crate) unsafe fn group_key(m: Msg) -> Option<usize> {
    (m.addr() & LARGE_MSG == 0).then(|| m.addr() / segment::SLOT_SIZE)
}

/// The message for `count` small blocks of one page chained from `first` to
/// `last` through their first words (`last`'s is free): `last`, carrying the
/// count and the offset back to `first` in its second word, so the owner
/// splices the whole chain into the page touching `last`'s line only.
/// A chain of one is a plain small message.
///
/// # Safety
/// The blocks are live, owned by the caller, and share one `group_key`;
/// `1 <= count`, and `count == 1` exactly when `first == last`.
#[inline]
pub(crate) unsafe fn group_msg(first: *mut u8, last: *mut u8, count: usize) -> Msg {
    if count == 1 {
        return last;
    }
    // Within one 16 KiB slot: the offset fits in 16 signed bits counted in
    // 16-byte units, the count (at most 1024 blocks) in the 16 bits above.
    let units = ((first.addr() as isize - last.addr() as isize) / 16) as i16;
    let meta = (count << 16) | units as u16 as usize;
    // SAFETY: caller's contract: `last` is at least 16 bytes, its second word
    // is free.
    unsafe { *last.cast::<usize>().add(1) = meta };
    last.map_addr(|a| a | GROUP_MSG)
}

/// The message for a large header `h`, tagged and linked through `LargeHeader::remote_next`.
#[inline(always)]
pub(crate) fn large_header_msg(h: *mut LargeHeader) -> Msg {
    h.cast::<u8>().map_addr(|a| a | LARGE_MSG)
}

/// The link word of a message: a small block's first word, a large header's
/// `remote_next`.
pub(crate) struct MsgLink;

impl MsgLink {
    #[inline(always)]
    fn word(m: Msg) -> *mut *mut u8 {
        if m.addr() & LARGE_MSG != 0 {
            let h = m.map_addr(|a| a & !LARGE_MSG).cast::<LargeHeader>();
            // SAFETY: no dereference; a field address inside the header.
            unsafe { &raw mut (*h).remote_next }
        } else {
            m.map_addr(|a| a & !MSG_TAGS).cast()
        }
    }
}

impl Link for MsgLink {
    unsafe fn next(m: Msg) -> Msg {
        // SAFETY: caller's contract: `m` is a live message.
        unsafe { *Self::word(m) }
    }
    unsafe fn set_next(m: Msg, next: Msg) {
        // SAFETY: caller's contract: `m` is a live message owned by the caller.
        unsafe { *Self::word(m) = next }
    }
}

/// The header of a large block sitting one OS page before the data (`p - PAGE`),
/// used for `LocalHeap` large mappings and over-aligned (`align >= SEGMENT_SIZE`)
/// `ShardAlloc` large mappings.
///
/// # Safety
/// `p` is a live large block whose header sits at `p - PAGE`.
#[inline(always)]
pub(crate) unsafe fn large_header_before(p: *mut u8) -> *mut LargeHeader {
    let _ = p;
    ptr::with_exposed_provenance_mut(p.addr() - PAGE)
}

/// The header of a `ShardAlloc` large block at `p`: `p - PAGE` when `p` is
/// `SEGMENT_SIZE`-aligned (over-aligned large), else offset 0 of the 1 MiB
/// aligned mapping (`segment_of(p)`).
///
/// # Safety
/// `p` is a live large block allocated by `ShardAlloc`.
#[inline(always)]
pub(crate) unsafe fn shard_large_header(p: *mut u8) -> *mut LargeHeader {
    if p.addr() & (SEGMENT_SIZE - 1) == 0 {
        // SAFETY: caller's contract.
        unsafe { large_header_before(p) }
    } else {
        segment::segment_of(p).cast::<LargeHeader>()
    }
}

/// Start of the mapping whose header is `h`.
///
/// # Safety
/// `h` is a live large header.
#[inline(always)]
unsafe fn large_base(h: *mut LargeHeader) -> *mut u8 {
    // SAFETY: caller's contract.
    unsafe {
        if (*h).owner == LARGE_OWNER_TAG {
            h.cast::<u8>()
        } else {
            h.cast::<u8>().add(PAGE).sub((*h).data_off)
        }
    }
}

/// Start of the user data block whose header is `h`, carrying `h`'s provenance.
///
/// # Safety
/// `h` is a live large header.
#[inline(always)]
unsafe fn large_data(h: *mut LargeHeader) -> *mut u8 {
    // SAFETY: caller's contract.
    unsafe {
        if (*h).owner == LARGE_OWNER_TAG {
            h.cast::<u8>().add((*h).data_off)
        } else {
            h.cast::<u8>().add(PAGE)
        }
    }
}

/// A block reached a heap that cannot take it: a `LocalHeap` block freed
/// through `ShardAlloc`. Safe code cannot get here, so this is memory
/// corruption or misuse of unsafe code: stop before a heap is damaged.
#[cold]
#[inline(never)]
#[cfg_attr(loom, allow(dead_code))]
pub(crate) fn foreign_free() -> ! {
    #[cfg(feature = "std")]
    {
        eprintln!("shardheap: block freed on a thread that does not own it");
        std::process::abort()
    }
    #[cfg(not(feature = "std"))]
    os::fatal("shardheap: block freed on a thread that does not own it")
}

/// The usable size of the live `ShardAlloc` block at `p`, from metadata alone:
/// segment class/page metadata for small/medium blocks, large header for large
/// blocks. Requires zero `segmap` lookups.
///
/// # Safety
/// `p` is a live block from a nonzero-size allocation of `ShardAlloc`.
#[cfg_attr(loom, allow(dead_code))]
pub(crate) unsafe fn block_size(p: *mut u8) -> usize {
    // SAFETY: caller's contract: the segment header or large header is readable.
    unsafe {
        if p.addr() & (SEGMENT_SIZE - 1) == 0 {
            let h = large_header_before(p);
            return (*h).map_size - (*h).data_off;
        }
        let seg = segment::segment_of(p);
        if segment::segment_owner(seg) == LARGE_OWNER_TAG {
            let h = seg.cast::<LargeHeader>();
            return (*h).map_size - (*h).data_off;
        }
        let slot = (p.addr() - seg.addr()) / SLOT_SIZE;
        let c = (*seg).classes[slot] as usize;
        if c == class::MEDIUM_CLASS as usize {
            (*segment::page_of(seg, p)).block_size as usize
        } else {
            class::size_of(c)
        }
    }
}

/// Distance from the start of a large mapping to the data.
#[inline(always)]
fn large_offset(align: usize) -> usize {
    align.max(PAGE)
}

#[repr(C)]
pub(crate) struct Inner {
    /// Direct O(1) lookup for sizes `0..=DIRECT_MAX` (16-byte steps), always
    /// pointing to either the class's head page or `EMPTY_PAGE`. Placed first
    /// (offset 0) for shortest addressing on the hot path.
    direct: [*mut Page; DIRECT_SLOTS],
    /// Per class: head of the list of pages that are not full, or `EMPTY_PAGE`.
    /// The head's `prev` is the list's last page (itself when alone), so pages
    /// can be added at the back without a tail per class; every other page's
    /// `prev` is the page before it.
    queues: [*mut Page; NUM_CLASSES],
    segments: *mut Segment,
    large: *mut LargeHeader,
    large_cache: [CachedMap; LARGE_CACHE_SLOTS],
    large_cache_bytes: usize,
    tick: u64,
    /// `os::now_ms` when the current purge epoch began; see `end_epoch`.
    epoch_start: u64,
    /// The purge epoch is `EPOCH_MS << epoch_shift` milliseconds.
    epoch_shift: u32,
    /// Whether purged slots were claimed again in the current epoch.
    refaulted: bool,
    /// Epochs in a row without a refault, up to `CLEAN_EPOCHS`.
    clean_epochs: u32,
    /// Bytes live in large mappings and reap allocations; small-block bytes
    /// are derived on demand in [`Inner::compute_stats`] so the hot path does
    /// no read-modify-write to a shared counter.
    pub(crate) non_small_bytes: usize,
    pub(crate) stats: Stats,
    /// Active (allocated, not yet released) pages per small size class, used
    /// for adaptive page span scaling (`1 -> 2 -> 4` slots) and empty-page
    /// retention policy.
    class_pages: [u16; NUM_CLASSES],
    /// The reap's bump page, or null; see `reap.rs`.
    pub(crate) reap_page: *mut Page,
    /// Next free byte in `reap_page`.
    pub(crate) reap_ptr: *mut u8,
    /// End of `reap_page`.
    pub(crate) reap_end: *mut u8,
    huge_pages: HugePages,
    /// Whether the heap has crossed `HUGE_AFTER` under `HugePages::Auto`.
    huge_now: bool,
    /// When true under `HugePages::Auto`, advise `MADV_NOHUGEPAGE` on small
    /// segments below `HUGE_AFTER` so many small thread heaps don't each fault
    /// a 2 MiB huge page on kernels whose THP policy is `always`.
    pub(crate) no_small_huge: bool,
    /// Memory to take segments and large blocks from before the OS.
    region: Option<Region>,
    /// For a thread heap (`ShardAlloc`), this heap's own address, which never
    /// changes; null for an explicit heap. Stamped into every segment and large
    /// header.
    pub(crate) owner: *mut (),
    /// A thread heap's remote-free mail: sends its batches and drains its
    /// inbox, returning whether that freed any block. Called on every heartbeat
    /// that runs housekeeping, and before a size class takes a fresh page, so
    /// blocks freed elsewhere are reused while still warm. `None` for explicit
    /// heaps; only those two rare paths look at it.
    pub(crate) mail: Option<unsafe fn(&mut Inner) -> bool>,
}

/// A shared-nothing heap: one per thread (or executor), no atomics, no locks.
///
/// `LocalHeap` is `!Send` and `!Sync`, and so is every `Vec<T, &LocalHeap>` or
/// `Box<T, &LocalHeap>`. The compiler therefore guarantees that every block is
/// freed on the thread that allocated it.
///
/// ```
/// use shardheap::LocalHeap;
///
/// let heap = LocalHeap::new();
/// let mut v: Vec<u64, &LocalHeap> = Vec::new_in(&heap);
/// v.extend(0..1000);
/// let b = Box::new_in([0u8; 100], &heap);
/// assert_eq!(v.iter().sum::<u64>(), 499_500);
/// drop((v, b));
/// assert_eq!(heap.stats().allocated_bytes, 0);
/// ```
///
/// Neither the heap nor its collections can cross threads:
///
/// ```compile_fail,E0277
/// fn assert_send<T: Send>(_: T) {}
/// let heap = shardheap::LocalHeap::new();
/// assert_send(Vec::<u8, _>::new_in(&heap));
/// ```
///
/// And the heap cannot be dropped while anything still uses it:
///
/// ```compile_fail,E0505
/// let heap = shardheap::LocalHeap::new();
/// let v: Vec<u8, &shardheap::LocalHeap> = Vec::with_capacity_in(10, &heap);
/// drop(heap);
/// drop(v);
/// ```
pub struct LocalHeap {
    inner: UnsafeCell<Inner>,
    _not_send: PhantomData<*mut ()>,
}

impl Default for LocalHeap {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for LocalHeap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LocalHeap")
            .field("stats", &self.stats())
            .finish()
    }
}

impl LocalHeap {
    /// An empty heap. Maps nothing until the first allocation.
    pub const fn new() -> Self {
        LocalHeap {
            inner: UnsafeCell::new(Inner::new(HugePages::Auto)),
            _not_send: PhantomData,
        }
    }

    /// An empty heap with the given huge-page policy. [`new`](Self::new) uses
    /// [`HugePages::Auto`].
    pub const fn with_huge_pages(policy: HugePages) -> Self {
        LocalHeap {
            inner: UnsafeCell::new(Inner::new(policy)),
            _not_send: PhantomData,
        }
    }

    /// A heap that takes all its memory from one region of at least `bytes`
    /// (rounded up to 1 MiB), mapped now and owned by the heap, and from the OS
    /// only once the region is full. `None` if the region cannot be mapped.
    ///
    /// Every block of the heap, and of an [`Arena`](crate::Arena) or
    /// [`Reap`](crate::Reap) on it, then lies in one known range, which is what
    /// io_uring registered buffers (`IORING_REGISTER_BUFFERS`), RDMA memory
    /// regions or a shared-memory window need. Register [`region`](Self::region)
    /// once, then check each buffer with [`in_region`](Self::in_region): inside
    /// means a fixed-buffer operation, outside (the OS fallback) a regular one.
    ///
    /// Region memory is never unmapped, purged or moved with `mremap` while the
    /// heap lives, because registered memory is pinned. Huge pages follow
    /// `huge_pages` (`Auto` asks for them: a registered region is resident
    /// anyway, so they cost nothing).
    ///
    /// ```
    /// use shardheap::{HugePages, LocalHeap};
    ///
    /// let heap = LocalHeap::with_region(8 << 20, HugePages::Auto).unwrap();
    /// let region = heap.region().unwrap();
    /// assert_eq!(region.len(), 8 << 20);
    /// // ... register `region` with io_uring ...
    ///
    /// let mut payload: Vec<u8, &LocalHeap> = Vec::new_in(&heap);
    /// payload.extend_from_slice(b"header");
    /// payload.resize(64 << 10, 0);
    /// assert!(heap.in_region(payload.as_ptr())); // submit with WRITE_FIXED
    /// ```
    pub fn with_region(bytes: usize, huge_pages: HugePages) -> Option<Self> {
        let advice = match huge_pages {
            HugePages::Auto | HugePages::Always => Some(true),
            HugePages::Never => Some(false),
            HugePages::Kernel => None,
        };
        let region = Region::map(bytes, advice)?;
        let mut heap = Self::with_huge_pages(huge_pages);
        heap.inner.get_mut().region = Some(region);
        Some(heap)
    }

    /// The heap's region (see [`with_region`](Self::with_region)), if it has one.
    pub fn region(&self) -> Option<NonNull<[u8]>> {
        // SAFETY: see `stats`.
        unsafe { (*self.inner.get()).region.as_ref().map(Region::range) }
    }

    /// Whether `p` lies in the heap's region. A block allocated from the heap
    /// lies entirely inside or entirely outside it.
    #[inline]
    pub fn in_region(&self, p: *const u8) -> bool {
        // SAFETY: see `stats`.
        unsafe { (*self.inner.get()).region.as_ref() }.is_some_and(|r| r.contains(p))
    }

    /// Current counters.
    pub fn stats(&self) -> Stats {
        // SAFETY: single-threaded (`!Sync`), and no method keeps a reference to
        // `Inner` across a call, so this read does not alias a live `&mut`.
        unsafe { (*self.inner.get()).compute_stats() }
    }

    /// Returns cached memory to the OS now, instead of waiting for the purge
    /// delay: unmaps every empty segment and the large-mapping cache, and purges
    /// the free slots of segments still in use (splitting huge pages if need be).
    /// Region memory stays mapped and resident.
    pub fn trim(&self) {
        // SAFETY: see `inner`.
        unsafe { self.inner().trim() }
    }

    /// Runs the heap's housekeeping now, as the allocation slow path does from
    /// time to time: memory free for a whole purge epoch (250 ms, longer while
    /// purged memory keeps being reused soon after) goes back to the OS, and
    /// counts as a burst of slow-path activity for the other delays.
    ///
    /// Housekeeping otherwise runs only while the heap allocates, so a heap that
    /// goes quiet keeps what it freed. Call this when the thread goes idle, for
    /// example from an event loop's idle hook. Unlike [`trim`](Self::trim), it
    /// leaves recently freed memory resident for reuse.
    pub fn maintain(&self) {
        // SAFETY: see `inner`.
        unsafe { self.inner().maintain() }
    }

    /// Frees everything at once, like an arena reset. Keeps a few segments mapped
    /// for reuse. Taking `&mut self` proves no collection still borrows the heap.
    pub fn reset(&mut self) {
        // SAFETY: `&mut self`: no blocks are reachable any more.
        unsafe { self.inner.get_mut().reset() }
    }

    /// # Safety
    /// The returned reference must not outlive the current method call, and no
    /// other reference to `Inner` may exist. Holds because `LocalHeap` is `!Sync`,
    /// its methods never re-enter one another, and none calls user code.
    #[inline(always)]
    #[allow(clippy::mut_from_ref)]
    pub(crate) unsafe fn inner(&self) -> &mut Inner {
        // SAFETY: see above.
        unsafe { &mut *self.inner.get() }
    }
}

impl Drop for LocalHeap {
    fn drop(&mut self) {
        // SAFETY: `&mut self`: nothing borrows the heap any more, so no block is live.
        unsafe { self.inner.get_mut().release_all() }
    }
}

#[inline(always)]
pub(crate) fn slice(p: *mut u8, len: usize) -> NonNull<[u8]> {
    // SAFETY: callers pass pointers to blocks they just allocated, never null.
    NonNull::slice_from_raw_parts(unsafe { NonNull::new_unchecked(p) }, len)
}

#[inline(always)]
pub(crate) fn dangling(align: usize) -> NonNull<[u8]> {
    // SAFETY: an alignment is never zero.
    let p = unsafe { NonNull::new_unchecked(ptr::without_provenance_mut::<u8>(align)) };
    NonNull::slice_from_raw_parts(p, 0)
}

impl Inner {
    /// An empty heap with the given huge-page policy, owned by no thread record.
    pub(crate) const fn new(huge_pages: HugePages) -> Inner {
        Inner {
            direct: [segment::empty_page(); DIRECT_SLOTS],
            queues: [segment::empty_page(); NUM_CLASSES],
            segments: ptr::null_mut(),
            large: ptr::null_mut(),
            large_cache: [NO_MAP; LARGE_CACHE_SLOTS],
            large_cache_bytes: 0,
            tick: 0,
            epoch_start: 0,
            epoch_shift: 0,
            refaulted: false,
            clean_epochs: 0,
            non_small_bytes: 0,
            stats: Stats {
                allocated_bytes: 0,
                mapped_bytes: 0,
                segments: 0,
                empty_segments: 0,
                large_allocations: 0,
                reap_pages: 0,
                region_bytes: 0,
            },
            class_pages: [0; NUM_CLASSES],
            reap_page: ptr::null_mut(),
            reap_ptr: ptr::null_mut(),
            reap_end: ptr::null_mut(),
            huge_pages,
            huge_now: false,
            no_small_huge: false,
            region: None,
            owner: ptr::null_mut(),
            mail: None,
        }
    }

    /// Computes full [`Stats`], deriving small-block `allocated_bytes` from
    /// live page descriptors so the hot paths touch no shared byte counter.
    pub(crate) fn compute_stats(&self) -> Stats {
        let mut allocated = self.non_small_bytes;
        let mut seg = self.segments;
        while !seg.is_null() {
            // SAFETY: the segment list holds live segments of this heap.
            unsafe {
                let mut mask = (*seg).used_slots & !1;
                let pages = (&raw const (*seg).pages).cast::<Page>();
                while mask != 0 {
                    let slot = mask.trailing_zeros() as usize;
                    let page = pages.add(slot);
                    let span = (*page).span as usize;
                    if (*page).class != crate::reap::REAP_CLASS {
                        allocated += (*page).used_count() as usize * (*page).block_size as usize;
                    }
                    mask &= !segment::span_mask(slot, span);
                }
                seg = (*seg).next;
            }
        }
        Stats {
            allocated_bytes: allocated,
            ..self.stats
        }
    }

    /// Whether the heap holds any live allocation.
    #[cfg_attr(loom, allow(dead_code))]
    pub(crate) fn has_live_blocks(&self) -> bool {
        if self.non_small_bytes != 0 {
            return true;
        }
        let mut seg = self.segments;
        while !seg.is_null() {
            // SAFETY: the segment list holds live segments of this heap.
            unsafe {
                let mut mask = (*seg).used_slots & !1;
                let pages = (&raw const (*seg).pages).cast::<Page>();
                while mask != 0 {
                    let slot = mask.trailing_zeros() as usize;
                    let page = pages.add(slot);
                    let span = (*page).span as usize;
                    if (*page).used_count() != 0 {
                        return true;
                    }
                    mask &= !segment::span_mask(slot, span);
                }
                seg = (*seg).next;
            }
        }
        false
    }

    // ---- allocation --------------------------------------------------------

    #[inline(always)]
    pub(crate) unsafe fn alloc(&mut self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        let size = layout.size();
        if size == 0 {
            return Ok(dangling(layout.align()));
        }
        if size <= class::DIRECT_MAX && layout.align() <= 16 {
            let idx = (size + 15) >> 4;
            // SAFETY: `idx < DIRECT_SLOTS`; entry is a live page or `EMPTY_PAGE`.
            unsafe {
                let page = *self.direct.get_unchecked(idx);
                if let Some(p) = pop_or_bump(page) {
                    return Ok(NonNull::slice_from_raw_parts(
                        p,
                        (*page).block_size as usize,
                    ));
                }
                return self.alloc_small_slow(class::class_of(size));
            }
        }
        match class::class_for(layout) {
            // SAFETY: `c` comes from `class_for`.
            Some(c) => unsafe { self.alloc_small(c) },
            // SAFETY: `layout` is nonzero and fits a medium span.
            None if class::is_medium(layout) => unsafe {
                self.alloc_medium(class::medium_slots(size)).map(|(b, _)| b)
            },
            // SAFETY: `layout` is nonzero and takes the large path.
            None => unsafe { self.alloc_large(layout).map(|(b, _)| b) },
        }
    }

    /// # Safety
    /// `c < NUM_CLASSES`.
    #[inline(always)]
    unsafe fn alloc_small(&mut self, c: usize) -> Result<NonNull<[u8]>, AllocError> {
        // SAFETY: `c < NUM_CLASSES`; entry is a live page or `EMPTY_PAGE`.
        unsafe {
            let page = *self.queues.get_unchecked(c);
            if let Some(p) = pop_or_bump(page) {
                return Ok(NonNull::slice_from_raw_parts(
                    p,
                    (*page).block_size as usize,
                ));
            }
            self.alloc_small_slow(c)
        }
    }

    /// Ultra-minimal direct-table fast path for `size <= DIRECT_MAX` (including
    /// `size == 0`, which maps to `direct[0]` = 16 B class) with alignment <= 16.
    ///
    /// # Safety
    /// `this` is a live heap with no other reference in use, or an empty heap
    /// whose `direct` entries all point to `EMPTY_PAGE`; `size <= DIRECT_MAX`.
    #[inline(always)]
    pub(crate) unsafe fn alloc_fast_small_bytes(
        this: *mut Inner,
        size: usize,
    ) -> Option<NonNull<u8>> {
        debug_assert!(size <= class::DIRECT_MAX);
        let idx = (size + 15) >> 4;
        // SAFETY: `idx < DIRECT_SLOTS`; caller's contract.
        unsafe {
            let page = *(&raw const (*this).direct).cast::<*mut Page>().add(idx);
            pop_or_bump(page)
        }
    }

    /// Fast path for any small size (`size <= MAX_SMALL`, alignment <= 16)
    /// without constructing a `Layout`: `direct` for `<= 1024`, `queues` above.
    ///
    /// # Safety
    /// `this` is a live heap with no other reference in use, or an empty heap
    /// whose `direct`/`queues` entries all point to `EMPTY_PAGE`.
    #[inline(always)]
    pub(crate) unsafe fn alloc_fast_bytes(this: *mut Inner, size: usize) -> Option<NonNull<u8>> {
        // SAFETY: caller's contract.
        unsafe {
            if size <= class::DIRECT_MAX {
                let idx = (size + 15) >> 4;
                let page = *(&raw const (*this).direct).cast::<*mut Page>().add(idx);
                return pop_or_bump(page);
            }
            if size <= class::MAX_SMALL {
                let c = class::class_of(size);
                let page = *(&raw const (*this).queues).cast::<*mut Page>().add(c);
                return pop_or_bump(page);
            }
            None
        }
    }

    /// Fast zeroed allocation for `size <= MAX_SMALL`, alignment <= 16 (used by
    /// C `calloc`): skips zeroing when bumping a virgin zeroed page, and zeroes
    /// only `size` bytes (not the rounded block size) on freelist reuse.
    ///
    /// # Safety
    /// As [`alloc_fast_bytes`].
    #[inline(always)]
    pub(crate) unsafe fn alloc_zeroed_fast_bytes(
        this: *mut Inner,
        size: usize,
    ) -> Option<NonNull<u8>> {
        // SAFETY: caller's contract.
        unsafe {
            let page = if size <= class::DIRECT_MAX {
                let idx = (size + 15) >> 4;
                *(&raw const (*this).direct).cast::<*mut Page>().add(idx)
            } else if size <= class::MAX_SMALL {
                let c = class::class_of(size);
                *(&raw const (*this).queues).cast::<*mut Page>().add(c)
            } else {
                return None;
            };
            let (p, is_zero) = pop_or_bump_zero_info(page)?;
            if !is_zero && size > 0 {
                ptr::write_bytes(p.as_ptr(), 0, size);
            }
            Some(p)
        }
    }

    /// The small-block fast path through a raw pointer, returning `Option<NonNull<u8>>`
    /// for `GlobalAlloc::alloc` / C `malloc`, avoiding even loading `block_size`
    /// when popping from the free list.
    ///
    /// # Safety
    /// `this` is a live heap with no other reference in use, or an empty heap
    /// whose `direct`/`queues` entries all point to `EMPTY_PAGE`; `layout.size() > 0`.
    #[inline(always)]
    pub(crate) unsafe fn alloc_fast_ptr(this: *mut Inner, layout: Layout) -> Option<NonNull<u8>> {
        let size = layout.size();
        // SAFETY: caller's contract.
        unsafe {
            if size <= class::DIRECT_MAX && layout.align() <= 16 {
                let idx = (size + 15) >> 4;
                let page = *(&raw const (*this).direct).cast::<*mut Page>().add(idx);
                return pop_or_bump(page);
            }
            let c = class::class_for(layout)?;
            let page = *(&raw const (*this).queues).cast::<*mut Page>().add(c);
            pop_or_bump(page)
        }
    }

    /// The small-block fast path through a raw pointer, for a heap that may be
    /// the shared, read-only empty heap of `ShardAlloc`: `this` is only read
    /// until a real page yields a block, and the empty heap points everywhere
    /// at `EMPTY_PAGE`. `None` means: take the slow path (on a real heap).
    ///
    /// # Safety
    /// `this` is a live heap with no other reference in use, or an empty heap
    /// whose `direct`/`queues` entries all point to `EMPTY_PAGE`.
    #[inline(always)]
    pub(crate) unsafe fn alloc_fast(this: *mut Inner, layout: Layout) -> Option<NonNull<[u8]>> {
        let size = layout.size();
        if size == 0 {
            return Some(dangling(layout.align()));
        }
        // SAFETY: caller's contract.
        unsafe {
            let page = if size <= class::DIRECT_MAX && layout.align() <= 16 {
                let idx = (size + 15) >> 4;
                *(&raw const (*this).direct).cast::<*mut Page>().add(idx)
            } else {
                let c = class::class_for(layout)?;
                *(&raw const (*this).queues).cast::<*mut Page>().add(c)
            };
            let p = pop_or_bump(page)?;
            Some(NonNull::slice_from_raw_parts(
                p,
                (*page).block_size as usize,
            ))
        }
    }

    /// `alloc` after `alloc_fast` returned `None` on this heap: straight to the
    /// slow path, without repeating the fast-path attempt.
    ///
    /// # Safety
    /// `layout` is nonzero.
    #[inline(always)]
    #[cfg_attr(loom, allow(dead_code))]
    pub(crate) unsafe fn alloc_miss(
        &mut self,
        layout: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        // SAFETY: nonzero layout; `c` comes from `class_for`.
        unsafe {
            match class::class_for(layout) {
                Some(c) => self.alloc_small_slow(c),
                None if class::is_medium(layout) => self
                    .alloc_medium(class::medium_slots(layout.size()))
                    .map(|(b, _)| b),
                None => self.alloc_large(layout).map(|(b, _)| b),
            }
        }
    }

    #[cold]
    #[inline(never)]
    unsafe fn alloc_small_slow(&mut self, c: usize) -> Result<NonNull<[u8]>, AllocError> {
        // SAFETY: caller's contract.
        let (p, bs, _) = unsafe { self.alloc_small_slow_zero_info(c)? };
        Ok(NonNull::slice_from_raw_parts(p, bs))
    }

    #[cold]
    #[inline(never)]
    unsafe fn alloc_small_slow_zero_info(
        &mut self,
        c: usize,
    ) -> Result<(NonNull<u8>, usize, bool), AllocError> {
        self.heartbeat();
        // SAFETY: every page reached through the queue is a live page of this heap.
        unsafe {
            let mut mail_rounds = if self.mail.is_some() {
                MAX_MAIL_ROUNDS
            } else {
                0
            };
            loop {
                let page = self.queues[c];
                if segment::is_empty_page(page) {
                    // Out of pages: drain remote frees until this class gets a
                    // page back (or the inbox empties, up to `MAX_MAIL_ROUNDS`),
                    // before taking a fresh page from the segment/OS.
                    if mail_rounds > 0 {
                        mail_rounds -= 1;
                        if let Some(f) = self.mail
                            && f(self)
                        {
                            continue;
                        }
                    }
                    break;
                }
                if let Some((p, is_zero)) = pop_or_bump_zero_info(page) {
                    return Ok((p, (*page).block_size as usize, is_zero));
                }
                // Full: leave the queue and arm waking hysteresis.
                self.sleep_full(page);
            }
            let page = self.new_page(c)?;
            let (p, is_zero) = pop_or_bump_zero_info(page).expect("a fresh page has free blocks");
            Ok((p, (*page).block_size as usize, is_zero))
        }
    }

    /// Whether any currently mapped segment has `k` contiguous free slots.
    unsafe fn has_free_span(&self, k: usize) -> bool {
        let mut seg = self.segments;
        while !seg.is_null() {
            // SAFETY: live segment of this heap.
            unsafe {
                if segment::find_span((*seg).used_slots, k).is_some() {
                    return true;
                }
                seg = (*seg).next;
            }
        }
        false
    }

    /// Allocates a single-block medium span of `k` contiguous 16 KiB slots
    /// (`9..=32`, i.e. `144 KiB..=512 KiB`) directly from a 1 MiB segment.
    /// Returns the block and whether its bytes are guaranteed all-zero.
    #[cold]
    #[inline(never)]
    unsafe fn alloc_medium(&mut self, k: usize) -> Result<(NonNull<[u8]>, bool), AllocError> {
        self.heartbeat();
        // SAFETY: live segments of this heap.
        unsafe {
            // Drain pending remote frees first so recently-freed warm slots are
            // reused before claiming virgin slots or mapping a fresh segment.
            if let Some(f) = self.mail {
                let _ = f(self);
                if !self.has_free_span(k) {
                    let mut rounds = MAX_MAIL_ROUNDS - 1;
                    while rounds > 0 {
                        rounds -= 1;
                        if f(self) {
                            if self.has_free_span(k) {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                }
            }
            let (page, all_zeroed) = self.claim_span(k)?;
            let seg = segment::segment_of(page.cast());
            let first = segment::page_slot(seg, page);
            for slot in first..first + k {
                (*seg).classes[slot] = class::MEDIUM_CLASS;
            }
            let bs = k * SLOT_SIZE;
            let start = segment::page_start(seg, page);
            (*page).block_size = bs as u32;
            (*page).capacity = 1;
            (*page).class = class::MEDIUM_CLASS;
            (*page).used = 0; // 1 live block, not queued
            Ok((slice(start, bs), all_zeroed))
        }
    }

    unsafe fn new_page(&mut self, c: usize) -> Result<*mut Page, AllocError> {
        // SAFETY: `claim_*` returns a fresh page descriptor of this heap.
        unsafe {
            let base_k = class::span_slots(c);
            let want_k = class::adaptive_span_slots(c, self.class_pages[c]);
            let (page, _) = if want_k > base_k {
                // Try `want_k` in existing segments first; if none fits, step
                // down `(k / 2).max(base_k)` until trying `base_k` so trailing
                // holes (including `base_k == 3` in 8-12 KiB classes) are packed
                // before mapping a fresh segment.
                let mut found = None;
                let mut k = want_k;
                loop {
                    if let Some(got) = self.try_claim_existing_span(k) {
                        found = Some(got);
                        break;
                    }
                    if k == base_k {
                        break;
                    }
                    k = (k / 2).max(base_k);
                }
                match found {
                    Some(got) => got,
                    None => {
                        let seg = self.new_segment()?;
                        let slot = segment::find_span((*seg).used_slots, want_k)
                            .expect("an empty segment fits any page");
                        self.claim_slots(seg, slot, want_k)
                    }
                }
            } else {
                self.claim_span(base_k)?
            };
            let k = (*page).span as usize;
            let seg = segment::segment_of(page.cast());
            let first = segment::page_slot(seg, page);
            for slot in first..first + k {
                (*seg).classes[slot] = c as u8;
            }
            let bs = class::size_of(c);
            let cap = class::capacity_for_span(c, k);
            let start = segment::page_start(seg, page);
            (*page).bump = start;
            (*page).bump_end = start.add(cap * bs);
            (*page).block_size = bs as u32;
            (*page).capacity = cap as u16;
            (*page).class = c as u8;
            (*page).used = -1; // 0 live blocks, queued
            (*page).sleep_wake = 0;
            self.class_pages[c] = self.class_pages[c].saturating_add(1);
            self.push_front(page);
            Ok(page)
        }
    }

    /// Tries to claim `k` contiguous free slots from an already-mapped segment.
    unsafe fn try_claim_existing_span(&mut self, k: usize) -> Option<(*mut Page, bool)> {
        // SAFETY: the segment list holds live segments of this heap.
        unsafe {
            let mut seg = self.segments;
            while !seg.is_null() {
                if let Some(slot) = segment::find_span((*seg).used_slots, k) {
                    return Some(self.claim_slots(seg, slot, k));
                }
                seg = (*seg).next;
            }
            None
        }
    }

    /// Claims `k` contiguous free slots (first fit, mapping a segment if none
    /// fits) and returns `(head_page, all_zeroed)` with `span` and `bump_zero`
    /// set and every other field zero. The page is in no queue.
    pub(crate) unsafe fn claim_span(&mut self, k: usize) -> Result<(*mut Page, bool), AllocError> {
        // SAFETY: the segment list holds live segments of this heap.
        unsafe {
            if let Some(got) = self.try_claim_existing_span(k) {
                return Ok(got);
            }
            let seg = self.new_segment()?;
            let slot =
                segment::find_span((*seg).used_slots, k).expect("an empty segment fits any page");
            Ok(self.claim_slots(seg, slot, k))
        }
    }

    /// Marks `slot..slot + k` of `seg` used, initializes the head/tail
    /// descriptors, and returns `(head_page, all_zeroed)`.
    unsafe fn claim_slots(
        &mut self,
        seg: *mut Segment,
        slot: usize,
        k: usize,
    ) -> (*mut Page, bool) {
        // SAFETY: `seg` is a live segment of this heap and `slot..slot + k` are free.
        unsafe {
            if (*seg).used_slots == 1 {
                self.stats.empty_segments -= 1;
            }
            let mask = segment::span_mask(slot, k);
            let all_zeroed = ((*seg).zeroed_slots & mask) == mask;
            (*seg).used_slots |= mask;
            (*seg).dirty_slots &= !mask;
            (*seg).stale_slots &= !mask;
            (*seg).zeroed_slots &= !mask;
            if (*seg).purged_slots & mask != 0 {
                self.refaulted = true;
                (*seg).purged_slots &= !mask;
            }
            let pages = (&raw mut (*seg).pages).cast::<Page>();
            let page = pages.add(slot);
            ptr::write_bytes(page, 0, 1);
            for i in 0..k {
                (*pages.add(slot + i)).head_back = (i * core::mem::size_of::<Page>()) as u16;
            }
            (*page).span = k as u8;
            (*page).bump_zero = all_zeroed as u8;
            (page, all_zeroed)
        }
    }

    /// Desired THP advice for a direct OS segment of this heap (`LocalHeap`, or
    /// `ShardAlloc` fallback when the shared arena pool is full or under Miri/Loom).
    fn want_segment_advice(&self) -> SegAdvice {
        match self.huge_pages {
            HugePages::Auto if self.huge_now => SegAdvice::Huge,
            HugePages::Auto if self.no_small_huge && self.stats.segments == 0 => SegAdvice::NoHuge,
            HugePages::Auto | HugePages::Kernel => SegAdvice::Default,
            HugePages::Always => SegAdvice::Huge,
            HugePages::Never => SegAdvice::NoHuge,
        }
    }

    /// Arena class for a `ShardAlloc` segment: `NoHuge` for each thread's 1st
    /// segment (keeping tiny multi-thread workloads 4 KiB-lean) and `Huge` for
    /// 2nd+ segments (packing two 1 MiB segments per shared 2 MiB THP).
    #[cfg(not(loom))]
    fn want_arena_kind(&self) -> crate::cache::ArenaKind {
        use crate::cache::ArenaKind;
        match self.huge_pages {
            HugePages::Never => ArenaKind::NoHuge,
            HugePages::Auto if self.no_small_huge && self.stats.segments == 0 => ArenaKind::NoHuge,
            HugePages::Auto | HugePages::Always | HugePages::Kernel => ArenaKind::Huge,
        }
    }

    unsafe fn new_segment(&mut self) -> Result<*mut Segment, AllocError> {
        // SAFETY: valid size and alignment; the mapping is fresh or carved from an arena/region.
        unsafe {
            if !self.huge_now && self.stats.mapped_bytes >= HUGE_AFTER {
                self.switch_to_huge();
            }
            let want = self.want_segment_advice();
            #[cfg(not(loom))]
            let from_arena = if !self.owner.is_null() {
                let kind = self.want_arena_kind();
                crate::cache::alloc_chunks(kind, 1).map(|(p, aidx, first, zeroed)| {
                    let advice = if kind == crate::cache::ArenaKind::NoHuge {
                        SegAdvice::NoHuge
                    } else {
                        SegAdvice::Huge
                    };
                    (p, zeroed, advice, aidx, first)
                })
            } else {
                None
            };
            #[cfg(loom)]
            let from_arena: Option<(NonNull<u8>, bool, SegAdvice, u16, u8)> = None;
            let (base, zeroed, seg_advice, arena_idx, arena_first) = match from_arena {
                Some(got) => got,
                None => {
                    let (base, zeroed) = self.map(SEGMENT_SIZE, SEGMENT_SIZE).ok_or(AllocError)?;
                    let seg_advice = if zeroed {
                        self.apply_segment_advice(base, SEGMENT_SIZE, want)
                    } else {
                        match self.huge_pages {
                            HugePages::Never => SegAdvice::NoHuge,
                            HugePages::Always => SegAdvice::Huge,
                            HugePages::Auto | HugePages::Kernel => SegAdvice::Default,
                        }
                    };
                    (base, zeroed, seg_advice, NO_ARENA, 0)
                }
            };
            if !zeroed {
                // Reused region or shared-arena chunk: `init_segment` needs a zeroed header.
                ptr::write_bytes(base.as_ptr(), 0, core::mem::size_of::<Segment>());
            }
            let seg = segment::init_segment(base);
            (*seg).owner = self.owner;
            (*seg).zeroed_slots = if zeroed { !1u64 } else { 0 };
            (*seg).advice = seg_advice;
            (*seg).arena_idx = arena_idx;
            (*seg).arena_first = arena_first;
            segmap::mark(seg);
            (*seg).next = self.segments;
            if !self.segments.is_null() {
                (*self.segments).prev = seg;
            }
            self.segments = seg;
            self.stats.segments += 1;
            self.stats.empty_segments += 1; // `claim_span` takes it out again
            self.stats.mapped_bytes += SEGMENT_SIZE;
            Ok(seg)
        }
    }

    /// The heap has grown past `HUGE_AFTER`: from now on direct segments ask
    /// for huge pages, and existing non-arena segments are re-advised so
    /// `khugepaged` can collapse them.
    #[cold]
    fn switch_to_huge(&mut self) {
        self.huge_now = true;
        if self.huge_pages != HugePages::Auto {
            return;
        }
        let mut seg = self.segments;
        while !seg.is_null() {
            // SAFETY: the segment list holds live segments of this heap.
            unsafe {
                if (*seg).arena_idx == NO_ARENA
                    && !self.in_region(seg.cast())
                    && (*seg).advice != SegAdvice::Huge
                {
                    (*seg).advice = SegAdvice::Huge;
                    os::advise_huge(NonNull::new_unchecked(seg.cast()), SEGMENT_SIZE, true);
                }
                seg = (*seg).next;
            }
        }
    }

    /// Takes `size` bytes aligned to `align` from the region, or else from the
    /// OS; returns whether the memory is zeroed (fresh OS memory is).
    ///
    /// # Safety
    /// `size` is a nonzero multiple of `PAGE`; `align` a power of two `>= PAGE`.
    unsafe fn map(&mut self, size: usize, align: usize) -> Option<(NonNull<u8>, bool)> {
        if let Some(r) = &mut self.region
            && let Some(p) = r.alloc(size, align)
        {
            self.stats.region_bytes = r.used_bytes;
            return Some((p, false));
        }
        // SAFETY: caller's contract.
        unsafe { os::map_aligned(size, align) }.map(|p| (p, true))
    }

    /// Returns memory from `map` to the region or the OS.
    ///
    /// # Safety
    /// `p`, `size`, `align` are exactly as passed to and returned by `map`, and
    /// nothing uses the memory any more.
    unsafe fn unmap(&mut self, p: NonNull<u8>, size: usize, align: usize) {
        if let Some(r) = &mut self.region
            && r.contains(p.as_ptr())
        {
            r.free(p, size);
            self.stats.region_bytes = r.used_bytes;
            return;
        }
        // SAFETY: caller's contract.
        unsafe { os::unmap(p, size, align) }
    }

    fn in_region(&self, p: *const u8) -> bool {
        self.region.as_ref().is_some_and(|r| r.contains(p))
    }

    /// Applies `advice` to a fresh segment mapping and returns the resulting state.
    ///
    /// # Safety
    /// The range is a mapping of this heap.
    unsafe fn apply_segment_advice(
        &self,
        p: NonNull<u8>,
        size: usize,
        advice: SegAdvice,
    ) -> SegAdvice {
        match advice {
            SegAdvice::NoHuge => {
                // SAFETY: caller's contract.
                unsafe { os::advise_huge(p, size, false) };
            }
            SegAdvice::Huge => {
                // SAFETY: caller's contract.
                unsafe { os::advise_huge(p, size, true) };
            }
            SegAdvice::Default => {}
        }
        advice
    }

    /// Applies the huge-page policy to a fresh large mapping (`> MAX_MEDIUM` or
    /// over-aligned): never emits `MADV_NOHUGEPAGE` under `HugePages::Auto`.
    ///
    /// # Safety
    /// The range is a mapping of this heap.
    unsafe fn advise_large(&self, p: NonNull<u8>, size: usize) {
        let huge = match self.huge_pages {
            HugePages::Auto if size >= HUGE_LARGE_MIN => true,
            HugePages::Always => true,
            HugePages::Never => false,
            HugePages::Auto | HugePages::Kernel => return,
        };
        // SAFETY: caller's contract.
        unsafe { os::advise_huge(p, size, huge) };
    }

    /// `alloc` with the entire returned slice zeroed (for `Allocator::allocate_zeroed`);
    /// skips clearing virgin zeroed bump/medium/large memory.
    pub(crate) unsafe fn alloc_zeroed(
        &mut self,
        layout: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        // SAFETY: caller's contract.
        unsafe { self.alloc_zeroed_impl(layout, true) }
    }

    /// `alloc` with at least `layout.size()` bytes zeroed (for `GlobalAlloc::alloc_zeroed`
    /// and C `calloc`); skips clearing virgin zeroed memory and avoids zeroing
    /// unused size-class slack bytes on reused blocks.
    #[cfg_attr(loom, allow(dead_code))]
    pub(crate) unsafe fn alloc_zeroed_exact(
        &mut self,
        layout: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        // SAFETY: caller's contract.
        unsafe { self.alloc_zeroed_impl(layout, false) }
    }

    unsafe fn alloc_zeroed_impl(
        &mut self,
        layout: Layout,
        zero_full_block: bool,
    ) -> Result<NonNull<[u8]>, AllocError> {
        let size = layout.size();
        if size == 0 {
            return Ok(dangling(layout.align()));
        }
        // SAFETY: `layout` is nonzero and takes the path matching its size/align.
        unsafe {
            match class::class_for(layout) {
                Some(c) => {
                    let page = *self.queues.get_unchecked(c);
                    let (p, bs, is_zero) = match pop_or_bump_zero_info(page) {
                        Some((p, z)) => (p, (*page).block_size as usize, z),
                        None => self.alloc_small_slow_zero_info(c)?,
                    };
                    if !is_zero {
                        ptr::write_bytes(p.as_ptr(), 0, if zero_full_block { bs } else { size });
                    }
                    Ok(NonNull::slice_from_raw_parts(p, bs))
                }
                None if class::is_medium(layout) => {
                    let (b, fresh) = self.alloc_medium(class::medium_slots(size))?;
                    if !fresh {
                        let len = if zero_full_block { b.len() } else { size };
                        ptr::write_bytes(b.as_ptr().cast::<u8>(), 0, len);
                    }
                    Ok(b)
                }
                None => {
                    let (b, fresh) = self.alloc_large(layout)?;
                    if !fresh {
                        let len = if zero_full_block { b.len() } else { size };
                        ptr::write_bytes(b.as_ptr().cast::<u8>(), 0, len);
                    }
                    Ok(b)
                }
            }
        }
    }

    // ---- deallocation ------------------------------------------------------

    /// Frees the live `ShardAlloc` block at `p` without its size: like
    /// `dealloc_owned`, with the block's owner, size and kind from its metadata.
    /// `foreign` receives the owner, the message and the block's size.
    ///
    /// Never branches on 4 KiB page alignment (which misfired on 4–16 KiB small
    /// blocks and polluted branch history): only `SEGMENT_SIZE`-aligned blocks
    /// (over-aligned large `align >= 1 MiB`, ~0% taken) take the over-aligned
    /// branch. Every small, medium, and normal 1 MiB-aligned large block has a
    /// live header at `segment_of(p)` with `owner` at `OWNER_OFFSET`.
    ///
    /// # Safety
    /// As `dealloc_owned`; `p` came from a nonzero-size allocation of `ShardAlloc`.
    #[inline(always)]
    #[cfg_attr(loom, allow(dead_code))]
    pub(crate) unsafe fn dealloc_unsized(
        this: *mut Inner,
        p: *mut u8,
        foreign: extern "C" fn(*mut (), Msg, usize),
    ) {
        // SAFETY: caller's contract; `this` is dereferenced only once it matches
        // the segment's owner stamp. Cold `extern "C"` helpers are tail-callable
        // without unwind landing pads so `free` stays a leaf function with zero spills.
        unsafe {
            if p.addr() & (SEGMENT_SIZE - 1) == 0 {
                return Self::dealloc_unsized_overaligned(this, p, foreign);
            }
            let seg = segment::segment_of(p);
            let owner = segment::segment_owner(seg);
            if owner != this.cast() {
                return Self::dealloc_unsized_nonlocal(this, seg, p, owner, foreign);
            }
            (*this).free_block(segment::page_of(seg, p), p);
        }
    }

    /// `dealloc_unsized` when `owner != this`: either a `SEGMENT_SIZE`-aligned
    /// large block (`owner == LARGE_OWNER_TAG`, local or remote) or a remote
    /// small / medium block.
    #[cold]
    #[inline(never)]
    #[cfg_attr(loom, allow(dead_code))]
    unsafe extern "C" fn dealloc_unsized_nonlocal(
        this: *mut Inner,
        seg: *mut Segment,
        p: *mut u8,
        owner: *mut (),
        foreign: extern "C" fn(*mut (), Msg, usize),
    ) {
        // SAFETY: caller's contract.
        unsafe {
            if owner == LARGE_OWNER_TAG {
                let h = seg.cast::<LargeHeader>();
                let real_owner = (*h).real_owner;
                if real_owner != this.cast() {
                    let size = (*h).map_size - (*h).data_off;
                    return foreign(real_owner, large_header_msg(h), size);
                }
                return (*this).free_large_header(h);
            }
            let slot = (p.addr() - seg.addr()) / SLOT_SIZE;
            let c = (*seg).classes[slot] as usize;
            let bytes = if c == class::MEDIUM_CLASS as usize {
                (*segment::page_of(seg, p)).block_size as usize
            } else {
                class::size_of(c)
            };
            foreign(owner, small_msg(p), bytes);
        }
    }

    /// `dealloc_unsized` for an over-aligned (`align >= SEGMENT_SIZE`) large
    /// block, whose header sits at `p - PAGE`.
    #[cold]
    #[inline(never)]
    #[cfg_attr(loom, allow(dead_code))]
    unsafe extern "C" fn dealloc_unsized_overaligned(
        this: *mut Inner,
        p: *mut u8,
        foreign: extern "C" fn(*mut (), Msg, usize),
    ) {
        // SAFETY: caller's contract.
        unsafe {
            let h = large_header_before(p);
            let owner = (*h).real_owner;
            if owner != this.cast() {
                let size = (*h).map_size - (*h).data_off;
                return foreign(owner, large_header_msg(h), size);
            }
            (*this).free_large_header(h);
        }
    }

    /// `dealloc` for a heap reached without proof of ownership (`ShardAlloc`).
    /// A thread heap's owner stamp is its own address, so the check compares the
    /// block's stamp with `this` before touching `this`. A block of another heap
    /// (or any block, if `this` is an empty heap that owns nothing) goes to
    /// `foreign(owner, message)` instead, as a remote-free message.
    ///
    /// # Safety
    /// As `dealloc`, except that the block may belong to another heap; `this` is
    /// a live heap whose `owner` is its own address, or a heap that owns nothing.
    #[inline(always)]
    pub(crate) unsafe fn dealloc_owned(
        this: *mut Inner,
        p: *mut u8,
        layout: Layout,
        foreign: extern "C" fn(*mut (), Msg, usize),
    ) {
        let size = layout.size();
        if size == 0 {
            return;
        }
        let align = layout.align();
        // SAFETY: caller's contract: `p` is a live block allocated with `layout`
        // by some heap, so its page or large header is readable; `this` is
        // dereferenced only once it matches the block's owner stamp.
        unsafe {
            if size <= class::MAX_MEDIUM && align <= SLOT_SIZE {
                let seg = segment::segment_of(p);
                let owner = (*seg).owner;
                if owner != this.cast() {
                    return foreign(owner, small_msg(p), size);
                }
                let page = segment::page_of(seg, p);
                #[cfg(debug_assertions)]
                {
                    debug_assert_eq!((*seg).magic, MAGIC, "pointer not from a LocalHeap");
                    let want = class::class_for(layout).unwrap_or(class::MEDIUM_CLASS as usize);
                    debug_assert_eq!(
                        (*page).class as usize,
                        want,
                        "deallocated with a different layout"
                    );
                }
                (*this).free_block(page, p);
                return;
            }
            let h = shard_large_header(p);
            let owner = (*h).real_owner;
            if owner != this.cast() {
                let bytes = (*h).map_size - (*h).data_off;
                return foreign(owner, large_header_msg(h), bytes);
            }
            (*this).free_large_header(h);
        }
    }

    /// The owner stamp of the live `ShardAlloc` block at `p`, allocated with
    /// `layout`, and its remote-free message.
    ///
    /// # Safety
    /// `p` is a live block of a `ShardAlloc` heap, allocated with nonzero `layout`.
    pub(crate) unsafe fn owner_of(p: *mut u8, layout: Layout) -> (*mut (), Msg) {
        // SAFETY: caller's contract.
        unsafe {
            if layout.size() <= class::MAX_MEDIUM && layout.align() <= SLOT_SIZE {
                ((*segment::segment_of(p)).owner, small_msg(p))
            } else {
                let h = shard_large_header(p);
                ((*h).real_owner, large_header_msg(h))
            }
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn dealloc(&mut self, p: *mut u8, layout: Layout) {
        let size = layout.size();
        if size == 0 {
            return;
        }
        let align = layout.align();
        // SAFETY: caller's contract: `p` was allocated here with a fitting layout.
        unsafe {
            if size <= class::MAX_MEDIUM && align <= SLOT_SIZE {
                let seg = segment::segment_of(p);
                let page = segment::page_of(seg, p);
                #[cfg(debug_assertions)]
                {
                    debug_assert_eq!((*seg).magic, MAGIC, "pointer not from a LocalHeap");
                    let want = class::class_for(layout).unwrap_or(class::MEDIUM_CLASS as usize);
                    debug_assert_eq!(
                        (*page).class as usize,
                        want,
                        "deallocated with a different layout"
                    );
                }
                self.free_block(page, p);
                return;
            }
            self.free_large(p);
        }
    }

    /// Frees `p` into its page (or medium span) once the page descriptor is known.
    ///
    /// # Safety
    /// `p` is a live small or medium block of this heap, in `page`.
    #[inline(always)]
    unsafe fn free_block(&mut self, page: *mut Page, p: *mut u8) {
        // SAFETY: caller's contract.
        unsafe {
            // The caller's pointer, not the page's: see `own_small`.
            let b = p.cast::<Block>();
            (*b).next = (*page).free;
            (*page).free = b;
            debug_assert!((*page).used_count() > 0, "double free");
            // `used` stores `live_count - 1` when queued (or `w - 1` when sleeping
            // full), so `used.wrapping_sub(1) < 0` fires iff the page became empty
            // or crossed its waking threshold, compiling to 2-insn `decl [mem]; js slow`.
            let used = (*page).used.wrapping_sub(1);
            (*page).used = used;
            if used < 0 {
                self.free_small_slow(page);
            }
        }
    }

    /// Frees one message sent by another thread, as a local free: the page and
    /// class of a small block come from its segment, the size and alignment of
    /// a large one from its header.
    ///
    /// # Safety
    /// `m` is a message (`small_msg`/`large_msg`) for a live block of this heap,
    /// no longer used by anyone.
    pub(crate) unsafe fn free_msg(&mut self, m: Msg) {
        // SAFETY: caller's contract.
        unsafe {
            if m.addr() & LARGE_MSG != 0 {
                self.free_large_header(m.map_addr(|a| a & !LARGE_MSG).cast());
            } else if m.addr() & GROUP_MSG != 0 {
                self.free_group(m.map_addr(|a| a & !GROUP_MSG));
            } else if m.addr() & BATCH_MSG != 0 {
                self.free_remote_batch(untag_batch_msg(m));
            } else {
                let page = segment::page_of(segment::segment_of(m), m);
                self.free_block(page, m);
            }
        }
    }

    /// Frees every small block listed in an out-of-band [`RemoteBatch`] using
    /// same-page coalescing and 8-ahead `prefetchw`, so consecutive pointers
    /// from one page perform only one `Page::free` splice and one `Page::used`
    /// update per page run.
    ///
    /// Does not recycle `batch` itself: callers in [`crate::shard`] return the
    /// slab to the draining thread's local batch cache / `BATCH_POOL`.
    ///
    /// # Safety
    /// `batch` is a live [`RemoteBatch`] owned exclusively by this thread,
    /// with `1 <= (*batch).count <= REMOTE_BATCH_CAP`, whose `ptrs[..count]`
    /// are live small blocks of this heap.
    pub(crate) unsafe fn free_remote_batch(&mut self, batch: *mut RemoteBatch) {
        // SAFETY: caller's contract.
        unsafe {
            let count = (*batch).count;
            debug_assert!(count > 0 && count <= REMOTE_BATCH_CAP);
            let ptrs = (*batch).ptrs.as_ptr();
            const PREFETCH_DIST: usize = 8;
            let pre = count.min(PREFETCH_DIST + 1);
            for i in 0..pre {
                prefetch(*ptrs.add(i));
            }
            let p0 = *ptrs;
            let mut cur_page = segment::page_of(segment::segment_of(p0), p0);
            let mut cur_first = p0.cast::<Block>();
            let mut cur_head = cur_first;
            let mut cur_count: i32 = 1;
            for i in 1..count {
                if i + PREFETCH_DIST < count {
                    prefetch(*ptrs.add(i + PREFETCH_DIST));
                }
                let p = *ptrs.add(i);
                let page = segment::page_of(segment::segment_of(p), p);
                if page == cur_page {
                    let b = p.cast::<Block>();
                    (*b).next = cur_head;
                    cur_head = b;
                    cur_count += 1;
                } else {
                    (*cur_first).next = (*cur_page).free;
                    (*cur_page).free = cur_head;
                    debug_assert!(
                        (*cur_page).used_count() as i32 >= cur_count,
                        "double free in remote batch"
                    );
                    let used = (*cur_page).used.wrapping_sub(cur_count);
                    (*cur_page).used = used;
                    if used < 0 {
                        self.free_small_slow(cur_page);
                    }
                    cur_page = page;
                    cur_first = p.cast::<Block>();
                    cur_head = cur_first;
                    cur_count = 1;
                }
            }
            (*cur_first).next = (*cur_page).free;
            (*cur_page).free = cur_head;
            debug_assert!(
                (*cur_page).used_count() as i32 >= cur_count,
                "double free in remote batch"
            );
            let used = (*cur_page).used.wrapping_sub(cur_count);
            (*cur_page).used = used;
            if used < 0 {
                self.free_small_slow(cur_page);
            }
        }
    }

    /// Frees a group message's chain (`group_msg`) in one splice: `last`'s
    /// first word takes the page's free list, the chain's first block becomes
    /// its head.
    ///
    /// # Safety
    /// As `free_msg`; `last` is an untagged group message.
    unsafe fn free_group(&mut self, last: *mut u8) {
        // SAFETY: caller's contract: `last` heads a well-formed chain of
        // `count` blocks of one page of this heap.
        unsafe {
            let meta = *last.cast::<usize>().add(1);
            let count = meta >> 16;
            let first = last.wrapping_offset(meta as u16 as i16 as isize * 16);
            let page = segment::page_of(segment::segment_of(last), last);
            (*last.cast::<Block>()).next = (*page).free;
            (*page).free = first.cast();
            debug_assert!(
                (*page).used_count() as usize >= count,
                "double free in group"
            );
            let used = (*page).used.wrapping_sub(count as i32);
            (*page).used = used;
            if used < 0 {
                self.free_small_slow(page);
            }
        }
    }

    /// Frees up to `limit` messages along the list at `m` (linked through
    /// `MsgLink`) and returns the rest, null when it is all freed.
    ///
    /// # Safety
    /// Every message of the list is as for `free_msg`.
    #[cfg(all(test, feature = "std"))]
    pub(crate) unsafe fn free_msgs(&mut self, mut m: Msg, limit: usize) -> Msg {
        let mut n = 0;
        while !m.is_null() && n < limit {
            // SAFETY: caller's contract; the link is read before the free
            // overwrites it.
            unsafe {
                let next = MsgLink::next(m);
                self.free_msg(m);
                m = next;
            }
            n += 1;
        }
        m
    }

    /// Whether an emptied page of small class `c` should stay queued briefly
    /// (`RETIRE_DELAY`) rather than returning its slots immediately.
    #[inline(always)]
    fn should_keep_empty(&self, c: usize) -> bool {
        if c <= class::DIRECT_MAX_CLASS {
            // Keep up to 2 empty pages for hot <=1 KiB classes to eliminate
            // page-boundary churn (e.g. `glibc-simple`).
            self.class_pages[c] <= 2
        } else if c <= class::MAX_BASE_SINGLE_SLOT_CLASS {
            // 1 KiB..=4 KiB: keep 1 empty page.
            self.class_pages[c] <= 1
        } else {
            // Release empty >4 KiB multi-slot pages immediately while the heap
            // fits in a single segment so rare large-small allocations don't
            // pin slots and spill lean threads (e.g. `glibc-thread`) into a 2nd
            // Huge segment; once multi-segment (e.g. `rptestN`), keep 1 warm
            // empty page to preserve L2 locality.
            self.stats.segments > 1 && self.class_pages[c] <= 1
        }
    }

    #[cold]
    #[inline(never)]
    unsafe extern "C" fn free_small_slow(&mut self, page: *mut Page) {
        // SAFETY: `page` is a live page or medium span of this heap.
        unsafe {
            if (*page).class == class::MEDIUM_CLASS {
                self.release_page(page);
                return;
            }
            let w = (*page).sleep_wake;
            if w != 0 {
                (*page).sleep_wake = 0;
                let live = (*page).capacity as i32 - w as i32 + (*page).used + 1;
                debug_assert!(live >= 0, "double free in sleeping page");
                (*page).used = live - 1;
                if live == 0 {
                    let c = (*page).class as usize;
                    if self.should_keep_empty(c) {
                        self.push_front(page);
                        (*page).idle_since = self.tick;
                    } else {
                        self.release_page(page);
                    }
                } else {
                    // Woke with >= w free blocks: link at the back of the queue
                    // so the active head keeps serving first.
                    self.push_back(page);
                }
                return;
            }
            debug_assert_eq!((*page).used, -1);
            self.retire(page);
        }
    }

    /// Returns an empty page's slots to its segment, or keeps it for
    /// `RETIRE_DELAY` when [`Self::should_keep_empty`] allows it.
    unsafe fn retire(&mut self, page: *mut Page) {
        // SAFETY: `page` is a live, empty, queued page of this heap.
        unsafe {
            let c = (*page).class as usize;
            if self.should_keep_empty(c) {
                (*page).idle_since = self.tick;
                return;
            }
            self.release_page(page);
        }
    }

    /// Unlinks an empty page (if queued) and returns its slots to the segment.
    pub(crate) unsafe fn release_page(&mut self, page: *mut Page) {
        // SAFETY: `page` is a live, empty page of this heap.
        unsafe {
            debug_assert_eq!((*page).used_count(), 0);
            let c = (*page).class as usize;
            if c < NUM_CLASSES {
                if (*page).in_queue() {
                    self.unlink(page);
                }
                self.class_pages[c] = self.class_pages[c].saturating_sub(1);
            }
            let seg = segment::segment_of(page.cast());
            let slot = segment::page_slot(seg, page);
            let k = (*page).span as usize;
            ptr::write_bytes(page, 0, 1);
            let mask = segment::span_mask(slot, k);
            (*seg).used_slots &= !mask;
            if !self.in_region(seg.cast()) {
                // Region memory is pinned and never purged.
                (*seg).dirty_slots |= mask;
            }
            if (*seg).used_slots == 1 {
                self.segment_became_empty(seg);
            }
        }
    }

    unsafe fn segment_became_empty(&mut self, seg: *mut Segment) {
        // SAFETY: `seg` is a live, empty segment of this heap.
        unsafe {
            self.stats.empty_segments += 1;
            if self.stats.empty_segments > MAX_CACHED_SEGMENTS {
                self.release_segment(seg);
            }
        }
    }

    /// Releases empty segments beyond `keep`, returning them to the global
    /// cache (for thread heaps) or unmapping them. Call outside `POOL.lock()`.
    #[cfg_attr(loom, allow(dead_code))]
    pub(crate) unsafe fn release_empty_segments(&mut self, keep: usize) {
        // SAFETY: walks live segments of this heap.
        unsafe {
            let mut seg = self.segments;
            while !seg.is_null() && self.stats.empty_segments > keep {
                let next = (*seg).next;
                if (*seg).used_slots == 1 {
                    self.release_segment(seg);
                }
                seg = next;
            }
        }
    }

    /// Unlinks and unmarks one empty segment without calling `cache.rs` or any
    /// OS syscall, returning `(base, arena_idx, arena_first)` for the caller to
    /// release after dropping `POOL.lock()`.
    #[cfg_attr(loom, allow(dead_code))]
    pub(crate) unsafe fn detach_one_empty_segment(&mut self) -> Option<(NonNull<u8>, u16, u8)> {
        // SAFETY: walks live segments of this heap.
        unsafe {
            let mut seg = self.segments;
            while !seg.is_null() {
                if (*seg).used_slots == 1 {
                    let (prev, next) = ((*seg).prev, (*seg).next);
                    if prev.is_null() {
                        self.segments = next;
                    } else {
                        (*prev).next = next;
                    }
                    if !next.is_null() {
                        (*next).prev = prev;
                    }
                    self.stats.empty_segments -= 1;
                    self.stats.segments -= 1;
                    self.stats.mapped_bytes -= SEGMENT_SIZE;
                    let (arena_idx, arena_first) = ((*seg).arena_idx, (*seg).arena_first);
                    segmap::unmark(seg);
                    return Some((NonNull::new_unchecked(seg.cast()), arena_idx, arena_first));
                }
                seg = (*seg).next;
            }
            None
        }
    }

    unsafe fn release_segment(&mut self, seg: *mut Segment) {
        // SAFETY: `seg` is a live, empty segment of this heap; nothing points into it.
        unsafe {
            let (prev, next) = ((*seg).prev, (*seg).next);
            if prev.is_null() {
                self.segments = next;
            } else {
                (*prev).next = next;
            }
            if !next.is_null() {
                (*next).prev = prev;
            }
            if (*seg).used_slots == 1 {
                self.stats.empty_segments -= 1;
            }
            let (arena_idx, arena_first) = ((*seg).arena_idx, (*seg).arena_first);
            segmap::unmark(seg);
            #[cfg(not(loom))]
            if arena_idx != NO_ARENA {
                crate::cache::free_chunks(arena_idx, arena_first, 1);
            } else {
                self.unmap(
                    NonNull::new_unchecked(seg.cast()),
                    SEGMENT_SIZE,
                    SEGMENT_SIZE,
                );
            }
            #[cfg(loom)]
            {
                let _ = (arena_idx, arena_first);
                self.unmap(
                    NonNull::new_unchecked(seg.cast()),
                    SEGMENT_SIZE,
                    SEGMENT_SIZE,
                );
            }
            self.stats.segments -= 1;
            self.stats.mapped_bytes -= SEGMENT_SIZE;
        }
    }

    // ---- page queues -------------------------------------------------------

    /// Sets class `c`'s queue head and mirrors it into `direct` if covered.
    #[inline]
    fn set_queue_head(&mut self, c: usize, head: *mut Page) {
        self.queues[c] = head;
        if c <= class::DIRECT_MAX_CLASS {
            let (lo, hi) = class::direct_range(c);
            self.direct[lo..=hi].fill(head);
        }
    }

    /// Links `page` at the end of its class queue.
    unsafe fn push_back(&mut self, page: *mut Page) {
        // SAFETY: `page` is a live page not currently in a queue.
        unsafe {
            debug_assert!(!(*page).in_queue());
            debug_assert_eq!((*page).sleep_wake, 0);
            let head = self.queues[(*page).class as usize];
            if segment::is_empty_page(head) {
                return self.push_front(page);
            }
            let tail = (*head).prev;
            (*tail).next = page;
            (*page).prev = tail;
            (*page).next = ptr::null_mut();
            (*head).prev = page;
        }
    }

    unsafe fn push_front(&mut self, page: *mut Page) {
        // SAFETY: `page` is a live page not currently in a queue.
        unsafe {
            debug_assert!(!(*page).in_queue());
            debug_assert_eq!((*page).sleep_wake, 0);
            let c = (*page).class as usize;
            let head = self.queues[c];
            if segment::is_empty_page(head) {
                (*page).next = ptr::null_mut();
                (*page).prev = page; // alone: its own tail
            } else {
                (*page).next = head;
                (*page).prev = (*head).prev; // the tail
                (*head).prev = page;
            }
            self.set_queue_head(c, page);
        }
    }

    unsafe fn unlink(&mut self, page: *mut Page) {
        // SAFETY: `page` is a live page currently in its class queue.
        unsafe {
            debug_assert!((*page).in_queue());
            let c = (*page).class as usize;
            let head = self.queues[c];
            let (prev, next) = ((*page).prev, (*page).next);
            if page == head {
                if next.is_null() {
                    self.set_queue_head(c, segment::empty_page());
                } else {
                    (*next).prev = prev; // the tail
                    self.set_queue_head(c, next);
                }
            } else {
                (*prev).next = next;
                if next.is_null() {
                    (*head).prev = prev; // the new tail
                } else {
                    (*next).prev = prev;
                }
            }
            (*page).prev = ptr::null_mut();
            (*page).next = ptr::null_mut();
        }
    }

    /// Unlinks a full small page from its class queue and arms waking
    /// hysteresis (`sleep_wake = (capacity / 4).clamp(1, 32)`).
    unsafe fn sleep_full(&mut self, page: *mut Page) {
        // SAFETY: `page` is a live, full, queued small page of this heap.
        unsafe {
            debug_assert_eq!((*page).sleep_wake, 0);
            debug_assert_eq!((*page).used_count(), (*page).capacity as u32);
            self.unlink(page);
            let w = ((*page).capacity as usize / 4).clamp(1, 32) as u8;
            (*page).sleep_wake = w;
            (*page).used = (w as i32) - 1;
        }
    }

    // ---- housekeeping ------------------------------------------------------

    pub(crate) fn heartbeat(&mut self) {
        self.tick += 1;
        if self.tick.is_multiple_of(HEARTBEAT) {
            // SAFETY: walks only this heap's live segments; `mail` is set only
            // by `ShardAlloc` for its own thread heaps.
            unsafe {
                self.purge_idle();
                if let Some(f) = self.mail {
                    f(self);
                }
            }
        }
    }

    pub(crate) unsafe fn maintain(&mut self) {
        self.tick += HEARTBEAT;
        // SAFETY: as `heartbeat`.
        unsafe { self.purge_idle() }
    }

    /// Releases long-idle kept pages and cached large mappings, and ends the
    /// purge epoch if it is over.
    unsafe fn purge_idle(&mut self) {
        // SAFETY: queues and the segment list hold live pages/segments of this heap.
        unsafe {
            self.release_kept_pages(RETIRE_DELAY);
            if self.large_cache_bytes != 0 {
                self.evict_large_cache(LARGE_CACHE_IDLE_MS);
            }
            #[cfg(not(loom))]
            if !self.owner.is_null() {
                crate::cache::maybe_sweep();
            }
            let now = now_ms();
            if now.wrapping_sub(self.epoch_start) >= EPOCH_MS << self.epoch_shift {
                self.epoch_start = now;
                self.end_epoch();
            }
        }
    }

    /// Ends a purge epoch: adapts its length, then purges the free slots that
    /// were idle for all of it (in empty segments too: their mapping stays) and
    /// marks those freed during it stale.
    unsafe fn end_epoch(&mut self) {
        if self.refaulted {
            self.epoch_shift = (self.epoch_shift + 1).min(MAX_EPOCH_SHIFT);
            self.clean_epochs = 0;
        } else {
            self.clean_epochs += 1;
            if self.clean_epochs == CLEAN_EPOCHS {
                self.epoch_shift = self.epoch_shift.saturating_sub(1);
                self.clean_epochs = 0;
            }
        }
        self.refaulted = false;
        // SAFETY: the segment list holds live segments of this heap; dirty and
        // stale slots are free and outside the region.
        unsafe {
            let mut seg = self.segments;
            while !seg.is_null() {
                let purged = self.purge_free(seg, (*seg).stale_slots, false);
                (*seg).purged_slots |= purged;
                (*seg).stale_slots = ((*seg).stale_slots & !purged) | (*seg).dirty_slots;
                (*seg).dirty_slots = 0;
                seg = (*seg).next;
            }
        }
    }

    /// Returns free slots among `candidates` of a segment to the OS and returns
    /// the mask handled. With huge pages, a partial purge of a 1 MiB segment in
    /// use would split a 2 MiB huge page, so unless `split` allows that (explicit
    /// `trim`) or the segment is `NoHuge`, only an empty direct segment is purged.
    /// `zeroed_slots` is set ONLY for runs where `os::purge` actually succeeded
    /// (preventing stale non-zero data under `mlock()`/seccomp).
    ///
    /// # Safety
    /// `seg` is a live segment of this heap; `candidates` are free slots of it,
    /// outside the region.
    unsafe fn purge_free(&mut self, seg: *mut Segment, candidates: u64, split: bool) -> u64 {
        // SAFETY: caller's contract; free slots hold nothing.
        unsafe {
            let purge = if split
                || (*seg).advice == SegAdvice::NoHuge
                || ((*seg).used_slots == 1 && (*seg).arena_idx == NO_ARENA)
            {
                candidates
            } else {
                0
            };
            let mut actually_zeroed = 0u64;
            segment::for_each_run(purge, |first, n| {
                let p = NonNull::new_unchecked(seg.cast::<u8>().add(first * SLOT_SIZE));
                if os::purge(p, n * SLOT_SIZE) {
                    actually_zeroed |= segment::span_mask(first, n);
                }
            });
            (*seg).zeroed_slots |= actually_zeroed;
            purge
        }
    }

    /// Releases every kept empty page idle for at least `delay` ticks.
    ///
    /// Strict O(`NUM_CLASSES`): `new_page(c)` is only ever called when
    /// `queues[c]` is empty, and `should_keep_empty(c)` only keeps an empty
    /// page while `class_pages[c] <= 2`, so any class with `class_pages[c] > 2`
    /// has zero kept empty pages and any eligible class has at most 2 nodes.
    pub(crate) unsafe fn release_kept_pages(&mut self, delay: u64) {
        // SAFETY: class queues hold live pages of this heap.
        unsafe {
            for c in 0..NUM_CLASSES {
                let mut page = self.queues[c];
                if segment::is_empty_page(page) {
                    continue;
                }
                if self.class_pages[c] > 2 {
                    #[cfg(debug_assertions)]
                    {
                        let mut p = page;
                        while !p.is_null() {
                            debug_assert!(
                                (*p).used_count() > 0,
                                "class {c} with {} pages must not retain an empty page",
                                self.class_pages[c]
                            );
                            p = (*p).next;
                        }
                    }
                    continue;
                }
                while !page.is_null() {
                    let next = (*page).next;
                    if (*page).used_count() == 0
                        && self.tick.saturating_sub((*page).idle_since) >= delay
                    {
                        self.release_page(page);
                    }
                    page = next;
                }
            }
        }
    }

    /// What an empty heap keeps for the thread that adopts it: its pages back
    /// in their segments (so at most one empty segment stays mapped) and
    /// nothing else; cached large mappings and the reap page are released.
    #[allow(dead_code)]
    pub(crate) unsafe fn keep_warm(&mut self) {
        // SAFETY: as `trim`.
        unsafe {
            self.release_kept_pages(0);
            self.release_idle_reap_page();
            self.evict_large_cache(0);
        }
    }

    /// Releases kept pages, cached large mappings, empty segments (to the OS
    /// for `LocalHeap`, or to the global cache for `ShardAlloc` where
    /// [`ShardAlloc::trim`](crate::ShardAlloc::trim) then purges the global
    /// cache), and purges free slots of live segments.
    pub(crate) unsafe fn trim(&mut self) {
        // SAFETY: queues and the segment list hold live pages/segments of this heap.
        unsafe {
            self.release_kept_pages(0);
            self.release_idle_reap_page();
            self.evict_large_cache(0);
            let mut seg = self.segments;
            while !seg.is_null() {
                let next = (*seg).next;
                if (*seg).used_slots == 1 {
                    self.release_segment(seg);
                } else {
                    let free = (*seg).dirty_slots | (*seg).stale_slots;
                    // Not recorded in `purged_slots`: reuse after an explicit trim
                    // says nothing about the purge epoch.
                    let purged = self.purge_free(seg, free, true);
                    (*seg).dirty_slots &= !purged;
                    (*seg).stale_slots &= !purged;
                }
                seg = next;
            }
        }
    }

    unsafe fn reset(&mut self) {
        // SAFETY: no blocks are live (caller holds `&mut LocalHeap`).
        unsafe {
            self.release_large();
            self.direct = [segment::empty_page(); DIRECT_SLOTS];
            self.queues = [segment::empty_page(); NUM_CLASSES];
            self.class_pages = [0; NUM_CLASSES];
            self.forget_reap();
            let mut kept = 0;
            let mut seg = self.segments;
            while !seg.is_null() {
                let next = (*seg).next;
                if kept < MAX_RESET_SEGMENTS {
                    if (*seg).used_slots != 1 {
                        ptr::write_bytes(&raw mut (*seg).pages, 0, 1);
                        if !self.in_region(seg.cast()) {
                            (*seg).dirty_slots |= (*seg).used_slots & !1;
                        }
                        (*seg).used_slots = 1;
                        self.stats.empty_segments += 1;
                    }
                    kept += 1;
                } else {
                    if (*seg).used_slots != 1 {
                        (*seg).used_slots = 1; // so `release_segment` counts it as empty
                        self.stats.empty_segments += 1;
                    }
                    self.release_segment(seg);
                }
                seg = next;
            }
            self.non_small_bytes = 0;
        }
    }

    unsafe fn release_all(&mut self) {
        // SAFETY: no blocks are live (the heap is being dropped).
        unsafe {
            self.release_large();
            let mut seg = self.segments;
            while !seg.is_null() {
                let next = (*seg).next;
                segmap::unmark(seg);
                self.unmap(
                    NonNull::new_unchecked(seg.cast()),
                    SEGMENT_SIZE,
                    SEGMENT_SIZE,
                );
                seg = next;
            }
            self.segments = ptr::null_mut();
        }
    }

    // ---- large allocations -------------------------------------------------

    /// Returns the alignment used for cached large mappings on this heap:
    /// `SEGMENT_SIZE` (1 MiB) for thread heaps (`ShardAlloc`), `PAGE` for `LocalHeap`.
    #[inline(always)]
    fn cache_large_align(&self) -> usize {
        if self.owner.is_null() {
            PAGE
        } else {
            SEGMENT_SIZE
        }
    }

    /// Finds the [`LargeHeader`] for a live large block `p` belonging to this heap.
    #[inline(always)]
    unsafe fn large_header_of(&self, p: *mut u8) -> *mut LargeHeader {
        if self.owner.is_null() || p.addr() & (SEGMENT_SIZE - 1) == 0 {
            // SAFETY: caller's contract.
            unsafe { large_header_before(p) }
        } else {
            segment::segment_of(p).cast::<LargeHeader>()
        }
    }

    /// Returns the block and whether it is a fresh (zeroed) mapping.
    unsafe fn alloc_large(&mut self, layout: Layout) -> Result<(NonNull<[u8]>, bool), AllocError> {
        let is_shard = !self.owner.is_null();
        let at_base = is_shard && layout.align() < SEGMENT_SIZE;
        let off = large_offset(layout.align());
        let need = off
            .checked_add(layout.size())
            .and_then(|s| s.checked_next_multiple_of(PAGE))
            .ok_or(AllocError)?;
        // SAFETY: nonzero multiple of PAGE, power-of-two alignment >= PAGE;
        // arena chunks and cached mappings are unused mappings owned by this heap.
        unsafe {
            #[cfg(not(loom))]
            if at_base {
                let chunks = need.div_ceil(SEGMENT_SIZE);
                if chunks <= crate::cache::MAX_ARENA_SPAN {
                    if let Some(mail) = self.mail {
                        mail(self);
                    }
                    let kind = if self.huge_pages == HugePages::Never {
                        crate::cache::ArenaKind::NoHuge
                    } else {
                        crate::cache::ArenaKind::Huge
                    };
                    if let Some((base, arena_idx, arena_first, all_zero)) =
                        crate::cache::alloc_chunks(kind, chunks)
                    {
                        let map_size = chunks * SEGMENT_SIZE;
                        self.stats.mapped_bytes += map_size;
                        return Ok((
                            self.link_large(
                                base,
                                map_size,
                                SEGMENT_SIZE,
                                off,
                                true,
                                arena_idx,
                                arena_first,
                            ),
                            all_zero,
                        ));
                    }
                }
            }
            let map_align = if at_base {
                SEGMENT_SIZE
            } else {
                layout.align().max(PAGE)
            };
            let can_cache = map_align == self.cache_large_align();
            let mut cached = can_cache.then(|| self.take_cached(need)).flatten();
            if cached.is_none()
                && can_cache
                && let Some(mail) = self.mail
                && mail(self)
            {
                // Large blocks freed by other threads come back through the
                // inbox: collect them before mapping a fresh one, as a small
                // allocation does before a fresh page.
                cached = self.take_cached(need);
            }
            let (base, map_size, fresh) = match cached {
                Some(m) => (NonNull::new_unchecked(m.base), m.size, false),
                None => {
                    let (base, zeroed) = self.map(need, map_align).ok_or(AllocError)?;
                    if zeroed {
                        self.advise_large(base, need);
                    }
                    self.stats.mapped_bytes += need;
                    (base, need, zeroed)
                }
            };
            Ok((
                self.link_large(base, map_size, map_align, off, at_base, NO_ARENA, 0),
                fresh,
            ))
        }
    }

    /// Writes a large header either at offset 0 (`at_base`, for `SEGMENT_SIZE`-aligned
    /// `ShardAlloc` large mappings) or one page before the data (`off - PAGE`),
    /// links it, and returns the data block.
    #[allow(clippy::too_many_arguments)]
    unsafe fn link_large(
        &mut self,
        base: NonNull<u8>,
        map_size: usize,
        map_align: usize,
        off: usize,
        at_base: bool,
        arena_idx: u16,
        arena_first: u8,
    ) -> NonNull<[u8]> {
        // SAFETY: `base` is an unused mapping of `map_size` bytes owned by this heap.
        unsafe {
            let h = if at_base {
                base.as_ptr().cast::<LargeHeader>()
            } else {
                base.as_ptr().add(off - PAGE).cast::<LargeHeader>()
            };
            let _ = h.expose_provenance();
            h.write(LargeHeader {
                next: self.large,
                prev: ptr::null_mut(),
                map_size,
                map_align,
                data_off: off,
                real_owner: self.owner,
                remote_next: ptr::null_mut(),
                owner: if at_base { LARGE_OWNER_TAG } else { self.owner },
                arena_idx,
                arena_first,
            });
            if !self.large.is_null() {
                (*self.large).prev = h;
            }
            self.large = h;
            self.stats.large_allocations += 1;
            self.non_small_bytes += map_size;
            slice(base.as_ptr().add(off), map_size - off)
        }
    }

    /// Best-fitting cached mapping of at least `need` bytes and at most twice that.
    fn take_cached(&mut self, need: usize) -> Option<CachedMap> {
        let limit = need.saturating_mul(2);
        let i = (0..LARGE_CACHE_SLOTS)
            .filter(|&i| {
                let m = self.large_cache[i];
                !m.base.is_null() && m.size >= need && m.size <= limit
            })
            .min_by_key(|&i| self.large_cache[i].size)?;
        let m = core::mem::replace(&mut self.large_cache[i], NO_MAP);
        self.large_cache_bytes -= m.size;
        Some(m)
    }

    /// Keeps a freed mapping (aligned to `cache_large_align()`) for reuse,
    /// evicting the oldest entries to stay within the cache limits. Returns
    /// `false` if it should be unmapped.
    unsafe fn put_cached(&mut self, base: *mut u8, size: usize) -> bool {
        if size > LARGE_CACHE_MAX_BYTES {
            return false;
        }
        loop {
            let free_slot = self.large_cache.iter().position(|m| m.base.is_null());
            match free_slot {
                Some(i) if self.large_cache_bytes + size <= LARGE_CACHE_MAX_BYTES => {
                    self.large_cache[i] = CachedMap {
                        base,
                        size,
                        idle_since: now_ms(),
                    };
                    self.large_cache_bytes += size;
                    return true;
                }
                _ => {
                    let oldest = (0..LARGE_CACHE_SLOTS)
                        .filter(|&i| !self.large_cache[i].base.is_null())
                        .min_by_key(|&i| self.large_cache[i].idle_since)
                        .expect("a full cache has entries");
                    // SAFETY: cached entries are unused mappings of this heap.
                    unsafe { self.unmap_cached(oldest) };
                }
            }
        }
    }

    unsafe fn unmap_cached(&mut self, i: usize) {
        let m = core::mem::replace(&mut self.large_cache[i], NO_MAP);
        self.large_cache_bytes -= m.size;
        self.stats.mapped_bytes -= m.size;
        // SAFETY: an unused mapping of this heap with alignment `cache_large_align()`.
        let p = unsafe { NonNull::new_unchecked(m.base) };
        let align = self.cache_large_align();
        // SAFETY: as above.
        unsafe { self.unmap(p, m.size, align) };
    }

    /// Unmaps (or moves to global cache) cached mappings idle for at least `delay` milliseconds.
    pub(crate) unsafe fn evict_large_cache(&mut self, delay: u64) {
        for i in 0..LARGE_CACHE_SLOTS {
            let m = self.large_cache[i];
            if !m.base.is_null() && now_ms().saturating_sub(m.idle_since) >= delay {
                // SAFETY: cached entries are unused mappings of this heap.
                unsafe { self.unmap_cached(i) };
            }
        }
    }

    unsafe fn unlink_large(&mut self, h: *mut LargeHeader) {
        // SAFETY: `h` is a live large header of this heap.
        unsafe {
            let (prev, next) = ((*h).prev, (*h).next);
            if prev.is_null() {
                self.large = next;
            } else {
                (*prev).next = next;
            }
            if !next.is_null() {
                (*next).prev = prev;
            }
        }
    }

    unsafe fn free_large(&mut self, p: *mut u8) {
        // SAFETY: `p` was returned by `alloc_large` (or `resize_large`).
        unsafe {
            let h = self.large_header_of(p);
            self.free_large_header(h);
        }
    }

    /// Frees the large mapping whose header is `h`.
    ///
    /// # Safety
    /// `h` heads a live large mapping of this heap that nothing uses any more.
    unsafe fn free_large_header(&mut self, h: *mut LargeHeader) {
        // SAFETY: caller's contract.
        unsafe {
            self.unlink_large(h);
            let (size, align, base, arena_idx, arena_first) = (
                (*h).map_size,
                (*h).map_align,
                large_base(h),
                (*h).arena_idx,
                (*h).arena_first,
            );
            self.stats.large_allocations -= 1;
            self.non_small_bytes -= size;
            #[cfg(not(loom))]
            if arena_idx != NO_ARENA {
                self.stats.mapped_bytes -= size;
                crate::cache::free_chunks(arena_idx, arena_first, size / SEGMENT_SIZE);
                return;
            }
            #[cfg(loom)]
            let _ = (arena_idx, arena_first);
            let cache_align = self.cache_large_align();
            if align != cache_align || !self.put_cached(base, size) {
                self.stats.mapped_bytes -= size;
                self.unmap(NonNull::new_unchecked(base), size, align);
            }
        }
    }

    /// Unmaps the direct OS large mapping `h` immediately without inserting it
    /// into `large_cache` (used when replacing a smaller rung during out-of-place
    /// growth so `large_cache` does not retain stale smaller rungs).
    unsafe fn unmap_large_header(&mut self, h: *mut LargeHeader) {
        // SAFETY: caller's contract.
        unsafe {
            self.unlink_large(h);
            let (size, align, base) = ((*h).map_size, (*h).map_align, large_base(h));
            self.stats.large_allocations -= 1;
            self.non_small_bytes -= size;
            self.stats.mapped_bytes -= size;
            self.unmap(NonNull::new_unchecked(base), size, align);
        }
    }

    unsafe fn release_large(&mut self) {
        // SAFETY: called only when no blocks are live.
        unsafe {
            let mut h = self.large;
            while !h.is_null() {
                let next = (*h).next;
                let (size, align, base, arena_idx, arena_first) = (
                    (*h).map_size,
                    (*h).map_align,
                    large_base(h),
                    (*h).arena_idx,
                    (*h).arena_first,
                );
                self.non_small_bytes -= size;
                self.stats.mapped_bytes -= size;
                #[cfg(not(loom))]
                if arena_idx != NO_ARENA {
                    crate::cache::free_chunks(arena_idx, arena_first, size / SEGMENT_SIZE);
                } else {
                    self.unmap(NonNull::new_unchecked(base), size, align);
                }
                #[cfg(loom)]
                {
                    let _ = (arena_idx, arena_first);
                    self.unmap(NonNull::new_unchecked(base), size, align);
                }
                h = next;
            }
            self.large = ptr::null_mut();
            self.stats.large_allocations = 0;
            self.evict_large_cache(0);
        }
    }

    /// Resizes a large allocation in place where possible. Both layouts take the
    /// large path.
    unsafe fn resize_large(
        &mut self,
        p: *mut u8,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        // SAFETY: `p` is a live large allocation made with `old`.
        unsafe {
            let h = self.large_header_of(p);
            let at_base = (*h).owner == LARGE_OWNER_TAG;
            let data_off = (*h).data_off;
            let old_map = (*h).map_size;
            let base = large_base(h);
            let data = large_data(h);

            if !at_base {
                // `LocalHeap` (PAGE-aligned, full `MREMAP_MAYMOVE` & region support) or
                // over-aligned `ShardAlloc` (`align >= SEGMENT_SIZE`).
                if old.align() == new.align() && new.align() <= PAGE {
                    let new_map = PAGE
                        .checked_add(new.size())
                        .and_then(|s| s.checked_next_multiple_of(PAGE))
                        .ok_or(AllocError)?;
                    if new_map == old_map || (new_map < old_map && new.size() >= old.size()) {
                        return Ok(slice(data, old_map - PAGE));
                    }
                    if new_map > old_map
                        && let Some(r) = &mut self.region
                        && r.contains(h.cast())
                        && r.try_grow(NonNull::new_unchecked(h.cast()), old_map, new_map)
                    {
                        self.stats.region_bytes = r.used_bytes;
                        (*h).map_size = new_map;
                        self.non_small_bytes = self.non_small_bytes - old_map + new_map;
                        self.stats.mapped_bytes = self.stats.mapped_bytes - old_map + new_map;
                        return Ok(slice(data, new_map - PAGE));
                    }
                    if new_map > old_map
                        && let Some(m) = self.take_cached(new_map)
                    {
                        let nb = NonNull::new_unchecked(m.base);
                        let n = self.link_large(nb, m.size, PAGE, PAGE, false, NO_ARENA, 0);
                        ptr::copy_nonoverlapping(data, n.as_ptr().cast::<u8>(), old.size());
                        self.free_large_header(h);
                        return Ok(n);
                    }
                    if !self.in_region(h.cast())
                        && let Some(nb) =
                            os::remap(NonNull::new_unchecked(h.cast()), old_map, new_map)
                    {
                        self.advise_large(nb, new_map);
                        let nh = nb.as_ptr().cast::<LargeHeader>();
                        (*nh).map_size = new_map;
                        let (prev, next) = ((*nh).prev, (*nh).next);
                        if prev.is_null() {
                            self.large = nh;
                        } else {
                            (*prev).next = nh;
                        }
                        if !next.is_null() {
                            (*next).prev = nh;
                        }
                        self.non_small_bytes = self.non_small_bytes - old_map + new_map;
                        self.stats.mapped_bytes = self.stats.mapped_bytes - old_map + new_map;
                        return Ok(slice(nb.as_ptr().add(PAGE), new_map - PAGE));
                    }
                }
            } else if new.align() <= data_off {
                // `SEGMENT_SIZE`-aligned `ShardAlloc` large mapping: arena spans
                // grow/shrink in place via atomic bitmap CAS; direct OS mappings
                // (> 32 MiB) never call `MREMAP_MAYMOVE` (moving breaks alignment).
                let new_map = data_off
                    .checked_add(new.size())
                    .and_then(|s| s.checked_next_multiple_of(PAGE))
                    .ok_or(AllocError)?;
                let arena_idx = (*h).arena_idx;
                #[cfg(not(loom))]
                if arena_idx != NO_ARENA {
                    let k1 = old_map / SEGMENT_SIZE;
                    let k2 = new_map.div_ceil(SEGMENT_SIZE).max(1);
                    if k2 == k1 {
                        return Ok(slice(data, old_map - data_off));
                    }
                    if k2 < k1 {
                        crate::cache::shrink_chunks(arena_idx, (*h).arena_first, k1, k2);
                        let shrunk = k2 * SEGMENT_SIZE;
                        (*h).map_size = shrunk;
                        self.non_small_bytes = self.non_small_bytes - old_map + shrunk;
                        self.stats.mapped_bytes = self.stats.mapped_bytes - old_map + shrunk;
                        return Ok(slice(data, shrunk - data_off));
                    }
                    if k2 <= crate::cache::MAX_ARENA_SPAN
                        && crate::cache::try_grow_chunks(arena_idx, (*h).arena_first, k1, k2)
                    {
                        let grown = k2 * SEGMENT_SIZE;
                        (*h).map_size = grown;
                        self.non_small_bytes = self.non_small_bytes - old_map + grown;
                        self.stats.mapped_bytes = self.stats.mapped_bytes - old_map + grown;
                        return Ok(slice(data, grown - data_off));
                    }
                    return self.realloc_move(p, old, new);
                }
                #[cfg(loom)]
                let _ = arena_idx;
                if new_map == old_map || (new_map < old_map && new.size() >= old.size()) {
                    return Ok(slice(data, old_map - data_off));
                }
                if new_map > old_map
                    && let Some(m) = self.take_cached(new_map)
                {
                    let nb = NonNull::new_unchecked(m.base);
                    let n = self.link_large(nb, m.size, SEGMENT_SIZE, data_off, true, NO_ARENA, 0);
                    ptr::copy_nonoverlapping(data, n.as_ptr().cast::<u8>(), old.size());
                    self.unmap_large_header(h);
                    return Ok(n);
                }
                if os::remap_in_place(NonNull::new_unchecked(base), old_map, new_map) {
                    self.advise_large(NonNull::new_unchecked(base), new_map);
                    (*h).map_size = new_map;
                    self.non_small_bytes = self.non_small_bytes - old_map + new_map;
                    self.stats.mapped_bytes = self.stats.mapped_bytes - old_map + new_map;
                    return Ok(slice(data, new_map - data_off));
                }
                if new_map > old_map {
                    let n = self.alloc(new)?;
                    ptr::copy_nonoverlapping(data, n.as_ptr().cast::<u8>(), old.size());
                    self.unmap_large_header(h);
                    return Ok(n);
                }
            }
            self.realloc_move(p, old, new)
        }
    }

    /// Tries to grow a medium span at `(seg, page, slot)` from `k1` slots to `k2`
    /// slots in place when slots `slot + k1 .. slot + k2` are free.
    unsafe fn grow_medium_span(
        &mut self,
        seg: *mut Segment,
        page: *mut Page,
        slot: usize,
        k1: usize,
        k2: usize,
    ) -> bool {
        if slot + k2 > segment::SLOTS {
            return false;
        }
        let extra = segment::span_mask(slot + k1, k2 - k1);
        // SAFETY: `seg` and `page` are live and owned by this heap.
        unsafe {
            if (*seg).used_slots & extra != 0 {
                return false;
            }
            (*seg).used_slots |= extra;
            (*seg).dirty_slots &= !extra;
            (*seg).stale_slots &= !extra;
            (*seg).zeroed_slots &= !extra;
            if (*seg).purged_slots & extra != 0 {
                self.refaulted = true;
                (*seg).purged_slots &= !extra;
            }
            let pages = (&raw mut (*seg).pages).cast::<Page>();
            for i in k1..k2 {
                (*seg).classes[slot + i] = class::MEDIUM_CLASS;
                (*pages.add(slot + i)).head_back = (i * core::mem::size_of::<Page>()) as u16;
            }
            (*page).span = k2 as u8;
            (*page).block_size = (k2 * SLOT_SIZE) as u32;
            true
        }
    }

    /// Attempts to grow a local medium span or shared-arena large span in place
    /// for C `realloc`.
    #[cfg_attr(loom, allow(dead_code))]
    pub(crate) unsafe fn try_grow_medium_in_place(
        this: *mut Inner,
        p: *mut u8,
        new_size: usize,
    ) -> bool {
        if new_size <= class::MAX_SMALL || p.addr() & (SEGMENT_SIZE - 1) == 0 {
            return false;
        }
        // SAFETY: `p` is a live `ShardAlloc` block; `this` is dereferenced only if it owns `p`.
        unsafe {
            let seg = segment::segment_of(p);
            let owner = segment::segment_owner(seg);
            if owner == LARGE_OWNER_TAG {
                #[cfg(not(loom))]
                {
                    let h = seg.cast::<LargeHeader>();
                    if (*h).real_owner != this.cast() || (*h).arena_idx == NO_ARENA {
                        return false;
                    }
                    let Some(new_map) = (*h)
                        .data_off
                        .checked_add(new_size)
                        .and_then(|s| s.checked_next_multiple_of(PAGE))
                    else {
                        return false;
                    };
                    let old_map = (*h).map_size;
                    let k1 = old_map / SEGMENT_SIZE;
                    let k2 = new_map.div_ceil(SEGMENT_SIZE).max(1);
                    if k2 <= k1 {
                        return true;
                    }
                    if k2 <= crate::cache::MAX_ARENA_SPAN
                        && crate::cache::try_grow_chunks((*h).arena_idx, (*h).arena_first, k1, k2)
                    {
                        let grown = k2 * SEGMENT_SIZE;
                        (*h).map_size = grown;
                        (*this).non_small_bytes = (*this).non_small_bytes - old_map + grown;
                        (*this).stats.mapped_bytes = (*this).stats.mapped_bytes - old_map + grown;
                        return true;
                    }
                }
                return false;
            }
            if new_size > class::MAX_MEDIUM || owner != this.cast() {
                return false;
            }
            let slot = (p.addr() - seg.addr()) / SLOT_SIZE;
            if (*seg).classes[slot] != class::MEDIUM_CLASS {
                return false;
            }
            let page = segment::page_of(seg, p);
            let k1 = (*page).span as usize;
            let k2 = class::medium_slots(new_size);
            if k2 <= k1 {
                return true;
            }
            (*this).grow_medium_span(seg, page, slot, k1, k2)
        }
    }

    /// Allocate, copy, free.
    unsafe fn realloc_move(
        &mut self,
        p: *mut u8,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        // SAFETY: `p` is live with layout `old`; the new block is disjoint from it.
        unsafe {
            let n = self.alloc(new)?;
            ptr::copy_nonoverlapping(p, n.as_ptr().cast::<u8>(), old.size().min(new.size()));
            self.dealloc(p, old);
            Ok(n)
        }
    }

    pub(crate) unsafe fn resize(
        &mut self,
        p: *mut u8,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        if old.size() == 0 {
            // SAFETY: nothing to copy or free.
            return unsafe { self.alloc(new) };
        }
        if new.size() == 0 {
            // SAFETY: `p` is live with layout `old`.
            unsafe { self.dealloc(p, old) };
            return Ok(dangling(new.align()));
        }
        // SAFETY: `p` is live with layout `old`.
        unsafe {
            match (class::class_for(old), class::class_for(new)) {
                // Same small class: the block already fits.
                (Some(a), Some(b)) if a == b => Ok(slice(own_small(p), class::size_of(a))),
                (None, None) if class::is_medium(old) && class::is_medium(new) => {
                    let seg = segment::segment_of(p);
                    let page = segment::page_of(seg, p);
                    let slot = segment::page_slot(seg, page);
                    let k1 = (*page).span as usize;
                    let k2 = class::medium_slots(new.size());
                    if k2 == k1 {
                        return Ok(slice(own_small(p), k1 * SLOT_SIZE));
                    }
                    if k2 < k1 {
                        let tail_mask = segment::span_mask(slot + k2, k1 - k2);
                        (*seg).used_slots &= !tail_mask;
                        if !self.in_region(seg.cast()) {
                            (*seg).dirty_slots |= tail_mask;
                        }
                        let pages = (&raw mut (*seg).pages).cast::<Page>();
                        for i in k2..k1 {
                            (*pages.add(slot + i)).head_back = 0;
                        }
                        (*page).span = k2 as u8;
                        (*page).block_size = (k2 * SLOT_SIZE) as u32;
                        return Ok(slice(own_small(p), k2 * SLOT_SIZE));
                    }
                    if self.grow_medium_span(seg, page, slot, k1, k2) {
                        return Ok(slice(own_small(p), k2 * SLOT_SIZE));
                    }
                    self.realloc_move(p, old, new)
                }
                (None, None) if !class::is_medium(old) && !class::is_medium(new) => {
                    self.resize_large(p, old, new)
                }
                _ => self.realloc_move(p, old, new),
            }
        }
    }
}

// SAFETY:
// - Blocks are disjoint: each comes from exactly one page slot range or one
//   large mapping, and is handed out once until freed.
// - A block stays valid until it is deallocated or the heap is dropped/reset;
//   dropping and resetting need ownership/`&mut`, which no live collection allows.
// - Nothing unwinds: OS failures return `AllocError`; the `expect`s are
//   unreachable invariants.
// - `deallocate`/`grow`/`shrink` accept any layout that fits the block: the class
//   (and with it the large/small decision) is the same for every size between the
//   requested size and the returned length.
unsafe impl Allocator for LocalHeap {
    #[inline(always)]
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        // SAFETY: see `inner`.
        unsafe { self.inner().alloc(layout) }
    }

    fn allocate_zeroed(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        // SAFETY: see `inner`.
        unsafe { self.inner().alloc_zeroed(layout) }
    }

    #[inline(always)]
    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        // SAFETY: caller's contract; see `inner`.
        unsafe { self.inner().dealloc(ptr.as_ptr(), layout) }
    }

    unsafe fn grow(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        // SAFETY: caller's contract; see `inner`.
        unsafe { self.inner().resize(ptr.as_ptr(), old, new) }
    }

    unsafe fn shrink(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        // SAFETY: caller's contract; see `inner`.
        unsafe { self.inner().resize(ptr.as_ptr(), old, new) }
    }
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;

    const L: Layout = Layout::new::<[u8; 1024]>();

    struct FreePageFixture {
        heap: LocalHeap,
        blocks: Vec<(NonNull<u8>, u8)>,
        seg: *mut Segment,
        mask: u64,
        cap4: usize,
    }

    /// A heap with four pages of 1 KiB blocks (adaptive spans 1, 2, 4, 4 slots;
    /// the fourth keeps `class_pages > 2`, so freeing the 4-slot third page
    /// releases it immediately).
    fn heap_with_a_free_page() -> FreePageFixture {
        let heap = LocalHeap::with_huge_pages(HugePages::Never);
        let c = class::class_for(L).unwrap();
        let cap1 = class::capacity_for_span(c, 1); // 16
        let cap2 = class::capacity_for_span(c, 2); // 32
        let cap3 = class::capacity_for_span(c, 4); // 64
        let p3_start = cap1 + cap2;
        let mut blocks: Vec<_> = (0..p3_start + cap3 + 1)
            .map(|i| {
                let p = heap.allocate(L).unwrap().cast::<u8>();
                let tag = i as u8;
                // SAFETY: fresh block of 1 KiB.
                unsafe { p.as_ptr().write_bytes(tag, L.size()) };
                (p, tag)
            })
            .collect();
        let seg = segment::segment_of(blocks[0].0.as_ptr());
        let slot = (blocks[p3_start].0.addr().get() - seg.addr()) / SLOT_SIZE;
        let mask = segment::span_mask(slot, 4);
        for (b, _) in blocks.drain(p3_start..p3_start + cap3) {
            // SAFETY: allocated above with `L`.
            unsafe { heap.deallocate(b, L) };
        }
        FreePageFixture {
            heap,
            blocks,
            seg,
            mask,
            cap4: cap3,
        }
    }

    fn end_epoch(heap: &LocalHeap) {
        // SAFETY: no other reference to the inner heap is live.
        unsafe { heap.inner().end_epoch() }
    }

    fn slots(seg: *mut Segment) -> (u64, u64, u64) {
        // SAFETY: a live segment of the test's heap.
        unsafe { ((*seg).dirty_slots, (*seg).stale_slots, (*seg).purged_slots) }
    }

    fn epoch_shift(heap: &LocalHeap) -> u32 {
        // SAFETY: no other reference to the inner heap is live.
        unsafe { heap.inner().epoch_shift }
    }

    #[test]
    fn free_slots_are_purged_after_a_whole_idle_epoch() {
        let FreePageFixture {
            heap,
            blocks,
            seg,
            mask,
            cap4,
        } = heap_with_a_free_page();
        assert_eq!(slots(seg), (mask, 0, 0), "released slots start dirty");
        end_epoch(&heap);
        assert_eq!(slots(seg), (0, mask, 0), "then stale for one epoch");
        end_epoch(&heap);
        assert_eq!(slots(seg), (0, 0, mask), "then purged");
        assert_eq!(epoch_shift(&heap), 0);

        // Claiming the purged slots again is a refault: the epoch doubles, then
        // shrinks back after an epoch without one.
        let again: Vec<_> = (0..cap4)
            .map(|_| heap.allocate(L).unwrap().cast::<u8>())
            .collect();
        assert_eq!(slots(seg), (0, 0, 0));
        end_epoch(&heap);
        assert_eq!(epoch_shift(&heap), 1);
        for _ in 1..CLEAN_EPOCHS {
            end_epoch(&heap);
            assert_eq!(epoch_shift(&heap), 1, "one clean epoch is not enough");
        }
        end_epoch(&heap);
        assert_eq!(epoch_shift(&heap), 0);

        for b in blocks.into_iter().map(|(p, _)| p).chain(again) {
            // SAFETY: allocated with `L`.
            unsafe { heap.deallocate(b, L) };
        }
    }

    #[test]
    fn claimed_slots_leave_every_set() {
        let FreePageFixture {
            heap,
            blocks,
            seg,
            mask,
            cap4,
        } = heap_with_a_free_page();
        end_epoch(&heap);
        assert_eq!(slots(seg), (0, mask, 0));
        // The fourth page takes all but one; the rest needs a new 4-slot page,
        // which takes the lowest free 4-slot run: the freed page's.
        let again: Vec<_> = (0..cap4)
            .map(|_| heap.allocate(L).unwrap().cast::<u8>())
            .collect();
        assert_eq!(slots(seg), (0, 0, 0), "the free page's slots were claimed");
        assert!(
            // SAFETY: no other reference to the inner heap is live.
            !unsafe { heap.inner().refaulted },
            "stale slots were still resident"
        );
        for b in blocks.into_iter().map(|(p, _)| p).chain(again) {
            // SAFETY: allocated with `L`.
            unsafe { heap.deallocate(b, L) };
        }
    }

    /// The owner stamp of the block at `p`, allocated with `l` on `heap`.
    fn owner_of(heap: &LocalHeap, p: NonNull<u8>, l: Layout) -> *mut () {
        // SAFETY: a live block of `heap`, allocated with `l`.
        unsafe {
            if l.size() <= class::MAX_MEDIUM && l.align() <= SLOT_SIZE {
                (*segment::segment_of(p.as_ptr())).owner
            } else {
                let h = (*heap.inner.get()).large_header_of(p.as_ptr());
                (*h).real_owner
            }
        }
    }

    const OWNER_LAYOUTS: [(usize, usize); 5] = [
        (64, 8),
        (300_000, SLOT_SIZE), // medium span
        (3 << 20, 8),         // large (< SEGMENT_SIZE align)
        (3 << 20, 1 << 19),   // large (512 KiB align)
        (3 << 20, 4 << 20),   // over-aligned large (>= SEGMENT_SIZE align)
    ];

    #[test]
    fn explicit_heaps_stamp_no_owner() {
        let heap = LocalHeap::new();
        for (size, align) in OWNER_LAYOUTS {
            let l = Layout::from_size_align(size, align).unwrap();
            let p = heap.allocate(l).unwrap().cast::<u8>();
            assert!(owner_of(&heap, p, l).is_null());
            // SAFETY: allocated above with `l`.
            unsafe { heap.deallocate(p, l) };
        }
    }

    #[test]
    fn owned_frees_and_resizes_pass_the_owner_check() {
        #[cfg(not(loom))]
        let _s = crate::shard::tests::serial();
        let heap = LocalHeap::new();
        let this = heap.inner.get();
        // SAFETY: no other reference to the inner heap is live; the heap does
        // not move during the test, as a thread heap never moves.
        unsafe { (*this).owner = this.cast() };
        for (size, align) in OWNER_LAYOUTS {
            let l = Layout::from_size_align(size, align).unwrap();
            let p = heap.allocate(l).unwrap().cast::<u8>();
            assert_eq!(owner_of(&heap, p, l), this.cast());
            // SAFETY: `p` is live with `l`; no other reference to the inner heap.
            assert_eq!(unsafe { Inner::owner_of(p.as_ptr(), l) }.0, this.cast());
            let big = Layout::from_size_align(size * 2, align).unwrap();
            // SAFETY: as above.
            unsafe {
                let q = (*this).resize(p.as_ptr(), l, big).unwrap();
                assert_eq!(owner_of(&heap, q.cast(), big), this.cast());
                extern "C" fn unexpected(_: *mut (), _: Msg, _: usize) {
                    panic!("an own block is not foreign");
                }
                Inner::dealloc_owned(this, q.as_ptr().cast(), big, unexpected);
            }
        }
        assert_eq!(heap.stats().allocated_bytes, 0);
        // Clear `owner` before drop so LocalHeap::drop doesn't touch global cache.
        // SAFETY: no other reference to `this`.
        unsafe { (*this).owner = ptr::null_mut() };
    }

    /// Turns live `LocalHeap` blocks into one message list, linked through `MsgLink`.
    fn message_list(blocks: &[(NonNull<u8>, Layout)]) -> Msg {
        let msgs: Vec<Msg> = blocks
            .iter()
            .map(|&(p, l)| {
                // SAFETY: live blocks of the test's `LocalHeap`.
                unsafe {
                    if l.size() <= class::MAX_MEDIUM && l.align() <= SLOT_SIZE {
                        small_msg(p.as_ptr())
                    } else {
                        large_header_msg(large_header_before(p.as_ptr()))
                    }
                }
            })
            .collect();
        for w in msgs.windows(2) {
            // SAFETY: each message is owned here.
            unsafe { <MsgLink as crate::remote::Link>::set_next(w[0], w[1]) };
        }
        // SAFETY: as above.
        unsafe {
            <MsgLink as crate::remote::Link>::set_next(*msgs.last().unwrap(), ptr::null_mut())
        };
        msgs[0]
    }

    #[test]
    fn messages_free_like_local_frees() {
        let heap = LocalHeap::new();
        let mut blocks = Vec::new();
        for i in 0..300 {
            let l = Layout::from_size_align(8 + (i * 37) % 2000, 8).unwrap();
            blocks.push((heap.allocate(l).unwrap().cast::<u8>(), l));
        }
        for (size, align) in [(300_000, 1 << 16), (3 << 20, 8)] {
            let l = Layout::from_size_align(size, align).unwrap();
            blocks.push((heap.allocate(l).unwrap().cast::<u8>(), l));
        }
        let list = message_list(&blocks);
        // SAFETY: the list holds live blocks of this heap; nothing else uses them.
        unsafe {
            let rest = heap.inner().free_msgs(list, 256);
            assert!(!rest.is_null(), "bounded: 302 messages, 256 freed");
            assert!(heap.stats().allocated_bytes > 0);
            assert!(heap.inner().free_msgs(rest, 256).is_null());
        }
        let s = heap.stats();
        assert_eq!((s.allocated_bytes, s.large_allocations), (0, 0));
    }

    #[test]
    fn freed_message_blocks_are_reused() {
        let heap = LocalHeap::new();
        let l = Layout::new::<[u8; 64]>();
        let keep = heap.allocate(l).unwrap(); // keeps the page in use
        let p = heap.allocate(l).unwrap().cast::<u8>();
        // SAFETY: `p` is a live block of this heap.
        unsafe { heap.inner().free_msg(small_msg(p.as_ptr())) };
        assert_eq!(heap.allocate(l).unwrap().cast::<u8>(), p);
        // SAFETY: allocated above with `l`.
        unsafe {
            heap.deallocate(p, l);
            heap.deallocate(keep.cast(), l);
        }
    }

    #[test]
    fn large_header_sits_one_page_before_data_for_every_alignment() {
        let heap = LocalHeap::new();
        for align in [8, PAGE, 2 * PAGE, 1 << 20, 4 << 20, 8 << 20] {
            let l = Layout::from_size_align(3 << 20, align).unwrap();
            let p = heap.allocate(l).unwrap().cast::<u8>().as_ptr();
            assert_eq!(p.addr() % align, 0);
            // SAFETY: a live large block of this `LocalHeap`.
            unsafe {
                let h = large_header_before(p);
                assert_eq!(h.addr(), p.addr() - PAGE, "align {align}");
                assert_eq!((*h).map_align, align.max(PAGE));
                heap.deallocate(NonNull::new(p).unwrap(), l);
            }
        }
        assert_eq!(heap.stats().large_allocations, 0);
    }

    #[test]
    fn a_page_that_gets_room_again_waits_behind_the_others() {
        let heap = LocalHeap::new();
        let l = Layout::new::<[u8; 1024]>();
        let c = class::class_of(1024);
        let cap1 = class::capacity_for_span(c, 1); // 16
        let cap2 = class::capacity_for_span(c, 2); // 32
        let cap3 = class::capacity_for_span(c, 4); // 64
        // Two full pages (16 + 32), then a third (64), half full, at the head.
        let blocks: Vec<NonNull<u8>> = (0..cap1 + cap2 + cap3 / 2)
            .map(|_| heap.allocate(l).unwrap().cast())
            .collect();
        // Free enough blocks in each full page to cross waking hysteresis so both
        // wake and return to the back of the queue.
        let w1 = (cap1 / 4).clamp(1, 32);
        let w2 = (cap2 / 4).clamp(1, 32);
        let mut freed = Vec::new();
        freed.extend_from_slice(&blocks[0..w1]);
        freed.extend_from_slice(&blocks[cap1..cap1 + w2]);
        // SAFETY: live blocks allocated with `l`.
        unsafe { freed.iter().for_each(|&b| heap.deallocate(b, l)) };
        // The head keeps serving; the woken pages wait behind it.
        let next = heap.allocate(l).unwrap().cast::<u8>();
        assert!(
            !freed.contains(&next),
            "served from a page that just got room"
        );
        // SAFETY: as above.
        unsafe {
            heap.deallocate(next, l);
            for &b in blocks.iter().filter(|b| !freed.contains(b)) {
                heap.deallocate(b, l);
            }
        }
        assert_eq!(heap.stats().allocated_bytes, 0);
    }

    #[test]
    fn a_cached_large_mapping_outlives_a_burst_of_slow_paths() {
        let heap = LocalHeap::new();
        let l = Layout::from_size_align(3 << 20, 8).unwrap();
        let p = heap.allocate(l).unwrap().cast::<u8>();
        // SAFETY: allocated above with `l`.
        unsafe { heap.deallocate(p, l) };
        // Heavy small allocation passes many heartbeats in microseconds.
        for _ in 0..8 {
            heap.maintain();
        }
        let mapped = heap.stats().mapped_bytes;
        let q = heap.allocate(l).unwrap().cast::<u8>();
        assert_eq!(q, p, "the cached mapping was unmapped and a fresh one made");
        assert_eq!(heap.stats().mapped_bytes, mapped);
        // SAFETY: as above.
        unsafe { heap.deallocate(q, l) };
    }

    #[test]
    fn an_idle_cached_large_mapping_goes_back_to_the_os() {
        let heap = LocalHeap::new();
        let l = Layout::from_size_align(3 << 20, 8).unwrap();
        let p = heap.allocate(l).unwrap().cast::<u8>();
        // SAFETY: allocated above with `l`.
        unsafe { heap.deallocate(p, l) };
        let mapped = heap.stats().mapped_bytes;
        heap.maintain();
        assert_eq!(
            heap.stats().mapped_bytes,
            mapped,
            "evicted before it was idle"
        );
        advance_clock(LARGE_CACHE_IDLE_MS);
        heap.maintain();
        assert!(
            heap.stats().mapped_bytes < mapped,
            "idle cached mapping kept"
        );
    }

    // ---- Wave 3 regression tests (T2, T3, T5, medium spans, virgin-zero) ----

    #[test]
    fn t3_adaptive_span_and_head_back_invariant() {
        // Every small class with adaptive page scaling (0, 1, 2, 10 active pages)
        // stays within valid span/capacity/head_back bounds.
        for c in 0..NUM_CLASSES {
            for active in [0u16, 1, 2, 10] {
                let span = class::adaptive_span_slots(c, active);
                assert!(
                    (1..=32).contains(&span),
                    "class {c} active {active} span {span}"
                );
                let cap = class::capacity_for_span(c, span);
                assert!(
                    cap >= 4 && cap <= u16::MAX as usize,
                    "class {c} span {span} cap {cap}"
                );
                assert!(
                    (span - 1) * core::mem::size_of::<Page>() <= u16::MAX as usize,
                    "head_back fits u16"
                );
            }
        }
        // Verify `page_of` resolves every slot of adaptive 1/2/4-slot pages back to head.
        let heap = LocalHeap::new();
        let l = Layout::new::<[u8; 1024]>();
        let mut blocks = Vec::new();
        // 16 + 32 + 64 = 112 blocks span pages of 1, 2, and 4 slots.
        for _ in 0..(16 + 32 + 64) {
            blocks.push(heap.allocate(l).unwrap().cast::<u8>());
        }
        // SAFETY: live blocks of `heap`.
        unsafe {
            let p1 = segment::page_of(segment::segment_of(blocks[0].as_ptr()), blocks[0].as_ptr());
            let p2 = segment::page_of(
                segment::segment_of(blocks[16].as_ptr()),
                blocks[16].as_ptr(),
            );
            let p3 = segment::page_of(
                segment::segment_of(blocks[48].as_ptr()),
                blocks[48].as_ptr(),
            );
            assert_eq!(((*p1).span, (*p2).span, (*p3).span), (1, 2, 4));
            for &b in &blocks[48..112] {
                assert_eq!(
                    segment::page_of(segment::segment_of(b.as_ptr()), b.as_ptr()),
                    p3
                );
            }
            for b in blocks {
                heap.deallocate(b, l);
            }
        }
        assert_eq!(heap.stats().allocated_bytes, 0);

        // Regression test for I2: a `base_k == 3` class (10 KiB) scaling to
        // `want_k == 4` must fall back to a 3-slot hole before mapping segment #2.
        let heap = LocalHeap::new();
        let l10k = Layout::from_size_align(10_240, 16).unwrap();
        let c10k = class::class_for(l10k).unwrap();
        assert_eq!(class::span_slots(c10k), 3);
        let cap3 = class::capacity_for_span(c10k, 3); // 4
        let cap4 = class::capacity_for_span(c10k, 4); // 6
        // 2x3 + 13x4 = 58 slots of l10k + 2 single-slot fillers = 60/63 slots used (3 left).
        let mut live10k = Vec::new();
        for _ in 0..(2 * cap3 + 13 * cap4) {
            live10k.push(heap.allocate(l10k).unwrap().cast::<u8>());
        }
        let f1 = heap
            .allocate(Layout::new::<[u8; 4096]>())
            .unwrap()
            .cast::<u8>();
        let f2 = heap
            .allocate(Layout::new::<[u8; 2048]>())
            .unwrap()
            .cast::<u8>();
        assert_eq!(heap.stats().segments, 1);
        let extra = heap.allocate(l10k).unwrap().cast::<u8>();
        assert_eq!(
            heap.stats().segments,
            1,
            "base_k=3 class must claim the 3-slot hole instead of mapping a 2nd segment"
        );
        // SAFETY: live blocks of `heap`.
        unsafe {
            let p_extra = segment::page_of(segment::segment_of(extra.as_ptr()), extra.as_ptr());
            assert_eq!((*p_extra).span, 3);
            heap.deallocate(extra, l10k);
            heap.deallocate(f1, Layout::new::<[u8; 4096]>());
            heap.deallocate(f2, Layout::new::<[u8; 2048]>());
            for b in live10k {
                heap.deallocate(b, l10k);
            }
        }
        assert_eq!(heap.stats().allocated_bytes, 0);
    }

    #[test]
    fn t2_waking_hysteresis_and_group_carrier_edge_cases() {
        let heap = LocalHeap::new();
        let classes = if cfg!(miri) {
            &[0usize, 31, 47, 48][..]
        } else {
            &[0usize, 31, 47, 48, 87][..]
        };
        for &c in classes {
            let bs = class::size_of(c);
            let cap = class::capacity(c);
            let w = (cap / 4).clamp(1, 32);
            let l = Layout::from_size_align(bs, 16).unwrap();
            // Fill page 1 completely + 1 block of page 2 so page 1 sleeps full.
            let mut p1: Vec<NonNull<u8>> =
                (0..cap).map(|_| heap.allocate(l).unwrap().cast()).collect();
            let p2 = heap.allocate(l).unwrap().cast::<u8>();
            // SAFETY: live blocks of `heap`.
            unsafe {
                let page1 = segment::page_of(segment::segment_of(p1[0].as_ptr()), p1[0].as_ptr());
                assert!(!(*page1).in_queue(), "full page must sleep unlinked");
                assert_eq!((*page1).sleep_wake as usize, w);
                assert_eq!((*page1).used_count() as usize, cap);

                // First w - 1 frees stay asleep on the fast path with exact used_count().
                for i in 1..w {
                    heap.deallocate(p1.pop().unwrap(), l);
                    assert!(!(*page1).in_queue(), "stays asleep before w frees");
                    assert_eq!((*page1).used_count() as usize, cap - i);
                }
                // w-th free wakes the page and links it at the back of the queue.
                heap.deallocate(p1.pop().unwrap(), l);
                assert!((*page1).in_queue(), "wakes on w-th free");
                assert_eq!((*page1).sleep_wake, 0);
                assert_eq!((*page1).used_count() as usize, cap - w);

                // Free remaining blocks of page 1 and page 2.
                for b in p1 {
                    heap.deallocate(b, l);
                }
                heap.deallocate(p2, l);
            }
            assert_eq!(heap.stats().allocated_bytes, 0);
        }

        // Group message partial (< w, stays asleep) + waking + full-page drain on a sleeping page.
        let l64 = Layout::new::<[u8; 64]>();
        let cap64 = class::capacity(class::class_of(64)); // 256, w = 32
        let blocks: Vec<*mut u8> = (0..cap64)
            .map(|_| heap.allocate(l64).unwrap().cast::<u8>().as_ptr())
            .collect();
        let keep_p2 = heap.allocate(l64).unwrap().cast::<u8>(); // unlinks page 1
        // SAFETY: live blocks of one single-slot page of `heap`.
        unsafe {
            let page1 = segment::page_of(segment::segment_of(blocks[0]), blocks[0]);
            assert!(!(*page1).in_queue());
            // Sub-threshold group of 10 (< 32) leaves page1 asleep with exact count.
            for w in blocks[..10].windows(2) {
                *w[1].cast::<*mut u8>() = w[0];
            }
            let m_sub = group_msg(blocks[9], blocks[0], 10);
            <MsgLink as crate::remote::Link>::set_next(m_sub, ptr::null_mut());
            assert!(heap.inner().free_msgs(m_sub, 1).is_null());
            assert!(!(*page1).in_queue());
            assert_eq!((*page1).used_count() as usize, cap64 - 10);

            // Remaining 246 blocks freed in one group drain sleeping page straight to live == 0.
            for w in blocks[10..].windows(2) {
                *w[1].cast::<*mut u8>() = w[0];
            }
            let m_rest = group_msg(*blocks.last().unwrap(), blocks[10], cap64 - 10);
            <MsgLink as crate::remote::Link>::set_next(m_rest, ptr::null_mut());
            assert!(heap.inner().free_msgs(m_rest, 1).is_null());
            heap.deallocate(keep_p2, l64);
        }
        assert_eq!(heap.stats().allocated_bytes, 0);

        // Group message freeing all blocks of a queued page (triggers retire).
        let qblocks: Vec<*mut u8> = (0..8)
            .map(|_| heap.allocate(l64).unwrap().cast::<u8>().as_ptr())
            .collect();
        // SAFETY: live blocks of one queued page.
        unsafe {
            for w in qblocks.windows(2) {
                *w[1].cast::<*mut u8>() = w[0];
            }
            let m = group_msg(*qblocks.last().unwrap(), qblocks[0], 8);
            <MsgLink as crate::remote::Link>::set_next(m, ptr::null_mut());
            assert!(heap.inner().free_msgs(m, 1).is_null());
        }
        assert_eq!(heap.stats().allocated_bytes, 0);

        // Out-of-band RemoteBatch freeing every block of a sleeping full 1024-byte page
        // in one coalesced run (page wakes directly to live == 0 and retires/releases).
        let heap = LocalHeap::new();
        let l1k = Layout::new::<[u8; 1024]>();
        let cap1k = class::capacity(class::class_of(1024));
        let blocks1k: Vec<*mut u8> = (0..cap1k)
            .map(|_| heap.allocate(l1k).unwrap().cast::<u8>().as_ptr())
            .collect();
        let keep1k = heap.allocate(l1k).unwrap().cast::<u8>(); // unlinks sleeping full page 1
        let mut batch = Box::new(RemoteBatch {
            next: ptr::null_mut(),
            count: cap1k,
            ptrs: [ptr::null_mut(); REMOTE_BATCH_CAP],
        });
        for (i, &p) in blocks1k.iter().enumerate() {
            batch.ptrs[i] = p;
        }
        // SAFETY: `batch` lists all `cap1k` live blocks of page 1 of `heap`.
        unsafe {
            let m = batch_msg(&raw mut *batch);
            <MsgLink as crate::remote::Link>::set_next(m, ptr::null_mut());
            assert!(heap.inner().free_msgs(m, 1).is_null());
            heap.deallocate(keep1k, l1k);
        }
        assert_eq!(heap.stats().allocated_bytes, 0);
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "double free")]
    fn t2_double_free_panics_in_debug() {
        let heap = LocalHeap::new();
        let l = Layout::new::<[u8; 64]>();
        let keep = heap.allocate(l).unwrap();
        let p = heap.allocate(l).unwrap().cast::<u8>();
        // SAFETY: intentional double-free test guarded by debug_assert before unchecked_sub.
        unsafe {
            heap.deallocate(p, l);
            // Force a second free on a page with used_count() == 0 after freeing `keep`.
            heap.deallocate(keep.cast(), l);
            heap.deallocate(p, l);
        }
    }

    #[test]
    fn t5_empty_page_fast_paths_never_mutate_sentinel() {
        let mut inner = Inner::new(HugePages::Auto);
        let p_inner: *mut Inner = &mut inner;
        let sentinel = segment::empty_page();
        // SAFETY: reading immutable sentinel bytes before and after fast paths.
        let before: [u8; 64] = unsafe { *(sentinel.cast::<[u8; 64]>()) };
        // SAFETY: `p_inner` has all `direct`/`queues` pointing at `EMPTY_PAGE`.
        unsafe {
            assert!(Inner::alloc_fast(p_inner, Layout::new::<[u8; 64]>()).is_none());
            assert!(Inner::alloc_fast_ptr(p_inner, Layout::new::<[u8; 64]>()).is_none());
            assert!(Inner::alloc_fast_small_bytes(p_inner, 0).is_none());
            assert!(Inner::alloc_fast_small_bytes(p_inner, 1024).is_none());
            assert!(Inner::alloc_fast_bytes(p_inner, 16384).is_none());
            assert!(Inner::alloc_zeroed_fast_bytes(p_inner, 0).is_none());
            assert!(Inner::alloc_zeroed_fast_bytes(p_inner, 16384).is_none());
        }
        // SAFETY: reading sentinel bytes after.
        let after: [u8; 64] = unsafe { *(sentinel.cast::<[u8; 64]>()) };
        assert_eq!(before, after, "EMPTY_PAGE must remain untouched");
    }

    #[test]
    fn medium_spans_allocate_grow_shrink_and_zero_correctly() {
        let heap = LocalHeap::new();
        let l1 = Layout::from_size_align(200_000, 64).unwrap();
        let b1 = heap.allocate_zeroed(l1).unwrap();
        assert_eq!(b1.len(), 13 * SLOT_SIZE); // 208 KiB
        assert_eq!(heap.stats().large_allocations, 0, "medium lives in segment");
        // SAFETY: newly allocated slice of `b1.len()` bytes.
        unsafe {
            let s = core::slice::from_raw_parts_mut(b1.as_ptr().cast::<u8>(), b1.len());
            assert!(s.iter().all(|&x| x == 0));
            s[..l1.size()].fill(0x5A);
        }
        // In-place grow to 400 KiB (25 slots) inside the same 1 MiB segment.
        let l2 = Layout::from_size_align(400 << 10, 64).unwrap();
        // SAFETY: `b1` was allocated with `l1`.
        let b2 = unsafe { heap.grow(b1.cast(), l1, l2).unwrap() };
        assert_eq!(
            b2.as_ptr().cast::<u8>(),
            b1.as_ptr().cast::<u8>(),
            "grew in place"
        );
        assert_eq!(b2.len(), 400 << 10);
        // SAFETY: prefix preserved across grow.
        unsafe {
            let s = core::slice::from_raw_parts(b2.as_ptr().cast::<u8>(), l1.size());
            assert!(s.iter().all(|&x| x == 0x5A));
        }
        // In-place shrink to 250 KiB (16 slots = 256 KiB).
        let l3 = Layout::from_size_align(250_000, 64).unwrap();
        // SAFETY: `b2` was allocated with `l2`.
        let b3 = unsafe { heap.shrink(b2.cast(), l2, l3).unwrap() };
        assert_eq!(
            b3.as_ptr().cast::<u8>(),
            b2.as_ptr().cast::<u8>(),
            "shrunk in place"
        );
        assert_eq!(b3.len(), 16 * SLOT_SIZE);
        // SAFETY: live block with `l3`.
        unsafe { heap.deallocate(b3.cast(), l3) };
        assert_eq!(heap.stats().allocated_bytes, 0);

        // Reuse the dirty slots with `allocate_zeroed`: must be cleared to 0.
        let b4 = heap.allocate_zeroed(l1).unwrap();
        // SAFETY: newly allocated slice.
        unsafe {
            let s = core::slice::from_raw_parts(b4.as_ptr().cast::<u8>(), b4.len());
            assert!(
                s.iter().all(|&x| x == 0),
                "reused medium span must be zeroed"
            );
            heap.deallocate(b4.cast(), l1);
        }
        assert_eq!(heap.stats().allocated_bytes, 0);
    }

    #[test]
    fn a_remote_batch_frees_every_block_it_lists() {
        let heap = LocalHeap::new();
        let l64 = Layout::new::<[u8; 64]>();
        let l1k = Layout::new::<[u8; 1024]>();
        let keep64 = heap.allocate(l64).unwrap();
        let keep1k = heap.allocate(l1k).unwrap();
        // Interleave blocks from two classes/pages + same-page runs + non-adjacent
        // revisit of the first page (A-run, B-run, A-run) to test `free_remote_batch`
        // coalescing and page-switch flushing.
        let a1: Vec<*mut u8> = (0..6)
            .map(|_| heap.allocate(l64).unwrap().cast::<u8>().as_ptr())
            .collect();
        let b1: Vec<*mut u8> = (0..5)
            .map(|_| heap.allocate(l1k).unwrap().cast::<u8>().as_ptr())
            .collect();
        let a2: Vec<*mut u8> = (0..4)
            .map(|_| heap.allocate(l64).unwrap().cast::<u8>().as_ptr())
            .collect();
        let mut batch = Box::new(RemoteBatch {
            next: ptr::null_mut(),
            count: a1.len() + b1.len() + a2.len(),
            ptrs: [ptr::null_mut(); REMOTE_BATCH_CAP],
        });
        for (idx, &p) in a1.iter().chain(b1.iter()).chain(a2.iter()).enumerate() {
            batch.ptrs[idx] = p;
        }
        // SAFETY: all listed blocks are live blocks of `heap`.
        unsafe {
            let m = batch_msg(&raw mut *batch);
            <MsgLink as crate::remote::Link>::set_next(m, ptr::null_mut());
            assert!(heap.inner().free_msgs(m, 1).is_null(), "one message");
        }
        assert_eq!(heap.stats().allocated_bytes, l64.size() + l1k.size());
        let mut again64: Vec<*mut u8> = (0..(a1.len() + a2.len()))
            .map(|_| heap.allocate(l64).unwrap().cast::<u8>().as_ptr())
            .collect();
        let mut want64: Vec<*mut u8> = a1.iter().chain(a2.iter()).copied().collect();
        again64.sort();
        want64.sort();
        assert_eq!(again64, want64, "all 64 B batch blocks are reused");
        let mut again1k: Vec<*mut u8> = (0..b1.len())
            .map(|_| heap.allocate(l1k).unwrap().cast::<u8>().as_ptr())
            .collect();
        let mut want1k = b1.clone();
        again1k.sort();
        want1k.sort();
        assert_eq!(again1k, want1k, "all 1 KiB batch blocks are reused");
        // Test waking a sleeping full 64 B page partially (above sleep_wake threshold)
        // via a mixed RemoteBatch.
        let cap64 = class::capacity(class::class_of(64));
        // SAFETY: free previously allocated blocks first so page 1 fills cleanly.
        unsafe {
            for b in again64 {
                heap.deallocate(NonNull::new(b).unwrap(), l64);
            }
            for b in again1k {
                heap.deallocate(NonNull::new(b).unwrap(), l1k);
            }
            heap.deallocate(keep64.cast(), l64);
            heap.deallocate(keep1k.cast(), l1k);
        }
        assert_eq!(heap.stats().allocated_bytes, 0);

        let heap2 = LocalHeap::new();
        let full64: Vec<*mut u8> = (0..cap64)
            .map(|_| heap2.allocate(l64).unwrap().cast::<u8>().as_ptr())
            .collect();
        let trigger = heap2.allocate(l64).unwrap().cast::<u8>(); // sleeps full page 1
        // Free 40 blocks (> sleep_wake = 32) in one RemoteBatch -> wakes page 1 cleanly.
        batch.count = 40;
        for (i, &p) in full64[..40].iter().enumerate() {
            batch.ptrs[i] = p;
        }
        // SAFETY: `full64[..40]` are live blocks of `heap2`.
        unsafe {
            heap2.inner().free_remote_batch(&raw mut *batch);
            for &p in &full64[40..] {
                heap2.deallocate(NonNull::new(p).unwrap(), l64);
            }
            heap2.deallocate(trigger, l64);
        }
        assert_eq!(heap2.stats().allocated_bytes, 0);
    }

    #[test]
    fn a_group_message_frees_its_whole_chain() {
        let heap = LocalHeap::new();
        let l = Layout::new::<[u8; 1024]>();
        let keep = heap.allocate(l).unwrap(); // keeps the page in use
        let blocks: Vec<*mut u8> = (0..8)
            .map(|_| heap.allocate(l).unwrap().cast::<u8>().as_ptr())
            .collect();
        // SAFETY: live small blocks of this heap.
        let key = |b| unsafe { group_key(small_msg(b)) };
        assert!(key(blocks[0]).is_some());
        assert!(blocks.iter().all(|&b| key(b) == key(blocks[0])));
        // SAFETY: the blocks are owned here; the chain runs from `blocks[7]`
        // down to `blocks[0]`, linked through their first words.
        unsafe {
            for w in blocks.windows(2) {
                *w[1].cast::<*mut u8>() = w[0];
            }
            let m = group_msg(blocks[7], blocks[0], 8);
            <MsgLink as crate::remote::Link>::set_next(m, ptr::null_mut());
            assert!(heap.inner().free_msgs(m, 1).is_null(), "one message");
        }
        assert_eq!(heap.stats().allocated_bytes, l.size());
        let mut again: Vec<*mut u8> = (0..8)
            .map(|_| heap.allocate(l).unwrap().cast::<u8>().as_ptr())
            .collect();
        let mut want = blocks.clone();
        again.sort();
        want.sort();
        assert_eq!(again, want, "the chain's blocks are reused");
        // SAFETY: allocated above with `l`.
        unsafe {
            for b in again {
                heap.deallocate(NonNull::new(b).unwrap(), l);
            }
            heap.deallocate(keep.cast(), l);
        }
        assert_eq!(heap.stats().allocated_bytes, 0);
    }

    #[cfg(all(target_os = "linux", not(miri)))]
    #[test]
    fn trim_returns_free_slots_of_a_segment_in_use() {
        fn resident_pages(p: *mut u8, len: usize) -> usize {
            let mut v = vec![0u8; len / PAGE];
            // SAFETY: a mapped, page-aligned range; `v` has one byte per page.
            assert_eq!(unsafe { libc::mincore(p.cast(), len, v.as_mut_ptr()) }, 0);
            v.iter().filter(|&&b| b & 1 != 0).count()
        }
        let FreePageFixture {
            heap,
            blocks,
            seg,
            mask,
            ..
        } = heap_with_a_free_page();
        let first = mask.trailing_zeros() as usize;
        let n = mask.count_ones() as usize;
        // SAFETY: slots of the live segment.
        let free = unsafe { seg.cast::<u8>().add(first * SLOT_SIZE) };
        assert!(resident_pages(free, n * SLOT_SIZE) > 0);
        heap.trim();
        assert_eq!(heap.stats().segments, 1, "the segment stays mapped");
        assert_eq!(resident_pages(free, n * SLOT_SIZE), 0, "free slots purged");
        assert_eq!(
            slots(seg),
            (0, 0, 0),
            "an explicit trim is not a purge epoch"
        );
        for (b, tag) in blocks {
            // SAFETY: a live block of 1 KiB.
            let s = unsafe { core::slice::from_raw_parts(b.as_ptr(), L.size()) };
            assert!(
                s.iter().all(|&x| x == tag),
                "live blocks keep their contents"
            );
            // SAFETY: allocated with `L`.
            unsafe { heap.deallocate(b, L) };
        }
    }
}
