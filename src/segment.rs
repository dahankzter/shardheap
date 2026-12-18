//! Segments and pages.
//!
//! A segment is a 1 MiB region aligned to 1 MiB, split into 64 slots of 16 KiB.
//! Slot 0 holds the [`Segment`] header with one [`Page`] descriptor per slot. A page
//! is a span of 1 to 32 slots holding blocks of one size class (or one medium span).
//! Because segments are aligned, the header of any block is found by masking its address.

use core::ptr::{self, NonNull};

/// Segment size and alignment (1 MiB; two segments pack into one 2 MiB THP in shared arenas).
pub(crate) const SEGMENT_SIZE: usize = 1 << 20;
/// Slot size; pages are whole slots (16 KiB).
pub(crate) const SLOT_SIZE: usize = 16 << 10;
/// Slots per segment, including the header slot.
pub(crate) const SLOTS: usize = SEGMENT_SIZE / SLOT_SIZE;
/// Sentinel `arena_idx` for segments/large blocks backed directly by the OS or a `Region`.
pub(crate) const NO_ARENA: u16 = u16::MAX;

pub(crate) const MAGIC: usize = 0x5348_4152_4448_4550; // "SHARDHEP"

/// A free block; its first word links to the next free block.
#[repr(C)]
pub(crate) struct Block {
    pub(crate) next: *mut Block,
}

/// Page descriptor, packed into exactly one 64-byte cache line. Only the span's
/// first slot (its head) carries page state; every slot carries `head_back`, the
/// byte offset back to its span's head descriptor.
#[repr(C, align(64))]
pub(crate) struct Page {
    /// Blocks to allocate from (LIFO). First field for shortest addressing.
    pub(crate) free: *mut Block,
    /// Next never-used block in the virgin tail, or equal to `bump_end`.
    pub(crate) bump: *mut u8,
    /// Exclusive end of the virgin tail (`start + capacity * block_size`).
    pub(crate) bump_end: *mut u8,
    /// `live_count - 1` when `sleep_wake == 0` (`-1` when empty, `0..cap` when
    /// `1..=cap` live); when a full small page is sleeping (`sleep_wake = w > 0`),
    /// stores `live_count - 1 - (capacity - w)` (starting at `w - 1` when full),
    /// so `used -= 1; if used < 0` fires on the `w`-th free via a 2-instruction
    /// `decl [mem]; js slow` on x86-64.
    pub(crate) used: i32,
    /// Block size in bytes (`<= MAX_MEDIUM`).
    pub(crate) block_size: u32,
    /// Total blocks in the page (`<= 4096`; 1 for medium spans).
    pub(crate) capacity: u16,
    /// Byte offset from this slot's descriptor back to the span's head (`i * 64`).
    pub(crate) head_back: u16,
    pub(crate) class: u8,
    pub(crate) span: u8,
    /// Nonzero iff the virgin tail `bump..bump_end` is guaranteed all-zero
    /// (came from fresh OS `mmap` or `MADV_DONTNEED` slots).
    pub(crate) bump_zero: u8,
    /// Waking hysteresis threshold (`1..=32`) while a full small page is
    /// unlinked from its class queue; `0` for queued, medium, and reap pages.
    pub(crate) sleep_wake: u8,
    /// Heap tick at which the page last became empty while kept for reuse.
    pub(crate) idle_since: u64,
    /// Neighbours in the heap's queue for this class (`prev != null` iff queued).
    pub(crate) next: *mut Page,
    pub(crate) prev: *mut Page,
}

impl Page {
    #[inline(always)]
    pub(crate) fn used_count(&self) -> u32 {
        let live = if self.sleep_wake != 0 {
            self.capacity as i32 - self.sleep_wake as i32 + self.used + 1
        } else {
            self.used + 1
        };
        debug_assert!(live >= 0);
        live as u32
    }

    #[inline(always)]
    pub(crate) fn in_queue(&self) -> bool {
        !self.prev.is_null()
    }
}

/// Read-only sentinel page stored in empty `direct` / `queues` slots so the
/// allocation fast path never needs a null-page check before reading `free` /
/// `bump`. Never written after const initialization.
#[repr(transparent)]
struct EmptyPage(Page);

// SAFETY: never mutated; only read through raw pointers.
unsafe impl Sync for EmptyPage {}

static EMPTY_PAGE: EmptyPage = EmptyPage(Page {
    free: ptr::null_mut(),
    bump: ptr::null_mut(),
    bump_end: ptr::null_mut(),
    used: -1,
    block_size: 0,
    capacity: 0,
    head_back: 0,
    class: 0,
    span: 0,
    bump_zero: 0,
    sleep_wake: 0,
    idle_since: 0,
    next: ptr::null_mut(),
    prev: ptr::null_mut(),
});

/// Pointer to the shared read-only empty sentinel page.
#[inline(always)]
pub(crate) const fn empty_page() -> *mut Page {
    (&raw const EMPTY_PAGE.0).cast_mut()
}

/// Whether `page` is the empty sentinel (no live page in the queue).
#[inline(always)]
pub(crate) fn is_empty_page(page: *const Page) -> bool {
    core::ptr::eq(page, &raw const EMPTY_PAGE.0)
}

/// Current transparent huge-page advice state of a 1 MiB segment mapping.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SegAdvice {
    /// Explicitly advised `MADV_NOHUGEPAGE` (4 KiB pages; partial slot purging allowed).
    NoHuge = 0,
    /// Kernel default policy (no `madvise` call: opportunistic 2 MiB THPs on
    /// `THP=always` without `defer+madvise` synchronous compaction stalls).
    Default = 1,
    /// Explicitly advised `MADV_HUGEPAGE`.
    Huge = 2,
}

#[repr(C)]
pub(crate) struct Segment {
    pub(crate) magic: usize,
    pub(crate) next: *mut Segment,
    pub(crate) prev: *mut Segment,
    /// Bit `i` set: slot `i` is in use. Bit 0 (the header) is always set.
    pub(crate) used_slots: u64,
    /// Free slots released in the current purge epoch; their memory may be
    /// resident. A subset of the zero bits of `used_slots`.
    pub(crate) dirty_slots: u64,
    /// Free slots released in an earlier epoch and not yet purged: idle for at
    /// least one whole epoch. Disjoint from `dirty_slots`.
    pub(crate) stale_slots: u64,
    /// Free slots returned to the OS by a purge while the segment was in use.
    pub(crate) purged_slots: u64,
    /// Address of the owning thread record (`ShardAlloc`), or 0 for a segment
    /// of an explicit heap. The owner check on free reads it here, not from
    /// the page descriptor: another thread's free then touches no line the
    /// owner writes on every allocation (a cross-L3 miss per remote free).
    /// A load here once 4K-aliased with stores to page-start blocks and
    /// stalled `lifo_64B` by 30%; re-measured in stage B, it no longer does
    /// (24.8 µs either way).
    pub(crate) owner: *mut (),
    /// Size class of the page each slot belongs to, written when the page is
    /// made. A free without a size reads the class here, on a line the owner
    /// writes only as pages come and go, not from the page descriptor, whose
    /// line is written on every allocation.
    pub(crate) classes: [u8; SLOTS],
    pub(crate) pages: [Page; SLOTS],
    /// Free slots whose memory is guaranteed all-zero (fresh OS `mmap` or
    /// `MADV_DONTNEED` purged). Cleared immediately when a slot is claimed.
    /// Placed after `pages` so `owner`, `classes`, and `pages` offsets stay fixed.
    pub(crate) zeroed_slots: u64,
    /// Current THP advice state of this segment mapping.
    pub(crate) advice: SegAdvice,
    /// Chunk index inside the owning 64 MiB arena (`0..64`), unused when `arena_idx == NO_ARENA`.
    pub(crate) arena_first: u8,
    /// Shared arena index (`NO_ARENA` for direct OS / `Region` segments).
    pub(crate) arena_idx: u16,
}

const _: () = assert!(SLOTS == 64);
const _: () = assert!(core::mem::size_of::<Page>() == 64);
const _: () = assert!(core::mem::offset_of!(Segment, owner) == 56);
const _: () = assert!(core::mem::offset_of!(Segment, pages) == 128);
const _: () = assert!(core::mem::size_of::<Segment>() <= SLOT_SIZE);

/// Byte offset of `Segment::owner` from the segment base.
pub(crate) const OWNER_OFFSET: usize = core::mem::offset_of!(Segment, owner);

/// Byte offset of `Segment::pages` from the segment base.
pub(crate) const PAGES_OFFSET: usize = core::mem::offset_of!(Segment, pages);

/// The segment containing `p`.
#[inline(always)]
pub(crate) fn segment_of(p: *mut u8) -> *mut Segment {
    core::ptr::with_exposed_provenance_mut(p.addr() & !(SEGMENT_SIZE - 1))
}

/// Reads the owner word at `OWNER_OFFSET` from a `SEGMENT_SIZE`-aligned header
/// (either a `Segment` or a `SEGMENT_SIZE`-aligned `LargeHeader`, which places
/// its `owner` field at the exact same offset). Touches only the single pointer
/// word so Miri does not require a full `Segment` allocation when reading a `LargeHeader`.
///
/// # Safety
/// `seg` points to the start of a live `Segment` or `SEGMENT_SIZE`-aligned `LargeHeader`.
#[cfg_attr(loom, allow(dead_code))]
#[inline(always)]
pub(crate) unsafe fn segment_owner(seg: *mut Segment) -> *mut () {
    // SAFETY: caller's contract; both `Segment` and `LargeHeader` initialize `owner` at `OWNER_OFFSET`.
    unsafe { *seg.byte_add(OWNER_OFFSET).cast::<*mut ()>() }
}

/// Slot index of `page` inside its live segment `seg`.
#[inline(always)]
pub(crate) fn page_slot(seg: *mut Segment, page: *mut Page) -> usize {
    let slot = (page.addr() - seg.addr() - PAGES_OFFSET) / core::mem::size_of::<Page>();
    debug_assert!(slot > 0 && slot < SLOTS);
    slot
}

/// Start address of `page`'s first slot, carrying `seg`'s provenance.
///
/// # Safety
/// `page` is a head descriptor inside the live segment `seg`.
#[inline(always)]
pub(crate) unsafe fn page_start(seg: *mut Segment, page: *mut Page) -> *mut u8 {
    // SAFETY: `slot < SLOTS`, so `slot * SLOT_SIZE < SEGMENT_SIZE`.
    unsafe { seg.cast::<u8>().add(page_slot(seg, page) * SLOT_SIZE) }
}

/// The head page of the span containing `p`.
///
/// # Safety
/// `p` points into a slot of the live segment `seg`.
#[inline(always)]
pub(crate) unsafe fn page_of(seg: *mut Segment, p: *mut u8) -> *mut Page {
    let slot = (p.addr() - seg.addr()) / SLOT_SIZE;
    debug_assert!(slot > 0 && slot < SLOTS);
    // SAFETY: `slot < SLOTS` because `p` lies within the 1 MiB segment.
    unsafe {
        let desc = (&raw mut (*seg).pages).cast::<Page>().add(slot);
        let back = (*desc).head_back as usize;
        desc.byte_sub(back)
    }
}

/// The page descriptor of `p` when the caller knows `p` belongs to a
/// single-slot page (`head_back == 0`), avoiding the `head_back` load.
///
/// # Safety
/// `p` points into a single-slot page of the live segment `seg`.
#[inline(always)]
pub(crate) unsafe fn page_of_single(seg: *mut Segment, p: *mut u8) -> *mut Page {
    let slot = (p.addr() - seg.addr()) / SLOT_SIZE;
    debug_assert!(slot > 0 && slot < SLOTS);
    // SAFETY: `slot < SLOTS` because `p` lies within the 1 MiB segment.
    unsafe {
        let desc = (&raw mut (*seg).pages).cast::<Page>().add(slot);
        debug_assert_eq!((*desc).head_back, 0);
        desc
    }
}

/// First slot of a run of `k` free slots, if any. Uses O(log k) bit-doubling
/// (at most 5 shift-ands for any `k <= 32`).
#[inline]
pub(crate) fn find_span(used_slots: u64, k: usize) -> Option<usize> {
    debug_assert!((1..=SLOTS).contains(&k));
    let mut m = !used_slots;
    if k == 1 {
        return (m != 0).then(|| m.trailing_zeros() as usize);
    }
    let mut rem = k - 1;
    let mut step = 1usize;
    while rem > 0 {
        let s = step.min(rem);
        m &= m >> s;
        if m == 0 {
            return None;
        }
        rem -= s;
        step <<= 1;
    }
    Some(m.trailing_zeros() as usize)
}

/// Bit mask for slots `slot..slot + k`.
#[inline]
pub(crate) fn span_mask(slot: usize, k: usize) -> u64 {
    let bits = if k >= 64 { !0 } else { (1u64 << k) - 1 };
    bits << slot
}

/// Calls `f(first, n)` for every maximal run of set bits in `mask`.
#[inline]
pub(crate) fn for_each_run(mut mask: u64, mut f: impl FnMut(usize, usize)) {
    while mask != 0 {
        let first = mask.trailing_zeros() as usize;
        let n = (!(mask >> first)).trailing_zeros() as usize;
        f(first, n);
        mask &= !span_mask(first, n);
    }
}

/// Initializes a fresh, zeroed segment header.
///
/// # Safety
/// `base` is a zeroed, `SEGMENT_SIZE`-aligned mapping of `SEGMENT_SIZE` bytes.
pub(crate) unsafe fn init_segment(base: NonNull<u8>) -> *mut Segment {
    let seg = base.as_ptr().cast::<Segment>();
    let _ = seg.expose_provenance();
    // SAFETY: the header fits in slot 0 of the mapping; zero is a valid value for
    // every other field.
    unsafe {
        (*seg).magic = MAGIC;
        (*seg).used_slots = 1;
        (*seg).next = ptr::null_mut();
        (*seg).prev = ptr::null_mut();
    }
    seg
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec::Vec;

    #[test]
    fn spans() {
        assert_eq!(find_span(1, 1), Some(1));
        assert_eq!(find_span(1, 63), Some(1));
        assert_eq!(find_span(1, 64), None);
        assert_eq!(find_span(0b1011, 2), Some(4));
        assert_eq!(find_span(!0 ^ (0b11 << 62), 2), Some(62));
        assert_eq!(find_span(!0 ^ (1 << 63), 2), None);
        assert_eq!(span_mask(3, 2), 0b11000);
        assert_eq!(span_mask(0, 64), !0);
        // Verify O(log k) bit-doubling matches naive shift-by-1 for all k in 1..=63.
        let masks = [
            1u64,
            0xAAAA_AAAA_AAAA_AAAB,
            0x0000_FFFF_0000_0001,
            0x8000_0000_0001_0001,
            !0u64 ^ (0xFFFF_FFFFu64 << 17),
        ];
        for used in masks {
            for k in 1..=63 {
                let mut naive = !used;
                for _ in 1..k {
                    naive &= naive >> 1;
                }
                let want = (naive != 0).then(|| naive.trailing_zeros() as usize);
                assert_eq!(find_span(used, k), want, "used={used:#x} k={k}");
            }
        }
    }

    #[test]
    fn runs() {
        let mut v = Vec::new();
        for_each_run(0b1110_0110 | 1 << 63, |a, n| v.push((a, n)));
        assert_eq!(v, [(1, 2), (5, 3), (63, 1)]);
        v.clear();
        for_each_run(!0, |a, n| v.push((a, n)));
        assert_eq!(v, [(0, 64)]);
    }
}
