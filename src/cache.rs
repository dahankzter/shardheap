//! Shared lock-free 64 MiB arena pool for [`ShardAlloc`](crate::ShardAlloc)
//! thread heaps.
//!
//! Each arena is a 2 MiB-aligned 64 MiB OS mapping divided into 64 chunks of
//! 1 MiB (`SEGMENT_SIZE`), managed by lock-free `AtomicU64` bitmaps (`used` and
//! `zeroed`). Two arena classes keep tiny multi-thread workloads lean while
//! packing growing workloads densely into shared 2 MiB transparent huge pages:
//!
//! - [`ArenaKind::NoHuge`] (`MADV_NOHUGEPAGE`): serves each thread's 1st
//!   segment (and `HugePages::Never`), so tiny threads touch only 4 KiB pages.
//! - [`ArenaKind::Huge`] (`MADV_HUGEPAGE`): serves each thread's 2nd+ segments
//!   (packing two 1 MiB segments per 2 MiB THP across all threads) and
//!   contiguous `1..=32` MiB large spans (with lock-free in-place growth,
//!   shrinking, and coalescing).
//!
//! Only thread heaps (`!Inner::owner.is_null()`) use this pool; explicit
//! [`LocalHeap`](crate::LocalHeap)s stay completely isolated. Under Miri the
//! process-wide pool is bypassed while unit tests exercise `ArenaPool` directly
//! with small chunk sizes.

use core::ptr::{self, NonNull};
use core::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release};
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicU64, AtomicUsize};

use crate::os;
use crate::segment::{self, SEGMENT_SIZE};

/// Chunks per arena (one per bit of `u64`).
pub(crate) const ARENA_CHUNKS: usize = 64;
/// Maximum contiguous chunks (`32 MiB`) carved from an arena for one large span.
pub(crate) const MAX_ARENA_SPAN: usize = 32;
/// Maximum number of simultaneous 64 MiB arenas (`8 GiB` virtual ceiling);
/// overflow falls back cleanly to direct `os::map_aligned`.
const MAX_ARENAS: usize = 128;
/// Arena alignment (`2 MiB`) so every even/odd chunk pair aligns to a 2 MiB THP
/// and every single chunk aligns to `SEGMENT_SIZE` (`1 MiB`).
#[cfg(not(miri))]
const ARENA_ALIGN: usize = 2 << 20;
/// Idle timeout for unmapping completely empty arenas, in milliseconds.
const ARENA_IDLE_MS: u64 = 1000;
/// Minimum interval between background idle sweeps, in milliseconds.
#[cfg(not(miri))]
const SWEEP_INTERVAL_MS: u64 = 200;

const _: () = assert!(SEGMENT_SIZE == (1 << 20));

/// THP backing class of a shared 64 MiB arena.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ArenaKind {
    /// `MADV_NOHUGEPAGE` (4 KiB pages for each thread's 1st segment).
    NoHuge = 1,
    /// `MADV_HUGEPAGE` (shared 2 MiB THPs for 2nd+ segments and large spans).
    Huge = 2,
}

#[repr(align(64))]
#[cfg_attr(miri, allow(dead_code))]
struct ArenaSlot {
    /// Bit `i` set: chunk `i` is allocated (or temporarily claimed by a sweep).
    /// `!0u64` while inactive/unmapped so lock-free scans never claim from it.
    used: AtomicU64,
    /// Bit `i` set: chunk `i` is guaranteed all-zero (fresh `mmap` or a
    /// successful `os::purge` `MADV_DONTNEED`).
    zeroed: AtomicU64,
    /// Base address of the mapping, or null when inactive.
    base: AtomicPtr<u8>,
    /// `now_ms()` when `used` last dropped to 0.
    idle_since: AtomicU64,
    /// `0` when inactive, else `ArenaKind as u8`.
    kind: AtomicU8,
}

#[cfg_attr(miri, allow(dead_code))]
impl ArenaSlot {
    const fn new() -> Self {
        ArenaSlot {
            used: AtomicU64::new(!0u64),
            zeroed: AtomicU64::new(0),
            base: AtomicPtr::new(ptr::null_mut()),
            idle_since: AtomicU64::new(0),
            kind: AtomicU8::new(0),
        }
    }
}

#[cfg_attr(miri, allow(dead_code))]
struct ArenaPool {
    /// Guards arena creation, `active_hi` updates, sweep selection, and `fork`.
    /// Never taken on lock-free chunk alloc, free, grow, or shrink; never held
    /// across `os::unmap` or `os::purge`.
    locked: AtomicBool,
    /// Upper bound (exclusive) of initialized arena indices in `slots`.
    active_hi: AtomicUsize,
    chunk_size: usize,
    arena_align: usize,
    slots: [ArenaSlot; MAX_ARENAS],
}

#[cfg(not(miri))]
static POOL: ArenaPool = ArenaPool::new(SEGMENT_SIZE, ARENA_ALIGN);
#[cfg(not(miri))]
static LAST_SWEEP_MS: AtomicU64 = AtomicU64::new(0);

#[cfg_attr(miri, allow(dead_code))]
#[inline]
fn wait(spins: &mut u32) {
    if *spins < 64 {
        core::hint::spin_loop();
    } else {
        std::thread::yield_now();
    }
    *spins += 1;
}

#[cfg_attr(miri, allow(dead_code))]
impl ArenaPool {
    const fn new(chunk_size: usize, arena_align: usize) -> Self {
        ArenaPool {
            locked: AtomicBool::new(false),
            active_hi: AtomicUsize::new(0),
            chunk_size,
            arena_align,
            slots: [const { ArenaSlot::new() }; MAX_ARENAS],
        }
    }

    #[inline(always)]
    fn arena_size(&self) -> usize {
        self.chunk_size * ARENA_CHUNKS
    }

    /// Takes the arena registry lock without a guard (for `pthread_atfork`).
    ///
    /// # Safety
    /// Must be paired with [`unlock_raw`].
    unsafe fn lock_raw(&self) {
        let mut spins = 0;
        while self.locked.swap(true, Acquire) {
            wait(&mut spins);
        }
    }

    /// Releases a lock taken with [`lock_raw`].
    ///
    /// # Safety
    /// The lock is held and no guard is alive.
    unsafe fn unlock_raw(&self) {
        self.locked.store(false, Release);
    }

    /// Lock-free claim of `k` contiguous chunks from slot `idx` if it matches `kind`.
    fn try_claim_slot(
        &self,
        idx: usize,
        kind: ArenaKind,
        k: usize,
    ) -> Option<(NonNull<u8>, u16, u8, bool)> {
        let slot = &self.slots[idx];
        let want = kind as u8;
        let mut u = slot.used.load(Acquire);
        loop {
            if u == !0u64 {
                return None;
            }
            if slot.kind.load(Relaxed) != want {
                return None;
            }
            let first = segment::find_span(u, k)?;
            let mask = segment::span_mask(first, k);
            match slot
                .used
                .compare_exchange_weak(u, u | mask, Acquire, Relaxed)
            {
                Ok(_) => {
                    // Re-check `kind` after our Acquire CAS: catches an ABA
                    // `0 -> !0 -> 0` unmap+reinit with a different `ArenaKind`.
                    if slot.kind.load(Relaxed) != want {
                        let prev = slot.used.fetch_and(!mask, Release);
                        if prev == mask {
                            slot.idle_since.store(os::now_ms().max(1), Relaxed);
                        }
                        return None;
                    }
                    if u == 0 {
                        slot.idle_since.store(0, Relaxed);
                    }
                    let base = slot.base.load(Relaxed);
                    let prev_z = slot.zeroed.fetch_and(!mask, Acquire);
                    let all_zero = (prev_z & mask) == mask;
                    // SAFETY: `used` holds `mask` non-zero, pinning this live arena
                    // mapping; `first + k <= ARENA_CHUNKS`.
                    let ptr = unsafe { NonNull::new_unchecked(base.add(first * self.chunk_size)) };
                    return Some((ptr, idx as u16, first as u8, all_zero));
                }
                Err(cur) => u = cur,
            }
        }
    }

    /// Lock-free scan across active arenas, falling back to mapping a fresh
    /// arena under `locked` only when no active arena has `k` contiguous chunks.
    fn alloc_chunks_inner(
        &self,
        kind: ArenaKind,
        k: usize,
    ) -> Option<(NonNull<u8>, u16, u8, bool)> {
        debug_assert!((1..=MAX_ARENA_SPAN).contains(&k));
        let hi = self.active_hi.load(Acquire);
        for idx in 0..hi {
            if let Some(got) = self.try_claim_slot(idx, kind, k) {
                return Some(got);
            }
        }
        self.create_and_alloc(kind, k)
    }

    #[cold]
    #[inline(never)]
    fn create_and_alloc(&self, kind: ArenaKind, k: usize) -> Option<(NonNull<u8>, u16, u8, bool)> {
        // SAFETY: paired with `unlock_raw` before every return (no panics inside).
        unsafe { self.lock_raw() };
        let hi = self.active_hi.load(Relaxed);
        // Re-scan under lock: another thread may have just mapped an arena.
        for idx in 0..hi {
            if let Some(got) = self.try_claim_slot(idx, kind, k) {
                // SAFETY: lock held above.
                unsafe { self.unlock_raw() };
                return Some(got);
            }
        }
        // Find an inactive slot (`base == null` and `used == !0`).
        let free_idx = self
            .slots
            .iter()
            .position(|slot| slot.base.load(Relaxed).is_null());
        let Some(idx) = free_idx else {
            // SAFETY: lock held above.
            unsafe { self.unlock_raw() };
            return None;
        };
        let arena_size = self.arena_size();
        // Hold `locked` across `mmap`+`madvise` (raw async-signal-safe syscalls)
        // so a burst of cold threads shares one fresh 64 MiB arena instead of
        // each mapping its own.
        // SAFETY: nonzero multiple of PAGE; power-of-two alignment >= PAGE.
        let Some(base) = (unsafe { os::map_aligned(arena_size, self.arena_align) }) else {
            // SAFETY: lock held above.
            unsafe { self.unlock_raw() };
            return None;
        };
        // SAFETY: valid fresh mapping of `arena_size` bytes.
        unsafe { os::advise_huge(base, arena_size, kind == ArenaKind::Huge) };

        let init_mask = segment::span_mask(0, k);
        let slot = &self.slots[idx];
        slot.kind.store(kind as u8, Relaxed);
        slot.idle_since.store(0, Relaxed);
        slot.zeroed.store(!init_mask, Relaxed);
        slot.base.store(base.as_ptr(), Relaxed);
        // Publish: `Release` makes `kind`, `zeroed`, and `base` visible to any
        // thread whose `Acquire` load/CAS observes `used != !0`.
        slot.used.store(init_mask, Release);
        if idx + 1 > hi {
            self.active_hi.store(idx + 1, Release);
        }
        // SAFETY: lock held above.
        unsafe { self.unlock_raw() };
        Some((base, idx as u16, 0, true))
    }

    /// Lock-free release of `k` contiguous chunks starting at `first` in `arena_idx`.
    fn free_chunks_at(&self, arena_idx: u16, first: u8, k: usize, now: u64) {
        let idx = arena_idx as usize;
        debug_assert!(idx < MAX_ARENAS && (first as usize) + k <= ARENA_CHUNKS);
        let slot = &self.slots[idx];
        let mask = segment::span_mask(first as usize, k);
        let prev = slot.used.fetch_and(!mask, Release);
        debug_assert_eq!(prev & mask, mask, "double free of arena chunks");
        if prev == mask {
            slot.idle_since.store(now.max(1), Relaxed);
        }
    }

    /// Lock-free in-place growth of `[first..first + k1)` to `[first..first + k2)`.
    fn try_grow_chunks_inner(&self, arena_idx: u16, first: u8, k1: usize, k2: usize) -> bool {
        let idx = arena_idx as usize;
        let first = first as usize;
        debug_assert!(idx < MAX_ARENAS && k2 > k1 && k2 <= MAX_ARENA_SPAN);
        if first + k2 > ARENA_CHUNKS {
            return false;
        }
        let slot = &self.slots[idx];
        let extra = segment::span_mask(first + k1, k2 - k1);
        let mut u = slot.used.load(Acquire);
        loop {
            if u & extra != 0 {
                return false;
            }
            match slot
                .used
                .compare_exchange_weak(u, u | extra, Acquire, Relaxed)
            {
                Ok(_) => {
                    slot.zeroed.fetch_and(!extra, Relaxed);
                    return true;
                }
                Err(cur) => u = cur,
            }
        }
    }

    /// Lock-free in-place shrink of `[first..first + k1)` to `[first..first + k2)`.
    fn shrink_chunks_inner(&self, arena_idx: u16, first: u8, k1: usize, k2: usize) {
        let idx = arena_idx as usize;
        let first = first as usize;
        debug_assert!(idx < MAX_ARENAS && k2 > 0 && k2 < k1 && first + k1 <= ARENA_CHUNKS);
        let slot = &self.slots[idx];
        let tail = segment::span_mask(first + k2, k1 - k2);
        let prev = slot.used.fetch_and(!tail, Release);
        debug_assert_eq!(prev & tail, tail, "shrinking unallocated arena chunks");
    }

    /// Sweeps idle arenas (`force == false`) or purges everything free now
    /// (`force == true`, for `ShardAlloc::trim`). Every `os::unmap` and
    /// `os::purge` runs completely outside `locked`.
    fn sweep_at(&self, now: u64, force: bool) {
        let mut ev_unmap = [ptr::null_mut::<u8>(); MAX_ARENAS];
        let mut ev_len = 0usize;
        let mut to_purge = [(0usize, ptr::null_mut::<u8>(), 0u64); MAX_ARENAS];
        let mut purge_len = 0usize;

        // SAFETY: paired with `unlock_raw` below (no panics inside).
        unsafe { self.lock_raw() };
        let hi = self.active_hi.load(Relaxed);
        for (idx, slot) in self.slots[..hi].iter().enumerate() {
            let u = slot.used.load(Acquire);
            if u == !0u64 {
                continue;
            }
            let idle = slot.idle_since.load(Relaxed);
            if u == 0
                && (force || (idle != 0 && now.saturating_sub(idle) >= ARENA_IDLE_MS))
                && slot
                    .used
                    .compare_exchange(0, !0u64, AcqRel, Relaxed)
                    .is_ok()
            {
                slot.kind.store(0, Relaxed);
                let base = slot.base.swap(ptr::null_mut(), Relaxed);
                ev_unmap[ev_len] = base;
                ev_len += 1;
                continue;
            }
            let z = slot.zeroed.load(Relaxed);
            let free = !u;
            let cand = if !force && slot.kind.load(Relaxed) == ArenaKind::Huge as u8 {
                // In background sweeps on `Huge` arenas, purge only 2 MiB-aligned
                // pairs where both chunks are free and at least one is dirty so
                // live 2 MiB THPs are never split.
                const EVEN: u64 = 0x5555_5555_5555_5555;
                let free_pairs = (free & (free >> 1)) & EVEN;
                let dirty_pairs = ((!z) | ((!z) >> 1)) & EVEN;
                let pairs = free_pairs & dirty_pairs;
                pairs | (pairs << 1)
            } else {
                free & !z
            };
            if cand != 0
                && slot
                    .used
                    .compare_exchange(u, u | cand, Acquire, Relaxed)
                    .is_ok()
            {
                to_purge[purge_len] = (idx, slot.base.load(Relaxed), cand);
                purge_len += 1;
            }
        }
        // SAFETY: lock held above.
        unsafe { self.unlock_raw() };

        let arena_size = self.arena_size();
        for &p in &ev_unmap[..ev_len] {
            // SAFETY: exclusively detached empty arena mapping, outside lock.
            unsafe { os::unmap(NonNull::new_unchecked(p), arena_size, self.arena_align) };
        }
        for &(idx, base, cand) in &to_purge[..purge_len] {
            let mut purged = 0u64;
            segment::for_each_run(cand, |first, n| {
                // SAFETY: `cand` bits are held in `slot.used`, pinning `base` and
                // excluding every allocator from these unused chunks.
                let ok = unsafe {
                    let p = NonNull::new_unchecked(base.add(first * self.chunk_size));
                    os::purge(p, n * self.chunk_size)
                };
                if ok {
                    purged |= segment::span_mask(first, n);
                }
            });
            let slot = &self.slots[idx];
            if purged != 0 {
                slot.zeroed.fetch_or(purged, Release);
            }
            let prev = slot.used.fetch_and(!cand, Release);
            if prev == cand {
                let _ = slot
                    .idle_since
                    .compare_exchange(0, now.max(1), Relaxed, Relaxed);
            }
        }
    }

    #[cfg(test)]
    fn active_stats(&self) -> (usize, usize) {
        let hi = self.active_hi.load(Acquire);
        let mut arenas = 0usize;
        let mut chunks = 0usize;
        for slot in &self.slots[..hi] {
            if !slot.base.load(Acquire).is_null() {
                arenas += 1;
                chunks += slot.used.load(Acquire).count_ones() as usize;
            }
        }
        (arenas, chunks)
    }
}

/// Takes the arena registry lock before `fork`.
///
/// # Safety
/// Must be paired with [`unlock_for_fork`] in parent and child.
#[cfg(all(unix, not(miri)))]
pub(crate) unsafe fn lock_for_fork() {
    // SAFETY: caller's contract.
    unsafe { POOL.lock_raw() }
}

/// Releases the arena registry lock after `fork`.
///
/// # Safety
/// Paired with [`lock_for_fork`].
#[cfg(all(unix, not(miri)))]
pub(crate) unsafe fn unlock_for_fork() {
    // SAFETY: caller's contract.
    unsafe { POOL.unlock_raw() }
}

/// Allocates `k` (`1..=MAX_ARENA_SPAN`) contiguous 1 MiB chunks from a shared
/// 64 MiB arena of `kind`. Returns `(base, arena_idx, first_chunk, all_zero)`.
pub(crate) fn alloc_chunks(kind: ArenaKind, k: usize) -> Option<(NonNull<u8>, u16, u8, bool)> {
    #[cfg(miri)]
    {
        let _ = (kind, k);
        return None;
    }
    #[cfg(not(miri))]
    POOL.alloc_chunks_inner(kind, k)
}

/// Returns `k` contiguous 1 MiB chunks to their shared arena (lock-free).
pub(crate) fn free_chunks(arena_idx: u16, first: u8, k: usize) {
    #[cfg(miri)]
    {
        let _ = (arena_idx, first, k);
    }
    #[cfg(not(miri))]
    POOL.free_chunks_at(arena_idx, first, k, os::now_ms());
}

/// Attempts to extend an arena allocation `[first..first + k1)` in place to
/// `[first..first + k2)` via a single atomic CAS.
pub(crate) fn try_grow_chunks(arena_idx: u16, first: u8, k1: usize, k2: usize) -> bool {
    #[cfg(miri)]
    {
        let _ = (arena_idx, first, k1, k2);
        return false;
    }
    #[cfg(not(miri))]
    POOL.try_grow_chunks_inner(arena_idx, first, k1, k2)
}

/// Releases the trailing chunks `[first + k2..first + k1)` of an arena
/// allocation in place (lock-free).
pub(crate) fn shrink_chunks(arena_idx: u16, first: u8, k1: usize, k2: usize) {
    #[cfg(miri)]
    {
        let _ = (arena_idx, first, k1, k2);
    }
    #[cfg(not(miri))]
    POOL.shrink_chunks_inner(arena_idx, first, k1, k2);
}

/// Rate-limited background sweep: unmaps arenas empty past `ARENA_IDLE_MS` and
/// purges idle chunks (`2 MiB`-aligned pairs for `Huge` arenas) outside lock.
pub(crate) fn maybe_sweep() {
    #[cfg(not(miri))]
    {
        let now = os::now_ms();
        let last = LAST_SWEEP_MS.load(Relaxed);
        if now.wrapping_sub(last) < SWEEP_INTERVAL_MS {
            return;
        }
        if LAST_SWEEP_MS
            .compare_exchange(last, now, Relaxed, Relaxed)
            .is_err()
        {
            return;
        }
        POOL.sweep_at(now, false);
    }
}

/// Unmaps all empty arenas and purges all dirty free chunks immediately
/// (called by `ShardAlloc::trim`).
pub(crate) fn purge_all() {
    #[cfg(not(miri))]
    POOL.sweep_at(os::now_ms(), true);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(not(miri))]
    use crate::{LocalHeap, ShardAlloc};
    #[cfg(not(miri))]
    use core::alloc::{Allocator, Layout};

    #[cfg(not(miri))]
    static CACHE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn arena_pool_alloc_grow_shrink_and_sweep_work_under_miri() {
        // Exercises `ArenaPool` directly (including under Miri) with 4 KiB chunks.
        let pool = ArenaPool::new(os::PAGE, 2 * os::PAGE);
        let (p0, a0, f0, z0) = pool.alloc_chunks_inner(ArenaKind::Huge, 2).unwrap();
        assert_eq!((a0, f0, z0), (0, 0, true));
        // Grow 2 -> 5 chunks in place.
        assert!(pool.try_grow_chunks_inner(a0, f0, 2, 5));
        // Next allocation gets chunk 5 in the same arena, virgin zeroed.
        let (p5, a5, f5, z5) = pool.alloc_chunks_inner(ArenaKind::Huge, 3).unwrap();
        assert_eq!((a5, f5, z5), (a0, 5, true));
        assert_eq!(p5.addr().get(), p0.addr().get() + 5 * os::PAGE);
        // Blocked from growing past chunk 5.
        assert!(!pool.try_grow_chunks_inner(a0, f0, 5, 6));
        // Shrink 5 -> 3 frees chunks 3..5; then 3 -> 4 succeeds in place.
        pool.shrink_chunks_inner(a0, f0, 5, 3);
        assert!(pool.try_grow_chunks_inner(a0, f0, 3, 4));
        // Distinct `ArenaKind::NoHuge` uses a separate arena.
        let (_, a_nh, f_nh, z_nh) = pool.alloc_chunks_inner(ArenaKind::NoHuge, 1).unwrap();
        assert_ne!(a_nh, a0);
        assert_eq!((f_nh, z_nh), (0, true));

        // Reusing a freed chunk without purge reports `all_zero == false`.
        pool.free_chunks_at(a0, f0, 4, 100);
        let (p_reuse, a_r, f_r, z_r) = pool.alloc_chunks_inner(ArenaKind::Huge, 2).unwrap();
        assert_eq!((p_reuse, a_r, f_r, z_r), (p0, a0, 0, false));

        // Free everything and verify TTL sweep unmaps empty arenas.
        pool.free_chunks_at(a_r, f_r, 2, 100);
        pool.free_chunks_at(a5, f5, 3, 100);
        pool.free_chunks_at(a_nh, f_nh, 1, 200);
        assert_eq!(pool.active_stats(), (2, 0));

        pool.sweep_at(100 + ARENA_IDLE_MS - 1, false);
        assert_eq!(pool.active_stats().0, 2);
        pool.sweep_at(100 + ARENA_IDLE_MS, false);
        assert_eq!(pool.active_stats().0, 1, "arena 0 expired, arena 1 kept");
        pool.sweep_at(200 + ARENA_IDLE_MS, false);
        assert_eq!(pool.active_stats(), (0, 0));
    }

    #[cfg(all(target_os = "linux", not(miri)))]
    #[test]
    fn arena_sweep_unmaps_expired_and_purges_huge_pairs() {
        let _s = crate::shard::tests::serial();
        let pool = ArenaPool::new(os::PAGE, 2 * os::PAGE);
        let (p0, a0, f0, z0) = pool.alloc_chunks_inner(ArenaKind::Huge, 2).unwrap();
        assert!(z0);
        // Dirty both chunks and keep chunk 2 live so arena stays alive.
        // SAFETY: `p0` covers 2 * PAGE bytes.
        unsafe { ptr::write_bytes(p0.as_ptr(), 0x5A, 2 * os::PAGE) };
        let (_, a2, f2, _) = pool.alloc_chunks_inner(ArenaKind::Huge, 1).unwrap();
        assert_eq!((a2, f2), (a0, 2));
        pool.free_chunks_at(a0, f0, 2, 10);
        // Background sweep purges the aligned pair `(0, 1)` and sets `zeroed`.
        pool.sweep_at(100, false);
        let (p_again, _, f_again, z_again) = pool.alloc_chunks_inner(ArenaKind::Huge, 2).unwrap();
        assert_eq!((p_again, f_again, z_again), (p0, 0, true));
        // SAFETY: `p_again` covers 2 * PAGE bytes, purged zero.
        let bytes = unsafe { core::slice::from_raw_parts(p_again.as_ptr(), 2 * os::PAGE) };
        assert!(bytes.iter().all(|&b| b == 0));

        // Release everything and force-purge: VMA must be unmapped (`mincore` ENOMEM).
        pool.free_chunks_at(a0, 0, 2, 200);
        pool.free_chunks_at(a2, f2, 1, 200);
        pool.sweep_at(200, true);
        assert_eq!(pool.active_stats(), (0, 0));
        // Retry if an unrelated parallel test thread `mmap`s into the just-freed VA
        // gap between `munmap` inside `sweep_at` and the `mincore` probe.
        let mut probe = p0;
        let mut unmapped = false;
        for attempt in 0..8 {
            if attempt > 0 {
                let (p, a, f, _) = pool.alloc_chunks_inner(ArenaKind::Huge, 1).unwrap();
                pool.free_chunks_at(a, f, 1, 200 + attempt as u64);
                pool.sweep_at(200 + attempt as u64, true);
                assert_eq!(pool.active_stats(), (0, 0));
                probe = p;
            }
            let mut vec = [0u8; 1];
            // SAFETY: probing an address with `mincore` is defined to return -1/ENOMEM when unmapped.
            let rc = unsafe { libc::mincore(probe.as_ptr().cast(), os::PAGE, vec.as_mut_ptr()) };
            if rc == -1 {
                // SAFETY: thread-local errno.
                assert_eq!(unsafe { *libc::__errno_location() }, libc::ENOMEM);
                unmapped = true;
                break;
            }
        }
        assert!(unmapped, "evicted arena must be unmapped");
    }

    #[cfg(not(miri))]
    #[test]
    fn local_heap_is_isolated_from_global_cache() {
        let _s = crate::shard::tests::serial();
        let _g = CACHE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        purge_all();
        let before = POOL.active_stats();
        let heap = LocalHeap::new();
        let l_small = Layout::new::<[u8; 64]>();
        let l_large = Layout::from_size_align(3 << 20, 8).unwrap();
        let s = heap.allocate(l_small).unwrap().cast::<u8>();
        let b = heap.allocate(l_large).unwrap().cast::<u8>();
        // SAFETY: allocated above from `heap`.
        unsafe {
            heap.deallocate(s, l_small);
            heap.deallocate(b, l_large);
        }
        heap.trim();
        drop(heap);
        assert_eq!(
            POOL.active_stats(),
            before,
            "LocalHeap must never touch shared arena pool"
        );
    }

    #[cfg(not(miri))]
    #[test]
    fn multithreaded_segment_and_large_churn() {
        let _s = crate::shard::tests::serial();
        let _g = CACHE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let threads: Vec<_> = (0..8)
            .map(|t| {
                std::thread::spawn(move || {
                    let a = ShardAlloc::new();
                    for r in 0..16u8 {
                        let tag = (t as u8).wrapping_mul(17).wrapping_add(r);
                        let l_big =
                            Layout::from_size_align((1 + (r as usize % 5)) << 20, 16).unwrap();
                        let b = a.allocate(l_big).unwrap();
                        // SAFETY: newly allocated block of `b.len()` bytes.
                        unsafe {
                            let p = b.as_ptr().cast::<u8>();
                            *p = tag;
                            *p.add(l_big.size() - 1) = tag ^ 0x55;
                            assert_eq!(*p, tag);
                            assert_eq!(*p.add(l_big.size() - 1), tag ^ 0x55);
                            a.deallocate(b.cast(), l_big);
                        }
                        let mut v: Vec<u8, ShardAlloc> = Vec::with_capacity_in(512 << 10, a);
                        v.resize(512 << 10, tag);
                        assert_eq!(v[0], tag);
                        assert_eq!(v[(512 << 10) - 1], tag);
                        drop(v);
                    }
                })
            })
            .collect();
        for th in threads {
            th.join().unwrap();
        }
        ShardAlloc::trim();
    }
}
