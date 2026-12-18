//! [`ShardAlloc`]: an allocator handle for the current thread's own heap.
//!
//! Every thread that uses `ShardAlloc` gets a *record*: heap state at a stable
//! address, mapped from the OS (not from the global allocator) and never freed,
//! so a block's owner stamp always names a valid record. Records are linked into
//! a static registry, and a const thread-local points at the current thread's.
//!
//! A block freed by another thread is a message to its owner: the freeing
//! thread batches messages per destination (`BatchCache`) and pushes each batch
//! onto the owner's inbox with one compare-and-swap; the owner frees them as
//! its own on its slow path. When a thread exits, its record is parked in a
//! pool, still receiving messages, and a thread that starts later adopts it.

use core::alloc::{AllocError, Allocator, GlobalAlloc, Layout};
use core::cell::{Cell, UnsafeCell};
use core::ptr::{self, NonNull};
use core::sync::atomic::Ordering::Relaxed;
use core::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};

use crate::heap::{self, HugePages, Inner, MsgLink, RemoteBatch, Stats};
use crate::os::{self, PAGE};
use crate::remote::{Msg, Pool, Remote, StackTransport, Transport};

/// Per-thread cache of free [`RemoteBatch`] slabs (bulk refilled/returned from
/// [`crate::cache`] to avoid per-slab shard lock traffic). Owner-thread only.
struct LocalBatches {
    head: *mut RemoteBatch,
    count: usize,
}

impl LocalBatches {
    const fn new() -> Self {
        LocalBatches {
            head: ptr::null_mut(),
            count: 0,
        }
    }

    #[inline(always)]
    fn pop(&mut self, hint: usize) -> *mut RemoteBatch {
        if !self.head.is_null() {
            let b = self.head;
            // SAFETY: slabs in `self.head` are live and exclusively owned here.
            self.head = unsafe { (*b).next.cast() };
            self.count -= 1;
            return b;
        }
        self.refill(hint)
    }

    #[cold]
    #[inline(never)]
    fn refill(&mut self, hint: usize) -> *mut RemoteBatch {
        let (head, taken) = crate::cache::pop_batch_bulk(hint, crate::cache::BATCH_BULK);
        if taken == 0 {
            return ptr::null_mut();
        }
        // SAFETY: `head` heads a valid chain of `taken >= 1` slabs.
        self.head = unsafe { (*head).next.cast() };
        self.count = taken - 1;
        head
    }

    #[inline(always)]
    fn push(&mut self, b: *mut RemoteBatch, hint: usize) {
        // SAFETY: `b` is a live slab exclusively owned here.
        unsafe { (*b).next = self.head.cast() };
        self.head = b;
        self.count += 1;
        if self.count >= crate::cache::LOCAL_BATCH_CAP {
            self.spill_bulk(hint);
        }
    }

    #[cold]
    #[inline(never)]
    fn spill_bulk(&mut self, hint: usize) {
        let want = crate::cache::BATCH_BULK.min(self.count);
        if want == 0 {
            return;
        }
        let head = self.head;
        let mut tail = head;
        // SAFETY: `self.head` holds at least `want` live slabs.
        unsafe {
            for _ in 1..want {
                tail = (*tail).next.cast();
            }
            self.head = (*tail).next.cast();
            (*tail).next = ptr::null_mut();
            self.count -= want;
            crate::cache::push_batch_bulk(hint, head, tail, want);
        }
    }

    /// Detaches the entire cached slab chain without taking any locks.
    fn detach_all(&mut self) -> (*mut RemoteBatch, *mut RemoteBatch, usize) {
        let count = self.count;
        if count == 0 {
            debug_assert!(self.head.is_null());
            return (ptr::null_mut(), ptr::null_mut(), 0);
        }
        let head = self.head;
        let mut tail = head;
        // SAFETY: `self.head` holds `count` live slabs.
        unsafe {
            while !(*tail).next.is_null() {
                tail = (*tail).next.cast();
            }
        }
        self.head = ptr::null_mut();
        self.count = 0;
        (head, tail, count)
    }

    /// Returns all cached slabs to `BATCH_POOL` (must be called unlocked).
    fn release_all(&mut self, hint: usize) {
        let (head, tail, count) = self.detach_all();
        if count > 0 {
            // SAFETY: valid chain of `count` slabs from `BATCH_POOL`.
            unsafe { crate::cache::push_batch_bulk(hint, head, tail, count) };
        }
    }
}

/// Shard hint into `BATCH_POOL` derived from a record's 16 KiB-spaced address.
#[inline(always)]
fn shard_hint(r: *mut Record) -> usize {
    let x = r.addr() >> 14;
    x ^ (x >> 5)
}

/// A thread's heap, at an address that stays valid for the life of the process.
/// `repr(C)` with the heap first, so a record's address is its heap's address
/// (`UnsafeCell` is `repr(transparent)`): the thread-local value is the owner
/// stamp itself.
#[repr(C)]
pub(crate) struct Record {
    inner: UnsafeCell<Inner>,
    /// Inbox and state, shared with other threads.
    remote: Remote,
    /// Frees this thread sends to other heaps, batched by destination.
    /// Owner-thread only.
    batch: UnsafeCell<BatchCache>,
    /// Messages taken from the inbox but not freed yet (bounded drains).
    /// Owner-thread only.
    remainder: Cell<Msg>,
    /// Free `RemoteBatch` slabs cached locally for reuse or bulk return.
    /// Owner-thread only.
    local_batches: UnsafeCell<LocalBatches>,
    /// Next record in `RECORDS`.
    next: *mut Record,
    /// Parked, empty, and counted in `WARM`: it kept memory for the thread
    /// that adopts it. Under the pool lock only.
    warm: Cell<bool>,
}

impl Record {
    const fn new(inner: Inner) -> Record {
        Record {
            inner: UnsafeCell::new(inner),
            remote: Remote::new(),
            batch: UnsafeCell::new(BatchCache::new()),
            remainder: Cell::new(ptr::null_mut()),
            local_batches: UnsafeCell::new(LocalBatches::new()),
            next: ptr::null_mut(),
            warm: Cell::new(false),
        }
    }
}

/// Direct-mapped destinations a thread batches remote frees for at once.
const BATCH_SLOTS: usize = 128;
/// Per-slot byte budget in 16-byte units (`510 * 16 = 8160` = `127.5 KiB`):
/// exact multiple of one full `RemoteBatch` (`510` ptrs) for every power-of-two
/// small size `16..=256 B`, avoiding tiny trailing partial slabs on flush.
const SLOT_FLUSH_UNITS: u16 = 8160;
/// Total remote-free budget across all slots (in 16-byte units: 512 KiB).
const BATCH_BUDGET_UNITS: usize = (512usize << 10) >> 4;
/// Maximum simultaneously open out-of-band `RemoteBatch` slabs per thread
/// (bounds 64x64 all-to-all open slab RSS to <= 2 MiB; overflow falls back
/// cleanly to `group_msg`).
const MAX_OPEN_BATCHES: u16 = 8;

const _: () = assert!(SLOT_FLUSH_UNITS == (heap::REMOTE_BATCH_CAP * 16) as u16);
const _: () = assert!(BATCH_BUDGET_UNITS == 32768);
/// Message-weight budget a slow-path drain processes at most (`RemoteBatch` =
/// `1 + (count >> 5)`, other messages = 1); the rest waits in `remainder`.
const DRAIN_LIMIT: usize = 256;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Slot {
    /// Owner of the batched blocks; null for a free slot.
    dest: *mut Record,
    /// Messages ready to send, newest first.
    head: Msg,
    tail: Msg,
    /// Fallback open group: small blocks of one page (`group_key`), chained from
    /// `first` to `last`, `count` of them (0: none open). Used only when
    /// `MAX_OPEN_BATCHES` is reached or `BATCH_POOL` is empty at `MAX_SLABS`.
    first: *mut u8,
    last: *mut u8,
    /// Open out-of-band `RemoteBatch` slab (null: none open).
    batch: *mut RemoteBatch,
    /// `group_key` of the open fallback group.
    key: usize,
    /// Blocks in the open fallback group (<= 4096).
    count: u16,
    /// Entries written into `batch` (`1..=REMOTE_BATCH_CAP` when `!batch.is_null()`).
    batch_len: u16,
    _pad: u16,
    /// Buffered size of this slot in 16-byte units (saturating).
    units: u16,
}

const _: () = assert!(size_of::<Slot>() == 64);

const NO_SLOT: Slot = Slot {
    dest: ptr::null_mut(),
    head: ptr::null_mut(),
    tail: ptr::null_mut(),
    first: ptr::null_mut(),
    last: ptr::null_mut(),
    batch: ptr::null_mut(),
    key: 0,
    count: 0,
    batch_len: 0,
    _pad: 0,
    units: 0,
};

impl Slot {
    /// Queues message `m` to send.
    ///
    /// # Safety
    /// `m` is a live message owned by the caller, in no list.
    unsafe fn push(&mut self, m: Msg) {
        // SAFETY: caller's contract.
        unsafe { <MsgLink as crate::remote::Link>::set_next(m, self.head) };
        if self.head.is_null() {
            self.tail = m;
        }
        self.head = m;
    }

    /// Turns the open fallback group, if any, into one message and queues it.
    ///
    /// # Safety
    /// The group's blocks are owned by the caller.
    unsafe fn close(&mut self) {
        if self.count != 0 {
            // SAFETY: caller's contract; the chain is well formed by `append_fallback`.
            unsafe { self.push(heap::group_msg(self.first, self.last, self.count as usize)) };
            self.count = 0;
        }
    }

    /// Turns the open `RemoteBatch`, if any, into a `BATCH_MSG` and queues it.
    /// Returns `true` if an open batch was closed.
    ///
    /// # Safety
    /// The batch slab and the blocks it lists are owned by the caller.
    unsafe fn close_batch(&mut self) -> bool {
        if !self.batch.is_null() {
            debug_assert!(
                self.batch_len > 0 && (self.batch_len as usize) <= heap::REMOTE_BATCH_CAP
            );
            let b = self.batch;
            // SAFETY: caller's contract; `batch_len` entries are written.
            unsafe {
                (*b).count = self.batch_len as usize;
                self.push(heap::batch_msg(b));
            }
            self.batch = ptr::null_mut();
            self.batch_len = 0;
            return true;
        }
        false
    }
}

/// A thread's outgoing remote frees: direct-mapped 128-slot hash table keyed by
/// destination heap, with a 128-bit mask of occupied slots so `flush_all` touches
/// only live destinations. Small blocks travel in out-of-band 4 KiB [`RemoteBatch`]
/// pointer arrays so the freeing thread never dirties the freed objects' cache
/// lines; overflow past `MAX_OPEN_BATCHES` or `MAX_BATCH_SLABS` falls back
/// seamlessly to `group_msg`.
struct BatchCache {
    slots: [Slot; BATCH_SLOTS],
    /// Bit `i` set (`occupied[i >> 6] & (1 << (i & 63))`): `slots[i]` has a live destination.
    occupied: [u64; BATCH_SLOTS / 64],
    /// Total buffered size across all slots, in 16-byte units.
    units: usize,
    /// Number of slots currently holding an open `RemoteBatch` (`<= MAX_OPEN_BATCHES`).
    open_batches: u16,
}

impl BatchCache {
    const fn new() -> BatchCache {
        BatchCache {
            slots: [NO_SLOT; BATCH_SLOTS],
            occupied: [0; BATCH_SLOTS / 64],
            units: 0,
            open_batches: 0,
        }
    }

    #[inline(always)]
    fn has_occupied(&self) -> bool {
        (self.occupied[0] | self.occupied[1]) != 0
    }

    #[inline(always)]
    fn slot_index(dest: *mut Record) -> usize {
        // Records are PAGE-aligned mappings of `RECORD_MAP_SIZE` (16 KiB) bytes,
        // so distinct records are at least 16 KiB apart; shifting right by 14
        // maps contiguous mappings cleanly across the 128 slots.
        let x = dest.addr() >> 14;
        (x ^ (x >> 7)) & (BATCH_SLOTS - 1)
    }

    /// Accounts `bytes` in slot `i` and total budget, returning `0` if no flush
    /// is needed, `1` if slot `i` reached `SLOT_FLUSH_UNITS`, or `2` if total
    /// buffered units exceeded `BATCH_BUDGET_UNITS`.
    #[inline(always)]
    fn add_units(&mut self, i: usize, bytes: usize) -> u8 {
        let s = &mut self.slots[i];
        let add_u = ((bytes + 15) >> 4).min(u16::MAX as usize) as u16;
        let prev_u = s.units;
        let next_u = prev_u.saturating_add(add_u);
        s.units = next_u;
        self.units += (next_u - prev_u) as usize;
        if next_u >= SLOT_FLUSH_UNITS {
            1
        } else if self.units > BATCH_BUDGET_UNITS {
            2
        } else {
            0
        }
    }

    /// Appends `m` to slot `i` without using an out-of-band `RemoteBatch`:
    /// large and medium blocks queue directly, small blocks chain into the
    /// fallback `group_msg`.
    ///
    /// # Safety
    /// `m` is a live message for a block of `self.slots[i].dest`, owned by the caller.
    unsafe fn append_fallback(&mut self, i: usize, m: Msg, bytes: usize) -> u8 {
        let s = &mut self.slots[i];
        // SAFETY: caller's contract.
        unsafe {
            match heap::group_key(m) {
                Some(_) if bytes > crate::class::MAX_SMALL => s.push(m),
                Some(k) if s.count != 0 && s.key == k => {
                    *s.last.cast::<*mut u8>() = m;
                    s.last = m;
                    s.count += 1;
                }
                Some(k) => {
                    s.close();
                    *m.cast::<*mut u8>() = ptr::null_mut();
                    (s.first, s.last, s.key, s.count) = (m, m, k, 1);
                }
                None => s.push(m),
            }
        }
        self.add_units(i, bytes)
    }

    /// Flushes the fullest open `RemoteBatch` slot other than `except` to free
    /// an open-batch budget slot without falling back to intrusive `group_msg`.
    ///
    /// # Safety
    /// All occupied slots' messages are owned by this thread.
    #[cold]
    #[inline(never)]
    unsafe fn evict_fullest_open_batch(&mut self, except: usize) {
        let mut best_idx = BATCH_SLOTS;
        let mut best_len = 0u16;
        for word in 0..self.occupied.len() {
            let mut mask = self.occupied[word];
            let base = word * 64;
            while mask != 0 {
                let j = base + mask.trailing_zeros() as usize;
                mask &= mask - 1;
                if j != except && !self.slots[j].batch.is_null() {
                    let len = self.slots[j].batch_len;
                    if best_idx == BATCH_SLOTS || len > best_len {
                        best_idx = j;
                        best_len = len;
                    }
                }
            }
        }
        if best_idx < BATCH_SLOTS {
            // SAFETY: caller's contract.
            unsafe { self.flush_slot(best_idx) };
        }
    }

    /// Appends small block `m` to slot `i` when `slots[i].batch` is currently
    /// null: opens a fresh `RemoteBatch` from `local`/`BATCH_POOL` (evicting
    /// the fullest stale open-batch slot if already at `MAX_OPEN_BATCHES`), and
    /// falls back to `group_msg` only if `BATCH_POOL` is empty at `MAX_BATCH_SLABS`.
    ///
    /// # Safety
    /// `m` is a live small-block message (`<= MAX_SMALL`) for `self.slots[i].dest`.
    unsafe fn open_or_fallback(
        &mut self,
        local: &mut LocalBatches,
        hint: usize,
        i: usize,
        m: Msg,
        bytes: usize,
    ) -> u8 {
        debug_assert!(self.slots[i].batch.is_null());
        if self.slots[i].count == 0 {
            if self.open_batches >= MAX_OPEN_BATCHES {
                // SAFETY: caller's contract.
                unsafe { self.evict_fullest_open_batch(i) };
            }
            if self.open_batches < MAX_OPEN_BATCHES {
                let b = local.pop(hint);
                if !b.is_null() {
                    // SAFETY: `b` is a live slab owned exclusively here.
                    unsafe { *(*b).ptrs.as_mut_ptr() = m };
                    self.slots[i].batch = b;
                    self.slots[i].batch_len = 1;
                    self.open_batches += 1;
                    return self.add_units(i, bytes);
                }
            }
        }
        // SAFETY: caller's contract.
        unsafe { self.append_fallback(i, m, bytes) }
    }

    /// Adds message `m` (of a `bytes`-byte block) for `dest` using `local` for
    /// `RemoteBatch` slabs; flushes the slot (or all slots if over budget) when
    /// full, returning whether a flush happened.
    ///
    /// # Safety
    /// `m` is a live message for a block of `dest`, owned by the caller.
    unsafe fn add(
        &mut self,
        local: &mut LocalBatches,
        hint: usize,
        dest: *mut Record,
        m: Msg,
        bytes: usize,
    ) -> bool {
        let i = Self::slot_index(dest);
        let cur_dest = self.slots[i].dest;
        if cur_dest != dest {
            if !cur_dest.is_null() {
                // SAFETY: the colliding slot's messages are this thread's to send.
                unsafe { self.flush_slot(i) };
            }
            self.slots[i].dest = dest;
            self.occupied[i >> 6] |= 1u64 << (i & 63);
        }
        // SAFETY: caller's contract; slot `i` now targets `dest`.
        let flush = unsafe {
            if (m.addr() & heap::LARGE_MSG) != 0 || bytes > crate::class::MAX_SMALL {
                self.append_fallback(i, m, bytes)
            } else if !self.slots[i].batch.is_null() {
                let s = &mut self.slots[i];
                let len = s.batch_len as usize;
                *(*s.batch).ptrs.as_mut_ptr().add(len) = m;
                let next_len = len + 1;
                s.batch_len = next_len as u16;
                if next_len == heap::REMOTE_BATCH_CAP && s.close_batch() {
                    self.open_batches -= 1;
                }
                self.add_units(i, bytes)
            } else {
                self.open_or_fallback(local, hint, i, m, bytes)
            }
        };
        match flush {
            1 => {
                // SAFETY: this thread owns slot `i`.
                unsafe { self.flush_slot(i) };
                true
            }
            2 => {
                // SAFETY: this thread owns all slots.
                unsafe { self.flush_all() };
                true
            }
            _ => false,
        }
    }

    /// Sends slot `i`'s batch to its destination and frees the slot.
    ///
    /// # Safety
    /// The slot's messages are owned by this thread.
    #[cold]
    #[inline(never)]
    unsafe fn flush_slot(&mut self, i: usize) {
        // SAFETY: caller's contract.
        unsafe {
            self.slots[i].close();
            if self.slots[i].close_batch() {
                self.open_batches -= 1;
            }
        }
        let s = self.slots[i];
        self.units = self.units.saturating_sub(s.units as usize);
        self.occupied[i >> 6] &= !(1u64 << (i & 63));
        self.slots[i] = NO_SLOT;
        if !s.head.is_null() {
            // SAFETY: records are never freed; the batch is a well-formed list.
            let parked =
                unsafe { StackTransport::send::<MsgLink>(&(*s.dest).remote, s.head, s.tail) };
            if parked {
                drain_parked(s.dest);
            }
        }
    }

    /// Sends every occupied batch.
    ///
    /// # Safety
    /// As `flush_slot`.
    #[cold]
    #[inline(never)]
    unsafe fn flush_all(&mut self) {
        for word in 0..self.occupied.len() {
            let mut m = self.occupied[word];
            let base = word * 64;
            while m != 0 {
                let i = base + m.trailing_zeros() as usize;
                m &= m - 1;
                // SAFETY: caller's contract.
                unsafe { self.flush_slot(i) };
            }
        }
        self.occupied = [0; BATCH_SLOTS / 64];
        self.units = 0;
        debug_assert_eq!(self.open_batches, 0);
    }
}

/// Parked heaps that keep memory once empty: a thread that adopts one reuses
/// its segment instead of mapping and faulting in a fresh one. Each holds at
/// most one empty segment; beyond this many, an emptied parked heap gives its
/// segments back to the global cache (or OS under Loom/Miri).
const WARM_HEAPS: usize = 8;

/// Parked records with `warm` set. Changed under the pool lock only.
static WARM: AtomicUsize = AtomicUsize::new(0);

/// Whether the parked record `r` is warm. Under the pool lock.
fn warm(r: *mut Record) -> bool {
    // SAFETY: records are never freed; caller holds the pool lock.
    unsafe { (*r).warm.get() }
}

/// Uncounts `r` as warm: it was adopted, detached, or holds blocks again.
/// Under the pool lock.
fn unwarm(r: *mut Record) {
    if warm(r) {
        // SAFETY: as `warm`.
        unsafe { (*r).warm.set(false) };
        WARM.fetch_sub(1, Relaxed);
    }
}

/// Releases an empty segment detached under `POOL.lock()` after dropping the lock.
///
/// # Safety
/// `base` is an unmarked, unused `SEGMENT_SIZE`-aligned mapping (either carved
/// from shared arena `arena_idx` at chunk `arena_first`, or a direct OS mapping
/// when `arena_idx == NO_ARENA`).
unsafe fn push_detached_segment(base: NonNull<u8>, arena_idx: u16, arena_first: u8) {
    #[cfg(not(loom))]
    if arena_idx != crate::segment::NO_ARENA {
        crate::cache::free_chunks(arena_idx, arena_first, 1);
        return;
    }
    #[cfg(loom)]
    let _ = (arena_idx, arena_first);
    // SAFETY: direct OS segment mapping, caller's contract.
    unsafe {
        os::unmap(
            base,
            crate::segment::SEGMENT_SIZE,
            crate::segment::SEGMENT_SIZE,
        )
    };
}

/// Updates `r`'s warm state under `POOL.lock()` with zero syscalls and zero
/// nested locks. If `r` is empty and the `WARM_HEAPS` cap was reached while
/// unlocked, detaches its single remaining empty segment for the caller to
/// release after dropping `POOL.lock()`.
///
/// # Safety
/// `r` is parked, caches were already released unlocked (at most 1 empty segment
/// remains), and the caller holds `POOL.lock()`.
unsafe fn settle_locked_no_syscalls(r: *mut Record) -> Option<(NonNull<u8>, u16, u8)> {
    // SAFETY: caller's contract: a parked record is touched only under the pool lock.
    unsafe {
        let h = &mut *(*r).inner.get();
        if h.has_live_blocks() {
            unwarm(r);
            return None;
        }
        if !warm(r) {
            if WARM.load(Relaxed) < WARM_HEAPS {
                (*r).warm.set(true);
                WARM.fetch_add(1, Relaxed);
            } else {
                return h.detach_one_empty_segment();
            }
        }
        None
    }
}

/// Releases non-essential caches on `r` completely unlocked (while exclusively
/// owned by the current thread, either during exit or while detached from `POOL`).
/// Keeps at most 1 empty segment when empty and under the `WARM_HEAPS` cap;
/// releases all empty segments (and `large_cache` / kept pages) even when live
/// blocks remain so exiting threads never trap memory in parked records.
///
/// # Safety
/// `r` is exclusively owned by this thread (`ACTIVE`, not in `POOL`).
unsafe fn release_caches_unlocked(r: *mut Record) {
    // SAFETY: caller's contract.
    unsafe {
        (*(*r).local_batches.get()).release_all(shard_hint(r));
        let h = &mut *(*r).inner.get();
        h.release_kept_pages(0);
        h.release_idle_reap_page();
        h.evict_large_cache(0);
        let keep = if !h.has_live_blocks() && WARM.load(Relaxed) < WARM_HEAPS {
            1
        } else {
            0
        };
        h.release_empty_segments(keep);
    }
}

/// Parks `r` and drains any racing mail without ever holding `POOL.lock()`
/// across `drain_all`, `madvise`, `munmap`, or `cache.rs`.
///
/// # Safety
/// `r` is exclusively owned by this thread (`ACTIVE`, not in `POOL`).
unsafe fn park_and_drain_unlocked(r: *mut Record) {
    // SAFETY: caller's contract; `POOL.lock()` only guards the pool list,
    // `state` transitions, and `warm` accounting.
    unsafe {
        loop {
            drain_all(r);
            release_caches_unlocked(r);
            let detached;
            let retry;
            {
                let mut g = POOL.lock();
                // SeqCst store PARKED, then SeqCst inbox swap: a sender pushing
                // before `park` is observed and taken here (zero frees/syscalls
                // under lock); a sender pushing after `park` observes `PARKED`
                // and calls `drain_parked`.
                g.park(remote_of(r));
                let mail = StackTransport::receive(&(*r).remote);
                if !mail.is_null() {
                    debug_assert!((*r).remainder.get().is_null());
                    (*r).remainder.set(mail);
                    let popped = g.pop_where(|rm| rm == remote_of(r)).is_some();
                    debug_assert!(popped);
                    detached = None;
                    retry = true;
                } else {
                    detached = settle_locked_no_syscalls(r);
                    retry = false;
                }
            }
            if let Some((base, arena_idx, arena_first)) = detached {
                push_detached_segment(base, arena_idx, arena_first);
            }
            if !retry {
                return;
            }
        }
    }
}

/// A batch reached a parked heap: detach it under a brief `POOL.lock()`, drain
/// and release caches completely unlocked, then re-park via the SeqCst handshake.
/// Zero syscalls or message-draining ever happen while holding `POOL.lock()`.
fn drain_parked(dest: *mut Record) {
    let detached = {
        let mut g = POOL.lock();
        let got = g.pop_where(|rm| rm == remote_of(dest)).is_some();
        if got {
            unwarm(dest);
        }
        got
    };
    if !detached {
        // Either adopted (its new active owner will drain it) or already
        // detached by another drainer whose `drain_all` / SeqCst re-check sees
        // our batch.
        return;
    }
    // SAFETY: `dest` was popped from `POOL` (`state == ACTIVE`) so this thread
    // has exclusive access until `park_and_drain_unlocked` re-parks it.
    unsafe { park_and_drain_unlocked(dest) };
}

/// Frees up to `limit` messages sent to `r`: the remainder of the last drain
/// first, then the inbox. What is left waits in the remainder.
///
/// # Safety
/// `r` is the current thread's record, with no reference to its heap in use.
unsafe fn drain(r: *mut Record, limit: usize) {
    // SAFETY: caller's contract.
    unsafe { drain_into(r, &mut *(*r).inner.get(), limit) };
}

/// `drain` with the heap already borrowed: `h` is `r`'s heap.
///
/// # Safety
/// `r` is the current thread's record and `h` its heap.
unsafe fn drain_into(r: *mut Record, h: &mut Inner, limit: usize) -> bool {
    // SAFETY: caller's contract: owner-only fields; `h` frees its own blocks.
    unsafe {
        let mut m = (*r).remainder.get();
        if m.is_null() {
            m = StackTransport::receive(&(*r).remote);
        }
        if m.is_null() {
            return false;
        }
        let local = &mut *(*r).local_batches.get();
        let hint = shard_hint(r);
        let mut n = 0usize;
        while !m.is_null() && n < limit {
            let next = <MsgLink as crate::remote::Link>::next(m);
            if heap::is_batch_msg(m) {
                let b = heap::untag_batch_msg(m);
                let weight = 1 + ((*b).count >> 5);
                h.free_remote_batch(b);
                local.push(b, hint);
                if limit != usize::MAX {
                    n = n.saturating_add(weight);
                }
            } else {
                h.free_msg(m);
                if limit != usize::MAX {
                    n += 1;
                }
            }
            m = next;
        }
        (*r).remainder.set(m);
        true
    }
}

/// Allocation after this thread's record was parked: from a parked record,
/// under the pool lock (a new one, parked at once, if the pool is empty).
#[cold]
#[inline(never)]
fn torn_allocate(layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
    // Register fork handlers outside `POOL.lock()` to avoid `POOL -> atfork_lock` inversion.
    fork_handlers();
    let mut g = POOL.lock();
    let r = match g.first() {
        Some(rm) => record_of(rm),
        None => {
            let r = new_record();
            // SAFETY: a fresh record, never freed.
            unsafe { g.park(remote_of(r)) };
            r
        }
    };
    // SAFETY: a parked record is touched only under the pool lock, held here;
    // parked records always flushed their batch cache before parking, so
    // `record_mail` can never call `drain_parked` and re-enter `POOL.lock()`.
    let b = unsafe {
        debug_assert!(
            !(*(*r).batch.get()).has_occupied(),
            "parked record must have an empty BatchCache"
        );
        debug_assert_eq!(
            (*(*r).batch.get()).open_batches,
            0,
            "parked record must hold no open RemoteBatch slabs"
        );
        (*(*r).inner.get()).alloc(layout)
    };
    // SAFETY: as above; detach any slabs cached by `record_mail` during `alloc`
    // and push them to `BATCH_POOL` after dropping `POOL.lock()`.
    let detached_batches = unsafe { (*(*r).local_batches.get()).detach_all() };
    let hint = shard_hint(r);
    // SAFETY: as above.
    let detached = unsafe { settle_locked_no_syscalls(r) };
    drop(g);
    if detached_batches.2 > 0 {
        // SAFETY: detached valid chain from `BATCH_POOL`, pushed outside `POOL.lock()`.
        unsafe {
            crate::cache::push_batch_bulk(
                hint,
                detached_batches.0,
                detached_batches.1,
                detached_batches.2,
            )
        };
    }
    if let Some((base, arena_idx, arena_first)) = detached {
        // SAFETY: detached unused segment, outside `POOL.lock()`.
        unsafe { push_detached_segment(base, arena_idx, arena_first) };
    }
    b
}

/// A thread heap's mail hook (`Inner::mail`): sends this thread's batches and
/// drains its inbox, bounded. Returns whether a block was freed.
///
/// # Safety
/// `h` is a thread heap, on its own thread.
unsafe fn record_mail(h: &mut Inner) -> bool {
    // The owner stamp is the record, with the whole record's provenance.
    let r = h.owner.cast::<Record>();
    // SAFETY: caller's contract; owner-only fields of the record.
    unsafe {
        if (*(*r).batch.get()).has_occupied() {
            (*(*r).batch.get()).flush_all();
        }
        has_mail(r) && drain_into(r, h, DRAIN_LIMIT)
    }
}

/// Frees everything sent to `r` so far.
///
/// # Safety
/// As `drain`.
unsafe fn drain_all(r: *mut Record) {
    // SAFETY: caller's contract.
    unsafe {
        while !(*r).remainder.get().is_null() || (*r).remote.has_mail() {
            drain(r, usize::MAX);
        }
    }
}

/// Whether `r` has messages waiting (inbox or remainder, relaxed hint).
///
/// # Safety
/// `r` is exclusively owned by this thread.
#[inline]
unsafe fn has_mail(r: *mut Record) -> bool {
    // SAFETY: caller's contract.
    unsafe { !(*r).remainder.get().is_null() || (*r).remote.has_mail() }
}

/// Cold path for `remote_free`: null owner (misuse), torn-down thread, or
/// first-use empty thread initialization.
#[cold]
#[inline(never)]
extern "C" fn remote_free_slow(owner: *mut (), m: Msg, bytes: usize, cur: *mut Record) {
    if owner.is_null() {
        heap::foreign_free(); // a `LocalHeap` block: misuse
    }
    let dest = owner.cast::<Record>();
    if cur == torn() {
        // After this thread's record was parked: no batch cache, send it alone.
        // SAFETY: `m` is owned here; records are never freed.
        unsafe {
            <MsgLink as crate::remote::Link>::set_next(m, ptr::null_mut());
            if StackTransport::send::<MsgLink>(&(*dest).remote, m, m) {
                drain_parked(dest);
            }
        }
        return;
    }
    let r = init_current();
    // SAFETY: newly initialized current thread record; `dest` is a live record.
    unsafe {
        let batch = &mut *(*r).batch.get();
        let local = &mut *(*r).local_batches.get();
        if batch.add(local, shard_hint(r), dest, m, bytes) && has_mail(r) {
            drain(r, DRAIN_LIMIT);
        }
    }
}

/// Cold path for `remote_free` on a batch-cache hash collision.
#[cold]
#[inline(never)]
unsafe extern "C" fn remote_free_collide(r: *mut Record, dest: *mut Record, m: Msg, bytes: usize) {
    // SAFETY: `r` is the current thread's record; `dest` is a live record.
    unsafe {
        let batch = &mut *(*r).batch.get();
        let local = &mut *(*r).local_batches.get();
        if batch.add(local, shard_hint(r), dest, m, bytes) && has_mail(r) {
            drain(r, DRAIN_LIMIT);
        }
    }
}

/// Cold path for `remote_free` when opening a `RemoteBatch` slab for slot `i`
/// or falling back to `group_msg` (when `MAX_OPEN_BATCHES` is reached or
/// `BATCH_POOL` is empty at `MAX_BATCH_SLABS`).
#[cold]
#[inline(never)]
unsafe extern "C" fn remote_free_open_or_fallback(r: *mut Record, i: usize, m: Msg, bytes: usize) {
    // SAFETY: `r` is the current thread's record; slot `i` already targets `m`'s owner.
    unsafe {
        let batch = &mut *(*r).batch.get();
        let local = &mut *(*r).local_batches.get();
        match batch.open_or_fallback(local, shard_hint(r), i, m, bytes) {
            1 => {
                batch.flush_slot(i);
                if has_mail(r) {
                    drain(r, DRAIN_LIMIT);
                }
            }
            2 => {
                batch.flush_all();
                if has_mail(r) {
                    drain(r, DRAIN_LIMIT);
                }
            }
            _ => {}
        }
    }
}

/// Cold path for `remote_free` when a medium or large block bypasses `RemoteBatch`.
#[cold]
#[inline(never)]
unsafe extern "C" fn remote_free_nonbatch(r: *mut Record, i: usize, m: Msg, bytes: usize) {
    // SAFETY: `r` is the current thread's record; slot `i` already targets `m`'s owner.
    unsafe {
        let batch = &mut *(*r).batch.get();
        match batch.append_fallback(i, m, bytes) {
            1 => {
                batch.flush_slot(i);
                if has_mail(r) {
                    drain(r, DRAIN_LIMIT);
                }
            }
            2 => {
                batch.flush_all();
                if has_mail(r) {
                    drain(r, DRAIN_LIMIT);
                }
            }
            _ => {}
        }
    }
}

/// Cold path for `remote_free` when slot `i`'s active `RemoteBatch` fills to
/// `REMOTE_BATCH_CAP` (`510` entries).
#[cold]
#[inline(never)]
unsafe extern "C" fn remote_free_batch_full(r: *mut Record, i: usize, flush: u8) {
    // SAFETY: `r` is the current thread's record; slot `i` holds a full open `RemoteBatch`.
    unsafe {
        let batch = &mut *(*r).batch.get();
        if batch.slots[i].close_batch() {
            batch.open_batches -= 1;
        }
        match flush {
            1 => {
                batch.flush_slot(i);
                if has_mail(r) {
                    drain(r, DRAIN_LIMIT);
                }
            }
            2 => {
                batch.flush_all();
                if has_mail(r) {
                    drain(r, DRAIN_LIMIT);
                }
            }
            _ => {}
        }
    }
}

/// Cold path for `remote_free` when slot `i` reaches `SLOT_FLUSH_UNITS`.
#[cold]
#[inline(never)]
unsafe extern "C" fn remote_free_flush_slot(r: *mut Record, i: usize) {
    // SAFETY: `r` is the current thread's record; slot `i` belongs to it.
    unsafe {
        (*(*r).batch.get()).flush_slot(i);
        if has_mail(r) {
            drain(r, DRAIN_LIMIT);
        }
    }
}

/// Cold path for `remote_free` when total buffered units exceed `BATCH_BUDGET_UNITS`.
#[cold]
#[inline(never)]
unsafe extern "C" fn remote_free_flush_all(r: *mut Record) {
    // SAFETY: `r` is the current thread's record.
    unsafe {
        (*(*r).batch.get()).flush_all();
        if has_mail(r) {
            drain(r, DRAIN_LIMIT);
        }
    }
}

/// A block of another heap was freed on this thread: append its pointer into
/// the destination slot's out-of-band [`RemoteBatch`] without touching the
/// freed block's cache line. All cold transitions (init, torn thread, hash
/// collision, slab open/fallback, batch full, medium/large, flush/drain) tail-call
/// cold `extern "C"` helpers so the steady-state path stays a zero-spill leaf.
#[cold]
#[inline(never)]
extern "C" fn remote_free(owner: *mut (), m: Msg, bytes: usize) {
    let cur = get_current();
    if owner.is_null() || cur == empty() || cur == torn() {
        return remote_free_slow(owner, m, bytes, cur);
    }
    let dest = owner.cast::<Record>();
    // SAFETY: `cur` is the current thread's initialized record; `dest` is a
    // live record (records are never freed).
    unsafe {
        let batch = &mut *(*cur).batch.get();
        let i = BatchCache::slot_index(dest);
        let cur_dest = batch.slots[i].dest;
        if cur_dest != dest {
            if !cur_dest.is_null() {
                return remote_free_collide(cur, dest, m, bytes);
            }
            batch.slots[i].dest = dest;
            batch.occupied[i >> 6] |= 1u64 << (i & 63);
        }
        if (m.addr() & heap::LARGE_MSG) != 0 || bytes > crate::class::MAX_SMALL {
            return remote_free_nonbatch(cur, i, m, bytes);
        }
        let s = &mut batch.slots[i];
        let b = s.batch;
        if b.is_null() {
            return remote_free_open_or_fallback(cur, i, m, bytes);
        }
        let len = s.batch_len as usize;
        *(*b).ptrs.as_mut_ptr().add(len) = m;
        let next_len = len + 1;
        s.batch_len = next_len as u16;
        let flush = batch.add_units(i, bytes);
        if next_len == heap::REMOTE_BATCH_CAP {
            return remote_free_batch_full(cur, i, flush);
        }
        match flush {
            1 => remote_free_flush_slot(cur, i),
            2 => remote_free_flush_all(cur),
            _ => {}
        }
    }
}

/// Every record ever made, newest first. Push-only; keeps records reachable from
/// a static, and is the list stage B walks.
static RECORDS: AtomicPtr<Record> = AtomicPtr::new(ptr::null_mut());

/// The empty heap: every thread's `CURRENT` until its first allocation. Its
/// queues are all null, so allocation through it falls into the slow path,
/// which makes the thread's record; no block is stamped with its address, so a
/// free through it fails the owner check. Nothing ever writes it, nor takes a
/// `&mut` to it: it is only read, through raw pointers, from any thread. That
/// saves the null check on the allocation fast path (mimalloc's empty heap).
#[repr(transparent)]
struct Empty(Record);

// SAFETY: never written after const initialization; only read.
unsafe impl Sync for Empty {}

static EMPTY: Empty = Empty(Record::new(Inner::new(HugePages::Auto)));

/// A second empty heap: `CURRENT` after the thread's record was parked at exit.
/// Allocation and free through it take the pool lock (`torn_allocate`,
/// `remote_free`): other thread-locals' destructors may still use the handle.
static TORN: Empty = Empty(Record::new(Inner::new(HugePages::Auto)));

#[inline(always)]
fn empty() -> *mut Record {
    (&raw const EMPTY.0).cast_mut()
}

#[inline(always)]
fn torn() -> *mut Record {
    (&raw const TORN.0).cast_mut()
}

/// Exited threads' records, waiting to be adopted.
static POOL: Pool = Pool::new();

/// The record a pooled `Remote` belongs to.
fn record_of(rm: *mut Remote) -> *mut Record {
    // SAFETY: pooled remotes are fields of records, reached with the record's
    // provenance (`remote_of`).
    unsafe { rm.byte_sub(core::mem::offset_of!(Record, remote)).cast() }
}

fn remote_of(r: *mut Record) -> *mut Remote {
    // SAFETY: a field of a live record; no reference is made.
    unsafe { &raw mut (*r).remote }
}

/// Whether the parked record `r` holds no live blocks. Under the pool lock:
/// parked records change only under it.
fn holds_nothing(r: *mut Record) -> bool {
    // SAFETY: records are never freed; caller holds the pool lock.
    unsafe { !(*(*r).inner.get()).has_live_blocks() }
}

#[cfg(feature = "std")]
thread_local! {
    /// The current thread's record, or the empty heap before its first use.
    /// Const and without a destructor, so reading it is a plain thread-local
    /// load.
    static CURRENT: Cell<*mut Record> = const { Cell::new((&raw const EMPTY.0).cast_mut()) };

    /// Destroyed at thread exit; registered on the thread's first use.
    static EXIT: ExitGuard = const { ExitGuard };
}

#[inline(always)]
fn get_current() -> *mut Record {
    #[cfg(feature = "std")]
    {
        CURRENT.with(Cell::get)
    }
    #[cfg(not(feature = "std"))]
    {
        let p = os::current_shard().cast::<Record>();
        if p.is_null() { empty() } else { p }
    }
}

#[inline(always)]
fn set_current_slot(r: *mut Record) {
    #[cfg(feature = "std")]
    {
        CURRENT.with(|c| c.set(r));
    }
    #[cfg(not(feature = "std"))]
    {
        os::set_current_shard(r.cast());
    }
}

/// Returns the exiting thread's free memory to the OS. A heap with no live
/// blocks ends with nothing mapped; one with live blocks keeps them, until a
/// later thread-local destructor frees the last one, which trims it. `CURRENT`
/// stays set: other thread-locals' destructors may still allocate and free on
/// this thread after this one ran, and they keep using the same record.
#[cfg(feature = "std")]
struct ExitGuard;

#[cfg(feature = "std")]
impl Drop for ExitGuard {
    fn drop(&mut self) {
        exit_thread();
    }
}

/// Parks the current thread's record, if it has one: marks `CURRENT` torn first
/// (blocking re-entry and preventing aliasing once `r` is published to `POOL`),
/// flushes its batches, drains its inbox and unconditionally releases caches
/// unlocked, parks it via the SeqCst handshake without holding `POOL.lock()`
/// across syscalls, then sweeps expired shared arenas.
fn exit_thread() {
    if let Some(h) = existing() {
        set_current_slot(torn());
        let r = h.cast::<Record>();
        // SAFETY: the current thread's record; `CURRENT` is already torn so
        // nothing on this thread can re-enter `r` while it is parked.
        unsafe {
            (*(*r).batch.get()).flush_all();
            park_and_drain_unlocked(r);
        }
        #[cfg(not(loom))]
        crate::cache::maybe_sweep();
    }
}

/// A pthread key whose destructor also parks the record (`exit_thread`).
/// glibc runs Rust's thread-local destructors (`ExitGuard`) before pthread
/// keys' destructors; a thread that first uses the heap in a key's destructor
/// registers `ExitGuard` too late for it to run, and would strand its record.
/// A key set during another key's destructor is run again (up to
/// `PTHREAD_DESTRUCTOR_ITERATIONS` rounds), so this one still parks it.
#[cfg(all(feature = "std", unix, not(miri)))]
mod exit_key {
    use core::sync::atomic::AtomicUsize;
    use core::sync::atomic::Ordering::{AcqRel, Acquire};

    const NONE: usize = usize::MAX;
    static KEY: AtomicUsize = AtomicUsize::new(NONE);

    unsafe extern "C" fn dtor(_: *mut libc::c_void) {
        super::exit_thread();
    }

    fn key() -> libc::pthread_key_t {
        let k = KEY.load(Acquire);
        if k != NONE {
            return k as libc::pthread_key_t;
        }
        let mut new = 0;
        // SAFETY: a plain destructor with the expected signature.
        if unsafe { libc::pthread_key_create(&mut new, Some(dtor)) } != 0 {
            std::process::abort();
        }
        match KEY.compare_exchange(NONE, new as usize, AcqRel, Acquire) {
            Ok(_) => new,
            Err(won) => {
                // SAFETY: our own key, never used.
                unsafe { libc::pthread_key_delete(new) };
                won as libc::pthread_key_t
            }
        }
    }

    /// Arms the key on this thread: its destructor runs at thread exit.
    pub(super) fn arm(r: *mut super::Record) {
        // SAFETY: a live key; a non-null value makes its destructor run.
        unsafe { libc::pthread_setspecific(key(), r.cast()) };
    }
}

/// Offset of a record inside its mapping. The first block of every page is
/// 16 KiB-aligned, and a small class's hottest block sits in the first KiB of
/// a 4 KiB page; a page-aligned record put its direct/queue heads at the same
/// low 12 address bits, so every store to that block stalled the next load of
/// the heap (4K aliasing; `lifo_64B` 29 µs against 26.7 at this offset).
const RECORD_OFFSET: usize = 0x840;
/// Mapping size for one record (four OS pages = 16 KiB: holds `RECORD_OFFSET` +
/// `Inner` + `Remote` + 128-slot `BatchCache`).
const RECORD_MAP_SIZE: usize = 4 * PAGE;

const _: () = assert!(
    RECORD_OFFSET >= 1024
        && RECORD_OFFSET.is_multiple_of(64)
        && RECORD_OFFSET + size_of::<Record>() <= RECORD_MAP_SIZE
);

/// Registers the `fork` handlers, once: the pool and global cache locks are
/// taken before a fork and released after it in the parent and the child, so a
/// child forked while another thread held either lock does not inherit it held
/// forever. In the child, other threads' records stay active with nobody to
/// drain them: their memory is leaked.
fn fork_handlers() {
    #[cfg(all(feature = "std", unix, not(miri)))]
    {
        static DONE: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
        unsafe extern "C" fn prepare() {
            // SAFETY: released by `release` in reverse order on both sides of the fork.
            unsafe {
                POOL.lock_raw();
                crate::cache::lock_for_fork();
            }
        }
        unsafe extern "C" fn release() {
            // SAFETY: taken by `prepare` just before the fork.
            unsafe {
                crate::cache::unlock_for_fork();
                POOL.unlock_raw();
            }
        }
        if !DONE.load(Relaxed) && !DONE.swap(true, Relaxed) {
            // SAFETY: plain function pointers with the expected signature.
            unsafe { libc::pthread_atfork(Some(prepare), Some(release), Some(release)) };
        }
    }
}

/// Maps, initializes and registers a new record.
///
/// Initializes `inner` and `remote` in place on the OS-zeroed mapping, leaving
/// the 8 KiB all-zero `BatchCache` untouched so threads that never perform
/// remote frees do not fault or dirty its pages.
fn new_record() -> *mut Record {
    fork_handlers();
    // SAFETY: RECORD_MAP_SIZE is a nonzero multiple of PAGE; PAGE alignment.
    // `os::map_aligned` returns zero-initialized memory (both on Linux and Miri).
    let Some(base) = (unsafe { os::map_aligned(RECORD_MAP_SIZE, PAGE) }) else {
        #[cfg(feature = "alloc")]
        alloc::alloc::handle_alloc_error(Layout::new::<Record>());
        #[cfg(not(feature = "alloc"))]
        os::fatal("shardheap: failed to map shard record");
    };
    // SAFETY: the record fits in the mapping after `RECORD_OFFSET` (checked above).
    let r = unsafe { base.as_ptr().add(RECORD_OFFSET) }.cast::<Record>();
    let mut inner = Inner::new(HugePages::Auto);
    inner.owner = r.cast(); // the heap's own address: `inner` is the first field
    inner.mail = Some(record_mail);
    static RECORD_COUNT: AtomicUsize = AtomicUsize::new(0);
    // First two thread records (main + single worker) use `Huge` from Segment #0
    // to avoid 4 KiB L1 dTLB misses on single-threaded working sets (`alloc-test1`),
    // while 3rd+ threads keep Segment #0 `NoHuge` so many-thread lean workloads
    // (`glibc-thread`) don't fault a 2 MiB THP per thread.
    inner.no_small_huge = RECORD_COUNT.fetch_add(1, Relaxed) >= 2;
    // SAFETY: `r` sits in a fresh zeroed mapping; `BatchCache::new()` is all-zero
    // (raw pointers, integers, and zero masks), so leaving `(*r).batch` untouched
    // is equivalent to writing `BatchCache::new()` without faulting its 2 pages.
    unsafe {
        (&raw mut (*r).inner).cast::<Inner>().write(inner);
        (&raw mut (*r).remote).write(Remote::new());
        (&raw mut (*r).remainder).write(Cell::new(ptr::null_mut()));
        (&raw mut (*r).local_batches)
            .cast::<LocalBatches>()
            .write(LocalBatches::new());
        (&raw mut (*r).warm).write(Cell::new(false));
    }
    let mut head = RECORDS.load(Ordering::Relaxed);
    loop {
        // SAFETY: `r` is not yet shared; only this thread writes it.
        unsafe { (*r).next = head };
        match RECORDS.compare_exchange_weak(head, r, Ordering::Release, Ordering::Relaxed) {
            Ok(_) => return r,
            Err(h) => head = h,
        }
    }
}

/// First allocation on this thread: adopt a parked record (a warm one if any,
/// else an empty one, else any), else map a new one.
#[cold]
#[inline(never)]
fn init_current() -> *mut Record {
    // Initializing: an allocation made while the record is being found or
    // made (none is expected; this guards re-entry) takes the torn path, a
    // parked record under the pool lock, instead of re-entering setup. The
    // pool lock is not held across anything that allocates.
    set_current_slot(torn());
    let adopted = {
        let mut g = POOL.lock();
        let r = g
            .pop_where(|rm| warm(record_of(rm)))
            .or_else(|| g.pop_where(|rm| holds_nothing(record_of(rm))))
            .or_else(|| g.pop_where(|_| true))
            .map(record_of);
        r.inspect(|&r| unwarm(r))
    };
    set_current(adopted.unwrap_or_else(new_record))
}

fn set_current(r: *mut Record) -> *mut Record {
    set_current_slot(r);
    // Registers the exit guard's destructor. Fails if this thread's Rust
    // thread-locals are already being destroyed (first use in a later
    // destructor); `exit_key` parks the record then.
    #[cfg(feature = "std")]
    {
        let _ = EXIT.try_with(|_| ());
        #[cfg(all(unix, not(miri)))]
        exit_key::arm(r);
    }
    r
}

/// The current thread's heap, made on first use. Off the hot paths: those read
/// `CURRENT` themselves and leave the first-use branch as one cold call, so
/// they stay small enough to inline (`<&ShardAlloc as Allocator>` included).
fn current() -> *mut Inner {
    let mut r = get_current();
    if r == empty() {
        r = init_current();
    }
    debug_assert!(r != torn(), "callers handle the torn-down thread first");
    // A cast, not `UnsafeCell::get` on the field: the heap pointer keeps the
    // whole record's provenance, so `cast::<Record>()` back is in bounds.
    r.cast::<Inner>()
}

/// The current thread's heap, or the empty heap if it has none yet (no live
/// block's owner stamp matches the empty heap).
#[inline(always)]
fn owner_this() -> *mut Inner {
    get_current().cast::<Inner>()
}

/// `allocate` after the fast path on `this` found no block: the heap's slow
/// path, with the heap made first if the thread is still on the empty heap.
#[cold]
#[inline(never)]
fn allocate_slow(mut this: *mut Inner, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
    if this == empty().cast() {
        this = current();
    } else if this == torn().cast() {
        return torn_allocate(layout);
    }

    // SAFETY: the current thread's heap; no other reference is live. The fast
    // path returns a block for zero-sized layouts, so `layout` is nonzero.
    unsafe { (*this).alloc_miss(layout) }
}

/// The current thread's heap, if it has one.
fn existing() -> Option<*mut Inner> {
    let r = get_current();
    // As in `current`: the record's own provenance.
    (r != empty() && r != torn()).then(|| r.cast::<Inner>())
}

/// Allocates from the current thread's own heap.
///
/// A zero-sized handle: `Vec<T, ShardAlloc>` costs no space for its allocator.
/// Each thread that uses it gets its own heap, made on first use.
///
/// This is the shape of a global allocator, and it pays what one pays on a
/// single thread: a thread-local lookup to allocate and an owner check to free.
/// [`&LocalHeap`](crate::LocalHeap) pays neither, because the heap is a value and
/// the compiler proves the free happens on the owning thread.
///
/// `ShardAlloc` is `Send + Sync`, and so are its collections (when their
/// contents are): a block freed on another thread is batched there and sent
/// home to the heap that made it, one atomic operation per batch.
///
/// ```
/// fn assert_send_sync<T: Send + Sync>() {}
/// assert_send_sync::<Vec<u8, shardheap::ShardAlloc>>();
/// ```
///
/// ```
/// use shardheap::ShardAlloc;
///
/// let mut v: Vec<u64, ShardAlloc> = Vec::new_in(ShardAlloc::new());
/// v.extend(0..1000);
/// assert!(ShardAlloc::stats().allocated_bytes >= 8000);
/// ```
#[derive(Clone, Copy, Debug, Default)]
pub struct ShardAlloc {
    _private: (),
}

impl ShardAlloc {
    /// The handle. All handles on a thread share that thread's heap.
    pub const fn new() -> Self {
        ShardAlloc { _private: () }
    }

    /// Byte counters of the current thread's heap (all zero if it has none yet).
    pub fn stats() -> Stats {
        // SAFETY: the current thread's record; nothing else references it now.
        existing().map_or_else(Stats::default, |h| unsafe { (*h).compute_stats() })
    }

    /// Housekeeping for the current thread's heap: sends this thread's batched
    /// frees to their owners, frees everything other threads sent here, then
    /// [`LocalHeap::maintain`](crate::LocalHeap::maintain). Call it when the
    /// thread goes idle: frees from other threads otherwise wait until this
    /// thread allocates again.
    pub fn maintain() {
        if let Some(h) = existing() {
            let r = h.cast::<Record>();
            // SAFETY: as `stats`; owner-only fields of the current record.
            unsafe {
                (*(*r).batch.get()).flush_all();
                drain_all(r);
                (*h).maintain()
            }
        }
    }

    /// The usable size of the block at `ptr`: at least what was asked for, and
    /// exactly the length `allocate` returned. Found from the block's address
    /// alone, without its `Layout` (for C's `malloc_usable_size`).
    ///
    /// # Safety
    /// `ptr` is a live block from a nonzero-size allocation by `ShardAlloc`, on
    /// any thread.
    #[inline]
    pub unsafe fn usable_size(ptr: NonNull<u8>) -> usize {
        // SAFETY: caller's contract.
        unsafe { heap::block_size(ptr.as_ptr()) }
    }

    /// Frees the block at `ptr` without its `Layout`, as C's `free` does: the
    /// size and kind come from the block's metadata. A block of another
    /// thread's heap is sent home, as by `deallocate`.
    ///
    /// # Safety
    /// `ptr` is a live block from a nonzero-size allocation by `ShardAlloc`, on
    /// any thread, and is not used again.
    #[inline(always)]
    pub unsafe fn free_unsized(ptr: NonNull<u8>) {
        let this = owner_this();
        // SAFETY: caller's contract; `this` is the empty heap or the current
        // thread's heap, whose owner stamp is its address.
        unsafe { Inner::dealloc_unsized(this, ptr.as_ptr(), remote_free) }
    }

    /// Fast direct-table allocation for `size <= 1024`, alignment <= 16 (used
    /// by `shardheap-malloc` so C `malloc` / C++ `operator new` stay leaf
    /// functions with zero register spills on the fast path).
    #[doc(hidden)]
    #[inline(always)]
    pub fn _alloc_small_fast(size: usize) -> Option<NonNull<u8>> {
        // SAFETY: `owner_this()` is the current thread's heap or an empty heap
        // pointing at `EMPTY_PAGE`; caller guarantees `size <= 1024`.
        unsafe { Inner::alloc_fast_small_bytes(owner_this(), size) }
    }

    /// Fast small-class allocation (`size <= MAX_SMALL`, alignment <= 16)
    /// without constructing a `Layout` (used by `memalign` / `malloc_slow`).
    #[doc(hidden)]
    #[inline(always)]
    pub fn _alloc_bytes_fast(size: usize) -> Option<NonNull<u8>> {
        // SAFETY: as `_alloc_small_fast`.
        unsafe { Inner::alloc_fast_bytes(owner_this(), size) }
    }

    /// Fast zeroed small-class allocation (`size <= MAX_SMALL`, alignment <= 16)
    /// for C `calloc`: skips clearing virgin zeroed pages and zeroes only `size`
    /// bytes on reused blocks.
    #[doc(hidden)]
    #[inline(always)]
    pub fn _alloc_zeroed_fast(size: usize) -> Option<NonNull<u8>> {
        // SAFETY: as `_alloc_small_fast`.
        unsafe { Inner::alloc_zeroed_fast_bytes(owner_this(), size) }
    }

    /// Exact-size zeroed allocation slow path (for `GlobalAlloc::alloc_zeroed`
    /// and C `calloc`): zeroes at least `layout.size()` bytes (skipping virgin
    /// zeroed memory).
    #[doc(hidden)]
    pub fn _alloc_zeroed_exact(layout: Layout) -> *mut u8 {
        if get_current() == torn() {
            return match ShardAlloc::new().allocate(layout) {
                Ok(b) => {
                    // SAFETY: a fresh block of at least `layout.size()` bytes.
                    unsafe { ptr::write_bytes(b.as_ptr().cast::<u8>(), 0, layout.size()) };
                    b.cast::<u8>().as_ptr()
                }
                Err(AllocError) => ptr::null_mut(),
            };
        }
        // SAFETY: current thread's heap; no other reference is live.
        match unsafe { (*current()).alloc_zeroed_exact(layout) } {
            Ok(b) => b.cast::<u8>().as_ptr(),
            Err(AllocError) => ptr::null_mut(),
        }
    }

    /// Attempts to grow a local medium block in place for C `realloc`.
    #[doc(hidden)]
    #[inline]
    pub unsafe fn _try_grow_medium_in_place(ptr: NonNull<u8>, new_size: usize) -> bool {
        // SAFETY: caller's contract; `owner_this()` is dereferenced only if it matches segment owner.
        unsafe { Inner::try_grow_medium_in_place(owner_this(), ptr.as_ptr(), new_size) }
    }

    /// [`LocalHeap::trim`](crate::LocalHeap::trim) for the current thread's heap,
    /// plus the global segment and large-mapping cache.
    pub fn trim() {
        if let Some(h) = existing() {
            // SAFETY: as `stats`.
            unsafe { (*h).trim() }
        }
        crate::cache::purge_all();
    }

    /// Parks the current CPU's shard record into the shared pool, flushing all
    /// pending remote-free batches and draining its inbox.
    ///
    /// Useful on bare metal before taking a CPU offline or between isolated
    /// test phases. Calling `ShardAlloc` again on the same CPU after parking
    /// falls back cleanly to the torn-down pool path until a new record is
    /// installed.
    #[cfg(not(feature = "std"))]
    pub fn park_current_core() {
        exit_thread();
    }
}

// SAFETY: forwards to the `Allocator` methods below, which uphold the
// allocator contract; failure is a null pointer.
unsafe impl GlobalAlloc for ShardAlloc {
    /// The fast path only, small enough to inline into a caller (`malloc`);
    /// everything else is one cold tail call, so the fast path saves no registers.
    #[inline(always)]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: as `Allocator::allocate`; `GlobalAlloc::alloc` requires nonzero size.
        match unsafe { Inner::alloc_fast_ptr(owner_this(), layout) } {
            Some(p) => p.as_ptr(),
            None => global_alloc_slow(layout),
        }
    }

    #[inline]
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: caller's contract: `ptr` is a live block allocated with `layout`.
        unsafe { Allocator::deallocate(self, NonNull::new_unchecked(ptr), layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ShardAlloc::_alloc_zeroed_exact(layout)
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: caller's contract: `ptr` is live with `layout`, and
        // `new_size` rounded to `layout.align()` does not overflow.
        unsafe {
            let p = NonNull::new_unchecked(ptr);
            let new = Layout::from_size_align_unchecked(new_size, layout.align());
            let r = if new_size >= layout.size() {
                Allocator::grow(self, p, layout, new)
            } else {
                Allocator::shrink(self, p, layout, new)
            };
            r.map_or(ptr::null_mut(), |b| b.cast::<u8>().as_ptr())
        }
    }
}

/// `GlobalAlloc::alloc` after the fast path found no block.
#[cold]
#[inline(never)]
fn global_alloc_slow(layout: Layout) -> *mut u8 {
    allocate_slow(owner_this(), layout).map_or(ptr::null_mut(), |b| b.cast::<u8>().as_ptr())
}

// SAFETY: forwards to the current thread's heap, which upholds the allocator
// contract. A block freed on its allocating thread goes back to that heap; one
// freed on another thread fails the owner check and is sent to the heap its
// owner stamp names, which frees it as its own. Records live for the process,
// so blocks stay valid however long the handle is kept.
unsafe impl Allocator for ShardAlloc {
    #[inline(always)]
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        // SAFETY: the current thread's heap with no other reference in use, or
        // the empty heap, whose queues are all null.
        let this = owner_this();
        match unsafe { Inner::alloc_fast(this, layout) } {
            Some(b) => Ok(b),
            None => allocate_slow(this, layout),
        }
    }

    fn allocate_zeroed(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        if get_current() == torn() {
            let b = self.allocate(layout)?;
            // SAFETY: a fresh block of `b.len()` bytes.
            unsafe { ptr::write_bytes(b.as_ptr().cast::<u8>(), 0, b.len()) };
            return Ok(b);
        }
        // SAFETY: as `allocate`.
        unsafe { (*current()).alloc_zeroed(layout) }
    }

    #[inline(always)]
    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        // The owner check compares the block's stamp with this value first, and
        // the empty heap (no record) never matches.
        let this = owner_this();
        // SAFETY: caller's contract; `this` is the empty heap or the current
        // thread's heap, whose owner stamp is its address.
        unsafe { Inner::dealloc_owned(this, ptr.as_ptr(), layout, remote_free) }
    }

    unsafe fn grow(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        // SAFETY: caller's contract.
        unsafe { resize(ptr, old, new) }
    }

    unsafe fn grow_zeroed(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        // SAFETY: caller's contract; the block holds `b.len() >= old.size()` bytes.
        unsafe {
            let b = resize(ptr, old, new)?;
            let tail = b.as_ptr().cast::<u8>().add(old.size());
            ptr::write_bytes(tail, 0, b.len() - old.size());
            Ok(b)
        }
    }

    unsafe fn shrink(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        // SAFETY: caller's contract.
        unsafe { resize(ptr, old, new) }
    }
}

/// `grow`/`shrink` on the current thread: in place when the block is this
/// thread's; a block of another heap is copied into this thread's heap, and the
/// old one is sent home. A thread never resizes another thread's heap.
///
/// # Safety
/// As `Allocator::grow`/`shrink`.
unsafe fn resize(ptr: NonNull<u8>, old: Layout, new: Layout) -> Result<NonNull<[u8]>, AllocError> {
    if get_current() == torn() {
        // After teardown: a new block and a free, both through the pool lock.
        let a = ShardAlloc::new();
        let b = a.allocate(new)?;
        // SAFETY: caller's contract; disjoint blocks.
        unsafe {
            ptr::copy_nonoverlapping(ptr.as_ptr(), b.as_ptr().cast(), old.size().min(new.size()));
            a.deallocate(ptr, old);
        }
        return Ok(b);
    }
    let this = current();
    // SAFETY: caller's contract; `this` is the current thread's heap.
    unsafe {
        if old.size() == 0 {
            return (*this).resize(ptr.as_ptr(), old, new);
        }
        let (owner, m) = Inner::owner_of(ptr.as_ptr(), old);
        if owner == this.cast() {
            return (*this).resize(ptr.as_ptr(), old, new);
        }
        let b = (*this).alloc(new)?;
        ptr::copy_nonoverlapping(ptr.as_ptr(), b.as_ptr().cast(), old.size().min(new.size()));
        remote_free(owner, m, old.size());
        Ok(b)
    }
}

#[cfg(all(test, feature = "std"))]
pub(crate) mod tests {
    use super::*;

    /// A pointer handed back from a thread that has exited.
    struct Sent<T>(*const T);
    // SAFETY: only read after the thread that made it is joined.
    unsafe impl<T> Send for Sent<T> {}
    impl<T> Clone for Sent<T> {
        fn clone(&self) -> Self {
            *self
        }
    }
    impl<T> Copy for Sent<T> {}

    fn record_stats(r: Sent<Record>) -> Stats {
        // SAFETY: records are never freed; the owning thread has exited.
        unsafe { (*(*r.0).inner.get()).compute_stats() }
    }

    fn current_record() -> Sent<Record> {
        Sent(CURRENT.with(Cell::get))
    }

    /// The shard tests spawn threads that park and adopt records: one at a
    /// time, so each test sees the pool it set up.
    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

    pub(crate) fn serial() -> std::sync::MutexGuard<'static, ()> {
        SERIAL.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether `s` is what a warm heap holds: nothing allocated, at most one
    /// segment, no cached large mapping.
    fn is_warm(s: Stats) -> bool {
        s.allocated_bytes == 0
            && s.segments <= 1
            && s.mapped_bytes == s.segments * crate::segment::SEGMENT_SIZE
    }

    #[cfg(all(target_os = "linux", not(miri)))]
    #[test]
    fn fork_while_another_thread_holds_the_pool_lock() {
        let _g = serial();
        let b = std::thread::spawn(|| {
            let l = Layout::new::<[u8; 64]>();
            Sent(ShardAlloc::new().allocate(l).unwrap().cast::<u8>().as_ptr())
        })
        .join()
        .unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let holder = std::thread::spawn(move || {
            let _l = POOL.lock();
            tx.send(()).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(300));
        });
        rx.recv().unwrap();
        // SAFETY: fork; the child only allocates, frees and `_exit`s.
        match unsafe { libc::fork() } {
            0 => unsafe {
                let v: Vec<u8, ShardAlloc> = Vec::with_capacity_in(100, ShardAlloc::new());
                drop(v);
                // A block of the exited thread's parked heap: sent there,
                // which takes the pool lock.
                ShardAlloc::free_unsized(NonNull::new(b.0.cast_mut()).unwrap());
                let mut big: Vec<u8, ShardAlloc> = Vec::new_in(ShardAlloc::new());
                big.resize(1 << 20, 1);
                drop(big);
                libc::_exit(0)
            },
            pid => {
                assert!(pid > 0);
                let mut st = 0;
                // SAFETY: waiting for our own child.
                assert_eq!(unsafe { libc::waitpid(pid, &mut st, 0) }, pid);
                assert!(libc::WIFEXITED(st) && libc::WEXITSTATUS(st) == 0);
            }
        }
        holder.join().unwrap();
        // The child freed its copy; the parent's block is still live.
        // SAFETY: a live block of the exited thread's (parked) heap.
        unsafe { ShardAlloc::free_unsized(NonNull::new(b.0.cast_mut()).unwrap()) };
    }

    fn record_count() -> usize {
        let mut n = 0;
        let mut r = RECORDS.load(Ordering::Acquire);
        while !r.is_null() {
            n += 1;
            // SAFETY: records are never freed; `next` is set before publishing.
            r = unsafe { (*r).next };
        }
        n
    }

    #[test]
    fn threads_that_start_by_freeing_adopt_parked_heaps() {
        let _g = serial();
        let l = Layout::new::<[u8; 1024]>();
        let alloc = move || Sent(ShardAlloc::new().allocate(l).unwrap().cast::<u8>().as_ptr());
        let free = move |b: Sent<u8>| {
            // SAFETY: a live block, allocated with `l`.
            unsafe { ShardAlloc::new().deallocate(NonNull::new(b.0.cast_mut()).unwrap(), l) }
        };
        // larson's pattern: each thread's first operation frees a block an
        // earlier thread allocated, then it allocates one to hand on. Blocks
        // live for 64 generations, so parked heaps keep live blocks.
        let mut carry: std::collections::VecDeque<Sent<u8>> =
            std::thread::spawn(move || (0..64).map(|_| alloc()).collect())
                .join()
                .unwrap();
        let before = record_count();
        for _ in 0..50 {
            carry = std::thread::spawn(move || {
                let mut c = carry;
                free(c.pop_front().unwrap());
                c.push_back(alloc());
                c
            })
            .join()
            .unwrap();
        }
        let made = record_count() - before;
        assert!(made <= 4, "{made} new records for 50 short-lived threads");
        std::thread::spawn(move || carry.into_iter().for_each(free))
            .join()
            .unwrap();
    }

    #[cfg(all(target_os = "linux", not(miri)))]
    #[test]
    fn threads_first_using_the_heap_in_a_key_destructor_park_it() {
        let _g = serial();
        unsafe extern "C" fn dtor(p: *mut libc::c_void) {
            // This thread's first use of `ShardAlloc`, after the Rust
            // thread-locals' destructors have run.
            // SAFETY: a live block, set as this key's value below.
            unsafe { ShardAlloc::free_unsized(NonNull::new(p.cast()).unwrap()) }
        }
        let mut key = 0;
        // SAFETY: a fresh key with a plain destructor.
        assert_eq!(unsafe { libc::pthread_key_create(&mut key, Some(dtor)) }, 0);
        let l = Layout::new::<[u8; 64]>();
        let before = record_count();
        for _ in 0..50 {
            let b = Sent(ShardAlloc::new().allocate(l).unwrap().cast::<u8>().as_ptr());
            std::thread::spawn(move || {
                let b = b;
                // SAFETY: the key is live; the value is freed by its destructor.
                unsafe { libc::pthread_setspecific(key, b.0.cast()) };
            })
            .join()
            .unwrap();
        }
        let made = record_count() - before;
        // SAFETY: no thread uses the key any more.
        unsafe { libc::pthread_key_delete(key) };
        ShardAlloc::maintain();
        assert!(made <= 4, "{made} new records for 50 threads");
    }

    #[test]
    fn a_large_block_freed_elsewhere_is_reused_before_a_fresh_mapping() {
        let _g = serial();
        // Test both medium span (168_524 B) and OS large mapping (3 MiB).
        for size in [168_524usize, 3 << 20] {
            let l = Layout::from_size_align(size, 8).unwrap();
            let p = Sent(ShardAlloc::new().allocate(l).unwrap().cast::<u8>().as_ptr());
            let addr = p.0.addr();
            std::thread::spawn(move || {
                let p = p;
                // SAFETY: a live block allocated with `l`, freed once.
                unsafe { ShardAlloc::new().deallocate(NonNull::new(p.0.cast_mut()).unwrap(), l) }
            })
            .join()
            .unwrap();
            let mapped = ShardAlloc::stats().mapped_bytes;
            let q = ShardAlloc::new().allocate(l).unwrap().cast::<u8>();
            assert_eq!(
                q.as_ptr().addr(),
                addr,
                "size {size}: fresh mapping instead of the one sent home"
            );
            assert_eq!(ShardAlloc::stats().mapped_bytes, mapped);
            // SAFETY: allocated above with `l`.
            unsafe { ShardAlloc::new().deallocate(q, l) };
        }
    }

    #[test]
    fn usable_size_is_the_block_size() {
        let _g = serial();
        let cases = [
            (1, 1),
            (24, 8),
            (1000, 16),
            (4096, 4096),
            (100_000, 64),
            (300_000, 8),
            (300_000, 1 << 16),
            (300_000, 1 << 20),
            (3 << 20, 8),
            (3 << 20, 1 << 20),
            (3 << 20, 4 << 20),
            (3 << 20, 8 << 20),
        ];
        for (size, align) in cases {
            let l = Layout::from_size_align(size, align).unwrap();
            let b = ShardAlloc::new().allocate(l).unwrap();
            let p = b.cast::<u8>();
            // SAFETY: a live, nonzero-size block of `ShardAlloc`.
            unsafe {
                assert_eq!(ShardAlloc::usable_size(p), b.len(), "{size}/{align}");
                ShardAlloc::free_unsized(p);
            }
        }
        assert_eq!(ShardAlloc::stats().allocated_bytes, 0);
    }

    #[test]
    fn free_unsized_on_another_thread_sends_the_block_home() {
        let _g = serial();
        let blocks: Vec<Sent<u8>> = [
            (64usize, 8usize),
            (1024, 8),
            (4096, 4096),
            (300_000, 8),
            (3 << 20, 8),
            (3 << 20, 4 << 20),
        ]
        .iter()
        .map(|&(s, a)| {
            let l = Layout::from_size_align(s, a).unwrap();
            Sent(ShardAlloc::new().allocate(l).unwrap().cast::<u8>().as_ptr())
        })
        .collect();
        std::thread::spawn(move || {
            for b in blocks {
                // SAFETY: live blocks of the spawning thread's heap.
                unsafe { ShardAlloc::free_unsized(NonNull::new(b.0.cast_mut()).unwrap()) }
            }
        })
        .join()
        .unwrap();
        ShardAlloc::maintain();
        assert_eq!(ShardAlloc::stats().allocated_bytes, 0);
    }

    #[test]
    fn free_unsized_after_the_owner_exited_frees_once() {
        let _g = serial();
        let (r, b) = std::thread::spawn(|| {
            let b = ShardAlloc::new()
                .allocate(Layout::new::<[u8; 1024]>())
                .unwrap();
            (current_record(), Sent(b.cast::<u8>().as_ptr()))
        })
        .join()
        .unwrap();
        assert!(parked(&r));
        // Freed on a third thread: its exit flushes the batch to the parked
        // heap, which the sender drains under the pool lock.
        std::thread::spawn(move || {
            let b = b; // the whole `Sent`, not its raw-pointer field
            // SAFETY: a live block of the exited thread's (parked) heap.
            unsafe { ShardAlloc::free_unsized(NonNull::new(b.0.cast_mut()).unwrap()) }
        })
        .join()
        .unwrap();
        assert_eq!(record_stats(r).allocated_bytes, 0);
    }

    /// Drains a message list taken directly from a test mailbox into `h`,
    /// returning any `RemoteBatch` slabs to `local` so global `BATCH_POOL`
    /// inventory stays balanced across tests.
    unsafe fn drain_msgs_for_test(
        h: &mut Inner,
        local: &mut LocalBatches,
        hint: usize,
        mut m: Msg,
    ) -> usize {
        let mut count = 0usize;
        // SAFETY: caller's contract.
        unsafe {
            while !m.is_null() {
                let next = <MsgLink as crate::remote::Link>::next(m);
                if heap::is_batch_msg(m) {
                    let b = heap::untag_batch_msg(m);
                    h.free_remote_batch(b);
                    local.push(b, hint);
                } else {
                    h.free_msg(m);
                }
                count += 1;
                m = next;
            }
        }
        count
    }

    #[test]
    fn frees_travel_in_out_of_band_remote_batch_without_touching_blocks() {
        let _g = serial();
        let heap = heap::LocalHeap::new();
        let l = Layout::new::<[u8; 64]>();
        let keep = heap.allocate(l).unwrap(); // keeps the page in use
        let blocks: Vec<*mut u8> = (0..8)
            .map(|_| heap.allocate(l).unwrap().cast::<u8>().as_ptr())
            .collect();
        let dest = new_record(); // a mailbox only: nothing of its heap is freed
        let mut batch = BatchCache::new();
        let mut local = LocalBatches::new();
        let hint = shard_hint(dest);
        // SAFETY: the blocks are live blocks of `heap`, owned here; `dest` is
        // never freed, and its inbox is taken here only.
        unsafe {
            for &b in &blocks {
                ptr::write_bytes(b, 0xAB, l.size());
                batch.add(&mut local, hint, dest, heap::small_msg(b), l.size());
            }
            batch.flush_all();
            let m = (*dest).remote.take_all();
            assert!(!m.is_null());
            assert!(
                <MsgLink as crate::remote::Link>::next(m).is_null(),
                "one RemoteBatch message"
            );
            assert!(heap::is_batch_msg(m));
            for &b in &blocks {
                let line = core::slice::from_raw_parts(b, 64);
                assert!(
                    line.iter().all(|&x| x == 0xAB),
                    "out-of-band RemoteBatch must not write any freed block"
                );
            }
            assert_eq!(drain_msgs_for_test(heap.inner(), &mut local, hint, m), 1);
            assert_eq!(heap.stats().allocated_bytes, l.size());
            heap.deallocate(keep.cast(), l);
        }
        local.release_all(hint);
        assert_eq!(heap.stats().allocated_bytes, 0);
    }

    #[test]
    fn overflow_past_max_open_batches_evicts_fullest_and_fallback_coalesces_group() {
        let _g = serial();
        let heap = heap::LocalHeap::new();
        let l = Layout::new::<[u8; 64]>();
        let keep = heap.allocate(l).unwrap(); // keeps the page in use
        let mut batch = BatchCache::new();
        let mut local = LocalBatches::new();
        // Open `MAX_OPEN_BATCHES` distinct non-colliding slots, giving slot 2 the
        // fullest open batch (3 blocks), then add to a 9th destination: slot 2 must
        // be evicted and flushed while `open_batches` stays capped at `MAX_OPEN_BATCHES`.
        let mut dests: Vec<*mut Record> = Vec::new();
        let mut used_slots = std::collections::BTreeSet::new();
        while dests.len() <= MAX_OPEN_BATCHES as usize {
            let r = new_record();
            let idx = BatchCache::slot_index(r);
            if used_slots.insert(idx) {
                dests.push(r);
            }
        }
        let hint = shard_hint(dests[0]);
        // SAFETY: live blocks of `heap`, dedicated mailbox records.
        unsafe {
            for (k, &d) in dests[..MAX_OPEN_BATCHES as usize].iter().enumerate() {
                let n = if k == 2 { 3 } else { 1 };
                for _ in 0..n {
                    let p = heap.allocate(l).unwrap().cast::<u8>().as_ptr();
                    batch.add(&mut local, hint, d, heap::small_msg(p), l.size());
                }
            }
            assert_eq!(batch.open_batches, MAX_OPEN_BATCHES);
            let ninth_dest = dests[MAX_OPEN_BATCHES as usize];
            let p9 = heap.allocate(l).unwrap().cast::<u8>().as_ptr();
            batch.add(&mut local, hint, ninth_dest, heap::small_msg(p9), l.size());
            assert_eq!(
                batch.open_batches, MAX_OPEN_BATCHES,
                "open_batches cap must never be exceeded"
            );
            // Destination 2 (the fullest open batch) must have been evicted & flushed.
            let m2 = (*dests[2]).remote.take_all();
            assert!(!m2.is_null() && heap::is_batch_msg(m2));
            assert_eq!((*heap::untag_batch_msg(m2)).count, 3);
            assert_eq!(drain_msgs_for_test(heap.inner(), &mut local, hint, m2), 1);

            // Also verify `append_fallback` coalesces same-page frees into one `group_msg`
            // (used when `BATCH_POOL` is empty at `MAX_BATCH_SLABS`).
            batch.flush_all();
            for &d in &dests {
                let m = (*d).remote.take_all();
                drain_msgs_for_test(heap.inner(), &mut local, hint, m);
            }
            let fb_dest = dests[0];
            let fb_slot = BatchCache::slot_index(fb_dest);
            batch.slots[fb_slot].dest = fb_dest;
            batch.occupied[fb_slot >> 6] |= 1u64 << (fb_slot & 63);
            let blocks: Vec<*mut u8> = (0..8)
                .map(|_| heap.allocate(l).unwrap().cast::<u8>().as_ptr())
                .collect();
            for &b in &blocks {
                batch.append_fallback(fb_slot, heap::small_msg(b), l.size());
            }
            batch.flush_all();
            let m_fb = (*fb_dest).remote.take_all();
            assert!(!m_fb.is_null());
            assert!(
                <MsgLink as crate::remote::Link>::next(m_fb).is_null(),
                "fallback frees on one page coalesce into one group_msg"
            );
            assert_ne!(m_fb.addr() & heap::GROUP_MSG, 0);
            assert_eq!(drain_msgs_for_test(heap.inner(), &mut local, hint, m_fb), 1);
            heap.deallocate(keep.cast(), l);
        }
        local.release_all(hint);
        assert_eq!(heap.stats().allocated_bytes, 0);
    }

    /// Trims every warm parked heap, so a test starts with none.
    fn cool_all() {
        let mut g = POOL.lock();
        while let Some(rm) = g.pop_where(|rm| warm(record_of(rm))) {
            // SAFETY: under the pool lock; parked again at once.
            unsafe {
                let r = record_of(rm);
                unwarm(r);
                (*(*r).inner.get()).trim();
                g.park(rm);
            }
        }
        assert_eq!(WARM.load(Relaxed), 0);
    }

    fn parked(r: &Sent<Record>) -> bool {
        // SAFETY: records are never freed.
        let rm = unsafe { &raw mut (*r.0.cast_mut()).remote };
        POOL.lock().contains(rm)
    }

    #[test]
    fn exit_keeps_an_empty_heap_warm() {
        let _s = serial();
        cool_all();
        let r = std::thread::spawn(|| {
            let mut small: Vec<u8, ShardAlloc> = Vec::new_in(ShardAlloc::new());
            small.extend_from_slice(&[1; 200]);
            let mut big: Vec<u8, ShardAlloc> = Vec::new_in(ShardAlloc::new());
            big.resize(2 << 20, 2);
            drop((small, big));
            current_record()
        })
        .join()
        .unwrap();
        let s = record_stats(r);
        assert!(parked(&r));
        assert!(
            is_warm(s) && s.segments == 1,
            "one segment kept for the next thread, the large mapping released: {s:?}"
        );
        assert_eq!(WARM.load(Relaxed), 1);
    }

    #[test]
    fn warm_heaps_are_capped_and_adoption_takes_one() {
        let _s = serial();
        cool_all();
        let n = WARM_HEAPS + 2;
        let go = std::sync::Arc::new(std::sync::Barrier::new(n));
        let rs: Vec<Sent<Record>> = (0..n)
            .map(|_| {
                let go = go.clone();
                std::thread::spawn(move || {
                    drop(Box::new_in([1u8; 100], ShardAlloc::new()));
                    go.wait(); // all alive at once: no adoption among them
                    current_record()
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|t| t.join().unwrap())
            .collect();
        let stats: Vec<Stats> = rs.iter().map(|&r| record_stats(r)).collect();
        assert!(stats.iter().all(|&s| is_warm(s)));
        let kept = stats.iter().filter(|s| s.mapped_bytes > 0).count();
        assert_eq!(kept, WARM_HEAPS, "the rest gave their memory back");
        assert_eq!(WARM.load(Relaxed), WARM_HEAPS);
        std::thread::spawn(|| {
            drop(Box::new_in(1u8, ShardAlloc::new()));
            assert_eq!(WARM.load(Relaxed), WARM_HEAPS - 1, "adopted a warm heap");
            let s = ShardAlloc::stats();
            assert!(s.mapped_bytes > 0);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn exit_keeps_a_heap_with_live_blocks() {
        let _s = serial();
        let (r, p) = std::thread::spawn(|| {
            // The pointer from `allocate` itself, as collections keep it: it has
            // the provenance the allocator needs to find the block's page on
            // free (a pointer taken from a reference to the block would not).
            let l = Layout::new::<[u8; 1000]>();
            let b = ShardAlloc::new().allocate(l).unwrap().cast::<u8>();
            // SAFETY: a fresh block of 1000 bytes.
            unsafe { b.as_ptr().write_bytes(7, 1000) };
            (current_record(), Sent(b.as_ptr().cast_const()))
        })
        .join()
        .unwrap();
        let s = record_stats(r);
        assert!(s.allocated_bytes >= 1000 && s.mapped_bytes > 0);
        assert!(parked(&r), "an exited thread's heap waits in the pool");
        // SAFETY: the leaked block stays mapped with its record.
        let bytes = unsafe { core::slice::from_raw_parts(p.0, 1000) };
        assert!(bytes.iter().all(|&b| b == 7));
        // Freed here, on another thread, into the parked heap: it empties and
        // keeps only what a warm heap keeps.
        // SAFETY: allocated on the exited thread with this layout.
        unsafe {
            ShardAlloc::new().deallocate(
                NonNull::new(p.0.cast_mut()).unwrap(),
                Layout::new::<[u8; 1000]>(),
            )
        };
        ShardAlloc::maintain();
        assert!(is_warm(record_stats(r)), "{:?}", record_stats(r));
    }

    struct LateVec(core::cell::RefCell<Option<Vec<u8, ShardAlloc>>>);
    impl Drop for LateVec {
        fn drop(&mut self) {
            drop(self.0.borrow_mut().take());
        }
    }
    thread_local!(static LATE_SMALL: LateVec = const { LateVec(core::cell::RefCell::new(None)) });
    thread_local!(static LATE_LARGE: LateVec = const { LateVec(core::cell::RefCell::new(None)) });

    #[test]
    fn frees_after_the_exit_guard_still_empty_the_heap() {
        let _s = serial();
        let r = std::thread::spawn(|| {
            // Registered before the exit guard, so destroyed after it (Linux).
            LATE_SMALL.with(|_| ());
            LATE_LARGE.with(|_| ());
            let mut small = Vec::new_in(ShardAlloc::new());
            small.extend_from_slice(&[1u8; 200]);
            let mut large = Vec::new_in(ShardAlloc::new());
            large.resize(1 << 20, 2u8);
            LATE_SMALL.with(|l| *l.0.borrow_mut() = Some(small));
            LATE_LARGE.with(|l| *l.0.borrow_mut() = Some(large));
            current_record()
        })
        .join()
        .unwrap();
        assert!(is_warm(record_stats(r)), "{:?}", record_stats(r));
    }

    #[test]
    fn a_fresh_thread_starts_on_the_empty_heap() {
        let _s = serial();
        std::thread::spawn(|| {
            let empty = (&raw const EMPTY.0).cast_mut();
            assert_eq!(CURRENT.with(Cell::get), empty, "no record before first use");
            assert_eq!(ShardAlloc::stats(), Stats::default());
            drop(Box::new_in(7u32, ShardAlloc::new()));
            let r = CURRENT.with(Cell::get);
            assert_ne!(r, empty, "the first allocation made a record");
            assert_eq!(r.addr() % PAGE, RECORD_OFFSET);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn the_inbox_has_a_cache_line_to_itself() {
        // Other threads push to it; the owner's heap fields are written on
        // every allocation. Sharing a line makes every push a coherence miss.
        let at = std::mem::offset_of!(Record, remote);
        assert_eq!((RECORD_OFFSET + at) % 64, 0, "starts a line");
        assert!(
            std::mem::offset_of!(Record, batch) >= at + 64,
            "nothing owner-written after it on its line"
        );
    }

    #[test]
    fn record_heaps_sit_clear_of_page_start_blocks() {
        let _s = serial();
        // The first block of every page starts 16 KiB-aligned; small classes put
        // their hottest block in the first KiB of a 4 KiB page. The heap's queue
        // heads and counters must not share those low 12 address bits, or each
        // store to that block stalls the next load of the heap (4K aliasing).
        drop(Box::new_in(0u8, ShardAlloc::new()));
        let off = current_record().0.addr() % PAGE;
        assert!(off >= 1024, "record heap at page offset {off:#x}");
        assert!(
            off + size_of::<Record>() <= RECORD_MAP_SIZE,
            "record heap exceeds its mapping"
        );
    }

    #[test]
    fn exited_thread_heap_is_parked_and_adopted() {
        let _s = serial();
        let a = std::thread::spawn(|| {
            drop(Box::new_in([1u8; 100], ShardAlloc::new()));
            current_record()
        })
        .join()
        .unwrap();
        assert!(parked(&a));
        // SAFETY: records are never freed.
        assert!(unsafe { (*a.0).remote.is_parked() });
        let b = std::thread::spawn(|| {
            drop(Box::new_in(1u64, ShardAlloc::new()));
            let r = current_record();
            // SAFETY: as above.
            let active = !unsafe { (*r.0).remote.is_parked() };
            (r, active, CURRENT.with(Cell::get) != empty())
        })
        .join()
        .unwrap();
        assert!(
            b.1 && b.2,
            "the adopting thread owns the record while it runs"
        );
        assert_eq!(
            b.0.0, a.0,
            "the parked heap was adopted, not a new one mapped"
        );
    }

    #[test]
    fn remote_frees_into_a_parked_heap_empty_it() {
        let _s = serial();
        let (tx, rx) = std::sync::mpsc::channel::<Vec<u8, ShardAlloc>>();
        let r = std::thread::spawn(move || {
            let mut big = Vec::new_in(ShardAlloc::new());
            big.resize(1 << 20, 1u8);
            tx.send(big).unwrap();
            for i in 0..1000 {
                let mut v = Vec::new_in(ShardAlloc::new());
                v.resize(8 + i % 500, 2u8);
                tx.send(v).unwrap();
            }
            current_record()
        })
        .join()
        .unwrap();
        assert!(parked(&r));
        assert!(record_stats(Sent(r.0)).allocated_bytes > 1 << 20);
        let r2 = Sent(r.0);
        std::thread::spawn(move || {
            drop(rx.into_iter().collect::<Vec<_>>());
            ShardAlloc::maintain(); // sends the last batches
        })
        .join()
        .unwrap();
        assert!(is_warm(record_stats(r2)), "{:?}", record_stats(r2));
    }

    #[test]
    fn remote_free_racing_owner_exit_frees_once() {
        let _s = serial();
        for round in 0..if cfg!(miri) { 2 } else { 20 } {
            let n = if cfg!(miri) { 30 } else { 1000 };
            let (txs, rxs): (Vec<_>, Vec<_>) = (0..3)
                .map(|_| std::sync::mpsc::channel::<Box<[u8; 48], ShardAlloc>>())
                .unzip();
            let freers: Vec<_> = rxs
                .into_iter()
                .map(|rx| {
                    std::thread::spawn(move || {
                        for b in rx {
                            assert!(b.iter().all(|&x| x == round as u8));
                        }
                    })
                })
                .collect();
            let owner = std::thread::spawn(move || {
                for i in 0..n {
                    txs[i % 3]
                        .send(Box::new_in([round as u8; 48], ShardAlloc::new()))
                        .unwrap();
                }
                current_record() // exits while the freers are still freeing
            });
            let r = owner.join().unwrap();
            for f in freers {
                f.join().unwrap();
            }
            let s = record_stats(r);
            assert_eq!(
                s.allocated_bytes, 0,
                "round {round}: every block freed exactly once"
            );
        }
    }

    #[test]
    fn records_are_distinct_and_registered_under_contention() {
        let _s = serial();
        // Alive at the same time, so none can adopt another's record.
        let all = std::sync::Arc::new(std::sync::Barrier::new(8));
        let rs: Vec<usize> = (0..8)
            .map(|_| {
                let all = all.clone();
                std::thread::spawn(move || {
                    drop(Box::new_in(1u64, ShardAlloc::new()));
                    all.wait();
                    current_record().0.addr()
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|t| t.join().unwrap())
            .collect();
        let set: std::collections::HashSet<_> = rs.iter().copied().collect();
        assert_eq!(set.len(), 8);
        let mut seen = 0;
        let mut r = RECORDS.load(Ordering::Acquire);
        while !r.is_null() {
            if set.contains(&r.addr()) {
                seen += 1;
            }
            // SAFETY: registered records are never freed.
            r = unsafe { (*r).next };
        }
        assert_eq!(seen, 8);
    }

    // ---- Wave 3 regression tests (T4: BatchCache, T6: fork vs CACHE lock) --

    #[test]
    fn t4_batch_cache_edge_cases() {
        let _g = serial();
        let heap = heap::LocalHeap::new();
        let dest = new_record();
        let mut batch = BatchCache::new();
        let mut local = LocalBatches::new();
        let hint = shard_hint(dest);

        // 1. Single small remote free travels in a 1-entry RemoteBatch.
        let l256 = Layout::new::<[u8; 256]>();
        let keep256 = heap.allocate(l256).unwrap();
        let b1 = heap.allocate(l256).unwrap().cast::<u8>().as_ptr();
        // SAFETY: live block of `heap`; `dest` is a dedicated mailbox.
        unsafe {
            assert!(!batch.add(&mut local, hint, dest, heap::small_msg(b1), l256.size()));
            batch.flush_all();
            let m = (*dest).remote.take_all();
            assert!(heap::is_batch_msg(m));
            assert_eq!((*heap::untag_batch_msg(m)).count, 1);
            assert_eq!(drain_msgs_for_test(heap.inner(), &mut local, hint, m), 1);
        }

        // 2. RemoteBatch filled past exact REMOTE_BATCH_CAP (510 -> closes & opens 2nd slab).
        let l64 = Layout::new::<[u8; 64]>();
        let keep64 = heap.allocate(l64).unwrap();
        let cap_plus = if cfg!(miri) {
            32
        } else {
            heap::REMOTE_BATCH_CAP + 5
        };
        let bs_many: Vec<*mut u8> = (0..cap_plus)
            .map(|_| heap.allocate(l64).unwrap().cast::<u8>().as_ptr())
            .collect();
        // SAFETY: live blocks of `heap`.
        unsafe {
            for &p in &bs_many {
                batch.add(&mut local, hint, dest, heap::small_msg(p), l64.size());
            }
            batch.flush_all();
            let m = (*dest).remote.take_all();
            assert!(!m.is_null());
            let msgs = drain_msgs_for_test(heap.inner(), &mut local, hint, m);
            if !cfg!(miri) {
                assert_eq!(msgs, 2, "510 full slab + 5-entry slab = 2 RemoteBatch msgs");
            }
            heap.deallocate(keep64.cast(), l64);
            heap.deallocate(keep256.cast(), l256);
        }
        assert_eq!(heap.stats().allocated_bytes, 0);

        // 3. Mixed small (64 B + 1 KiB) + medium + large in one slot.
        let l1k = Layout::new::<[u8; 1024]>();
        let lmed = Layout::from_size_align(256 << 10, 16).unwrap();
        let lbig = Layout::from_size_align(3 << 20, 16).unwrap();
        let g1 = heap.allocate(l64).unwrap().cast::<u8>().as_ptr();
        let g2 = heap.allocate(l64).unwrap().cast::<u8>().as_ptr();
        let c1 = heap.allocate(l1k).unwrap().cast::<u8>().as_ptr();
        let c2 = heap.allocate(l1k).unwrap().cast::<u8>().as_ptr();
        let m1 = heap.allocate(lmed).unwrap().cast::<u8>().as_ptr();
        let lg1 = heap.allocate(lbig).unwrap().cast::<u8>().as_ptr();
        // SAFETY: live blocks of `heap` (`LocalHeap` large header sits at `lg1 - PAGE`).
        unsafe {
            batch.add(&mut local, hint, dest, heap::small_msg(g1), l64.size());
            batch.add(&mut local, hint, dest, heap::small_msg(g2), l64.size());
            batch.add(&mut local, hint, dest, heap::small_msg(c1), l1k.size());
            batch.add(&mut local, hint, dest, heap::small_msg(c2), l1k.size());
            // Medium block triggers immediate flush due to >= SLOT_FLUSH_UNITS.
            assert!(batch.add(&mut local, hint, dest, heap::small_msg(m1), lmed.size()));
            // Large block triggers immediate flush due to unit saturation.
            let h = heap::large_header_before(lg1);
            assert!(batch.add(
                &mut local,
                hint,
                dest,
                heap::large_header_msg(h),
                lbig.size()
            ));
            let m = (*dest).remote.take_all();
            drain_msgs_for_test(heap.inner(), &mut local, hint, m);
        }
        assert_eq!(heap.stats().allocated_bytes, 0);

        // 4. Multi-slab 16 B burst: 4095 x 16 B blocks spanning 9 RemoteBatch slabs.
        if !cfg!(miri) {
            let l16 = Layout::new::<[u8; 16]>();
            let keep16 = heap.allocate(l16).unwrap();
            let b4095: Vec<*mut u8> = (0..4095)
                .map(|_| heap.allocate(l16).unwrap().cast::<u8>().as_ptr())
                .collect();
            // SAFETY: live 16 B blocks of `heap`.
            unsafe {
                for &p in &b4095 {
                    batch.add(&mut local, hint, dest, heap::small_msg(p), l16.size());
                }
                batch.flush_all();
                let m = (*dest).remote.take_all();
                drain_msgs_for_test(heap.inner(), &mut local, hint, m);
                heap.deallocate(keep16.cast(), l16);
            }
            assert_eq!(heap.stats().allocated_bytes, 0);
        }

        // 5. Two colliding destinations (find two records mapping to the same slot index).
        let mut records = Vec::new();
        let mut pair = None;
        for _ in 0..200 {
            let r = new_record();
            let idx = BatchCache::slot_index(r);
            if let Some(&prev) = records.iter().find(|&&p| BatchCache::slot_index(p) == idx) {
                pair = Some((prev, r));
                break;
            }
            records.push(r);
        }
        if let Some((d1, d2)) = pair {
            let p1 = heap.allocate(l64).unwrap().cast::<u8>().as_ptr();
            let p2 = heap.allocate(l64).unwrap().cast::<u8>().as_ptr();
            // SAFETY: live blocks; collision on `d2` must flush `d1`.
            unsafe {
                batch.add(&mut local, hint, d1, heap::small_msg(p1), l64.size());
                batch.add(&mut local, hint, d2, heap::small_msg(p2), l64.size());
                let m1 = (*d1).remote.take_all();
                assert!(
                    heap::is_batch_msg(m1),
                    "colliding slot must flush previous destination"
                );
                batch.flush_all();
                let m2 = (*d2).remote.take_all();
                assert!(heap::is_batch_msg(m2));
                drain_msgs_for_test(heap.inner(), &mut local, hint, m1);
                drain_msgs_for_test(heap.inner(), &mut local, hint, m2);
            }
            assert_eq!(heap.stats().allocated_bytes, 0);
        }
        local.release_all(hint);
    }

    #[cfg(all(target_os = "linux", not(miri)))]
    #[test]
    fn t7_fork_while_another_thread_holds_batch_pool_lock() {
        let _g = serial();
        // Ensure fork handlers are registered.
        drop(Box::new_in(1u64, ShardAlloc::new()));
        let (tx, rx) = std::sync::mpsc::channel();
        let holder = std::thread::spawn(move || {
            // SAFETY: paired unlock below.
            unsafe { crate::cache::lock_batch_shard_for_test(7) };
            tx.send(()).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(200));
            // SAFETY: lock held above.
            unsafe { crate::cache::unlock_batch_shard_for_test(7) };
        });
        rx.recv().unwrap();
        // SAFETY: fork; child touches `BATCH_POOL` (via pop/push on shard 7) and `_exit`s.
        match unsafe { libc::fork() } {
            0 => unsafe {
                let (h, n) = crate::cache::pop_batch_bulk(7, 2);
                if n > 0 {
                    let mut tail = h;
                    while !(*tail).next.is_null() {
                        tail = (*tail).next.cast();
                    }
                    crate::cache::push_batch_bulk(7, h, tail, n);
                }
                libc::_exit(0)
            },
            pid => {
                assert!(pid > 0);
                let mut st = 0;
                // SAFETY: waiting for our own child.
                assert_eq!(unsafe { libc::waitpid(pid, &mut st, 0) }, pid);
                assert!(libc::WIFEXITED(st) && libc::WEXITSTATUS(st) == 0);
            }
        }
        holder.join().unwrap();
    }

    #[cfg(all(target_os = "linux", not(miri)))]
    #[test]
    fn t6_fork_while_another_thread_holds_the_cache_lock() {
        let _g = serial();
        // Ensure fork handlers are registered.
        drop(Box::new_in(1u64, ShardAlloc::new()));
        let (tx, rx) = std::sync::mpsc::channel();
        let holder = std::thread::spawn(move || {
            // SAFETY: paired unlock below.
            unsafe { crate::cache::lock_for_fork() };
            tx.send(()).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(200));
            // SAFETY: lock held above.
            unsafe { crate::cache::unlock_for_fork() };
        });
        rx.recv().unwrap();
        // SAFETY: fork; child touches global cache via large alloc/trim and `_exit`s.
        match unsafe { libc::fork() } {
            0 => unsafe {
                let mut big: Vec<u8, ShardAlloc> = Vec::new_in(ShardAlloc::new());
                big.resize(3 << 20, 7);
                drop(big);
                ShardAlloc::trim();
                libc::_exit(0)
            },
            pid => {
                assert!(pid > 0);
                let mut st = 0;
                // SAFETY: waiting for our own child.
                assert_eq!(unsafe { libc::waitpid(pid, &mut st, 0) }, pid);
                assert!(libc::WIFEXITED(st) && libc::WEXITSTATUS(st) == 0);
            }
        }
        holder.join().unwrap();
    }
}
