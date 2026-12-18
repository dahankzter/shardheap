//! Operating-system memory: map, unmap, remap, purge.
//!
//! On Linux this is `mmap`/`munmap`/`mremap`/`madvise`. Under Miri, and on other
//! platforms, it falls back to the system allocator so the rest of the crate can
//! be checked by Miri. Mapped memory is always zeroed.

use core::ptr::NonNull;

/// OS page size assumed for alignment and rounding.
pub(crate) const PAGE: usize = 4096;

#[cfg(all(feature = "std", target_os = "linux", not(miri)))]
mod imp {
    use super::PAGE;
    use core::ptr::{self, NonNull};

    /// Saves and restores `errno` around a cold OS cleanup/advice syscall so
    /// `free()` never clobbers `errno` (POSIX.1-2024) and successful `malloc()`
    /// never leaks a harmless `madvise` failure into `errno`.
    #[inline(always)]
    unsafe fn preserving_errno<R>(f: impl FnOnce() -> R) -> R {
        // SAFETY: thread-local `errno` pointer.
        unsafe {
            let loc = libc::__errno_location();
            let saved = *loc;
            let r = f();
            *loc = saved;
            r
        }
    }

    /// # Safety
    /// `size` is a nonzero multiple of `PAGE`; `align` is a power of two `>= PAGE`.
    pub(crate) unsafe fn map_aligned(size: usize, align: usize) -> Option<NonNull<u8>> {
        debug_assert!(
            size.is_multiple_of(PAGE) && size > 0 && align.is_power_of_two() && align >= PAGE
        );
        let total = size.checked_add(align - PAGE)?;
        // SAFETY: anonymous private mapping, no aliasing with existing memory.
        // Preserves `errno` so fallback paths (e.g. `BatchPool::pop_bulk` during
        // `free()` or `ArenaPool` 64 MiB -> 1 MiB fallback) never clobber caller
        // `errno` on `MAP_FAILED`; C `malloc` sets `ENOMEM` explicitly on OOM.
        let raw = unsafe {
            preserving_errno(|| {
                libc::mmap(
                    ptr::null_mut(),
                    total,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            })
        };
        if raw == libc::MAP_FAILED {
            return None;
        }
        let raw = raw.cast::<u8>();
        let head = (align - (raw.addr() & (align - 1))) & (align - 1);
        let tail = total - head - size;
        // SAFETY: both trimmed ranges lie inside the mapping created above.
        unsafe {
            if head > 0 || tail > 0 {
                preserving_errno(|| {
                    if head > 0 {
                        libc::munmap(raw.cast(), head);
                    }
                    if tail > 0 {
                        libc::munmap(raw.add(head + size).cast(), tail);
                    }
                });
            }
        }
        NonNull::new(raw.wrapping_add(head))
    }

    /// Reserves `size` bytes of zeroed address space without committing it
    /// (`MAP_NORESERVE`): pages become resident as they are touched.
    ///
    /// # Safety
    /// `size` is a nonzero multiple of `PAGE`.
    pub(crate) unsafe fn reserve(size: usize) -> Option<NonNull<u8>> {
        // SAFETY: anonymous private mapping, no aliasing with existing memory.
        let raw = unsafe {
            libc::mmap(
                ptr::null_mut(),
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        (raw != libc::MAP_FAILED).then(|| NonNull::new(raw.cast()))?
    }

    /// # Safety
    /// `p` and `size` are a reservation from `reserve`, no longer used.
    pub(crate) unsafe fn unreserve(p: NonNull<u8>, size: usize) {
        // SAFETY: caller's contract.
        unsafe { preserving_errno(|| libc::munmap(p.as_ptr().cast(), size)) };
    }

    /// # Safety
    /// `p`/`size` describe a mapping returned by `map_aligned` or `remap`.
    pub(crate) unsafe fn unmap(p: NonNull<u8>, size: usize, _align: usize) {
        // SAFETY: caller guarantees the range is one of our mappings.
        unsafe { preserving_errno(|| libc::munmap(p.as_ptr().cast(), size)) };
    }

    /// Resizes a mapping, possibly moving it. Page alignment only.
    ///
    /// # Safety
    /// `p`/`old` describe a mapping from `map_aligned`/`remap`; `new` is a nonzero
    /// multiple of `PAGE`. On `None` the old mapping is untouched.
    pub(crate) unsafe fn remap(p: NonNull<u8>, old: usize, new: usize) -> Option<NonNull<u8>> {
        // SAFETY: caller guarantees the range is one of our mappings.
        let r = unsafe { libc::mremap(p.as_ptr().cast(), old, new, libc::MREMAP_MAYMOVE) };
        if r == libc::MAP_FAILED {
            None
        } else {
            NonNull::new(r.cast())
        }
    }

    /// Resizes a mapping strictly in place without moving it (preserving any
    /// alignment above `PAGE`).
    ///
    /// # Safety
    /// As `remap`.
    pub(crate) unsafe fn remap_in_place(p: NonNull<u8>, old: usize, new: usize) -> bool {
        // SAFETY: caller guarantees the range is one of our mappings.
        let r = unsafe { preserving_errno(|| libc::mremap(p.as_ptr().cast(), old, new, 0)) };
        r != libc::MAP_FAILED
    }

    /// Asks for (`true`) or refuses (`false`) transparent huge pages on a range.
    ///
    /// # Safety
    /// The range is one of our mappings.
    pub(crate) unsafe fn advise_huge(p: NonNull<u8>, size: usize, huge: bool) {
        let advice = if huge {
            libc::MADV_HUGEPAGE
        } else {
            libc::MADV_NOHUGEPAGE
        };
        // SAFETY: caller guarantees the range is ours. Failure (no THP support)
        // leaves the kernel's policy in place, which is harmless.
        unsafe { preserving_errno(|| libc::madvise(p.as_ptr().cast(), size, advice)) };
    }

    /// Returns the physical pages to the OS; returns `true` iff `madvise`
    /// succeeded, in which case the range is guaranteed to read as zero afterwards.
    ///
    /// # Safety
    /// The range lies inside one of our mappings and holds no live data.
    pub(crate) unsafe fn purge(p: NonNull<u8>, size: usize) -> bool {
        // SAFETY: caller guarantees the range is ours and unused.
        unsafe {
            preserving_errno(|| libc::madvise(p.as_ptr().cast(), size, libc::MADV_DONTNEED) == 0)
        }
    }

    /// Milliseconds on a monotonic clock. The coarse clock is read from the
    /// vDSO without a syscall, in a few nanoseconds; its resolution (a few
    /// milliseconds) is plenty for purge epochs.
    pub(crate) fn now_ms() -> u64 {
        let mut t = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: plain clock read into a local.
        unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC_COARSE, &mut t) };
        t.tv_sec as u64 * 1000 + t.tv_nsec as u64 / 1_000_000
    }
}

#[cfg(all(feature = "std", not(all(target_os = "linux", not(miri)))))]
mod imp {
    use core::ptr::NonNull;
    // `System`, not the global allocator: that may be shardheap itself.
    use std::alloc::{GlobalAlloc, Layout, System};

    pub(crate) unsafe fn map_aligned(size: usize, align: usize) -> Option<NonNull<u8>> {
        let layout = Layout::from_size_align(size, align).ok()?;
        // SAFETY: `size > 0`.
        NonNull::new(unsafe { System.alloc_zeroed(layout) })
    }

    pub(crate) unsafe fn unmap(p: NonNull<u8>, size: usize, align: usize) {
        // SAFETY: allocated by `map_aligned` with this exact layout.
        unsafe { System.dealloc(p.as_ptr(), Layout::from_size_align_unchecked(size, align)) }
    }

    pub(crate) unsafe fn reserve(size: usize) -> Option<NonNull<u8>> {
        // SAFETY: caller's contract.
        unsafe { map_aligned(size, super::PAGE) }
    }

    pub(crate) unsafe fn unreserve(p: NonNull<u8>, size: usize) {
        // SAFETY: caller's contract: a reservation from `reserve`.
        unsafe { unmap(p, size, super::PAGE) }
    }

    pub(crate) unsafe fn remap(_p: NonNull<u8>, _old: usize, _new: usize) -> Option<NonNull<u8>> {
        None
    }

    pub(crate) unsafe fn remap_in_place(_p: NonNull<u8>, _old: usize, _new: usize) -> bool {
        false
    }

    pub(crate) unsafe fn purge(_p: NonNull<u8>, _size: usize) -> bool {
        false
    }

    pub(crate) unsafe fn advise_huge(_p: NonNull<u8>, _size: usize, _huge: bool) {}

    pub(crate) fn now_ms() -> u64 {
        static BASE: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        BASE.get_or_init(std::time::Instant::now)
            .elapsed()
            .as_millis() as u64
    }
}

#[cfg(not(feature = "std"))]
mod bare_metal {
    use core::ptr::{self, NonNull};
    use core::sync::atomic::{AtomicPtr, Ordering};

    /// Platform hooks supplying physical/virtual memory pages, a millisecond
    /// monotonic clock, and a per-CPU shard pointer slot in `#![no_std]`
    /// bare-metal environments.
    ///
    /// Register once during early boot via [`register_bare_metal_backend`]
    /// before using [`Os`](crate::Os), [`LocalHeap::new`](crate::LocalHeap::new),
    /// [`Arena::new`](crate::Arena::new), or [`ShardAlloc`](crate::ShardAlloc).
    /// Note that [`LocalHeap::with_region`](crate::LocalHeap::with_region) does
    /// not require a registered backend unless `Os` or `ShardAlloc` is also used.
    #[derive(Clone, Copy, Debug)]
    pub struct BareMetalBackend {
        /// Maps `size` bytes (a nonzero multiple of 4096) aligned to `align`
        /// (a power of two `>= 4096`), guaranteed zero-initialized.
        ///
        /// Must be safe to call concurrently from multiple CPUs and must never
        /// re-enter `ShardAlloc`. Returns `None` on out-of-memory.
        pub map_aligned: unsafe fn(size: usize, align: usize) -> Option<NonNull<u8>>,
        /// Releases a mapping previously returned by `map_aligned` with the
        /// exact `size` and `align`.
        pub unmap: unsafe fn(ptr: NonNull<u8>, size: usize, align: usize),
        /// Returns monotonic uptime in milliseconds for idle-segment purge
        /// epochs. Returning `0` disables time-based purging cleanly.
        pub now_ms: fn() -> u64,
        /// Reads the current CPU's `ShardAlloc` record pointer. Must return
        /// null before the first `set_current_shard` call on this CPU.
        pub current_shard: fn() -> *mut (),
        /// Stores the current CPU's `ShardAlloc` record pointer (for example
        /// into a per-CPU control block via `%gs:0` or `TPIDR_EL1`).
        pub set_current_shard: fn(*mut ()),
        /// Optional fatal error handler invoked on allocator misuse or
        /// unrecoverable metadata OOM. Panics if `None`.
        pub on_fatal: Option<fn(&'static str) -> !>,
    }

    static BACKEND: AtomicPtr<BareMetalBackend> = AtomicPtr::new(ptr::null_mut());

    /// Registers the active bare-metal OS backend.
    ///
    /// # Safety
    /// - `backend` must remain valid for the rest of the program (`'static`).
    /// - All function pointers in `backend` must uphold their documented
    ///   contracts (zero-initialized aligned mappings, thread-safety across
    ///   CPUs, and non-reentrancy into `ShardAlloc`).
    /// - Must not be swapped while live mappings from a previous backend exist.
    pub unsafe fn register_bare_metal_backend(backend: &'static BareMetalBackend) {
        BACKEND.store(core::ptr::from_ref(backend).cast_mut(), Ordering::Release);
    }

    #[inline(always)]
    fn backend() -> Option<&'static BareMetalBackend> {
        let p = BACKEND.load(Ordering::Acquire);
        if p.is_null() {
            None
        } else {
            // SAFETY: `register_bare_metal_backend` only stores valid `&'static BareMetalBackend` pointers.
            Some(unsafe { &*p })
        }
    }

    pub(crate) unsafe fn map_aligned(size: usize, align: usize) -> Option<NonNull<u8>> {
        let b = backend()?;
        // SAFETY: caller upholds `size` and `align` preconditions; backend upholds mapping contract.
        unsafe { (b.map_aligned)(size, align) }
    }

    pub(crate) unsafe fn unmap(p: NonNull<u8>, size: usize, align: usize) {
        if let Some(b) = backend() {
            // SAFETY: caller passes a live mapping created by `map_aligned`.
            unsafe { (b.unmap)(p, size, align) }
        }
    }

    pub(crate) unsafe fn remap(_p: NonNull<u8>, _old: usize, _new: usize) -> Option<NonNull<u8>> {
        None
    }

    pub(crate) unsafe fn remap_in_place(_p: NonNull<u8>, _old: usize, _new: usize) -> bool {
        false
    }

    pub(crate) unsafe fn purge(_p: NonNull<u8>, _size: usize) -> bool {
        false
    }

    pub(crate) unsafe fn advise_huge(_p: NonNull<u8>, _size: usize, _huge: bool) {}

    pub(crate) fn now_ms() -> u64 {
        backend().map_or(0, |b| (b.now_ms)())
    }

    #[inline(always)]
    pub(crate) fn current_shard() -> *mut () {
        backend().map_or(ptr::null_mut(), |b| (b.current_shard)())
    }

    #[inline(always)]
    pub(crate) fn set_current_shard(ptr: *mut ()) {
        if let Some(b) = backend() {
            (b.set_current_shard)(ptr);
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn fatal(msg: &'static str) -> ! {
        if let Some(b) = backend()
            && let Some(handler) = b.on_fatal
        {
            handler(msg)
        }
        panic!("{msg}")
    }
}

#[cfg(not(feature = "std"))]
pub use bare_metal::{BareMetalBackend, register_bare_metal_backend};

#[cfg(not(feature = "std"))]
use bare_metal as imp;

#[cfg(not(feature = "std"))]
pub(crate) use bare_metal::{current_shard, fatal, set_current_shard};

pub(crate) use imp::{advise_huge, map_aligned, now_ms, purge, remap, remap_in_place, unmap};
#[cfg(feature = "std")]
pub(crate) use imp::{reserve, unreserve};

use core::alloc::{AllocError, Allocator, Layout};

/// Memory straight from the operating system: every allocation is its own
/// mapping (`mmap` on Linux), rounded up to whole pages and zeroed.
///
/// Every call is a system call, so this is a chunk source for
/// [`Arena`](crate::Arena) (its default), not an allocator for objects.
#[derive(Clone, Copy, Debug, Default)]
pub struct Os;

/// The mapping size and alignment for `layout`. Every size between a request and
/// the length returned for it rounds to the same mapping, as `deallocate` needs.
#[inline]
fn os_layout(layout: Layout) -> Option<(usize, usize)> {
    let size = layout.size().max(1).checked_next_multiple_of(PAGE)?;
    Some((size, layout.align().max(PAGE)))
}

// SAFETY: each block is a fresh mapping of its own, valid until deallocated;
// `deallocate` unmaps exactly the mapping `allocate` made, because every layout
// that fits the block rounds to the same size.
unsafe impl Allocator for Os {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        let (size, align) = os_layout(layout).ok_or(AllocError)?;
        // SAFETY: nonzero multiple of PAGE; power-of-two alignment >= PAGE.
        let p = unsafe { map_aligned(size, align) }.ok_or(AllocError)?;
        Ok(NonNull::slice_from_raw_parts(p, size))
    }

    fn allocate_zeroed(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        self.allocate(layout) // fresh mappings are zeroed
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        // `allocate` succeeded with a layout that rounds the same way.
        if let Some((size, align)) = os_layout(layout) {
            // SAFETY: caller's contract: `ptr` is a mapping made by `allocate`.
            unsafe { unmap(ptr, size, align) }
        }
    }
}

/// Whether `remap` can ever succeed on this platform.
#[allow(dead_code)]
pub(crate) const CAN_REMAP: bool = cfg!(all(feature = "std", target_os = "linux", not(miri)));

#[allow(dead_code)]
fn _assert_signatures() {
    let _: unsafe fn(usize, usize) -> Option<NonNull<u8>> = map_aligned;
}

#[cfg(all(test, not(feature = "std")))]
mod bare_metal_tests {
    use super::*;
    use crate::{Arena, LocalHeap, ShardAlloc, StackArena};
    use core::alloc::{Allocator, GlobalAlloc, Layout};
    use core::cell::Cell;
    use core::mem::MaybeUninit;
    use core::ptr;
    use core::sync::atomic::{AtomicU64, Ordering};
    use std::alloc::System;

    static TEST_CLOCK_MS: AtomicU64 = AtomicU64::new(1);

    std::thread_local! {
        static SIM_PER_CPU_SHARD: Cell<*mut ()> = const { Cell::new(ptr::null_mut()) };
    }

    unsafe fn sim_map_aligned(size: usize, align: usize) -> Option<NonNull<u8>> {
        let layout = Layout::from_size_align(size, align).ok()?;
        // SAFETY: `size > 0` and valid layout.
        NonNull::new(unsafe { System.alloc_zeroed(layout) })
    }

    unsafe fn sim_unmap(ptr: NonNull<u8>, size: usize, align: usize) {
        // SAFETY: `ptr` was mapped by `sim_map_aligned` with `(size, align)`.
        unsafe { System.dealloc(ptr.as_ptr(), Layout::from_size_align_unchecked(size, align)) }
    }

    fn sim_now_ms() -> u64 {
        TEST_CLOCK_MS.load(Ordering::Relaxed)
    }

    fn sim_current_shard() -> *mut () {
        SIM_PER_CPU_SHARD.with(Cell::get)
    }

    fn sim_set_current_shard(ptr: *mut ()) {
        SIM_PER_CPU_SHARD.with(|c| c.set(ptr));
    }

    static SIM_BACKEND: BareMetalBackend = BareMetalBackend {
        map_aligned: sim_map_aligned,
        unmap: sim_unmap,
        now_ms: sim_now_ms,
        current_shard: sim_current_shard,
        set_current_shard: sim_set_current_shard,
        on_fatal: None,
    };

    fn ensure_backend() {
        static INIT: std::sync::Once = std::sync::Once::new();
        INIT.call_once(|| {
            // SAFETY: `SIM_BACKEND` is `'static`, thread-safe, and never re-enters `ShardAlloc`.
            unsafe { register_bare_metal_backend(&SIM_BACKEND) };
        });
    }

    #[test]
    fn local_heap_with_region_works_over_bare_metal_backend() {
        ensure_backend();
        let heap = LocalHeap::with_region(4 << 20, crate::HugePages::Auto).unwrap();
        let mut v: std::vec::Vec<u64, &LocalHeap> = std::vec::Vec::new_in(&heap);
        for i in 0..2000u64 {
            v.push(i * 7);
        }
        assert_eq!(v.len(), 2000);
        assert_eq!(v[1999], 1999 * 7);
        assert!(heap.in_region(v.as_ptr().cast()));

        let arena = Arena::new_in(&heap);
        let a_block = arena
            .allocate(Layout::from_size_align(512, 64).unwrap())
            .unwrap();
        assert_eq!(a_block.as_ptr().cast::<u8>().addr() % 64, 0);

        let reap = heap.reap();
        let r_block = reap
            .allocate(Layout::from_size_align(256, 16).unwrap())
            .unwrap();
        // SAFETY: allocated from `reap` above.
        unsafe { reap.deallocate(r_block.cast(), Layout::from_size_align(256, 16).unwrap()) };

        let mut stack_buf = [MaybeUninit::<u8>::uninit(); 256];
        let stack_arena = StackArena::with_fallback(&mut stack_buf, &heap);
        let s1 = stack_arena
            .allocate(Layout::from_size_align(128, 8).unwrap())
            .unwrap();
        assert!(stack_arena.contains(s1.as_ptr().cast()));
        let s2 = stack_arena
            .allocate(Layout::from_size_align(512, 8).unwrap())
            .unwrap();
        assert!(!stack_arena.contains(s2.as_ptr().cast()));
        // SAFETY: allocated above.
        unsafe {
            stack_arena.deallocate(s2.cast(), Layout::from_size_align(512, 8).unwrap());
            stack_arena.deallocate(s1.cast(), Layout::from_size_align(128, 8).unwrap());
        }
    }

    #[test]
    fn bare_metal_backend_supports_local_heap_arena_and_cross_core_shard_alloc() {
        ensure_backend();

        // 1. LocalHeap::new and Arena::new via BareMetalBackend.
        let heap = LocalHeap::new();
        let l64 = Layout::from_size_align(64, 64).unwrap();
        let p = heap.allocate(l64).unwrap();
        assert_eq!(p.as_ptr().cast::<u8>().addr() % 64, 0);
        // SAFETY: allocated above.
        unsafe { heap.deallocate(p.cast(), l64) };
        heap.trim();

        let arena = Arena::new();
        let ab = arena
            .allocate(Layout::from_size_align(1024, 16).unwrap())
            .unwrap();
        assert!(ab.len() >= 1024);

        // 2. ShardAlloc GlobalAlloc + Allocator + cross-core remote frees.
        let alloc = ShardAlloc::new();
        let g_layout = Layout::from_size_align(192, 16).unwrap();
        // SAFETY: nonzero size layout.
        let g_ptr = unsafe { alloc.alloc_zeroed(g_layout) };
        assert!(!g_ptr.is_null());
        // SAFETY: valid zeroed block of `g_layout.size()` bytes.
        let slice = unsafe { core::slice::from_raw_parts(g_ptr, g_layout.size()) };
        assert!(slice.iter().all(|&b| b == 0));
        // SAFETY: live ShardAlloc block.
        assert!(unsafe { ShardAlloc::usable_size(NonNull::new(g_ptr).unwrap()) } >= 192);
        // SAFETY: live ShardAlloc block allocated with `g_layout`.
        unsafe { alloc.dealloc(g_ptr, g_layout) };

        // Spawn simulated second CPU core: allocate on core A, free on core B.
        struct SendPtr(NonNull<u8>, Layout);
        // SAFETY: ownership transferred exclusively to receiver thread.
        unsafe impl Send for SendPtr {}

        let mut ptrs = std::vec::Vec::new();
        for sz in [16usize, 64, 256, 2048, 65536] {
            let l = Layout::from_size_align(sz, 16).unwrap();
            let b = alloc.allocate(l).unwrap();
            ptrs.push(SendPtr(b.cast(), l));
        }

        let handle = std::thread::spawn(move || {
            let remote_alloc = ShardAlloc::new();
            for SendPtr(ptr, layout) in ptrs {
                // SAFETY: valid live ShardAlloc blocks transferred from owner core.
                unsafe { remote_alloc.deallocate(ptr, layout) };
            }
            ShardAlloc::park_current_core();
        });
        handle.join().unwrap();

        ShardAlloc::maintain();
        ShardAlloc::trim();
    }
}
