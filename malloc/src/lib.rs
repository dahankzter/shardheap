//! `malloc`, `free` and the rest of the C/C++ allocation API over shardheap's
//! [`ShardAlloc`], built as a shared library for `LD_PRELOAD`:
//!
//! ```text
//! RUSTFLAGS='-Z tls-model=initial-exec -C link-arg=-Wl,-Bsymbolic -C llvm-args=-align-loops=64 -C llvm-args=-align-all-functions=6' \
//!     CARGO_TARGET_DIR=target-malloc cargo +nightly build --release -p shardheap-malloc
//! LD_PRELOAD=target-malloc/release/libshardheap_malloc.so some-program
//! ```
//!
//! Built with the initial-exec TLS model, the library reads its thread-local
//! without a call to `__tls_get_addr`; it must then be loaded at startup
//! (`LD_PRELOAD` or linked), not with `dlopen`.

use core::alloc::{GlobalAlloc, Layout};
use core::ptr::{self, NonNull};
use core::sync::atomic::{AtomicPtr, Ordering};

use libc::{c_int, c_void, size_t};
use shardheap::ShardAlloc;

/// `max_align_t` on the supported targets.
const MIN_ALIGN: usize = 16;
const PAGE: usize = 4096;

static A: ShardAlloc = ShardAlloc::new();

#[cold]
#[inline(never)]
fn set_errno(e: c_int) {
    // SAFETY: the calling thread's errno.
    unsafe { *libc::__errno_location() = e };
}

#[cold]
#[inline(never)]
extern "C" fn oom() -> *mut c_void {
    set_errno(libc::ENOMEM);
    ptr::null_mut()
}

/// `size` bytes aligned to `align` (at least 16), or null without touching `errno`.
#[inline(always)]
fn alloc_raw(size: usize, align: usize, zeroed: bool) -> *mut c_void {
    let Ok(l) = Layout::from_size_align(size.max(1), align.max(MIN_ALIGN)) else {
        return ptr::null_mut();
    };
    // SAFETY: a nonzero layout.
    let p = unsafe {
        if zeroed {
            ShardAlloc::_alloc_zeroed_exact(l)
        } else {
            A.alloc(l)
        }
    };
    p.cast()
}

/// `size` bytes aligned to `align` (at least 16), or null with `ENOMEM`.
#[inline(always)]
fn alloc(size: usize, align: usize, zeroed: bool) -> *mut c_void {
    let p = alloc_raw(size, align, zeroed);
    if p.is_null() {
        return oom();
    }
    p
}

/// # Safety
/// The C contract of `malloc`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn malloc(size: size_t) -> *mut c_void {
    if size <= 1024
        && let Some(p) = ShardAlloc::_alloc_small_fast(size)
    {
        return p.as_ptr().cast();
    }
    malloc_slow(size)
}

#[cold]
#[inline(never)]
extern "C" fn malloc_slow(size: usize) -> *mut c_void {
    if size > 1024
        && let Some(p) = ShardAlloc::_alloc_bytes_fast(size)
    {
        return p.as_ptr().cast();
    }
    alloc(size, MIN_ALIGN, false)
}

/// # Safety
/// The C contract of `free`: `p` is null or a live block from this library.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn free(p: *mut c_void) {
    if let Some(p) = NonNull::new(p.cast::<u8>()) {
        // SAFETY: caller's contract.
        unsafe { ShardAlloc::free_unsized(p) }
    }
}

/// # Safety
/// The C contract of `calloc`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn calloc(n: size_t, size: size_t) -> *mut c_void {
    const HALF_MAX: usize = (1usize << (usize::BITS / 2)) - 1;
    let total = if (n | size) <= HALF_MAX {
        n * size
    } else {
        match n.checked_mul(size) {
            Some(t) => t,
            None => return oom(),
        }
    };
    if let Some(p) = ShardAlloc::_alloc_zeroed_fast(total) {
        return p.as_ptr().cast();
    }
    calloc_slow(total)
}

#[cold]
#[inline(never)]
extern "C" fn calloc_slow(total: usize) -> *mut c_void {
    alloc(total, MIN_ALIGN, true)
}

/// In place when `size` fits the block and uses at least half of it, or when a
/// local medium span can extend into adjacent free slots; else a new block, the
/// bytes copied, the old block freed. `realloc(p, 0)` frees `p` and returns
/// null, as glibc does.
///
/// # Safety
/// The C contract of `realloc`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn realloc(p: *mut c_void, size: size_t) -> *mut c_void {
    let Some(old) = NonNull::new(p.cast::<u8>()) else {
        return alloc(size, MIN_ALIGN, false);
    };
    // SAFETY: caller's contract: `p` is a live block from this library.
    unsafe {
        if size == 0 {
            ShardAlloc::free_unsized(old);
            return ptr::null_mut();
        }
        let usable = ShardAlloc::usable_size(old);
        if size <= usable && size >= usable / 2 {
            return p;
        }
        if size > usable && ShardAlloc::_try_grow_medium_in_place(old, size) {
            return p;
        }
        let new = alloc(size, MIN_ALIGN, false);
        if !new.is_null() {
            ptr::copy_nonoverlapping(old.as_ptr(), new.cast::<u8>(), usable.min(size));
            ShardAlloc::free_unsized(old);
        }
        new
    }
}

/// # Safety
/// The C contract of `reallocarray`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn reallocarray(p: *mut c_void, n: size_t, size: size_t) -> *mut c_void {
    match n.checked_mul(size) {
        // SAFETY: caller's contract.
        Some(total) => unsafe { realloc(p, total) },
        None => oom(),
    }
}

/// # Safety
/// The C contract of `posix_memalign`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn posix_memalign(
    out: *mut *mut c_void,
    align: size_t,
    size: size_t,
) -> c_int {
    if !align.is_power_of_two() || !align.is_multiple_of(size_of::<*mut c_void>()) {
        return libc::EINVAL;
    }
    let p = if align <= MIN_ALIGN {
        match ShardAlloc::_alloc_bytes_fast(size) {
            Some(p) => p.as_ptr().cast(),
            None => posix_memalign_slow(size, MIN_ALIGN),
        }
    } else {
        posix_memalign_slow(size, align)
    };
    if p.is_null() {
        return libc::ENOMEM;
    }
    // SAFETY: caller's contract: `out` is writable.
    unsafe { *out = p };
    0
}

/// Slow path for `posix_memalign`: preserves `errno` across `mmap` failures as
/// required by POSIX (returns error code directly, never modifies `errno`).
#[cold]
#[inline(never)]
extern "C" fn posix_memalign_slow(size: usize, align: usize) -> *mut c_void {
    // SAFETY: thread-local errno pointer.
    unsafe {
        let loc = libc::__errno_location();
        let saved = *loc;
        let p = alloc_raw(size, align, false);
        *loc = saved;
        p
    }
}

/// # Safety
/// The C contract of `aligned_alloc`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aligned_alloc(align: size_t, size: size_t) -> *mut c_void {
    if !align.is_power_of_two() {
        set_errno(libc::EINVAL);
        return ptr::null_mut();
    }
    if align <= MIN_ALIGN
        && let Some(p) = ShardAlloc::_alloc_bytes_fast(size)
    {
        return p.as_ptr().cast();
    }
    alloc(size, align, false)
}

/// Like glibc, rounds an alignment that is not a power of two up to one.
///
/// # Safety
/// The C contract of `memalign`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn memalign(align: size_t, size: size_t) -> *mut c_void {
    if align <= MIN_ALIGN
        && let Some(p) = ShardAlloc::_alloc_bytes_fast(size)
    {
        return p.as_ptr().cast();
    }
    memalign_slow(align, size)
}

#[cold]
#[inline(never)]
extern "C" fn memalign_slow(align: usize, size: usize) -> *mut c_void {
    match align.checked_next_power_of_two() {
        Some(a) => alloc(size, a, false),
        None => {
            set_errno(libc::EINVAL);
            ptr::null_mut()
        }
    }
}

/// # Safety
/// The C contract of `valloc`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn valloc(size: size_t) -> *mut c_void {
    alloc(size, PAGE, false)
}

/// # Safety
/// The C contract of `pvalloc`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvalloc(size: size_t) -> *mut c_void {
    match size.max(1).checked_next_multiple_of(PAGE) {
        Some(s) => alloc(s, PAGE, false),
        None => oom(),
    }
}

/// # Safety
/// The C contract of `malloc_usable_size`: `p` is null or a live block from
/// this library.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn malloc_usable_size(p: *mut c_void) -> size_t {
    match NonNull::new(p.cast::<u8>()) {
        // SAFETY: caller's contract.
        Some(p) => unsafe { ShardAlloc::usable_size(p) },
        None => 0,
    }
}

/// Returns this thread's free memory to the OS ([`ShardAlloc::trim`]).
///
/// # Safety
/// None beyond the C contract.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn malloc_trim(_pad: size_t) -> c_int {
    ShardAlloc::trim();
    1
}

// ---- C++ operator new / delete overrides (Itanium ABI) ---------------------
//
// Overriding C++ operators avoids an extra PLT hop through libstdc++ on every
// `new`/`delete`. Sized deletes (`_ZdlPvm`, `_ZdaPvm`, aligned sized deletes)
// delegate to `free` (unsized) so real-world C++ programs with mismatched
// sized deletes remain safe (like glibc) while sharing the leaf `free` fast path.

type NewHandlerFn = unsafe extern "C-unwind" fn();
type GetNewHandlerFn = unsafe extern "C" fn() -> Option<NewHandlerFn>;
type NextNewFn = unsafe extern "C-unwind" fn(size_t) -> *mut c_void;
type NextNewNothrowFn = unsafe extern "C" fn(size_t, *const c_void) -> *mut c_void;
type NextNewAlignNothrowFn = unsafe extern "C" fn(size_t, size_t, *const c_void) -> *mut c_void;

/// Sentinel indicating `dlsym` was already attempted and returned null.
const SYM_UNRESOLVED: *mut c_void = ptr::without_provenance_mut(1);

static GET_NEW_HANDLER_SYM: AtomicPtr<c_void> = AtomicPtr::new(SYM_UNRESOLVED);
static NEXT_NEW_SYM: AtomicPtr<c_void> = AtomicPtr::new(SYM_UNRESOLVED);
static NEXT_NEW_NOTHROW_SYM: AtomicPtr<c_void> = AtomicPtr::new(SYM_UNRESOLVED);
static NEXT_NEW_ALIGN_NOTHROW_SYM: AtomicPtr<c_void> = AtomicPtr::new(SYM_UNRESOLVED);

#[cold]
fn resolve_next(cache: &AtomicPtr<c_void>, name: &core::ffi::CStr) -> *mut c_void {
    let p = cache.load(Ordering::Acquire);
    if p != SYM_UNRESOLVED {
        return p;
    }
    // SAFETY: valid C string; `RTLD_NEXT` searches subsequent loaded shared objects.
    let sym = unsafe { libc::dlsym(libc::RTLD_NEXT, name.as_ptr()) };
    cache.store(sym, Ordering::Release);
    sym
}

#[cold]
fn current_new_handler() -> Option<NewHandlerFn> {
    let sym = resolve_next(&GET_NEW_HANDLER_SYM, c"_ZSt15get_new_handlerv");
    if sym.is_null() {
        return None;
    }
    // SAFETY: `_ZSt15get_new_handlerv` has C++ signature `std::new_handler (*)() noexcept`.
    let get: GetNewHandlerFn = unsafe { core::mem::transmute(sym) };
    // SAFETY: calling libstdc++'s `std::get_new_handler()`.
    unsafe { get() }
}

/// Cold slow path for throwing C++ `operator new`: tries normal allocation
/// first, then runs the C++ `std::get_new_handler()` retry loop on OOM, and
/// finally delegates to libstdc++'s `_Znwm(usize::MAX)` to throw `std::bad_alloc`.
/// Marked `extern "C-unwind"` so foreign C++ exceptions propagate soundly under
/// RFC 2945 (`panic=unwind` default; non-throwing cold helpers stay `extern "C"`).
#[cold]
#[inline(never)]
extern "C-unwind" fn cpp_new_slow(size: usize, align: usize) -> *mut c_void {
    if size > 1024
        && align <= MIN_ALIGN
        && let Some(p) = ShardAlloc::_alloc_bytes_fast(size)
    {
        return p.as_ptr().cast();
    }
    let p = alloc_raw(size, align, false);
    if !p.is_null() {
        return p;
    }
    loop {
        match current_new_handler() {
            Some(handler) => {
                // SAFETY: user-installed `std::new_handler` (may free memory,
                // uninstall itself, throw `std::bad_alloc`, or abort).
                unsafe { handler() };
                let p = alloc_raw(size, align, false);
                if !p.is_null() {
                    return p;
                }
            }
            None => {
                let sym = resolve_next(&NEXT_NEW_SYM, c"_Znwm");
                if !sym.is_null() {
                    // SAFETY: libstdc++'s `operator new(size_t)`; with no
                    // new_handler installed, `usize::MAX` throws `std::bad_alloc`.
                    let next_new: NextNewFn = unsafe { core::mem::transmute(sym) };
                    return unsafe { next_new(usize::MAX) };
                }
                std::process::abort();
            }
        }
    }
}

/// Cold slow path for nothrow C++ `operator new`: tries allocation first; on
/// OOM delegates `(size[, align], nt)` to `RTLD_NEXT`'s nothrow `operator new`,
/// whose C++ `try { return ::operator new(...); } catch (...) { return nullptr; }`
/// invokes our interposed throwing `operator new` (running `std::new_handler`)
/// and catches `std::bad_alloc` cleanly without aborting.
#[cold]
#[inline(never)]
extern "C" fn cpp_new_nothrow_slow(
    size: usize,
    align: usize,
    aligned: bool,
    nt: *const c_void,
) -> *mut c_void {
    if size > 1024
        && align <= MIN_ALIGN
        && let Some(p) = ShardAlloc::_alloc_bytes_fast(size)
    {
        return p.as_ptr().cast();
    }
    let p = alloc_raw(size, align, false);
    if !p.is_null() {
        return p;
    }
    if aligned {
        let sym = resolve_next(
            &NEXT_NEW_ALIGN_NOTHROW_SYM,
            c"_ZnwmSt11align_val_tRKSt9nothrow_t",
        );
        if !sym.is_null() {
            // SAFETY: libstdc++'s aligned nothrow `operator new`, `noexcept`.
            let next: NextNewAlignNothrowFn = unsafe { core::mem::transmute(sym) };
            return unsafe { next(size, align, nt) };
        }
    } else {
        let sym = resolve_next(&NEXT_NEW_NOTHROW_SYM, c"_ZnwmRKSt9nothrow_t");
        if !sym.is_null() {
            // SAFETY: libstdc++'s nothrow `operator new`, `noexcept`.
            let next: NextNewNothrowFn = unsafe { core::mem::transmute(sym) };
            return unsafe { next(size, nt) };
        }
    }
    ptr::null_mut()
}

/// `operator new(size_t)`
///
/// # Safety
/// The C++ contract of `operator new`.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn _Znwm(size: size_t) -> *mut c_void {
    if size <= 1024
        && let Some(p) = ShardAlloc::_alloc_small_fast(size)
    {
        return p.as_ptr().cast();
    }
    cpp_new_slow(size, MIN_ALIGN)
}

/// `operator new[](size_t)`
///
/// # Safety
/// The C++ contract of `operator new[]`.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn _Znam(size: size_t) -> *mut c_void {
    if size <= 1024
        && let Some(p) = ShardAlloc::_alloc_small_fast(size)
    {
        return p.as_ptr().cast();
    }
    cpp_new_slow(size, MIN_ALIGN)
}

/// `operator new(size_t, std::nothrow_t const&)`
///
/// # Safety
/// The C++ contract of nothrow `operator new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn _ZnwmRKSt9nothrow_t(size: size_t, nt: *const c_void) -> *mut c_void {
    if size <= 1024
        && let Some(p) = ShardAlloc::_alloc_small_fast(size)
    {
        return p.as_ptr().cast();
    }
    cpp_new_nothrow_slow(size, MIN_ALIGN, false, nt)
}

/// `operator new[](size_t, std::nothrow_t const&)`
///
/// # Safety
/// The C++ contract of nothrow `operator new[]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn _ZnamRKSt9nothrow_t(size: size_t, nt: *const c_void) -> *mut c_void {
    if size <= 1024
        && let Some(p) = ShardAlloc::_alloc_small_fast(size)
    {
        return p.as_ptr().cast();
    }
    cpp_new_nothrow_slow(size, MIN_ALIGN, false, nt)
}

/// `operator new(size_t, std::align_val_t)`
///
/// # Safety
/// The C++17 aligned `operator new` contract.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn _ZnwmSt11align_val_t(size: size_t, align: size_t) -> *mut c_void {
    if size <= 1024
        && align <= MIN_ALIGN
        && let Some(p) = ShardAlloc::_alloc_small_fast(size)
    {
        return p.as_ptr().cast();
    }
    cpp_new_slow(size, align)
}

/// `operator new[](size_t, std::align_val_t)`
///
/// # Safety
/// The C++17 aligned `operator new[]` contract.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn _ZnamSt11align_val_t(size: size_t, align: size_t) -> *mut c_void {
    if size <= 1024
        && align <= MIN_ALIGN
        && let Some(p) = ShardAlloc::_alloc_small_fast(size)
    {
        return p.as_ptr().cast();
    }
    cpp_new_slow(size, align)
}

/// `operator new(size_t, std::align_val_t, std::nothrow_t const&)`
///
/// # Safety
/// The C++17 aligned nothrow `operator new` contract.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn _ZnwmSt11align_val_tRKSt9nothrow_t(
    size: size_t,
    align: size_t,
    nt: *const c_void,
) -> *mut c_void {
    if size <= 1024
        && align <= MIN_ALIGN
        && let Some(p) = ShardAlloc::_alloc_small_fast(size)
    {
        return p.as_ptr().cast();
    }
    cpp_new_nothrow_slow(size, align, true, nt)
}

/// `operator new[](size_t, std::align_val_t, std::nothrow_t const&)`
///
/// # Safety
/// The C++17 aligned nothrow `operator new[]` contract.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn _ZnamSt11align_val_tRKSt9nothrow_t(
    size: size_t,
    align: size_t,
    nt: *const c_void,
) -> *mut c_void {
    if size <= 1024
        && align <= MIN_ALIGN
        && let Some(p) = ShardAlloc::_alloc_small_fast(size)
    {
        return p.as_ptr().cast();
    }
    cpp_new_nothrow_slow(size, align, true, nt)
}

/// `operator delete(void*)`
///
/// # Safety
/// The C++ contract of `operator delete`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn _ZdlPv(p: *mut c_void) {
    // SAFETY: caller's contract.
    unsafe { free(p) }
}

/// `operator delete[](void*)`
///
/// # Safety
/// The C++ contract of `operator delete[]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn _ZdaPv(p: *mut c_void) {
    // SAFETY: caller's contract.
    unsafe { free(p) }
}

/// `operator delete(void*, std::nothrow_t const&)`
///
/// # Safety
/// The C++ contract of `operator delete`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn _ZdlPvRKSt9nothrow_t(p: *mut c_void, _nt: *const c_void) {
    // SAFETY: caller's contract.
    unsafe { free(p) }
}

/// `operator delete[](void*, std::nothrow_t const&)`
///
/// # Safety
/// The C++ contract of `operator delete[]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn _ZdaPvRKSt9nothrow_t(p: *mut c_void, _nt: *const c_void) {
    // SAFETY: caller's contract.
    unsafe { free(p) }
}

/// `operator delete(void*, size_t)` (C++14 sized deallocation).
///
/// # Safety
/// `p` is null or allocated by this library.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn _ZdlPvm(p: *mut c_void, _size: size_t) {
    // SAFETY: caller's contract.
    unsafe { free(p) }
}

/// `operator delete[](void*, size_t)` (C++14 sized deallocation).
///
/// # Safety
/// `p` is null or allocated by this library.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn _ZdaPvm(p: *mut c_void, _size: size_t) {
    // SAFETY: caller's contract.
    unsafe { free(p) }
}

/// `operator delete(void*, std::align_val_t)`
///
/// # Safety
/// The C++17 contract.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn _ZdlPvSt11align_val_t(p: *mut c_void, _align: size_t) {
    // SAFETY: caller's contract.
    unsafe { free(p) }
}

/// `operator delete[](void*, std::align_val_t)`
///
/// # Safety
/// The C++17 contract.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn _ZdaPvSt11align_val_t(p: *mut c_void, _align: size_t) {
    // SAFETY: caller's contract.
    unsafe { free(p) }
}

/// `operator delete(void*, std::align_val_t, std::nothrow_t const&)`
///
/// # Safety
/// The C++17 aligned nothrow `operator delete` contract.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn _ZdlPvSt11align_val_tRKSt9nothrow_t(
    p: *mut c_void,
    _align: size_t,
    _nt: *const c_void,
) {
    // SAFETY: caller's contract.
    unsafe { free(p) }
}

/// `operator delete[](void*, std::align_val_t, std::nothrow_t const&)`
///
/// # Safety
/// The C++17 aligned nothrow `operator delete[]` contract.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn _ZdaPvSt11align_val_tRKSt9nothrow_t(
    p: *mut c_void,
    _align: size_t,
    _nt: *const c_void,
) {
    // SAFETY: caller's contract.
    unsafe { free(p) }
}

/// `operator delete(void*, size_t, std::align_val_t)`
///
/// # Safety
/// The C++17 contract.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn _ZdlPvmSt11align_val_t(p: *mut c_void, _size: size_t, _align: size_t) {
    // SAFETY: caller's contract.
    unsafe { free(p) }
}

/// `operator delete[](void*, size_t, std::align_val_t)`
///
/// # Safety
/// The C++17 contract.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn _ZdaPvmSt11align_val_t(p: *mut c_void, _size: size_t, _align: size_t) {
    // SAFETY: caller's contract.
    unsafe { free(p) }
}
