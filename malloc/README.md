# shardheap-malloc

`malloc`, `free`, `calloc`, `realloc`, `reallocarray`, `posix_memalign`,
`aligned_alloc`, `memalign`, `valloc`, `pvalloc`, `malloc_usable_size`,
`malloc_trim`, and the C++14/17 `operator new` / `operator new[]` /
`operator delete` / `operator delete[]` family (normal, sized, `std::align_val_t`,
and `std::nothrow_t`) over shardheap's `ShardAlloc`, as a shared library for
`LD_PRELOAD`. Not published; build it from this repository.

```
RUSTFLAGS='-Z tls-model=initial-exec -C link-arg=-Wl,-Bsymbolic -C llvm-args=-align-loops=64 -C llvm-args=-align-all-functions=6' \
    CARGO_TARGET_DIR=target-malloc cargo +nightly build --release -p shardheap-malloc
LD_PRELOAD=target-malloc/release/libshardheap_malloc.so your-program
```

Nightly is needed for `-Z tls-model=initial-exec`. Without it, a shared library
reads every thread-local through a call to `__tls_get_addr`, on every `malloc`
and `free`; with it, the read is one instruction, as in mimalloc's preload
library. `-Wl,-Bsymbolic` keeps internal calls out of the PLT, and the loop /
function alignment flags eliminate 64-byte fetch-window variance on Zen 5. A
library built this way must be loaded at startup (`LD_PRELOAD`, or linked into
the program), not with `dlopen`.

Semantics follow glibc and POSIX.1-2024: minimum alignment 16, `malloc(0)`
returns a unique block, `realloc(p, 0)` frees `p` and returns null, allocation
failures return null with `errno` set to `ENOMEM`, `calloc` and `reallocarray`
check for overflow, and `free` / `posix_memalign` preserve `errno`. `calloc`
skips zeroing virgin OS-zeroed bump pages, and `realloc` stays in place when
the new size fits the block (using at least half of it) or when a local medium
span (`128..=512 KiB`) can extend into adjacent free slots. C++ throwing
`operator new` uses `extern "C-unwind"` with `std::get_new_handler` and
`RTLD_NEXT` delegation to `libstdc++` for `std::bad_alloc` (and `std::nothrow_t`
fallback).

`tests/run.sh` builds the library, checks that no shardheap function calls
`__tls_get_addr`, and runs `tests/api.c` (every edge case above, plus eight
threads freeing each other's blocks), `tests/tsd.c`, `tests/smoke.cpp`, and a
few everyday programs (`ls`, `sort`, `python3`, `git`) with it preloaded.

`bench/run.py` runs mimalloc-bench against several allocators; see
`bench/README.md`.
