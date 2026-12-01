// C++ under LD_PRELOAD=libshardheap_malloc.so: new/delete, aligned/sized/nothrow
// operators, set_new_handler, bad_alloc, mismatched sized delete, and cross-thread
// containers. Exits non-zero on any failure.
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <vector>

#define CHECK(c)                                                             \
    do {                                                                     \
        if (!(c)) {                                                          \
            std::fprintf(stderr, "smoke.cpp:%d: check failed: %s\n",         \
                         __LINE__, #c);                                      \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)

static std::atomic<int> g_handler_calls{0};

static void test_new_handler() {
    int n = g_handler_calls.fetch_add(1);
    if (n >= 1) {
        // After 2 calls, uninstall ourselves so the retry throws bad_alloc (or returns nullptr for nothrow).
        std::set_new_handler(nullptr);
    }
}

int main() {
    // 1. new(0) / delete(p, 0)
    void *z0 = ::operator new(0);
    CHECK(z0 != nullptr);
    ::operator delete(z0, static_cast<std::size_t>(0));

    // 2. Nothrow new with huge size returns nullptr (and invokes new_handler if installed)
    void *nt = ::operator new(static_cast<std::size_t>(-1) / 2, std::nothrow);
    CHECK(nt == nullptr);
    void *nta = ::operator new(static_cast<std::size_t>(-1) / 2, std::align_val_t{64}, std::nothrow);
    CHECK(nta == nullptr);
    g_handler_calls.store(0);
    std::set_new_handler(test_new_handler);
    void *nt2 = ::operator new(static_cast<std::size_t>(-1) / 2, std::nothrow);
    CHECK(nt2 == nullptr && g_handler_calls.load() == 2);

    // 3. Throwing new with set_new_handler retried and std::bad_alloc caught
    g_handler_calls.store(0);
    std::set_new_handler(test_new_handler);
    bool caught = false;
    try {
        void *p = ::operator new(static_cast<std::size_t>(-1) / 2);
        (void)p;
    } catch (const std::bad_alloc &) {
        caught = true;
    }
    CHECK(caught && g_handler_calls.load() == 2);

    // 4. Aligned new/delete (32 B .. 8 MiB), both sized and unsized + aligned nothrow
    for (std::size_t a = 32; a <= (static_cast<std::size_t>(8) << 20); a <<= 1) {
        auto av = static_cast<std::align_val_t>(a);
        void *p1 = ::operator new(128, av);
        CHECK(p1 != nullptr && (reinterpret_cast<std::uintptr_t>(p1) % a) == 0);
        std::memset(p1, 0x33, 128);
        ::operator delete(p1, 128, av);

        void *p2 = ::operator new[](256, av, std::nothrow);
        CHECK(p2 != nullptr && (reinterpret_cast<std::uintptr_t>(p2) % a) == 0);
        std::memset(p2, 0x44, 256);
        ::operator delete[](p2, av);
    }

    // 5. Sized delete on another thread (small, medium, large)
    std::size_t sizes[] = {64, 12000, 300000, 3 << 20};
    for (std::size_t sz : sizes) {
        void *p = ::operator new(sz);
        CHECK(p != nullptr);
        std::memset(p, 0x77, sz < 4096 ? sz : 4096);
        std::thread([p, sz] { ::operator delete(p, sz); }).join();
    }

    // 6. Mismatched C++14 sized delete (must not corrupt heap, matching glibc)
    void *m1 = ::operator new(20000); // multi-slot small page (> 8 KiB)
    CHECK(m1 != nullptr);
    std::memset(m1, 0x11, 20000);
    ::operator delete(m1, static_cast<std::size_t>(64)); // wrong smaller size!
    void *m2 = ::operator new(64);
    CHECK(m2 != nullptr);
    ::operator delete(m2, static_cast<std::size_t>(300000)); // wrong larger size!
    void *m3 = ::operator new(3 << 20); // large block
    CHECK(m3 != nullptr);
    ::operator delete(m3, static_cast<std::size_t>(64)); // wrong small size!

    // 6b. H2/H3 regression: throwing std::new_handler with throwing & nothrow operator new
    {
        static int throwing_hits = 0;
        throwing_hits = 0;
        std::set_new_handler([] {
            ++throwing_hits;
            throw std::bad_alloc();
        });
        // Nothrow must catch bad_alloc and return nullptr (never std::terminate).
        void *nt1 = ::operator new(std::numeric_limits<std::size_t>::max() / 2, std::nothrow);
        CHECK(nt1 == nullptr && throwing_hits == 1);
        void *nt2 = ::operator new(std::numeric_limits<std::size_t>::max() / 2,
                                   std::align_val_t{64}, std::nothrow);
        CHECK(nt2 == nullptr && throwing_hits == 2);
        // Throwing operator new must unwind std::bad_alloc cleanly via extern "C-unwind".
        bool caught_handler_throw = false;
        try {
            void *p = ::operator new(std::numeric_limits<std::size_t>::max() / 2);
            (void)p;
        } catch (const std::bad_alloc &) {
            caught_handler_throw = true;
        }
        CHECK(caught_handler_throw && throwing_hits == 3);
        std::set_new_handler(nullptr);
    }

    // 7. Original multithreaded STL stress
    std::mutex m;
    std::vector<std::unique_ptr<std::string>> bag;
    std::vector<std::thread> ts;
    for (int t = 0; t < 8; t++) {
        ts.emplace_back([&, t] {
            std::map<int, std::string> local;
            for (int i = 0; i < 20000; i++) {
                local[i % 500] = std::string(16 + i % 300, 'a' + t);
                auto s = std::make_unique<std::string>(local[i % 500]);
                std::lock_guard<std::mutex> g(m);
                bag.push_back(std::move(s));
                if (bag.size() > 1000) bag.erase(bag.begin(), bag.begin() + 500);
            }
        });
    }
    for (auto &t : ts) t.join();
    std::printf("smoke.cpp: ok (%zu left)\n", bag.size());
    return 0;
}
