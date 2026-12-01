// The C allocation API under LD_PRELOAD=libshardheap_malloc.so: edge cases
// and threads freeing each other's blocks. Exits non-zero on any failure.
#define _GNU_SOURCE
#include <assert.h>
#include <errno.h>
#include <malloc.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#define CHECK(c)                                                         \
    do {                                                                 \
        if (!(c)) {                                                      \
            fprintf(stderr, "api.c:%d: check failed: %s\n", __LINE__, #c); \
            exit(1);                                                     \
        }                                                                \
    } while (0)

static int aligned(void *p, size_t a) { return ((uintptr_t)p % a) == 0; }

#define THREADS 8
#define PER 100000
#define SHARED 4096
static void *volatile shared[SHARED];

static void *worker(void *arg) {
    unsigned s = (unsigned)(uintptr_t)arg * 2654435761u + 1;
    for (int i = 0; i < PER; i++) {
        s = s * 1103515245u + 12345u;
        size_t size = 1 + (s >> 8) % 2048;
        if ((s >> 4) % 64 == 0) size = 70000 + (s >> 8) % 200000;
        void *p = malloc(size);
        CHECK(p != NULL);
        memset(p, 0x5a, size < 64 ? size : 64);
        void *old = __atomic_exchange_n(&shared[(s >> 16) % SHARED], p, __ATOMIC_ACQ_REL);
        free(old); // usually another thread's block
    }
    return NULL;
}

int main(void) {
    // malloc(0), free(NULL), realloc(NULL, n)
    void *z1 = malloc(0), *z2 = malloc(0);
    CHECK(z1 && z2 && z1 != z2 && aligned(z1, 16) && aligned(z2, 16));
    free(z1);
    free(z2);
    free(NULL);
    void *r = realloc(NULL, 10);
    CHECK(r != NULL);
    free(r);

    // calloc: zeroed, overflow
    unsigned char *c = calloc(100, 10);
    CHECK(c != NULL);
    for (int i = 0; i < 1000; i++) CHECK(c[i] == 0);
    free(c);
    errno = 0;
    CHECK(calloc((size_t)1 << 40, (size_t)1 << 40) == NULL && errno == ENOMEM);

    // realloc(p, 0) frees and returns NULL; across small and large
    void *p0 = malloc(10);
    CHECK(realloc(p0, 0) == NULL);
    unsigned char *g = malloc(100);
    for (int i = 0; i < 100; i++) g[i] = (unsigned char)i;
    g = realloc(g, 1 << 20);
    CHECK(g != NULL);
    for (int i = 0; i < 100; i++) CHECK(g[i] == (unsigned char)i);
    g = realloc(g, 50);
    CHECK(g != NULL);
    for (int i = 0; i < 50; i++) CHECK(g[i] == (unsigned char)i);
    free(g);

    // aligned variants
    for (size_t a = 16; a <= ((size_t)8 << 20); a <<= 1) {
        void *p = NULL;
        CHECK(posix_memalign(&p, a, 100) == 0 && p && aligned(p, a));
        memset(p, 1, 100);
        CHECK(malloc_usable_size(p) >= 100);
        free(p);
    }
    void *bad = NULL;
    CHECK(posix_memalign(&bad, 24, 100) == EINVAL);
    void *aa = aligned_alloc(64, 100), *ma = memalign(4096, 10), *va = valloc(10),
         *pa = pvalloc(10);
    CHECK(aa && aligned(aa, 64) && ma && aligned(ma, 4096) && va && aligned(va, 4096) &&
          pa && aligned(pa, 4096));
    free(aa);
    free(ma);
    free(va);
    free(pa);

    // errno preserved across successful malloc, free, posix_memalign, and trim
    errno = ENOENT;
    void *ep = malloc(3 << 20);
    CHECK(ep != NULL && errno == ENOENT);
    free(ep);
    CHECK(errno == ENOENT);
    void *ep2 = NULL;
    CHECK(posix_memalign(&ep2, 4096, 100) == 0 && ep2 != NULL && errno == ENOENT);
    free(ep2);
    CHECK(errno == ENOENT);
    void *ep3 = NULL;
    CHECK(posix_memalign(&ep3, 64, (size_t)1 << 62) == ENOMEM && errno == ENOENT);

    // malloc_usable_size >= n after global-cache reuse (large > 2 MiB)
    void *big1 = malloc(5 << 20);
    CHECK(big1 != NULL && malloc_usable_size(big1) >= (5 << 20));
    free(big1);
    void *big2 = malloc(3 << 20);
    CHECK(big2 != NULL && malloc_usable_size(big2) >= (3 << 20));
    free(big2);

    // calloc virgin & reused zeroing across small, medium, and large
    size_t csizes[] = {7, 64, 4096, 15000, 300000, 3 << 20};
    for (size_t i = 0; i < sizeof(csizes) / sizeof(csizes[0]); i++) {
        size_t sz = csizes[i];
        unsigned char *dirty = malloc(sz);
        CHECK(dirty != NULL);
        memset(dirty, 0xCC, sz);
        free(dirty);
        unsigned char *z = calloc(1, sz);
        CHECK(z != NULL);
        CHECK(z[0] == 0 && z[sz / 2] == 0 && z[sz - 1] == 0);
        if (sz <= 16384) {
            for (size_t j = 0; j < sz; j++) CHECK(z[j] == 0);
        }
        free(z);
    }

    // H1 regression: mlock'd memory where madvise(MADV_DONTNEED) fails must still
    // be zeroed by calloc after free + malloc_trim(0).
    {
        const size_t msz = 200000;
        unsigned char *ml = malloc(msz);
        CHECK(ml != NULL);
        memset(ml, 0xAB, msz);
        if (mlock(ml, msz) == 0) {
            free(ml);
            malloc_trim(0);
            unsigned char *z = calloc(1, msz);
            CHECK(z != NULL);
            for (size_t j = 0; j < msz; j++) CHECK(z[j] == 0);
            munlock(ml, msz);
            free(z);
        } else {
            free(ml);
        }
    }

    // usable size, reallocarray overflow
    void *u = malloc(100);
    CHECK(malloc_usable_size(u) >= 100);
    free(u);
    errno = 0;
    CHECK(reallocarray(NULL, (size_t)1 << 40, (size_t)1 << 40) == NULL && errno == ENOMEM);
    CHECK(malloc_usable_size(NULL) == 0);
    malloc_trim(0);

    // threads freeing each other's blocks
    pthread_t t[THREADS];
    for (uintptr_t i = 0; i < THREADS; i++) CHECK(pthread_create(&t[i], NULL, worker, (void *)i) == 0);
    for (int i = 0; i < THREADS; i++) pthread_join(t[i], NULL);
    for (int i = 0; i < SHARED; i++) free(shared[i]);

    puts("api.c: ok");
    return 0;
}
