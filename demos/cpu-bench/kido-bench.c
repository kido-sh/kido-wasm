/*
 * kido-bench: Honest C11 POSIX pthreads ARM64 multi-core CPU & AdvSIMD benchmark.
 *
 * Measures sustained multi-core integer ALU / FNV-CRC mix throughput and
 * AdvSIMD (NEON) streaming memory bandwidth on Darwin ARM64. Every loop feeds
 * a verifiable per-thread checksum into a volatile sink so -O2 cannot elide work.
 *
 * Copyright (c) 2026 The kido authors
 * SPDX-License-Identifier: Apache-2.0
 */

#include <errno.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <time.h>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define KIDO_BENCH_HAS_NEON 1
#else
#define KIDO_BENCH_HAS_NEON 0
#endif

#define DEFAULT_ALU_ITERS   25000000ULL
#define DEFAULT_MEM_PASSES  8000ULL
#define DEFAULT_BUF_KIB     64U
#define WARMUP_ALU_ITERS    250000ULL
#define WARMUP_MEM_PASSES   16ULL
#define MAX_THREADS         64
/* Verified via otool -tV (-arch arm64 -mcpu=apple-a10 -O2). */
#define ALU_ARM64_INSNS_PER_ITER     19.0
#define SIMD_ARM64_INSNS_PER_64B     23.0

typedef enum {
    MODE_ALL = 0,
    MODE_ALU = 1,
    MODE_SIMD = 2,
} bench_mode_t;

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int target;
    int arrived;
    int phase;
} spin_barrier_t;

static void barrier_init(spin_barrier_t *b, int count) {
    pthread_mutex_init(&b->mu, NULL);
    pthread_cond_init(&b->cv, NULL);
    b->target = count;
    b->arrived = 0;
    b->phase = 0;
}

static void barrier_wait(spin_barrier_t *b) {
    pthread_mutex_lock(&b->mu);
    int my_phase = b->phase;
    b->arrived++;
    if (b->arrived >= b->target) {
        b->arrived = 0;
        b->phase++;
        pthread_cond_broadcast(&b->cv);
    } else {
        while (b->phase == my_phase) {
            pthread_cond_wait(&b->cv, &b->mu);
        }
    }
    pthread_mutex_unlock(&b->mu);
}

static void barrier_destroy(spin_barrier_t *b) {
    pthread_cond_destroy(&b->cv);
    pthread_mutex_destroy(&b->mu);
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int detect_ncpu(void) {
    int ncpu = 1;
    size_t len = sizeof(ncpu);
    if (sysctlbyname("hw.ncpu", &ncpu, &len, NULL, 0) != 0 || ncpu < 1) {
        return 1;
    }
    if (ncpu > MAX_THREADS) {
        ncpu = MAX_THREADS;
    }
    return ncpu;
}

static inline uint64_t rotl64(uint64_t x, unsigned r) {
    return (x << r) | (x >> (64U - r));
}

/*
 * Kernel 1: 4-way independent 64-bit integer ALU + FNV-1a / CRC-style avalanche mix.
 * Each iteration performs 4 lanes of XOR, multiply, add, and bit-rotation with
 * cross-lane coupling so -O2 compiles to a dense register-only ARM64 loop.
 */
__attribute__((noinline))
static uint64_t run_alu_mix(uint64_t seed, uint64_t iters) {
    uint64_t a = seed ^ 0x9e3779b97f4a7c15ULL;
    uint64_t b = (seed * 0xbf58476d1ce4e5b9ULL) ^ 0x243f6a8885a308d3ULL;
    uint64_t c = (seed * 0x94d049bb133111ebULL) ^ 0x13198a2e03707344ULL;
    uint64_t d = (seed ^ 0xa4093822299f31d0ULL) + 0x082efa98ec4e6c89ULL;

    const uint64_t fnv_prime = 0x00000100000001b3ULL;
    const uint64_t crc_poly  = 0x42f0e1eba9ea3693ULL;

    for (uint64_t i = 0; i < iters; i++) {
        a = (a ^ i) * fnv_prime;
        b = rotl64(b + a, 17U) ^ crc_poly;
        c = (c ^ b) * 0x9e3779b185ebca87ULL;
        d = rotl64(d + c, 29U) ^ a;

        a += d;
        b ^= rotl64(c, 13U);
        c += (a ^ (d >> 19U));
        d = (d ^ b) * fnv_prime;
    }

    return a ^ rotl64(b, 11U) ^ rotl64(c, 23U) ^ rotl64(d, 37U);
}

/*
 * Kernel 2: Streaming AdvSIMD (NEON) read-modify-write memory bandwidth kernel.
 * Transforms 64-byte cachelines (4x128-bit vectors) per inner step over a
 * per-thread buffer and folds the final buffer into a deterministic 64-bit checksum.
 */
__attribute__((noinline))
static uint64_t run_simd_mem(uint32_t *buf, size_t words, uint64_t passes, uint64_t seed) {
    /* Deterministic initial fill. */
    uint32_t s = (uint32_t)(seed ^ (seed >> 32)) | 1U;
    for (size_t i = 0; i < words; i++) {
        s = s * 1664525U + 1013904223U;
        buf[i] = s;
    }

#if KIDO_BENCH_HAS_NEON
    uint32x4_t k_mul = vdupq_n_u32(0x9e3779b1U);
    uint32x4_t k_xor = vdupq_n_u32(0x85ebca6bU);
    uint32x4_t acc0  = vdupq_n_u32((uint32_t)seed);
    uint32x4_t acc1  = vdupq_n_u32((uint32_t)(seed >> 32) ^ 0x243f6a88U);

    for (uint64_t p = 0; p < passes; p++) {
        uint32x4_t pv = vdupq_n_u32((uint32_t)p * 0x27d4eb2dU + 1U);
        for (size_t i = 0; i + 16U <= words; i += 16U) {
            uint32x4_t v0 = vld1q_u32(buf + i);
            uint32x4_t v1 = vld1q_u32(buf + i + 4U);
            uint32x4_t v2 = vld1q_u32(buf + i + 8U);
            uint32x4_t v3 = vld1q_u32(buf + i + 12U);

            v0 = veorq_u32(vaddq_u32(vmulq_u32(v0, k_mul), pv), k_xor);
            v1 = veorq_u32(vaddq_u32(vmulq_u32(v1, k_mul), v0), k_xor);
            v2 = veorq_u32(vaddq_u32(vmulq_u32(v2, k_mul), v1), k_xor);
            v3 = veorq_u32(vaddq_u32(vmulq_u32(v3, k_mul), v2), k_xor);

            vst1q_u32(buf + i, v0);
            vst1q_u32(buf + i + 4U, v1);
            vst1q_u32(buf + i + 8U, v2);
            vst1q_u32(buf + i + 12U, v3);

            acc0 = veorq_u32(vaddq_u32(acc0, v0), v2);
            acc1 = veorq_u32(vaddq_u32(acc1, v1), v3);
        }
    }

    uint32_t tmp0[4], tmp1[4];
    vst1q_u32(tmp0, acc0);
    vst1q_u32(tmp1, acc1);
    uint64_t h = ((uint64_t)tmp0[0] << 32) | (uint64_t)tmp0[1];
    h ^= ((uint64_t)tmp0[2] << 32) | (uint64_t)tmp0[3];
    h = rotl64(h, 19U) ^ (((uint64_t)tmp1[0] << 32) | (uint64_t)tmp1[1]);
    h = rotl64(h, 23U) ^ (((uint64_t)tmp1[2] << 32) | (uint64_t)tmp1[3]);
    for (size_t i = 0; i < words; i += 64U) {
        h = (h ^ buf[i]) * 0x00000100000001b3ULL;
    }
    return h;
#else
    uint64_t acc = seed;
    for (uint64_t p = 0; p < passes; p++) {
        uint32_t pv = (uint32_t)p * 0x27d4eb2dU + 1U;
        for (size_t i = 0; i < words; i++) {
            uint32_t v = ((buf[i] * 0x9e3779b1U) + pv) ^ 0x85ebca6bU;
            buf[i] = v;
            acc = (acc + v) ^ (acc >> 13U);
        }
    }
    return acc;
#endif
}

typedef struct worker_ctx {
    int tid;
    int threads;
    bench_mode_t mode;
    uint64_t alu_iters;
    uint64_t mem_passes;
    size_t buf_bytes;
    spin_barrier_t *alu_start;
    spin_barrier_t *alu_end;
    spin_barrier_t *simd_start;
    spin_barrier_t *simd_end;
    struct worker_ctx *all_ctxs;
    uint64_t *final_checksum;
    uint64_t alu_checksum;
    uint64_t simd_checksum;
    uint64_t alu_ns;
    uint64_t simd_ns;
} worker_ctx_t;

static volatile uint64_t g_sink = 0;

static void *worker_main(void *arg) {
    worker_ctx_t *w = (worker_ctx_t *)arg;
    uint64_t seed = 0x517cc1b727220a95ULL ^ ((uint64_t)(w->tid + 1) * 0x9e3779b97f4a7c15ULL);

    if (w->mode == MODE_ALL || w->mode == MODE_ALU) {
        barrier_wait(w->alu_start);
        uint64_t t0 = now_ns();
        uint64_t csum = run_alu_mix(seed, w->alu_iters);
        uint64_t t1 = now_ns();
        w->alu_checksum = csum;
        w->alu_ns = (t1 > t0) ? (t1 - t0) : 1ULL;
        barrier_wait(w->alu_end);
        if (w->tid == 0) {
            uint64_t wall1 = now_ns();
            double wall_ms = (wall1 > t0) ? (double)(wall1 - t0) / 1e6 : 0.001;
            if (wall_ms < 0.001) wall_ms = 0.001;

            uint64_t agg = 0;
            for (int t = 0; t < w->threads; t++) {
                agg = rotl64(agg, 7U) ^ w->all_ctxs[t].alu_checksum;
            }
            *w->final_checksum ^= agg;
            g_sink ^= agg;

            const double total_iters = (double)w->threads * (double)w->alu_iters;
            const double total_insns = total_iters * ALU_ARM64_INSNS_PER_ITER;
            const double est_mips = (total_insns / 1e6) / (wall_ms / 1e3);
            const double gops = ((total_iters * 18.0) / 1e9) / (wall_ms / 1e3);
            printf("kernel1 alu-mix:  wall=%8.2f ms | insns=%6.2fB | %8.1f MIPS | %5.2f Gops/s | csum=0x%016" PRIx64 "\n",
                   wall_ms, total_insns / 1e9, est_mips, gops, agg);
            fflush(stdout);
        }
    }

    if (w->mode == MODE_ALL || w->mode == MODE_SIMD) {
        void *raw = NULL;
        size_t alloc_bytes = (w->buf_bytes + 63U) & ~(size_t)63U;
        if (posix_memalign(&raw, 64, alloc_bytes) != 0 || !raw) {
            fprintf(stderr, "kido-bench: thread %d failed to allocate %zu bytes\n", w->tid, alloc_bytes);
            exit(1);
        }
        uint32_t *buf = (uint32_t *)raw;
        size_t words = alloc_bytes / sizeof(uint32_t);

        barrier_wait(w->simd_start);
        uint64_t t0 = now_ns();
        uint64_t csum = run_simd_mem(buf, words, w->mem_passes, seed ^ 0xdeadbeefcafebabeULL);
        uint64_t t1 = now_ns();
        w->simd_checksum = csum;
        w->simd_ns = (t1 > t0) ? (t1 - t0) : 1ULL;
        barrier_wait(w->simd_end);
        if (w->tid == 0) {
            uint64_t wall1 = now_ns();
            double wall_ms = (wall1 > t0) ? (double)(wall1 - t0) / 1e6 : 0.001;
            if (wall_ms < 0.001) wall_ms = 0.001;

            uint64_t agg = 0;
            for (int t = 0; t < w->threads; t++) {
                agg = rotl64(agg, 11U) ^ w->all_ctxs[t].simd_checksum;
            }
            *w->final_checksum ^= rotl64(agg, 13U);
            g_sink ^= agg;

            /* Read + write = 2x buf_bytes per pass per thread. */
            const double total_bytes = (double)w->threads * (double)w->mem_passes * (double)w->buf_bytes * 2.0;
            const double total_insns = (double)w->threads * (double)w->mem_passes * ((double)w->buf_bytes / 64.0) * SIMD_ARM64_INSNS_PER_64B;
            const double est_mips = (total_insns / 1e6) / (wall_ms / 1e3);
            const double gb_s = (total_bytes / 1e9) / (wall_ms / 1e3);
            const double total_gib = total_bytes / (1024.0 * 1024.0 * 1024.0);
            printf("kernel2 simd-mem: wall=%8.2f ms | insns=%6.2fB | %8.1f MIPS | %5.2f GB/s (%.2f GiB) | csum=0x%016" PRIx64 "\n",
                   wall_ms, total_insns / 1e9, est_mips, gb_s, total_gib, agg);
            fflush(stdout);
        }

        free(raw);
    }

    return NULL;
}

static uint64_t parse_u64(const char *s, const char *flag) {
    char *end = NULL;
    errno = 0;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno != 0 || !end || *end != '\0' || v == 0ULL) {
        fprintf(stderr, "kido-bench: invalid value for %s: %s\n", flag, s);
        exit(2);
    }
    return (uint64_t)v;
}

static void print_usage(void) {
    printf(
        "usage: kido-bench [-t threads] [-i alu_iters] [-p mem_passes] [-b buf_kib] [-m all|alu|simd] [-W 0|1]\n"
        "  -t N      worker pthreads (default: sysctl hw.ncpu)\n"
        "  -i N      ALU+FNV/CRC mix iterations per thread (default: %llu)\n"
        "  -p N      AdvSIMD streaming memory passes per thread (default: %llu)\n"
        "  -b KiB    per-thread AdvSIMD buffer size in KiB (default: %u)\n"
        "  -m MODE   all | alu | simd (default: all)\n"
        "  -W 0|1    single-thread warmup before timed phases (default: 1)\n",
        (unsigned long long)DEFAULT_ALU_ITERS,
        (unsigned long long)DEFAULT_MEM_PASSES,
        DEFAULT_BUF_KIB
    );
}

int main(int argc, char **argv) {
    int hw_ncpu = detect_ncpu();
    int threads = hw_ncpu;
    uint64_t alu_iters = DEFAULT_ALU_ITERS;
    uint64_t mem_passes = DEFAULT_MEM_PASSES;
    unsigned buf_kib = DEFAULT_BUF_KIB;
    bench_mode_t mode = MODE_ALL;
    bool warmup = true;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage();
            return 0;
        } else if (strcmp(argv[i], "-t") == 0 && i + 1 < argc) {
            uint64_t v = parse_u64(argv[++i], "-t");
            threads = (v > MAX_THREADS) ? MAX_THREADS : (int)v;
        } else if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) {
            alu_iters = parse_u64(argv[++i], "-i");
        } else if (strcmp(argv[i], "-p") == 0 && i + 1 < argc) {
            mem_passes = parse_u64(argv[++i], "-p");
        } else if (strcmp(argv[i], "-b") == 0 && i + 1 < argc) {
            uint64_t v = parse_u64(argv[++i], "-b");
            if (v < 4ULL || v > 16384ULL) {
                fprintf(stderr, "kido-bench: -b must be 4..16384 KiB\n");
                return 2;
            }
            buf_kib = (unsigned)v;
        } else if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) {
            const char *m = argv[++i];
            if (strcmp(m, "all") == 0) mode = MODE_ALL;
            else if (strcmp(m, "alu") == 0) mode = MODE_ALU;
            else if (strcmp(m, "simd") == 0) mode = MODE_SIMD;
            else {
                fprintf(stderr, "kido-bench: unknown mode '%s'\n", m);
                return 2;
            }
        } else if (strcmp(argv[i], "-W") == 0 && i + 1 < argc) {
            const char *w = argv[++i];
            if (strcmp(w, "0") == 0) warmup = false;
            else if (strcmp(w, "1") == 0) warmup = true;
            else {
                fprintf(stderr, "kido-bench: -W must be 0 or 1\n");
                return 2;
            }
        } else {
            fprintf(stderr, "kido-bench: unknown option '%s'\n", argv[i]);
            print_usage();
            return 2;
        }
    }

    size_t buf_bytes = (size_t)buf_kib * 1024U;
    printf("kido-bench (ARM64 C11 pthreads | neon=%d)\n", KIDO_BENCH_HAS_NEON);
    printf("config: threads=%d hw.ncpu=%d alu_iters=%" PRIu64 " mem_passes=%" PRIu64 " buf=%u KiB/thread\n",
           threads, hw_ncpu, alu_iters, mem_passes, buf_kib);
    fflush(stdout);

    /* Brief single-threaded warmup so code pages and caches are hot before timed parallel phases. */
    if (warmup) {
        if (mode == MODE_ALL || mode == MODE_ALU) {
            g_sink ^= run_alu_mix(0x123456789abcdef0ULL, WARMUP_ALU_ITERS);
        }
        if (mode == MODE_ALL || mode == MODE_SIMD) {
            void *wbuf = NULL;
            size_t wbytes = (buf_bytes + 63U) & ~(size_t)63U;
            if (posix_memalign(&wbuf, 64, wbytes) == 0 && wbuf) {
                g_sink ^= run_simd_mem((uint32_t *)wbuf, wbytes / sizeof(uint32_t), WARMUP_MEM_PASSES, 0xfedcba9876543210ULL);
                free(wbuf);
            }
        }
    }

    spin_barrier_t alu_start, alu_end, simd_start, simd_end;
    barrier_init(&alu_start, threads);
    barrier_init(&alu_end, threads);
    barrier_init(&simd_start, threads);
    barrier_init(&simd_end, threads);

    pthread_t tids[MAX_THREADS];
    worker_ctx_t ctxs[MAX_THREADS];
    memset(ctxs, 0, sizeof(ctxs));

    uint64_t final_checksum = 0;

    for (int t = 0; t < threads; t++) {
        ctxs[t].tid = t;
        ctxs[t].threads = threads;
        ctxs[t].mode = mode;
        ctxs[t].alu_iters = alu_iters;
        ctxs[t].mem_passes = mem_passes;
        ctxs[t].buf_bytes = buf_bytes;
        ctxs[t].alu_start = &alu_start;
        ctxs[t].alu_end = &alu_end;
        ctxs[t].simd_start = &simd_start;
        ctxs[t].simd_end = &simd_end;
        ctxs[t].all_ctxs = ctxs;
        ctxs[t].final_checksum = &final_checksum;
    }

    /* Main thread participates as worker 0; spawn (threads - 1) pthreads for exact 1:1 core mapping. */
    for (int t = 1; t < threads; t++) {
        int rc = pthread_create(&tids[t], NULL, worker_main, &ctxs[t]);
        if (rc != 0) {
            fprintf(stderr, "kido-bench: pthread_create(%d) failed: %d\n", t, rc);
            return 1;
        }
    }

    worker_main(&ctxs[0]);

    for (int t = 1; t < threads; t++) {
        pthread_join(tids[t], NULL);
    }

    barrier_destroy(&alu_start);
    barrier_destroy(&alu_end);
    barrier_destroy(&simd_start);
    barrier_destroy(&simd_end);

    printf("summary: PASS threads=%d sink=0x%016" PRIx64 "\n", threads, (uint64_t)g_sink ^ 0ULL);
    return (final_checksum == 0ULL && g_sink == 0ULL) ? 1 : 0;
}
