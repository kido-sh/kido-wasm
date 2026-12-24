/*
 * kido-mandelbrot: Multi-core ARM64 NEON (v128) deep-zoom fractal flythrough.
 *
 * Uses ARM64 AdvSIMD 4-wide FP32 / 2-wide FP64 inner loops across all available
 * Darwin CPU cores to stress Kirito SIMD v128 + SMP scaling in 24-bit ANSI.
 *
 * Copyright (c) 2026 The kido authors
 * SPDX-License-Identifier: Apache-2.0
 */

#include "ansi_fb.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define KIDO_HAS_NEON 1
#else
#define KIDO_HAS_NEON 0
#endif

/* Persistent lock-free fast-path barrier for frame-to-frame thread reuse */
typedef struct {
    _Atomic int arrived;
    _Atomic int generation;
    _Atomic int sleepers;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int count;
} mandel_barrier_t;

static void mbar_init(mandel_barrier_t *b, int count) {
    atomic_init(&b->arrived, 0);
    atomic_init(&b->generation, 0);
    atomic_init(&b->sleepers, 0);
    pthread_mutex_init(&b->mu, NULL);
    pthread_cond_init(&b->cv, NULL);
    b->count = count;
}

static void mbar_destroy(mandel_barrier_t *b) {
    pthread_mutex_destroy(&b->mu);
    pthread_cond_destroy(&b->cv);
}

static void mbar_wait(mandel_barrier_t *b) {
    if (b->count <= 1) return;
    int gen = atomic_load_explicit(&b->generation, memory_order_acquire);
    if (atomic_fetch_add_explicit(&b->arrived, 1, memory_order_acq_rel) + 1 == b->count) {
        atomic_store_explicit(&b->arrived, 0, memory_order_relaxed);
        atomic_store_explicit(&b->generation, gen + 1, memory_order_seq_cst);
        if (atomic_load_explicit(&b->sleepers, memory_order_seq_cst) > 0) {
            pthread_mutex_lock(&b->mu);
            pthread_cond_broadcast(&b->cv);
            pthread_mutex_unlock(&b->mu);
        }
        return;
    }
    for (int spin = 0; spin < 65536; spin++) {
        if (atomic_load_explicit(&b->generation, memory_order_acquire) != gen) return;
    }
    atomic_fetch_add_explicit(&b->sleepers, 1, memory_order_seq_cst);
    pthread_mutex_lock(&b->mu);
    while (atomic_load_explicit(&b->generation, memory_order_seq_cst) == gen) {
        pthread_cond_wait(&b->cv, &b->mu);
    }
    pthread_mutex_unlock(&b->mu);
    atomic_fetch_sub_explicit(&b->sleepers, 1, memory_order_seq_cst);
}

typedef struct {
    int width;
    int height;
    int max_iter;
    double center_x;
    double center_y;
    double scale;
    double color_phase;
    uint8_t *rgb;
    _Atomic int next_row;
    _Atomic uint64_t total_iters;
    int stop;
    mandel_barrier_t bar_start;
    mandel_barrier_t bar_done;
} mandel_job_t;

static inline void palette_rgb(float t, float phase, uint8_t *out) {
    /* Cosine palette: smooth electric cyan / amber / magenta gradient */
    float a = 6.2831853f * (t * 2.2f + phase);
    float r = 0.5f + 0.5f * cosf(a + 0.0f);
    float g = 0.5f + 0.5f * cosf(a + 1.85f);
    float b = 0.5f + 0.5f * cosf(a + 3.65f);
    out[0] = (uint8_t)(r * 255.0f);
    out[1] = (uint8_t)(g * 255.0f);
    out[2] = (uint8_t)(b * 255.0f);
}

static void mandel_render_frame(mandel_job_t *job) {
    const int w = job->width;
    const int h = job->height;
    const int max_iter = job->max_iter;
    const double dx = job->scale / (double)w;
    const double dy = job->scale / (double)w; /* square pixels via half-block */
    const double x0_base = job->center_x - 0.5 * (double)w * dx;
    const double y0_base = job->center_y - 0.5 * (double)h * dy;
    const float phase = (float)job->color_phase;
    uint64_t local_iters = 0;

    for (;;) {
        int y = atomic_fetch_add_explicit(&job->next_row, 2, memory_order_relaxed);
        if (y >= h) break;
        int y_end = (y + 2 < h) ? (y + 2) : h;
        for (int row = y; row < y_end; row++) {
            double cy = y0_base + (double)row * dy;
            uint8_t *dst = job->rgb + (size_t)row * (size_t)w * 3u;
            int x = 0;

#if KIDO_HAS_NEON
            /* 2-wide FP64 NEON vector path maintains deep-zoom precision beyond 1e-7 */
            float64x2_t v_cy = vdupq_n_f64(cy);
            float64x2_t v_four = vdupq_n_f64(4.0);
            float64x2_t v_two = vdupq_n_f64(2.0);
            uint64x2_t v_one = vdupq_n_u64(1);
            for (; x + 1 < w; x += 2) {
                double cx_arr[2] = {x0_base + (double)x * dx, x0_base + (double)(x + 1) * dx};
                float64x2_t v_cx = vld1q_f64(cx_arr);
                float64x2_t v_zr = v_cx;
                float64x2_t v_zi = v_cy;
                uint64x2_t v_it = vdupq_n_u64(0);

                for (int i = 0; i < max_iter; i++) {
                    float64x2_t zr2 = vmulq_f64(v_zr, v_zr);
                    float64x2_t zi2 = vmulq_f64(v_zi, v_zi);
                    float64x2_t mag = vaddq_f64(zr2, zi2);
                    uint64x2_t mask = vcltq_f64(mag, v_four);
                    if ((vgetq_lane_u64(mask, 0) | vgetq_lane_u64(mask, 1)) == 0) break;
                    v_it = vaddq_u64(v_it, vandq_u64(mask, v_one));
                    float64x2_t new_zi = vfmaq_f64(v_cy, vmulq_f64(v_two, v_zr), v_zi);
                    float64x2_t new_zr = vaddq_f64(vsubq_f64(zr2, zi2), v_cx);
                    v_zr = vbslq_f64(mask, new_zr, v_zr);
                    v_zi = vbslq_f64(mask, new_zi, v_zi);
                }

                uint64_t it0 = vgetq_lane_u64(v_it, 0);
                uint64_t it1 = vgetq_lane_u64(v_it, 1);
                double zr0 = vgetq_lane_f64(v_zr, 0), zi0 = vgetq_lane_f64(v_zi, 0);
                double zr1 = vgetq_lane_f64(v_zr, 1), zi1 = vgetq_lane_f64(v_zi, 1);
                local_iters += it0 + it1;

                uint64_t its[2] = {it0, it1};
                double zrs[2] = {zr0, zr1};
                double zis[2] = {zi0, zi1};
                for (int k = 0; k < 2; k++) {
                    uint8_t *px = dst + (size_t)(x + k) * 3u;
                    if ((int)its[k] >= max_iter) {
                        px[0] = 6; px[1] = 7; px[2] = 12;
                    } else {
                        double mag = zrs[k] * zrs[k] + zis[k] * zis[k];
                        float smooth = (float)its[k] + 1.0f - log2f(fmaxf(1.0f, 0.5f * log2f((float)fmax(mag, 1.0001))));
                        palette_rgb(smooth / 48.0f, phase, px);
                    }
                }
            }
#endif
            for (; x < w; x++) {
                double cx = x0_base + (double)x * dx;
                double zr = cx, zi = cy;
                int it = 0;
                while (it < max_iter && (zr * zr + zi * zi) < 4.0) {
                    double nzr = zr * zr - zi * zi + cx;
                    zi = 2.0 * zr * zi + cy;
                    zr = nzr;
                    it++;
                }
                local_iters += (uint64_t)it;
                uint8_t *px = dst + (size_t)x * 3u;
                if (it >= max_iter) {
                    px[0] = 6; px[1] = 7; px[2] = 12;
                } else {
                    float smooth = (float)it + 1.0f - log2f(fmaxf(1.0f, 0.5f * log2f((float)fmax(zr * zr + zi * zi, 1.0001))));
                    palette_rgb(smooth / 48.0f, phase, px);
                }
            }
        }
    }
    atomic_fetch_add_explicit(&job->total_iters, local_iters, memory_order_relaxed);
}

static void *mandel_worker_main(void *arg) {
    mandel_job_t *job = (mandel_job_t *)arg;
    for (;;) {
        mbar_wait(&job->bar_start);
        if (job->stop) break;
        mandel_render_frame(job);
        mbar_wait(&job->bar_done);
    }
    return NULL;
}

int main(int argc, char **argv) {
    int threads = demo_detect_cpus();
    int frames = 120;
    int max_iter = 320;
    int headless = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            threads = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--frames") == 0 && i + 1 < argc) {
            frames = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--iter") == 0 && i + 1 < argc) {
            max_iter = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--headless") == 0) {
            headless = 1;
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            printf("usage: %s [--frames N] [--threads N] [--iter N] [--headless]\n"
                   "  --frames N  Render N frames (0 = continuous until Ctrl-C, default 120)\n",
                   argv[0]);
            return 0;
        }
    }
    if (threads < 1) threads = 1;
    if (threads > 64) threads = 64;
    if (max_iter < 32) max_iter = 32;

    demo_install_signals();

    int cols = 80, rows = 24;
    demo_detect_term_size(&cols, &rows, 96, 30);
    int pixel_rows = (rows - 2) * 2;

    ansi_fb_t fb;
    if (ansi_fb_init(&fb, cols, pixel_rows) != 0) {
        fprintf(stderr, "kido-mandelbrot: allocation failed\n");
        return 1;
    }

    mandel_job_t job;
    memset(&job, 0, sizeof(job));
    job.width = fb.width;
    job.height = fb.height;
    job.rgb = fb.rgb;
    /* Classic Seahorse Valley spiral arm coordinates */
    job.center_x = -0.743643887037151;
    job.center_y = 0.131825904205330;

    pthread_t tids[64];
    int spawned = 1;
    mbar_init(&job.bar_start, threads);
    mbar_init(&job.bar_done, threads);
    for (int t = 1; t < threads; t++) {
        if (pthread_create(&tids[t], NULL, mandel_worker_main, &job) == 0) {
            spawned++;
        }
    }
    if (spawned < threads) {
        threads = spawned;
        job.bar_start.count = threads;
        job.bar_done.count = threads;
    }

    if (!headless) ansi_fb_begin_screen();

    double t_start = demo_now_sec();
    uint64_t total_iters = 0;
    int rendered = 0;

    /* Iconic Mandelbrot deep-zoom landmarks cycled seamlessly in continuous mode */
    static const double landmarks[3][2] = {
        { -0.743643887037151,  0.131825904205330 }, /* Seahorse Valley */
        {  0.281717921930775,  0.577105284148850 }, /* Spiral Galaxy */
        { -0.101096363845622,  0.956286510809142 }, /* Mini-Mandelbrot Tendril */
    };

    for (int f = 0; (frames <= 0 || f < frames) && !g_demo_stop; f++) {
        double ft0 = demo_now_sec();
        int eff_f = f;
        if (frames <= 0) {
            /* Smoothly zoom in 150 frames then back out 150 frames before hopping landmark */
            const int half_cycle = 150;
            const int full_cycle = half_cycle * 2;
            int cycle_idx = (f / full_cycle) % 3;
            int pos = f % full_cycle;
            eff_f = (pos < half_cycle) ? pos : (full_cycle - pos);
            job.center_x = landmarks[cycle_idx][0];
            job.center_y = landmarks[cycle_idx][1];
        }
        double zoom_exp = (double)eff_f * 0.145;
        if (zoom_exp > 22.0) zoom_exp = 22.0;
        job.scale = 3.2 * exp(-zoom_exp);
        job.max_iter = max_iter + eff_f * 4;
        job.color_phase = (double)f * 0.015;
        atomic_store_explicit(&job.next_row, 0, memory_order_relaxed);
        atomic_store_explicit(&job.total_iters, 0, memory_order_relaxed);

        if (threads > 1) {
            mbar_wait(&job.bar_start);
            mandel_render_frame(&job);
            mbar_wait(&job.bar_done);
        } else {
            mandel_render_frame(&job);
        }

        uint64_t f_iters = atomic_load_explicit(&job.total_iters, memory_order_relaxed);
        total_iters += f_iters;
        rendered++;

        double ft1 = demo_now_sec();
        double fdt = (ft1 - ft0 > 1e-6) ? (ft1 - ft0) : 1e-6;
        double elapsed = (ft1 - t_start > 1e-6) ? (ft1 - t_start) : 1e-6;

        if (!headless) {
            char header[192], footer[192], frame_lbl[48];
            if (frames > 0) {
                snprintf(frame_lbl, sizeof(frame_lbl), "frame %d/%d", f + 1, frames);
            } else {
                snprintf(frame_lbl, sizeof(frame_lbl), "frame %d (Ctrl-C to stop)", f + 1);
            }
            snprintf(header, sizeof(header),
                     "\x1b[1;38;2;111;214;214mkido-mandelbrot\x1b[0m  %dx%d  %s  "
                     "\x1b[38;2;110;224;156m%d/%d threads\x1b[0m  zoom %.1e",
                     fb.width, fb.height, KIDO_HAS_NEON ? "NEON f64x2" : "scalar",
                     threads, demo_detect_cpus(), 3.2 / job.scale);
            snprintf(footer, sizeof(footer),
                     "FPS: \x1b[1m%5.1f\x1b[0m (avg %4.1f) | Speed: \x1b[1m%6.1f Miter/s\x1b[0m | "
                     "max_iter=%d | %s",
                     1.0 / fdt, (double)rendered / elapsed,
                     ((double)total_iters / elapsed) * 1e-6, job.max_iter, frame_lbl);
            ansi_fb_present(&fb, header, footer);
        }
    }

    double total_sec = demo_now_sec() - t_start;
    if (total_sec < 1e-6) total_sec = 1e-6;
    if (!headless) ansi_fb_end_screen();

    printf("[kido-mandelbrot] %dx%d (%s) | %d threads | %d frames in %.2fs | "
           "%.1f FPS | %.1f Miter/s (%.1fM iters)\n",
           fb.width, fb.height, KIDO_HAS_NEON ? "NEON f64x2" : "scalar",
           threads, rendered, total_sec, (double)rendered / total_sec,
           ((double)total_iters / total_sec) * 1e-6, (double)total_iters * 1e-6);

    if (threads > 1) {
        job.stop = 1;
        mbar_wait(&job.bar_start);
        for (int t = 1; t < threads; t++) {
            pthread_join(tids[t], NULL);
        }
    }
    mbar_destroy(&job.bar_start);
    mbar_destroy(&job.bar_done);

    ansi_fb_free(&fb);
    return 0;
}
