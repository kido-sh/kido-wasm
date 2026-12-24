/*
 * kido-fluid: Multi-core 2D Navier-Stokes colored smoke & vortex simulation.
 *
 * Implements Jos Stam's stable Eulerian fluid solver (semi-Lagrangian advection,
 * vorticity confinement, red-black/Jacobi pressure projection, RGB dye transport)
 * across a persistent POSIX pthread pool to stress multi-core memory bandwidth
 * and barrier synchronization in 24-bit ANSI Truecolor.
 *
 * Copyright (c) 2026 The kido authors
 * SPDX-License-Identifier: Apache-2.0
 */

#include "ansi_fb.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>

typedef struct {
    _Atomic int arrived;
    _Atomic int generation;
    _Atomic int sleepers;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int count;
} simple_barrier_t;

static void barrier_init(simple_barrier_t *b, int count) {
    atomic_init(&b->arrived, 0);
    atomic_init(&b->generation, 0);
    atomic_init(&b->sleepers, 0);
    pthread_mutex_init(&b->mu, NULL);
    pthread_cond_init(&b->cv, NULL);
    b->count = count;
}

static void barrier_destroy(simple_barrier_t *b) {
    pthread_mutex_destroy(&b->mu);
    pthread_cond_destroy(&b->cv);
}

static void barrier_wait(simple_barrier_t *b) {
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
    /* User-space spin avoids kernel condvar syscalls across fast Jacobi passes. */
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
    int nx, ny; /* simulation grid size (including 1-cell border) */
    int nthreads;
    int jacobi_iters;
    float dt;
    float *u, *v, *u0, *v0;
    float *p, *p0, *div, *curl;
    float *r, *g, *b, *r0, *g0, *b0;
    uint8_t *rgb_out;
    int fb_w, fb_h;
    int stop;
    simple_barrier_t bar;
} fluid_sim_t;

typedef struct {
    fluid_sim_t *sim;
    int tid;
} fluid_worker_arg_t;

static inline int idx2(const fluid_sim_t *s, int x, int y) {
    return y * s->nx + x;
}

static inline float sample_bilinear(const fluid_sim_t *s, const float *field, float x, float y) {
    if (x < 0.5f) x = 0.5f;
    if (x > (float)(s->nx - 2) + 0.5f) x = (float)(s->nx - 2) + 0.5f;
    if (y < 0.5f) y = 0.5f;
    if (y > (float)(s->ny - 2) + 0.5f) y = (float)(s->ny - 2) + 0.5f;
    int x0 = (int)x, y0 = (int)y;
    int x1 = x0 + 1, y1 = y0 + 1;
    float sx = x - (float)x0;
    float sy = y - (float)y0;
    float f00 = field[idx2(s, x0, y0)];
    float f10 = field[idx2(s, x1, y0)];
    float f01 = field[idx2(s, x0, y1)];
    float f11 = field[idx2(s, x1, y1)];
    float a = f00 + sx * (f10 - f00);
    float b = f01 + sx * (f11 - f01);
    return a + sy * (b - a);
}

static void row_range(int ny, int tid, int nthreads, int *y0, int *y1) {
    int inner = ny - 2;
    int start = 1 + (inner * tid) / nthreads;
    int end = 1 + (inner * (tid + 1)) / nthreads;
    *y0 = start;
    *y1 = end;
}

static void fluid_step_slice(fluid_sim_t *s, int tid) {
    int y0, y1;
    row_range(s->ny, tid, s->nthreads, &y0, &y1);
    const int nx = s->nx;
    const float dt = s->dt;

    /* 1. Compute curl for vorticity confinement */
    for (int y = y0; y < y1; y++) {
        for (int x = 1; x < nx - 1; x++) {
            int i = idx2(s, x, y);
            float dvdx = 0.5f * (s->v[i + 1] - s->v[i - 1]);
            float dudy = 0.5f * (s->u[i + nx] - s->u[i - nx]);
            s->curl[i] = dvdx - dudy;
        }
    }
    barrier_wait(&s->bar);

    /* 2. Apply vorticity confinement force */
    const float vort = 2.6f;
    for (int y = y0; y < y1; y++) {
        for (int x = 1; x < nx - 1; x++) {
            int i = idx2(s, x, y);
            float gx = 0.5f * (fabsf(s->curl[i + 1]) - fabsf(s->curl[i - 1]));
            float gy = 0.5f * (fabsf(s->curl[i + nx]) - fabsf(s->curl[i - nx]));
            float len = sqrtf(gx * gx + gy * gy) + 1e-5f;
            float nxv = gx / len;
            float nyv = gy / len;
            float c = s->curl[i];
            s->u[i] += dt * vort * (nyv * c);
            s->v[i] -= dt * vort * (nxv * c);
        }
    }
    barrier_wait(&s->bar);

    /* 3. Advect velocity */
    for (int y = y0; y < y1; y++) {
        for (int x = 1; x < nx - 1; x++) {
            int i = idx2(s, x, y);
            float bx = (float)x - dt * s->u[i];
            float by = (float)y - dt * s->v[i];
            s->u0[i] = sample_bilinear(s, s->u, bx, by) * 0.996f;
            s->v0[i] = sample_bilinear(s, s->v, bx, by) * 0.996f;
        }
    }
    barrier_wait(&s->bar);

    /* 4. Divergence & zero initial pressure */
    for (int y = y0; y < y1; y++) {
        for (int x = 1; x < nx - 1; x++) {
            int i = idx2(s, x, y);
            s->div[i] = -0.5f * ((s->u0[i + 1] - s->u0[i - 1]) + (s->v0[i + nx] - s->v0[i - nx]));
            s->p[i] = 0.0f;
            s->p0[i] = 0.0f;
        }
    }
    barrier_wait(&s->bar);

    /* 5. Jacobi pressure projection (ping-pong p <-> p0) */
    for (int iter = 0; iter < s->jacobi_iters; iter++) {
        const float *src = (iter & 1) ? s->p0 : s->p;
        float *dst = (iter & 1) ? s->p : s->p0;
        for (int y = y0; y < y1; y++) {
            for (int x = 1; x < nx - 1; x++) {
                int i = idx2(s, x, y);
                dst[i] = 0.25f * (s->div[i] + src[i - 1] + src[i + 1] + src[i - nx] + src[i + nx]);
            }
        }
        barrier_wait(&s->bar);
    }

    const float *p_final = (s->jacobi_iters & 1) ? s->p0 : s->p;

    /* 6. Subtract pressure gradient to make velocity divergence-free */
    for (int y = y0; y < y1; y++) {
        for (int x = 1; x < nx - 1; x++) {
            int i = idx2(s, x, y);
            s->u[i] = s->u0[i] - 0.5f * (p_final[i + 1] - p_final[i - 1]);
            s->v[i] = s->v0[i] - 0.5f * (p_final[i + nx] - p_final[i - nx]);
        }
    }
    barrier_wait(&s->bar);

    /* 7. Advect RGB dye fields */
    for (int y = y0; y < y1; y++) {
        for (int x = 1; x < nx - 1; x++) {
            int i = idx2(s, x, y);
            float bx = (float)x - dt * s->u[i];
            float by = (float)y - dt * s->v[i];
            s->r0[i] = sample_bilinear(s, s->r, bx, by) * 0.991f;
            s->g0[i] = sample_bilinear(s, s->g, bx, by) * 0.991f;
            s->b0[i] = sample_bilinear(s, s->b, bx, by) * 0.991f;
        }
    }
    barrier_wait(&s->bar);

    /* 8. Copy advected dye back and rasterize to RGB framebuffer */
    for (int y = y0; y < y1; y++) {
        for (int x = 1; x < nx - 1; x++) {
            int i = idx2(s, x, y);
            s->r[i] = s->r0[i];
            s->g[i] = s->g0[i];
            s->b[i] = s->b0[i];
        }
    }

    int fb_y0 = (s->fb_h * tid) / s->nthreads;
    int fb_y1 = (s->fb_h * (tid + 1)) / s->nthreads;
    float sx = (float)(s->nx - 2) / (float)s->fb_w;
    float sy = (float)(s->ny - 2) / (float)s->fb_h;
    for (int fy = fb_y0; fy < fb_y1; fy++) {
        int gy = 1 + (int)((float)fy * sy);
        if (gy > s->ny - 2) gy = s->ny - 2;
        uint8_t *dst = s->rgb_out + (size_t)fy * (size_t)s->fb_w * 3u;
        for (int fx = 0; fx < s->fb_w; fx++) {
            int gx = 1 + (int)((float)fx * sx);
            if (gx > s->nx - 2) gx = s->nx - 2;
            int i = idx2(s, gx, gy);
            float spd = sqrtf(s->u[i] * s->u[i] + s->v[i] * s->v[i]) * 0.018f;
            float cr = s->r[i] + spd * 0.25f;
            float cg = s->g[i] + spd * 0.45f;
            float cb = s->b[i] + spd * 0.70f;
            /* Filmic tone-map */
            cr = cr / (1.0f + cr);
            cg = cg / (1.0f + cg);
            cb = cb / (1.0f + cb);
            dst[fx * 3 + 0] = (uint8_t)(fminf(1.0f, sqrtf(fmaxf(0.0f, cr))) * 255.0f);
            dst[fx * 3 + 1] = (uint8_t)(fminf(1.0f, sqrtf(fmaxf(0.0f, cg))) * 255.0f);
            dst[fx * 3 + 2] = (uint8_t)(fminf(1.0f, sqrtf(fmaxf(0.0f, cb))) * 255.0f);
        }
    }
    barrier_wait(&s->bar);
}

static void *fluid_worker_main(void *arg) {
    fluid_worker_arg_t *wa = (fluid_worker_arg_t *)arg;
    fluid_sim_t *s = wa->sim;
    for (;;) {
        barrier_wait(&s->bar);
        if (s->stop) break;
        fluid_step_slice(s, wa->tid);
    }
    return NULL;
}

static void inject_jet(fluid_sim_t *s, float cx, float cy, float vx, float vy,
                       float cr, float cg, float cb, float rad) {
    int x0 = (int)(cx - rad), x1 = (int)(cx + rad);
    int y0 = (int)(cy - rad), y1 = (int)(cy + rad);
    if (x0 < 2) x0 = 2;
    if (x1 > s->nx - 3) x1 = s->nx - 3;
    if (y0 < 2) y0 = 2;
    if (y1 > s->ny - 3) y1 = s->ny - 3;
    float r2 = rad * rad;
    for (int y = y0; y <= y1; y++) {
        for (int x = x0; x <= x1; x++) {
            float dx = (float)x - cx;
            float dy = (float)y - cy;
            float d2 = dx * dx + dy * dy;
            if (d2 < r2) {
                float w = 1.0f - d2 / r2;
                int i = idx2(s, x, y);
                s->u[i] += vx * w;
                s->v[i] += vy * w;
                s->r[i] += cr * w;
                s->g[i] += cg * w;
                s->b[i] += cb * w;
            }
        }
    }
}

int main(int argc, char **argv) {
    int threads = demo_detect_cpus();
    int frames = 120;
    int grid_w = 384;
    int grid_h = 224;
    int jacobi_iters = 20;
    int headless = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            threads = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--frames") == 0 && i + 1 < argc) {
            frames = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--grid") == 0 && i + 1 < argc) {
            grid_w = atoi(argv[++i]);
            grid_h = (grid_w * 7) / 12;
        } else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            jacobi_iters = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--headless") == 0) {
            headless = 1;
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            printf("usage: %s [--frames N] [--threads N] [--grid W] [--iters N] [--headless]\n"
                   "  --frames N  Render N frames (0 = continuous until Ctrl-C, default 120)\n",
                   argv[0]);
            return 0;
        }
    }
    if (threads < 1) threads = 1;
    if (threads > 64) threads = 64;
    if (grid_w < 64) grid_w = 64;
    if (grid_h < 40) grid_h = 40;

    demo_install_signals();

    int cols = 80, rows = 24;
    demo_detect_term_size(&cols, &rows, 96, 30);
    int pixel_rows = (rows - 2) * 2;

    ansi_fb_t fb;
    if (ansi_fb_init(&fb, cols, pixel_rows) != 0) {
        fprintf(stderr, "kido-fluid: fb allocation failed\n");
        return 1;
    }

    fluid_sim_t sim;
    memset(&sim, 0, sizeof(sim));
    sim.nx = grid_w;
    sim.ny = grid_h;
    sim.nthreads = threads;
    sim.jacobi_iters = jacobi_iters;
    sim.dt = 0.22f;
    sim.rgb_out = fb.rgb;
    sim.fb_w = fb.width;
    sim.fb_h = fb.height;

    size_t cells = (size_t)sim.nx * (size_t)sim.ny;
    float *slab = (float *)calloc(cells * 14u, sizeof(float));
    if (!slab) {
        ansi_fb_free(&fb);
        fprintf(stderr, "kido-fluid: grid allocation failed\n");
        return 1;
    }
    sim.u = slab + cells * 0;  sim.v = slab + cells * 1;
    sim.u0 = slab + cells * 2; sim.v0 = slab + cells * 3;
    sim.p = slab + cells * 4;  sim.p0 = slab + cells * 5;
    sim.div = slab + cells * 6; sim.curl = slab + cells * 7;
    sim.r = slab + cells * 8;  sim.g = slab + cells * 9;  sim.b = slab + cells * 10;
    sim.r0 = slab + cells * 11; sim.g0 = slab + cells * 12; sim.b0 = slab + cells * 13;

    barrier_init(&sim.bar, threads);
    pthread_t tids[64];
    fluid_worker_arg_t wargs[64];
    int spawned = 1;
    for (int t = 1; t < threads; t++) {
        wargs[spawned].sim = &sim;
        wargs[spawned].tid = spawned;
        if (pthread_create(&tids[spawned], NULL, fluid_worker_main, &wargs[spawned]) == 0) {
            spawned++;
        }
    }
    if (spawned < threads) {
        threads = spawned;
        sim.nthreads = threads;
        sim.bar.count = threads;
    }

    if (!headless) ansi_fb_begin_screen();

    double t_start = demo_now_sec();
    int rendered = 0;

    for (int f = 0; (frames <= 0 || f < frames) && !g_demo_stop; f++) {
        double ft0 = demo_now_sec();
        float t = (float)f * 0.09f;

        /* 3 colliding oscillating colorful vortex jets */
        float cy1 = (float)sim.ny * (0.50f + 0.24f * sinf(t * 0.9f));
        inject_jet(&sim, (float)sim.nx * 0.14f, cy1,
                   26.0f, 10.0f * cosf(t * 1.3f),
                   2.6f, 0.55f, 0.15f, 6.5f);

        float cy2 = (float)sim.ny * (0.50f - 0.24f * sinf(t * 1.1f));
        inject_jet(&sim, (float)sim.nx * 0.86f, cy2,
                   -26.0f, -10.0f * sinf(t * 1.2f),
                   0.15f, 1.85f, 2.8f, 6.5f);

        float cx3 = (float)sim.nx * (0.50f + 0.22f * cosf(t * 0.8f));
        inject_jet(&sim, cx3, (float)sim.ny * 0.86f,
                   12.0f * sinf(t * 1.5f), -24.0f,
                   1.9f, 0.25f, 2.4f, 5.5f);

        barrier_wait(&sim.bar);
        fluid_step_slice(&sim, 0);
        rendered++;

        double ft1 = demo_now_sec();
        double fdt = (ft1 - ft0 > 1e-6) ? (ft1 - ft0) : 1e-6;
        double elapsed = (ft1 - t_start > 1e-6) ? (ft1 - t_start) : 1e-6;
        double mcells = ((double)cells * (double)rendered / elapsed) * 1e-6;

        if (!headless) {
            char header[192], footer[192], frame_lbl[40];
            if (frames > 0) {
                snprintf(frame_lbl, sizeof(frame_lbl), "frame %d/%d", f + 1, frames);
            } else {
                snprintf(frame_lbl, sizeof(frame_lbl), "frame %d (live)", f + 1);
            }
            snprintf(header, sizeof(header),
                     "\x1b[1;38;2;214;155;255mkido-fluid\x1b[0m  Navier-Stokes %dx%d (%d Jacobi)  "
                     "\x1b[38;2;110;224;156m%d/%d threads\x1b[0m  %s",
                     sim.nx, sim.ny, jacobi_iters, threads, demo_detect_cpus(), frame_lbl);
            snprintf(footer, sizeof(footer),
                     "FPS: \x1b[1m%5.1f\x1b[0m (avg %4.1f) | Throughput: \x1b[1m%5.2f Mcells/s\x1b[0m | "
                     "Step: %5.1f ms | Ctrl-C to stop",
                     1.0 / fdt, (double)rendered / elapsed, mcells, fdt * 1000.0);
            ansi_fb_present(&fb, header, footer);
        }
    }

    sim.stop = 1;
    barrier_wait(&sim.bar);
    for (int t = 1; t < threads; t++) {
        pthread_join(tids[t], NULL);
    }
    barrier_destroy(&sim.bar);

    double total_sec = demo_now_sec() - t_start;
    if (total_sec < 1e-6) total_sec = 1e-6;
    if (!headless) ansi_fb_end_screen();

    printf("[kido-fluid] %dx%d (%d Jacobi) | %d threads | %d frames in %.2fs | "
           "%.1f FPS | %.2f Mcells/s\n",
           sim.nx, sim.ny, jacobi_iters, threads, rendered, total_sec,
           (double)rendered / total_sec,
           ((double)cells * (double)rendered / total_sec) * 1e-6);

    free(slab);
    ansi_fb_free(&fb);
    return 0;
}
