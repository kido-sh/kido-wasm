/*
 * kido-raytrace: Multi-core ARM64 CPU real-time ray/path tracer in 24-bit ANSI.
 *
 * Renders an orbiting 3D scene with reflective metal, refractive glass, glossy
 * dielectric spheres, checkerboard ground plane, soft sky lighting, and shadows
 * across all available Darwin CPU cores via POSIX pthreads.
 *
 * Copyright (c) 2026 The kido authors
 * SPDX-License-Identifier: Apache-2.0
 */

#include "ansi_fb.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>

typedef struct {
    float x, y, z;
} vec3_t;

static inline vec3_t v3(float x, float y, float z) { return (vec3_t){x, y, z}; }
static inline vec3_t v3_add(vec3_t a, vec3_t b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
static inline vec3_t v3_sub(vec3_t a, vec3_t b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
static inline vec3_t v3_mul(vec3_t a, vec3_t b) { return v3(a.x * b.x, a.y * b.y, a.z * b.z); }
static inline vec3_t v3_scale(vec3_t a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
static inline float v3_dot(vec3_t a, vec3_t b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline vec3_t v3_cross(vec3_t a, vec3_t b) {
    return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
static inline vec3_t v3_norm(vec3_t a) {
    float inv = 1.0f / sqrtf(v3_dot(a, a) + 1e-12f);
    return v3_scale(a, inv);
}
static inline vec3_t v3_reflect(vec3_t v, vec3_t n) {
    return v3_sub(v, v3_scale(n, 2.0f * v3_dot(v, n)));
}

static inline uint32_t rng_next(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static inline float rng_f32(uint32_t *state) {
    return (float)(rng_next(state) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

static inline vec3_t rng_unit_sphere(uint32_t *state) {
    float z = rng_f32(state) * 2.0f - 1.0f;
    float a = rng_f32(state) * 6.2831853f;
    float r = sqrtf(fmaxf(0.0f, 1.0f - z * z));
    return v3(r * cosf(a), r * sinf(a), z);
}

enum {
    MAT_LAMBERT = 0,
    MAT_METAL = 1,
    MAT_GLASS = 2,
    MAT_EMISSIVE = 3,
};

typedef struct {
    vec3_t center;
    float radius;
    vec3_t albedo;
    float param; /* fuzz for metal, IOR for glass */
    int mat;
} sphere_t;

#define NUM_SPHERES 10

typedef struct {
    _Atomic int arrived;
    _Atomic int generation;
    _Atomic int sleepers;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int count;
} rt_barrier_t;

static void rtbar_init(rt_barrier_t *b, int count) {
    atomic_init(&b->arrived, 0);
    atomic_init(&b->generation, 0);
    atomic_init(&b->sleepers, 0);
    pthread_mutex_init(&b->mu, NULL);
    pthread_cond_init(&b->cv, NULL);
    b->count = count;
}

static void rtbar_destroy(rt_barrier_t *b) {
    pthread_mutex_destroy(&b->mu);
    pthread_cond_destroy(&b->cv);
}

static void rtbar_wait(rt_barrier_t *b) {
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
    sphere_t spheres[NUM_SPHERES];
    vec3_t cam_pos;
    vec3_t cam_u;
    vec3_t cam_v;
    vec3_t cam_w;
    float half_w;
    float half_h;
    int width;
    int height;
    int spp;
    int max_depth;
    uint32_t frame_idx;
    uint8_t *rgb;
    _Atomic int next_row;
    _Atomic uint64_t total_rays;
    int stop;
    rt_barrier_t bar_start;
    rt_barrier_t bar_done;
} rt_scene_t;

static inline int hit_scene(const rt_scene_t *sc, vec3_t ro, vec3_t rd,
                            float *out_t, vec3_t *out_p, vec3_t *out_n,
                            vec3_t *out_albedo, float *out_param, int *out_mat, int *out_front) {
    float closest = 1e20f;
    int hit = 0;

    /* Ground plane y = 0 */
    if (rd.y < -1e-5f) {
        float t = -ro.y / rd.y;
        if (t > 0.001f && t < closest) {
            closest = t;
            hit = 1;
            vec3_t p = v3_add(ro, v3_scale(rd, t));
            *out_p = p;
            *out_n = v3(0.0f, 1.0f, 0.0f);
            int cx = (int)floorf(p.x * 1.15f);
            int cz = (int)floorf(p.z * 1.15f);
            int checker = (cx + cz) & 1;
            *out_albedo = checker ? v3(0.84f, 0.82f, 0.78f) : v3(0.14f, 0.16f, 0.21f);
            *out_param = checker ? 0.06f : 0.14f;
            *out_mat = MAT_METAL;
            *out_front = 1;
        }
    }

    for (int i = 0; i < NUM_SPHERES; i++) {
        const sphere_t *s = &sc->spheres[i];
        vec3_t oc = v3_sub(ro, s->center);
        float b = v3_dot(oc, rd);
        float c = v3_dot(oc, oc) - s->radius * s->radius;
        float disc = b * b - c;
        if (disc > 0.0f) {
            float sq = sqrtf(disc);
            float t = -b - sq;
            if (t < 0.001f || t >= closest) t = -b + sq;
            if (t > 0.001f && t < closest) {
                closest = t;
                hit = 1;
                vec3_t p = v3_add(ro, v3_scale(rd, t));
                vec3_t outn = v3_scale(v3_sub(p, s->center), 1.0f / s->radius);
                int front = v3_dot(rd, outn) < 0.0f;
                *out_p = p;
                *out_n = front ? outn : v3_scale(outn, -1.0f);
                *out_albedo = s->albedo;
                *out_param = s->param;
                *out_mat = s->mat;
                *out_front = front;
            }
        }
    }
    *out_t = closest;
    return hit;
}

static inline vec3_t trace_ray(const rt_scene_t *sc, vec3_t ro, vec3_t rd,
                               uint32_t *rng, uint64_t *rays_acc) {
    vec3_t throughput = v3(1.0f, 1.0f, 1.0f);
    vec3_t accum = v3(0.0f, 0.0f, 0.0f);
    vec3_t sun_dir = v3_norm(v3(0.65f, 0.85f, 0.45f));

    for (int bounce = 0; bounce < sc->max_depth; bounce++) {
        (*rays_acc)++;
        float t;
        vec3_t p, n, albedo;
        float param;
        int mat, front;
        if (!hit_scene(sc, ro, rd, &t, &p, &n, &albedo, &param, &mat, &front)) {
            /* Rich dusk-to-horizon sky dome + sun disk */
            float ty = 0.5f * (rd.y + 1.0f);
            vec3_t sky = v3_add(v3_scale(v3(0.95f, 0.72f, 0.52f), 1.0f - ty),
                                v3_scale(v3(0.14f, 0.28f, 0.62f), ty));
            float sun = fmaxf(0.0f, v3_dot(rd, sun_dir));
            float glow = powf(sun, 48.0f) * 2.2f + powf(sun, 6.0f) * 0.25f;
            sky = v3_add(sky, v3(glow * 1.15f, glow * 0.92f, glow * 0.65f));
            accum = v3_add(accum, v3_mul(throughput, sky));
            break;
        }

        if (mat == MAT_EMISSIVE) {
            accum = v3_add(accum, v3_mul(throughput, albedo));
            break;
        } else if (mat == MAT_LAMBERT) {
            /* Direct sun shadow ray for crisp highlights even at low spp */
            float ndl = v3_dot(n, sun_dir);
            if (ndl > 0.0f) {
                (*rays_acc)++;
                float st;
                vec3_t sp, sn, sa;
                float spm;
                int sm, sf;
                if (!hit_scene(sc, v3_add(p, v3_scale(n, 0.002f)), sun_dir,
                               &st, &sp, &sn, &sa, &spm, &sm, &sf)) {
                    vec3_t direct = v3_scale(v3_mul(albedo, v3(1.55f, 1.38f, 1.10f)), ndl);
                    accum = v3_add(accum, v3_mul(throughput, direct));
                }
            }
            vec3_t target = v3_add(n, rng_unit_sphere(rng));
            ro = v3_add(p, v3_scale(n, 0.002f));
            rd = v3_norm(target);
            throughput = v3_mul(throughput, v3_scale(albedo, 0.78f));
        } else if (mat == MAT_METAL) {
            vec3_t refl = v3_reflect(rd, n);
            if (param > 0.0f) {
                refl = v3_add(refl, v3_scale(rng_unit_sphere(rng), param));
            }
            rd = v3_norm(refl);
            ro = v3_add(p, v3_scale(n, 0.002f));
            if (v3_dot(rd, n) <= 0.0f) break;
            throughput = v3_mul(throughput, albedo);
        } else {
            /* Glass dielectric with Schlick Fresnel approximation */
            float ir = front ? (1.0f / param) : param;
            float cos_theta = fminf(v3_dot(v3_scale(rd, -1.0f), n), 1.0f);
            float sin_theta = sqrtf(fmaxf(0.0f, 1.0f - cos_theta * cos_theta));
            float r0 = (1.0f - ir) / (1.0f + ir);
            r0 = r0 * r0;
            float schlick = r0 + (1.0f - r0) * powf(1.0f - cos_theta, 5.0f);
            if (ir * sin_theta > 1.0f || schlick > rng_f32(rng)) {
                rd = v3_norm(v3_reflect(rd, n));
                ro = v3_add(p, v3_scale(n, 0.002f));
            } else {
                vec3_t r_perp = v3_scale(v3_add(rd, v3_scale(n, cos_theta)), ir);
                vec3_t r_par = v3_scale(n, -sqrtf(fabsf(1.0f - v3_dot(r_perp, r_perp))));
                rd = v3_norm(v3_add(r_perp, r_par));
                ro = v3_sub(p, v3_scale(n, 0.002f));
            }
            throughput = v3_mul(throughput, albedo);
        }
    }
    return accum;
}

static void rt_render_frame(rt_scene_t *sc) {
    uint64_t local_rays = 0;
    const int w = sc->width;
    const int h = sc->height;
    const float inv_w = 1.0f / (float)w;
    const float inv_h = 1.0f / (float)h;
    const float inv_spp = 1.0f / (float)sc->spp;

    for (;;) {
        int y = atomic_fetch_add_explicit(&sc->next_row, 2, memory_order_relaxed);
        if (y >= h) break;
        int y_end = (y + 2 < h) ? (y + 2) : h;
        for (int row = y; row < y_end; row++) {
            uint32_t rng = 0x9E3779B9u ^ ((uint32_t)row * 2654435761u) ^ (sc->frame_idx * 40503u + 1u);
            uint8_t *dst = sc->rgb + (size_t)row * (size_t)w * 3u;
            for (int x = 0; x < w; x++) {
                vec3_t col = v3(0.0f, 0.0f, 0.0f);
                for (int s = 0; s < sc->spp; s++) {
                    float u = (((float)x + rng_f32(&rng)) * inv_w) * 2.0f - 1.0f;
                    float v = 1.0f - (((float)row + rng_f32(&rng)) * inv_h) * 2.0f;
                    vec3_t dir = v3_add(sc->cam_w,
                                        v3_add(v3_scale(sc->cam_u, u * sc->half_w),
                                               v3_scale(sc->cam_v, v * sc->half_h)));
                    col = v3_add(col, trace_ray(sc, sc->cam_pos, v3_norm(dir), &rng, &local_rays));
                }
                col = v3_scale(col, inv_spp);
                /* ACES-like filmic tone map + gamma 2.0 */
                float r = col.x / (1.0f + col.x);
                float g = col.y / (1.0f + col.y);
                float b = col.z / (1.0f + col.z);
                dst[x * 3 + 0] = (uint8_t)(fminf(1.0f, sqrtf(fmaxf(0.0f, r))) * 255.0f);
                dst[x * 3 + 1] = (uint8_t)(fminf(1.0f, sqrtf(fmaxf(0.0f, g))) * 255.0f);
                dst[x * 3 + 2] = (uint8_t)(fminf(1.0f, sqrtf(fmaxf(0.0f, b))) * 255.0f);
            }
        }
    }
    atomic_fetch_add_explicit(&sc->total_rays, local_rays, memory_order_relaxed);
}

static void *rt_worker_main(void *arg) {
    rt_scene_t *sc = (rt_scene_t *)arg;
    for (;;) {
        rtbar_wait(&sc->bar_start);
        if (sc->stop) break;
        rt_render_frame(sc);
        rtbar_wait(&sc->bar_done);
    }
    return NULL;
}

static void build_scene(rt_scene_t *sc, float t, int w, int h) {
    /* Central gold mirror, glass orb, matte coral sphere, glowing orb + orbiting moons */
    sc->spheres[0] = (sphere_t){v3(0.0f, 1.05f, 0.0f), 1.05f, v3(0.96f, 0.78f, 0.42f), 0.03f, MAT_METAL};
    sc->spheres[1] = (sphere_t){v3(-2.1f, 0.85f, 0.6f), 0.85f, v3(0.96f, 0.99f, 1.00f), 1.50f, MAT_GLASS};
    sc->spheres[2] = (sphere_t){v3(2.15f, 0.85f, -0.4f), 0.85f, v3(0.92f, 0.28f, 0.24f), 0.0f, MAT_LAMBERT};
    sc->spheres[3] = (sphere_t){v3(0.2f, 0.55f, 2.05f), 0.55f, v3(0.24f, 0.86f, 0.78f), 0.08f, MAT_METAL};
    sc->spheres[4] = (sphere_t){v3(-0.7f, 0.45f, -1.95f), 0.45f, v3(0.55f, 0.40f, 0.96f), 0.0f, MAT_LAMBERT};
    sc->spheres[5] = (sphere_t){v3(1.55f * cosf(t * 1.4f), 1.85f + 0.35f * sinf(t * 2.1f), 1.55f * sinf(t * 1.4f)),
                                0.28f, v3(4.2f, 2.6f, 1.1f), 0.0f, MAT_EMISSIVE};
    sc->spheres[6] = (sphere_t){v3(-1.85f * cosf(t * 1.1f), 1.45f + 0.25f * cosf(t * 1.8f), -1.85f * sinf(t * 1.1f)),
                                0.24f, v3(1.1f, 3.2f, 4.4f), 0.0f, MAT_EMISSIVE};
    sc->spheres[7] = (sphere_t){v3(-1.35f, 0.36f, 1.85f), 0.36f, v3(0.96f, 0.84f, 0.22f), 0.0f, MAT_LAMBERT};
    sc->spheres[8] = (sphere_t){v3(1.55f, 0.42f, 1.45f), 0.42f, v3(0.92f, 0.95f, 0.98f), 0.01f, MAT_METAL};
    sc->spheres[9] = (sphere_t){v3(-2.65f, 0.50f, -1.35f), 0.50f, v3(0.28f, 0.88f, 0.48f), 0.0f, MAT_LAMBERT};

    float angle = t * 0.55f;
    float dist = 5.4f;
    sc->cam_pos = v3(sinf(angle) * dist, 2.05f + 0.30f * sinf(t * 0.7f), cosf(angle) * dist);
    vec3_t look_at = v3(0.0f, 0.85f, 0.0f);
    sc->cam_w = v3_norm(v3_sub(look_at, sc->cam_pos));
    sc->cam_u = v3_norm(v3_cross(sc->cam_w, v3(0.0f, 1.0f, 0.0f)));
    sc->cam_v = v3_cross(sc->cam_u, sc->cam_w);
    float aspect = (float)w / (float)h;
    sc->half_h = tanf(0.5f * 46.0f * (3.14159265f / 180.0f));
    sc->half_w = sc->half_h * aspect;
}

int main(int argc, char **argv) {
    int threads = demo_detect_cpus();
    int frames = 60;
    int spp = 8;
    int max_depth = 5;
    int headless = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            threads = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--frames") == 0 && i + 1 < argc) {
            frames = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--spp") == 0 && i + 1 < argc) {
            spp = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--depth") == 0 && i + 1 < argc) {
            max_depth = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--headless") == 0) {
            headless = 1;
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            printf("usage: %s [--frames N] [--threads N] [--spp N] [--depth N] [--headless]\n"
                   "  --frames N  Render N frames (0 = continuous until Ctrl-C, default 60)\n",
                   argv[0]);
            return 0;
        }
    }
    if (threads < 1) threads = 1;
    if (threads > 64) threads = 64;
    if (spp < 1) spp = 1;
    if (max_depth < 2) max_depth = 2;

    demo_install_signals();

    int cols = 80, rows = 24;
    demo_detect_term_size(&cols, &rows, 96, 30);
    int pixel_rows = (rows - 2) * 2;

    ansi_fb_t fb;
    if (ansi_fb_init(&fb, cols, pixel_rows) != 0) {
        fprintf(stderr, "kido-raytrace: allocation failed\n");
        return 1;
    }

    rt_scene_t sc;
    memset(&sc, 0, sizeof(sc));
    sc.width = fb.width;
    sc.height = fb.height;
    sc.spp = spp;
    sc.max_depth = max_depth;
    sc.rgb = fb.rgb;

    pthread_t tids[64];
    int spawned = 1;
    rtbar_init(&sc.bar_start, threads);
    rtbar_init(&sc.bar_done, threads);
    for (int t = 1; t < threads; t++) {
        if (pthread_create(&tids[t], NULL, rt_worker_main, &sc) == 0) {
            spawned++;
        }
    }
    if (spawned < threads) {
        threads = spawned;
        sc.bar_start.count = threads;
        sc.bar_done.count = threads;
    }

    if (!headless) ansi_fb_begin_screen();

    double t_start = demo_now_sec();
    uint64_t rays_total = 0;
    int rendered = 0;

    for (int f = 0; (frames <= 0 || f < frames) && !g_demo_stop; f++) {
        double ft0 = demo_now_sec();
        sc.frame_idx = (uint32_t)f;
        build_scene(&sc, (float)f * 0.08f, fb.width, fb.height);
        atomic_store_explicit(&sc.next_row, 0, memory_order_relaxed);
        atomic_store_explicit(&sc.total_rays, 0, memory_order_relaxed);

        if (threads > 1) {
            rtbar_wait(&sc.bar_start);
            rt_render_frame(&sc);
            rtbar_wait(&sc.bar_done);
        } else {
            rt_render_frame(&sc);
        }

        uint64_t frame_rays = atomic_load_explicit(&sc.total_rays, memory_order_relaxed);
        rays_total += frame_rays;
        rendered++;

        double ft1 = demo_now_sec();
        double fdt = (ft1 - ft0 > 1e-6) ? (ft1 - ft0) : 1e-6;
        double elapsed = (ft1 - t_start > 1e-6) ? (ft1 - t_start) : 1e-6;

        if (!headless) {
            char header[192], footer[192], frame_lbl[40];
            if (frames > 0) {
                snprintf(frame_lbl, sizeof(frame_lbl), "frame %d/%d", f + 1, frames);
            } else {
                snprintf(frame_lbl, sizeof(frame_lbl), "frame %d (live)", f + 1);
            }
            snprintf(header, sizeof(header),
                     "\x1b[1;38;2;248;196;70mkido-raytrace\x1b[0m  %dx%d  %d spp  %d bounces  "
                     "\x1b[38;2;110;224;156m%d/%d threads\x1b[0m  %s",
                     fb.width, fb.height, spp, max_depth, threads, demo_detect_cpus(), frame_lbl);
            snprintf(footer, sizeof(footer),
                     "FPS: \x1b[1m%5.1f\x1b[0m (avg %4.1f) | Rays: \x1b[1m%6.2f M/s\x1b[0m | "
                     "Frame: %5.1f ms | Ctrl-C to stop",
                     1.0 / fdt, (double)rendered / elapsed,
                     ((double)rays_total / elapsed) * 1e-6, fdt * 1000.0);
            ansi_fb_present(&fb, header, footer);
        }
    }

    if (threads > 1) {
        sc.stop = 1;
        rtbar_wait(&sc.bar_start);
        for (int t = 1; t < threads; t++) {
            pthread_join(tids[t], NULL);
        }
    }
    rtbar_destroy(&sc.bar_start);
    rtbar_destroy(&sc.bar_done);

    double total_sec = demo_now_sec() - t_start;
    if (total_sec < 1e-6) total_sec = 1e-6;
    if (!headless) ansi_fb_end_screen();

    printf("[kido-raytrace] %dx%d (%d spp, %d bounces) | %d threads | %d frames in %.2fs | "
           "%.1f FPS | %.2f Mrays/s (%.2fM rays)\n",
           fb.width, fb.height, spp, max_depth, threads, rendered, total_sec,
           (double)rendered / total_sec, ((double)rays_total / total_sec) * 1e-6,
           (double)rays_total * 1e-6);

    ansi_fb_free(&fb);
    return 0;
}
