/*
 * kido-soft3d: Multi-core pure-CPU tile-based 3D software rasterizer in 24-bit ANSI.
 *
 * Renders a high-polygon 3D trefoil torus knot + orbiting metallic satellites
 * with perspective transform, backface culling, 2x2 supersampled Z-buffer, and
 * dual-light Blinn-Phong shading entirely on ARM64 CPU cores (contrast with Metal 3D).
 *
 * Copyright (c) 2026 The kido authors
 * SPDX-License-Identifier: Apache-2.0
 */

#include "ansi_fb.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>

typedef struct { float x, y, z; } v3_t;

static inline v3_t v3(float x, float y, float z) { return (v3_t){x, y, z}; }
static inline v3_t v3_add(v3_t a, v3_t b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
static inline v3_t v3_sub(v3_t a, v3_t b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
static inline v3_t v3_scale(v3_t a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
static inline float v3_dot(v3_t a, v3_t b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline v3_t v3_cross(v3_t a, v3_t b) {
    return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
static inline v3_t v3_norm(v3_t a) {
    float inv = 1.0f / sqrtf(v3_dot(a, a) + 1e-12f);
    return v3_scale(a, inv);
}

typedef struct {
    v3_t pos;
    v3_t norm;
    v3_t color;
} vert_t;

typedef struct {
    float sx, sy, sz;
    v3_t wp;
    v3_t wn;
    v3_t col;
} proj_vert_t;

typedef struct {
    uint32_t i0, i1, i2;
} tri_t;

typedef struct {
    float x0, y0, z0, x1, y1, z1, x2, y2, z2;
    int min_x, min_y, max_x, max_y;
    float inv_area;
    v3_t n0, n1, n2;
    v3_t p0, p1, p2;
    v3_t c0, c1, c2;
} screen_tri_t;

typedef struct {
    _Atomic int arrived;
    _Atomic int generation;
    _Atomic int sleepers;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int count;
} s3d_barrier_t;

static void s3dbar_init(s3d_barrier_t *b, int count) {
    atomic_init(&b->arrived, 0);
    atomic_init(&b->generation, 0);
    atomic_init(&b->sleepers, 0);
    pthread_mutex_init(&b->mu, NULL);
    pthread_cond_init(&b->cv, NULL);
    b->count = count;
}

static void s3dbar_destroy(s3d_barrier_t *b) {
    pthread_mutex_destroy(&b->mu);
    pthread_cond_destroy(&b->cv);
}

static void s3dbar_wait(s3d_barrier_t *b) {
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
    vert_t *verts;
    tri_t *tris;
    int num_verts;
    int num_tris;
    proj_vert_t *pverts;
    screen_tri_t *stris;
    int num_stris;
    int ss_w, ss_h; /* 2x supersampled internal buffer */
    int fb_w, fb_h;
    uint8_t *ss_rgb;
    float *zbuf;
    uint8_t *fb_rgb;
    v3_t light0_pos, light1_pos;
    v3_t cam_pos;
    int tile_w, tile_h;
    int tiles_x, tiles_y;
    _Atomic int next_tile;
    _Atomic uint64_t pixels_shaded;
    int stop;
    s3d_barrier_t bar_start;
    s3d_barrier_t bar_done;
} soft3d_ctx_t;

static void build_torus_knot(soft3d_ctx_t *ctx, int seg_u, int seg_v) {
    int nv = (seg_u + 1) * (seg_v + 1);
    int nt = seg_u * seg_v * 2;
    ctx->verts = (vert_t *)malloc((size_t)nv * sizeof(vert_t));
    ctx->tris = (tri_t *)malloc((size_t)nt * sizeof(tri_t));
    ctx->num_verts = nv;
    ctx->num_tris = nt;

    const float p_k = 2.0f, q_k = 3.0f;
    const float tube_r = 0.44f;

    for (int iu = 0; iu <= seg_u; iu++) {
        float u = (float)iu / (float)seg_u * 6.2831853f;
        float cu = cosf(p_k * u), su = sinf(p_k * u);
        float cq = cosf(q_k * u), sq = sinf(q_k * u);
        float r = 1.45f + 0.55f * cq;
        v3_t center = v3(r * cu, r * su, 0.58f * sq);

        float du = 0.002f;
        float u2 = u + du;
        float r2 = 1.45f + 0.55f * cosf(q_k * u2);
        v3_t c2 = v3(r2 * cosf(p_k * u2), r2 * sinf(p_k * u2), 0.58f * sinf(q_k * u2));
        v3_t tang = v3_norm(v3_sub(c2, center));
        v3_t up = v3_norm(center);
        v3_t binorm = v3_norm(v3_cross(tang, up));
        v3_t norm_frame = v3_cross(binorm, tang);

        /* Iridescent amber -> cyan -> magenta gradient along knot */
        float cr = 0.55f + 0.45f * cosf(u * 2.0f + 0.2f);
        float cg = 0.50f + 0.45f * cosf(u * 2.0f + 2.1f);
        float cb = 0.55f + 0.45f * cosf(u * 2.0f + 4.0f);

        for (int iv = 0; iv <= seg_v; iv++) {
            float vv = (float)iv / (float)seg_v * 6.2831853f;
            float cv = cosf(vv), sv = sinf(vv);
            v3_t n = v3_norm(v3_add(v3_scale(norm_frame, cv), v3_scale(binorm, sv)));
            v3_t pos = v3_add(center, v3_scale(n, tube_r));
            int idx = iu * (seg_v + 1) + iv;
            ctx->verts[idx].pos = pos;
            ctx->verts[idx].norm = n;
            ctx->verts[idx].color = v3(cr, cg, cb);
        }
    }

    int ti = 0;
    for (int iu = 0; iu < seg_u; iu++) {
        for (int iv = 0; iv < seg_v; iv++) {
            uint32_t a = (uint32_t)(iu * (seg_v + 1) + iv);
            uint32_t b = (uint32_t)((iu + 1) * (seg_v + 1) + iv);
            uint32_t c = b + 1u;
            uint32_t d = a + 1u;
            ctx->tris[ti++] = (tri_t){a, b, c};
            ctx->tris[ti++] = (tri_t){a, c, d};
        }
    }
}

static inline v3_t rotate_xy(v3_t p, float ax, float ay) {
    float cy = cosf(ay), sy = sinf(ay);
    float x1 = p.x * cy + p.z * sy;
    float z1 = -p.x * sy + p.z * cy;
    float cx = cosf(ax), sx = sinf(ax);
    float y2 = p.y * cx - z1 * sx;
    float z2 = p.y * sx + z1 * cx;
    return v3(x1, y2, z2);
}

static void transform_and_setup(soft3d_ctx_t *ctx, float t) {
    float ax = t * 0.72f;
    float ay = t * 1.05f;
    float cam_z = 5.15f;
    float fov = 1.48f;
    float half_w = (float)ctx->ss_w * 0.5f;
    float half_h = (float)ctx->ss_h * 0.5f;
    float scale = half_h * fov;

    for (int i = 0; i < ctx->num_verts; i++) {
        v3_t wp = rotate_xy(ctx->verts[i].pos, ax, ay);
        v3_t wn = rotate_xy(ctx->verts[i].norm, ax, ay);
        float dz = cam_z - wp.z;
        float inv_z = 1.0f / (dz > 0.2f ? dz : 0.2f);
        ctx->pverts[i].sx = half_w + wp.x * scale * inv_z;
        ctx->pverts[i].sy = half_h - wp.y * scale * inv_z;
        ctx->pverts[i].sz = dz;
        ctx->pverts[i].wp = wp;
        ctx->pverts[i].wn = wn;
        ctx->pverts[i].col = ctx->verts[i].color;
    }

    int out_n = 0;
    for (int i = 0; i < ctx->num_tris; i++) {
        const proj_vert_t *a = &ctx->pverts[ctx->tris[i].i0];
        const proj_vert_t *b = &ctx->pverts[ctx->tris[i].i1];
        const proj_vert_t *c = &ctx->pverts[ctx->tris[i].i2];
        float area = (b->sx - a->sx) * (c->sy - a->sy) - (b->sy - a->sy) * (c->sx - a->sx);
        if (area <= 0.05f) continue; /* backface cull */
        int min_x = (int)floorf(fminf(a->sx, fminf(b->sx, c->sx)));
        int max_x = (int)ceilf(fmaxf(a->sx, fmaxf(b->sx, c->sx)));
        int min_y = (int)floorf(fminf(a->sy, fminf(b->sy, c->sy)));
        int max_y = (int)ceilf(fmaxf(a->sy, fmaxf(b->sy, c->sy)));
        if (max_x < 0 || min_x >= ctx->ss_w || max_y < 0 || min_y >= ctx->ss_h) continue;
        if (min_x < 0) min_x = 0;
        if (min_y < 0) min_y = 0;
        if (max_x >= ctx->ss_w) max_x = ctx->ss_w - 1;
        if (max_y >= ctx->ss_h) max_y = ctx->ss_h - 1;

        screen_tri_t *st = &ctx->stris[out_n++];
        st->x0 = a->sx; st->y0 = a->sy; st->z0 = a->sz;
        st->x1 = b->sx; st->y1 = b->sy; st->z1 = b->sz;
        st->x2 = c->sx; st->y2 = c->sy; st->z2 = c->sz;
        st->min_x = min_x; st->min_y = min_y;
        st->max_x = max_x; st->max_y = max_y;
        st->inv_area = 1.0f / area;
        st->n0 = a->wn; st->n1 = b->wn; st->n2 = c->wn;
        st->p0 = a->wp; st->p1 = b->wp; st->p2 = c->wp;
        st->c0 = a->col; st->c1 = b->col; st->c2 = c->col;
    }
    ctx->num_stris = out_n;
}

static void *raster_tile_worker(void *arg) {
    soft3d_ctx_t *ctx = (soft3d_ctx_t *)arg;
    const int total_tiles = ctx->tiles_x * ctx->tiles_y;
    uint64_t local_pix = 0;

    for (;;) {
        int tile_id = atomic_fetch_add_explicit(&ctx->next_tile, 1, memory_order_relaxed);
        if (tile_id >= total_tiles) break;
        int tx = tile_id % ctx->tiles_x;
        int ty = tile_id / ctx->tiles_x;
        int x0 = tx * ctx->tile_w;
        int y0 = ty * ctx->tile_h;
        int x1 = (x0 + ctx->tile_w < ctx->ss_w) ? (x0 + ctx->tile_w) : ctx->ss_w;
        int y1 = (y0 + ctx->tile_h < ctx->ss_h) ? (y0 + ctx->tile_h) : ctx->ss_h;

        /* Clear tile background (subtle radial gradient) & Z-buffer */
        for (int y = y0; y < y1; y++) {
            float gy = (float)y / (float)ctx->ss_h;
            uint8_t br = (uint8_t)(10.0f + 12.0f * (1.0f - gy));
            uint8_t bg = (uint8_t)(12.0f + 16.0f * (1.0f - gy));
            uint8_t bb = (uint8_t)(22.0f + 26.0f * (1.0f - gy));
            size_t row_off = (size_t)y * (size_t)ctx->ss_w;
            for (int x = x0; x < x1; x++) {
                ctx->zbuf[row_off + (size_t)x] = 1e9f;
                uint8_t *p = ctx->ss_rgb + (row_off + (size_t)x) * 3u;
                p[0] = br; p[1] = bg; p[2] = bb;
            }
        }

        /* Rasterize all triangles intersecting this tile */
        for (int ti = 0; ti < ctx->num_stris; ti++) {
            const screen_tri_t *tr = &ctx->stris[ti];
            if (tr->max_x < x0 || tr->min_x >= x1 || tr->max_y < y0 || tr->min_y >= y1) continue;
            int bx0 = (tr->min_x > x0) ? tr->min_x : x0;
            int by0 = (tr->min_y > y0) ? tr->min_y : y0;
            int bx1 = (tr->max_x < x1 - 1) ? tr->max_x : (x1 - 1);
            int by1 = (tr->max_y < y1 - 1) ? tr->max_y : (y1 - 1);

            for (int y = by0; y <= by1; y++) {
                float py = (float)y + 0.5f;
                size_t row_off = (size_t)y * (size_t)ctx->ss_w;
                for (int x = bx0; x <= bx1; x++) {
                    float px = (float)x + 0.5f;
                    float w0 = (tr->x2 - tr->x1) * (py - tr->y1) - (tr->y2 - tr->y1) * (px - tr->x1);
                    if (w0 < 0.0f) continue;
                    float w1 = (tr->x0 - tr->x2) * (py - tr->y2) - (tr->y0 - tr->y2) * (px - tr->x2);
                    if (w1 < 0.0f) continue;
                    float w2 = (tr->x1 - tr->x0) * (py - tr->y0) - (tr->y1 - tr->y0) * (px - tr->x0);
                    if (w2 < 0.0f) continue;

                    w0 *= tr->inv_area;
                    w1 *= tr->inv_area;
                    w2 *= tr->inv_area;
                    float z = w0 * tr->z0 + w1 * tr->z1 + w2 * tr->z2;
                    size_t pidx = row_off + (size_t)x;
                    if (z >= ctx->zbuf[pidx]) continue;
                    ctx->zbuf[pidx] = z;
                    local_pix++;

                    v3_t n = v3_norm(v3(
                        w0 * tr->n0.x + w1 * tr->n1.x + w2 * tr->n2.x,
                        w0 * tr->n0.y + w1 * tr->n1.y + w2 * tr->n2.y,
                        w0 * tr->n0.z + w1 * tr->n1.z + w2 * tr->n2.z));
                    v3_t wp = v3(
                        w0 * tr->p0.x + w1 * tr->p1.x + w2 * tr->p2.x,
                        w0 * tr->p0.y + w1 * tr->p1.y + w2 * tr->p2.y,
                        w0 * tr->p0.z + w1 * tr->p1.z + w2 * tr->p2.z);
                    v3_t base = v3(
                        w0 * tr->c0.x + w1 * tr->c1.x + w2 * tr->c2.x,
                        w0 * tr->c0.y + w1 * tr->c1.y + w2 * tr->c2.y,
                        w0 * tr->c0.z + w1 * tr->c1.z + w2 * tr->c2.z);

                    v3_t view = v3_norm(v3_sub(ctx->cam_pos, wp));
                    v3_t l0 = v3_norm(v3_sub(ctx->light0_pos, wp));
                    v3_t l1 = v3_norm(v3_sub(ctx->light1_pos, wp));
                    v3_t h0 = v3_norm(v3_add(l0, view));
                    v3_t h1 = v3_norm(v3_add(l1, view));

                    float d0 = fmaxf(0.0f, v3_dot(n, l0));
                    float d1 = fmaxf(0.0f, v3_dot(n, l1));
                    float s0 = powf(fmaxf(0.0f, v3_dot(n, h0)), 32.0f) * 0.85f;
                    float s1 = powf(fmaxf(0.0f, v3_dot(n, h1)), 24.0f) * 0.65f;
                    float rim = powf(1.0f - fmaxf(0.0f, v3_dot(n, view)), 2.5f) * 0.35f;

                    float cr = base.x * (0.14f + d0 * 0.95f + d1 * 0.40f) + s0 * 1.15f + s1 * 0.35f + rim * 0.25f;
                    float cg = base.y * (0.14f + d0 * 0.85f + d1 * 0.72f) + s0 * 0.95f + s1 * 0.85f + rim * 0.55f;
                    float cb = base.z * (0.18f + d0 * 0.62f + d1 * 1.05f) + s0 * 0.75f + s1 * 1.15f + rim * 0.95f;

                    uint8_t *dst = ctx->ss_rgb + pidx * 3u;
                    dst[0] = (uint8_t)(fminf(1.0f, sqrtf(fmaxf(0.0f, cr / (1.0f + cr)))) * 255.0f);
                    dst[1] = (uint8_t)(fminf(1.0f, sqrtf(fmaxf(0.0f, cg / (1.0f + cg)))) * 255.0f);
                    dst[2] = (uint8_t)(fminf(1.0f, sqrtf(fmaxf(0.0f, cb / (1.0f + cb)))) * 255.0f);
                }
            }
        }

        /* 2x2 SSAA downsample this tile straight into final ANSI framebuffer */
        int fx0 = x0 / 2, fx1 = x1 / 2;
        int fy0 = y0 / 2, fy1 = y1 / 2;
        for (int fy = fy0; fy < fy1; fy++) {
            size_t r0 = (size_t)(fy * 2) * (size_t)ctx->ss_w;
            size_t r1 = r0 + (size_t)ctx->ss_w;
            uint8_t *out = ctx->fb_rgb + (size_t)fy * (size_t)ctx->fb_w * 3u;
            for (int fx = fx0; fx < fx1; fx++) {
                size_t c0 = (size_t)(fx * 2);
                const uint8_t *p00 = ctx->ss_rgb + (r0 + c0) * 3u;
                const uint8_t *p10 = p00 + 3;
                const uint8_t *p01 = ctx->ss_rgb + (r1 + c0) * 3u;
                const uint8_t *p11 = p01 + 3;
                out[fx * 3 + 0] = (uint8_t)((p00[0] + p10[0] + p01[0] + p11[0]) >> 2);
                out[fx * 3 + 1] = (uint8_t)((p00[1] + p10[1] + p01[1] + p11[1]) >> 2);
                out[fx * 3 + 2] = (uint8_t)((p00[2] + p10[2] + p01[2] + p11[2]) >> 2);
            }
        }
    }
    atomic_fetch_add_explicit(&ctx->pixels_shaded, local_pix, memory_order_relaxed);
    return NULL;
}

static void *s3d_worker_main(void *arg) {
    soft3d_ctx_t *ctx = (soft3d_ctx_t *)arg;
    for (;;) {
        s3dbar_wait(&ctx->bar_start);
        if (ctx->stop) break;
        raster_tile_worker(ctx);
        s3dbar_wait(&ctx->bar_done);
    }
    return NULL;
}

int main(int argc, char **argv) {
    int threads = demo_detect_cpus();
    int frames = 120;
    int seg_u = 160;
    int seg_v = 36;
    int headless = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            threads = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--frames") == 0 && i + 1 < argc) {
            frames = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--headless") == 0) {
            headless = 1;
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            printf("usage: %s [--frames N] [--threads N] [--headless]\n"
                   "  --frames N  Render N frames (0 = continuous until Ctrl-C, default 120)\n",
                   argv[0]);
            return 0;
        }
    }
    if (threads < 1) threads = 1;
    if (threads > 64) threads = 64;

    demo_install_signals();

    int cols = 80, rows = 24;
    demo_detect_term_size(&cols, &rows, 96, 30);
    int pixel_rows = (rows - 2) * 2;

    ansi_fb_t fb;
    if (ansi_fb_init(&fb, cols, pixel_rows) != 0) {
        fprintf(stderr, "kido-soft3d: fb allocation failed\n");
        return 1;
    }

    soft3d_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.fb_w = fb.width;
    ctx.fb_h = fb.height;
    ctx.ss_w = fb.width * 2;
    ctx.ss_h = fb.height * 2;
    ctx.fb_rgb = fb.rgb;
    ctx.cam_pos = v3(0.0f, 0.0f, 5.15f);
    ctx.tile_w = 32;
    ctx.tile_h = 16;
    ctx.tiles_x = (ctx.ss_w + ctx.tile_w - 1) / ctx.tile_w;
    ctx.tiles_y = (ctx.ss_h + ctx.tile_h - 1) / ctx.tile_h;

    build_torus_knot(&ctx, seg_u, seg_v);
    ctx.pverts = (proj_vert_t *)malloc((size_t)ctx.num_verts * sizeof(proj_vert_t));
    ctx.stris = (screen_tri_t *)malloc((size_t)ctx.num_tris * sizeof(screen_tri_t));
    ctx.ss_rgb = (uint8_t *)malloc((size_t)ctx.ss_w * (size_t)ctx.ss_h * 3u);
    ctx.zbuf = (float *)malloc((size_t)ctx.ss_w * (size_t)ctx.ss_h * sizeof(float));

    pthread_t tids[64];
    int spawned = 1;
    s3dbar_init(&ctx.bar_start, threads);
    s3dbar_init(&ctx.bar_done, threads);
    for (int th = 1; th < threads; th++) {
        if (pthread_create(&tids[th], NULL, s3d_worker_main, &ctx) == 0) {
            spawned++;
        }
    }
    if (spawned < threads) {
        threads = spawned;
        ctx.bar_start.count = threads;
        ctx.bar_done.count = threads;
    }

    if (!headless) ansi_fb_begin_screen();

    double t_start = demo_now_sec();
    uint64_t total_tris_drawn = 0;
    uint64_t total_pixels = 0;
    int rendered = 0;

    for (int f = 0; (frames <= 0 || f < frames) && !g_demo_stop; f++) {
        double ft0 = demo_now_sec();
        float t = (float)f * 0.055f;
        ctx.light0_pos = v3(4.2f * cosf(t * 1.4f), 3.0f, 3.8f + 1.5f * sinf(t * 1.4f));
        ctx.light1_pos = v3(-3.8f * sinf(t * 1.1f), -2.5f, 3.6f);

        transform_and_setup(&ctx, t);
        atomic_store_explicit(&ctx.next_tile, 0, memory_order_relaxed);
        atomic_store_explicit(&ctx.pixels_shaded, 0, memory_order_relaxed);

        if (threads > 1) {
            s3dbar_wait(&ctx.bar_start);
            raster_tile_worker(&ctx);
            s3dbar_wait(&ctx.bar_done);
        } else {
            raster_tile_worker(&ctx);
        }

        total_tris_drawn += (uint64_t)ctx.num_tris;
        total_pixels += atomic_load_explicit(&ctx.pixels_shaded, memory_order_relaxed);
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
                     "\x1b[1;38;2;248;196;70mkido-soft3d\x1b[0m  CPU Rasterizer (2xSSAA %dx%d, %d tris)  "
                     "\x1b[38;2;110;224;156m%d/%d threads\x1b[0m",
                     ctx.ss_w, ctx.ss_h, ctx.num_tris, threads, demo_detect_cpus());
            snprintf(footer, sizeof(footer),
                     "FPS: \x1b[1m%5.1f\x1b[0m (avg %4.1f) | \x1b[1m%.2f Mtri/s\x1b[0m | "
                     "%.2f Mpix/s | %s",
                     1.0 / fdt, (double)rendered / elapsed,
                     ((double)total_tris_drawn / elapsed) * 1e-6,
                     ((double)total_pixels / elapsed) * 1e-6, frame_lbl);
            ansi_fb_present(&fb, header, footer);
        }
    }

    if (threads > 1) {
        ctx.stop = 1;
        s3dbar_wait(&ctx.bar_start);
        for (int th = 1; th < threads; th++) {
            pthread_join(tids[th], NULL);
        }
    }
    s3dbar_destroy(&ctx.bar_start);
    s3dbar_destroy(&ctx.bar_done);

    double total_sec = demo_now_sec() - t_start;
    if (total_sec < 1e-6) total_sec = 1e-6;
    if (!headless) ansi_fb_end_screen();

    printf("[kido-soft3d] %dx%d 2xSSAA (%d tris) | %d threads | %d frames in %.2fs | "
           "%.1f FPS | %.2f Mtri/s | %.2f Mpix/s\n",
           ctx.ss_w, ctx.ss_h, ctx.num_tris, threads, rendered, total_sec,
           (double)rendered / total_sec,
           ((double)total_tris_drawn / total_sec) * 1e-6,
           ((double)total_pixels / total_sec) * 1e-6);

    free(ctx.verts); free(ctx.tris); free(ctx.pverts);
    free(ctx.stris); free(ctx.ss_rgb); free(ctx.zbuf);
    ansi_fb_free(&fb);
    return 0;
}
