/*
 * Copyright (c) 2026 The kido authors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Interactive Darwin ARM64 QuartzCore (CAMetalLayer) + Metal.framework 3D & Compute demo.
 *
 * Loads a real Apple .metallib (embedded from demo3d.metallib or via --metallib),
 * runs GPU-resident Metal compute pipelines (particle field + 2-dispatch ping-pong
 * wave heightfield/normal mesh generation, zero CPU readback), polls native
 * KMTL_FEAT_INPUT events, and renders HiDPI 3D scenes over a studio gradient background.
 *
 * Controls (live mode, --frames 0):
 *   Mouse drag / WASD / Arrows : orbit camera (+ cursor attractor / ripple drops)
 *   Mouse wheel / + -          : zoom in / out
 *   1..5 / n                   : switch scene (Torus+Cube / Particle Galaxy / Ripple Mesh / Gyroscope / Trefoil)
 *   g                          : toggle GPU compute simulation On / Off
 *   c                          : cycle color palette
 *   f                          : toggle 60 FPS cap / uncapped Max FPS
 *   Space                      : pause / resume animation
 *   r / double-click           : reset camera and re-seed GPU simulation
 *   q / Esc / Ctrl-C           : quit cleanly with summary stats
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <poll.h>
#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <termios.h>
#include <unistd.h>

#include "demo3d_metallib.h"

/* Native VirtIO-Metal KMTL_FEAT_INPUT wire structs (exact match to kmtl_proto.h). */
typedef struct {
    uint64_t timestamp_ns;
    uint16_t type;
    uint16_t code;
    uint32_t flags;
    int32_t x_q16;
    int32_t y_q16;
    int32_t dx_q16;
    int32_t dy_q16;
} kido_input_event_t;

typedef struct {
    uint32_t tier;
    uint32_t source_max_hz;
    uint32_t ring_capacity;
    uint32_t cap_flags;
    uint32_t reserved[2];
} kido_input_caps_t;

typedef struct {
    kido_input_caps_t caps;
    uint32_t count;
    uint32_t pending;
    uint64_t coalesced_count;
    uint64_t dropped_count;
} kido_input_poll_resp_t;

enum {
    KIDO_IN_EV_KEY_DOWN = 1,
    KIDO_IN_EV_KEY_UP   = 2,
    KIDO_IN_EV_PTR_MOVE = 4,
    KIDO_IN_EV_BTN_DOWN = 5,
    KIDO_IN_EV_BTN_UP   = 6,
    KIDO_IN_EV_SCROLL   = 7,
    KIDO_IN_EV_FOCUS    = 12,
};

@interface NSObject (KidoMetalDeviceInputSPI)
- (BOOL)kidoSupportsInput;
- (BOOL)kidoPollInputEvents:(kido_input_event_t *)outEvents
                   maxCount:(uint32_t)maxCount
                    outResp:(kido_input_poll_resp_t *)outResp;
@end

@interface CAMetalLayer (KidoMetal3DDisplaySPI)
- (BOOL)kidoWindowClosed;
@end

static volatile sig_atomic_t gStopRequested = 0;
static struct termios gOrigTermios;
static int gTermiosActive = 0;

static void
restoreTerminal(void)
{
    if (gTermiosActive) {
        tcsetattr(STDIN_FILENO, TCSANOW, &gOrigTermios);
        gTermiosActive = 0;
    }
}

static void
handleStopSignal(int sig)
{
    (void)sig;
    gStopRequested = 1;
}

typedef struct {
    float pos[3];
    float normal[3];
    float color[3];
} Vertex3D;

typedef struct {
    float mvp[16];
    float model[16];
    float lightDir[4];
    float eyePos[4];
} Uniforms3D;

typedef struct {
    float attractor[4];
    float params[4];
} ParticleSimParams;

typedef struct {
    float vp[16];
    float camRight[4];
    float camUp[4];
} ParticleRenderUniforms;

typedef struct {
    uint32_t dims[4];
    float drop[4];
    float params[4];
} RippleParams;

enum {
    kNumScenes = 5,
    kParticleCount = 16384,
    kRippleGridW = 64,
    kRippleGridH = 64,
};

typedef struct {
    id<MTLBuffer> vb;
    id<MTLBuffer> ib;
    uint32_t vertCount;
    uint32_t idxCount;
    float *basePhase; /* per-vertex palette phase [0..2*pi) for fast recoloring */
} MeshGPU;

static void
mat4Identity(float m[16])
{
    memset(m, 0, 16 * sizeof(float));
    m[0] = m[5] = m[10] = m[15] = 1.0f;
}

static void
mat4Mul(float out[16], const float a[16], const float b[16])
{
    float r[16];
    for (int col = 0; col < 4; col++) {
        for (int row = 0; row < 4; row++) {
            r[col * 4 + row] =
                a[0 * 4 + row] * b[col * 4 + 0] +
                a[1 * 4 + row] * b[col * 4 + 1] +
                a[2 * 4 + row] * b[col * 4 + 2] +
                a[3 * 4 + row] * b[col * 4 + 3];
        }
    }
    memcpy(out, r, sizeof(r));
}

static void
mat4Perspective(float m[16], float fovY, float aspect, float zn, float zf)
{
    memset(m, 0, 16 * sizeof(float));
    float ys = 1.0f / tanf(fovY * 0.5f);
    float xs = ys / aspect;
    float zs = zf / (zn - zf);
    m[0] = xs;
    m[5] = ys;
    m[10] = zs;
    m[11] = -1.0f;
    m[14] = zn * zs;
}

static void
mat4Translate(float m[16], float x, float y, float z)
{
    mat4Identity(m);
    m[12] = x;
    m[13] = y;
    m[14] = z;
}

static void
mat4Scale(float m[16], float sx, float sy, float sz)
{
    mat4Identity(m);
    m[0] = sx;
    m[5] = sy;
    m[10] = sz;
}

static void
mat4RotateX(float m[16], float a)
{
    mat4Identity(m);
    float c = cosf(a), s = sinf(a);
    m[5] = c;
    m[6] = s;
    m[9] = -s;
    m[10] = c;
}

static void
mat4RotateY(float m[16], float a)
{
    mat4Identity(m);
    float c = cosf(a), s = sinf(a);
    m[0] = c;
    m[2] = -s;
    m[8] = s;
    m[10] = c;
}

static void
mat4RotateZ(float m[16], float a)
{
    mat4Identity(m);
    float c = cosf(a), s = sinf(a);
    m[0] = c;
    m[1] = s;
    m[4] = -s;
    m[5] = c;
}

static const char *kSceneNames[kNumScenes] = {
    "Torus + Cube",
    "Compute Particle Galaxy",
    "Compute Ripple Mesh",
    "Gyroscope Rings",
    "Trefoil Knot",
};

static const char *kPaletteNames[4] = {
    "Iridescent",
    "Ember Gold",
    "Ocean Aurora",
    "Cyber Neon",
};

static void
evalPalette(int palette, float phase, float outRgb[3])
{
    switch (palette & 3) {
        case 1: /* Ember Gold */
            outRgb[0] = 0.72f + 0.26f * cosf(phase + 0.0f);
            outRgb[1] = 0.44f + 0.34f * cosf(phase + 1.05f);
            outRgb[2] = 0.18f + 0.16f * cosf(phase + 2.40f);
            break;
        case 2: /* Ocean Aurora */
            outRgb[0] = 0.16f + 0.20f * cosf(phase + 2.4f);
            outRgb[1] = 0.62f + 0.32f * cosf(phase + 0.4f);
            outRgb[2] = 0.74f + 0.24f * cosf(phase + 4.4f);
            break;
        case 3: /* Cyber Neon */
            outRgb[0] = 0.64f + 0.34f * cosf(phase + 0.3f);
            outRgb[1] = 0.28f + 0.42f * cosf(phase + 3.1f);
            outRgb[2] = 0.72f + 0.26f * cosf(phase + 5.2f);
            break;
        default: /* Iridescent */
            outRgb[0] = 0.55f + 0.42f * cosf(phase + 0.0f);
            outRgb[1] = 0.55f + 0.42f * cosf(phase + 2.094f);
            outRgb[2] = 0.58f + 0.40f * cosf(phase + 4.188f);
            break;
    }
}

static void
recolorMesh(MeshGPU *m, int palette)
{
    if (!m || !m->vb || !m->basePhase) return;
    Vertex3D *verts = (Vertex3D *)[m->vb contents];
    if (!verts) return;
    for (uint32_t i = 0; i < m->vertCount; i++) {
        evalPalette(palette, m->basePhase[i], verts[i].color);
    }
}

static void
freeMeshGPU(MeshGPU *m)
{
    if (!m) return;
    [m->vb release];
    [m->ib release];
    free(m->basePhase);
    memset(m, 0, sizeof(*m));
}

static void
buildTorusMeshGPU(id<MTLDevice> dev, float R, float r, int segU, int segV,
                  int palette, float phaseOff, MeshGPU *out)
{
    uint32_t vc = (uint32_t)((segU + 1) * (segV + 1));
    uint32_t ic = (uint32_t)(segU * segV * 6);
    Vertex3D *verts = (Vertex3D *)calloc(vc, sizeof(Vertex3D));
    uint16_t *idx = (uint16_t *)calloc(ic, sizeof(uint16_t));
    float *phases = (float *)calloc(vc, sizeof(float));

    uint32_t k = 0;
    for (int i = 0; i <= segU; i++) {
        float u = (float)i / (float)segU * (float)(2.0 * M_PI);
        float cu = cosf(u), su = sinf(u);
        for (int j = 0; j <= segV; j++) {
            float v = (float)j / (float)segV * (float)(2.0 * M_PI);
            float cv = cosf(v), sv = sinf(v);
            float x = (R + r * cv) * cu;
            float y = (R + r * cv) * su;
            float z = r * sv;
            float nx = cv * cu;
            float ny = cv * su;
            float nz = sv;
            float ph = u + phaseOff;
            phases[k] = ph;
            verts[k].pos[0] = x;
            verts[k].pos[1] = y;
            verts[k].pos[2] = z;
            verts[k].normal[0] = nx;
            verts[k].normal[1] = ny;
            verts[k].normal[2] = nz;
            evalPalette(palette, ph, verts[k].color);
            k++;
        }
    }

    uint32_t p = 0;
    int stride = segV + 1;
    for (int i = 0; i < segU; i++) {
        for (int j = 0; j < segV; j++) {
            uint16_t a = (uint16_t)(i * stride + j);
            uint16_t b = (uint16_t)((i + 1) * stride + j);
            uint16_t c = (uint16_t)((i + 1) * stride + (j + 1));
            uint16_t d = (uint16_t)(i * stride + (j + 1));
            idx[p++] = a;
            idx[p++] = b;
            idx[p++] = c;
            idx[p++] = a;
            idx[p++] = c;
            idx[p++] = d;
        }
    }

    out->vb = [dev newBufferWithBytes:verts
                               length:vc * sizeof(Vertex3D)
                              options:MTLResourceStorageModeShared];
    out->ib = [dev newBufferWithBytes:idx
                               length:ic * sizeof(uint16_t)
                              options:MTLResourceStorageModeShared];
    out->vertCount = vc;
    out->idxCount = ic;
    out->basePhase = phases;
    free(verts);
    free(idx);
}

static void
buildCubeMeshGPU(id<MTLDevice> dev, float half, int palette, MeshGPU *out)
{
    static const float faceNormals[6][3] = {
        { 0,  0,  1}, { 0,  0, -1},
        { 1,  0,  0}, {-1,  0,  0},
        { 0,  1,  0}, { 0, -1,  0},
    };
    static const float facePhases[6] = {
        0.0f, 2.1f, 4.2f, 1.05f, 5.2f, 3.15f,
    };
    static const float faceQuads[6][4][3] = {
        {{-1, -1,  1}, { 1, -1,  1}, { 1,  1,  1}, {-1,  1,  1}},
        {{ 1, -1, -1}, {-1, -1, -1}, {-1,  1, -1}, { 1,  1, -1}},
        {{ 1, -1,  1}, { 1, -1, -1}, { 1,  1, -1}, { 1,  1,  1}},
        {{-1, -1, -1}, {-1, -1,  1}, {-1,  1,  1}, {-1,  1, -1}},
        {{-1,  1,  1}, { 1,  1,  1}, { 1,  1, -1}, {-1,  1, -1}},
        {{-1, -1, -1}, { 1, -1, -1}, { 1, -1,  1}, {-1, -1,  1}},
    };

    Vertex3D *verts = (Vertex3D *)calloc(24, sizeof(Vertex3D));
    uint16_t *idx = (uint16_t *)calloc(36, sizeof(uint16_t));
    float *phases = (float *)calloc(24, sizeof(float));

    for (int f = 0; f < 6; f++) {
        for (int v = 0; v < 4; v++) {
            uint32_t vi = (uint32_t)(f * 4 + v);
            Vertex3D *dst = &verts[vi];
            dst->pos[0] = faceQuads[f][v][0] * half;
            dst->pos[1] = faceQuads[f][v][1] * half;
            dst->pos[2] = faceQuads[f][v][2] * half;
            dst->normal[0] = faceNormals[f][0];
            dst->normal[1] = faceNormals[f][1];
            dst->normal[2] = faceNormals[f][2];
            phases[vi] = facePhases[f];
            evalPalette(palette, phases[vi], dst->color);
        }
        uint16_t base = (uint16_t)(f * 4);
        idx[f * 6 + 0] = base + 0;
        idx[f * 6 + 1] = base + 1;
        idx[f * 6 + 2] = base + 2;
        idx[f * 6 + 3] = base + 0;
        idx[f * 6 + 4] = base + 2;
        idx[f * 6 + 5] = base + 3;
    }

    out->vb = [dev newBufferWithBytes:verts
                               length:24 * sizeof(Vertex3D)
                              options:MTLResourceStorageModeShared];
    out->ib = [dev newBufferWithBytes:idx
                               length:36 * sizeof(uint16_t)
                              options:MTLResourceStorageModeShared];
    out->vertCount = 24;
    out->idxCount = 36;
    out->basePhase = phases;
    free(verts);
    free(idx);
}

static void
buildOctahedronMeshGPU(id<MTLDevice> dev, float radius, int palette, MeshGPU *out)
{
    static const float pts[6][3] = {
        { 0,  1,  0}, { 0, -1,  0},
        { 1,  0,  0}, {-1,  0,  0},
        { 0,  0,  1}, { 0,  0, -1},
    };
    static const int tris[8][3] = {
        {0, 4, 2}, {0, 2, 5}, {0, 5, 3}, {0, 3, 4},
        {1, 2, 4}, {1, 5, 2}, {1, 3, 5}, {1, 4, 3},
    };

    Vertex3D *verts = (Vertex3D *)calloc(24, sizeof(Vertex3D));
    uint16_t *idx = (uint16_t *)calloc(24, sizeof(uint16_t));
    float *phases = (float *)calloc(24, sizeof(float));

    for (int f = 0; f < 8; f++) {
        const float *p0 = pts[tris[f][0]];
        const float *p1 = pts[tris[f][1]];
        const float *p2 = pts[tris[f][2]];
        float e1[3] = { p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2] };
        float e2[3] = { p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2] };
        float n[3] = {
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        };
        float nl = sqrtf(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        if (nl > 1e-6f) {
            n[0] /= nl; n[1] /= nl; n[2] /= nl;
        }
        float ph = (float)f * 0.7854f;
        for (int v = 0; v < 3; v++) {
            uint32_t vi = (uint32_t)(f * 3 + v);
            const float *p = pts[tris[f][v]];
            verts[vi].pos[0] = p[0] * radius;
            verts[vi].pos[1] = p[1] * radius;
            verts[vi].pos[2] = p[2] * radius;
            verts[vi].normal[0] = n[0];
            verts[vi].normal[1] = n[1];
            verts[vi].normal[2] = n[2];
            phases[vi] = ph;
            evalPalette(palette, ph, verts[vi].color);
            idx[vi] = (uint16_t)vi;
        }
    }

    out->vb = [dev newBufferWithBytes:verts
                               length:24 * sizeof(Vertex3D)
                              options:MTLResourceStorageModeShared];
    out->ib = [dev newBufferWithBytes:idx
                               length:24 * sizeof(uint16_t)
                              options:MTLResourceStorageModeShared];
    out->vertCount = 24;
    out->idxCount = 24;
    out->basePhase = phases;
    free(verts);
    free(idx);
}

static void
trefoilPoint(float u, float out[3])
{
    float cu = cosf(u), su = sinf(u);
    float c2 = cosf(2.0f * u), s2 = sinf(2.0f * u);
    float s3 = sinf(3.0f * u);
    out[0] = (su + 2.0f * s2) * 0.46f;
    out[1] = (cu - 2.0f * c2) * 0.46f;
    out[2] = (-s3) * 0.52f;
}

static void
buildTrefoilMeshGPU(id<MTLDevice> dev, int segU, int segV, float tubeR, int palette, MeshGPU *out)
{
    uint32_t vc = (uint32_t)((segU + 1) * (segV + 1));
    uint32_t ic = (uint32_t)(segU * segV * 6);
    Vertex3D *verts = (Vertex3D *)calloc(vc, sizeof(Vertex3D));
    uint16_t *idx = (uint16_t *)calloc(ic, sizeof(uint16_t));
    float *phases = (float *)calloc(vc, sizeof(float));

    uint32_t k = 0;
    for (int i = 0; i <= segU; i++) {
        float u = (float)i / (float)segU * (float)(2.0 * M_PI);
        float c[3], cNext[3], cPrev[3];
        trefoilPoint(u, c);
        trefoilPoint(u + 0.004f, cNext);
        trefoilPoint(u - 0.004f, cPrev);
        float T[3] = { cNext[0] - cPrev[0], cNext[1] - cPrev[1], cNext[2] - cPrev[2] };
        float tl = sqrtf(T[0] * T[0] + T[1] * T[1] + T[2] * T[2]);
        if (tl > 1e-6f) { T[0] /= tl; T[1] /= tl; T[2] /= tl; }
        /* Stable Frenet-like frame */
        float up[3] = { 0.0f, 0.0f, 1.0f };
        if (fabsf(T[2]) > 0.92f) { up[0] = 0.0f; up[1] = 1.0f; up[2] = 0.0f; }
        float N[3] = {
            T[1] * up[2] - T[2] * up[1],
            T[2] * up[0] - T[0] * up[2],
            T[0] * up[1] - T[1] * up[0],
        };
        float nl = sqrtf(N[0] * N[0] + N[1] * N[1] + N[2] * N[2]);
        if (nl > 1e-6f) { N[0] /= nl; N[1] /= nl; N[2] /= nl; }
        float B[3] = {
            T[1] * N[2] - T[2] * N[1],
            T[2] * N[0] - T[0] * N[2],
            T[0] * N[1] - T[1] * N[0],
        };

        for (int j = 0; j <= segV; j++) {
            float v = (float)j / (float)segV * (float)(2.0 * M_PI);
            float cv = cosf(v), sv = sinf(v);
            float nx = cv * N[0] + sv * B[0];
            float ny = cv * N[1] + sv * B[1];
            float nz = cv * N[2] + sv * B[2];
            float ph = u * 2.0f + v * 0.25f;
            phases[k] = ph;
            verts[k].pos[0] = c[0] + nx * tubeR;
            verts[k].pos[1] = c[1] + ny * tubeR;
            verts[k].pos[2] = c[2] + nz * tubeR;
            verts[k].normal[0] = nx;
            verts[k].normal[1] = ny;
            verts[k].normal[2] = nz;
            evalPalette(palette, ph, verts[k].color);
            k++;
        }
    }

    uint32_t p = 0;
    int stride = segV + 1;
    for (int i = 0; i < segU; i++) {
        for (int j = 0; j < segV; j++) {
            uint16_t a = (uint16_t)(i * stride + j);
            uint16_t b = (uint16_t)((i + 1) * stride + j);
            uint16_t c = (uint16_t)((i + 1) * stride + (j + 1));
            uint16_t d = (uint16_t)(i * stride + (j + 1));
            idx[p++] = a;
            idx[p++] = b;
            idx[p++] = c;
            idx[p++] = a;
            idx[p++] = c;
            idx[p++] = d;
        }
    }

    out->vb = [dev newBufferWithBytes:verts
                               length:vc * sizeof(Vertex3D)
                              options:MTLResourceStorageModeShared];
    out->ib = [dev newBufferWithBytes:idx
                               length:ic * sizeof(uint16_t)
                              options:MTLResourceStorageModeShared];
    out->vertCount = vc;
    out->idxCount = ic;
    out->basePhase = phases;
    free(verts);
    free(idx);
}

typedef struct {
    float camYaw;
    float camPitch;
    float camDist;
    float velYaw;
    float velPitch;
    int paused;
    int computeEnabled;
    int uncappedFps;
    int sceneIdx;
    int paletteIdx;
    int paletteDirty;
    int sceneChanged;
    int computeToggled;
    int fpsToggled;
    int simResetRequested;
    int quitRequested;
    int dragging;
    float ptrNormX;
    float ptrNormY;
    int ptrActive;
    float burstPulse;
    int dropPending;
    float dropU;
    float dropV;
    /* Stdin escape fallback parser (headless terminals without KMTL_FEAT_INPUT) */
    int escState; /* 0=normal, 1=ESC, 2=CSI */
} InteractiveState;

static void
resetCamera(InteractiveState *st)
{
    st->camYaw = 0.0f;
    st->camPitch = 0.28f;
    st->camDist = 4.4f;
    st->velYaw = 0.0f;
    st->velPitch = 0.0f;
}

static void
clampCamera(InteractiveState *st)
{
    if (st->camPitch > 1.35f) st->camPitch = 1.35f;
    if (st->camPitch < -1.35f) st->camPitch = -1.35f;
    if (st->camDist < 2.2f) st->camDist = 2.2f;
    if (st->camDist > 9.5f) st->camDist = 9.5f;
}

static void
applyHidKeyDown(InteractiveState *st, uint16_t hid)
{
    switch (hid) {
        case 0x14: /* Q */
        case 0x29: /* Escape */
            st->quitRequested = 1;
            break;
        case 0x2c: /* Space */
            st->paused = !st->paused;
            break;
        case 0x1a: /* W */
        case 0x52: /* ArrowUp */
            st->camPitch -= 0.12f;
            clampCamera(st);
            break;
        case 0x16: /* S */
        case 0x51: /* ArrowDown */
            st->camPitch += 0.12f;
            clampCamera(st);
            break;
        case 0x04: /* A */
        case 0x50: /* ArrowLeft */
            st->camYaw -= 0.16f;
            break;
        case 0x07: /* D */
        case 0x4f: /* ArrowRight */
            st->camYaw += 0.16f;
            break;
        case 0x2e: /* Equal / Plus */
        case 0x30: /* BracketRight */
            st->camDist -= 0.30f;
            clampCamera(st);
            break;
        case 0x2d: /* Minus */
        case 0x2f: /* BracketLeft */
            st->camDist += 0.30f;
            clampCamera(st);
            break;
        case 0x1e: /* 1 */
        case 0x1f: /* 2 */
        case 0x20: /* 3 */
        case 0x21: /* 4 */
        case 0x22: /* 5 */
            st->sceneIdx = (int)(hid - 0x1e);
            st->sceneChanged = 1;
            break;
        case 0x11: /* N */
            st->sceneIdx = (st->sceneIdx + 1) % kNumScenes;
            st->sceneChanged = 1;
            break;
        case 0x0a: /* G: toggle GPU compute */
            st->computeEnabled = !st->computeEnabled;
            st->computeToggled = 1;
            break;
        case 0x09: /* F: toggle 60 FPS / Max FPS */
            st->uncappedFps = !st->uncappedFps;
            st->fpsToggled = 1;
            break;
        case 0x06: /* C */
            st->paletteIdx = (st->paletteIdx + 1) & 3;
            st->paletteDirty = 1;
            break;
        case 0x15: /* R */
            resetCamera(st);
            st->paused = 0;
            st->simResetRequested = 1;
            break;
        default:
            break;
    }
}

static void
applyNativeInputEvent(InteractiveState *st, const kido_input_event_t *e,
                      float invW, float invH)
{
    float x = (float)e->x_q16 * (1.0f / 65536.0f);
    float y = (float)e->y_q16 * (1.0f / 65536.0f);
    float dx = (float)e->dx_q16 * (1.0f / 65536.0f);
    float dy = (float)e->dy_q16 * (1.0f / 65536.0f);
    float u = fminf(fmaxf(x * invW, 0.0f), 1.0f);
    float v = fminf(fmaxf(y * invH, 0.0f), 1.0f);

    switch (e->type) {
        case KIDO_IN_EV_KEY_DOWN:
            applyHidKeyDown(st, e->code);
            break;
        case KIDO_IN_EV_BTN_DOWN:
            st->ptrNormX = u * 2.0f - 1.0f;
            st->ptrNormY = 1.0f - v * 2.0f;
            st->ptrActive = 1;
            st->burstPulse = 3.2f;
            st->dropPending = 1;
            st->dropU = u;
            st->dropV = v;
            if (e->code == 0) {
                st->dragging = 1;
            }
            break;
        case KIDO_IN_EV_BTN_UP:
            if (e->code == 0) {
                st->dragging = 0;
            }
            break;
        case KIDO_IN_EV_PTR_MOVE:
            st->ptrNormX = u * 2.0f - 1.0f;
            st->ptrNormY = 1.0f - v * 2.0f;
            st->ptrActive = 1;
            if (st->dragging && isfinite(dx) && isfinite(dy)) {
                float scale = 0.0055f;
                float dYaw = dx * scale;
                float dPitch = dy * scale;
                st->camYaw += dYaw;
                st->camPitch += dPitch;
                st->velYaw = dYaw * 10.0f;
                st->velPitch = dPitch * 10.0f;
                clampCamera(st);
                st->dropPending = 1;
                st->dropU = u;
                st->dropV = v;
            }
            break;
        case KIDO_IN_EV_SCROLL:
            if (isfinite(dy)) {
                st->camDist += dy * 0.004f;
                clampCamera(st);
            }
            break;
        case KIDO_IN_EV_FOCUS:
            if (e->code == 0) {
                st->dragging = 0;
                st->ptrActive = 0;
            }
            break;
        default:
            break;
    }
}

static void
drainNativeMetalInput(id<MTLDevice> dev, BOOL hasNativeInput,
                      void *shmRingPtr, InteractiveState *st,
                      float surfW, float surfH)
{
    float invW = (surfW > 1.0f) ? (1.0f / surfW) : (1.0f / 512.0f);
    float invH = (surfH > 1.0f) ? (1.0f / surfH) : (1.0f / 512.0f);

    if (hasNativeInput) {
        kido_input_event_t evs[64];
        kido_input_poll_resp_t resp;
        for (int pass = 0; pass < 4; pass++) {
            memset(&resp, 0, sizeof(resp));
            if (![(id)dev kidoPollInputEvents:evs maxCount:64 outResp:&resp]) {
                break;
            }
            for (uint32_t i = 0; i < resp.count; i++) {
                applyNativeInputEvent(st, &evs[i], invW, invH);
            }
            if (resp.pending == 0) break;
        }
        return;
    }

    if (shmRingPtr) {
        volatile uint32_t *hdr = (volatile uint32_t *)shmRingPtr;
        if (hdr[0] != 0x504E494Bu) return;
        uint32_t cap = hdr[1];
        if (cap == 0 || (cap & (cap - 1u)) != 0) return;
        uint32_t mask = cap - 1u;
        uint32_t w = __atomic_load_n((uint32_t *)&hdr[2], __ATOMIC_ACQUIRE);
        uint32_t r = hdr[3];
        const uint8_t *slots = (const uint8_t *)shmRingPtr + 64u;
        uint32_t drained = 0;
        while (r != w && drained < cap) {
            kido_input_event_t ev;
            memcpy(&ev, slots + (size_t)(r & mask) * sizeof(kido_input_event_t), sizeof(ev));
            applyNativeInputEvent(st, &ev, invW, invH);
            r++;
            drained++;
        }
        if (drained > 0) {
            __atomic_store_n((uint32_t *)&hdr[3], r, __ATOMIC_RELEASE);
        }
    }
}

static void
processInputByte(InteractiveState *st, unsigned char ch)
{
    if (st->escState == 1) {
        if (ch == '[') {
            st->escState = 2;
            return;
        }
        st->escState = 0;
    } else if (st->escState == 2) {
        st->escState = 0;
        if (ch == 'A') { st->camPitch -= 0.12f; clampCamera(st); }
        else if (ch == 'B') { st->camPitch += 0.12f; clampCamera(st); }
        else if (ch == 'C') { st->camYaw += 0.16f; }
        else if (ch == 'D') { st->camYaw -= 0.16f; }
        return;
    }

    switch (ch) {
        case 0x1b: st->escState = 1; break;
        case 0x03: case 'q': case 'Q': st->quitRequested = 1; break;
        case ' ': applyHidKeyDown(st, 0x2c); break;
        case 'w': case 'W': applyHidKeyDown(st, 0x1a); break;
        case 's': case 'S': applyHidKeyDown(st, 0x16); break;
        case 'a': case 'A': applyHidKeyDown(st, 0x04); break;
        case 'd': case 'D': applyHidKeyDown(st, 0x07); break;
        case '+': case '=': case ']': applyHidKeyDown(st, 0x2e); break;
        case '-': case '_': case '[': applyHidKeyDown(st, 0x2d); break;
        case '1': applyHidKeyDown(st, 0x1e); break;
        case '2': applyHidKeyDown(st, 0x1f); break;
        case '3': applyHidKeyDown(st, 0x20); break;
        case '4': applyHidKeyDown(st, 0x21); break;
        case '5': applyHidKeyDown(st, 0x22); break;
        case 'n': case 'N': applyHidKeyDown(st, 0x11); break;
        case 'g': case 'G': applyHidKeyDown(st, 0x0a); break;
        case 'f': case 'F': applyHidKeyDown(st, 0x09); break;
        case 'c': case 'C': applyHidKeyDown(st, 0x06); break;
        case 'r': case 'R': applyHidKeyDown(st, 0x15); break;
        default: break;
    }
}

static void
drainStdinInput(InteractiveState *st, int timeoutMs)
{
    struct pollfd pfd;
    pfd.fd = STDIN_FILENO;
    pfd.events = POLLIN;
    pfd.revents = 0;
    int pr = poll(&pfd, 1, timeoutMs);
    if (pr <= 0 || !(pfd.revents & POLLIN)) {
        return;
    }
    unsigned char buf[128];
    for (;;) {
        ssize_t n = read(STDIN_FILENO, buf, sizeof(buf));
        if (n <= 0) break;
        for (ssize_t i = 0; i < n; i++) {
            processInputByte(st, buf[i]);
        }
        pfd.revents = 0;
        if (poll(&pfd, 1, 0) <= 0 || !(pfd.revents & POLLIN)) {
            break;
        }
    }
}

static void
drawMesh(id<MTLRenderCommandEncoder> enc, const MeshGPU *m,
         const float vp[16], const float model[16],
         const float lightDir[4], const float eyePos[4])
{
    Uniforms3D u;
    mat4Mul(u.mvp, vp, model);
    memcpy(u.model, model, sizeof(u.model));
    memcpy(u.lightDir, lightDir, sizeof(u.lightDir));
    memcpy(u.eyePos, eyePos, sizeof(u.eyePos));
    [enc setVertexBuffer:m->vb offset:0 atIndex:0];
    [enc setVertexBytes:&u length:sizeof(u) atIndex:1];
    [enc setFragmentBytes:&u length:sizeof(u) atIndex:1];
    [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                    indexCount:m->idxCount
                     indexType:MTLIndexTypeUInt16
                   indexBuffer:m->ib
             indexBufferOffset:0];
}

static int
cmpDouble(const void *a, const void *b)
{
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static void
printUsage(const char *argv0)
{
    printf("usage: %s [--frames N] [--fps N] [--scene 1..5] [--compute 0|1] [--palette 0..3] [--size WxH] [--vsync 0|1] [--metallib PATH]\n",
           argv0);
    printf("  --frames N   Render N frames and exit with stats (default: 0 = interactive continuous)\n");
    printf("  --fps N      Frame rate cap in continuous mode (default: 60 when --frames 0, 0 = uncapped)\n");
    printf("  --scene N    1=Torus+Cube, 2=Particle Galaxy, 3=Ripple Mesh, 4=Gyroscope, 5=Trefoil Knot\n");
    printf("  --compute B  Enable (1) or disable (0) GPU compute simulation (default: 1)\n");
    printf("  --palette N  Initial color palette: 0=Iridescent, 1=Ember, 2=Ocean, 3=Cyber\n");
    printf("  --size WxH   Override CAMetalLayer drawable size (default: adopt host/canvas HiDPI size)\n");
    printf("  --vsync 0|1  Enable or disable displaySyncEnabled (default: 1)\n");
    printf("  --metallib   Load external .metallib instead of embedded demo3d.metallib\n");
}

int
main(int argc, char **argv)
{
    NSAutoreleasePool *rootPool = [[NSAutoreleasePool alloc] init];
    int frames = 0; /* 0 = continuous interactive animation */
    int targetFps = -1; /* -1 = auto (60 for live, 0 for finite benchmark) */
    int vsync = 1;
    int expectHeadless = 0;
    int reqW = 0, reqH = 0;
    int initScene = 0;
    int initCompute = 1;
    int initPalette = 0;
    const char *metallibPath = NULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--frames") == 0 && i + 1 < argc) {
            frames = atoi(argv[++i]);
            if (frames < 0) frames = 0;
        } else if (strcmp(argv[i], "--fps") == 0 && i + 1 < argc) {
            targetFps = atoi(argv[++i]);
            if (targetFps < 0) targetFps = 0;
            if (targetFps > 240) targetFps = 240;
        } else if (strcmp(argv[i], "--scene") == 0 && i + 1 < argc) {
            int s = atoi(argv[++i]);
            if (s >= 1 && s <= kNumScenes) initScene = s - 1;
        } else if (strcmp(argv[i], "--compute") == 0 && i + 1 < argc) {
            initCompute = atoi(argv[++i]) != 0 ? 1 : 0;
        } else if (strcmp(argv[i], "--palette") == 0 && i + 1 < argc) {
            initPalette = atoi(argv[++i]) & 3;
        } else if (strcmp(argv[i], "--vsync") == 0 && i + 1 < argc) {
            vsync = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--expect-headless") == 0) {
            expectHeadless = 1;
        } else if (strcmp(argv[i], "--size") == 0 && i + 1 < argc) {
            if (sscanf(argv[++i], "%dx%d", &reqW, &reqH) != 2 || reqW <= 0 || reqH <= 0) {
                fprintf(stderr, "kido-metal-3d: invalid --size argument\n");
                [rootPool drain];
                return 2;
            }
        } else if (strcmp(argv[i], "--metallib") == 0 && i + 1 < argc) {
            metallibPath = argv[++i];
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            printUsage(argv[0]);
            [rootPool drain];
            return 0;
        } else {
            fprintf(stderr, "kido-metal-3d: unknown option '%s'\n", argv[i]);
            printUsage(argv[0]);
            [rootPool drain];
            return 2;
        }
    }

    if (targetFps < 0) {
        targetFps = (frames == 0) ? 60 : 0;
    }

    signal(SIGINT, handleStopSignal);
    signal(SIGTERM, handleStopSignal);

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) {
        fprintf(stderr, "FAIL: MTLCreateSystemDefaultDevice() returned nil\n");
        [rootPool drain];
        return 1;
    }
    printf("kido-metal-3d: device=%s (headless=%s)\n",
           [[dev name] UTF8String],
           [dev isHeadless] ? "YES" : "NO");
    fflush(stdout);

    CAMetalLayer *layer = [CAMetalLayer layer];
    layer.device = dev;
    layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
    layer.framebufferOnly = YES;
    layer.maximumDrawableCount = 3;
    layer.displaySyncEnabled = (vsync != 0);
    if (reqW > 0 && reqH > 0) {
        CGSize sz = { (CGFloat)reqW, (CGFloat)reqH };
        layer.drawableSize = sz;
    }

    if (expectHeadless) {
        id<CAMetalDrawable> d = [layer nextDrawable];
        if (d != nil) {
            fprintf(stderr, "FAIL: expected nil drawable in headless mode\n");
            [dev release];
            [rootPool drain];
            return 1;
        }
        if (![dev isHeadless]) {
            fprintf(stderr, "FAIL: expected device.isHeadless == YES\n");
            [dev release];
            [rootPool drain];
            return 1;
        }
        printf("PASS: headless CAMetalLayer cleanly returned nil\n");
        [dev release];
        [rootPool drain];
        return 0;
    }

    if ([dev isHeadless]) {
        fprintf(stderr, "FAIL: device reports isHeadless == YES (display surface unavailable)\n");
        [dev release];
        [rootPool drain];
        return 1;
    }

    /* Load real Apple .metallib (embedded bytes or external file) via newLibraryWithData:. */
    NSData *extData = nil;
    const void *libBytes = kDemo3DMetallibBytes;
    size_t libLen = kDemo3DMetallibLen;
    if (metallibPath) {
        NSString *p = [NSString stringWithUTF8String:metallibPath];
        extData = [NSData dataWithContentsOfFile:p];
        if (!extData || [extData length] < 4) {
            fprintf(stderr, "FAIL: could not read metallib '%s'\n", metallibPath);
            [dev release];
            [rootPool drain];
            return 1;
        }
        libBytes = [extData bytes];
        libLen = [extData length];
    }

    dispatch_data_t dd = dispatch_data_create(
        libBytes, libLen, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithData:dd error:&err];
    dispatch_release(dd);
    if (!lib) {
        fprintf(stderr, "FAIL: newLibraryWithData failed: %s\n",
                err ? [[err localizedDescription] UTF8String] : "unknown");
        [dev release];
        [rootPool drain];
        return 1;
    }
    printf("kido-metal-3d: loaded demo3d.metallib (%zu bytes)\n", libLen);
    fflush(stdout);

    id<MTLFunction> bgVS = [lib newFunctionWithName:@"bg_vs"];
    id<MTLFunction> bgFS = [lib newFunctionWithName:@"bg_fs"];
    id<MTLFunction> meshVS = [lib newFunctionWithName:@"mesh_vs"];
    id<MTLFunction> meshFS = [lib newFunctionWithName:@"mesh_fs"];
    id<MTLFunction> pInitFn = [lib newFunctionWithName:@"particles_init"];
    id<MTLFunction> pStepFn = [lib newFunctionWithName:@"particles_step"];
    id<MTLFunction> pVS = [lib newFunctionWithName:@"particles_vs"];
    id<MTLFunction> pFS = [lib newFunctionWithName:@"particles_fs"];
    id<MTLFunction> rInitFn = [lib newFunctionWithName:@"ripple_init"];
    id<MTLFunction> rStepFn = [lib newFunctionWithName:@"ripple_step"];
    id<MTLFunction> rNormFn = [lib newFunctionWithName:@"ripple_normals"];
    if (!bgVS || !bgFS || !meshVS || !meshFS) {
        fprintf(stderr, "FAIL: missing required shader function in demo3d.metallib\n");
        [bgVS release]; [bgFS release]; [meshVS release]; [meshFS release];
        [pInitFn release]; [pStepFn release]; [pVS release]; [pFS release];
        [rInitFn release]; [rStepFn release]; [rNormFn release];
        [lib release]; [dev release]; [rootPool drain];
        return 1;
    }

    MTLRenderPipelineDescriptor *bgDesc = [[MTLRenderPipelineDescriptor alloc] init];
    bgDesc.vertexFunction = bgVS;
    bgDesc.fragmentFunction = bgFS;
    bgDesc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    bgDesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    id<MTLRenderPipelineState> bgPSO = [dev newRenderPipelineStateWithDescriptor:bgDesc error:&err];
    if (!bgPSO) {
        fprintf(stderr, "FAIL: bgPSO error: %s\n",
                err ? [[err localizedDescription] UTF8String] : "unknown");
        [bgDesc release]; [bgVS release]; [bgFS release];
        [meshVS release]; [meshFS release]; [lib release]; [dev release];
        [rootPool drain];
        return 1;
    }

    MTLVertexDescriptor *vd = [MTLVertexDescriptor vertexDescriptor];
    vd.attributes[0].format = MTLVertexFormatFloat3;
    vd.attributes[0].offset = offsetof(Vertex3D, pos);
    vd.attributes[0].bufferIndex = 0;
    vd.attributes[1].format = MTLVertexFormatFloat3;
    vd.attributes[1].offset = offsetof(Vertex3D, normal);
    vd.attributes[1].bufferIndex = 0;
    vd.attributes[2].format = MTLVertexFormatFloat3;
    vd.attributes[2].offset = offsetof(Vertex3D, color);
    vd.attributes[2].bufferIndex = 0;
    vd.layouts[0].stride = sizeof(Vertex3D);
    vd.layouts[0].stepFunction = MTLVertexStepFunctionPerVertex;

    MTLRenderPipelineDescriptor *meshDesc = [[MTLRenderPipelineDescriptor alloc] init];
    meshDesc.vertexFunction = meshVS;
    meshDesc.fragmentFunction = meshFS;
    meshDesc.vertexDescriptor = vd;
    meshDesc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    meshDesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    id<MTLRenderPipelineState> meshPSO = [dev newRenderPipelineStateWithDescriptor:meshDesc error:&err];
    if (!meshPSO) {
        fprintf(stderr, "FAIL: meshPSO error: %s\n",
                err ? [[err localizedDescription] UTF8String] : "unknown");
        [meshDesc release]; [bgPSO release]; [bgDesc release];
        [bgVS release]; [bgFS release]; [meshVS release]; [meshFS release];
        [lib release]; [dev release]; [rootPool drain];
        return 1;
    }

    MTLDepthStencilDescriptor *bgDsDesc = [[MTLDepthStencilDescriptor alloc] init];
    bgDsDesc.depthCompareFunction = MTLCompareFunctionAlways;
    bgDsDesc.depthWriteEnabled = NO;
    id<MTLDepthStencilState> bgDSS = [dev newDepthStencilStateWithDescriptor:bgDsDesc];
    [bgDsDesc release];

    MTLDepthStencilDescriptor *meshDsDesc = [[MTLDepthStencilDescriptor alloc] init];
    meshDsDesc.depthCompareFunction = MTLCompareFunctionLess;
    meshDsDesc.depthWriteEnabled = YES;
    id<MTLDepthStencilState> meshDSS = [dev newDepthStencilStateWithDescriptor:meshDsDesc];
    [meshDsDesc release];

    MTLDepthStencilDescriptor *partDsDesc = [[MTLDepthStencilDescriptor alloc] init];
    partDsDesc.depthCompareFunction = MTLCompareFunctionLess;
    partDsDesc.depthWriteEnabled = NO;
    id<MTLDepthStencilState> partDSS = [dev newDepthStencilStateWithDescriptor:partDsDesc];
    [partDsDesc release];

    /* GPU-resident compute pipelines + additive particle render pipeline. */
    id<MTLComputePipelineState> pInitPSO = nil;
    id<MTLComputePipelineState> pStepPSO = nil;
    id<MTLRenderPipelineState> partPSO = nil;
    id<MTLComputePipelineState> rInitPSO = nil;
    id<MTLComputePipelineState> rStepPSO = nil;
    id<MTLComputePipelineState> rNormPSO = nil;
    id<MTLBuffer> particleBuf = nil;
    id<MTLBuffer> rippleH[3] = { nil, nil, nil };
    id<MTLBuffer> rippleVB = nil;
    id<MTLBuffer> rippleIB = nil;
    uint32_t rippleIdxCount = (uint32_t)((kRippleGridW - 1) * (kRippleGridH - 1) * 6);
    int computeReady = 0;
    int rippleReady = 0;

    if (pInitFn && pStepFn && pVS && pFS) {
        pInitPSO = [dev newComputePipelineStateWithFunction:pInitFn error:&err];
        pStepPSO = [dev newComputePipelineStateWithFunction:pStepFn error:&err];
        MTLRenderPipelineDescriptor *pDesc = [[MTLRenderPipelineDescriptor alloc] init];
        pDesc.vertexFunction = pVS;
        pDesc.fragmentFunction = pFS;
        pDesc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        pDesc.colorAttachments[0].blendingEnabled = YES;
        pDesc.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
        pDesc.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
        pDesc.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
        pDesc.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOne;
        pDesc.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
        pDesc.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        pDesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        partPSO = [dev newRenderPipelineStateWithDescriptor:pDesc error:&err];
        [pDesc release];
        if (pInitPSO && pStepPSO && partPSO) {
            particleBuf = [dev newBufferWithLength:(NSUInteger)kParticleCount * 32u
                                           options:MTLResourceStorageModePrivate];
            computeReady = (particleBuf != nil);
        }
    }

    if (rInitFn && rStepFn && rNormFn) {
        rInitPSO = [dev newComputePipelineStateWithFunction:rInitFn error:&err];
        rStepPSO = [dev newComputePipelineStateWithFunction:rStepFn error:&err];
        rNormPSO = [dev newComputePipelineStateWithFunction:rNormFn error:&err];
        if (rInitPSO && rStepPSO && rNormPSO) {
            NSUInteger gridBytes = (NSUInteger)kRippleGridW * (NSUInteger)kRippleGridH * sizeof(float);
            for (int i = 0; i < 3; i++) {
                rippleH[i] = [dev newBufferWithLength:gridBytes
                                              options:MTLResourceStorageModePrivate];
            }
            rippleVB = [dev newBufferWithLength:(NSUInteger)kRippleGridW * (NSUInteger)kRippleGridH * sizeof(Vertex3D)
                                        options:MTLResourceStorageModePrivate];
            uint16_t *ridx = (uint16_t *)calloc(rippleIdxCount, sizeof(uint16_t));
            uint32_t p = 0;
            for (uint32_t y = 0; y < kRippleGridH - 1; y++) {
                for (uint32_t x = 0; x < kRippleGridW - 1; x++) {
                    uint16_t a = (uint16_t)(y * kRippleGridW + x);
                    uint16_t b = (uint16_t)(a + 1u);
                    uint16_t c = (uint16_t)(a + kRippleGridW);
                    uint16_t d = (uint16_t)(c + 1u);
                    ridx[p++] = a; ridx[p++] = c; ridx[p++] = b;
                    ridx[p++] = b; ridx[p++] = c; ridx[p++] = d;
                }
            }
            rippleIB = [dev newBufferWithBytes:ridx
                                        length:rippleIdxCount * sizeof(uint16_t)
                                       options:MTLResourceStorageModeShared];
            free(ridx);
            rippleReady = (rippleH[0] && rippleH[1] && rippleH[2] && rippleVB && rippleIB);
        }
    }

    /* Build all 3 interactive scenes upfront into shared Metal buffers. */
    MeshGPU torusMesh = {0}, cubeMesh = {0}, octaMesh = {0};
    MeshGPU ringOuter = {0}, ringMid = {0}, ringInner = {0}, knotMesh = {0};
    buildTorusMeshGPU(dev, 1.15f, 0.36f, 56, 32, initPalette, 0.0f, &torusMesh);
    buildCubeMeshGPU(dev, 0.46f, initPalette, &cubeMesh);
    buildOctahedronMeshGPU(dev, 0.44f, initPalette, &octaMesh);
    buildTorusMeshGPU(dev, 1.48f, 0.10f, 64, 18, initPalette, 0.0f, &ringOuter);
    buildTorusMeshGPU(dev, 1.12f, 0.10f, 56, 18, initPalette, 2.1f, &ringMid);
    buildTorusMeshGPU(dev, 0.76f, 0.09f, 48, 16, initPalette, 4.2f, &ringInner);
    buildTrefoilMeshGPU(dev, 128, 20, 0.24f, initPalette, &knotMesh);

    id<MTLCommandQueue> queue = [dev newCommandQueue];
    id<MTLTexture> depthTex = nil;
    NSUInteger depthW = 0, depthH = 0;

    __block int presentedCallbacks = 0;
    __block double lastPresentedTime = 0.0;
    double *frameMs = (frames > 0) ? (double *)calloc((size_t)frames, sizeof(double)) : NULL;
    double *encodeMs = (frames > 0) ? (double *)calloc((size_t)frames, sizeof(double)) : NULL;

    InteractiveState ist;
    memset(&ist, 0, sizeof(ist));
    resetCamera(&ist);
    ist.sceneIdx = initScene;
    ist.computeEnabled = initCompute;
    ist.uncappedFps = (targetFps == 0) ? 1 : 0;
    ist.paletteIdx = initPalette;
    ist.simResetRequested = 1;

    BOOL hasNativeInput =
        [(id)dev respondsToSelector:@selector(kidoSupportsInput)] &&
        [(id)dev respondsToSelector:@selector(kidoPollInputEvents:maxCount:outResp:)] &&
        [(id)dev kidoSupportsInput];
    id<MTLBuffer> shmInputBuf = nil;
    void *shmRingPtr = NULL;
    if (!hasNativeInput) {
        shmInputBuf = [dev newBufferWithLength:16384u
                                       options:(MTLResourceOptions)(MTLResourceStorageModeShared | (1ULL << 31))];
        if (shmInputBuf) {
            void *p = [shmInputBuf contents];
            if (p && *(const uint32_t *)p == 0x504E494Bu) {
                shmRingPtr = p;
            } else {
                [shmInputBuf release];
                shmInputBuf = nil;
            }
        }
    }

    int interactiveMode = (frames == 0 && isatty(STDIN_FILENO));
    if (interactiveMode) {
        if (tcgetattr(STDIN_FILENO, &gOrigTermios) == 0) {
            struct termios raw = gOrigTermios;
            raw.c_lflag &= (tcflag_t)~(ICANON | ECHO);
            raw.c_cc[VMIN] = 0;
            raw.c_cc[VTIME] = 0;
            if (tcsetattr(STDIN_FILENO, TCSANOW, &raw) == 0) {
                gTermiosActive = 1;
            }
        }
    }

    BOOL hasClosedSelector = [layer respondsToSelector:@selector(kidoWindowClosed)];
    if (frames > 0) {
        printf("kido-metal-3d: rendering %d frames (scene=%s, compute=%s, vsync=%d)...\n",
               frames, kSceneNames[ist.sceneIdx], ist.computeEnabled ? "ON" : "OFF", vsync);
    } else {
        printf("kido-metal-3d: live interactive mode (scene=%s, compute=%s, input=%s, %s)\n",
               kSceneNames[ist.sceneIdx],
               ist.computeEnabled ? "ON" : "OFF",
               hasNativeInput ? "KMTL_FEAT_INPUT" : (shmRingPtr ? "KMTL_SHM_INPUT" : "tty"),
               ist.uncappedFps ? "uncapped" : "60 fps cap");
        printf("  controls: drag/WASD/arrows=orbit  scroll/+-=zoom  1-5/n=scene  g=compute  c=palette  f=fps  space=pause  r=reset  q=quit\n");
    }
    fflush(stdout);

    double tRunStart = CACurrentMediaTime();
    double tPrev = tRunStart;
    double tWindowStart = tRunStart;
    double animTime = 0.0;
    double nextAutoDropTime = 0.4;
    int rippleRing = 0;
    uint32_t rippleStepIdx = 0;
    int windowFrames = 0;
    id<MTLCommandBuffer> lastCB = nil;
    int rendered = 0;
    int rc = 0;
    double targetFrameSec = (targetFps > 0) ? (1.0 / (double)targetFps) : 0.0;

    for (int f = 0; frames == 0 || f < frames; f++) {
        if (gStopRequested || ist.quitRequested) {
            break;
        }
        if (hasClosedSelector && [layer kidoWindowClosed]) {
            break;
        }

        drainNativeMetalInput(dev, hasNativeInput, shmRingPtr, &ist,
                              (float)(depthW > 0 ? depthW : 512),
                              (float)(depthH > 0 ? depthH : 512));
        if (interactiveMode) {
            drainStdinInput(&ist, 0);
        }
        if (gStopRequested || ist.quitRequested) break;

        if (ist.paletteDirty) {
            ist.paletteDirty = 0;
            recolorMesh(&torusMesh, ist.paletteIdx);
            recolorMesh(&cubeMesh, ist.paletteIdx);
            recolorMesh(&octaMesh, ist.paletteIdx);
            recolorMesh(&ringOuter, ist.paletteIdx);
            recolorMesh(&ringMid, ist.paletteIdx);
            recolorMesh(&ringInner, ist.paletteIdx);
            recolorMesh(&knotMesh, ist.paletteIdx);
            printf("  palette -> %s\n", kPaletteNames[ist.paletteIdx]);
            fflush(stdout);
        }
        if (ist.sceneChanged) {
            ist.sceneChanged = 0;
            printf("  scene -> %s (compute=%s)\n",
                   kSceneNames[ist.sceneIdx], ist.computeEnabled ? "ON" : "OFF");
            fflush(stdout);
        }
        if (ist.computeToggled) {
            ist.computeToggled = 0;
            printf("  GPU compute -> %s\n", ist.computeEnabled ? "ON" : "OFF");
            fflush(stdout);
        }
        if (ist.fpsToggled) {
            ist.fpsToggled = 0;
            targetFrameSec = ist.uncappedFps ? 0.0 : (1.0 / 60.0);
            printf("  FPS cap -> %s\n", ist.uncappedFps ? "Max (uncapped)" : "60 FPS");
            fflush(stdout);
        }

        NSAutoreleasePool *framePool = [[NSAutoreleasePool alloc] init];
        double tFrameStart = CACurrentMediaTime();
        double dtFrame = tFrameStart - tPrev;
        if (dtFrame < 0.0 || dtFrame > 0.25) dtFrame = 0.01667;

        /* Apply rotational inertia damping and wall-clock animation step */
        if (fabsf(ist.velYaw) > 0.001f || fabsf(ist.velPitch) > 0.001f) {
            ist.camYaw += ist.velYaw * (float)dtFrame;
            ist.camPitch += ist.velPitch * (float)dtFrame;
            float damp = expf(-6.5f * (float)dtFrame);
            ist.velYaw *= damp;
            ist.velPitch *= damp;
            clampCamera(&ist);
        }
        if (!ist.paused) {
            if (frames > 0) {
                animTime = (double)f * 0.045;
            } else {
                animTime += dtFrame * 1.15;
            }
        }

        id<CAMetalDrawable> drawable = [layer nextDrawable];
        if (!drawable || !drawable.texture) {
            if (gStopRequested || ist.quitRequested ||
                (hasClosedSelector && [layer kidoWindowClosed])) {
                [framePool drain];
                break;
            }
            fprintf(stderr, "FAIL: nextDrawable returned nil at frame %d\n", f);
            rc = 1;
            [framePool drain];
            break;
        }

        NSUInteger w = drawable.texture.width;
        NSUInteger h = drawable.texture.height;
        if (!depthTex || depthW != w || depthH != h) {
            [depthTex release];
            MTLTextureDescriptor *ddesc = [MTLTextureDescriptor
                texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                             width:w
                                            height:h
                                         mipmapped:NO];
            ddesc.storageMode = MTLStorageModePrivate;
            ddesc.usage = MTLTextureUsageRenderTarget;
            depthTex = [dev newTextureWithDescriptor:ddesc];
            depthW = w;
            depthH = h;
            if (rendered > 0 && frames == 0) {
                printf("  resized -> %lux%lu @ %.2fx\n",
                       (unsigned long)w, (unsigned long)h, layer.contentsScale);
                fflush(stdout);
            }
        }

        float aspect = (float)w / (float)(h > 0 ? h : 1);
        float angle = 0.72f + (float)animTime;

        float proj[16], camT[16], camRx[16], camRy[16], camRot[16], view[16], vp[16];
        mat4Perspective(proj, 0.82f, aspect, 0.1f, 50.0f);
        mat4Translate(camT, 0.0f, 0.0f, -ist.camDist);
        mat4RotateX(camRx, ist.camPitch);
        mat4RotateY(camRy, ist.camYaw);
        mat4Mul(camRot, camRx, camRy);
        mat4Mul(view, camT, camRot);
        mat4Mul(vp, proj, view);

        float eyePos[4] = {
            -sinf(ist.camYaw) * cosf(ist.camPitch) * ist.camDist,
             sinf(ist.camPitch) * ist.camDist,
             cosf(ist.camYaw) * cosf(ist.camPitch) * ist.camDist,
            1.0f,
        };
        float lightDir[4] = { 0.55f, 0.75f, 0.65f, 0.0f };

        MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.colorAttachments[0].texture = drawable.texture;
        rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        rpd.colorAttachments[0].clearColor = MTLClearColorMake(0.03, 0.04, 0.09, 1.0);
        rpd.depthAttachment.texture = depthTex;
        rpd.depthAttachment.loadAction = MTLLoadActionClear;
        rpd.depthAttachment.storeAction = MTLStoreActionDontCare;
        rpd.depthAttachment.clearDepth = 1.0;

        id<MTLCommandBuffer> cb = [queue commandBuffer];

        /* 0. GPU-resident Metal Compute Passes (zero CPU readback, private storage). */
        float dtSim = (float)dtFrame;
        if (dtSim < 0.001f) dtSim = 0.001f;
        if (dtSim > 0.033f) dtSim = 0.033f;

        if (ist.simResetRequested) {
            ist.simResetRequested = 0;
            rippleRing = 0;
            rippleStepIdx = 0;
            if (computeReady || rippleReady) {
                id<MTLComputeCommandEncoder> cInit = [cb computeCommandEncoder];
                if (computeReady) {
                    ParticleSimParams psp;
                    memset(&psp, 0, sizeof(psp));
                    psp.params[3] = (float)kParticleCount;
                    [cInit setComputePipelineState:pInitPSO];
                    [cInit setBuffer:particleBuf offset:0 atIndex:0];
                    [cInit setBytes:&psp length:sizeof(psp) atIndex:1];
                    [cInit dispatchThreadgroups:MTLSizeMake((kParticleCount + 63u) / 64u, 1, 1)
                          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
                if (rippleReady) {
                    RippleParams rp;
                    memset(&rp, 0, sizeof(rp));
                    rp.dims[0] = kRippleGridW;
                    rp.dims[1] = kRippleGridH;
                    rp.dims[2] = (uint32_t)ist.paletteIdx;
                    rp.params[3] = 3.2f;
                    [cInit setComputePipelineState:rInitPSO];
                    [cInit setBuffer:rippleH[0] offset:0 atIndex:0];
                    [cInit setBuffer:rippleH[1] offset:0 atIndex:1];
                    [cInit setBytes:&rp length:sizeof(rp) atIndex:2];
                    [cInit dispatchThreadgroups:MTLSizeMake((kRippleGridW + 7u) / 8u, (kRippleGridH + 7u) / 8u, 1)
                          threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                }
                [cInit endEncoding];
            }
        }

        int wantParticles = computeReady && (ist.computeEnabled || ist.sceneIdx == 1) && (ist.sceneIdx != 2);
        int wantRipple = rippleReady && (ist.sceneIdx == 2);

        if ((wantParticles || wantRipple) && (!ist.paused || wantRipple)) {
            id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoder];
            if (wantParticles && !ist.paused) {
                /* Camera-plane 3D attractor derived from pointer coords + click burst pulse. */
                float camR[3] = { cosf(ist.camYaw), 0.0f, sinf(ist.camYaw) };
                float camU[3] = {
                    -sinf(ist.camYaw) * sinf(ist.camPitch),
                     cosf(ist.camPitch),
                     cosf(ist.camYaw) * sinf(ist.camPitch),
                };
                ParticleSimParams psp;
                psp.attractor[0] = (camR[0] * ist.ptrNormX + camU[0] * ist.ptrNormY) * 1.9f;
                psp.attractor[1] = (camR[1] * ist.ptrNormX + camU[1] * ist.ptrNormY) * 1.9f;
                psp.attractor[2] = (camR[2] * ist.ptrNormX + camU[2] * ist.ptrNormY) * 1.9f;
                psp.attractor[3] = ist.burstPulse + (ist.ptrActive ? 0.65f : 0.0f);
                psp.params[0] = dtSim;
                psp.params[1] = (float)animTime;
                psp.params[2] = (ist.sceneIdx == 1) ? 1.0f : 0.0f;
                psp.params[3] = (float)kParticleCount;
                ist.burstPulse *= expf(-6.0f * dtSim);
                if (ist.burstPulse < 0.01f) ist.burstPulse = 0.0f;

                [cenc setComputePipelineState:pStepPSO];
                [cenc setBuffer:particleBuf offset:0 atIndex:0];
                [cenc setBytes:&psp length:sizeof(psp) atIndex:1];
                [cenc dispatchThreadgroups:MTLSizeMake((kParticleCount + 63u) / 64u, 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            if (wantRipple) {
                /* 2-dispatch ping-pong: ripple_step(hPrev, hCur -> hNext) then ripple_normals(hNext -> rippleVB). */
                int idxPrev = rippleRing % 3;
                int idxCur = (rippleRing + 1) % 3;
                int idxNext = (rippleRing + 2) % 3;

                RippleParams rp;
                rp.dims[0] = kRippleGridW;
                rp.dims[1] = kRippleGridH;
                rp.dims[2] = (uint32_t)ist.paletteIdx;
                rp.dims[3] = rippleStepIdx;
                rp.drop[0] = 0.5f;
                rp.drop[1] = 0.5f;
                rp.drop[2] = 0.0f;
                rp.drop[3] = 0.065f;
                rp.params[0] = 0.991f; /* damping */
                rp.params[1] = 0.22f;  /* CFL-stable c^2 * dt^2 */
                rp.params[2] = (float)animTime;
                rp.params[3] = 3.2f;   /* world span */

                if (ist.dropPending) {
                    ist.dropPending = 0;
                    rp.drop[0] = ist.dropU;
                    rp.drop[1] = ist.dropV;
                    rp.drop[2] = 0.28f;
                } else if (!ist.paused && animTime >= nextAutoDropTime) {
                    nextAutoDropTime = animTime + 0.55;
                    rp.drop[0] = 0.25f + 0.50f * (0.5f + 0.5f * sinf((float)animTime * 1.7f));
                    rp.drop[1] = 0.25f + 0.50f * (0.5f + 0.5f * cosf((float)animTime * 1.3f));
                    rp.drop[2] = 0.22f;
                }

                if (!ist.paused && ist.computeEnabled) {
                    [cenc setComputePipelineState:rStepPSO];
                    [cenc setBuffer:rippleH[idxPrev] offset:0 atIndex:0];
                    [cenc setBuffer:rippleH[idxCur] offset:0 atIndex:1];
                    [cenc setBuffer:rippleH[idxNext] offset:0 atIndex:2];
                    [cenc setBytes:&rp length:sizeof(rp) atIndex:3];
                    [cenc dispatchThreadgroups:MTLSizeMake((kRippleGridW + 7u) / 8u, (kRippleGridH + 7u) / 8u, 1)
                          threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    rippleRing = (rippleRing + 1) % 3;
                    rippleStepIdx++;
                    idxCur = idxNext;
                }

                [cenc setComputePipelineState:rNormPSO];
                [cenc setBuffer:rippleH[idxCur] offset:0 atIndex:0];
                [cenc setBuffer:rippleVB offset:0 atIndex:1];
                [cenc setBytes:&rp length:sizeof(rp) atIndex:2];
                [cenc dispatchThreadgroups:MTLSizeMake((kRippleGridW + 7u) / 8u, (kRippleGridH + 7u) / 8u, 1)
                      threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            }
            [cenc endEncoding];
        }

        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rpd];
        MTLViewport viewport = { 0.0, 0.0, (double)w, (double)h, 0.0, 1.0 };
        [enc setViewport:viewport];

        /* 1. Studio radial gradient background. */
        [enc setRenderPipelineState:bgPSO];
        [enc setDepthStencilState:bgDSS];
        [enc setCullMode:MTLCullModeNone];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

        /* 2. Active interactive 3D scene. */
        [enc setRenderPipelineState:meshPSO];
        [enc setDepthStencilState:meshDSS];
        [enc setFrontFacingWinding:MTLWindingCounterClockwise];
        [enc setCullMode:MTLCullModeBack];

        if (ist.sceneIdx == 0) {
            /* Scene 1: Iridescent torus + spinning faceted cube (+ optional GPU compute particles) */
            float rx[16], ry[16], rz[16], rot[16], tModel[16];
            mat4RotateX(rx, 0.52f + 0.30f * sinf(angle * 0.65f));
            mat4RotateY(ry, angle * 0.95f);
            mat4RotateZ(rz, angle * 0.25f);
            mat4Mul(rot, ry, rx);
            mat4Mul(tModel, rz, rot);
            drawMesh(enc, &torusMesh, vp, tModel, lightDir, eyePos);

            float crx[16], cry[16], cModel[16];
            mat4RotateX(crx, -angle * 1.25f + 0.5f);
            mat4RotateY(cry, angle * 1.55f + 0.3f);
            mat4Mul(cModel, cry, crx);
            drawMesh(enc, &cubeMesh, vp, cModel, lightDir, eyePos);
        } else if (ist.sceneIdx == 1) {
            /* Scene 2: Pure GPU-resident Compute Particle Galaxy + central glowing core */
            float rx[16], ry[16], mCore[16], sc[16], tmp[16];
            mat4RotateY(ry, angle * 1.8f);
            mat4RotateX(rx, -angle * 1.1f);
            mat4Scale(sc, 0.55f, 0.55f, 0.55f);
            mat4Mul(tmp, ry, rx);
            mat4Mul(mCore, tmp, sc);
            drawMesh(enc, &octaMesh, vp, mCore, lightDir, eyePos);
        } else if (ist.sceneIdx == 2 && rippleReady) {
            /* Scene 3: 2-Dispatch GPU Compute Ripple Mesh rendered directly from private GPU VB */
            float rModel[16];
            mat4RotateY(rModel, angle * 0.22f);
            Uniforms3D ru;
            mat4Mul(ru.mvp, vp, rModel);
            memcpy(ru.model, rModel, sizeof(ru.model));
            memcpy(ru.lightDir, lightDir, sizeof(ru.lightDir));
            memcpy(ru.eyePos, eyePos, sizeof(ru.eyePos));
            [enc setCullMode:MTLCullModeNone];
            [enc setVertexBuffer:rippleVB offset:0 atIndex:0];
            [enc setVertexBytes:&ru length:sizeof(ru) atIndex:1];
            [enc setFragmentBytes:&ru length:sizeof(ru) atIndex:1];
            [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                            indexCount:rippleIdxCount
                             indexType:MTLIndexTypeUInt16
                           indexBuffer:rippleIB
                     indexBufferOffset:0];
        } else if (ist.sceneIdx == 3) {
            /* Scene 4: 3 concentric gimbaled gyroscope rings + glowing octahedron core */
            float rx[16], ry[16], rz[16], m1[16], m2[16], m3[16], mCore[16];
            mat4RotateY(ry, angle * 0.75f);
            mat4RotateX(rx, 0.35f + 0.25f * sinf(angle * 0.5f));
            mat4Mul(m1, ry, rx);
            drawMesh(enc, &ringOuter, vp, m1, lightDir, eyePos);

            mat4RotateX(rx, angle * 1.15f);
            mat4RotateZ(rz, angle * 0.45f);
            mat4Mul(m2, m1, rx);
            mat4Mul(m2, m2, rz);
            drawMesh(enc, &ringMid, vp, m2, lightDir, eyePos);

            mat4RotateY(ry, -angle * 1.65f);
            mat4RotateX(rx, 1.10f);
            mat4Mul(m3, m2, ry);
            mat4Mul(m3, m3, rx);
            drawMesh(enc, &ringInner, vp, m3, lightDir, eyePos);

            mat4RotateY(ry, angle * 2.1f);
            mat4RotateX(rx, -angle * 1.4f);
            mat4Mul(mCore, ry, rx);
            drawMesh(enc, &octaMesh, vp, mCore, lightDir, eyePos);
        } else {
            /* Scene 5: Smooth (2,3) Trefoil Knot + 3 orbiting satellite cubes */
            float rx[16], ry[16], kModel[16];
            mat4RotateX(rx, 0.35f * sinf(angle * 0.55f));
            mat4RotateY(ry, angle * 0.85f);
            mat4Mul(kModel, ry, rx);
            drawMesh(enc, &knotMesh, vp, kModel, lightDir, eyePos);

            for (int sat = 0; sat < 3; sat++) {
                float a = angle * 1.25f + (float)sat * 2.0944f;
                float tr[16], sc[16], sr[16], tmp[16], sModel[16];
                mat4Translate(tr, 1.72f * cosf(a), 0.55f * sinf(a * 1.7f), 1.72f * sinf(a));
                mat4Scale(sc, 0.34f, 0.34f, 0.34f);
                mat4RotateY(sr, a * 2.2f);
                mat4Mul(tmp, sr, sc);
                mat4Mul(sModel, tr, tmp);
                drawMesh(enc, &cubeMesh, vp, sModel, lightDir, eyePos);
            }
        }

        /* 3. Render GPU-resident compute particles directly from private storage buffer! */
        if (wantParticles) {
            ParticleRenderUniforms pru;
            memcpy(pru.vp, vp, sizeof(pru.vp));
            pru.camRight[0] = cosf(ist.camYaw);
            pru.camRight[1] = 0.0f;
            pru.camRight[2] = sinf(ist.camYaw);
            pru.camRight[3] = (ist.sceneIdx == 1) ? 0.024f : 0.017f;
            pru.camUp[0] = -sinf(ist.camYaw) * sinf(ist.camPitch);
            pru.camUp[1] =  cosf(ist.camPitch);
            pru.camUp[2] =  cosf(ist.camYaw) * sinf(ist.camPitch);
            pru.camUp[3] = (float)ist.paletteIdx;

            [enc setRenderPipelineState:partPSO];
            [enc setDepthStencilState:partDSS];
            [enc setCullMode:MTLCullModeNone];
            [enc setVertexBuffer:particleBuf offset:0 atIndex:0];
            [enc setVertexBytes:&pru length:sizeof(pru) atIndex:1];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle
                    vertexStart:0
                    vertexCount:(NSUInteger)kParticleCount * 6u];
        }

        [enc endEncoding];

        if (f == 0 || (frames > 0 && f == frames - 1)) {
            [drawable addPresentedHandler:^(id<MTLDrawable> d) {
                presentedCallbacks++;
                lastPresentedTime = d.presentedTime;
            }];
        }

        [cb presentDrawable:drawable];
        [cb commit];

        [lastCB release];
        lastCB = [cb retain];

        double tNow = CACurrentMediaTime();
        if (frames > 0 && f < frames) {
            encodeMs[f] = (tNow - tFrameStart) * 1000.0;
            frameMs[f] = (tNow - tPrev) * 1000.0;
        }
        tPrev = tNow;
        rendered++;
        windowFrames++;

        if (frames == 0 && (rendered == 1 || (tNow - tWindowStart) >= 2.0)) {
            double dt = tNow - tWindowStart;
            double fps = (dt > 0.0) ? ((double)windowFrames / dt) : 0.0;
            printf("  frame %d (%lux%lu @ %.2fx, %.1f FPS, %s, compute=%s)\n",
                   rendered, (unsigned long)w, (unsigned long)h,
                   layer.contentsScale, fps, kSceneNames[ist.sceneIdx],
                   ist.computeEnabled ? "ON" : "OFF");
            fflush(stdout);
            tWindowStart = tNow;
            windowFrames = 0;
        }

        [framePool drain];

        /* Paced live frame timing polling both KMTL_FEAT_INPUT and stdin cleanly. */
        if (targetFrameSec > 0.0 && !gStopRequested && !ist.quitRequested) {
            double deadline = tFrameStart + targetFrameSec;
            for (;;) {
                double rem = deadline - CACurrentMediaTime();
                if (rem <= 0.0005) break;
                int waitMs = (int)(rem * 1000.0);
                if (waitMs < 1) waitMs = 1;
                if (waitMs > 8) waitMs = 8;
                drainNativeMetalInput(dev, hasNativeInput, shmRingPtr, &ist,
                                      (float)(depthW > 0 ? depthW : 512),
                                      (float)(depthH > 0 ? depthH : 512));
                if (gStopRequested || ist.quitRequested) break;
                if (interactiveMode) {
                    drainStdinInput(&ist, waitMs);
                    if (gStopRequested || ist.quitRequested) break;
                } else {
                    usleep((useconds_t)(waitMs * 1000));
                }
            }
        }
    }

    if (interactiveMode) {
        restoreTerminal();
    }

    if (lastCB) {
        [lastCB waitUntilCompleted];
        if ([lastCB status] != MTLCommandBufferStatusCompleted) {
            NSError *cbErr = [lastCB error];
            fprintf(stderr, "FAIL: final command buffer failed: %s\n",
                    cbErr ? [[cbErr localizedDescription] UTF8String] : "unknown");
            rc = 1;
        }
        [lastCB release];
    }

    double totalSec = CACurrentMediaTime() - tRunStart;
    double avgFPS = (totalSec > 0.0) ? ((double)rendered / totalSec) : 0.0;
    CGSize dsz = layer.drawableSize;

    if (rc == 0 && rendered > 0) {
        if (gStopRequested || ist.quitRequested) {
            printf("\n");
        }
        printf("PASS: rendered %d frames at %.0fx%.0f (vsync=%d, scale=%.2fx) in %.3fs -> %.1f FPS\n",
               rendered, dsz.width, dsz.height, vsync, layer.contentsScale, totalSec, avgFPS);
        if (frames > 0 && frameMs && encodeMs) {
            qsort(frameMs, (size_t)rendered, sizeof(double), cmpDouble);
            qsort(encodeMs, (size_t)rendered, sizeof(double), cmpDouble);
            double p50Frame = frameMs[rendered / 2];
            double p99Frame = frameMs[(rendered * 99) / 100];
            double p50Enc = encodeMs[rendered / 2];
            double p99Enc = encodeMs[(rendered * 99) / 100];
            printf("  frame interval: p50=%.2f ms, p99=%.2f ms\n", p50Frame, p99Frame);
            printf("  encode+commit:  p50=%.2f ms, p99=%.2f ms\n", p50Enc, p99Enc);
        }
        printf("  presentedHandlers fired=%d (lastPresentedTime=%.6f)\n",
               presentedCallbacks, lastPresentedTime);
        fflush(stdout);
        if (presentedCallbacks < 1 || lastPresentedTime <= 0.0) {
            fprintf(stderr, "FAIL: presentedHandler did not fire properly\n");
            rc = 1;
        }
    }

    free(frameMs);
    free(encodeMs);
    [depthTex release];
    [queue release];
    freeMeshGPU(&knotMesh);
    freeMeshGPU(&ringInner);
    freeMeshGPU(&ringMid);
    freeMeshGPU(&ringOuter);
    freeMeshGPU(&octaMesh);
    freeMeshGPU(&cubeMesh);
    freeMeshGPU(&torusMesh);
    [shmInputBuf release];
    [rippleIB release];
    [rippleVB release];
    for (int i = 0; i < 3; i++) [rippleH[i] release];
    [particleBuf release];
    [rNormPSO release];
    [rStepPSO release];
    [rInitPSO release];
    [partPSO release];
    [pStepPSO release];
    [pInitPSO release];
    [partDSS release];
    [meshDSS release];
    [bgDSS release];
    [meshPSO release];
    [bgPSO release];
    [meshDesc release];
    [bgDesc release];
    [rNormFn release];
    [rStepFn release];
    [rInitFn release];
    [pFS release];
    [pVS release];
    [pStepFn release];
    [pInitFn release];
    [meshFS release];
    [meshVS release];
    [bgFS release];
    [bgVS release];
    [lib release];
    [dev release];
    [rootPool drain];
    return rc;
}
