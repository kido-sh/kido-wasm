/*
 * Copyright (c) 2026 The kido authors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Interactive Darwin ARM64 QuartzCore (CAMetalLayer) + Metal.framework 3D demo.
 *
 * Loads a real Apple .metallib (embedded from demo3d.metallib or via --metallib),
 * acquires HiDPI swapchain drawables from CAMetalLayer, and renders interactive
 * depth-buffered Phong/rim-lit 3D scenes over a studio radial gradient background.
 *
 * Controls (live mode, --frames 0):
 *   Mouse drag / WASD / Arrows : orbit camera
 *   Mouse wheel / + -          : zoom in / out
 *   1 / 2 / 3 / n              : switch 3D scene (Torus+Cube / Gyroscope / Trefoil Knot)
 *   c                          : cycle color palette
 *   Space                      : pause / resume auto-spin
 *   r                          : reset camera
 *   q / Ctrl-C                 : quit cleanly with summary stats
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

static const char *kSceneNames[3] = {
    "Torus + Cube",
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
    int sceneIdx;
    int paletteIdx;
    int paletteDirty;
    int sceneChanged;
    int quitRequested;
    /* Incremental escape/OSC input parser */
    int escState; /* 0=normal, 1=ESC, 2=CSI, 3=OSC */
    char oscBuf[64];
    int oscLen;
} InteractiveState;

static void
resetCamera(InteractiveState *st)
{
    st->camYaw = 0.0f;
    st->camPitch = 0.22f;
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
handleOscCommand(InteractiveState *st)
{
    st->oscBuf[st->oscLen] = '\0';
    /* Expected: "778;o,<dx>,<dy>" (orbit drag) or "778;z,<dz>" (wheel zoom) */
    if (strncmp(st->oscBuf, "778;o,", 6) == 0) {
        float dx = 0.0f, dy = 0.0f;
        if (sscanf(st->oscBuf + 6, "%f,%f", &dx, &dy) == 2) {
            if (isfinite(dx) && isfinite(dy)) {
                float dYaw = dx * 0.010f;
                float dPitch = dy * 0.010f;
                st->camYaw += dYaw;
                st->camPitch += dPitch;
                st->velYaw = dYaw * 12.0f;
                st->velPitch = dPitch * 12.0f;
                clampCamera(st);
            }
        }
    } else if (strncmp(st->oscBuf, "778;z,", 6) == 0) {
        float dz = 0.0f;
        if (sscanf(st->oscBuf + 6, "%f", &dz) == 1 && isfinite(dz)) {
            st->camDist += dz * 0.004f;
            clampCamera(st);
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
        if (ch == ']') {
            st->escState = 3;
            st->oscLen = 0;
            return;
        }
        st->escState = 0;
    } else if (st->escState == 2) {
        /* Arrow keys: ESC [ A/B/C/D */
        st->escState = 0;
        if (ch == 'A') { st->camPitch -= 0.12f; clampCamera(st); }
        else if (ch == 'B') { st->camPitch += 0.12f; clampCamera(st); }
        else if (ch == 'C') { st->camYaw += 0.16f; }
        else if (ch == 'D') { st->camYaw -= 0.16f; }
        return;
    } else if (st->escState == 3) {
        if (ch == 0x07) {
            handleOscCommand(st);
            st->escState = 0;
            st->oscLen = 0;
            return;
        }
        if (ch == 0x1b) {
            handleOscCommand(st);
            st->escState = 1;
            st->oscLen = 0;
            return;
        }
        if (st->oscLen < (int)sizeof(st->oscBuf) - 1) {
            st->oscBuf[st->oscLen++] = (char)ch;
        }
        return;
    }

    switch (ch) {
        case 0x1b:
            st->escState = 1;
            break;
        case 0x03: /* Ctrl-C */
        case 'q':
        case 'Q':
            st->quitRequested = 1;
            break;
        case ' ':
            st->paused = !st->paused;
            break;
        case 'w':
        case 'W':
            st->camPitch -= 0.12f;
            clampCamera(st);
            break;
        case 's':
        case 'S':
            st->camPitch += 0.12f;
            clampCamera(st);
            break;
        case 'a':
        case 'A':
            st->camYaw -= 0.16f;
            break;
        case 'd':
        case 'D':
            st->camYaw += 0.16f;
            break;
        case '+':
        case '=':
        case ']':
            st->camDist -= 0.30f;
            clampCamera(st);
            break;
        case '-':
        case '_':
        case '[':
            st->camDist += 0.30f;
            clampCamera(st);
            break;
        case '1':
            st->sceneIdx = 0;
            st->sceneChanged = 1;
            break;
        case '2':
            st->sceneIdx = 1;
            st->sceneChanged = 1;
            break;
        case '3':
            st->sceneIdx = 2;
            st->sceneChanged = 1;
            break;
        case 'n':
        case 'N':
            st->sceneIdx = (st->sceneIdx + 1) % 3;
            st->sceneChanged = 1;
            break;
        case 'c':
        case 'C':
            st->paletteIdx = (st->paletteIdx + 1) & 3;
            st->paletteDirty = 1;
            break;
        case 'r':
        case 'R':
            resetCamera(st);
            st->paused = 0;
            break;
        default:
            break;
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
    printf("usage: %s [--frames N] [--fps N] [--scene 1|2|3] [--palette 0..3] [--size WxH] [--vsync 0|1] [--metallib PATH]\n",
           argv0);
    printf("  --frames N   Render N frames and exit with stats (default: 0 = interactive continuous)\n");
    printf("  --fps N      Frame rate cap in continuous mode (default: 60 when --frames 0, 0 = uncapped)\n");
    printf("  --scene N    Initial 3D scene: 1=Torus+Cube, 2=Gyroscope, 3=Trefoil Knot\n");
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
            if (s >= 1 && s <= 3) initScene = s - 1;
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
    if (!bgVS || !bgFS || !meshVS || !meshFS) {
        fprintf(stderr, "FAIL: missing required shader function in demo3d.metallib\n");
        [bgVS release]; [bgFS release]; [meshVS release]; [meshFS release];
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
    ist.paletteIdx = initPalette;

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
        /* Signal browser UI that interactive GPU canvas controls are active. */
        printf("\x1b]777;kido3d=1\x07");
        fflush(stdout);
    }

    BOOL hasClosedSelector = [layer respondsToSelector:@selector(kidoWindowClosed)];
    if (frames > 0) {
        printf("kido-metal-3d: rendering %d frames (vsync=%d)...\n", frames, vsync);
    } else {
        printf("kido-metal-3d: live interactive mode (scene=%s, palette=%s, %s)\n",
               kSceneNames[ist.sceneIdx], kPaletteNames[ist.paletteIdx],
               targetFps > 0 ? "60 fps cap" : "uncapped");
        printf("  controls: drag/WASD/arrows=orbit  scroll/+-=zoom  1-3/n=scene  c=palette  space=pause  r=reset  q=quit\n");
    }
    fflush(stdout);

    double tRunStart = CACurrentMediaTime();
    double tPrev = tRunStart;
    double tWindowStart = tRunStart;
    double animTime = 0.0;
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

        if (interactiveMode) {
            drainStdinInput(&ist, 0);
            if (gStopRequested || ist.quitRequested) break;
        }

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
            printf("  scene -> %s\n", kSceneNames[ist.sceneIdx]);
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
            /* Scene 1: Iridescent torus + spinning faceted cube inside */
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
            /* Scene 2: 3 concentric gimbaled gyroscope rings + glowing octahedron core */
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
            /* Scene 3: Smooth (2,3) Trefoil Knot + 3 orbiting satellite cubes */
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
            printf("  frame %d (%lux%lu @ %.2fx, %.1f FPS, %s)\n",
                   rendered, (unsigned long)w, (unsigned long)h,
                   layer.contentsScale, fps, kSceneNames[ist.sceneIdx]);
            fflush(stdout);
            tWindowStart = tNow;
            windowFrames = 0;
        }

        [framePool drain];

        /* Paced live frame timing using poll() so mouse/keyboard input stays <2ms responsive. */
        if (targetFrameSec > 0.0 && !gStopRequested && !ist.quitRequested) {
            double deadline = tFrameStart + targetFrameSec;
            for (;;) {
                double rem = deadline - CACurrentMediaTime();
                if (rem <= 0.0005) break;
                int waitMs = (int)(rem * 1000.0);
                if (waitMs < 1) waitMs = 1;
                if (waitMs > 16) waitMs = 16;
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
        printf("\x1b]777;kido3d=0\x07");
        fflush(stdout);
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
    [meshDSS release];
    [bgDSS release];
    [meshPSO release];
    [bgPSO release];
    [meshDesc release];
    [bgDesc release];
    [meshFS release];
    [meshVS release];
    [bgFS release];
    [bgVS release];
    [lib release];
    [dev release];
    [rootPool drain];
    return rc;
}
