/*
 * Copyright (c) 2026 The kido authors
 * SPDX-License-Identifier: Apache-2.0
 */
#include <metal_stdlib>
using namespace metal;

kernel void matmul_tiled(
    device const float *A [[buffer(0)]],
    device const float *B [[buffer(1)]],
    device float *C [[buffer(2)]],
    constant uint &N [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    threadgroup float tileA[16][16];
    threadgroup float tileB[16][16];

    uint row = gid.y;
    uint col = gid.x;
    float acc = 0.0f;
    uint tiles = (N + 15u) / 16u;

    for (uint t = 0u; t < tiles; t++) {
        uint aCol = t * 16u + tid.x;
        uint bRow = t * 16u + tid.y;
        tileA[tid.y][tid.x] = (row < N && aCol < N) ? A[row * N + aCol] : 0.0f;
        tileB[tid.y][tid.x] = (bRow < N && col < N) ? B[bRow * N + col] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 0u; k < 16u; k++) {
            acc = fma(tileA[tid.y][k], tileB[k][tid.x], acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < N && col < N) {
        C[row * N + col] = acc;
    }
}

kernel void mandelbrot(
    device uint *fb [[buffer(0)]],
    constant uint &width [[buffer(1)]],
    constant uint &height [[buffer(2)]],
    constant uint &max_iter [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= width || gid.y >= height) {
        return;
    }

    float cx = -2.18f + 3.06f * ((float(gid.x) + 0.5f) / float(width));
    float cy = -1.12f + 2.24f * ((float(gid.y) + 0.5f) / float(height));

    float x = 0.0f;
    float y = 0.0f;
    uint iter = 0u;

    while (iter < max_iter) {
        float x2 = x * x;
        float y2 = y * y;
        if (x2 + y2 > 4.0f) {
            break;
        }
        float ny = 2.0f * x * y + cy;
        x = x2 - y2 + cx;
        y = ny;
        iter++;
    }

    uint r = 5u;
    uint g = 5u;
    uint b = 5u;
    if (iter < max_iter) {
        float u = sqrt(float(iter) / float(max_iter));
        float tau = 6.2831853f;
        float rf = 0.50f + 0.50f * cos(tau * (u * 1.15f + 0.58f));
        float gf = 0.46f + 0.48f * cos(tau * (u * 1.15f + 0.72f));
        float bf = 0.52f + 0.48f * cos(tau * (u * 1.15f + 0.92f));
        float glow = min(1.0f, 0.35f + 1.15f * u);
        r = uint(clamp(rf * glow * 255.0f, 0.0f, 255.0f));
        g = uint(clamp(gf * glow * 255.0f, 0.0f, 255.0f));
        b = uint(clamp(bf * glow * 255.0f, 0.0f, 255.0f));
    }

    fb[gid.y * width + gid.x] = r | (g << 8u) | (b << 16u) | (255u << 24u);
}
