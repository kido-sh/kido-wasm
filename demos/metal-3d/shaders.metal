/*
 * Copyright (c) 2026 The kido authors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Metal 3D + GPU Compute showcase shaders (Safari/Chrome WebGPU T2 baseline):
 * - bg_vs / bg_fs: fullscreen triangle studio radial gradient background
 * - mesh_vs / mesh_fs: Phong + specular + rim + hemisphere lit 3D geometry
 * - particles_init / particles_step / particles_vs / particles_fs:
 *     GPU-resident compute particle field (no CPU readback, private storage)
 * - ripple_init / ripple_step / ripple_normals:
 *     2-dispatch ping-pong GPU wave heightfield -> normal/vertex mesh generation
 */
#include <metal_stdlib>
using namespace metal;

struct BgOut {
    float4 pos [[position]];
    float2 uv;
};

vertex BgOut bg_vs(uint vid [[vertex_id]]) {
    float2 p[3] = {
        float2(-1.0f, -1.0f),
        float2( 3.0f, -1.0f),
        float2(-1.0f,  3.0f)
    };
    BgOut o;
    o.pos = float4(p[vid], 0.9999f, 1.0f);
    o.uv = p[vid] * 0.5f + 0.5f;
    return o;
}

fragment float4 bg_fs(BgOut in [[stage_in]]) {
    float2 c = in.uv - float2(0.5f, 0.52f);
    float d = length(c * float2(1.2f, 1.0f));
    float3 topCol = float3(0.06f, 0.08f, 0.16f);
    float3 botCol = float3(0.02f, 0.03f, 0.07f);
    float3 glow = float3(0.11f, 0.17f, 0.30f) * exp(-d * d * 4.5f);
    float3 col = mix(botCol, topCol, clamp(in.uv.y, 0.0f, 1.0f)) + glow;
    return float4(col, 1.0f);
}

struct VertexIn {
    float3 pos    [[attribute(0)]];
    float3 normal [[attribute(1)]];
    float3 color  [[attribute(2)]];
};

struct Uniforms {
    float4x4 mvp;
    float4x4 model;
    float4 lightDir;
    float4 eyePos;
};

struct VertexOut {
    float4 pos [[position]];
    float3 worldPos;
    float3 worldNormal;
    float3 color;
};

vertex VertexOut mesh_vs(VertexIn in [[stage_in]],
                         constant Uniforms &u [[buffer(1)]]) {
    VertexOut out;
    float4 wp = u.model * float4(in.pos, 1.0f);
    out.pos = u.mvp * float4(in.pos, 1.0f);
    out.worldPos = wp.xyz;
    out.worldNormal = normalize((u.model * float4(in.normal, 0.0f)).xyz);
    out.color = in.color;
    return out;
}

fragment float4 mesh_fs(VertexOut in [[stage_in]],
                        constant Uniforms &u [[buffer(1)]]) {
    float3 N = normalize(in.worldNormal);
    float3 L = normalize(u.lightDir.xyz);
    float3 V = normalize(u.eyePos.xyz - in.worldPos);
    float3 H = normalize(L + V);
    float ndl = max(dot(N, L), 0.0f);
    float spec = pow(max(dot(N, H), 0.0f), 48.0f);
    float rim = pow(max(1.0f - max(dot(N, V), 0.0f), 0.0f), 3.0f);
    float hemi = 0.5f * N.y + 0.5f;
    float3 amb = mix(float3(0.08f, 0.10f, 0.18f), float3(0.24f, 0.28f, 0.38f), hemi);
    float3 col = in.color * (amb + 0.85f * ndl)
               + float3(0.75f, 0.82f, 0.95f) * (0.45f * spec + 0.25f * rim);
    return float4(clamp(col, 0.0f, 1.0f), 1.0f);
}

/* --- GPU-Resident Compute Particle Field --- */

struct Particle {
    float4 posLife; /* xyz = world pos, w = phase/energy */
    float4 velSeed; /* xyz = velocity,  w = per-particle seed */
};

struct ParticleSimParams {
    float4 attractor; /* xyz = world attractor, w = pulse strength */
    float4 params;    /* x = dt, y = time, z = mode (0=orbit, 1=galaxy), w = count */
};

struct ParticleRenderUniforms {
    float4x4 vp;
    float4 camRight; /* xyz = camera right, w = quad half-size */
    float4 camUp;    /* xyz = camera up,    w = palette index */
};

static inline float hash01(uint n) {
    n = (n ^ 61u) ^ (n >> 16u);
    n *= 9u;
    n = n ^ (n >> 4u);
    n *= 0x27d4eb2du;
    n = n ^ (n >> 15u);
    return float(n & 0x00ffffffu) * (1.0f / 16777216.0f);
}

static inline float3 evalParticlePalette(float pal, float phase) {
    if (pal < 0.5f) {
        return float3(
            0.55f + 0.44f * cos(phase),
            0.58f + 0.40f * cos(phase + 2.094f),
            0.66f + 0.34f * cos(phase + 4.188f)
        );
    }
    if (pal < 1.5f) {
        return float3(
            0.96f,
            0.56f + 0.36f * cos(phase + 0.8f),
            0.22f + 0.20f * cos(phase + 2.3f)
        );
    }
    if (pal < 2.5f) {
        return float3(
            0.18f + 0.22f * cos(phase + 2.4f),
            0.72f + 0.26f * cos(phase + 0.4f),
            0.88f + 0.12f * cos(phase + 4.0f)
        );
    }
    return float3(
        0.78f + 0.22f * cos(phase + 0.3f),
        0.34f + 0.48f * cos(phase + 3.0f),
        0.92f
    );
}

kernel void particles_init(device Particle *particles [[buffer(0)]],
                           constant ParticleSimParams &u [[buffer(1)]],
                           uint gid [[thread_position_in_grid]]) {
    uint count = uint(u.params.w);
    if (gid >= count) return;

    float h0 = hash01(gid * 3u + 1u);
    float h1 = hash01(gid * 3u + 2u);
    float h2 = hash01(gid * 3u + 3u);

    float theta = h0 * 6.2831853f;
    float radius = 1.05f + 1.45f * sqrt(h1);
    float y = (h2 - 0.5f) * (0.45f + 0.35f * radius);
    float3 pos = float3(cos(theta) * radius, y, sin(theta) * radius);
    float speed = 0.85f / sqrt(max(radius, 0.35f));
    float3 vel = float3(-sin(theta) * speed, (h2 - 0.5f) * 0.22f, cos(theta) * speed);

    particles[gid].posLife = float4(pos, h0 * 6.2831853f);
    particles[gid].velSeed = float4(vel, h1);
}

kernel void particles_step(device Particle *particles [[buffer(0)]],
                           constant ParticleSimParams &u [[buffer(1)]],
                           uint gid [[thread_position_in_grid]]) {
    uint count = uint(u.params.w);
    if (gid >= count) return;

    float dt = clamp(u.params.x, 0.001f, 0.033f);
    float t = u.params.y;
    float mode = u.params.z;

    Particle p = particles[gid];
    float3 pos = p.posLife.xyz;
    float phase = p.posLife.w;
    float3 vel = p.velSeed.xyz;
    float seed = p.velSeed.w;

    /* Central orbital gravity + curl swirl field. */
    float r2 = dot(pos, pos) + 0.18f;
    float invR = rsqrt(r2);
    float3 toCenter = -pos * invR;
    float3 swirl = float3(-pos.z, 0.35f * sin(t * 1.4f + pos.x * 1.7f + seed * 6.28f), pos.x) * invR;

    float swirlGain = (mode > 0.5f) ? 2.45f : 1.55f;
    float gravGain = (mode > 0.5f) ? 2.10f : 1.85f;
    float3 acc = toCenter * (gravGain / (0.45f + r2 * 0.35f)) + swirl * swirlGain;

    /* Dual orbiting vortex lobes in Galaxy mode. */
    if (mode > 0.5f) {
        float3 lobeA = float3(cos(t * 0.7f) * 1.15f, 0.25f * sin(t * 1.1f), sin(t * 0.7f) * 1.15f);
        float3 lobeB = -lobeA;
        float3 dA = lobeA - pos;
        float3 dB = lobeB - pos;
        acc += dA * (0.95f / (dot(dA, dA) + 0.32f));
        acc += dB * (0.95f / (dot(dB, dB) + 0.32f));
    }

    /* Interactive 3D pointer attractor / click burst impulse. */
    float pulse = u.attractor.w;
    if (abs(pulse) > 0.001f) {
        float3 d = u.attractor.xyz - pos;
        float dist2 = dot(d, d) + 0.14f;
        acc += d * (pulse * 3.8f / dist2);
    }

    vel = (vel + acc * dt) * exp(-0.42f * dt);
    float spd = length(vel);
    if (spd > 4.2f) {
        vel *= (4.2f / spd);
    }
    pos += vel * dt;

    /* Soft boundary tether so particles stay framed cleanly. */
    float dist = length(pos);
    if (dist > 3.2f) {
        pos *= (3.2f / dist);
        vel *= -0.35f;
    }

    phase = fract((phase + dt * (0.45f + 0.35f * spd)) * (1.0f / 6.2831853f)) * 6.2831853f;
    particles[gid].posLife = float4(pos, phase);
    particles[gid].velSeed = float4(vel, seed);
}

struct ParticleVertOut {
    float4 pos [[position]];
    float2 uv;
    float3 color;
};

vertex ParticleVertOut particles_vs(uint vid [[vertex_id]],
                                    const device Particle *particles [[buffer(0)]],
                                    constant ParticleRenderUniforms &u [[buffer(1)]]) {
    uint pid = vid / 6u;
    uint cid = vid - pid * 6u;

    float2 corner;
    if (cid == 0u)      corner = float2(-1.0f, -1.0f);
    else if (cid == 1u) corner = float2( 1.0f, -1.0f);
    else if (cid == 2u) corner = float2( 1.0f,  1.0f);
    else if (cid == 3u) corner = float2(-1.0f, -1.0f);
    else if (cid == 4u) corner = float2( 1.0f,  1.0f);
    else                corner = float2(-1.0f,  1.0f);

    Particle p = particles[pid];
    float spd = length(p.velSeed.xyz);
    float sz = u.camRight.w * (0.72f + 0.45f * min(spd, 2.2f));
    float3 wp = p.posLife.xyz + u.camRight.xyz * (corner.x * sz) + u.camUp.xyz * (corner.y * sz);

    ParticleVertOut o;
    o.pos = u.vp * float4(wp, 1.0f);
    o.uv = corner;
    float3 baseCol = evalParticlePalette(u.camUp.w, p.posLife.w + spd * 0.9f);
    o.color = baseCol * (0.75f + 0.45f * min(spd, 2.0f));
    return o;
}

fragment float4 particles_fs(ParticleVertOut in [[stage_in]]) {
    float r2 = dot(in.uv, in.uv);
    if (r2 > 1.0f) {
        discard_fragment();
    }
    float core = exp(-r2 * 4.2f);
    float halo = (1.0f - r2) * 0.45f;
    float intensity = core + halo;
    return float4(in.color * intensity, clamp(intensity, 0.0f, 1.0f));
}

/* --- 2-Dispatch Ping-Pong GPU Compute Ripple Mesh (sim -> normals -> render) --- */

struct RippleParams {
    uint4 dims;    /* x = gridW, y = gridH, z = palette, w = stepIdx */
    float4 drop;   /* x = dropU [0..1], y = dropV [0..1], z = strength, w = radius */
    float4 params; /* x = damping, y = c2dt2, z = time, w = worldSpan */
};

kernel void ripple_init(device float *hPrev [[buffer(0)]],
                        device float *hCur [[buffer(1)]],
                        constant RippleParams &u [[buffer(2)]],
                        uint2 gid [[thread_position_in_grid]]) {
    uint gw = u.dims.x;
    uint gh = u.dims.y;
    if (gid.x >= gw || gid.y >= gh) return;
    uint idx = gid.y * gw + gid.x;
    float fx = (float(gid.x) / float(gw - 1u)) * 2.0f - 1.0f;
    float fz = (float(gid.y) / float(gh - 1u)) * 2.0f - 1.0f;
    float r = length(float2(fx, fz));
    float initH = 0.24f * cos(r * 9.0f) * exp(-r * r * 3.2f);
    hPrev[idx] = initH;
    hCur[idx] = initH;
}

kernel void ripple_step(const device float *hPrev [[buffer(0)]],
                        const device float *hCur [[buffer(1)]],
                        device float *hNext [[buffer(2)]],
                        constant RippleParams &u [[buffer(3)]],
                        uint2 gid [[thread_position_in_grid]]) {
    uint gw = u.dims.x;
    uint gh = u.dims.y;
    if (gid.x >= gw || gid.y >= gh) return;

    uint idx = gid.y * gw + gid.x;
    if (gid.x == 0u || gid.y == 0u || gid.x + 1u == gw || gid.y + 1u == gh) {
        hNext[idx] = 0.0f;
        return;
    }

    float c = hCur[idx];
    float p = hPrev[idx];
    float lap = hCur[idx - 1u] + hCur[idx + 1u] + hCur[idx - gw] + hCur[idx + gw] - 4.0f * c;
    float next = (2.0f * c - p + u.params.y * lap) * u.params.x;

    /* Interactive cursor / periodic harmonic droplet impulse. */
    float uCoord = float(gid.x) / float(gw - 1u);
    float vCoord = float(gid.y) / float(gh - 1u);
    if (abs(u.drop.z) > 0.0001f) {
        float2 dd = float2(uCoord - u.drop.x, vCoord - u.drop.y);
        float d2 = dot(dd, dd);
        float invR2 = 1.0f / max(u.drop.w * u.drop.w, 0.0005f);
        next += u.drop.z * exp(-d2 * invR2);
    }

    hNext[idx] = clamp(next, -0.75f, 0.75f);
}

/* Writes packed 9-float (36B) Vertex3D records matching mesh_vs MTLVertexDescriptor. */
kernel void ripple_normals(const device float *hCur [[buffer(0)]],
                           device float *outVerts [[buffer(1)]],
                           constant RippleParams &u [[buffer(2)]],
                           uint2 gid [[thread_position_in_grid]]) {
    uint gw = u.dims.x;
    uint gh = u.dims.y;
    if (gid.x >= gw || gid.y >= gh) return;

    uint idx = gid.y * gw + gid.x;
    uint xm = (gid.x > 0u) ? (gid.x - 1u) : 0u;
    uint xp = (gid.x + 1u < gw) ? (gid.x + 1u) : (gw - 1u);
    uint ym = (gid.y > 0u) ? (gid.y - 1u) : 0u;
    uint yp = (gid.y + 1u < gh) ? (gid.y + 1u) : (gh - 1u);

    float span = u.params.w;
    float dx = span / float(gw - 1u);
    float h = hCur[idx];
    float hL = hCur[gid.y * gw + xm];
    float hR = hCur[gid.y * gw + xp];
    float hD = hCur[ym * gw + gid.x];
    float hU = hCur[yp * gw + gid.x];

    float x = ((float(gid.x) / float(gw - 1u)) - 0.5f) * span;
    float z = ((float(gid.y) / float(gh - 1u)) - 0.5f) * span;
    float3 N = normalize(float3(hL - hR, 2.0f * dx, hD - hU));

    float phase = h * 6.5f + length(float2(x, z)) * 1.15f + u.params.z * 0.4f;
    float3 col = evalParticlePalette(float(u.dims.z), phase) * (0.72f + 0.35f * clamp(h * 2.2f + 0.5f, 0.0f, 1.0f));

    uint base = idx * 9u;
    outVerts[base + 0u] = x;
    outVerts[base + 1u] = h;
    outVerts[base + 2u] = z;
    outVerts[base + 3u] = N.x;
    outVerts[base + 4u] = N.y;
    outVerts[base + 5u] = N.z;
    outVerts[base + 6u] = col.x;
    outVerts[base + 7u] = col.y;
    outVerts[base + 8u] = col.z;
}
