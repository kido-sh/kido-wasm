/*
 * Copyright (c) 2026 The kido authors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Metal 3D demo shaders:
 * - bg_vs / bg_fs: fullscreen triangle studio radial gradient background
 * - mesh_vs / mesh_fs: Phong + specular + rim + hemisphere lit 3D geometry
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
