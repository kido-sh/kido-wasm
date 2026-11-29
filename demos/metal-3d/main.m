/*
 * Copyright (c) 2026 The kido authors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Live Darwin ARM64 QuartzCore (CAMetalLayer) + Metal.framework 3D demo.
 *
 * Loads a real Apple .metallib (embedded from demo3d.metallib or via --metallib),
 * acquires swapchain drawables from CAMetalLayer, and renders a depth-buffered
 * Phong/rim-lit iridescent spinning 3D torus + orbiting faceted cube over a
 * studio radial gradient background.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "demo3d_metallib.h"

@interface CAMetalLayer (KidoMetal3DDisplaySPI)
- (BOOL)kidoWindowClosed;
@end

static volatile sig_atomic_t gStopRequested = 0;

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

static void
buildTorusMesh(float R, float r, int segU, int segV,
               Vertex3D **outVerts, uint32_t *outVertCount,
               uint16_t **outIndices, uint32_t *outIdxCount)
{
    uint32_t vc = (uint32_t)((segU + 1) * (segV + 1));
    uint32_t ic = (uint32_t)(segU * segV * 6);
    Vertex3D *verts = (Vertex3D *)calloc(vc, sizeof(Vertex3D));
    uint16_t *idx = (uint16_t *)calloc(ic, sizeof(uint16_t));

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
            /* Iridescent cyan-to-magenta-to-gold gradient along major angle u. */
            float cr = 0.55f + 0.42f * cosf(u + 0.0f);
            float cg = 0.55f + 0.42f * cosf(u + 2.094f);
            float cb = 0.58f + 0.40f * cosf(u + 4.188f);
            verts[k].pos[0] = x;
            verts[k].pos[1] = y;
            verts[k].pos[2] = z;
            verts[k].normal[0] = nx;
            verts[k].normal[1] = ny;
            verts[k].normal[2] = nz;
            verts[k].color[0] = cr;
            verts[k].color[1] = cg;
            verts[k].color[2] = cb;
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

    *outVerts = verts;
    *outVertCount = vc;
    *outIndices = idx;
    *outIdxCount = ic;
}

static void
buildCubeMesh(float half, Vertex3D **outVerts, uint32_t *outVertCount,
              uint16_t **outIndices, uint32_t *outIdxCount)
{
    static const float faceNormals[6][3] = {
        { 0,  0,  1}, { 0,  0, -1},
        { 1,  0,  0}, {-1,  0,  0},
        { 0,  1,  0}, { 0, -1,  0},
    };
    static const float faceColors[6][3] = {
        {0.96f, 0.30f, 0.28f}, /* +Z coral red */
        {0.20f, 0.80f, 0.52f}, /* -Z emerald green */
        {0.24f, 0.56f, 0.98f}, /* +X cobalt blue */
        {0.98f, 0.78f, 0.22f}, /* -X warm gold */
        {0.82f, 0.34f, 0.95f}, /* +Y violet */
        {0.22f, 0.88f, 0.92f}, /* -Y aqua */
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
    for (int f = 0; f < 6; f++) {
        for (int v = 0; v < 4; v++) {
            Vertex3D *dst = &verts[f * 4 + v];
            dst->pos[0] = faceQuads[f][v][0] * half;
            dst->pos[1] = faceQuads[f][v][1] * half;
            dst->pos[2] = faceQuads[f][v][2] * half;
            dst->normal[0] = faceNormals[f][0];
            dst->normal[1] = faceNormals[f][1];
            dst->normal[2] = faceNormals[f][2];
            dst->color[0] = faceColors[f][0];
            dst->color[1] = faceColors[f][1];
            dst->color[2] = faceColors[f][2];
        }
        uint16_t base = (uint16_t)(f * 4);
        idx[f * 6 + 0] = base + 0;
        idx[f * 6 + 1] = base + 1;
        idx[f * 6 + 2] = base + 2;
        idx[f * 6 + 3] = base + 0;
        idx[f * 6 + 4] = base + 2;
        idx[f * 6 + 5] = base + 3;
    }

    *outVerts = verts;
    *outVertCount = 24;
    *outIndices = idx;
    *outIdxCount = 36;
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
    printf("usage: %s [--frames N] [--size WxH] [--vsync 0|1] [--metallib PATH] [--expect-headless]\n",
           argv0);
    printf("  --frames N   Render N frames and exit with stats (default: 0 = continuous until Ctrl-C)\n");
    printf("  --size WxH   Override CAMetalLayer drawable size (default: adopt host/canvas size)\n");
    printf("  --vsync 0|1  Enable or disable displaySyncEnabled (default: 1)\n");
    printf("  --metallib   Load external .metallib instead of embedded demo3d.metallib\n");
}

int
main(int argc, char **argv)
{
    NSAutoreleasePool *rootPool = [[NSAutoreleasePool alloc] init];
    int frames = 0; /* 0 = continuous interactive animation until Ctrl-C / window close */
    int vsync = 1;
    int expectHeadless = 0;
    int reqW = 0, reqH = 0;
    const char *metallibPath = NULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--frames") == 0 && i + 1 < argc) {
            frames = atoi(argv[++i]);
            if (frames < 0) frames = 0;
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
        [bgVS release];
        [bgFS release];
        [meshVS release];
        [meshFS release];
        [lib release];
        [dev release];
        [rootPool drain];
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
        [bgDesc release];
        [bgVS release];
        [bgFS release];
        [meshVS release];
        [meshFS release];
        [lib release];
        [dev release];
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
        [meshDesc release];
        [bgPSO release];
        [bgDesc release];
        [bgVS release];
        [bgFS release];
        [meshVS release];
        [meshFS release];
        [lib release];
        [dev release];
        [rootPool drain];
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

    Vertex3D *torusV = NULL;
    uint32_t torusVC = 0;
    uint16_t *torusI = NULL;
    uint32_t torusIC = 0;
    buildTorusMesh(1.15f, 0.36f, 48, 28, &torusV, &torusVC, &torusI, &torusIC);
    id<MTLBuffer> torusVB = [dev newBufferWithBytes:torusV
                                             length:torusVC * sizeof(Vertex3D)
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> torusIB = [dev newBufferWithBytes:torusI
                                             length:torusIC * sizeof(uint16_t)
                                            options:MTLResourceStorageModeShared];
    free(torusV);
    free(torusI);

    Vertex3D *cubeV = NULL;
    uint32_t cubeVC = 0;
    uint16_t *cubeI = NULL;
    uint32_t cubeIC = 0;
    buildCubeMesh(0.46f, &cubeV, &cubeVC, &cubeI, &cubeIC);
    id<MTLBuffer> cubeVB = [dev newBufferWithBytes:cubeV
                                            length:cubeVC * sizeof(Vertex3D)
                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> cubeIB = [dev newBufferWithBytes:cubeI
                                            length:cubeIC * sizeof(uint16_t)
                                           options:MTLResourceStorageModeShared];
    free(cubeV);
    free(cubeI);

    id<MTLCommandQueue> queue = [dev newCommandQueue];
    id<MTLTexture> depthTex = nil;
    NSUInteger depthW = 0, depthH = 0;

    __block int presentedCallbacks = 0;
    __block double lastPresentedTime = 0.0;
    double *frameMs = (frames > 0) ? (double *)calloc((size_t)frames, sizeof(double)) : NULL;
    double *encodeMs = (frames > 0) ? (double *)calloc((size_t)frames, sizeof(double)) : NULL;

    BOOL hasClosedSelector = [layer respondsToSelector:@selector(kidoWindowClosed)];
    if (frames > 0) {
        printf("kido-metal-3d: rendering %d frames (vsync=%d)...\n", frames, vsync);
    } else {
        printf("kido-metal-3d: rendering live 3D scene (Ctrl-C to stop)...\n");
    }
    fflush(stdout);

    double tRunStart = CACurrentMediaTime();
    double tPrev = tRunStart;
    double tWindowStart = tRunStart;
    int windowFrames = 0;
    id<MTLCommandBuffer> lastCB = nil;
    int rendered = 0;
    int rc = 0;

    for (int f = 0; frames == 0 || f < frames; f++) {
        if (gStopRequested) {
            break;
        }
        if (hasClosedSelector && [layer kidoWindowClosed]) {
            break;
        }

        NSAutoreleasePool *framePool = [[NSAutoreleasePool alloc] init];
        double tFrameStart = CACurrentMediaTime();

        id<CAMetalDrawable> drawable = [layer nextDrawable];
        if (!drawable || !drawable.texture) {
            if (gStopRequested || (hasClosedSelector && [layer kidoWindowClosed])) {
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
        }

        float aspect = (float)w / (float)(h > 0 ? h : 1);
        float angle = 0.72f + (float)f * 0.045f;

        float proj[16], view[16], vp[16];
        mat4Perspective(proj, 0.82f, aspect, 0.1f, 50.0f);
        mat4Translate(view, 0.0f, 0.0f, -4.4f);
        mat4Mul(vp, proj, view);

        /* Rotating iridescent torus with smooth 3D tumble keeping the ring open. */
        float rx[16], ry[16], rz[16], rot[16], tModel[16];
        mat4RotateX(rx, 0.52f + 0.30f * sinf(angle * 0.65f));
        mat4RotateY(ry, angle * 0.95f);
        mat4RotateZ(rz, angle * 0.25f);
        mat4Mul(rot, ry, rx);
        mat4Mul(tModel, rz, rot);

        Uniforms3D uTorus;
        mat4Mul(uTorus.mvp, vp, tModel);
        memcpy(uTorus.model, tModel, sizeof(tModel));
        uTorus.lightDir[0] = 0.55f;
        uTorus.lightDir[1] = 0.75f;
        uTorus.lightDir[2] = 0.65f;
        uTorus.lightDir[3] = 0.0f;
        uTorus.eyePos[0] = 0.0f;
        uTorus.eyePos[1] = 0.0f;
        uTorus.eyePos[2] = 4.4f;
        uTorus.eyePos[3] = 1.0f;

        /* Spinning faceted cube nestled inside the torus ring. */
        float crx[16], cry[16], cModel[16];
        mat4RotateX(crx, -angle * 1.25f + 0.5f);
        mat4RotateY(cry, angle * 1.55f + 0.3f);
        mat4Mul(cModel, cry, crx);

        Uniforms3D uCube;
        mat4Mul(uCube.mvp, vp, cModel);
        memcpy(uCube.model, cModel, sizeof(cModel));
        memcpy(uCube.lightDir, uTorus.lightDir, sizeof(uCube.lightDir));
        memcpy(uCube.eyePos, uTorus.eyePos, sizeof(uCube.eyePos));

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

        /* 2. Shaded 3D torus + center cube with Depth32Float and backface culling. */
        [enc setRenderPipelineState:meshPSO];
        [enc setDepthStencilState:meshDSS];
        [enc setFrontFacingWinding:MTLWindingCounterClockwise];
        [enc setCullMode:MTLCullModeBack];

        [enc setVertexBuffer:torusVB offset:0 atIndex:0];
        [enc setVertexBytes:&uTorus length:sizeof(uTorus) atIndex:1];
        [enc setFragmentBytes:&uTorus length:sizeof(uTorus) atIndex:1];
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                        indexCount:torusIC
                         indexType:MTLIndexTypeUInt16
                       indexBuffer:torusIB
                 indexBufferOffset:0];

        [enc setVertexBuffer:cubeVB offset:0 atIndex:0];
        [enc setVertexBytes:&uCube length:sizeof(uCube) atIndex:1];
        [enc setFragmentBytes:&uCube length:sizeof(uCube) atIndex:1];
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                        indexCount:cubeIC
                         indexType:MTLIndexTypeUInt16
                       indexBuffer:cubeIB
                 indexBufferOffset:0];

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
            printf("  frame %d (%lux%lu, %.1f FPS)\n",
                   rendered, (unsigned long)w, (unsigned long)h, fps);
            fflush(stdout);
            tWindowStart = tNow;
            windowFrames = 0;
        }

        [framePool drain];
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
        if (gStopRequested) {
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
    [cubeIB release];
    [cubeVB release];
    [torusIB release];
    [torusVB release];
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
