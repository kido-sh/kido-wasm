/*
 * Copyright (c) 2026 The kido authors
 * SPDX-License-Identifier: Apache-2.0
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double
nowMs(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_UPTIME_RAW, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static int
runMatmul(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLLibrary> lib)
{
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:@"matmul_tiled"];
    if (!fn) {
        fprintf(stderr, "metal-demo: missing kernel 'matmul_tiled'\n");
        return 1;
    }
    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
    [fn release];
    if (!pso) {
        fprintf(stderr, "metal-demo: matmul_tiled pipeline failed: %s\n",
                err ? [[err localizedDescription] UTF8String] : "unknown");
        return 1;
    }

    const uint32_t N = 64;
    const size_t count = (size_t)N * (size_t)N;
    const size_t bytes = count * sizeof(float);

    id<MTLBuffer> bufA = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufB = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufC = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!bufA || !bufB || !bufC) {
        fprintf(stderr, "metal-demo: failed to allocate matmul buffers\n");
        [bufA release];
        [bufB release];
        [bufC release];
        [pso release];
        return 1;
    }

    float *A = (float *)[bufA contents];
    float *B = (float *)[bufB contents];
    float *C = (float *)[bufC contents];
    for (size_t i = 0; i < count; i++) {
        A[i] = (float)((int)((i * 7u + 3u) % 19u) - 9) * 0.25f;
        B[i] = (float)((int)((i * 11u + 5u) % 17u) - 8) * 0.25f;
        C[i] = 0.0f;
    }

    double t0 = nowMs();
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:bufA offset:0 atIndex:0];
    [enc setBuffer:bufB offset:0 atIndex:1];
    [enc setBuffer:bufC offset:0 atIndex:2];
    [enc setBytes:&N length:sizeof(N) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(N / 16u, N / 16u, 1)
        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    double elapsedMs = nowMs() - t0;

    int rc = 0;
    if ([cb status] != MTLCommandBufferStatusCompleted) {
        NSError *cbErr = [cb error];
        fprintf(stderr, "metal-demo: matmul command buffer failed: %s\n",
                cbErr ? [[cbErr localizedDescription] UTF8String] : "unknown");
        rc = 1;
    } else {
        float maxErr = 0.0f;
        for (uint32_t row = 0; row < N; row++) {
            for (uint32_t col = 0; col < N; col++) {
                float ref = 0.0f;
                for (uint32_t k = 0; k < N; k++) {
                    ref = fmaf(A[row * N + k], B[k * N + col], ref);
                }
                float diff = fabsf(C[row * N + col] - ref);
                if (diff > maxErr) {
                    maxErr = diff;
                }
            }
        }
        if (maxErr <= 1e-4f) {
            printf("matmul 64x64: PASS (max_err=%.6f, %.1f ms)\n", maxErr, elapsedMs);
        } else {
            printf("matmul 64x64: FAIL (max_err=%.6f, %.1f ms)\n", maxErr, elapsedMs);
            rc = 1;
        }
    }

    [bufA release];
    [bufB release];
    [bufC release];
    [pso release];
    return rc;
}

static int
runMandelbrot(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLLibrary> lib)
{
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:@"mandelbrot"];
    if (!fn) {
        fprintf(stderr, "metal-demo: missing kernel 'mandelbrot'\n");
        return 1;
    }
    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
    [fn release];
    if (!pso) {
        fprintf(stderr, "metal-demo: mandelbrot pipeline failed: %s\n",
                err ? [[err localizedDescription] UTF8String] : "unknown");
        return 1;
    }

    const uint32_t width = 76;
    const uint32_t height = 24;
    const uint32_t maxIter = 96;
    const size_t bytes = (size_t)width * (size_t)height * sizeof(uint32_t);

    id<MTLBuffer> fbBuf = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!fbBuf) {
        fprintf(stderr, "metal-demo: failed to allocate mandelbrot framebuffer\n");
        [pso release];
        return 1;
    }

    double t0 = nowMs();
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:fbBuf offset:0 atIndex:0];
    [enc setBytes:&width length:sizeof(width) atIndex:1];
    [enc setBytes:&height length:sizeof(height) atIndex:2];
    [enc setBytes:&maxIter length:sizeof(maxIter) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((width + 15u) / 16u, (height + 15u) / 16u, 1)
        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    double elapsedMs = nowMs() - t0;

    int rc = 0;
    if ([cb status] != MTLCommandBufferStatusCompleted) {
        NSError *cbErr = [cb error];
        fprintf(stderr, "metal-demo: mandelbrot command buffer failed: %s\n",
                cbErr ? [[cbErr localizedDescription] UTF8String] : "unknown");
        rc = 1;
    } else {
        const uint32_t *fb = (const uint32_t *)[fbBuf contents];
        uint32_t interior = 0;
        for (uint32_t i = 0; i < width * height; i++) {
            uint32_t px = fb[i];
            if ((px & 0x00FFFFFFu) == 0x00050505u) {
                interior++;
            }
        }
        printf("mandelbrot %ux%u: GPU rendered (%u interior px, %.1f ms)\n",
               width, height, interior, elapsedMs);

        /*
         * Render 24-bit TrueColor ANSI using pure 7-bit ASCII background cells so
         * output survives XNU's /dev/console kmoutput() 7-bit mask (*cp &= 0x7f)
         * intact while displaying full 24-bit RGB pixels in ghostty-web.
         */
        for (uint32_t y = 0; y < height; y++) {
            uint32_t prev = 0xFFFFFFFFu;
            for (uint32_t x = 0; x < width; x++) {
                uint32_t px = fb[y * width + x] & 0x00FFFFFFu;
                if (px != prev) {
                    unsigned r = px & 0xFFu;
                    unsigned g = (px >> 8u) & 0xFFu;
                    unsigned b = (px >> 16u) & 0xFFu;
                    printf("\x1b[48;2;%u;%u;%um", r, g, b);
                    prev = px;
                }
                putchar(' ');
            }
            printf("\x1b[0m\n");
        }
        fflush(stdout);
    }

    [fbBuf release];
    [pso release];
    return rc;
}

int
main(int argc, const char **argv)
{
    NSAutoreleasePool *pool = [[NSAutoreleasePool alloc] init];

    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) {
        fprintf(stderr,
                "metal-demo: no Metal device available (requires WebGPU in HTTPS or localhost)\n");
        [pool drain];
        return 1;
    }

    MTLSize maxTg = [device maxThreadsPerThreadgroup];
    printf("MTLDevice: %s (unified=%s, maxThreads=%lux%lux%lu)\n",
           [[device name] UTF8String],
           [device hasUnifiedMemory] ? "yes" : "no",
           (unsigned long)maxTg.width,
           (unsigned long)maxTg.height,
           (unsigned long)maxTg.depth);
    fflush(stdout);

    NSString *libPath = (argc > 1 && argv[1][0] != '\0')
        ? [NSString stringWithUTF8String:argv[1]]
        : @"/usr/local/share/kido/demo.metallib";

    NSData *raw = [NSData dataWithContentsOfFile:libPath];
    if (!raw || [raw length] == 0) {
        fprintf(stderr, "metal-demo: failed to read %s\n", [libPath UTF8String]);
        [device release];
        [pool drain];
        return 1;
    }

    dispatch_data_t dd = dispatch_data_create(
        [raw bytes], [raw length], NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    NSError *err = nil;
    id<MTLLibrary> lib = [device newLibraryWithData:dd error:&err];
    dispatch_release(dd);
    if (!lib) {
        fprintf(stderr, "metal-demo: newLibraryWithData failed: %s\n",
                err ? [[err localizedDescription] UTF8String] : "unknown");
        [device release];
        [pool drain];
        return 1;
    }

    id<MTLCommandQueue> queue = [device newCommandQueue];
    if (!queue) {
        fprintf(stderr, "metal-demo: newCommandQueue failed\n");
        [lib release];
        [device release];
        [pool drain];
        return 1;
    }

    int rc = 0;
    if (runMatmul(device, queue, lib) != 0) {
        rc = 1;
    }
    if (rc == 0 && runMandelbrot(device, queue, lib) != 0) {
        rc = 1;
    }

    [queue release];
    [lib release];
    [device release];
    [pool drain];
    return rc;
}
