#!/usr/bin/env bash
# Copyright (c) 2026 The kido authors
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT_DIR="${1:-${SCRIPT_DIR}/build}"
mkdir -p "${OUT_DIR}"

if ! xcrun -sdk macosx -f metal >/dev/null 2>&1; then
  if [[ -d "/Applications/Xcode.app/Contents/Developer" ]]; then
    export DEVELOPER_DIR="/Applications/Xcode.app/Contents/Developer"
  fi
fi

echo "[metal-demo] compiling demo.metal -> demo.metallib..."
if xcrun -sdk macosx metal -c "${SCRIPT_DIR}/demo.metal" -o "${OUT_DIR}/demo.air" 2>/dev/null; then
  xcrun -sdk macosx metallib "${OUT_DIR}/demo.air" -o "${OUT_DIR}/demo.metallib"
  rm -f "${OUT_DIR}/demo.air"
else
  rm -f "${OUT_DIR}/demo.air"
  TMP_HELPER="$(mktemp -d)"
  trap 'rm -rf "${TMP_HELPER}"' EXIT
  cat > "${TMP_HELPER}/compile_metallib.m" <<'OBJC'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>

@interface NSObject (KidoMetalLibData)
- (NSData *)libraryDataContents;
@end

int main(int argc, const char **argv) {
    @autoreleasepool {
        if (argc != 3) {
            fprintf(stderr, "usage: compile_metallib <in.metal> <out.metallib>\n");
            return 2;
        }
        NSString *inPath = [NSString stringWithUTF8String:argv[1]];
        NSString *outPath = [NSString stringWithUTF8String:argv[2]];
        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:inPath
                                                  encoding:NSUTF8StringEncoding
                                                     error:&err];
        if (!src) {
            fprintf(stderr, "read failed: %s\n", [[err localizedDescription] UTF8String]);
            return 1;
        }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "no Metal device available on host\n");
            return 1;
        }
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "Metal compile failed: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
            return 1;
        }
        if (![lib respondsToSelector:@selector(libraryDataContents)]) {
            fprintf(stderr, "MTLLibrary missing libraryDataContents\n");
            return 1;
        }
        NSData *data = [(id)lib libraryDataContents];
        if (!data || [data length] < 4) {
            fprintf(stderr, "empty metallib output\n");
            return 1;
        }
        if (![data writeToFile:outPath atomically:YES]) {
            fprintf(stderr, "failed writing %s\n", argv[2]);
            return 1;
        }
        return 0;
    }
}
OBJC
  xcrun -sdk macosx clang -fobjc-arc -O2 "${TMP_HELPER}/compile_metallib.m" \
    -framework Foundation -framework Metal -o "${TMP_HELPER}/compile_metallib"
  "${TMP_HELPER}/compile_metallib" "${SCRIPT_DIR}/demo.metal" "${OUT_DIR}/demo.metallib"
fi

echo "[metal-demo] compiling metal_demo.m -> arm64 Mach-O..."
xcrun -sdk macosx clang \
  -arch arm64 \
  -mcpu=apple-a10 \
  -mmacosx-version-min=15.0 \
  -O2 \
  -Wall -Wextra \
  -fno-objc-arc \
  "${SCRIPT_DIR}/metal_demo.m" \
  -framework Foundation \
  -framework Metal \
  -o "${OUT_DIR}/metal-demo"

chmod 0755 "${OUT_DIR}/metal-demo"
ls -lh "${OUT_DIR}/metal-demo" "${OUT_DIR}/demo.metallib"
