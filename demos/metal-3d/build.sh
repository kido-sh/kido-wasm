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

METALLIB_PATH="${SCRIPT_DIR}/demo3d.metallib"
HEADER_PATH="${OUT_DIR}/demo3d_metallib.h"

echo "[metal-3d] compiling shaders.metal -> demo3d.metallib..."
if xcrun -sdk macosx metal -c "${SCRIPT_DIR}/shaders.metal" -o "${OUT_DIR}/demo3d.air" 2>/dev/null \
   && xcrun -sdk macosx metallib "${OUT_DIR}/demo3d.air" -o "${METALLIB_PATH}" 2>/dev/null; then
  rm -f "${OUT_DIR}/demo3d.air"
else
  rm -f "${OUT_DIR}/demo3d.air"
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
  "${TMP_HELPER}/compile_metallib" "${SCRIPT_DIR}/shaders.metal" "${METALLIB_PATH}"
fi

echo "[metal-3d] generating embedded header demo3d_metallib.h..."
python3 - "${METALLIB_PATH}" "${HEADER_PATH}" <<'PY'
import sys
src_path, hdr_path = sys.argv[1], sys.argv[2]
data = open(src_path, "rb").read()
lines = [
    "/* Generated from demo3d.metallib by demos/metal-3d/build.sh. */",
    "#pragma once",
    "#include <stddef.h>",
    "",
    f"static const unsigned char kDemo3DMetallibBytes[{len(data)}] = {{",
]
for off in range(0, len(data), 16):
    chunk = data[off : off + 16]
    hexes = ", ".join(f"0x{b:02x}" for b in chunk)
    lines.append(f"    {hexes},")
lines.append("};")
lines.append(f"static const size_t kDemo3DMetallibLen = {len(data)}u;")
lines.append("")
with open(hdr_path, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
PY

echo "[metal-3d] compiling main.m -> arm64 Mach-O kido-metal-3d..."
xcrun -sdk macosx clang \
  -arch arm64 \
  -mcpu=apple-a10 \
  -mmacosx-version-min=15.0 \
  -O2 \
  -Wall -Wextra \
  -fno-objc-arc \
  -fblocks \
  -I"${OUT_DIR}" \
  -I"${SCRIPT_DIR}" \
  "${SCRIPT_DIR}/main.m" \
  -framework Foundation \
  -framework Metal \
  -framework QuartzCore \
  -o "${OUT_DIR}/kido-metal-3d"

chmod 0755 "${OUT_DIR}/kido-metal-3d"
ls -lh "${OUT_DIR}/kido-metal-3d" "${METALLIB_PATH}"
