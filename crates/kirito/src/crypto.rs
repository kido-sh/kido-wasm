//! Compact module-local WebAssembly helpers for ARMv8 Crypto (`SHA256*`) and `CRC32*`.
//!
//! Emitted into a compiled page module only when the page CFG actually contains matching
//! instructions, keeping non-crypto pages zero-overhead.

use crate::wasm_emit::{BlockType, FuncBuilder, ValType};

/// Emit a compact internal ARMv8 CRC32 / CRC32C helper `(acc: i32, data: i64, nbits: i32, poly: i32) -> i32`.
pub(crate) fn build_crc32_helper() -> Vec<u8> {
    let mut fb = FuncBuilder::new(4);
    // params: 0=acc(i32), 1=data(i64), 2=nbits(i32), 3=poly(i32)
    let l_bit = fb.add_local(ValType::I32);
    fb.loop_(BlockType::Void);
    // l_bit = (acc ^ (data as i32)) & 1
    fb.local_get(0);
    fb.local_get(1);
    fb.i32_wrap_i64();
    fb.i32_xor();
    fb.i32_const(1);
    fb.i32_and();
    fb.local_set(l_bit);
    // acc = (acc >>u 1) ^ (if l_bit != 0 { poly } else { 0 })
    fb.local_get(0);
    fb.i32_const(1);
    fb.i32_shr_u();
    fb.local_get(3);
    fb.i32_const(0);
    fb.local_get(l_bit);
    fb.select();
    fb.i32_xor();
    fb.local_set(0);
    // data >>= 1
    fb.local_get(1);
    fb.i64_const(1);
    fb.i64_shr_u();
    fb.local_set(1);
    // nbits -= 1; br_if 0 (nbits > 0)
    fb.local_get(2);
    fb.i32_const(1);
    fb.i32_sub();
    fb.local_tee(2);
    fb.br_if(0);
    fb.end();
    fb.local_get(0);
    fb.finish_body()
}

/// Emit `sha256_hash_4rounds(abcd: v128, efgh: v128, wk: v128, part1: i32) -> v128`.
/// Shared by both `SHA256H` (`part1 = 1`) and `SHA256H2` (`part1 = 0`).
pub(crate) fn build_sha256h_helper() -> Vec<u8> {
    let mut fb = FuncBuilder::new(4);
    // params: 0=abcd(v128), 1=efgh(v128), 2=wk(v128), 3=part1(i32)
    let mut s = [0u32; 8];
    for slot in &mut s {
        *slot = fb.add_local(ValType::I32);
    }
    let l_t1 = fb.add_local(ValType::I32);

    // Unpack a,b,c,d from abcd and e,f,g,h from efgh.
    for lane in 0..4u8 {
        fb.local_get(0);
        fb.i32x4_extract_lane(lane);
        fb.local_set(s[lane as usize]);
    }
    for lane in 0..4u8 {
        fb.local_get(1);
        fb.i32x4_extract_lane(lane);
        fb.local_set(s[4 + lane as usize]);
    }

    // 4 unrolled SHA-256 rounds with zero-copy compile-time register rotation.
    for round in 0..4u8 {
        let [a, b, c, d, e, f, g, h] = s;

        // t1 = h + (rotr(e,6) ^ rotr(e,11) ^ rotr(e,25)) + (((f ^ g) & e) ^ g) + wk[round]
        fb.local_get(h);

        fb.local_get(e);
        fb.i32_const(6);
        fb.i32_rotr();
        fb.local_get(e);
        fb.i32_const(11);
        fb.i32_rotr();
        fb.i32_xor();
        fb.local_get(e);
        fb.i32_const(25);
        fb.i32_rotr();
        fb.i32_xor();
        fb.i32_add();

        fb.local_get(f);
        fb.local_get(g);
        fb.i32_xor();
        fb.local_get(e);
        fb.i32_and();
        fb.local_get(g);
        fb.i32_xor();
        fb.i32_add();

        fb.local_get(2);
        fb.i32x4_extract_lane(round);
        fb.i32_add();
        fb.local_tee(l_t1);

        // d = d + t1 (becomes next round's `e`)
        fb.local_get(d);
        fb.i32_add();
        fb.local_set(d);

        // h = t1 + (rotr(a,2) ^ rotr(a,13) ^ rotr(a,22)) + ((a & b) | ((a | b) & c)) (becomes next `a`)
        fb.local_get(l_t1);

        fb.local_get(a);
        fb.i32_const(2);
        fb.i32_rotr();
        fb.local_get(a);
        fb.i32_const(13);
        fb.i32_rotr();
        fb.i32_xor();
        fb.local_get(a);
        fb.i32_const(22);
        fb.i32_rotr();
        fb.i32_xor();
        fb.i32_add();

        fb.local_get(a);
        fb.local_get(b);
        fb.i32_and();
        fb.local_get(a);
        fb.local_get(b);
        fb.i32_or();
        fb.local_get(c);
        fb.i32_and();
        fb.i32_or();
        fb.i32_add();
        fb.local_set(h);

        // Rotate state window: (a,b,c,d,e,f,g,h) <- (h,a,b,c,d,e,f,g)
        s = [h, a, b, c, d, e, f, g];
    }

    // Pack either [a,b,c,d] (`part1 != 0`) or [e,f,g,h] (`part1 == 0`) into v128.
    fb.local_get(3);
    fb.if_(BlockType::V128);
    fb.local_get(s[0]);
    fb.i32x4_splat();
    fb.local_get(s[1]);
    fb.i32x4_replace_lane(1);
    fb.local_get(s[2]);
    fb.i32x4_replace_lane(2);
    fb.local_get(s[3]);
    fb.i32x4_replace_lane(3);
    fb.else_();
    fb.local_get(s[4]);
    fb.i32x4_splat();
    fb.local_get(s[5]);
    fb.i32x4_replace_lane(1);
    fb.local_get(s[6]);
    fb.i32x4_replace_lane(2);
    fb.local_get(s[7]);
    fb.i32x4_replace_lane(3);
    fb.end();

    fb.finish_body()
}

/// Emit `sha256_su0(vd: v128, vn: v128) -> v128` using pure 4-lane SIMD128.
pub(crate) fn build_sha256su0_helper() -> Vec<u8> {
    let mut fb = FuncBuilder::new(2);
    // params: 0=vd(v128), 1=vn(v128)
    let l_w = fb.add_local(ValType::V128);

    // w = [vd[1], vd[2], vd[3], vn[0]]
    fb.local_get(0);
    fb.local_get(1);
    fb.i8x16_shuffle([4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]);
    fb.local_set(l_w);

    // vd + (rotr(w, 7) ^ rotr(w, 18) ^ (w >>u 3))
    fb.local_get(0);

    // rotr(w, 7) = (w >>u 7) | (w << 25)
    fb.local_get(l_w);
    fb.i32_const(7);
    fb.i32x4_shr_u();
    fb.local_get(l_w);
    fb.i32_const(25);
    fb.i32x4_shl();
    fb.v128_or();

    // rotr(w, 18) = (w >>u 18) | (w << 14)
    fb.local_get(l_w);
    fb.i32_const(18);
    fb.i32x4_shr_u();
    fb.local_get(l_w);
    fb.i32_const(14);
    fb.i32x4_shl();
    fb.v128_or();
    fb.v128_xor();

    // w >>u 3
    fb.local_get(l_w);
    fb.i32_const(3);
    fb.i32x4_shr_u();
    fb.v128_xor();

    fb.i32x4_add();
    fb.finish_body()
}

/// Emit `sha256_su1(vd: v128, vn: v128, vm: v128) -> v128`.
pub(crate) fn build_sha256su1_helper() -> Vec<u8> {
    let mut fb = FuncBuilder::new(3);
    // params: 0=vd(v128), 1=vn(v128), 2=vm(v128)
    let l_t = fb.add_local(ValType::V128);
    let l_w = fb.add_local(ValType::I32);
    let l_r0 = fb.add_local(ValType::I32);
    let l_r1 = fb.add_local(ValType::I32);
    let l_r2 = fb.add_local(ValType::I32);

    // t = vd + [vn[1], vn[2], vn[3], vm[0]]
    fb.local_get(0);
    fb.local_get(1);
    fb.local_get(2);
    fb.i8x16_shuffle([4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]);
    fb.i32x4_add();
    fb.local_set(l_t);

    // Helper closure: push s1(l_w) = rotr(w, 17) ^ rotr(w, 19) ^ (w >>u 10)
    let emit_s1 = |fb: &mut FuncBuilder, w_loc: u32| {
        fb.local_get(w_loc);
        fb.i32_const(17);
        fb.i32_rotr();
        fb.local_get(w_loc);
        fb.i32_const(19);
        fb.i32_rotr();
        fb.i32_xor();
        fb.local_get(w_loc);
        fb.i32_const(10);
        fb.i32_shr_u();
        fb.i32_xor();
    };

    // r0 = t[0] + s1(vm[2])
    fb.local_get(2);
    fb.i32x4_extract_lane(2);
    fb.local_set(l_w);
    fb.local_get(l_t);
    fb.i32x4_extract_lane(0);
    emit_s1(&mut fb, l_w);
    fb.i32_add();
    fb.local_set(l_r0);

    // r1 = t[1] + s1(vm[3])
    fb.local_get(2);
    fb.i32x4_extract_lane(3);
    fb.local_set(l_w);
    fb.local_get(l_t);
    fb.i32x4_extract_lane(1);
    emit_s1(&mut fb, l_w);
    fb.i32_add();
    fb.local_set(l_r1);

    // r2 = t[2] + s1(r0)
    fb.local_get(l_t);
    fb.i32x4_extract_lane(2);
    emit_s1(&mut fb, l_r0);
    fb.i32_add();
    fb.local_set(l_r2);

    // r3 = t[3] + s1(r1) -> pack [r0, r1, r2, r3]
    fb.local_get(l_r0);
    fb.i32x4_splat();
    fb.local_get(l_r1);
    fb.i32x4_replace_lane(1);
    fb.local_get(l_r2);
    fb.i32x4_replace_lane(2);
    fb.local_get(l_t);
    fb.i32x4_extract_lane(3);
    emit_s1(&mut fb, l_r1);
    fb.i32_add();
    fb.i32x4_replace_lane(3);

    fb.finish_body()
}
