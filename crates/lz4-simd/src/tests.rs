use crate::chunk_codec::{
    decode_packed_ram_chunk, decode_ram_chunk_into, encode_ram_chunk_into,
    max_compressed_chunk_len, CHUNK_CODEC_LZ4, CHUNK_CODEC_RAW, CHUNK_CODEC_ZERO, PAGE_SIZE,
};
use crate::crc32_util::{crc32_bytes, crc32_combine};
use crate::simd_scan::{is_zero_page_4k, is_zero_slice, scan_pages_bitmap};
use crate::wasm_ffi::{codec_finalize_packed_chunk, codec_scan_strip_pack};

fn fill_prng(buf: &mut [u8], mut seed: u64) {
    for b in buf.iter_mut() {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        *b = (seed >> 24) as u8;
    }
}

#[test]
fn zero_scanner_exact_across_all_offsets_sizes_and_misaligned_tails() {
    assert!(is_zero_slice(&[]));
    assert!(is_zero_slice(&[0]));
    assert!(!is_zero_slice(&[1]));

    // Every single byte offset inside a 4 KiB page.
    let mut page = [0u8; PAGE_SIZE];
    assert!(is_zero_page_4k(&page));
    for off in [0, 1, 7, 8, 15, 16, 31, 32, 47, 48, 63, 64, 127, 128, 2048, 4094, 4095] {
        page[off] = 0x80;
        assert!(!is_zero_page_4k(&page), "failed to detect non-zero byte at offset {off}");
        assert!(!is_zero_slice(&page), "slice scan failed at offset {off}");
        page[off] = 0;
        assert!(is_zero_page_4k(&page));
    }

    // 64 KiB and 256 KiB pages with single non-zero byte at boundary offsets.
    for size in [65_536usize, 262_144usize] {
        let mut big = vec![0u8; size];
        assert!(is_zero_slice(&big));
        for off in [0, 15, 16, 63, 64, 4095, 4096, size / 2, size - 17, size - 16, size - 1] {
            big[off] = 1;
            assert!(!is_zero_slice(&big), "size={size} off={off}");
            big[off] = 0;
        }
        assert!(is_zero_slice(&big));
    }

    // Misaligned slice starts & non-multiple-of-16 tails.
    let mut raw = [0u8; 197];
    for start in 0..19 {
        for len in [0, 1, 3, 7, 15, 16, 17, 31, 32, 63, 64, 65, 127, 129] {
            if start + len > raw.len() {
                continue;
            }
            assert!(is_zero_slice(&raw[start..start + len]));
            if len > 0 {
                for rel in [0, len / 2, len - 1] {
                    raw[start + rel] = 0x01;
                    assert!(
                        !is_zero_slice(&raw[start..start + len]),
                        "start={start} len={len} rel={rel}"
                    );
                    raw[start + rel] = 0;
                }
            }
        }
    }
}

#[test]
fn scan_pages_bitmap_marks_exact_pages() {
    let mut ram = vec![0u8; 19 * PAGE_SIZE];
    let nonzero = [0usize, 1, 7, 8, 15, 18];
    for &p in &nonzero {
        ram[p * PAGE_SIZE + (p * 137) % PAGE_SIZE] = (p as u8) + 1;
    }
    let mut bitmap = vec![0xffu8; 3];
    let (total, present) = scan_pages_bitmap(&ram, &mut bitmap).expect("scan succeeds");
    assert_eq!(total, 19);
    assert_eq!(present, nonzero.len());
    for p in 0..19 {
        let bit = (bitmap[p / 8] & (1u8 << (p % 8))) != 0;
        assert_eq!(bit, nonzero.contains(&p), "page {p}");
    }
    assert_eq!(bitmap[2] & !0x07, 0, "padding bits must be zero");
}

#[test]
fn crc32_combine_matches_single_pass_across_splits() {
    let mut data = vec![0u8; 131_077];
    fill_prng(&mut data, 0x9e37_79b9_7f4a_7c15);
    let full = crc32_bytes(&data);

    for split in [0usize, 1, 7, 64, 4096, 65_536, data.len() - 1, data.len()] {
        let c1 = crc32_bytes(&data[..split]);
        let c2 = crc32_bytes(&data[split..]);
        let combined = crc32_combine(c1, c2, (data.len() - split) as u64);
        assert_eq!(combined, full, "mismatch at split={split}");
    }

    // Multi-piece combine matching 4-worker streaming chunks.
    let cuts = [0usize, 13, 4096, 4096, 37_777, 99_999, data.len()];
    let mut acc = 0u32;
    for w in cuts.windows(2) {
        let part = &data[w[0]..w[1]];
        acc = crc32_combine(acc, crc32_bytes(part), part.len() as u64);
    }
    assert_eq!(acc, full);
}

#[test]
fn chunk_codec_roundtrips_zero_sparse_compressible_and_incompressible_ram() {
    let chunk_pages = 32usize;
    let chunk_bytes = chunk_pages * PAGE_SIZE;
    let max_out = max_compressed_chunk_len(chunk_pages);
    let mut out = vec![0u8; max_out];
    let mut scratch = vec![0u8; chunk_bytes];

    // 1. All-zero chunk skips LZ4 completely.
    let zero_ram = vec![0u8; chunk_bytes];
    let res_zero = encode_ram_chunk_into(&zero_ram, &mut out, &mut scratch).expect("encode zero");
    assert_eq!(res_zero.codec, CHUNK_CODEC_ZERO);
    assert_eq!(res_zero.present_pages, 0);
    assert_eq!(res_zero.stored_len, 0);

    // Restoring zero chunk onto reused dirty RAM must zero dirty pages.
    let mut reused = vec![0xabu8; chunk_bytes];
    decode_ram_chunk_into(
        &[],
        res_zero.codec,
        res_zero.present_pages,
        res_zero.raw_crc32,
        res_zero.stored_crc32,
        true,
        &mut reused,
        &mut scratch,
    )
    .expect("decode zero into reused");
    assert!(is_zero_slice(&reused));

    // 2. Sparse compressible chunk uses LZ4 block.
    let mut sparse = vec![0u8; chunk_bytes];
    sparse[0..PAGE_SIZE].fill(0x55);
    sparse[7 * PAGE_SIZE + 4095] = 0x11;
    sparse[31 * PAGE_SIZE..31 * PAGE_SIZE + 512].fill(0x77);
    let res_lz4 = encode_ram_chunk_into(&sparse, &mut out, &mut scratch).expect("encode sparse");
    assert_eq!(res_lz4.codec, CHUNK_CODEC_LZ4);
    assert_eq!(res_lz4.present_pages, 3);
    assert!(res_lz4.stored_len < 3 * PAGE_SIZE);

    let mut fresh_dst = vec![0u8; chunk_bytes];
    decode_ram_chunk_into(
        &out[..res_lz4.stored_len],
        res_lz4.codec,
        res_lz4.present_pages,
        res_lz4.raw_crc32,
        res_lz4.stored_crc32,
        false,
        &mut fresh_dst,
        &mut scratch,
    )
    .expect("decode sparse fresh");
    assert_eq!(fresh_dst, sparse);

    let mut dirty_dst = vec![0xeeu8; chunk_bytes];
    decode_ram_chunk_into(
        &out[..res_lz4.stored_len],
        res_lz4.codec,
        res_lz4.present_pages,
        res_lz4.raw_crc32,
        res_lz4.stored_crc32,
        true,
        &mut dirty_dst,
        &mut scratch,
    )
    .expect("decode sparse reused");
    assert_eq!(dirty_dst, sparse);

    // 3. Incompressible pseudo-random chunk falls back cleanly to RAW with zero expansion.
    let mut rnd = vec![0u8; chunk_bytes];
    fill_prng(&mut rnd, 0xdead_beef_cafe_babe);
    let res_raw = encode_ram_chunk_into(&rnd, &mut out, &mut scratch).expect("encode random");
    assert_eq!(res_raw.codec, CHUNK_CODEC_RAW);
    assert_eq!(res_raw.present_pages, chunk_pages as u16);
    assert_eq!(res_raw.stored_len, res_raw.bitmap_len + chunk_bytes);

    let mut rnd_dst = vec![0u8; chunk_bytes];
    decode_ram_chunk_into(
        &out[..res_raw.stored_len],
        res_raw.codec,
        res_raw.present_pages,
        res_raw.raw_crc32,
        res_raw.stored_crc32,
        false,
        &mut rnd_dst,
        &mut scratch,
    )
    .expect("decode random");
    assert_eq!(rnd_dst, rnd);
}

#[test]
fn strip_pack_ffi_matches_oneshot_chunk_codec_bit_for_bit() {
    let chunk_pages = 32usize;
    let chunk_bytes = chunk_pages * PAGE_SIZE;
    let mut ram = vec![0u8; chunk_bytes];
    ram[2 * PAGE_SIZE..2 * PAGE_SIZE + 256].fill(0x33);
    ram[17 * PAGE_SIZE + 15] = 0x99;
    fill_prng(&mut ram[30 * PAGE_SIZE..31 * PAGE_SIZE], 0x1234_5678_9abc_def0);

    let max_out = max_compressed_chunk_len(chunk_pages);
    let mut ref_out = vec![0u8; max_out];
    let mut ref_scratch = vec![0u8; chunk_bytes];
    let ref_res =
        encode_ram_chunk_into(&ram, &mut ref_out, &mut ref_scratch).expect("ref encode");

    let bitmap_len = chunk_pages.div_ceil(8);
    let mut strip_out = vec![0u8; max_out];
    let mut strip_pack = vec![0u8; chunk_bytes];
    strip_out[..bitmap_len].fill(0);
    let mut present = 0i32;
    let strip_bytes = 8 * PAGE_SIZE;
    for s in 0..(chunk_pages / 8) {
        let start = s * strip_bytes;
        present = unsafe {
            codec_scan_strip_pack(
                ram[start..start + strip_bytes].as_ptr(),
                strip_bytes,
                (s * 8) as u32,
                chunk_pages as u32,
                strip_out.as_mut_ptr(),
                bitmap_len,
                strip_pack.as_mut_ptr(),
                strip_pack.len(),
                present as u32,
            )
        };
        assert!(present >= 0);
    }
    let mut meta = [0u32; 6];
    let rc = unsafe {
        codec_finalize_packed_chunk(
            chunk_pages as u32,
            present as u32,
            strip_pack.as_ptr(),
            (present as usize) * PAGE_SIZE,
            strip_out.as_mut_ptr(),
            strip_out.len(),
            meta.as_mut_ptr(),
        )
    };
    assert_eq!(rc, 0);
    assert_eq!(meta[0], ref_res.codec as u32);
    assert_eq!(meta[1], ref_res.present_pages as u32);
    assert_eq!(meta[2], ref_res.bitmap_len as u32);
    assert_eq!(meta[3], ref_res.stored_len as u32);
    assert_eq!(meta[4], ref_res.raw_crc32);
    assert_eq!(meta[5], ref_res.stored_crc32);
    assert_eq!(
        &strip_out[..ref_res.stored_len],
        &ref_out[..ref_res.stored_len]
    );
}

#[test]
fn chunk_decoder_rejects_corrupted_crc_padding_popcount_and_truncated_lz4() {
    let chunk_pages = 19usize; // non-multiple of 8 so padding bits exist
    let chunk_bytes = chunk_pages * PAGE_SIZE;
    let mut ram = vec![0u8; chunk_bytes];
    ram[0..PAGE_SIZE].fill(0x42);
    ram[18 * PAGE_SIZE + 7] = 0x99;

    let mut out = vec![0u8; max_compressed_chunk_len(chunk_pages)];
    let mut scratch = vec![0u8; chunk_bytes];
    let res = encode_ram_chunk_into(&ram, &mut out, &mut scratch).expect("encode");
    let valid_stored = out[..res.stored_len].to_vec();

    let mut bmp = vec![0u8; 4];
    let mut packed = vec![0u8; chunk_bytes];

    // Flipped stored byte triggers stored CRC mismatch.
    let mut bad_crc = valid_stored.clone();
    bad_crc[res.stored_len - 1] ^= 0x01;
    assert!(decode_packed_ram_chunk(
        &bad_crc,
        chunk_pages,
        res.codec,
        res.present_pages,
        res.raw_crc32,
        res.stored_crc32,
        &mut bmp,
        &mut packed,
    )
    .is_err());

    // Wrong raw CRC32 fails even when stored CRC32 is recomputed.
    assert!(decode_packed_ram_chunk(
        &valid_stored,
        chunk_pages,
        res.codec,
        res.present_pages,
        res.raw_crc32 ^ 1,
        res.stored_crc32,
        &mut bmp,
        &mut packed,
    )
    .is_err());

    // Non-zero bitmap padding bits fail even with matching stored CRC32.
    let mut bad_pad = valid_stored.clone();
    bad_pad[2] |= 0x80;
    let pad_crc = crc32_bytes(&bad_pad);
    assert!(decode_packed_ram_chunk(
        &bad_pad,
        chunk_pages,
        res.codec,
        res.present_pages,
        res.raw_crc32,
        pad_crc,
        &mut bmp,
        &mut packed,
    )
    .is_err());

    // Popcount mismatch fails even with matching stored CRC32.
    assert!(decode_packed_ram_chunk(
        &valid_stored,
        chunk_pages,
        res.codec,
        res.present_pages + 1,
        res.raw_crc32,
        res.stored_crc32,
        &mut bmp,
        &mut packed,
    )
    .is_err());

    // Truncated LZ4 payload fails even with matching stored CRC32.
    let trunc = &valid_stored[..res.bitmap_len + 1];
    let trunc_crc = crc32_bytes(trunc);
    assert!(decode_packed_ram_chunk(
        trunc,
        chunk_pages,
        res.codec,
        res.present_pages,
        res.raw_crc32,
        trunc_crc,
        &mut bmp,
        &mut packed,
    )
    .is_err());

    // Invalid zero-chunk with non-zero stored bytes or CRC fails.
    assert!(decode_packed_ram_chunk(
        &[0u8],
        chunk_pages,
        CHUNK_CODEC_ZERO,
        0,
        0,
        0,
        &mut bmp,
        &mut packed,
    )
    .is_err());
}
