//! Minimal zero-dependency RGBA8888 to PNG encoder for UEFI `ramfb` framebuffer captures.

use std::fs;
use std::path::Path;

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if (crc & 1) != 0 {
                0xEDB8_8320 ^ (crc >> 1)
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65_521;
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &b in data {
        s1 = (s1 + b as u32) % MOD;
        s2 = (s2 + s1) % MOD;
    }
    (s2 << 16) | s1
}

fn push_chunk(out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    let crc_start = out.len();
    out.extend_from_slice(tag);
    out.extend_from_slice(payload);
    let crc = crc32(&out[crc_start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

/// Encode raw tightly-packed `RGBA8888` pixels (`width * height * 4`) into a valid PNG byte stream.
pub fn encode_rgba_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, String> {
    let row_bytes = (width as usize)
        .checked_mul(4)
        .ok_or_else(|| "PNG row size overflow".to_string())?;
    let expected = row_bytes
        .checked_mul(height as usize)
        .ok_or_else(|| "PNG buffer size overflow".to_string())?;
    if rgba.len() != expected || width == 0 || height == 0 {
        return Err(format!(
            "invalid RGBA buffer len {} for {width}x{height}",
            rgba.len()
        ));
    }

    let raw_len = (row_bytes + 1) * (height as usize);
    let mut raw = Vec::with_capacity(raw_len);
    for row in rgba.chunks_exact(row_bytes) {
        raw.push(0); // PNG filter type 0 (None)
        raw.extend_from_slice(row);
    }

    // Wrap raw scanlines in valid RFC 1950 zlib stream using stored deflate blocks (<= 65535B each).
    let max_blk = 65_535usize;
    let num_blks = raw.len().div_ceil(max_blk).max(1);
    let mut zlib = Vec::with_capacity(2 + raw.len() + num_blks * 5 + 4);
    zlib.push(0x78); // CMF: deflate, 32 KiB window
    zlib.push(0x01); // FLG: no preset dict, FCHECK valid for 0x7801 % 31 == 0
    let mut pos = 0usize;
    while pos < raw.len() {
        let take = (raw.len() - pos).min(max_blk);
        let is_final = pos + take >= raw.len();
        zlib.push(u8::from(is_final));
        let len16 = take as u16;
        zlib.extend_from_slice(&len16.to_le_bytes());
        zlib.extend_from_slice(&(!len16).to_le_bytes());
        zlib.extend_from_slice(&raw[pos..pos + take]);
        pos += take;
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut png = Vec::with_capacity(64 + zlib.len());
    png.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 6; // color type RGBA
    ihdr[10] = 0; // compression
    ihdr[11] = 0; // filter
    ihdr[12] = 0; // interlace
    push_chunk(&mut png, b"IHDR", &ihdr);
    push_chunk(&mut png, b"IDAT", &zlib);
    push_chunk(&mut png, b"IEND", &[]);
    Ok(png)
}

/// Write an RGBA framebuffer to `path` as PNG and return the fraction of non-black pixels.
pub fn write_rgba_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<f64, String> {
    let png = encode_rgba_png(width, height, rgba)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create '{}': {e}", parent.display()))?;
        }
    }
    fs::write(path, &png).map_err(|e| format!("write PNG '{}': {e}", path.display()))?;
    let total = (width as u64).saturating_mul(height as u64).max(1);
    let non_black = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] != 0 || px[1] != 0 || px[2] != 0)
        .count() as u64;
    Ok(non_black as f64 / total as f64)
}
