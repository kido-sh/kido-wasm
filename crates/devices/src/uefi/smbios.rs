//! SMBIOS 3.0 (`_SM3_`) table generator exposed via QEMU `fw_cfg` for EDK2 `SmbiosPlatformDxe`.
//!
//! Populates `etc/smbios/smbios-anchor` and `etc/smbios/smbios-tables` so ARM64 UEFI guests
//! (including Windows 11 `Settings > System > About` and `Task Manager`) report accurate system,
//! memory, core-count, and dynamic browser-branded processor metadata.

pub const SMBIOS_ANCHOR_FILE: &str = "etc/smbios/smbios-anchor";
pub const SMBIOS_TABLES_FILE: &str = "etc/smbios/smbios-tables";
pub const DEFAULT_PROCESSOR_NAME: &str = "Kido ARM64 Virtual CPU";

const SMBIOS_ANCHOR_LEN: usize = 24;
const SMBIOS_MAJOR_VERSION: u8 = 3;
const SMBIOS_MINOR_VERSION: u8 = 0;
const SMBIOS_DOC_REV: u8 = 0;
const SMBIOS_ENTRY_POINT_REV_30: u8 = 0x01;
const DEFAULT_CPU_CLOCK_MHZ: u16 = 3072;
const MAX_PROCESSOR_NAME_LEN: usize = 128;

const HANDLE_BIOS: u16 = 0x0000;
const HANDLE_SYSTEM: u16 = 0x0100;
const HANDLE_CHASSIS: u16 = 0x0300;
const HANDLE_PROCESSOR: u16 = 0x0400;
const HANDLE_MEM_ARRAY: u16 = 0x1000;
const HANDLE_MEM_DEVICE: u16 = 0x1100;
const HANDLE_MEM_MAPPED: u16 = 0x1300;
const HANDLE_END_OF_TABLE: u16 = 0x7F00;

/// Hardware and identity parameters for SMBIOS 3.0 synthesis.
pub struct SmbiosConfig<'a> {
    pub ram_base: u64,
    pub ram_size: u64,
    pub num_vcpus: u32,
    pub processor_name: Option<&'a str>,
}

/// Generated `fw_cfg` payloads for `etc/smbios/smbios-anchor` and `etc/smbios/smbios-tables`.
pub struct SmbiosBlobs {
    pub anchor: Vec<u8>,
    pub tables: Vec<u8>,
}

/// Sanitize a dynamic SMBIOS ASCII string: retain printable ASCII (`0x20..=0x7E`),
/// trim leading/trailing spaces, clamp length, and fall back when empty.
pub fn sanitize_smbios_string(raw: Option<&str>, fallback: &str) -> String {
    let Some(input) = raw else {
        return fallback.to_string();
    };
    let mut cleaned = String::with_capacity(input.len().min(MAX_PROCESSOR_NAME_LEN));
    for b in input.bytes() {
        if (0x20..=0x7E).contains(&b) {
            cleaned.push(b as char);
            if cleaned.len() >= MAX_PROCESSOR_NAME_LEN {
                break;
            }
        }
    }
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        fallback.to_string()
    } else {
        trimmed.to_string()
    }
}

fn append_structure(out: &mut Vec<u8>, formatted: &[u8], strings: &[&str]) {
    out.extend_from_slice(formatted);
    if strings.is_empty() {
        out.extend_from_slice(&[0u8, 0u8]);
        return;
    }
    for s in strings {
        out.extend_from_slice(s.as_bytes());
        out.push(0);
    }
    out.push(0);
}

fn write_u16(buf: &mut [u8], off: usize, val: u16) {
    buf[off..off + 2].copy_from_slice(&val.to_le_bytes());
}

fn write_u32(buf: &mut [u8], off: usize, val: u32) {
    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

fn write_u64(buf: &mut [u8], off: usize, val: u64) {
    buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
}

fn push_type0_bios(out: &mut Vec<u8>) {
    let mut t = [0u8; 0x18];
    t[0x00] = 0; // Type 0: BIOS Information
    t[0x01] = t.len() as u8;
    write_u16(&mut t, 0x02, HANDLE_BIOS);
    t[0x04] = 1; // Vendor
    t[0x05] = 2; // BIOS Version
    write_u16(&mut t, 0x06, 0x0000); // Starting Address Segment
    t[0x08] = 3; // BIOS Release Date
    t[0x09] = 0xFF; // BIOS ROM Size
    write_u64(&mut t, 0x0A, 1u64 << 3); // BIOS Characteristics Not Supported
    t[0x12] = 0x00; // Extension Byte 1
    t[0x13] = 0x18; // Extension Byte 2: UEFI supported (bit 3) | Virtual Machine (bit 4)
    t[0x14] = SMBIOS_MAJOR_VERSION;
    t[0x15] = SMBIOS_MINOR_VERSION;
    t[0x16] = 0xFF;
    t[0x17] = 0xFF;
    append_structure(out, &t, &["Kido", "Kido UEFI 3.0", "12/30/2026"]);
}

fn push_type1_system(out: &mut Vec<u8>) {
    let mut t = [0u8; 0x1B];
    t[0x00] = 1; // Type 1: System Information
    t[0x01] = t.len() as u8;
    write_u16(&mut t, 0x02, HANDLE_SYSTEM);
    t[0x04] = 1; // Manufacturer
    t[0x05] = 2; // Product Name
    t[0x06] = 3; // Version
    t[0x07] = 0; // Serial Number
    t[0x08..0x18].copy_from_slice(&[
        0x4B, 0x49, 0x44, 0x4F, 0x55, 0x45, 0x46, 0x49, 0x80, 0x01, 0x20, 0x26, 0x00, 0x00, 0x00,
        0x01,
    ]);
    t[0x18] = 0x06; // Wake-up Type: Power Switch
    t[0x19] = 0; // SKU Number
    t[0x1A] = 4; // Family
    append_structure(
        out,
        &t,
        &[
            "Kido",
            "Kido Wasm64 Browser VM",
            "1.0",
            "Kido Virtual Machine",
        ],
    );
}

fn push_type3_chassis(out: &mut Vec<u8>) {
    let mut t = [0u8; 0x16];
    t[0x00] = 3; // Type 3: System Enclosure / Chassis
    t[0x01] = t.len() as u8;
    write_u16(&mut t, 0x02, HANDLE_CHASSIS);
    t[0x04] = 1; // Manufacturer
    t[0x05] = 0x01; // Chassis Type: Other
    t[0x06] = 2; // Version
    t[0x09] = 0x03; // Boot-up State: Safe
    t[0x0A] = 0x03; // Power Supply State: Safe
    t[0x0B] = 0x03; // Thermal State: Safe
    t[0x0C] = 0x02; // Security Status: Unknown
    append_structure(out, &t, &["Kido", "1.0"]);
}

fn push_type4_processor(out: &mut Vec<u8>, num_vcpus: u32, processor_name: &str) {
    let vcpus_u16 = num_vcpus.clamp(1, u16::MAX as u32) as u16;
    let vcpus_u8 = vcpus_u16.min(255) as u8;
    let mut characteristics: u16 = 0x0004 | 0x0020; // 64-bit Capable | Execute Protection
    if vcpus_u16 > 1 {
        characteristics |= 0x0008; // Multi-Core
    }

    let mut t = [0u8; 0x30];
    t[0x00] = 4; // Type 4: Processor Information (SMBIOS 3.0)
    t[0x01] = t.len() as u8;
    write_u16(&mut t, 0x02, HANDLE_PROCESSOR);
    t[0x04] = 1; // Socket Designation
    t[0x05] = 0x03; // Processor Type: Central Processor
    t[0x06] = 0xFE; // Processor Family: see Processor Family 2
    t[0x07] = 2; // Processor Manufacturer
    // 0x08..0x10: Processor ID (0)
    t[0x10] = 3; // Processor Version (dynamic browser-branded CPU name)
    t[0x11] = 0x00; // Voltage
    write_u16(&mut t, 0x12, DEFAULT_CPU_CLOCK_MHZ); // External Clock (MHz)
    write_u16(&mut t, 0x14, DEFAULT_CPU_CLOCK_MHZ); // Max Speed (MHz)
    write_u16(&mut t, 0x16, DEFAULT_CPU_CLOCK_MHZ); // Current Speed (MHz)
    t[0x18] = 0x41; // Status: CPU Socket Populated (0x40) | CPU Enabled (0x01)
    t[0x19] = 0x01; // Processor Upgrade: Other
    write_u16(&mut t, 0x1A, 0xFFFF); // L1 Cache Handle: Not Provided
    write_u16(&mut t, 0x1C, 0xFFFF); // L2 Cache Handle: Not Provided
    write_u16(&mut t, 0x1E, 0xFFFF); // L3 Cache Handle: Not Provided
    t[0x23] = vcpus_u8; // Core Count
    t[0x24] = vcpus_u8; // Core Enabled
    t[0x25] = vcpus_u8; // Thread Count
    write_u16(&mut t, 0x26, characteristics);
    write_u16(&mut t, 0x28, 0x0101); // Processor Family 2: ARMv8
    write_u16(&mut t, 0x2A, vcpus_u16); // Core Count 2
    write_u16(&mut t, 0x2C, vcpus_u16); // Core Enabled 2
    write_u16(&mut t, 0x2E, vcpus_u16); // Thread Count 2
    append_structure(out, &t, &["CPU 0", "Kido", processor_name]);
}

fn push_type16_memory_array(out: &mut Vec<u8>, ram_size: u64) {
    let mut t = [0u8; 0x17];
    t[0x00] = 16; // Type 16: Physical Memory Array
    t[0x01] = t.len() as u8;
    write_u16(&mut t, 0x02, HANDLE_MEM_ARRAY);
    t[0x04] = 0x01; // Location: Other
    t[0x05] = 0x03; // Use: System Memory
    t[0x06] = 0x06; // Memory Error Correction: Multi-bit ECC
    let ram_kib = ram_size / 1024;
    if ram_kib < 0x8000_0000 {
        write_u32(&mut t, 0x07, ram_kib as u32);
        write_u64(&mut t, 0x0F, 0);
    } else {
        write_u32(&mut t, 0x07, 0x8000_0000);
        write_u64(&mut t, 0x0F, ram_size);
    }
    write_u16(&mut t, 0x0B, 0xFFFE); // Memory Error Info Handle: Not Provided
    write_u16(&mut t, 0x0D, 1); // Number of Memory Devices
    append_structure(out, &t, &[]);
}

fn push_type17_memory_device(out: &mut Vec<u8>, ram_size: u64) {
    let mut t = [0u8; 0x28];
    t[0x00] = 17; // Type 17: Memory Device
    t[0x01] = t.len() as u8;
    write_u16(&mut t, 0x02, HANDLE_MEM_DEVICE);
    write_u16(&mut t, 0x04, HANDLE_MEM_ARRAY);
    write_u16(&mut t, 0x06, 0xFFFE); // Memory Error Info Handle: Not Provided
    write_u16(&mut t, 0x08, 0xFFFF); // Total Width: Unknown
    write_u16(&mut t, 0x0A, 0xFFFF); // Data Width: Unknown
    let ram_mib = (ram_size / (1024 * 1024)).max(1);
    if ram_mib < 0x7FFF {
        write_u16(&mut t, 0x0C, ram_mib as u16);
        write_u32(&mut t, 0x1C, 0);
    } else {
        write_u16(&mut t, 0x0C, 0x7FFF);
        write_u32(&mut t, 0x1C, ram_mib.min(u32::MAX as u64) as u32);
    }
    t[0x0E] = 0x09; // Form Factor: DIMM
    t[0x0F] = 0x00; // Device Set
    t[0x10] = 1; // Device Locator
    t[0x12] = 0x07; // Memory Type: RAM
    write_u16(&mut t, 0x13, 0x0002); // Type Detail: Other
    t[0x17] = 2; // Manufacturer
    append_structure(out, &t, &["DIMM 0", "Kido"]);
}

fn push_type19_memory_mapped(out: &mut Vec<u8>, ram_base: u64, ram_size: u64) {
    let mut t = [0u8; 0x1F];
    t[0x00] = 19; // Type 19: Memory Array Mapped Address
    t[0x01] = t.len() as u8;
    write_u16(&mut t, 0x02, HANDLE_MEM_MAPPED);
    let end_byte = ram_base.saturating_add(ram_size.saturating_sub(1));
    let start_kib = ram_base >> 10;
    let end_kib = end_byte >> 10;
    if end_kib < u32::MAX as u64 {
        write_u32(&mut t, 0x04, start_kib as u32);
        write_u32(&mut t, 0x08, end_kib as u32);
        write_u64(&mut t, 0x0F, 0);
        write_u64(&mut t, 0x17, 0);
    } else {
        write_u32(&mut t, 0x04, u32::MAX);
        write_u32(&mut t, 0x08, u32::MAX);
        write_u64(&mut t, 0x0F, ram_base);
        write_u64(&mut t, 0x17, end_byte);
    }
    write_u16(&mut t, 0x0C, HANDLE_MEM_ARRAY);
    t[0x0E] = 1; // Partition Width
    append_structure(out, &t, &[]);
}

fn push_type127_end(out: &mut Vec<u8>) {
    let mut t = [0u8; 4];
    t[0x00] = 127; // Type 127: End-of-Table
    t[0x01] = t.len() as u8;
    write_u16(&mut t, 0x02, HANDLE_END_OF_TABLE);
    append_structure(out, &t, &[]);
}

fn build_smbios3_anchor(tables_len: u32) -> Vec<u8> {
    let mut anchor = vec![0u8; SMBIOS_ANCHOR_LEN];
    anchor[0x00..0x05].copy_from_slice(b"_SM3_");
    anchor[0x05] = 0; // Checksum placeholder
    anchor[0x06] = SMBIOS_ANCHOR_LEN as u8;
    anchor[0x07] = SMBIOS_MAJOR_VERSION;
    anchor[0x08] = SMBIOS_MINOR_VERSION;
    anchor[0x09] = SMBIOS_DOC_REV;
    anchor[0x0A] = SMBIOS_ENTRY_POINT_REV_30;
    anchor[0x0B] = 0;
    anchor[0x0C..0x10].copy_from_slice(&tables_len.to_le_bytes());
    // 0x10..0x18: TableAddress = 0 (populated by EDK2 SmbiosDxe)
    let sum = anchor.iter().fold(0u8, |acc, &b| acc.wrapping_add(b));
    anchor[0x05] = 0u8.wrapping_sub(sum);
    anchor
}

/// Build spec-compliant SMBIOS 3.0 `etc/smbios/smbios-anchor` and `etc/smbios/smbios-tables`
/// blobs for ARM64 UEFI guests.
pub fn build_smbios_blobs(cfg: &SmbiosConfig<'_>) -> SmbiosBlobs {
    let proc_name = sanitize_smbios_string(cfg.processor_name, DEFAULT_PROCESSOR_NAME);
    let mut tables = Vec::with_capacity(512);
    push_type0_bios(&mut tables);
    push_type1_system(&mut tables);
    push_type3_chassis(&mut tables);
    push_type4_processor(&mut tables, cfg.num_vcpus, &proc_name);
    push_type16_memory_array(&mut tables, cfg.ram_size);
    push_type17_memory_device(&mut tables, cfg.ram_size);
    push_type19_memory_mapped(&mut tables, cfg.ram_base, cfg.ram_size);
    push_type127_end(&mut tables);

    let anchor = build_smbios3_anchor(tables.len() as u32);
    SmbiosBlobs { anchor, tables }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct ParsedStructure {
        ty: u8,
        len: u8,
        formatted: Vec<u8>,
        strings: Vec<String>,
    }

    fn walk_structures(tables: &[u8]) -> Vec<ParsedStructure> {
        let mut out = Vec::new();
        let mut off = 0usize;
        while off < tables.len() {
            assert!(off + 4 <= tables.len());
            let ty = tables[off];
            let len = tables[off + 1] as usize;
            assert!(len >= 4 && off + len <= tables.len());
            let formatted = tables[off..off + len].to_vec();
            let mut cursor = off + len;
            let mut strings = Vec::new();
            if tables[cursor] == 0 {
                assert_eq!(tables[cursor + 1], 0);
                cursor += 2;
            } else {
                loop {
                    let start = cursor;
                    while tables[cursor] != 0 {
                        cursor += 1;
                    }
                    strings.push(std::str::from_utf8(&tables[start..cursor]).unwrap().to_string());
                    cursor += 1; // skip NUL terminator of string
                    if tables[cursor] == 0 {
                        cursor += 1; // skip final NUL terminator of structure
                        break;
                    }
                }
            }
            out.push(ParsedStructure {
                ty,
                len: len as u8,
                formatted,
                strings,
            });
            off = cursor;
        }
        out
    }

    #[test]
    fn smbios3_anchor_and_tables_match_spec() {
        let blobs = build_smbios_blobs(&SmbiosConfig {
            ram_base: 0x4000_0000,
            ram_size: 8192 * 1024 * 1024,
            num_vcpus: 8,
            processor_name: Some("Google Chrome 159 (Kido Wasm64)"),
        });

        assert_eq!(blobs.anchor.len(), 24);
        assert_eq!(&blobs.anchor[0..5], b"_SM3_");
        assert_eq!(blobs.anchor[6], 24);
        assert_eq!(blobs.anchor[7], 3);
        assert_eq!(blobs.anchor[8], 0);
        assert_eq!(blobs.anchor[10], 1);
        assert_eq!(
            blobs.anchor.iter().fold(0u8, |a, &b| a.wrapping_add(b)),
            0
        );
        let max_size = u32::from_le_bytes(blobs.anchor[12..16].try_into().unwrap());
        assert_eq!(max_size as usize, blobs.tables.len());

        let structs = walk_structures(&blobs.tables);
        let types: Vec<u8> = structs.iter().map(|s| s.ty).collect();
        assert_eq!(types, vec![0, 1, 3, 4, 16, 17, 19, 127]);

        // Verify Type 1 System Info
        let t1 = &structs[1];
        assert_eq!(t1.len, 0x1B);
        assert_eq!(t1.strings[0], "Kido");
        assert_eq!(t1.strings[1], "Kido Wasm64 Browser VM");

        // Verify Type 4 Processor Info
        let t4 = &structs[3];
        assert_eq!(t4.len, 0x30);
        assert_eq!(t4.formatted[0x05], 0x03);
        assert_eq!(t4.formatted[0x06], 0xFE);
        assert_eq!(t4.formatted[0x10], 3);
        assert_eq!(
            u16::from_le_bytes([t4.formatted[0x12], t4.formatted[0x13]]),
            3072
        );
        assert_eq!(
            u16::from_le_bytes([t4.formatted[0x14], t4.formatted[0x15]]),
            3072
        );
        assert_eq!(
            u16::from_le_bytes([t4.formatted[0x16], t4.formatted[0x17]]),
            3072
        );
        assert_eq!(t4.formatted[0x18], 0x41);
        assert_eq!(t4.formatted[0x23], 8);
        assert_eq!(t4.formatted[0x24], 8);
        assert_eq!(t4.formatted[0x25], 8);
        assert_eq!(
            u16::from_le_bytes([t4.formatted[0x28], t4.formatted[0x29]]),
            0x0101
        );
        assert_eq!(
            u16::from_le_bytes([t4.formatted[0x2A], t4.formatted[0x2B]]),
            8
        );
        assert_eq!(t4.strings[1], "Kido");
        assert_eq!(t4.strings[2], "Google Chrome 159 (Kido Wasm64)");

        // Verify Type 17 Memory Device (8192 MiB)
        let t17 = &structs[5];
        assert_eq!(t17.len, 0x28);
        assert_eq!(
            u16::from_le_bytes([t17.formatted[0x0C], t17.formatted[0x0D]]),
            8192
        );
    }

    #[test]
    fn sanitize_smbios_string_strips_control_bytes_and_falls_back() {
        assert_eq!(
            sanitize_smbios_string(None, DEFAULT_PROCESSOR_NAME),
            DEFAULT_PROCESSOR_NAME
        );
        assert_eq!(
            sanitize_smbios_string(Some("   \0\r\n "), DEFAULT_PROCESSOR_NAME),
            DEFAULT_PROCESSOR_NAME
        );
        assert_eq!(
            sanitize_smbios_string(Some("  Safari 26\0\n (Kido Wasm64)  "), DEFAULT_PROCESSOR_NAME),
            "Safari 26 (Kido Wasm64)"
        );
        let overlong = "A".repeat(256);
        assert_eq!(
            sanitize_smbios_string(Some(&overlong), DEFAULT_PROCESSOR_NAME).len(),
            MAX_PROCESSOR_NAME_LEN
        );
    }
}
