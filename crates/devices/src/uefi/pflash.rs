//! QEMU-compatible ARM64 `pflash` CFI01 NOR flash (`pflash0` firmware code + `pflash1` UEFI NVRAM).
//!
//! Emulates dual-interleaved x16 Intel/Sharp Extended CFI01 flash (`bank-width = 4`,
//! `device-width = 2`, 64 MiB total, 256 KiB erase sectors) matching QEMU `virt` and EDK2
//! `NorFlashQemuLib` / `NorFlashDxe`.

pub const PFLASH0_BASE: u64 = 0x0000_0000;
pub const PFLASH1_BASE: u64 = 0x0400_0000;
pub const PFLASH_SIZE: u64 = 0x0400_0000;
pub const PFLASH_SIZE_USIZE: usize = PFLASH_SIZE as usize;
pub const PFLASH_SECTOR_SIZE: usize = 0x0004_0000; // 256 KiB (256 sectors = 64 MiB)
const PFLASH_SECTOR_COUNT: usize = PFLASH_SIZE_USIZE / PFLASH_SECTOR_SIZE;

// Intel/Sharp Extended CFI01 command opcodes
const CMD_READ_ARRAY_ALT: u8 = 0xF0;
const CMD_READ_ARRAY: u8 = 0xFF;
const CMD_READ_ID: u8 = 0x90;
const CMD_CFI_QUERY: u8 = 0x98;
const CMD_READ_STATUS: u8 = 0x70;
const CMD_CLEAR_STATUS: u8 = 0x50;
const CMD_PROGRAM_SETUP_ALT: u8 = 0x10;
const CMD_PROGRAM_SETUP: u8 = 0x40;
const CMD_BLOCK_ERASE_SETUP: u8 = 0x20;
const CMD_WRITE_BUFFER_SETUP: u8 = 0xE8;
const CMD_LOCK_SETUP: u8 = 0x60;
const CMD_CONFIRM: u8 = 0xD0;

const SR_READY: u8 = 0x80;
const SR_ERASE_ERR: u8 = 0x20;
const SR_PROGRAM_ERR: u8 = 0x10;
const SR_PROTECT_ERR: u8 = 0x02;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FlashMode {
    ReadArray,
    ReadStatus,
    ReadId,
    CfiQuery,
    ProgramWaitData,
    EraseWaitConfirm,
    LockWaitConfirm,
    BufferWaitCount,
    BufferWaitData { remaining: u32 },
    BufferWaitConfirm,
}

/// CFI01 NOR flash device (64 MiB, `bank-width = 4`, `device-width = 2`).
pub struct PflashCfi01 {
    data: Vec<u8>,
    read_only: bool,
    mode: FlashMode,
    status: u8,
}

impl PflashCfi01 {
    /// Create a 64 MiB CFI01 flash bank preloaded with `image`.
    /// Remaining bytes are filled with `fill_byte` (`0x00` for code ROM, `0xFF` for NVRAM).
    pub fn new(image: &[u8], read_only: bool, fill_byte: u8) -> Result<Self, String> {
        if image.len() > PFLASH_SIZE_USIZE {
            return Err(format!(
                "pflash image ({} bytes) exceeds 64 MiB bank size",
                image.len()
            ));
        }
        let mut data = vec![fill_byte; PFLASH_SIZE_USIZE];
        data[..image.len()].copy_from_slice(image);
        Ok(Self {
            data,
            read_only,
            mode: FlashMode::ReadArray,
            status: SR_READY,
        })
    }

    /// Create a read-only firmware code bank (`pflash0`) from `QEMU_EFI.fd` / `AAVMF_CODE.fd`.
    pub fn new_code(firmware: &[u8]) -> Result<Self, String> {
        if firmware.is_empty() {
            return Err("UEFI firmware image is empty".to_string());
        }
        Self::new(firmware, true, 0x00)
    }

    /// Create a read-write UEFI NVRAM bank (`pflash1`), optionally preloaded from `AAVMF_VARS.fd`.
    pub fn new_vars(vars: Option<&[u8]>) -> Result<Self, String> {
        match vars {
            Some(bytes) if !bytes.is_empty() => Self::new(bytes, false, 0xFF),
            _ => Self::new(&[], false, 0xFF),
        }
    }

    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Replicate an 8-bit device response across both 16-bit interleaved chips (`bank-width = 4`).
    #[inline]
    fn replicate_x16_bank(byte: u8) -> u32 {
        let b = byte as u32;
        (b << 16) | b
    }

    /// Extract a `size`-byte LE slice from a 32-bit bank word at `offset & 3`.
    #[inline]
    fn slice_word(word: u32, offset: u64, size: usize) -> u64 {
        let bytes = word.to_le_bytes();
        let shift = (offset & 3) as usize;
        let mut out = [0u8; 8];
        for (i, slot) in out.iter_mut().enumerate().take(size) {
            *slot = bytes[(shift + i) & 3];
        }
        u64::from_le_bytes(out)
    }

    /// CFI query table for dual-x16 64 MiB Intel/Sharp Extended NOR flash (256 KiB sectors).
    fn cfi_query_byte(word_idx: usize) -> u8 {
        match word_idx {
            0x10 => b'Q',
            0x11 => b'R',
            0x12 => b'Y',
            // Primary vendor command set: 0x0001 (Intel/Sharp Extended)
            0x13 => 0x01,
            0x14 => 0x00,
            // Primary extended query table offset
            0x15 => 0x31,
            0x16 => 0x00,
            // Alternate command set: none
            0x17..=0x1A => 0x00,
            // VCC min/max (2.7V - 3.6V), VPP none
            0x1B => 0x27,
            0x1C => 0x36,
            0x1D => 0x00,
            0x1E => 0x00,
            // Typical / max timeouts (fast)
            0x1F => 0x04,
            0x20 => 0x04,
            0x21 => 0x08,
            0x22 => 0x00,
            0x23 => 0x01,
            0x24 => 0x01,
            0x25 => 0x01,
            0x26 => 0x00,
            // Device size per chip: 32 MiB = 2^25 (2 chips in parallel = 64 MiB)
            0x27 => 25,
            // Flash device interface: x8/x16 (0x0002)
            0x28 => 0x02,
            0x29 => 0x00,
            // Max bytes in multi-byte write per chip: 512 bytes = 2^9 (1024 bytes across bank)
            0x2A => 0x09,
            0x2B => 0x00,
            // Number of erase block regions = 1
            0x2C => 0x01,
            // Erase block count - 1 = 255 (256 sectors)
            0x2D => ((PFLASH_SECTOR_COUNT - 1) & 0xFF) as u8,
            0x2E => (((PFLASH_SECTOR_COUNT - 1) >> 8) & 0xFF) as u8,
            // Erase block size per chip / 256 = (128 KiB) / 256 = 512 = 0x0200
            0x2F => 0x00,
            0x30 => 0x02,
            // Intel primary extended query table ("PRI" v1.1)
            0x31 => b'P',
            0x32 => b'R',
            0x33 => b'I',
            0x34 => b'1',
            0x35 => b'1',
            _ => 0x00,
        }
    }

    #[inline]
    pub fn read(&self, offset: u64, size: usize) -> u64 {
        if size == 0 || size > 8 {
            return 0;
        }
        let Ok(off) = usize::try_from(offset) else {
            return 0;
        };
        if off.checked_add(size).is_none_or(|e| e > self.data.len()) {
            return 0;
        }
        match self.mode {
            FlashMode::ReadArray => {
                let mut buf = [0u8; 8];
                buf[..size].copy_from_slice(&self.data[off..off + size]);
                u64::from_le_bytes(buf)
            }
            FlashMode::ReadStatus
            | FlashMode::BufferWaitCount
            | FlashMode::BufferWaitData { .. }
            | FlashMode::BufferWaitConfirm => {
                Self::slice_word(Self::replicate_x16_bank(self.status), offset, size)
            }
            FlashMode::CfiQuery => {
                let word_idx = (off >> 2) & 0xFF;
                let word = Self::replicate_x16_bank(Self::cfi_query_byte(word_idx));
                Self::slice_word(word, offset, size)
            }
            FlashMode::ReadId => {
                let word = match (off >> 2) & 0xFF {
                    0x00 => Self::replicate_x16_bank(0x89), // Intel manufacturer ID
                    0x01 => Self::replicate_x16_bank(0x18), // Device ID
                    _ => 0x0000_0000,                        // Block unlocked
                };
                Self::slice_word(word, offset, size)
            }
            FlashMode::ProgramWaitData
            | FlashMode::EraseWaitConfirm
            | FlashMode::LockWaitConfirm => {
                Self::slice_word(Self::replicate_x16_bank(self.status), offset, size)
            }
        }
    }

    pub fn write(&mut self, offset: u64, size: usize, val: u64) {
        if size == 0 || size > 8 {
            return;
        }
        let Ok(off) = usize::try_from(offset) else {
            return;
        };
        if off.checked_add(size).is_none_or(|e| e > self.data.len()) {
            return;
        }
        let cmd = (val & 0xFF) as u8;

        match self.mode {
            FlashMode::ProgramWaitData => {
                if self.read_only {
                    self.status = SR_READY | SR_PROGRAM_ERR | SR_PROTECT_ERR;
                } else {
                    let bytes = val.to_le_bytes();
                    for (i, &b) in bytes[..size].iter().enumerate() {
                        self.data[off + i] &= b;
                    }
                    self.status = SR_READY;
                }
                self.mode = FlashMode::ReadStatus;
                return;
            }
            FlashMode::EraseWaitConfirm => {
                if cmd == CMD_CONFIRM {
                    if self.read_only {
                        self.status = SR_READY | SR_ERASE_ERR | SR_PROTECT_ERR;
                    } else {
                        let sector_base = off & !(PFLASH_SECTOR_SIZE - 1);
                        if sector_base
                            .checked_add(PFLASH_SECTOR_SIZE)
                            .is_some_and(|end| end <= self.data.len())
                        {
                            self.data[sector_base..sector_base + PFLASH_SECTOR_SIZE].fill(0xFF);
                            self.status = SR_READY;
                        } else {
                            self.status = SR_READY | SR_ERASE_ERR;
                        }
                    }
                } else {
                    self.status = SR_READY | SR_ERASE_ERR;
                }
                self.mode = FlashMode::ReadStatus;
                return;
            }
            FlashMode::LockWaitConfirm => {
                self.status = SR_READY;
                self.mode = FlashMode::ReadStatus;
                return;
            }
            FlashMode::BufferWaitCount => {
                let count = ((val & 0xFF) as u32).saturating_add(1);
                self.mode = FlashMode::BufferWaitData { remaining: count };
                return;
            }
            FlashMode::BufferWaitData { remaining } => {
                if !self.read_only {
                    let bytes = val.to_le_bytes();
                    for (i, &b) in bytes[..size].iter().enumerate() {
                        self.data[off + i] &= b;
                    }
                }
                if remaining <= 1 {
                    self.mode = FlashMode::BufferWaitConfirm;
                } else {
                    self.mode = FlashMode::BufferWaitData {
                        remaining: remaining - 1,
                    };
                }
                return;
            }
            FlashMode::BufferWaitConfirm => {
                if cmd == CMD_CONFIRM {
                    self.status = if self.read_only {
                        SR_READY | SR_PROGRAM_ERR | SR_PROTECT_ERR
                    } else {
                        SR_READY
                    };
                } else {
                    self.status = SR_READY | SR_PROGRAM_ERR;
                }
                self.mode = FlashMode::ReadStatus;
                return;
            }
            FlashMode::ReadArray
            | FlashMode::ReadStatus
            | FlashMode::ReadId
            | FlashMode::CfiQuery => {}
        }

        match cmd {
            CMD_READ_ARRAY | CMD_READ_ARRAY_ALT => {
                self.mode = FlashMode::ReadArray;
            }
            CMD_READ_STATUS => {
                self.mode = FlashMode::ReadStatus;
            }
            CMD_CLEAR_STATUS => {
                self.status = SR_READY;
                self.mode = FlashMode::ReadArray;
            }
            CMD_READ_ID => {
                self.mode = FlashMode::ReadId;
            }
            CMD_CFI_QUERY => {
                self.mode = FlashMode::CfiQuery;
            }
            CMD_PROGRAM_SETUP | CMD_PROGRAM_SETUP_ALT => {
                self.mode = FlashMode::ProgramWaitData;
            }
            CMD_BLOCK_ERASE_SETUP => {
                self.mode = FlashMode::EraseWaitConfirm;
            }
            CMD_WRITE_BUFFER_SETUP => {
                self.status = SR_READY;
                self.mode = FlashMode::BufferWaitCount;
            }
            CMD_LOCK_SETUP => {
                self.mode = FlashMode::LockWaitConfirm;
            }
            _ => {
                self.mode = FlashMode::ReadArray;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pflash_cfi_query_and_read_array() {
        let mut pf = PflashCfi01::new_code(&[0x11, 0x22, 0x33, 0x44]).unwrap();
        assert_eq!(pf.read(0, 4), 0x4433_2211);

        // Enter CFI query mode (dual x16 replicated command).
        pf.write(0, 4, 0x0098_0098);
        assert_eq!(pf.read(0x10 * 4, 4), 0x0051_0051); // 'Q'
        assert_eq!(pf.read(0x11 * 4, 4), 0x0052_0052); // 'R'
        assert_eq!(pf.read(0x12 * 4, 4), 0x0059_0059); // 'Y'
        assert_eq!(pf.read(0x27 * 4, 4), 0x0019_0019); // 2^25 = 32 MiB/chip -> 64 MiB bank

        // Return to Read Array mode.
        pf.write(0, 4, 0x00FF_00FF);
        assert_eq!(pf.read(0, 4), 0x4433_2211);
    }

    #[test]
    fn pflash_rw_program_buffered_write_and_erase() {
        let mut nv = PflashCfi01::new_vars(None).unwrap();
        assert_eq!(nv.read(0, 4), 0xFFFF_FFFF);

        // Single-word program
        nv.write(0x100, 4, 0x0040_0040);
        nv.write(0x100, 4, 0xCAFE_BABE);
        assert_eq!(nv.read(0x100, 4), 0x0080_0080); // status ready
        nv.write(0x100, 4, 0x00FF_00FF);
        assert_eq!(nv.read(0x100, 4), 0xCAFE_BABE);

        // Buffered write of 2 words (count - 1 = 1)
        nv.write(0x200, 4, 0x00E8_00E8);
        nv.write(0x200, 4, 0x0001_0001);
        nv.write(0x200, 4, 0x1234_5678);
        nv.write(0x204, 4, 0x9ABC_DEF0);
        nv.write(0x200, 4, 0x00D0_00D0);
        assert_eq!(nv.read(0x200, 4), 0x0080_0080);
        nv.write(0x200, 4, 0x00FF_00FF);
        assert_eq!(nv.read(0x200, 4), 0x1234_5678);
        assert_eq!(nv.read(0x204, 4), 0x9ABC_DEF0);

        // Block erase clears sector 0 back to 0xFF
        nv.write(0x100, 4, 0x0020_0020);
        nv.write(0x100, 4, 0x00D0_00D0);
        assert_eq!(nv.read(0x100, 4), 0x0080_0080);
        nv.write(0x100, 4, 0x00FF_00FF);
        assert_eq!(nv.read(0x100, 4), 0xFFFF_FFFF);
        assert_eq!(nv.read(0x200, 4), 0xFFFF_FFFF);
    }

    #[test]
    fn pflash_readonly_rejects_writes() {
        let mut ro = PflashCfi01::new_code(&[0xAA, 0xBB, 0xCC, 0xDD]).unwrap();
        ro.write(0, 4, 0x0020_0020);
        ro.write(0, 4, 0x00D0_00D0);
        let status = ro.read(0, 4) & 0xFF;
        assert_ne!(status & (SR_ERASE_ERR | SR_PROTECT_ERR) as u64, 0);
        ro.write(0, 4, 0x00FF_00FF);
        assert_eq!(ro.read(0, 4), 0xDDCC_BBAA);
    }
}
