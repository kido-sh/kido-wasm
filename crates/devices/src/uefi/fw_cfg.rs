//! QEMU `fw_cfg` MMIO device (`0x0902_0000`) with DMA support and `etc/ramfb` UEFI GOP display.
//!
//! Implements the big-endian `qemu,fw-cfg-mmio` register layout (`DATA` +0x00, `CTL` +0x08,
//! `DMA` +0x10), fixed QEMU firmware configuration selectors, sorted `FW_CFG_FILE_DIR`, and
//! writable `etc/ramfb` (28-byte `RAMFBCfg`) used by EDK2 `QemuRamfbDxe` and `AcpiPlatformDxe`.

use crate::memory::GuestRam;

pub const FW_CFG_BASE: u64 = 0x0902_0000;
pub const FW_CFG_REG_SIZE: u64 = 0x18;
pub const FW_CFG_SIZE: u64 = 0x1000;

const REG_DATA: u64 = 0x00;
const REG_CTL: u64 = 0x08;
const REG_DMA_HI: u64 = 0x10;
const REG_DMA_LO: u64 = 0x14;

const FW_CFG_SIGNATURE: u16 = 0x0000;
const FW_CFG_ID: u16 = 0x0001;
const FW_CFG_UUID: u16 = 0x0002;
const FW_CFG_RAM_SIZE: u16 = 0x0003;
const FW_CFG_NOGRAPHIC: u16 = 0x0004;
const FW_CFG_NB_CPUS: u16 = 0x0005;
const FW_CFG_MAX_CPUS: u16 = 0x000F;
const FW_CFG_FILE_DIR: u16 = 0x0019;
const FW_CFG_FILE_FIRST: u16 = 0x0020;

const FW_CFG_VERSION_TRAD: u32 = 0x01;
const FW_CFG_VERSION_DMA: u32 = 0x02;

const DMA_CTL_ERROR: u32 = 0x01;
const DMA_CTL_READ: u32 = 0x02;
const DMA_CTL_SKIP: u32 = 0x04;
const DMA_CTL_SELECT: u32 = 0x08;
const DMA_CTL_WRITE: u32 = 0x10;

pub const RAMFB_FILE_NAME: &str = "etc/ramfb";
const RAMFB_CFG_LEN: usize = 28;
const RAMFB_MAX_DIM: u32 = 4096;

/// DRM fourcc `XR24` (`XRGB8888`, little-endian `[B, G, R, X]`).
pub const DRM_FORMAT_XRGB8888: u32 = 0x3432_5258;
/// DRM fourcc `AR24` (`ARGB8888`, little-endian `[B, G, R, A]`).
pub const DRM_FORMAT_ARGB8888: u32 = 0x3432_5241;
/// DRM fourcc `XB24` (`XBGR8888`, little-endian `[R, G, B, X]`).
pub const DRM_FORMAT_XBGR8888: u32 = 0x3432_4258;
/// DRM fourcc `AB24` (`ABGR8888`, little-endian `[R, G, B, A]`).
pub const DRM_FORMAT_ABGR8888: u32 = 0x3432_4241;

/// Live `etc/ramfb` linear framebuffer geometry written by EDK2 `QemuRamfbDxe`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RamfbConfig {
    pub enabled: bool,
    pub addr: u64,
    pub fourcc: u32,
    pub flags: u32,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub generation: u64,
}

impl RamfbConfig {
    /// Total framebuffer size in bytes (`stride * height`).
    pub fn byte_len(&self) -> Option<usize> {
        if !self.enabled {
            return None;
        }
        let total = (self.stride as u64).checked_mul(self.height as u64)?;
        usize::try_from(total).ok()
    }
}

struct FwCfgFile {
    name: String,
    select: u16,
    writable: bool,
    data: Vec<u8>,
}

/// QEMU `fw_cfg` MMIO device state.
pub struct FwCfg {
    selector: u16,
    offset: usize,
    dma_addr_hi: u32,
    ram_size: u64,
    num_cpus: u16,
    uuid: [u8; 16],
    files: Vec<FwCfgFile>,
    dir_blob: Vec<u8>,
    ramfb: RamfbConfig,
}

impl FwCfg {
    pub fn new(ram_size: u64, num_cpus: u16) -> Self {
        let mut dev = Self {
            selector: 0,
            offset: 0,
            dma_addr_hi: 0,
            ram_size,
            num_cpus: num_cpus.max(1),
            uuid: [
                0x4b, 0x49, 0x44, 0x4f, 0x55, 0x45, 0x46, 0x49, 0x80, 0x01, 0x20, 0x26, 0x00, 0x00,
                0x00, 0x01,
            ],
            files: Vec::new(),
            dir_blob: Vec::new(),
            ramfb: RamfbConfig::default(),
        };
        dev.add_writable_file(RAMFB_FILE_NAME, vec![0u8; RAMFB_CFG_LEN]);
        dev
    }

    /// Add a read-only named file exposed through `FW_CFG_FILE_DIR`.
    pub fn add_file(&mut self, name: &str, data: Vec<u8>) {
        self.insert_file(name, data, false);
    }

    /// Add a writable named file exposed through `FW_CFG_FILE_DIR` (e.g. `etc/ramfb`).
    pub fn add_writable_file(&mut self, name: &str, data: Vec<u8>) {
        self.insert_file(name, data, true);
    }

    fn insert_file(&mut self, name: &str, data: Vec<u8>, writable: bool) {
        if let Some(existing) = self.files.iter_mut().find(|f| f.name == name) {
            existing.data = data;
            existing.writable = writable;
        } else {
            self.files.push(FwCfgFile {
                name: name.to_string(),
                select: 0,
                writable,
                data,
            });
            self.files.sort_by(|a, b| a.name.cmp(&b.name));
        }
        self.rebuild_file_dir();
    }

    fn rebuild_file_dir(&mut self) {
        let count = self.files.len() as u32;
        let mut blob = Vec::with_capacity(4 + self.files.len() * 64);
        blob.extend_from_slice(&count.to_be_bytes());
        for (idx, file) in self.files.iter_mut().enumerate() {
            file.select = FW_CFG_FILE_FIRST + idx as u16;
            blob.extend_from_slice(&(file.data.len() as u32).to_be_bytes());
            blob.extend_from_slice(&file.select.to_be_bytes());
            blob.extend_from_slice(&0u16.to_be_bytes());
            let mut name_buf = [0u8; 56];
            let src = file.name.as_bytes();
            let n = src.len().min(55);
            name_buf[..n].copy_from_slice(&src[..n]);
            blob.extend_from_slice(&name_buf);
        }
        self.dir_blob = blob;
    }

    pub fn ramfb(&self) -> RamfbConfig {
        self.ramfb
    }

    fn read_selected_bytes(&mut self, dst: &mut [u8]) {
        dst.fill(0);
        let fixed_buf: [u8; 16];
        let src: &[u8] = match self.selector {
            FW_CFG_SIGNATURE => b"QEMU",
            FW_CFG_ID => {
                fixed_buf = {
                    let mut b = [0u8; 16];
                    b[0..4].copy_from_slice(&(FW_CFG_VERSION_TRAD | FW_CFG_VERSION_DMA).to_le_bytes());
                    b
                };
                &fixed_buf[..4]
            }
            FW_CFG_UUID => &self.uuid,
            FW_CFG_RAM_SIZE => {
                fixed_buf = {
                    let mut b = [0u8; 16];
                    b[0..8].copy_from_slice(&self.ram_size.to_le_bytes());
                    b
                };
                &fixed_buf[..8]
            }
            FW_CFG_NOGRAPHIC => {
                fixed_buf = [0u8; 16];
                &fixed_buf[..2]
            }
            FW_CFG_NB_CPUS | FW_CFG_MAX_CPUS => {
                fixed_buf = {
                    let mut b = [0u8; 16];
                    b[0..2].copy_from_slice(&self.num_cpus.to_le_bytes());
                    b
                };
                &fixed_buf[..2]
            }
            FW_CFG_FILE_DIR => &self.dir_blob,
            sel if sel >= FW_CFG_FILE_FIRST => {
                let idx = (sel - FW_CFG_FILE_FIRST) as usize;
                match self.files.get(idx) {
                    Some(f) => &f.data,
                    None => &[],
                }
            }
            _ => &[],
        };

        if self.offset < src.len() {
            let avail = (src.len() - self.offset).min(dst.len());
            dst[..avail].copy_from_slice(&src[self.offset..self.offset + avail]);
        }
        self.offset = self.offset.saturating_add(dst.len());
    }

    pub fn mmio_read(&mut self, offset: u64, size: usize) -> u64 {
        match offset {
            REG_DATA => {
                let mut buf = [0u8; 8];
                let n = size.min(8);
                self.read_selected_bytes(&mut buf[..n]);
                u64::from_le_bytes(buf)
            }
            REG_DMA_HI => {
                // Big-endian "QEMU CFG" signature read as 8 bytes or high 4 bytes.
                let sig = *b"QEMU CFG";
                let mut buf = [0u8; 8];
                let n = size.min(8);
                buf[..n].copy_from_slice(&sig[..n]);
                u64::from_le_bytes(buf)
            }
            REG_DMA_LO => {
                let sig = *b" CFG";
                let mut buf = [0u8; 8];
                let n = size.min(4);
                buf[..n].copy_from_slice(&sig[..n]);
                u64::from_le_bytes(buf)
            }
            _ => 0,
        }
    }

    pub fn mmio_write(&mut self, offset: u64, size: usize, val: u64, ram: &mut GuestRam) {
        match offset {
            REG_CTL => {
                // Selector register is big-endian 16-bit on ARM64 MMIO.
                let sel = if size >= 2 {
                    (val as u16).swap_bytes()
                } else {
                    (val & 0xFF) as u16
                };
                self.selector = sel & 0x7FFF;
                self.offset = 0;
            }
            REG_DMA_HI => {
                if size == 8 {
                    self.dma_addr_hi = 0;
                    let dma_addr = val.swap_bytes();
                    self.execute_dma(dma_addr, ram);
                } else if size == 4 {
                    self.dma_addr_hi = (val as u32).swap_bytes();
                }
            }
            REG_DMA_LO => {
                if size == 4 {
                    let lo = (val as u32).swap_bytes();
                    let dma_addr = ((self.dma_addr_hi as u64) << 32) | (lo as u64);
                    self.dma_addr_hi = 0;
                    self.execute_dma(dma_addr, ram);
                }
            }
            _ => {}
        }
    }

    fn execute_dma(&mut self, dma_addr: u64, ram: &mut GuestRam) {
        let mut desc = [0u8; 16];
        if ram.read_slice(dma_addr, &mut desc).is_err() {
            return;
        }
        let control = u32::from_be_bytes(desc[0..4].try_into().unwrap());
        let length_u32 = u32::from_be_bytes(desc[4..8].try_into().unwrap());
        let address = u64::from_be_bytes(desc[8..16].try_into().unwrap());

        if (control & DMA_CTL_SELECT) != 0 {
            self.selector = ((control >> 16) & 0x7FFF) as u16;
            self.offset = 0;
        }

        let mut err = false;
        if (control & DMA_CTL_READ) != 0 {
            if length_u32 > 0 {
                let Ok(length) = usize::try_from(length_u32) else {
                    let _ = ram.write_slice(dma_addr, &DMA_CTL_ERROR.to_be_bytes());
                    return;
                };
                if ram.validate_range(address, length).is_err() {
                    err = true;
                } else {
                    const CHUNK: usize = 64 * 1024;
                    let mut buf = [0u8; CHUNK];
                    let mut done = 0usize;
                    while done < length {
                        let n = (length - done).min(CHUNK);
                        self.read_selected_bytes(&mut buf[..n]);
                        if ram.write_slice(address + done as u64, &buf[..n]).is_err() {
                            err = true;
                            break;
                        }
                        done += n;
                    }
                }
            }
        } else if (control & DMA_CTL_WRITE) != 0 {
            match usize::try_from(length_u32) {
                Ok(length) => err = !self.handle_dma_write(address, length, ram),
                Err(_) => err = true,
            }
        } else if (control & DMA_CTL_SKIP) != 0 {
            self.offset = self.offset.saturating_add(length_u32 as usize);
        }

        let status = if err { DMA_CTL_ERROR } else { 0u32 };
        let _ = ram.write_slice(dma_addr, &status.to_be_bytes());
    }

    fn handle_dma_write(&mut self, address: u64, length: usize, ram: &GuestRam) -> bool {
        if self.selector < FW_CFG_FILE_FIRST {
            return false;
        }
        let idx = (self.selector - FW_CFG_FILE_FIRST) as usize;
        let Some(file) = self.files.get_mut(idx) else {
            return false;
        };
        if !file.writable {
            return false;
        }
        if length > 0 && ram.validate_range(address, length).is_err() {
            return false;
        }
        if self.offset < file.data.len() && length > 0 {
            let copy_len = (file.data.len() - self.offset).min(length);
            if ram
                .read_slice(address, &mut file.data[self.offset..self.offset + copy_len])
                .is_err()
            {
                return false;
            }
        }
        self.offset = self.offset.saturating_add(length);

        let is_ramfb = file.name == RAMFB_FILE_NAME && file.data.len() == RAMFB_CFG_LEN;
        if is_ramfb {
            let cfg_bytes: [u8; RAMFB_CFG_LEN] = file.data.as_slice().try_into().unwrap();
            self.apply_ramfb_cfg(&cfg_bytes, ram);
        }
        true
    }

    fn apply_ramfb_cfg(&mut self, raw: &[u8; RAMFB_CFG_LEN], ram: &GuestRam) {
        let addr = u64::from_be_bytes(raw[0..8].try_into().unwrap());
        let fourcc = u32::from_be_bytes(raw[8..12].try_into().unwrap());
        let flags = u32::from_be_bytes(raw[12..16].try_into().unwrap());
        let width = u32::from_be_bytes(raw[16..20].try_into().unwrap());
        let height = u32::from_be_bytes(raw[20..24].try_into().unwrap());
        let raw_stride = u32::from_be_bytes(raw[24..28].try_into().unwrap());

        let valid_fourcc = matches!(
            fourcc,
            DRM_FORMAT_XRGB8888 | DRM_FORMAT_ARGB8888 | DRM_FORMAT_XBGR8888 | DRM_FORMAT_ABGR8888
        );
        if !valid_fourcc
            || width == 0
            || height == 0
            || width > RAMFB_MAX_DIM
            || height > RAMFB_MAX_DIM
        {
            self.ramfb.enabled = false;
            return;
        }
        let Some(min_stride) = width.checked_mul(4) else {
            self.ramfb.enabled = false;
            return;
        };
        let stride = if raw_stride == 0 {
            min_stride
        } else if raw_stride < min_stride {
            self.ramfb.enabled = false;
            return;
        } else {
            raw_stride
        };
        let Some(total_bytes) = (stride as u64).checked_mul(height as u64) else {
            self.ramfb.enabled = false;
            return;
        };
        let Ok(total_usize) = usize::try_from(total_bytes) else {
            self.ramfb.enabled = false;
            return;
        };
        if ram.validate_range(addr, total_usize).is_err() {
            self.ramfb.enabled = false;
            return;
        }

        self.ramfb = RamfbConfig {
            enabled: true,
            addr,
            fourcc,
            flags,
            width,
            height,
            stride,
            generation: self.ramfb.generation.wrapping_add(1),
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::RAM_BASE;

    #[test]
    fn fw_cfg_signature_id_and_file_dir() {
        let mut ram = GuestRam::allocate(RAM_BASE, 16 * 1024 * 1024).unwrap();
        let mut cfg = FwCfg::new(16 * 1024 * 1024, 2);
        cfg.add_file("etc/test", b"hello-uefi".to_vec());

        // Select signature (0x0000) and read 4 bytes.
        cfg.mmio_write(REG_CTL, 2, 0x0000u16.swap_bytes() as u64, &mut ram);
        let sig = (cfg.mmio_read(REG_DATA, 4) as u32).to_le_bytes();
        assert_eq!(&sig, b"QEMU");

        // Select ID (0x0001): TRAD | DMA = 3.
        cfg.mmio_write(REG_CTL, 2, 0x0001u16.swap_bytes() as u64, &mut ram);
        assert_eq!(cfg.mmio_read(REG_DATA, 4), 3);

        // Read FW_CFG_FILE_DIR via DMA.
        let desc_gpa = RAM_BASE + 0x1000;
        let out_gpa = RAM_BASE + 0x2000;
        let ctl = ((FW_CFG_FILE_DIR as u32) << 16) | DMA_CTL_SELECT | DMA_CTL_READ;
        let mut desc = [0u8; 16];
        desc[0..4].copy_from_slice(&ctl.to_be_bytes());
        desc[4..8].copy_from_slice(&((4 + 2 * 64) as u32).to_be_bytes());
        desc[8..16].copy_from_slice(&out_gpa.to_be_bytes());
        ram.write_slice(desc_gpa, &desc).unwrap();

        cfg.mmio_write(REG_DMA_HI, 8, desc_gpa.swap_bytes(), &mut ram);
        let mut status = [0u8; 4];
        ram.read_slice(desc_gpa, &mut status).unwrap();
        assert_eq!(u32::from_be_bytes(status), 0);

        let mut dir = vec![0u8; 4 + 2 * 64];
        ram.read_slice(out_gpa, &mut dir).unwrap();
        assert_eq!(u32::from_be_bytes(dir[0..4].try_into().unwrap()), 2);
        // Sorted lexicographically: "etc/ramfb" (0x20), "etc/test" (0x21).
        assert!(dir[12..68].starts_with(b"etc/ramfb\0"));
        assert!(dir[76..132].starts_with(b"etc/test\0"));
    }

    #[test]
    fn fw_cfg_ramfb_dma_write_activates_framebuffer() {
        let mut ram = GuestRam::allocate(RAM_BASE, 16 * 1024 * 1024).unwrap();
        let mut cfg = FwCfg::new(16 * 1024 * 1024, 1);

        let fb_gpa = RAM_BASE + 0x0010_0000;
        let cfg_gpa = RAM_BASE + 0x1000;
        let desc_gpa = RAM_BASE + 0x2000;

        let mut ramfb_bytes = [0u8; 28];
        ramfb_bytes[0..8].copy_from_slice(&fb_gpa.to_be_bytes());
        ramfb_bytes[8..12].copy_from_slice(&DRM_FORMAT_XRGB8888.to_be_bytes());
        ramfb_bytes[12..16].copy_from_slice(&0u32.to_be_bytes());
        ramfb_bytes[16..20].copy_from_slice(&800u32.to_be_bytes());
        ramfb_bytes[20..24].copy_from_slice(&600u32.to_be_bytes());
        ramfb_bytes[24..28].copy_from_slice(&0u32.to_be_bytes());
        ram.write_slice(cfg_gpa, &ramfb_bytes).unwrap();

        let ctl = ((FW_CFG_FILE_FIRST as u32) << 16) | DMA_CTL_SELECT | DMA_CTL_WRITE;
        let mut desc = [0u8; 16];
        desc[0..4].copy_from_slice(&ctl.to_be_bytes());
        desc[4..8].copy_from_slice(&(28u32).to_be_bytes());
        desc[8..16].copy_from_slice(&cfg_gpa.to_be_bytes());
        ram.write_slice(desc_gpa, &desc).unwrap();

        cfg.mmio_write(REG_DMA_HI, 8, desc_gpa.swap_bytes(), &mut ram);
        let fb = cfg.ramfb();
        assert!(fb.enabled);
        assert_eq!(fb.addr, fb_gpa);
        assert_eq!(fb.width, 800);
        assert_eq!(fb.height, 600);
        assert_eq!(fb.stride, 800 * 4);
        assert_eq!(fb.fourcc, DRM_FORMAT_XRGB8888);
        assert_eq!(fb.generation, 1);

        // Unsupported fourcc must fail closed and disable ramfb cleanly.
        ramfb_bytes[8..12].copy_from_slice(&0xDEAD_BEEFu32.to_be_bytes());
        ram.write_slice(cfg_gpa, &ramfb_bytes).unwrap();
        ram.write_slice(desc_gpa, &desc).unwrap();
        cfg.mmio_write(REG_DMA_HI, 8, desc_gpa.swap_bytes(), &mut ram);
        assert!(!cfg.ramfb().enabled);
    }

    #[test]
    fn fw_cfg_dma_rejects_oversized_length_without_allocating() {
        let mut ram = GuestRam::allocate(RAM_BASE, 4 * 1024 * 1024).unwrap();
        let mut cfg = FwCfg::new(4 * 1024 * 1024, 1);
        let desc_gpa = RAM_BASE + 0x2000;

        for ctl in [
            ((FW_CFG_SIGNATURE as u32) << 16) | DMA_CTL_SELECT | DMA_CTL_READ,
            ((FW_CFG_FILE_FIRST as u32) << 16) | DMA_CTL_SELECT | DMA_CTL_WRITE,
        ] {
            let mut desc = [0u8; 16];
            desc[0..4].copy_from_slice(&ctl.to_be_bytes());
            desc[4..8].copy_from_slice(&u32::MAX.to_be_bytes());
            desc[8..16].copy_from_slice(&(RAM_BASE + 0x4000).to_be_bytes());
            ram.write_slice(desc_gpa, &desc).unwrap();

            cfg.mmio_write(REG_DMA_HI, 8, desc_gpa.swap_bytes(), &mut ram);
            let mut status = [0u8; 4];
            ram.read_slice(desc_gpa, &mut status).unwrap();
            assert_eq!(u32::from_be_bytes(status), DMA_CTL_ERROR);
        }
    }
}
