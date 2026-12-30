use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use crate::boot::{PCIE_MMIO32_BASE, PCIE_MMIO32_SIZE, PCIE_MMIO64_BASE, PCIE_MMIO64_SIZE};
use crate::memory::GuestRam;
use crate::pci_msi::{
    Gicv2mFrame, MsixSnapshot, MsixState, BAR1_MSIX_SIZE, BAR1_MSIX_SIZE_MASK, MSIX_PBA_OFFSET,
    PAGE16K_BAR0_COMMON_OFF, PAGE16K_BAR0_DEVICE_OFF, PAGE16K_BAR0_ISR_OFF,
    PAGE16K_BAR0_NOTIFY_OFF, PAGE16K_BAR0_SIZE, PAGE16K_BAR0_SIZE_MASK, PAGE16K_BAR0_STRIDE,
    PCI_CAP_ID_MSIX,
};
use crate::virtio::blk::BlockBackend;
use crate::virtio::input::{VirtioInput, VirtioInputEvent};
use crate::virtio::pci::{VirtioPciDevice, VirtioPciSnapshot};
use crate::virtio::rng::VirtioRng;
use crate::virtio::{VirtioDevice, VirtioDeviceSnapshot, VirtioMetalSnapshot, VirtioNetSnapshot};

pub const PCI_VENDOR_VIRTIO: u16 = 0x1af4;
pub const PCI_SUBSYS_VIRTIO_MODERN: u16 = 0x1100;
pub const PCI_DEVICE_VIRTIO_NET: u16 = 0x1041;
pub const PCI_DEVICE_VIRTIO_BLK: u16 = 0x1042;
pub const PCI_DEVICE_VIRTIO_INPUT: u16 = 0x1052;
pub const PCI_DEVICE_VIRTIO_METAL: u16 = 0x1090;

const HOST_BRIDGE_VENDOR: u16 = 0x1b36;
const HOST_BRIDGE_DEVICE: u16 = 0x0008;

pub const BAR0_SIZE: u64 = 0x4000;
pub const BAR0_SIZE_MASK: u32 = !(BAR0_SIZE as u32 - 1);
pub const SHM_MIN_BAR_SIZE: u64 = 64 * 1024 * 1024;
pub const SHM_PAGE_ALIGN: u64 = 0x4000;
pub const MAX_SNAPSHOT_METAL_SHM_BYTES: u64 = 512 * 1024 * 1024;

const PCI_COMMAND_IO: u16 = 1 << 0;
const PCI_COMMAND_MEMORY: u16 = 1 << 1;
const PCI_COMMAND_BUS_MASTER: u16 = 1 << 2;
pub const PCI_COMMAND_INTX_DISABLE: u16 = 1 << 10;
const PCI_COMMAND_WRITABLE: u16 =
    PCI_COMMAND_IO | PCI_COMMAND_MEMORY | PCI_COMMAND_BUS_MASTER | PCI_COMMAND_INTX_DISABLE;

const PCI_STATUS_INT_STATUS: u16 = 1 << 3;
const PCI_STATUS_CAP_LIST: u16 = 1 << 4;

const PCI_CAP_ID_VNDR: u8 = 0x09;
const VIRTIO_PCI_CAP_COMMON_CFG: u8 = 1;
const VIRTIO_PCI_CAP_NOTIFY_CFG: u8 = 2;
const VIRTIO_PCI_CAP_ISR_CFG: u8 = 3;
const VIRTIO_PCI_CAP_DEVICE_CFG: u8 = 4;
pub const VIRTIO_PCI_CAP_SHARED_MEMORY_CFG: u8 = 8;

pub const PCI_BAR_MEM64_PREFETCH: u32 = 0x0c;

/// Backing storage interface for a 64-bit PCIe VirtIO shared memory BAR.
pub trait ShmBarBackend: Send + Sync {
    fn read(&self, offset: u64, data: &mut [u8]);
    fn write(&self, offset: u64, data: &[u8]);
    fn on_map(&self, _gpa: u64) {}
    fn on_unmap(&self) {}
}

/// Zero-memory SHM BAR backend used when VirtIO-Metal is restored in a non-WebGPU environment.
pub struct NullShmBarBackend;

impl ShmBarBackend for NullShmBarBackend {
    fn read(&self, _offset: u64, data: &mut [u8]) {
        data.fill(0);
    }

    fn write(&self, _offset: u64, _data: &[u8]) {}
}

struct ShmBacking {
    ptr: NonNull<u8>,
    layout: Layout,
}

// SAFETY: ShmBacking owns a heap allocation exclusively accessed through the Mutex
// (or via `SharedMemoryRegion::raw_ptr` under its documented single-threaded safety contract).
unsafe impl Send for ShmBacking {}

impl Drop for ShmBacking {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

impl ShmBacking {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.layout.size()) }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.layout.size()) }
    }
}

/// Platform-agnostic in-memory shared memory aperture for VirtIO SHM BAR4.
#[derive(Clone)]
pub struct SharedMemoryRegion {
    data: Arc<Mutex<ShmBacking>>,
    size: u64,
}

impl SharedMemoryRegion {
    pub fn new(size: usize) -> Result<Self, String> {
        let size_u64 = size as u64;
        if size == 0 || (size_u64 & (SHM_PAGE_ALIGN - 1)) != 0 || size > isize::MAX as usize {
            return Err(format!(
                "SHM size {size:#x} must be non-zero, <= isize::MAX, and 16 KiB aligned"
            ));
        }
        let layout = Layout::from_size_align(size, 4096)
            .map_err(|e| format!("invalid SHM layout for {size:#x}: {e}"))?;
        let raw = unsafe { alloc_zeroed(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            return Err(format!("failed to allocate {size:#x} bytes for VirtIO SHM"));
        };
        Ok(Self {
            data: Arc::new(Mutex::new(ShmBacking { ptr, layout })),
            size: size_u64,
        })
    }

    pub fn size(&self) -> u64 {
        self.size
    }

    /// Return `true` iff this handle is the sole owner of the SHM backing allocation,
    /// establishing an `Acquire` synchronization edge with any prior `Arc::drop`.
    #[inline]
    pub fn is_unique(&self) -> bool {
        if Arc::strong_count(&self.data) == 1 {
            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
            true
        } else {
            false
        }
    }

    /// Zero the entire SHM backing buffer in place for safe reuse across VM restores.
    pub fn zero_all(&self) {
        let mut guard = self.data.lock().unwrap_or_else(|e| e.into_inner());
        guard.as_mut_slice().fill(0);
    }

    /// Return a stable raw pointer to the fixed-size backing allocation.
    ///
    /// # Safety
    /// The caller must ensure no Rust code concurrently reads or writes this
    /// `SharedMemoryRegion` while dereferencing the returned pointer, and must
    /// not dereference it after the last `SharedMemoryRegion` clone is dropped.
    pub unsafe fn raw_ptr(&self) -> *mut u8 {
        let guard = self.data.lock().unwrap_or_else(|e| e.into_inner());
        guard.ptr.as_ptr()
    }

    /// Return `true` iff every byte in the SHM aperture is zero.
    pub fn is_all_zero(&self) -> bool {
        let guard = self.data.lock().unwrap_or_else(|e| e.into_inner());
        let (chunks, rem) = guard.as_slice().as_chunks::<8>();
        chunks.iter().all(|&c| u64::from_ne_bytes(c) == 0) && rem.iter().all(|&b| b == 0)
    }

    pub fn read_bytes(&self, offset: u64, dst: &mut [u8]) -> Result<(), String> {
        let off = usize::try_from(offset).map_err(|_| "SHM offset overflow".to_string())?;
        let end = off
            .checked_add(dst.len())
            .ok_or_else(|| "SHM range overflow".to_string())?;
        let guard = self.data.lock().unwrap_or_else(|e| e.into_inner());
        let slice = guard.as_slice();
        if end > slice.len() {
            return Err(format!(
                "SHM read out of bounds: off={off:#x} len={:#x} size={:#x}",
                dst.len(),
                slice.len()
            ));
        }
        dst.copy_from_slice(&slice[off..end]);
        Ok(())
    }

    pub fn write_bytes(&self, offset: u64, src: &[u8]) -> Result<(), String> {
        let off = usize::try_from(offset).map_err(|_| "SHM offset overflow".to_string())?;
        let end = off
            .checked_add(src.len())
            .ok_or_else(|| "SHM range overflow".to_string())?;
        let mut guard = self.data.lock().unwrap_or_else(|e| e.into_inner());
        let slice = guard.as_mut_slice();
        if end > slice.len() {
            return Err(format!(
                "SHM write out of bounds: off={off:#x} len={:#x} size={:#x}",
                src.len(),
                slice.len()
            ));
        }
        slice[off..end].copy_from_slice(src);
        Ok(())
    }

    pub fn fill_bytes(&self, offset: u64, len: usize, value: u8) -> Result<(), String> {
        let off = usize::try_from(offset).map_err(|_| "SHM offset overflow".to_string())?;
        let end = off
            .checked_add(len)
            .ok_or_else(|| "SHM range overflow".to_string())?;
        let mut guard = self.data.lock().unwrap_or_else(|e| e.into_inner());
        let slice = guard.as_mut_slice();
        if end > slice.len() {
            return Err(format!(
                "SHM fill out of bounds: off={off:#x} len={len:#x} size={:#x}",
                slice.len()
            ));
        }
        slice[off..end].fill(value);
        Ok(())
    }

    pub fn copy_within(&self, src_off: u64, dst_off: u64, len: usize) -> Result<(), String> {
        let s = usize::try_from(src_off).map_err(|_| "SHM src offset overflow".to_string())?;
        let d = usize::try_from(dst_off).map_err(|_| "SHM dst offset overflow".to_string())?;
        let s_end = s
            .checked_add(len)
            .ok_or_else(|| "SHM src range overflow".to_string())?;
        let d_end = d
            .checked_add(len)
            .ok_or_else(|| "SHM dst range overflow".to_string())?;
        let mut guard = self.data.lock().unwrap_or_else(|e| e.into_inner());
        let slice = guard.as_mut_slice();
        if s_end > slice.len() || d_end > slice.len() {
            return Err("SHM copy out of bounds".to_string());
        }
        slice.copy_within(s..s_end, d);
        Ok(())
    }

    pub fn with_slice<R>(&self, f: impl FnOnce(&[u8]) -> R) -> R {
        let guard = self.data.lock().unwrap_or_else(|e| e.into_inner());
        f(guard.as_slice())
    }

    pub fn with_mut_slice<R>(&self, f: impl FnOnce(&mut [u8]) -> R) -> R {
        let mut guard = self.data.lock().unwrap_or_else(|e| e.into_inner());
        f(guard.as_mut_slice())
    }
}

impl ShmBarBackend for SharedMemoryRegion {
    fn read(&self, offset: u64, data: &mut [u8]) {
        data.fill(0);
        let Ok(off) = usize::try_from(offset) else {
            return;
        };
        let guard = self.data.lock().unwrap_or_else(|e| e.into_inner());
        let slice = guard.as_slice();
        if off >= slice.len() {
            return;
        }
        let avail = (slice.len() - off).min(data.len());
        data[..avail].copy_from_slice(&slice[off..off + avail]);
    }

    fn write(&self, offset: u64, data: &[u8]) {
        let Ok(off) = usize::try_from(offset) else {
            return;
        };
        let mut guard = self.data.lock().unwrap_or_else(|e| e.into_inner());
        let slice = guard.as_mut_slice();
        if off >= slice.len() {
            return;
        }
        let avail = (slice.len() - off).min(data.len());
        slice[off..off + avail].copy_from_slice(&data[..avail]);
    }
}

/// Configuration for a 64-bit prefetchable VirtIO Shared Memory BAR4/BAR5.
pub struct ShmBarConfig {
    pub size: u64,
    pub bar_size: u64,
    pub backend: Arc<dyn ShmBarBackend>,
}

impl ShmBarConfig {
    pub fn new(size: u64, backend: Arc<dyn ShmBarBackend>) -> Result<Self, String> {
        if size == 0 || (size & (SHM_PAGE_ALIGN - 1)) != 0 {
            return Err(format!(
                "SHM size {size:#x} must be non-zero and 16 KiB aligned"
            ));
        }
        let bar_size = size
            .checked_next_power_of_two()
            .ok_or_else(|| format!("SHM size {size:#x} overflows power-of-two BAR"))?
            .max(SHM_MIN_BAR_SIZE);
        if bar_size > PCIE_MMIO64_SIZE {
            return Err(format!(
                "SHM BAR size {bar_size:#x} exceeds 64-bit PCIe window {PCIE_MMIO64_SIZE:#x}"
            ));
        }
        Ok(Self {
            size,
            bar_size,
            backend,
        })
    }

    pub fn from_region(region: &SharedMemoryRegion) -> Result<Self, String> {
        Self::new(region.size(), Arc::new(region.clone()))
    }
}

pub const VIRTIO_COMMON_OFF: u32 = 0x0000;
pub const VIRTIO_COMMON_LEN: u32 = 0x0040;
pub const VIRTIO_ISR_OFF: u32 = 0x1000;
pub const VIRTIO_ISR_LEN: u32 = 0x0004;
pub const VIRTIO_DEVICE_OFF: u32 = 0x2000;
pub const VIRTIO_DEVICE_LEN: u32 = 0x0100;
pub const VIRTIO_NOTIFY_OFF: u32 = 0x3000;
pub const VIRTIO_NOTIFY_LEN: u32 = 0x1000;
pub const VIRTIO_NOTIFY_MULT: u32 = 4;

pub fn pci_intx_spi(dev: u8, pin: u8) -> u32 {
    3 + (((dev as u32) + (pin as u32).saturating_sub(1)) % 4)
}

fn write_le16(buf: &mut [u8; 256], off: usize, val: u16) {
    buf[off..off + 2].copy_from_slice(&val.to_le_bytes());
}

fn write_le32(buf: &mut [u8; 256], off: usize, val: u32) {
    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

fn read_le16(buf: &[u8; 256], off: usize) -> u16 {
    u16::from_le_bytes(buf[off..off + 2].try_into().unwrap())
}

fn read_le32(buf: &[u8; 256], off: usize) -> u32 {
    u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

struct HostBridge {
    config: [u8; 256],
}

impl HostBridge {
    fn new() -> Self {
        let mut cfg = [0u8; 256];
        write_le16(&mut cfg, 0x00, HOST_BRIDGE_VENDOR);
        write_le16(&mut cfg, 0x02, HOST_BRIDGE_DEVICE);
        cfg[0x0b] = 0x06; // Host bridge
        cfg[0x0e] = 0x00;
        Self { config: cfg }
    }

    fn read(&self, reg: usize, data: &mut [u8]) {
        if reg >= 256 {
            data.fill(0);
            return;
        }
        for (i, byte) in data.iter_mut().enumerate() {
            let idx = reg + i;
            *byte = if idx < 256 { self.config[idx] } else { 0 };
        }
    }

    fn write(&mut self, reg: usize, data: &[u8]) {
        if reg >= 256 {
            return;
        }
        let mut cmd_bytes = read_le16(&self.config, 0x04).to_le_bytes();
        let mut touched = false;
        for (i, &byte) in data.iter().enumerate() {
            let idx = reg + i;
            if idx == 0x04 || idx == 0x05 {
                cmd_bytes[idx - 0x04] = byte;
                touched = true;
            }
        }
        if touched {
            let cmd = u16::from_le_bytes(cmd_bytes) & PCI_COMMAND_WRITABLE;
            write_le16(&mut self.config, 0x04, cmd);
        }
    }
}

struct PciSlot {
    dev_num: u8,
    config: [u8; 256],
    active_bar0: u64,
    active_bar1: u64,
    active_bar4: u64,
    bar4_probing: bool,
    msix: Option<Arc<MsixState>>,
    shm: Option<ShmBarConfig>,
    virtio: VirtioPciDevice,
}

impl PciSlot {
    fn new(
        dev_num: u8,
        mut virtio: VirtioPciDevice,
        shm: Option<ShmBarConfig>,
        msix: Option<Arc<MsixState>>,
        modern_subsys_id: bool,
    ) -> Self {
        let mut cfg = [0u8; 256];
        write_le16(&mut cfg, 0x00, PCI_VENDOR_VIRTIO);
        write_le16(&mut cfg, 0x02, virtio.pci_device_id());
        write_le16(&mut cfg, 0x04, 0x0000);
        write_le16(&mut cfg, 0x06, PCI_STATUS_CAP_LIST);
        cfg[0x08] = 0x01; // Revision >= 1 (VirtIO 1.0 Modern)
        let class = virtio.pci_class_code();
        cfg[0x09] = (class & 0xff) as u8;
        cfg[0x0a] = ((class >> 8) & 0xff) as u8;
        cfg[0x0b] = ((class >> 16) & 0xff) as u8;
        cfg[0x0e] = 0x00;
        if shm.is_some() {
            write_le32(&mut cfg, 0x20, PCI_BAR_MEM64_PREFETCH);
        }
        let raw_subsys = virtio.pci_subsystem_id();
        let subsys_id = if modern_subsys_id && raw_subsys < 0x40 {
            PCI_SUBSYS_VIRTIO_MODERN
        } else {
            raw_subsys
        };
        write_le16(&mut cfg, 0x2c, PCI_VENDOR_VIRTIO);
        write_le16(&mut cfg, 0x2e, subsys_id);
        cfg[0x34] = 0x40; // Capabilities pointer
        cfg[0x3c] = 0x00;
        cfg[0x3d] = 0x01; // INTA#

        if let Some(ref msix_state) = msix {
            virtio.attach_msix(Arc::clone(msix_state));
            // Cap 0 @ 0x40: MSI-X (len 12, next 0x50; Table in BAR1+0x0000, PBA in BAR1+0x4000)
            cfg[0x40] = PCI_CAP_ID_MSIX;
            cfg[0x41] = 0x50;
            write_le16(&mut cfg, 0x42, msix_state.control_word());
            write_le32(&mut cfg, 0x44, 0x0000_0001);
            write_le32(&mut cfg, 0x48, MSIX_PBA_OFFSET | 1);

            Self::write_virtio_cap(
                &mut cfg,
                0x50,
                0x60,
                16,
                VIRTIO_PCI_CAP_COMMON_CFG,
                0,
                PAGE16K_BAR0_COMMON_OFF,
                PAGE16K_BAR0_STRIDE,
            );
            Self::write_virtio_cap(
                &mut cfg,
                0x60,
                0x74,
                20,
                VIRTIO_PCI_CAP_NOTIFY_CFG,
                0,
                PAGE16K_BAR0_NOTIFY_OFF,
                PAGE16K_BAR0_STRIDE,
            );
            write_le32(&mut cfg, 0x60 + 16, VIRTIO_NOTIFY_MULT);
            Self::write_virtio_cap(
                &mut cfg,
                0x74,
                0x84,
                16,
                VIRTIO_PCI_CAP_ISR_CFG,
                0,
                PAGE16K_BAR0_ISR_OFF,
                PAGE16K_BAR0_STRIDE,
            );
            Self::write_virtio_cap(
                &mut cfg,
                0x84,
                if shm.is_some() { 0x94 } else { 0x00 },
                16,
                VIRTIO_PCI_CAP_DEVICE_CFG,
                0,
                PAGE16K_BAR0_DEVICE_OFF,
                PAGE16K_BAR0_STRIDE,
            );
            if let Some(ref sc) = shm {
                Self::write_virtio_cap(
                    &mut cfg,
                    0x94,
                    0x00,
                    24,
                    VIRTIO_PCI_CAP_SHARED_MEMORY_CFG,
                    4,
                    0,
                    sc.size as u32,
                );
                write_le32(&mut cfg, 0x94 + 16, 0);
                write_le32(&mut cfg, 0x94 + 20, (sc.size >> 32) as u32);
            }
        } else {
            Self::write_virtio_cap(
                &mut cfg,
                0x40,
                0x50,
                16,
                VIRTIO_PCI_CAP_COMMON_CFG,
                0,
                VIRTIO_COMMON_OFF,
                VIRTIO_COMMON_LEN,
            );
            Self::write_virtio_cap(
                &mut cfg,
                0x50,
                0x64,
                20,
                VIRTIO_PCI_CAP_NOTIFY_CFG,
                0,
                VIRTIO_NOTIFY_OFF,
                VIRTIO_NOTIFY_LEN,
            );
            write_le32(&mut cfg, 0x50 + 16, VIRTIO_NOTIFY_MULT);
            Self::write_virtio_cap(
                &mut cfg,
                0x64,
                0x74,
                16,
                VIRTIO_PCI_CAP_ISR_CFG,
                0,
                VIRTIO_ISR_OFF,
                VIRTIO_ISR_LEN,
            );
            Self::write_virtio_cap(
                &mut cfg,
                0x74,
                if shm.is_some() { 0x84 } else { 0x00 },
                16,
                VIRTIO_PCI_CAP_DEVICE_CFG,
                0,
                VIRTIO_DEVICE_OFF,
                VIRTIO_DEVICE_LEN,
            );
            if let Some(ref sc) = shm {
                Self::write_virtio_cap(
                    &mut cfg,
                    0x84,
                    0x00,
                    24,
                    VIRTIO_PCI_CAP_SHARED_MEMORY_CFG,
                    4,
                    0,
                    sc.size as u32,
                );
                write_le32(&mut cfg, 0x84 + 16, 0);
                write_le32(&mut cfg, 0x84 + 20, (sc.size >> 32) as u32);
            }
        }

        virtio.set_bus_master(false);
        Self {
            dev_num,
            config: cfg,
            active_bar0: 0,
            active_bar1: 0,
            active_bar4: 0,
            bar4_probing: false,
            msix,
            shm,
            virtio,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn write_virtio_cap(
        cfg: &mut [u8; 256],
        off: usize,
        next: u8,
        len: u8,
        cfg_type: u8,
        bar: u8,
        bar_offset: u32,
        bar_len: u32,
    ) {
        cfg[off] = PCI_CAP_ID_VNDR;
        cfg[off + 1] = next;
        cfg[off + 2] = len;
        cfg[off + 3] = cfg_type;
        cfg[off + 4] = bar;
        cfg[off + 5] = 0;
        cfg[off + 6] = 0;
        cfg[off + 7] = 0;
        write_le32(cfg, off + 8, bar_offset);
        write_le32(cfg, off + 12, bar_len);
    }

    fn bar0_size(&self) -> u64 {
        if self.msix.is_some() {
            PAGE16K_BAR0_SIZE
        } else {
            BAR0_SIZE
        }
    }

    fn bar0_mask(&self) -> u32 {
        if self.msix.is_some() {
            PAGE16K_BAR0_SIZE_MASK
        } else {
            BAR0_SIZE_MASK
        }
    }

    fn desired_bar0(&self) -> u64 {
        let cmd = read_le16(&self.config, 0x04);
        let mem_enabled = (cmd & PCI_COMMAND_MEMORY) != 0;
        let bar0 = read_le32(&self.config, 0x10);
        let bar_u64 = bar0 as u64;
        let size = self.bar0_size();
        let in_window = bar0 != self.bar0_mask()
            && bar_u64 >= PCIE_MMIO32_BASE
            && bar_u64
                .checked_add(size)
                .is_some_and(|end| end <= PCIE_MMIO32_BASE + PCIE_MMIO32_SIZE);
        if mem_enabled && in_window {
            bar_u64
        } else {
            0
        }
    }

    fn desired_bar1(&self) -> u64 {
        if self.msix.is_none() {
            return 0;
        }
        let cmd = read_le16(&self.config, 0x04);
        let mem_enabled = (cmd & PCI_COMMAND_MEMORY) != 0;
        let bar1 = read_le32(&self.config, 0x14);
        let bar_u64 = bar1 as u64;
        let in_window = bar1 != BAR1_MSIX_SIZE_MASK
            && bar_u64 >= PCIE_MMIO32_BASE
            && bar_u64
                .checked_add(BAR1_MSIX_SIZE)
                .is_some_and(|end| end <= PCIE_MMIO32_BASE + PCIE_MMIO32_SIZE);
        if mem_enabled && in_window {
            bar_u64
        } else {
            0
        }
    }

    fn desired_bar4(&self) -> Option<u64> {
        let sc = self.shm.as_ref()?;
        let cmd = read_le16(&self.config, 0x04);
        let mem_enabled = (cmd & PCI_COMMAND_MEMORY) != 0;
        if mem_enabled && self.bar4_probing {
            return None; // Preserve existing mapping while probing with MEM=1.
        }
        let lo = read_le32(&self.config, 0x20);
        let hi = read_le32(&self.config, 0x24);
        let mask = !(sc.bar_size - 1);
        let probe_lo = ((mask as u32) & !0x0f) | PCI_BAR_MEM64_PREFETCH;
        let probe_hi = (mask >> 32) as u32;
        let gpa = ((hi as u64) << 32) | ((lo & !0x0f) as u64);
        let not_probe = !(lo == probe_lo && hi == probe_hi);
        let in_window = not_probe
            && gpa >= PCIE_MMIO64_BASE
            && (gpa & (sc.bar_size - 1)) == 0
            && gpa
                .checked_add(sc.bar_size)
                .is_some_and(|end| end <= PCIE_MMIO64_BASE + PCIE_MMIO64_SIZE);
        Some(if mem_enabled && in_window { gpa } else { 0 })
    }

    fn apply_active_bar4(&mut self, desired: u64) {
        let Some(ref sc) = self.shm else {
            return;
        };
        if desired == self.active_bar4 {
            return;
        }
        let old = self.active_bar4;
        self.active_bar4 = desired;
        if old != 0 {
            sc.backend.on_unmap();
        }
        if desired != 0 {
            sc.backend.on_map(desired);
        }
    }

    fn config_read(&mut self, reg: usize, data: &mut [u8]) {
        if reg >= 256 {
            data.fill(0);
            return;
        }
        let msix_enabled = self.msix.as_ref().is_some_and(|m| m.enabled());
        let mut status = PCI_STATUS_CAP_LIST;
        if self.virtio.isr_pending() && !msix_enabled {
            status |= PCI_STATUS_INT_STATUS;
        }
        write_le16(&mut self.config, 0x06, status);
        if let Some(ref msix_state) = self.msix {
            write_le16(&mut self.config, 0x42, msix_state.control_word());
        }
        for (i, byte) in data.iter_mut().enumerate() {
            let idx = reg + i;
            *byte = if idx < 256 { self.config[idx] } else { 0 };
        }
    }

    fn config_write(&mut self, reg: usize, data: &[u8]) {
        if reg >= 256 {
            return;
        }
        let mut cmd_bytes = read_le16(&self.config, 0x04).to_le_bytes();
        let mut bar0_bytes = read_le32(&self.config, 0x10).to_le_bytes();
        let mut bar1_bytes = read_le32(&self.config, 0x14).to_le_bytes();
        let mut bar4_bytes = read_le32(&self.config, 0x20).to_le_bytes();
        let mut bar5_bytes = read_le32(&self.config, 0x24).to_le_bytes();
        let mut msix_ctrl_bytes = self
            .msix
            .as_ref()
            .map_or([0u8; 2], |m| m.control_word().to_le_bytes());
        let mut cmd_touched = false;
        let mut bar0_touched = false;
        let mut bar1_touched = false;
        let mut bar4_touched = false;
        let mut bar5_touched = false;
        let mut msix_ctrl_touched = false;

        for (i, &byte) in data.iter().enumerate() {
            let idx = reg + i;
            match idx {
                0x04 | 0x05 => {
                    cmd_bytes[idx - 0x04] = byte;
                    cmd_touched = true;
                }
                0x0c | 0x3c => self.config[idx] = byte,
                0x10..=0x13 => {
                    bar0_bytes[idx - 0x10] = byte;
                    bar0_touched = true;
                }
                0x14..=0x17 if self.msix.is_some() => {
                    bar1_bytes[idx - 0x14] = byte;
                    bar1_touched = true;
                }
                0x20..=0x23 if self.shm.is_some() => {
                    bar4_bytes[idx - 0x20] = byte;
                    bar4_touched = true;
                }
                0x24..=0x27 if self.shm.is_some() => {
                    bar5_bytes[idx - 0x24] = byte;
                    bar5_touched = true;
                }
                0x42 | 0x43 if self.msix.is_some() => {
                    msix_ctrl_bytes[idx - 0x42] = byte;
                    msix_ctrl_touched = true;
                }
                _ => {}
            }
        }

        if cmd_touched {
            let prev_cmd = read_le16(&self.config, 0x04);
            let cmd = u16::from_le_bytes(cmd_bytes) & PCI_COMMAND_WRITABLE;
            write_le16(&mut self.config, 0x04, cmd);
            if (prev_cmd & PCI_COMMAND_MEMORY) == 0 && (cmd & PCI_COMMAND_MEMORY) != 0 {
                // Enabling memory space exits any prior disabled-MEM probe state.
                self.bar4_probing = false;
            }
            self.virtio
                .set_intx_disabled((cmd & PCI_COMMAND_INTX_DISABLE) != 0);
            self.virtio
                .set_bus_master((cmd & PCI_COMMAND_BUS_MASTER) != 0);
        }

        if bar0_touched {
            let raw = u32::from_le_bytes(bar0_bytes);
            let masked = raw & self.bar0_mask();
            write_le32(&mut self.config, 0x10, masked);
        }

        if bar1_touched && self.msix.is_some() {
            let raw = u32::from_le_bytes(bar1_bytes);
            let masked = raw & BAR1_MSIX_SIZE_MASK;
            write_le32(&mut self.config, 0x14, masked);
        }

        if msix_ctrl_touched {
            if let Some(ref msix_state) = self.msix {
                let ctrl = u16::from_le_bytes(msix_ctrl_bytes);
                msix_state.set_control(ctrl);
                write_le16(&mut self.config, 0x42, msix_state.control_word());
            }
        }

        if bar4_touched || bar5_touched {
            if let Some(ref sc) = self.shm {
                let mask = !(sc.bar_size - 1);
                if bar4_touched {
                    let raw = u32::from_le_bytes(bar4_bytes);
                    let masked = ((raw & (mask as u32)) & !0x0f) | PCI_BAR_MEM64_PREFETCH;
                    write_le32(&mut self.config, 0x20, masked);
                    if (raw & !0x0f) == 0xffff_fff0 {
                        self.bar4_probing = true;
                    } else {
                        let hi = read_le32(&self.config, 0x24);
                        if hi != ((mask >> 32) as u32) {
                            self.bar4_probing = false;
                        }
                    }
                }
                if bar5_touched {
                    let raw = u32::from_le_bytes(bar5_bytes);
                    let masked = raw & ((mask >> 32) as u32);
                    write_le32(&mut self.config, 0x24, masked);
                    if raw == 0xffff_ffff {
                        self.bar4_probing = true;
                    } else {
                        let lo = read_le32(&self.config, 0x20);
                        let gpa = ((masked as u64) << 32) | ((lo & !0x0f) as u64);
                        let in_window = gpa >= PCIE_MMIO64_BASE
                            && (gpa & (sc.bar_size - 1)) == 0
                            && gpa
                                .checked_add(sc.bar_size)
                                .is_some_and(|e| e <= PCIE_MMIO64_BASE + PCIE_MMIO64_SIZE);
                        if in_window {
                            self.bar4_probing = false;
                        }
                    }
                }
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PciSlotSnapshot {
    pub dev_num: u8,
    pub config: [u8; 256],
    pub active_bar0: u64,
    pub active_bar1: u64,
    pub active_bar4: u64,
    pub msix: Option<MsixSnapshot>,
    pub virtio: VirtioPciSnapshot,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PciBusSnapshot {
    pub host_bridge_config: [u8; 256],
    pub slots: Vec<PciSlotSnapshot>,
}

pub struct PciBus {
    host_bridge: HostBridge,
    slots: Vec<PciSlot>,
    gicv2m: Option<Arc<Gicv2mFrame>>,
    modern_subsys_id: bool,
}

impl Default for PciBus {
    fn default() -> Self {
        Self::new()
    }
}

impl PciBus {
    pub fn new() -> Self {
        Self {
            host_bridge: HostBridge::new(),
            slots: Vec::new(),
            gicv2m: None,
            modern_subsys_id: false,
        }
    }

    pub fn enable_msix(&mut self, gicv2m: Arc<Gicv2mFrame>) {
        self.gicv2m = Some(gicv2m);
    }

    /// Advertise VirtIO 1.0 modern Subsystem Device ID `0x1100` (`>= 0x40`) for newly attached
    /// and existing VirtIO PCI slots, required by EDK2 `Virtio10Dxe` and Windows `virtio-win`.
    pub fn enable_modern_subsys_id(&mut self) {
        self.modern_subsys_id = true;
        for slot in &mut self.slots {
            let cur = read_le16(&slot.config, 0x2e);
            if cur < 0x40 {
                write_le16(&mut slot.config, 0x2e, PCI_SUBSYS_VIRTIO_MODERN);
            }
        }
    }

    pub fn has_slot(&self, dev_num: u8) -> bool {
        self.slots.iter().any(|s| s.dev_num == dev_num)
    }

    pub fn add_virtio_device_with_shm(
        &mut self,
        dev_num: u8,
        virtio: VirtioPciDevice,
        shm: Option<ShmBarConfig>,
    ) -> Result<(), String> {
        if dev_num == 0 || dev_num > 31 {
            return Err(format!("invalid PCI slot {dev_num} (must be 1..=31)"));
        }
        if self.slots.iter().any(|s| s.dev_num == dev_num) {
            return Err(format!("PCI slot {dev_num} already occupied"));
        }
        let msix = self
            .gicv2m
            .as_ref()
            .map(|g| Arc::new(MsixState::new(Arc::clone(g))));
        self.slots
            .push(PciSlot::new(dev_num, virtio, shm, msix, self.modern_subsys_id));
        Ok(())
    }

    pub fn poll_devices(&mut self, now_ms: u64, mem: &mut GuestRam) {
        for slot in &mut self.slots {
            slot.virtio.poll_rx(now_ms, mem);
        }
    }

    pub fn has_wisp_tx(&self) -> bool {
        self.slots.iter().any(|s| s.virtio.has_wisp_tx())
    }

    pub fn drain_wisp_tx_frame(&mut self) -> Option<Vec<u8>> {
        for slot in &mut self.slots {
            if let Some(frame) = slot.virtio.drain_wisp_tx_frame() {
                return Some(frame);
            }
        }
        None
    }

    pub fn push_wisp_rx_frame(&mut self, frame: &[u8]) {
        for slot in &mut self.slots {
            if slot.virtio.pci_device_id() == PCI_DEVICE_VIRTIO_NET {
                slot.virtio.push_wisp_rx_frame(frame);
                return;
            }
        }
    }

    pub fn set_wisp_connected(&mut self, connected: bool) {
        for slot in &mut self.slots {
            if slot.virtio.pci_device_id() == PCI_DEVICE_VIRTIO_NET {
                slot.virtio.set_wisp_connected(connected);
            }
        }
    }

    pub fn wisp_stream_rx_room(&self, stream_id: u32) -> Option<usize> {
        for slot in &self.slots {
            if slot.virtio.pci_device_id() == PCI_DEVICE_VIRTIO_NET {
                return slot.virtio.wisp_stream_rx_room(stream_id);
            }
        }
        None
    }

    pub fn has_pending_metal_req(&self) -> bool {
        self.slots
            .iter()
            .any(|s| s.virtio.pci_device_id() == PCI_DEVICE_VIRTIO_METAL && s.virtio.has_pending_metal_req())
    }

    pub fn take_metal_req(&mut self) -> Option<Vec<u8>> {
        for slot in &mut self.slots {
            if slot.virtio.pci_device_id() == PCI_DEVICE_VIRTIO_METAL {
                if let Some(req) = slot.virtio.take_metal_req() {
                    return Some(req);
                }
            }
        }
        None
    }

    pub fn metal_reset_gen(&self) -> u64 {
        for slot in &self.slots {
            if slot.virtio.pci_device_id() == PCI_DEVICE_VIRTIO_METAL {
                return slot.virtio.metal_reset_gen();
            }
        }
        0
    }

    pub fn set_metal_host_checkpoint(&mut self, blob: Vec<u8>) {
        for slot in &mut self.slots {
            if slot.virtio.pci_device_id() == PCI_DEVICE_VIRTIO_METAL {
                slot.virtio.set_metal_host_checkpoint(blob);
                return;
            }
        }
    }

    pub fn metal_push_input_events(&mut self, raw_events: &[u8]) -> u32 {
        for slot in &mut self.slots {
            if slot.virtio.pci_device_id() == PCI_DEVICE_VIRTIO_METAL {
                return slot.virtio.metal_push_input_events(raw_events);
            }
        }
        0
    }

    pub fn push_virtio_input_events(
        &mut self,
        profile: u8,
        events: &[VirtioInputEvent],
        mem: &mut GuestRam,
    ) -> bool {
        let mut delivered = false;
        for slot in &mut self.slots {
            if slot.virtio.pci_device_id() == PCI_DEVICE_VIRTIO_INPUT
                && slot.virtio.push_virtio_input_events(profile, events, mem)
            {
                delivered = true;
            }
        }
        delivered
    }

    pub fn metal_set_input_caps(&mut self, tier: u32, source_max_hz: u32, cap_flags: u32) {
        for slot in &mut self.slots {
            if slot.virtio.pci_device_id() == PCI_DEVICE_VIRTIO_METAL {
                slot.virtio
                    .metal_set_input_caps(tier, source_max_hz, cap_flags);
                return;
            }
        }
    }

    pub fn metal_clear_input_queue(&mut self) {
        for slot in &mut self.slots {
            if slot.virtio.pci_device_id() == PCI_DEVICE_VIRTIO_METAL {
                slot.virtio.metal_clear_input_queue();
                return;
            }
        }
    }

    pub fn flush_pending_metal_completions(&mut self, mem: &mut GuestRam) {
        for slot in &mut self.slots {
            if slot.virtio.pci_device_id() == PCI_DEVICE_VIRTIO_METAL {
                slot.virtio.flush_pending_metal_completions(mem);
            }
        }
    }

    pub fn complete_metal_req(
        &mut self,
        req_id: u64,
        status: i32,
        arg0: u64,
        arg1: u64,
        extra: &[u8],
        mem: &mut GuestRam,
    ) -> Result<(), String> {
        for slot in &mut self.slots {
            if slot.virtio.pci_device_id() == PCI_DEVICE_VIRTIO_METAL {
                return slot
                    .virtio
                    .complete_metal_req(req_id, status, arg0, arg1, extra, mem);
            }
        }
        Err("no VirtIO-Metal PCI device attached".to_string())
    }

    /// Return bitmask of asserted PCI INTx SPIs (bits 0..4 correspond to SPIs 3..7).
    pub fn intx_spi_levels(&self) -> [bool; 4] {
        let mut levels = [false; 4];
        for slot in &self.slots {
            if slot.virtio.irq_asserted() {
                let spi = pci_intx_spi(slot.dev_num, 1);
                let idx = (spi - 3) as usize;
                if idx < 4 {
                    levels[idx] = true;
                }
            }
        }
        levels
    }

    pub fn ecam_read(&mut self, offset: u64, data: &mut [u8]) {
        let bus = (offset >> 20) & 0xff;
        let dev = ((offset >> 15) & 0x1f) as u8;
        let func = (offset >> 12) & 0x07;
        let reg = (offset & 0xfff) as usize;
        if bus != 0 || func != 0 || reg.checked_add(data.len()).is_none_or(|e| e > 4096) {
            data.fill(0xff);
            return;
        }
        if dev == 0 {
            self.host_bridge.read(reg, data);
            return;
        }
        if let Some(slot) = self.slots.iter_mut().find(|s| s.dev_num == dev) {
            slot.config_read(reg, data);
        } else {
            data.fill(0xff);
        }
    }

    pub fn ecam_write(&mut self, offset: u64, data: &[u8]) {
        let bus = (offset >> 20) & 0xff;
        let dev = ((offset >> 15) & 0x1f) as u8;
        let func = (offset >> 12) & 0x07;
        let reg = (offset & 0xfff) as usize;
        if bus != 0 || func != 0 || reg.checked_add(data.len()).is_none_or(|e| e > 4096) {
            return;
        }
        if dev == 0 {
            self.host_bridge.write(reg, data);
            return;
        }
        let Some(idx) = self.slots.iter().position(|s| s.dev_num == dev) else {
            return;
        };
        self.slots[idx].config_write(reg, data);
        self.refresh_slot_bars(idx);
    }

    fn refresh_slot_bars(&mut self, idx: usize) {
        let my_bar0_size = self.slots[idx].bar0_size();
        let desired0 = self.slots[idx].desired_bar0();
        let overlaps0 = desired0 != 0
            && self.slots.iter().enumerate().any(|(i, s)| {
                let ov0 = i != idx
                    && s.active_bar0 != 0
                    && ranges_overlap(desired0, my_bar0_size, s.active_bar0, s.bar0_size());
                let ov1 = s.active_bar1 != 0
                    && ranges_overlap(desired0, my_bar0_size, s.active_bar1, BAR1_MSIX_SIZE);
                ov0 || ov1
            });
        self.slots[idx].active_bar0 = if overlaps0 { 0 } else { desired0 };

        let desired1 = self.slots[idx].desired_bar1();
        let overlaps1 = desired1 != 0
            && self.slots.iter().enumerate().any(|(i, s)| {
                let ov0 = s.active_bar0 != 0
                    && ranges_overlap(desired1, BAR1_MSIX_SIZE, s.active_bar0, s.bar0_size());
                let ov1 = i != idx
                    && s.active_bar1 != 0
                    && ranges_overlap(desired1, BAR1_MSIX_SIZE, s.active_bar1, BAR1_MSIX_SIZE);
                ov0 || ov1
            });
        self.slots[idx].active_bar1 = if overlaps1 { 0 } else { desired1 };

        if let Some(desired4) = self.slots[idx].desired_bar4() {
            let my_size = self.slots[idx]
                .shm
                .as_ref()
                .map(|s| s.bar_size)
                .unwrap_or(0);
            let overlaps4 = desired4 != 0
                && self.slots.iter().enumerate().any(|(i, s)| {
                    if i == idx || s.active_bar4 == 0 {
                        return false;
                    }
                    let other_sz = s.shm.as_ref().map(|sc| sc.bar_size).unwrap_or(0);
                    ranges_overlap(desired4, my_size, s.active_bar4, other_sz)
                });
            let final4 = if overlaps4 { 0 } else { desired4 };
            self.slots[idx].apply_active_bar4(final4);
        }
    }

    pub fn bar_read(&mut self, addr: u64, data: &mut [u8]) {
        for slot in &mut self.slots {
            let base = slot.active_bar0;
            let b0_size = slot.bar0_size();
            if base != 0 && addr >= base {
                if let Some(end) = addr.checked_add(data.len() as u64) {
                    if end <= base + b0_size {
                        slot.virtio.bar_read(addr - base, data);
                        return;
                    }
                }
            }
            let base1 = slot.active_bar1;
            if base1 != 0 && addr >= base1 {
                if let Some(ref msix) = slot.msix {
                    if let Some(end) = addr.checked_add(data.len() as u64) {
                        if end <= base1 + BAR1_MSIX_SIZE {
                            msix.bar_read(addr - base1, data);
                            return;
                        }
                    }
                }
            }
        }
        data.fill(0);
    }

    pub fn bar_write(&mut self, addr: u64, data: &[u8], mem: &mut GuestRam) {
        for slot in &mut self.slots {
            let base = slot.active_bar0;
            let b0_size = slot.bar0_size();
            if base != 0 && addr >= base {
                if let Some(end) = addr.checked_add(data.len() as u64) {
                    if end <= base + b0_size {
                        slot.virtio.bar_write(addr - base, data, mem);
                        return;
                    }
                }
            }
            let base1 = slot.active_bar1;
            if base1 != 0 && addr >= base1 {
                if let Some(ref msix) = slot.msix {
                    if let Some(end) = addr.checked_add(data.len() as u64) {
                        if end <= base1 + BAR1_MSIX_SIZE {
                            msix.bar_write(addr - base1, data);
                            return;
                        }
                    }
                }
            }
        }
    }

    pub fn bar64_read(&self, addr: u64, data: &mut [u8]) {
        for slot in &self.slots {
            let base = slot.active_bar4;
            if base != 0 && addr >= base {
                if let Some(ref sc) = slot.shm {
                    if let Some(end) = addr.checked_add(data.len() as u64) {
                        if end <= base.saturating_add(sc.size) {
                            sc.backend.read(addr - base, data);
                            return;
                        }
                    }
                }
            }
        }
        data.fill(0);
    }

    pub fn bar64_write(&self, addr: u64, data: &[u8]) {
        for slot in &self.slots {
            let base = slot.active_bar4;
            if base != 0 && addr >= base {
                if let Some(ref sc) = slot.shm {
                    if let Some(end) = addr.checked_add(data.len() as u64) {
                        if end <= base.saturating_add(sc.size) {
                            sc.backend.write(addr - base, data);
                            return;
                        }
                    }
                }
            }
        }
    }

    pub fn check_metal_snapshot_idle(&self) -> Result<(), String> {
        for slot in &self.slots {
            if slot.virtio.pci_device_id() == PCI_DEVICE_VIRTIO_METAL {
                if slot.bar4_probing {
                    return Err(format!(
                        "cannot snapshot PCI slot {} while BAR4 probe is in progress",
                        slot.dev_num
                    ));
                }
                slot.virtio.check_metal_snapshot_idle()?;
            }
        }
        Ok(())
    }

    pub fn snapshot(&self) -> Result<PciBusSnapshot, String> {
        let mut slots = Vec::with_capacity(self.slots.len());
        for slot in &self.slots {
            let virtio = slot.virtio.snapshot()?;
            if let Some(ref sc) = slot.shm {
                if slot.bar4_probing {
                    return Err(format!(
                        "cannot snapshot PCI slot {} while BAR4 probe is in progress",
                        slot.dev_num
                    ));
                }
                match virtio.device {
                    VirtioDeviceSnapshot::Metal(ref metal) if metal.shm_size == sc.size => {}
                    _ => {
                        return Err(format!(
                            "cannot snapshot PCI slot {} with active shared memory BAR4",
                            slot.dev_num
                        ));
                    }
                }
            } else if matches!(virtio.device, VirtioDeviceSnapshot::Metal(_)) {
                return Err(format!(
                    "cannot snapshot VirtIO-Metal on PCI slot {} without SHM BAR4",
                    slot.dev_num
                ));
            }
            let mut config = slot.config;
            let msix = slot.msix.as_ref().map(|m| {
                write_le16(&mut config, 0x42, m.control_word());
                m.snapshot()
            });
            slots.push(PciSlotSnapshot {
                dev_num: slot.dev_num,
                config,
                active_bar0: slot.active_bar0,
                active_bar1: slot.active_bar1,
                active_bar4: slot.active_bar4,
                msix,
                virtio,
            });
        }
        Ok(PciBusSnapshot {
            host_bridge_config: self.host_bridge.config,
            slots,
        })
    }

    pub fn from_snapshot(
        snap: &PciBusSnapshot,
        backends: Vec<Box<dyn BlockBackend>>,
        mem: &GuestRam,
    ) -> Result<Self, String> {
        Self::from_snapshot_with_net(
            snap,
            backends,
            |_net| Err("snapshot contains VirtIO-Net device but no net factory was provided".to_string()),
            mem,
        )
    }

    pub fn from_snapshot_with_net<F>(
        snap: &PciBusSnapshot,
        backends: Vec<Box<dyn BlockBackend>>,
        net_factory: F,
        mem: &GuestRam,
    ) -> Result<Self, String>
    where
        F: FnMut(&VirtioNetSnapshot) -> Result<Box<dyn VirtioDevice>, String>,
    {
        Self::from_snapshot_with_devices(
            snap,
            backends,
            net_factory,
            |_metal| {
                Err("snapshot contains VirtIO-Metal device but no metal factory was provided"
                    .to_string())
            },
            mem,
        )
    }

    pub fn from_snapshot_with_devices<FN, FM>(
        snap: &PciBusSnapshot,
        backends: Vec<Box<dyn BlockBackend>>,
        net_factory: FN,
        metal_factory: FM,
        mem: &GuestRam,
    ) -> Result<Self, String>
    where
        FN: FnMut(&VirtioNetSnapshot) -> Result<Box<dyn VirtioDevice>, String>,
        FM: FnMut(&VirtioMetalSnapshot) -> Result<(Box<dyn VirtioDevice>, ShmBarConfig), String>,
    {
        Self::from_snapshot_with_devices_and_msi(snap, backends, net_factory, metal_factory, mem, None)
    }

    pub fn from_snapshot_with_devices_and_msi<FN, FM>(
        snap: &PciBusSnapshot,
        backends: Vec<Box<dyn BlockBackend>>,
        mut net_factory: FN,
        mut metal_factory: FM,
        mem: &GuestRam,
        gicv2m: Option<Arc<Gicv2mFrame>>,
    ) -> Result<Self, String>
    where
        FN: FnMut(&VirtioNetSnapshot) -> Result<Box<dyn VirtioDevice>, String>,
        FM: FnMut(&VirtioMetalSnapshot) -> Result<(Box<dyn VirtioDevice>, ShmBarConfig), String>,
    {
        let blk_slots = snap
            .slots
            .iter()
            .filter(|s| matches!(s.virtio.device, VirtioDeviceSnapshot::Blk(_)))
            .count();
        let net_slots = snap
            .slots
            .iter()
            .filter(|s| matches!(s.virtio.device, VirtioDeviceSnapshot::Net(_)))
            .count();
        let metal_slots = snap
            .slots
            .iter()
            .filter(|s| matches!(s.virtio.device, VirtioDeviceSnapshot::Metal(_)))
            .count();
        if net_slots > 1 {
            return Err(format!(
                "snapshot contains {net_slots} VirtIO-Net devices (maximum 1 supported)"
            ));
        }
        if metal_slots > 1 {
            return Err(format!(
                "snapshot contains {metal_slots} VirtIO-Metal devices (maximum 1 supported)"
            ));
        }
        if blk_slots != backends.len() {
            return Err(format!(
                "snapshot requires {blk_slots} block device(s), got {}",
                backends.len()
            ));
        }
        let mut host_bridge = HostBridge::new();
        host_bridge.config = snap.host_bridge_config;

        let mut backend_iter = backends.into_iter();
        let mut slots = Vec::with_capacity(snap.slots.len());
        for slot_snap in &snap.slots {
            if slot_snap.dev_num == 0 || slot_snap.dev_num > 31 {
                return Err(format!(
                    "invalid PCI slot {} in snapshot",
                    slot_snap.dev_num
                ));
            }
            if slots.iter().any(|s: &PciSlot| s.dev_num == slot_snap.dev_num) {
                return Err(format!(
                    "duplicate PCI slot {} in snapshot",
                    slot_snap.dev_num
                ));
            }
            let (virtio, shm) = match slot_snap.virtio.device {
                VirtioDeviceSnapshot::Blk(_) => {
                    let backend = backend_iter
                        .next()
                        .ok_or_else(|| "missing block backend for snapshot slot".to_string())?;
                    (
                        VirtioPciDevice::from_snapshot(&slot_snap.virtio, backend, mem)?,
                        None,
                    )
                }
                VirtioDeviceSnapshot::Net(ref net_snap) => {
                    let net_dev = net_factory(net_snap)?;
                    (
                        VirtioPciDevice::from_snapshot_device(&slot_snap.virtio, net_dev, mem)?,
                        None,
                    )
                }
                VirtioDeviceSnapshot::Metal(ref metal_snap) => {
                    if metal_snap.shm_size == 0
                        || (metal_snap.shm_size & (SHM_PAGE_ALIGN - 1)) != 0
                        || metal_snap.shm_size > MAX_SNAPSHOT_METAL_SHM_BYTES
                    {
                        return Err(format!(
                            "invalid VirtIO-Metal SHM size {:#x} in snapshot",
                            metal_snap.shm_size
                        ));
                    }
                    for (q_idx, q) in slot_snap.virtio.queues.iter().enumerate() {
                        if q.next_avail != q.next_used {
                            return Err(format!(
                                "snapshot VirtIO-Metal VQ{q_idx} has unconsumed descriptors"
                            ));
                        }
                    }
                    let (metal_dev, shm_cfg) = metal_factory(metal_snap)?;
                    if shm_cfg.size != metal_snap.shm_size {
                        return Err(format!(
                            "metal factory SHM size {:#x} does not match snapshot {:#x}",
                            shm_cfg.size, metal_snap.shm_size
                        ));
                    }
                    (
                        VirtioPciDevice::from_snapshot_device(&slot_snap.virtio, metal_dev, mem)?,
                        Some(shm_cfg),
                    )
                }
                VirtioDeviceSnapshot::Rng(ref rng_snap) => {
                    let rng_dev = Box::new(VirtioRng::from_snapshot(rng_snap));
                    (
                        VirtioPciDevice::from_snapshot_device(&slot_snap.virtio, rng_dev, mem)?,
                        None,
                    )
                }
                VirtioDeviceSnapshot::Input(ref input_snap) => {
                    let input_dev = Box::new(VirtioInput::from_snapshot(input_snap)?);
                    (
                        VirtioPciDevice::from_snapshot_device(&slot_snap.virtio, input_dev, mem)?,
                        None,
                    )
                }
            };
            let vendor = read_le16(&slot_snap.config, 0x00);
            let dev_id = read_le16(&slot_snap.config, 0x02);
            if vendor != PCI_VENDOR_VIRTIO || dev_id != virtio.pci_device_id() {
                return Err(format!(
                    "snapshot PCI slot {} device ID {vendor:#06x}:{dev_id:#06x} does not match VirtIO device {:#06x}",
                    slot_snap.dev_num,
                    virtio.pci_device_id()
                ));
            }
            let msix_state = match (&gicv2m, &slot_snap.msix) {
                (Some(g), Some(msnap)) => {
                    let m = Arc::new(MsixState::new(Arc::clone(g)));
                    m.restore(msnap);
                    Some(m)
                }
                (Some(g), None) => Some(Arc::new(MsixState::new(Arc::clone(g)))),
                (None, Some(_)) => {
                    return Err(format!(
                        "snapshot PCI slot {} contains MSI-X state without GICv2m frame",
                        slot_snap.dev_num
                    ));
                }
                (None, None) => {
                    if slot_snap.active_bar1 != 0 {
                        return Err(format!(
                            "snapshot PCI slot {} has non-zero active_bar1 without MSI-X",
                            slot_snap.dev_num
                        ));
                    }
                    None
                }
            };
            // Build canonical read-only PCI config space (caps, class, header, SHM cap) so
            // tampered capability lists or immutable registers cannot slip in via snapshots.
            let mut slot = PciSlot::new(slot_snap.dev_num, virtio, shm, msix_state, false);
            if slot_snap.config[0x40..] != slot.config[0x40..] {
                return Err(format!(
                    "snapshot PCI slot {} capability list disagrees with device configuration",
                    slot_snap.dev_num
                ));
            }
            // Restore only guest-writable PCI config registers and re-derive BAR/command invariants.
            let cmd = read_le16(&slot_snap.config, 0x04) & PCI_COMMAND_WRITABLE;
            write_le16(&mut slot.config, 0x04, cmd);
            slot.config[0x0c] = slot_snap.config[0x0c];
            slot.config[0x3c] = slot_snap.config[0x3c];
            let bar0 = read_le32(&slot_snap.config, 0x10) & slot.bar0_mask();
            write_le32(&mut slot.config, 0x10, bar0);
            if slot.msix.is_some() {
                let bar1 = read_le32(&slot_snap.config, 0x14) & BAR1_MSIX_SIZE_MASK;
                write_le32(&mut slot.config, 0x14, bar1);
            }
            slot.virtio
                .set_intx_disabled((cmd & PCI_COMMAND_INTX_DISABLE) != 0);
            slot.virtio
                .set_bus_master((cmd & PCI_COMMAND_BUS_MASTER) != 0);
            let my_bar0_size = slot.bar0_size();
            slot.active_bar0 = slot.desired_bar0();
            if slot.active_bar0 != 0
                && slots.iter().any(|s: &PciSlot| {
                    let ov0 = s.active_bar0 != 0
                        && ranges_overlap(slot.active_bar0, my_bar0_size, s.active_bar0, s.bar0_size());
                    let ov1 = s.active_bar1 != 0
                        && ranges_overlap(slot.active_bar0, my_bar0_size, s.active_bar1, BAR1_MSIX_SIZE);
                    ov0 || ov1
                })
            {
                return Err(format!(
                    "overlapping PCI BAR0 {:#x} in snapshot",
                    slot.active_bar0
                ));
            }
            if slot.msix.is_some() {
                slot.active_bar1 = slot.desired_bar1();
                if slot.active_bar1 != slot_snap.active_bar1 {
                    return Err(format!(
                        "snapshot PCI slot {} active_bar1 {:#x} disagrees with config space {:#x}",
                        slot.dev_num, slot_snap.active_bar1, slot.active_bar1
                    ));
                }
                if slot.active_bar1 != 0
                    && ((slot.active_bar0 != 0
                        && ranges_overlap(slot.active_bar1, BAR1_MSIX_SIZE, slot.active_bar0, my_bar0_size))
                        || slots.iter().any(|s: &PciSlot| {
                            let ov0 = s.active_bar0 != 0
                                && ranges_overlap(
                                    slot.active_bar1,
                                    BAR1_MSIX_SIZE,
                                    s.active_bar0,
                                    s.bar0_size(),
                                );
                            let ov1 = s.active_bar1 != 0
                                && ranges_overlap(
                                    slot.active_bar1,
                                    BAR1_MSIX_SIZE,
                                    s.active_bar1,
                                    BAR1_MSIX_SIZE,
                                );
                            ov0 || ov1
                        }))
                {
                    return Err(format!(
                        "overlapping PCI BAR1 {:#x} in snapshot",
                        slot.active_bar1
                    ));
                }
            }
            if let Some(ref sc) = slot.shm {
                let bar_size = sc.bar_size;
                let mask = !(bar_size - 1);
                let lo = ((read_le32(&slot_snap.config, 0x20) & (mask as u32)) & !0x0f)
                    | PCI_BAR_MEM64_PREFETCH;
                let hi = read_le32(&slot_snap.config, 0x24) & ((mask >> 32) as u32);
                write_le32(&mut slot.config, 0x20, lo);
                write_le32(&mut slot.config, 0x24, hi);
                let desired4 = slot.desired_bar4().unwrap_or(0);
                if desired4 != slot_snap.active_bar4 {
                    return Err(format!(
                        "snapshot PCI slot {} active_bar4 {:#x} disagrees with config space {desired4:#x}",
                        slot.dev_num, slot_snap.active_bar4
                    ));
                }
                if desired4 != 0
                    && slots.iter().any(|s: &PciSlot| {
                        if s.active_bar4 == 0 {
                            return false;
                        }
                        let other_sz = s.shm.as_ref().map(|c| c.bar_size).unwrap_or(0);
                        ranges_overlap(desired4, bar_size, s.active_bar4, other_sz)
                    })
                {
                    return Err(format!(
                        "overlapping PCI BAR4 {desired4:#x} in snapshot"
                    ));
                }
                slot.apply_active_bar4(desired4);
            } else if slot_snap.active_bar4 != 0 {
                return Err(format!(
                    "snapshot PCI slot {} has non-zero active_bar4 without SHM device",
                    slot.dev_num
                ));
            }
            slots.push(slot);
        }
        Ok(Self {
            host_bridge,
            slots,
            gicv2m,
            modern_subsys_id: false,
        })
    }
}

fn ranges_overlap(a_start: u64, a_len: u64, b_start: u64, b_len: u64) -> bool {
    let a_end = a_start.saturating_add(a_len);
    let b_end = b_start.saturating_add(b_len);
    a_start < b_end && b_start < a_end
}
