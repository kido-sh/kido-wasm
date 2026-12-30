//! Generic ARM GICv2m MSI frame, PCIe MSI-X capability/table/PBA state,
//! and 16 KiB-page-aligned VirtIO-PCI BAR0/BAR1 layout constants.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Default guest physical address of the ARM GICv2m MSI frame.
/// Placed at a 64 KiB boundary between PL031 (`0x0901_0000`) and `GICR_HIGH_BASE` (`0x0a00_0000`).
pub const GICV2M_BASE: u64 = 0x0902_0000;
/// Guest physical address of the standard ARM64 `virt` GICv2m MSI frame for UEFI/ACPI guests
/// (avoids QEMU `fw_cfg` MMIO at `0x0902_0000`).
pub const UEFI_GICV2M_BASE: u64 = 0x0802_0000;
pub const GICV2M_SIZE: u64 = 0x0001_0000;

/// First GICv2m SPI INTID (64 = SPI 32).
pub const GICV2M_SPI_BASE_INTID: u32 = 64;
/// Number of SPIs managed by the GICv2m frame (INTIDs 64..128 fit inside `VGIC_NR_IRQS = 128`).
pub const GICV2M_SPI_COUNT: u32 = 64;

pub const GICV2M_REG_TYPER: u64 = 0x008;
pub const GICV2M_REG_SETSPI_NS: u64 = 0x040;
pub const GICV2M_REG_IIDR: u64 = 0xFCC;

/// Bit 31 (`kTypeRegisterValidMask`) alongside standard ARM GICv2m `[25:16]` base INTID
/// and `[9:0]` count in `MSI_TYPER`.
pub const GICV2M_TYPER_VALID: u32 = 1 << 31;

/// ARM Ltd JEP106 implementer ID (`0x43b`) for GICv2m `MSI_IIDR`.
const GICV2M_IIDR_ARM: u32 = 0x0000_043b;

/// 16 KiB-page-aligned VirtIO BAR0 layout for MSI-X PCIe buses (64 KiB total, 16 KiB per cap).
pub const PAGE16K_BAR0_SIZE: u64 = 0x1_0000;
pub const PAGE16K_BAR0_SIZE_MASK: u32 = !(PAGE16K_BAR0_SIZE as u32 - 1);
pub const PAGE16K_BAR0_STRIDE: u32 = 0x4000;
pub const PAGE16K_BAR0_COMMON_OFF: u32 = 0x0000;
pub const PAGE16K_BAR0_NOTIFY_OFF: u32 = 0x4000;
pub const PAGE16K_BAR0_ISR_OFF: u32 = 0x8000;
pub const PAGE16K_BAR0_DEVICE_OFF: u32 = 0xc000;

/// Dedicated 32 KiB BAR1 for PCIe MSI-X Table (`0x0000`) and PBA (`0x4000`).
pub const BAR1_MSIX_SIZE: u64 = 0x8000;
pub const BAR1_MSIX_SIZE_MASK: u32 = !(BAR1_MSIX_SIZE as u32 - 1);
pub const MSIX_PBA_OFFSET: u32 = 0x4000;
pub const MSIX_VECTORS: usize = 8;

pub const PCI_CAP_ID_MSIX: u8 = 0x11;
pub const PCI_MSIX_ENABLE: u16 = 1 << 15;
pub const PCI_MSIX_FUNC_MASK: u16 = 1 << 14;
const PCI_MSIX_TABLE_MASK_BIT: u32 = 1;

/// Backend that injects an edge-triggered GIC SPI (`spi = intid - 32`).
pub trait MsiBackend: Send + Sync {
    fn inject_msi_spi(&self, spi: u32);
}

/// Minimal ARM GICv2m MSI frame (`MSI_TYPER`, `MSI_SETSPI_NS`, `MSI_IIDR`).
pub struct Gicv2mFrame {
    base: u64,
    spi_base_intid: u32,
    spi_count: u32,
    backend: Arc<dyn MsiBackend>,
    msi_count: AtomicU64,
}

impl Gicv2mFrame {
    pub fn new(backend: Arc<dyn MsiBackend>) -> Self {
        Self::new_at_base(GICV2M_BASE, backend)
    }

    pub fn new_at_base(base: u64, backend: Arc<dyn MsiBackend>) -> Self {
        Self {
            base,
            spi_base_intid: GICV2M_SPI_BASE_INTID,
            spi_count: GICV2M_SPI_COUNT,
            backend,
            msi_count: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn base(&self) -> u64 {
        self.base
    }

    #[inline]
    fn typer_value(&self) -> u32 {
        GICV2M_TYPER_VALID | ((self.spi_base_intid & 0x3ff) << 16) | (self.spi_count & 0x3ff)
    }

    pub fn read(&self, offset: u64, data: &mut [u8]) {
        let aligned = offset & !3;
        let word = match aligned {
            GICV2M_REG_TYPER => self.typer_value(),
            GICV2M_REG_IIDR => GICV2M_IIDR_ARM,
            _ => 0,
        };
        let bytes = word.to_le_bytes();
        let shift = (offset & 3) as usize;
        for (i, out) in data.iter_mut().enumerate() {
            *out = bytes.get(shift + i).copied().unwrap_or(0);
        }
    }

    pub fn write(&self, offset: u64, data: &[u8]) {
        if offset == GICV2M_REG_SETSPI_NS && (data.len() == 4 || data.len() == 2) {
            let mut raw = [0u8; 4];
            raw[..data.len()].copy_from_slice(data);
            let intid = u32::from_le_bytes(raw) & 0x3ff;
            self.trigger_intid(intid);
        }
    }

    /// Delivers a PCIe MSI/MSI-X message targeting this GICv2m frame.
    pub fn send_msi(&self, addr: u64, data: u32) -> bool {
        if addr != self.base + GICV2M_REG_SETSPI_NS {
            return false;
        }
        self.trigger_intid(data & 0x3ff)
    }

    fn trigger_intid(&self, intid: u32) -> bool {
        if intid < self.spi_base_intid || intid >= self.spi_base_intid + self.spi_count {
            return false;
        }
        self.msi_count.fetch_add(1, Ordering::Relaxed);
        self.backend.inject_msi_spi(intid - 32);
        true
    }

    pub fn msi_count(&self) -> u64 {
        self.msi_count.load(Ordering::Relaxed)
    }

    pub fn set_msi_count(&self, count: u64) {
        self.msi_count.store(count, Ordering::Relaxed);
    }
}

struct MsixInner {
    enabled: bool,
    func_mask: bool,
    table: [[u32; 4]; MSIX_VECTORS],
    pba: u64,
}

/// Serializable MSI-X capability, vector table, and PBA state for a PCI slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MsixSnapshot {
    pub enabled: bool,
    pub func_mask: bool,
    pub table: [[u32; 4]; MSIX_VECTORS],
    pub pba: u64,
}

/// Per-PCI-slot MSI-X capability, vector table, PBA, and GICv2m delivery state.
pub struct MsixState {
    enabled_fast: AtomicBool,
    inner: Mutex<MsixInner>,
    gicv2m: Arc<Gicv2mFrame>,
}

impl MsixState {
    pub fn new(gicv2m: Arc<Gicv2mFrame>) -> Self {
        let mut table = [[0u32; 4]; MSIX_VECTORS];
        for entry in &mut table {
            entry[3] = PCI_MSIX_TABLE_MASK_BIT;
        }
        Self {
            enabled_fast: AtomicBool::new(false),
            inner: Mutex::new(MsixInner {
                enabled: false,
                func_mask: false,
                table,
                pba: 0,
            }),
            gicv2m,
        }
    }

    #[inline]
    pub fn enabled(&self) -> bool {
        self.enabled_fast.load(Ordering::Acquire)
    }

    #[inline]
    pub fn num_vectors(&self) -> u16 {
        MSIX_VECTORS as u16
    }

    pub fn control_word(&self) -> u16 {
        let st = self.inner.lock().unwrap();
        let mut ctrl = (MSIX_VECTORS as u16) - 1;
        if st.enabled {
            ctrl |= PCI_MSIX_ENABLE;
        }
        if st.func_mask {
            ctrl |= PCI_MSIX_FUNC_MASK;
        }
        ctrl
    }

    pub fn set_control(&self, ctrl: u16) {
        let pending = {
            let mut st = self.inner.lock().unwrap();
            st.enabled = (ctrl & PCI_MSIX_ENABLE) != 0;
            st.func_mask = (ctrl & PCI_MSIX_FUNC_MASK) != 0;
            self.enabled_fast.store(st.enabled, Ordering::Release);
            Self::take_deliverable_pending(&mut st)
        };
        for (addr, data) in pending {
            let _ = self.gicv2m.send_msi(addr, data);
        }
    }

    pub fn reset_pba(&self) {
        let mut st = self.inner.lock().unwrap();
        st.pba = 0;
    }

    pub fn snapshot(&self) -> MsixSnapshot {
        let st = self.inner.lock().unwrap();
        MsixSnapshot {
            enabled: st.enabled,
            func_mask: st.func_mask,
            table: st.table,
            pba: st.pba,
        }
    }

    pub fn restore(&self, snap: &MsixSnapshot) {
        let mut st = self.inner.lock().unwrap();
        st.enabled = snap.enabled;
        st.func_mask = snap.func_mask;
        st.table = snap.table;
        for entry in &mut st.table {
            entry[3] &= PCI_MSIX_TABLE_MASK_BIT;
        }
        let pba_mask = if MSIX_VECTORS >= 64 {
            u64::MAX
        } else {
            (1u64 << MSIX_VECTORS) - 1
        };
        st.pba = snap.pba & pba_mask;
        self.enabled_fast.store(st.enabled, Ordering::Release);
    }

    /// Fires MSI-X vector `vector` if MSI-X is enabled.
    /// Returns `true` when MSI-X is enabled (caller must suppress legacy INTx).
    pub fn fire(&self, vector: u16) -> bool {
        let msg = {
            let mut st = self.inner.lock().unwrap();
            if !st.enabled {
                return false;
            }
            let v = vector as usize;
            if v >= MSIX_VECTORS {
                return true;
            }
            if st.func_mask || (st.table[v][3] & PCI_MSIX_TABLE_MASK_BIT) != 0 {
                st.pba |= 1u64 << v;
                return true;
            }
            st.pba &= !(1u64 << v);
            let addr = ((st.table[v][1] as u64) << 32) | (st.table[v][0] as u64);
            let data = st.table[v][2];
            Some((addr, data))
        };
        if let Some((addr, data)) = msg {
            let _ = self.gicv2m.send_msi(addr, data);
        }
        true
    }

    pub fn bar_read(&self, offset: u64, data: &mut [u8]) {
        let st = self.inner.lock().unwrap();
        let table_bytes = (MSIX_VECTORS * 16) as u64;
        let pba_base = MSIX_PBA_OFFSET as u64;
        if offset < table_bytes {
            for (i, byte) in data.iter_mut().enumerate() {
                let a = offset as usize + i;
                if a < MSIX_VECTORS * 16 {
                    let vec = a >> 4;
                    let word = (a >> 2) & 3;
                    let shift = (a & 3) * 8;
                    *byte = (st.table[vec][word] >> shift) as u8;
                } else {
                    *byte = 0;
                }
            }
        } else if offset >= pba_base && offset < pba_base + 8 {
            let pba_bytes = st.pba.to_le_bytes();
            let rel = (offset - pba_base) as usize;
            for (i, byte) in data.iter_mut().enumerate() {
                *byte = pba_bytes.get(rel + i).copied().unwrap_or(0);
            }
        } else {
            data.fill(0);
        }
    }

    pub fn bar_write(&self, offset: u64, data: &[u8]) {
        let table_bytes = (MSIX_VECTORS * 16) as u64;
        if offset >= table_bytes {
            return;
        }
        let pending = {
            let mut st = self.inner.lock().unwrap();
            for (i, &byte) in data.iter().enumerate() {
                let a = offset as usize + i;
                if a >= MSIX_VECTORS * 16 {
                    break;
                }
                let vec = a >> 4;
                let word = (a >> 2) & 3;
                let shift = (a & 3) * 8;
                if word < 3 {
                    let mask = !(0xffu32 << shift);
                    st.table[vec][word] = (st.table[vec][word] & mask) | ((byte as u32) << shift);
                } else if shift == 0 {
                    st.table[vec][3] = (byte as u32) & PCI_MSIX_TABLE_MASK_BIT;
                }
            }
            Self::take_deliverable_pending(&mut st)
        };
        for (addr, data) in pending {
            let _ = self.gicv2m.send_msi(addr, data);
        }
    }

    fn take_deliverable_pending(st: &mut MsixInner) -> Vec<(u64, u32)> {
        let mut out = Vec::new();
        if !st.enabled || st.func_mask || st.pba == 0 {
            return out;
        }
        for v in 0..MSIX_VECTORS {
            let bit = 1u64 << v;
            if (st.pba & bit) != 0 && (st.table[v][3] & PCI_MSIX_TABLE_MASK_BIT) == 0 {
                st.pba &= !bit;
                let addr = ((st.table[v][1] as u64) << 32) | (st.table[v][0] as u64);
                let data = st.table[v][2];
                out.push((addr, data));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockMsiBackend {
        spis: Mutex<Vec<u32>>,
    }

    impl MockMsiBackend {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                spis: Mutex::new(Vec::new()),
            })
        }

        fn take(&self) -> Vec<u32> {
            std::mem::take(&mut *self.spis.lock().unwrap())
        }
    }

    impl MsiBackend for MockMsiBackend {
        fn inject_msi_spi(&self, spi: u32) {
            self.spis.lock().unwrap().push(spi);
        }
    }

    #[test]
    fn gicv2m_typer_iidr_and_setspi_injection() {
        let backend = MockMsiBackend::new();
        let gicv2m = Gicv2mFrame::new(backend.clone());

        let mut buf = [0u8; 4];
        gicv2m.read(GICV2M_REG_TYPER, &mut buf);
        assert_eq!(
            u32::from_le_bytes(buf),
            GICV2M_TYPER_VALID | (GICV2M_SPI_BASE_INTID << 16) | GICV2M_SPI_COUNT
        );

        gicv2m.read(GICV2M_REG_IIDR, &mut buf);
        assert_eq!(u32::from_le_bytes(buf), GICV2M_IIDR_ARM);

        // In-range INTIDs inject SPI = intid - 32; out-of-range INTIDs are ignored.
        gicv2m.write(GICV2M_REG_SETSPI_NS, &64u32.to_le_bytes());
        gicv2m.write(GICV2M_REG_SETSPI_NS, &127u32.to_le_bytes());
        gicv2m.write(GICV2M_REG_SETSPI_NS, &63u32.to_le_bytes());
        gicv2m.write(GICV2M_REG_SETSPI_NS, &128u32.to_le_bytes());
        assert_eq!(backend.take(), vec![32, 95]);
        assert_eq!(gicv2m.msi_count(), 2);

        // Wrong target address is rejected by send_msi.
        assert!(!gicv2m.send_msi(GICV2M_BASE, 72));
        assert!(gicv2m.send_msi(GICV2M_BASE + GICV2M_REG_SETSPI_NS, 72));
        assert_eq!(backend.take(), vec![40]);
    }

    #[test]
    fn msix_table_masking_pba_and_flush_on_unmask() {
        let backend = MockMsiBackend::new();
        let gicv2m = Arc::new(Gicv2mFrame::new(backend.clone()));
        let msix = MsixState::new(gicv2m);

        // Initially disabled: fire() returns false so caller can fall back to INTx.
        assert!(!msix.enabled());
        assert!(!msix.fire(0));
        assert!(backend.take().is_empty());

        // Program vector 1 target to GICv2m SETSPI_NS with INTID 70 (SPI 38), keep masked.
        let addr = GICV2M_BASE + GICV2M_REG_SETSPI_NS;
        msix.bar_write(16, &(addr as u32).to_le_bytes());
        msix.bar_write(20, &((addr >> 32) as u32).to_le_bytes());
        msix.bar_write(24, &70u32.to_le_bytes());

        // Enable MSI-X globally while vector 1 is still masked -> PBA bit 1 latches.
        msix.set_control(PCI_MSIX_ENABLE);
        assert!(msix.enabled());
        assert!(msix.fire(1));
        assert!(backend.take().is_empty());

        let mut pba = [0u8; 8];
        msix.bar_read(MSIX_PBA_OFFSET as u64, &mut pba);
        assert_eq!(u64::from_le_bytes(pba), 1 << 1);

        // Unmask vector 1 -> deferred PBA interrupt delivers immediately and clears PBA.
        msix.bar_write(28, &0u32.to_le_bytes());
        assert_eq!(backend.take(), vec![38]);
        msix.bar_read(MSIX_PBA_OFFSET as u64, &mut pba);
        assert_eq!(u64::from_le_bytes(pba), 0);

        // Direct unmasked fire delivers immediately.
        assert!(msix.fire(1));
        assert_eq!(backend.take(), vec![38]);
    }

    #[test]
    fn msix_snapshot_and_restore_roundtrip_sanitizes_reserved_bits() {
        let backend = MockMsiBackend::new();
        let gicv2m = Arc::new(Gicv2mFrame::new(backend.clone()));
        let msix = MsixState::new(gicv2m.clone());

        let addr = GICV2M_BASE + GICV2M_REG_SETSPI_NS;
        msix.bar_write(0, &(addr as u32).to_le_bytes());
        msix.bar_write(4, &((addr >> 32) as u32).to_le_bytes());
        msix.bar_write(8, &68u32.to_le_bytes());
        msix.bar_write(12, &0u32.to_le_bytes());
        msix.set_control(PCI_MSIX_ENABLE | PCI_MSIX_FUNC_MASK);
        assert!(msix.fire(0)); // latched into PBA while func_mask is set

        let mut snap = msix.snapshot();
        assert!(snap.enabled);
        assert!(snap.func_mask);
        assert_eq!(snap.pba, 1);

        // Set reserved high bits on table vector control and PBA to verify sanitization.
        snap.table[0][3] |= 0xffff_fffe;
        snap.pba |= 1u64 << 60;

        let restored = MsixState::new(gicv2m);
        restored.restore(&snap);
        assert!(restored.enabled());
        assert_eq!(
            restored.control_word(),
            ((MSIX_VECTORS as u16) - 1) | PCI_MSIX_ENABLE | PCI_MSIX_FUNC_MASK
        );
        let clean = restored.snapshot();
        assert_eq!(clean.table[0][3], 0);
        assert_eq!(clean.pba, 1);

        // Clearing func_mask delivers the restored PBA-pending vector.
        restored.set_control(PCI_MSIX_ENABLE);
        assert_eq!(backend.take(), vec![36]);
    }
}
