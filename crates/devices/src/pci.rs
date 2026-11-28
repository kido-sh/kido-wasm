use crate::boot::{PCIE_MMIO32_BASE, PCIE_MMIO32_SIZE};
use crate::memory::GuestRam;
use crate::virtio::blk::BlockBackend;
use crate::virtio::pci::{VirtioPciDevice, VirtioPciSnapshot};
use crate::virtio::{VirtioDevice, VirtioDeviceSnapshot, VirtioNetSnapshot};

pub const PCI_VENDOR_VIRTIO: u16 = 0x1af4;
pub const PCI_DEVICE_VIRTIO_NET: u16 = 0x1041;
pub const PCI_DEVICE_VIRTIO_BLK: u16 = 0x1042;
pub const PCI_DEVICE_VIRTIO_FS: u16 = 0x105a;

const HOST_BRIDGE_VENDOR: u16 = 0x1b36;
const HOST_BRIDGE_DEVICE: u16 = 0x0008;

pub const BAR0_SIZE: u64 = 0x4000;
pub const BAR0_SIZE_MASK: u32 = !(BAR0_SIZE as u32 - 1);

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
    virtio: VirtioPciDevice,
}

impl PciSlot {
    fn new(dev_num: u8, mut virtio: VirtioPciDevice) -> Self {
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
        write_le16(&mut cfg, 0x2c, PCI_VENDOR_VIRTIO);
        write_le16(&mut cfg, 0x2e, virtio.pci_subsystem_id());
        cfg[0x34] = 0x40; // Capabilities pointer
        cfg[0x3c] = 0x00;
        cfg[0x3d] = 0x01; // INTA#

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
            0x00,
            16,
            VIRTIO_PCI_CAP_DEVICE_CFG,
            0,
            VIRTIO_DEVICE_OFF,
            VIRTIO_DEVICE_LEN,
        );

        virtio.set_bus_master(false);
        Self {
            dev_num,
            config: cfg,
            active_bar0: 0,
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

    fn update_active_bar0(&mut self) {
        let cmd = read_le16(&self.config, 0x04);
        let mem_enabled = (cmd & PCI_COMMAND_MEMORY) != 0;
        let bar0 = read_le32(&self.config, 0x10);
        let bar_u64 = bar0 as u64;
        let in_window = bar0 != BAR0_SIZE_MASK
            && bar_u64 >= PCIE_MMIO32_BASE
            && bar_u64
                .checked_add(BAR0_SIZE)
                .is_some_and(|end| end <= PCIE_MMIO32_BASE + PCIE_MMIO32_SIZE);
        self.active_bar0 = if mem_enabled && in_window { bar_u64 } else { 0 };
    }

    fn config_read(&mut self, reg: usize, data: &mut [u8]) {
        if reg >= 256 {
            data.fill(0);
            return;
        }
        let mut status = PCI_STATUS_CAP_LIST;
        if self.virtio.isr_pending() {
            status |= PCI_STATUS_INT_STATUS;
        }
        write_le16(&mut self.config, 0x06, status);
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
        let mut cmd_touched = false;
        let mut bar0_touched = false;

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
                _ => {}
            }
        }

        if cmd_touched {
            let cmd = u16::from_le_bytes(cmd_bytes) & PCI_COMMAND_WRITABLE;
            write_le16(&mut self.config, 0x04, cmd);
            self.virtio
                .set_intx_disabled((cmd & PCI_COMMAND_INTX_DISABLE) != 0);
            self.virtio
                .set_bus_master((cmd & PCI_COMMAND_BUS_MASTER) != 0);
            self.update_active_bar0();
        }

        if bar0_touched {
            let raw = u32::from_le_bytes(bar0_bytes);
            let masked = raw & BAR0_SIZE_MASK;
            write_le32(&mut self.config, 0x10, masked);
            self.update_active_bar0();
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PciSlotSnapshot {
    pub dev_num: u8,
    pub config: [u8; 256],
    pub active_bar0: u64,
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
        }
    }

    pub fn has_slot(&self, dev_num: u8) -> bool {
        self.slots.iter().any(|s| s.dev_num == dev_num)
    }

    pub fn add_virtio_device(&mut self, dev_num: u8, virtio: VirtioPciDevice) -> Result<(), String> {
        if dev_num == 0 || dev_num > 31 {
            return Err(format!("invalid PCI slot {dev_num} (must be 1..=31)"));
        }
        if self.slots.iter().any(|s| s.dev_num == dev_num) {
            return Err(format!("PCI slot {dev_num} already occupied"));
        }
        self.slots.push(PciSlot::new(dev_num, virtio));
        Ok(())
    }

    pub fn flush_all(&mut self) {
        for slot in &mut self.slots {
            slot.virtio.flush();
        }
    }

    pub fn poll_devices(&mut self, now_ms: u64, mem: &mut GuestRam) {
        for slot in &mut self.slots {
            slot.virtio.poll_rx(now_ms, mem);
        }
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
        if bus != 0 || func != 0 || reg + data.len() > 4096 {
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
        if bus != 0 || func != 0 || reg + data.len() > 4096 {
            return;
        }
        if dev == 0 {
            self.host_bridge.write(reg, data);
            return;
        }
        if let Some(slot) = self.slots.iter_mut().find(|s| s.dev_num == dev) {
            slot.config_write(reg, data);
        }
    }

    pub fn bar_read(&mut self, addr: u64, data: &mut [u8]) {
        for slot in &mut self.slots {
            let base = slot.active_bar0;
            if base != 0 && addr >= base {
                if let Some(end) = addr.checked_add(data.len() as u64) {
                    if end <= base + BAR0_SIZE {
                        slot.virtio.bar_read(addr - base, data);
                        return;
                    }
                }
            }
        }
        data.fill(0);
    }

    pub fn bar_write(&mut self, addr: u64, data: &[u8], mem: &mut GuestRam) {
        for slot in &mut self.slots {
            let base = slot.active_bar0;
            if base != 0 && addr >= base {
                if let Some(end) = addr.checked_add(data.len() as u64) {
                    if end <= base + BAR0_SIZE {
                        slot.virtio.bar_write(addr - base, data, mem);
                        return;
                    }
                }
            }
        }
    }

    pub fn snapshot(&self) -> Result<PciBusSnapshot, String> {
        let mut slots = Vec::with_capacity(self.slots.len());
        for slot in &self.slots {
            slots.push(PciSlotSnapshot {
                dev_num: slot.dev_num,
                config: slot.config,
                active_bar0: slot.active_bar0,
                virtio: slot.virtio.snapshot()?,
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
        mut net_factory: F,
        mem: &GuestRam,
    ) -> Result<Self, String>
    where
        F: FnMut(&VirtioNetSnapshot) -> Result<Box<dyn VirtioDevice>, String>,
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
        if net_slots > 1 {
            return Err(format!(
                "snapshot contains {net_slots} VirtIO-Net devices (maximum 1 supported)"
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
            let virtio = match slot_snap.virtio.device {
                VirtioDeviceSnapshot::Blk(_) => {
                    let backend = backend_iter
                        .next()
                        .ok_or_else(|| "missing block backend for snapshot slot".to_string())?;
                    VirtioPciDevice::from_snapshot(&slot_snap.virtio, backend, mem)?
                }
                VirtioDeviceSnapshot::Net(ref net_snap) => {
                    let net_dev = net_factory(net_snap)?;
                    VirtioPciDevice::from_snapshot_device(&slot_snap.virtio, net_dev, mem)?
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
            let mut slot = PciSlot {
                dev_num: slot_snap.dev_num,
                config: slot_snap.config,
                active_bar0: 0,
                virtio,
            };
            // Re-derive active_bar0 and PCI command flags from config space to guarantee invariants.
            let cmd = read_le16(&slot.config, 0x04) & PCI_COMMAND_WRITABLE;
            write_le16(&mut slot.config, 0x04, cmd);
            let bar0 = read_le32(&slot.config, 0x10) & BAR0_SIZE_MASK;
            write_le32(&mut slot.config, 0x10, bar0);
            slot.virtio
                .set_intx_disabled((cmd & PCI_COMMAND_INTX_DISABLE) != 0);
            slot.virtio
                .set_bus_master((cmd & PCI_COMMAND_BUS_MASTER) != 0);
            slot.update_active_bar0();
            if slot.active_bar0 != 0
                && slots.iter().any(|s: &PciSlot| {
                    s.active_bar0 != 0
                        && s.active_bar0 < slot.active_bar0 + BAR0_SIZE
                        && slot.active_bar0 < s.active_bar0 + BAR0_SIZE
                })
            {
                return Err(format!(
                    "overlapping PCI BAR0 {:#x} in snapshot",
                    slot.active_bar0
                ));
            }
            slots.push(slot);
        }
        Ok(Self { host_bridge, slots })
    }
}
