//! Pure-Rust ARM64 ACPI 6.3 table generator and QEMU `etc/table-loader` builder.
//!
//! Produces standard HW-reduced ARM64 ACPI tables (`RSDP`, `XSDT`, `FADT`, `MADT` GICv3,
//! `GTDT`, `MCFG`, `SPCR`, `PPTT`, `DSDT`) for EDK2 `AcpiPlatformDxe`, Linux ARM64, and
//! Windows 11 ARM64.

use kido_arm64_core::{GICD_BASE, GICR_BASE, GICR_SIZE};

use crate::boot::{
    EcamLayout, PCIE_MMIO32_BASE, PCIE_MMIO32_SIZE, PCIE_MMIO64_BASE, PCIE_MMIO64_SIZE,
    PL011_BASE, PL011_SIZE, PL011_SPI,
};
use crate::pci_msi::{GICV2M_SPI_BASE_INTID, GICV2M_SPI_COUNT, UEFI_GICV2M_BASE};

pub const ACPI_TABLES_FILE: &str = "etc/acpi/tables";
pub const ACPI_RSDP_FILE: &str = "etc/acpi/rsdp";
pub const ACPI_LOADER_FILE: &str = "etc/table-loader";

const OEM_ID: &[u8; 6] = b"KIDO  ";
const OEM_TABLE_ID: &[u8; 8] = b"KIDOVIRT";
const CREATOR_ID: &[u8; 4] = b"KIDO";

// QEMU BIOS linker-loader command discriminants
const LOADER_CMD_ALLOCATE: u32 = 1;
const LOADER_CMD_ADD_POINTER: u32 = 2;
const LOADER_CMD_ADD_CHECKSUM: u32 = 3;
const LOADER_ZONE_HIGH: u8 = 1;
const LOADER_ENTRY_SIZE: usize = 128;

// ARM64 GIC interrupt numbers (GSIVs)
const GSIV_PMU_PPI: u32 = 23;
const GSIV_VGIC_MAINT_PPI: u32 = 25;
const GSIV_TIMER_HYP: u32 = 26;
const GSIV_TIMER_VIRT: u32 = 27;
const GSIV_TIMER_SEC_PHYS: u32 = 29;
const GSIV_TIMER_NS_PHYS: u32 = 30;
const GSIV_PL011: u32 = 32 + PL011_SPI;
const GSIV_PCI_BASE: u32 = 32 + 3; // PCI INTA..INTD -> SPI 3..6 -> GSIV 35..38

// FADT flags and ARM boot arch flags
const FADT_HW_REDUCED_ACPI: u32 = 1 << 20;
const FADT_ARM_PSCI_COMPLIANT: u16 = 1 << 0;
const FADT_ARM_PSCI_USE_HVC: u16 = 1 << 1;

// GTDT timer flags: level-triggered (bit 0 = 0), active-high (bit 1 = 0), always-on (bit 2 = 1)
const GTDT_TIMER_ALWAYS_ON: u32 = 1 << 2;

/// Input hardware topology for ACPI table synthesis.
#[derive(Debug, Clone, Copy)]
pub struct AcpiConfig {
    pub num_vcpus: u32,
    pub ecam: EcamLayout,
}

/// Generated `fw_cfg` blobs ready to register under `etc/acpi/{tables,rsdp}` and `etc/table-loader`.
#[derive(Debug, Clone)]
pub struct AcpiBlobs {
    pub tables: Vec<u8>,
    pub rsdp: Vec<u8>,
    pub table_loader: Vec<u8>,
}

struct LoaderBuilder {
    buf: Vec<u8>,
}

impl LoaderBuilder {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(16 * LOADER_ENTRY_SIZE),
        }
    }

    fn write_name(dst: &mut [u8], name: &str) {
        let src = name.as_bytes();
        let n = src.len().min(dst.len().saturating_sub(1));
        dst[..n].copy_from_slice(&src[..n]);
    }

    fn allocate(&mut self, file: &str, align: u32, zone: u8) {
        let mut entry = [0u8; LOADER_ENTRY_SIZE];
        entry[0..4].copy_from_slice(&LOADER_CMD_ALLOCATE.to_le_bytes());
        Self::write_name(&mut entry[4..60], file);
        entry[60..64].copy_from_slice(&align.to_le_bytes());
        entry[64] = zone;
        self.buf.extend_from_slice(&entry);
    }

    fn add_pointer(&mut self, dest_file: &str, src_file: &str, offset: u32, size: u8) {
        let mut entry = [0u8; LOADER_ENTRY_SIZE];
        entry[0..4].copy_from_slice(&LOADER_CMD_ADD_POINTER.to_le_bytes());
        Self::write_name(&mut entry[4..60], dest_file);
        Self::write_name(&mut entry[60..116], src_file);
        entry[116..120].copy_from_slice(&offset.to_le_bytes());
        entry[120] = size;
        self.buf.extend_from_slice(&entry);
    }

    fn add_checksum(&mut self, file: &str, result_offset: u32, start: u32, length: u32) {
        let mut entry = [0u8; LOADER_ENTRY_SIZE];
        entry[0..4].copy_from_slice(&LOADER_CMD_ADD_CHECKSUM.to_le_bytes());
        Self::write_name(&mut entry[4..60], file);
        entry[60..64].copy_from_slice(&result_offset.to_le_bytes());
        entry[64..68].copy_from_slice(&start.to_le_bytes());
        entry[68..72].copy_from_slice(&length.to_le_bytes());
        self.buf.extend_from_slice(&entry);
    }

    fn finish(self) -> Vec<u8> {
        self.buf
    }
}

fn build_sdt_header(sig: &[u8; 4], total_len: u32, rev: u8) -> [u8; 36] {
    let mut h = [0u8; 36];
    h[0..4].copy_from_slice(sig);
    h[4..8].copy_from_slice(&total_len.to_le_bytes());
    h[8] = rev;
    h[9] = 0; // Filled by ADD_CHECKSUM
    h[10..16].copy_from_slice(OEM_ID);
    h[16..24].copy_from_slice(OEM_TABLE_ID);
    h[24..28].copy_from_slice(&1u32.to_le_bytes());
    h[28..32].copy_from_slice(CREATOR_ID);
    h[32..36].copy_from_slice(&1u32.to_le_bytes());
    h
}

fn append_aligned(tables: &mut Vec<u8>, blob: &[u8]) -> u32 {
    let pad = (8 - (tables.len() & 7)) & 7;
    tables.resize(tables.len() + pad, 0);
    let off = tables.len() as u32;
    tables.extend_from_slice(blob);
    off
}

// --- Compact AML encoding helpers ---

fn aml_pkg_length(payload_len: usize) -> Vec<u8> {
    if payload_len < 63 {
        vec![(payload_len + 1) as u8]
    } else if payload_len + 2 <= 4095 {
        let total = payload_len + 2;
        vec![(0x40 | (total & 0x0F)) as u8, ((total >> 4) & 0xFF) as u8]
    } else if payload_len + 3 <= 1_048_575 {
        let total = payload_len + 3;
        vec![
            (0x80 | (total & 0x0F)) as u8,
            ((total >> 4) & 0xFF) as u8,
            ((total >> 12) & 0xFF) as u8,
        ]
    } else {
        let total = payload_len + 4;
        vec![
            (0xC0 | (total & 0x0F)) as u8,
            ((total >> 4) & 0xFF) as u8,
            ((total >> 12) & 0xFF) as u8,
            ((total >> 20) & 0xFF) as u8,
        ]
    }
}

fn aml_int(val: u64) -> Vec<u8> {
    match val {
        0 => vec![0x00],
        1 => vec![0x01],
        v if v <= 0xFF => vec![0x0A, v as u8],
        v if v <= 0xFFFF => {
            let mut out = vec![0x0B];
            out.extend_from_slice(&(v as u16).to_le_bytes());
            out
        }
        v if v <= 0xFFFF_FFFF => {
            let mut out = vec![0x0C];
            out.extend_from_slice(&(v as u32).to_le_bytes());
            out
        }
        v => {
            let mut out = vec![0x0E];
            out.extend_from_slice(&v.to_le_bytes());
            out
        }
    }
}

fn aml_string(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() + 2);
    out.push(0x0D);
    out.extend_from_slice(s.as_bytes());
    out.push(0x00);
    out
}

fn aml_name(name4: &[u8; 4], value: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(5 + value.len());
    out.push(0x08); // NameOp
    out.extend_from_slice(name4);
    out.extend_from_slice(value);
    out
}

fn aml_buffer(bytes: &[u8]) -> Vec<u8> {
    let mut body = aml_int(bytes.len() as u64);
    body.extend_from_slice(bytes);
    let mut out = vec![0x11]; // BufferOp
    out.extend_from_slice(&aml_pkg_length(body.len()));
    out.extend_from_slice(&body);
    out
}

fn aml_package(elements: &[Vec<u8>]) -> Vec<u8> {
    let mut body = Vec::new();
    body.push(elements.len() as u8);
    for elem in elements {
        body.extend_from_slice(elem);
    }
    let mut out = vec![0x12]; // PackageOp
    out.extend_from_slice(&aml_pkg_length(body.len()));
    out.extend_from_slice(&body);
    out
}

fn aml_device(name4: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut payload = Vec::with_capacity(4 + body.len());
    payload.extend_from_slice(name4);
    payload.extend_from_slice(body);
    let mut out = vec![0x5B, 0x82]; // ExtOpPrefix + DeviceOp
    out.extend_from_slice(&aml_pkg_length(payload.len()));
    out.extend_from_slice(&payload);
    out
}

fn aml_scope(target: &[u8], body: &[u8]) -> Vec<u8> {
    let mut payload = Vec::with_capacity(target.len() + body.len());
    payload.extend_from_slice(target);
    payload.extend_from_slice(body);
    let mut out = vec![0x10]; // ScopeOp
    out.extend_from_slice(&aml_pkg_length(payload.len()));
    out.extend_from_slice(&payload);
    out
}

fn aml_method(name4: &[u8; 4], arg_count: u8, body: &[u8]) -> Vec<u8> {
    let mut payload = Vec::with_capacity(5 + body.len());
    payload.extend_from_slice(name4);
    payload.push(arg_count & 0x07);
    payload.extend_from_slice(body);
    let mut out = vec![0x14]; // MethodOp
    out.extend_from_slice(&aml_pkg_length(payload.len()));
    out.extend_from_slice(&payload);
    out
}

/// Encode a 7-character EISA ID (e.g. `"PNP0A08"`) into an ACPI little-endian DWORD integer.
fn eisa_id(id: &str) -> u32 {
    let b = id.as_bytes();
    assert_eq!(b.len(), 7);
    let c0 = (b[0] - 0x40) as u32;
    let c1 = (b[1] - 0x40) as u32;
    let c2 = (b[2] - 0x40) as u32;
    let hex = |ch: u8| -> u32 {
        match ch {
            b'0'..=b'9' => (ch - b'0') as u32,
            b'A'..=b'F' => (ch - b'A' + 10) as u32,
            b'a'..=b'f' => (ch - b'a' + 10) as u32,
            _ => 0,
        }
    };
    let b0 = ((c0 & 0x1F) << 2) | ((c1 >> 3) & 0x03);
    let b1 = ((c1 & 0x07) << 5) | (c2 & 0x1F);
    let b2 = (hex(b[3]) << 4) | hex(b[4]);
    let b3 = (hex(b[5]) << 4) | hex(b[6]);
    u32::from_le_bytes([b0 as u8, b1 as u8, b2 as u8, b3 as u8])
}

/// ACPI Resource Template: Memory32Fixed (ReadWrite).
fn res_memory32_fixed(base: u32, len: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(12);
    out.push(0x86); // Memory32Fixed
    out.extend_from_slice(&9u16.to_le_bytes());
    out.push(0x01); // ReadWrite
    out.extend_from_slice(&base.to_le_bytes());
    out.extend_from_slice(&len.to_le_bytes());
    out
}

/// ACPI Resource Template: Extended Interrupt (ResourceConsumer, Level, ActiveHigh, Exclusive).
fn res_interrupt_level_high(gsiv: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(9);
    out.push(0x89); // Extended Interrupt Descriptor
    out.extend_from_slice(&6u16.to_le_bytes());
    out.push(0x01); // Consumer, Level(0), ActiveHigh(0), Exclusive(0)
    out.push(0x01); // Interrupt table length = 1
    out.extend_from_slice(&gsiv.to_le_bytes());
    out
}

/// ACPI Resource Template: Word Address Space (Bus Number Range).
fn res_word_bus_number(min: u16, max: u16) -> Vec<u8> {
    let len = max.wrapping_sub(min).wrapping_add(1);
    let mut out = Vec::with_capacity(16);
    out.push(0x88); // Word Address Space Descriptor
    out.extend_from_slice(&13u16.to_le_bytes());
    out.push(0x02); // Resource Type: Bus Number Range
    out.push(0x0C); // MinFixed | MaxFixed
    out.push(0x00); // Type-specific flags
    out.extend_from_slice(&0u16.to_le_bytes()); // Granularity
    out.extend_from_slice(&min.to_le_bytes());
    out.extend_from_slice(&max.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // Translation offset
    out.extend_from_slice(&len.to_le_bytes());
    out
}

/// ACPI Resource Template: DWord Address Space (32-bit PCI Memory Range).
fn res_dword_memory(base: u32, len: u32) -> Vec<u8> {
    let max = base + len - 1;
    let mut out = Vec::with_capacity(26);
    out.push(0x87); // DWord Address Space Descriptor
    out.extend_from_slice(&23u16.to_le_bytes());
    out.push(0x00); // Memory Range
    out.push(0x0C); // MinFixed | MaxFixed
    out.push(0x01); // ReadWrite, NonCacheable
    out.extend_from_slice(&0u32.to_le_bytes()); // Granularity
    out.extend_from_slice(&base.to_le_bytes());
    out.extend_from_slice(&max.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // Translation
    out.extend_from_slice(&len.to_le_bytes());
    out
}

/// ACPI Resource Template: QWord Address Space (64-bit PCI Memory Range, Prefetchable).
fn res_qword_memory(base: u64, len: u64) -> Vec<u8> {
    let max = base + len - 1;
    let mut out = Vec::with_capacity(46);
    out.push(0x8A); // QWord Address Space Descriptor
    out.extend_from_slice(&43u16.to_le_bytes());
    out.push(0x00); // Memory Range
    out.push(0x0C); // MinFixed | MaxFixed
    out.push(0x07); // ReadWrite, Cacheable + Prefetchable
    out.extend_from_slice(&0u64.to_le_bytes()); // Granularity
    out.extend_from_slice(&base.to_le_bytes());
    out.extend_from_slice(&max.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes()); // Translation
    out.extend_from_slice(&len.to_le_bytes());
    out
}

fn res_end_tag() -> [u8; 2] {
    [0x79, 0x00]
}

fn build_dsdt(cfg: AcpiConfig) -> Vec<u8> {
    let mut sb_body = Vec::new();

    // Processor devices C000..C00N ("ACPI0007")
    for i in 0..cfg.num_vcpus.max(1) {
        let name = format!("C{i:03X}");
        let name4: [u8; 4] = name.as_bytes()[..4].try_into().unwrap();
        let mut dev = Vec::new();
        dev.extend_from_slice(&aml_name(b"_HID", &aml_string("ACPI0007")));
        dev.extend_from_slice(&aml_name(b"_UID", &aml_int(i as u64)));
        sb_body.extend_from_slice(&aml_device(&name4, &dev));
    }

    // PL011 UART0 ("ARMH0011")
    {
        let mut crs = Vec::new();
        crs.extend_from_slice(&res_memory32_fixed(PL011_BASE as u32, PL011_SIZE as u32));
        crs.extend_from_slice(&res_interrupt_level_high(GSIV_PL011));
        crs.extend_from_slice(&res_end_tag());

        let mut com0 = Vec::new();
        com0.extend_from_slice(&aml_name(b"_HID", &aml_string("ARMH0011")));
        com0.extend_from_slice(&aml_name(b"_UID", &aml_int(0)));
        com0.extend_from_slice(&aml_name(b"_CRS", &aml_buffer(&crs)));
        sb_body.extend_from_slice(&aml_device(b"COM0", &com0));
    }

    // PCIe ECAM Root Bridge ("PNP0A08" / "PNP0A03")
    {
        let mut pci = Vec::new();
        pci.extend_from_slice(&aml_name(b"_HID", &aml_int(eisa_id("PNP0A08") as u64)));
        pci.extend_from_slice(&aml_name(b"_CID", &aml_int(eisa_id("PNP0A03") as u64)));
        pci.extend_from_slice(&aml_name(b"_SEG", &aml_int(0)));
        pci.extend_from_slice(&aml_name(b"_BBN", &aml_int(0)));
        pci.extend_from_slice(&aml_name(b"_UID", &aml_int(0)));
        pci.extend_from_slice(&aml_name(b"_CCA", &aml_int(1))); // Cache-coherent DMA

        // _CRS: Bus 0..max_bus + MMIO32 + MMIO64
        let mut crs = Vec::new();
        crs.extend_from_slice(&res_word_bus_number(0, cfg.ecam.max_bus as u16));
        crs.extend_from_slice(&res_dword_memory(
            PCIE_MMIO32_BASE as u32,
            PCIE_MMIO32_SIZE as u32,
        ));
        if cfg.ecam.base >= 0x1_0000_0000 {
            crs.extend_from_slice(&res_qword_memory(PCIE_MMIO64_BASE, PCIE_MMIO64_SIZE));
        }
        crs.extend_from_slice(&res_end_tag());
        pci.extend_from_slice(&aml_name(b"_CRS", &aml_buffer(&crs)));

        // _PRT: PCI INTx routing for devices 0..32, pins 0..4 -> GSIV 35 + ((dev + pin) % 4)
        let mut prt_entries = Vec::with_capacity(32 * 4);
        for dev in 0u32..32 {
            for pin in 0u32..4 {
                let gsiv = GSIV_PCI_BASE + ((dev + pin) % 4);
                let addr = ((dev as u64) << 16) | 0xFFFF;
                prt_entries.push(aml_package(&[
                    aml_int(addr),
                    aml_int(pin as u64),
                    aml_int(0), // Hardwired GSI
                    aml_int(gsiv as u64),
                ]));
            }
        }
        pci.extend_from_slice(&aml_name(b"_PRT", &aml_package(&prt_entries)));

        // Method (_OSC, 4): Return (Arg3) -- grants requested PCIe OS control cleanly
        // AML: ReturnOp (0xA4) Arg3Op (0x6B)
        pci.extend_from_slice(&aml_method(b"_OSC", 4, &[0xA4, 0x6B]));

        // Method (_DSM, 4): Return (Buffer(1) { 0 }) -- standard no-op / preserve firmware BARs
        let mut dsm_body = vec![0xA4]; // ReturnOp
        dsm_body.extend_from_slice(&aml_buffer(&[0x00]));
        pci.extend_from_slice(&aml_method(b"_DSM", 4, &dsm_body));

        sb_body.extend_from_slice(&aml_device(b"PCI0", &pci));
    }

    let scope = aml_scope(b"\\_SB_", &sb_body);
    let total_len = (36 + scope.len()) as u32;
    let mut dsdt = Vec::with_capacity(total_len as usize);
    dsdt.extend_from_slice(&build_sdt_header(b"DSDT", total_len, 2));
    dsdt.extend_from_slice(&scope);
    dsdt
}

fn build_fadt(dsdt_offset: u32) -> Vec<u8> {
    const FADT_LEN: usize = 276;
    let mut t = vec![0u8; FADT_LEN];
    t[0..36].copy_from_slice(&build_sdt_header(b"FACP", FADT_LEN as u32, 6));
    t[112..116].copy_from_slice(&FADT_HW_REDUCED_ACPI.to_le_bytes());
    let arm_boot_arch = FADT_ARM_PSCI_COMPLIANT | FADT_ARM_PSCI_USE_HVC;
    t[129..131].copy_from_slice(&arm_boot_arch.to_le_bytes());
    t[131] = 3; // ACPI 6.3 minor revision
    // X_DSDT initialized to DSDT offset inside etc/acpi/tables; linker adds base GPA.
    t[140..148].copy_from_slice(&(dsdt_offset as u64).to_le_bytes());
    t
}

/// ACPI 6.3 Table 5-69 GIC MSI Frame Structure (MADT type 0x0D, length 24).
fn build_madt_gic_msi_frame(
    frame_id: u32,
    base_addr: u64,
    spi_base: u16,
    spi_count: u16,
) -> [u8; 24] {
    let mut msi = [0u8; 24];
    msi[0] = 0x0D;
    msi[1] = 24;
    msi[4..8].copy_from_slice(&frame_id.to_le_bytes()); // GIC MSI Frame ID
    msi[8..16].copy_from_slice(&base_addr.to_le_bytes()); // Physical Base Address
    msi[16..20].copy_from_slice(&1u32.to_le_bytes()); // Flags = SPI Count/Base Select
    msi[20..22].copy_from_slice(&spi_count.to_le_bytes()); // SPI Count
    msi[22..24].copy_from_slice(&spi_base.to_le_bytes()); // SPI Base
    msi
}

fn build_madt(num_vcpus: u32) -> Vec<u8> {
    let n = num_vcpus.max(1);
    let mut body = Vec::new();
    body.extend_from_slice(&0u32.to_le_bytes()); // LocalInterruptControllerAddress
    body.extend_from_slice(&0u32.to_le_bytes()); // Flags

    // GICC entries (Type 0x0B, Length 80)
    for i in 0..n {
        let mut gicc = [0u8; 80];
        gicc[0] = 0x0B;
        gicc[1] = 80;
        gicc[4..8].copy_from_slice(&0u32.to_le_bytes()); // CPUInterfaceNumber (0 for GICv3)
        gicc[8..12].copy_from_slice(&i.to_le_bytes()); // ACPIProcessorUID
        gicc[12..16].copy_from_slice(&1u32.to_le_bytes()); // Flags = Enabled
        gicc[20..24].copy_from_slice(&GSIV_PMU_PPI.to_le_bytes());
        gicc[56..60].copy_from_slice(&GSIV_VGIC_MAINT_PPI.to_le_bytes());
        let gicr_addr = GICR_BASE + (i as u64) * GICR_SIZE;
        gicc[60..68].copy_from_slice(&gicr_addr.to_le_bytes());
        gicc[68..76].copy_from_slice(&(i as u64).to_le_bytes()); // MPIDR (Aff0 = i)
        body.extend_from_slice(&gicc);
    }

    // GICD entry (Type 0x0C, Length 24)
    let mut gicd = [0u8; 24];
    gicd[0] = 0x0C;
    gicd[1] = 24;
    gicd[8..16].copy_from_slice(&GICD_BASE.to_le_bytes());
    gicd[20] = 3; // GICv3
    body.extend_from_slice(&gicd);

    // GIC MSI Frame entry (Type 0x0D, Length 24) for GICv2m PCIe MSI-X
    body.extend_from_slice(&build_madt_gic_msi_frame(
        0,
        UEFI_GICV2M_BASE,
        GICV2M_SPI_BASE_INTID as u16,
        GICV2M_SPI_COUNT as u16,
    ));

    // GICR discovery range entry (Type 0x0E, Length 16)
    let mut gicr = [0u8; 16];
    gicr[0] = 0x0E;
    gicr[1] = 16;
    gicr[4..12].copy_from_slice(&GICR_BASE.to_le_bytes());
    gicr[12..16].copy_from_slice(&((n as u64 * GICR_SIZE) as u32).to_le_bytes());
    body.extend_from_slice(&gicr);

    let total_len = (36 + body.len()) as u32;
    let mut t = Vec::with_capacity(total_len as usize);
    t.extend_from_slice(&build_sdt_header(b"APIC", total_len, 4));
    t.extend_from_slice(&body);
    t
}

fn build_gtdt() -> Vec<u8> {
    const GTDT_LEN: usize = 104;
    let mut t = vec![0u8; GTDT_LEN];
    t[0..36].copy_from_slice(&build_sdt_header(b"GTDT", GTDT_LEN as u32, 3));
    t[36..44].copy_from_slice(&u64::MAX.to_le_bytes()); // CntControlBase (not present)
    t[48..52].copy_from_slice(&GSIV_TIMER_SEC_PHYS.to_le_bytes());
    t[52..56].copy_from_slice(&GTDT_TIMER_ALWAYS_ON.to_le_bytes());
    t[56..60].copy_from_slice(&GSIV_TIMER_NS_PHYS.to_le_bytes());
    t[60..64].copy_from_slice(&GTDT_TIMER_ALWAYS_ON.to_le_bytes());
    t[64..68].copy_from_slice(&GSIV_TIMER_VIRT.to_le_bytes());
    t[68..72].copy_from_slice(&GTDT_TIMER_ALWAYS_ON.to_le_bytes());
    t[72..76].copy_from_slice(&GSIV_TIMER_HYP.to_le_bytes());
    t[76..80].copy_from_slice(&GTDT_TIMER_ALWAYS_ON.to_le_bytes());
    t[80..88].copy_from_slice(&u64::MAX.to_le_bytes()); // CntReadBase (not present)
    t[88..92].copy_from_slice(&0u32.to_le_bytes()); // PlatformTimerCount
    t[92..96].copy_from_slice(&(GTDT_LEN as u32).to_le_bytes()); // PlatformTimerOffset
    t
}

fn build_mcfg(ecam: EcamLayout) -> Vec<u8> {
    const MCFG_LEN: usize = 60;
    let mut t = vec![0u8; MCFG_LEN];
    t[0..36].copy_from_slice(&build_sdt_header(b"MCFG", MCFG_LEN as u32, 1));
    t[44..52].copy_from_slice(&ecam.base.to_le_bytes());
    t[52..54].copy_from_slice(&0u16.to_le_bytes()); // Segment group 0
    t[54] = 0; // Start bus
    t[55] = ecam.max_bus.min(255) as u8;
    t
}

fn build_spcr() -> Vec<u8> {
    const SPCR_LEN: usize = 80;
    let mut t = vec![0u8; SPCR_LEN];
    t[0..36].copy_from_slice(&build_sdt_header(b"SPCR", SPCR_LEN as u32, 2));
    t[36] = 0x03; // ARM PL011 UART
    // BaseAddress Generic Address Structure (SystemMemory, 8-bit width, byte access)
    t[40] = 0x00; // System Memory
    t[41] = 0x08; // Bit width
    t[42] = 0x00; // Bit offset
    t[43] = 0x01; // Byte access size
    t[44..52].copy_from_slice(&PL011_BASE.to_le_bytes());
    t[52] = 0x08; // ARM GIC interrupt
    t[54..58].copy_from_slice(&GSIV_PL011.to_le_bytes());
    t[58] = 7; // 115200 baud
    t[59] = 0; // No parity
    t[60] = 1; // 1 stop bit
    t[61] = 0; // No flow control
    t[62] = 0; // VT100
    t[64..66].copy_from_slice(&0xFFFFu16.to_le_bytes()); // Not PCI
    t[66..68].copy_from_slice(&0xFFFFu16.to_le_bytes());
    t
}

fn build_pptt(num_vcpus: u32) -> Vec<u8> {
    let n = num_vcpus.max(1);
    let mut body = Vec::with_capacity(20 + (n as usize) * 20);
    // Socket / physical package node at offset 36
    let mut pkg = [0u8; 20];
    pkg[0] = 0; // Processor hierarchy node
    pkg[1] = 20;
    pkg[4..8].copy_from_slice(&1u32.to_le_bytes()); // PhysicalPackage
    body.extend_from_slice(&pkg);

    // Per-vCPU leaf core nodes referencing package node (offset 36)
    let core_flags: u32 = (1 << 1) | (1 << 3); // AcpiProcessorIdValid | NodeIsLeaf
    for i in 0..n {
        let mut core = [0u8; 20];
        core[0] = 0;
        core[1] = 20;
        core[4..8].copy_from_slice(&core_flags.to_le_bytes());
        core[8..12].copy_from_slice(&36u32.to_le_bytes()); // Parent = package node
        core[12..16].copy_from_slice(&i.to_le_bytes()); // ACPI Processor ID
        body.extend_from_slice(&core);
    }

    let total_len = (36 + body.len()) as u32;
    let mut t = Vec::with_capacity(total_len as usize);
    t.extend_from_slice(&build_sdt_header(b"PPTT", total_len, 2));
    t.extend_from_slice(&body);
    t
}

fn build_xsdt(entry_offsets: &[u32]) -> Vec<u8> {
    let total_len = (36 + entry_offsets.len() * 8) as u32;
    let mut t = Vec::with_capacity(total_len as usize);
    t.extend_from_slice(&build_sdt_header(b"XSDT", total_len, 1));
    for &off in entry_offsets {
        t.extend_from_slice(&(off as u64).to_le_bytes());
    }
    t
}

fn build_rsdp(xsdt_offset: u32) -> Vec<u8> {
    let mut r = vec![0u8; 36];
    r[0..8].copy_from_slice(b"RSD PTR ");
    r[9..15].copy_from_slice(OEM_ID);
    r[15] = 2; // ACPI 2.0+
    r[20..24].copy_from_slice(&36u32.to_le_bytes());
    r[24..32].copy_from_slice(&(xsdt_offset as u64).to_le_bytes());
    r
}

/// Build all ARM64 ACPI 6.3 tables plus QEMU `etc/table-loader` linker script.
pub fn build_acpi_blobs(cfg: AcpiConfig) -> AcpiBlobs {
    let mut tables = Vec::with_capacity(8192);
    let mut loader = LoaderBuilder::new();

    loader.allocate(ACPI_TABLES_FILE, 64, LOADER_ZONE_HIGH);

    let dsdt = build_dsdt(cfg);
    let dsdt_off = append_aligned(&mut tables, &dsdt);
    loader.add_checksum(ACPI_TABLES_FILE, dsdt_off + 9, dsdt_off, dsdt.len() as u32);

    let fadt = build_fadt(dsdt_off);
    let fadt_off = append_aligned(&mut tables, &fadt);
    loader.add_pointer(ACPI_TABLES_FILE, ACPI_TABLES_FILE, fadt_off + 140, 8);
    loader.add_checksum(ACPI_TABLES_FILE, fadt_off + 9, fadt_off, fadt.len() as u32);

    let madt = build_madt(cfg.num_vcpus);
    let madt_off = append_aligned(&mut tables, &madt);
    loader.add_checksum(ACPI_TABLES_FILE, madt_off + 9, madt_off, madt.len() as u32);

    let gtdt = build_gtdt();
    let gtdt_off = append_aligned(&mut tables, &gtdt);
    loader.add_checksum(ACPI_TABLES_FILE, gtdt_off + 9, gtdt_off, gtdt.len() as u32);

    let mcfg = build_mcfg(cfg.ecam);
    let mcfg_off = append_aligned(&mut tables, &mcfg);
    loader.add_checksum(ACPI_TABLES_FILE, mcfg_off + 9, mcfg_off, mcfg.len() as u32);

    let spcr = build_spcr();
    let spcr_off = append_aligned(&mut tables, &spcr);
    loader.add_checksum(ACPI_TABLES_FILE, spcr_off + 9, spcr_off, spcr.len() as u32);

    let pptt = build_pptt(cfg.num_vcpus);
    let pptt_off = append_aligned(&mut tables, &pptt);
    loader.add_checksum(ACPI_TABLES_FILE, pptt_off + 9, pptt_off, pptt.len() as u32);

    let xsdt_entries = [fadt_off, madt_off, gtdt_off, mcfg_off, spcr_off, pptt_off];
    let xsdt = build_xsdt(&xsdt_entries);
    let xsdt_off = append_aligned(&mut tables, &xsdt);
    for idx in 0..xsdt_entries.len() {
        loader.add_pointer(
            ACPI_TABLES_FILE,
            ACPI_TABLES_FILE,
            xsdt_off + 36 + (idx as u32) * 8,
            8,
        );
    }
    loader.add_checksum(ACPI_TABLES_FILE, xsdt_off + 9, xsdt_off, xsdt.len() as u32);

    let rsdp = build_rsdp(xsdt_off);
    loader.allocate(ACPI_RSDP_FILE, 16, LOADER_ZONE_HIGH);
    loader.add_pointer(ACPI_RSDP_FILE, ACPI_TABLES_FILE, 24, 8);
    loader.add_checksum(ACPI_RSDP_FILE, 8, 0, 20);
    loader.add_checksum(ACPI_RSDP_FILE, 32, 0, 36);

    AcpiBlobs {
        tables,
        rsdp,
        table_loader: loader.finish(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boot::ecam_layout_for_pa_bits;
    use std::collections::HashMap;

    fn read_cstr(bytes: &[u8]) -> &str {
        let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
        std::str::from_utf8(&bytes[..end]).unwrap()
    }

    #[test]
    fn acpi_table_loader_patches_pointers_and_checksums_cleanly() {
        let blobs = build_acpi_blobs(AcpiConfig {
            num_vcpus: 4,
            ecam: ecam_layout_for_pa_bits(40),
        });
        assert_eq!(blobs.table_loader.len() % LOADER_ENTRY_SIZE, 0);

        // Simulate EDK2 AcpiPlatformDxe executing etc/table-loader at mock physical addresses.
        let mut allocs: HashMap<String, (u64, Vec<u8>)> = HashMap::new();
        let mut next_gpa = 0x5000_0000u64;

        for entry in blobs.table_loader.as_chunks::<LOADER_ENTRY_SIZE>().0 {
            let cmd = u32::from_le_bytes(entry[0..4].try_into().unwrap());
            match cmd {
                LOADER_CMD_ALLOCATE => {
                    let name = read_cstr(&entry[4..60]).to_string();
                    let align = u32::from_le_bytes(entry[60..64].try_into().unwrap()).max(1) as u64;
                    next_gpa = (next_gpa + align - 1) & !(align - 1);
                    let src = if name == ACPI_TABLES_FILE {
                        blobs.tables.clone()
                    } else if name == ACPI_RSDP_FILE {
                        blobs.rsdp.clone()
                    } else {
                        panic!("unexpected allocate file {name}");
                    };
                    let size = src.len() as u64;
                    allocs.insert(name, (next_gpa, src));
                    next_gpa += size + 64;
                }
                LOADER_CMD_ADD_POINTER => {
                    let dest = read_cstr(&entry[4..60]).to_string();
                    let src = read_cstr(&entry[60..116]).to_string();
                    let off = u32::from_le_bytes(entry[116..120].try_into().unwrap()) as usize;
                    let size = entry[120] as usize;
                    assert_eq!(size, 8);
                    let src_base = allocs[&src].0;
                    let dst_buf = &mut allocs.get_mut(&dest).unwrap().1;
                    let cur = u64::from_le_bytes(dst_buf[off..off + 8].try_into().unwrap());
                    dst_buf[off..off + 8].copy_from_slice(&(cur + src_base).to_le_bytes());
                }
                LOADER_CMD_ADD_CHECKSUM => {
                    let file = read_cstr(&entry[4..60]).to_string();
                    let res_off = u32::from_le_bytes(entry[60..64].try_into().unwrap()) as usize;
                    let start = u32::from_le_bytes(entry[64..68].try_into().unwrap()) as usize;
                    let len = u32::from_le_bytes(entry[68..72].try_into().unwrap()) as usize;
                    let buf = &mut allocs.get_mut(&file).unwrap().1;
                    let sum = buf[start..start + len]
                        .iter()
                        .fold(0u8, |acc, &b| acc.wrapping_add(b));
                    buf[res_off] = buf[res_off].wrapping_sub(sum);
                }
                other => panic!("unexpected loader cmd {other}"),
            }
        }

        // Verify RSDP checksums and XSDT chain.
        let (tables_base, ref tables) = allocs[ACPI_TABLES_FILE];
        let (_, ref rsdp) = allocs[ACPI_RSDP_FILE];
        assert_eq!(&rsdp[0..8], b"RSD PTR ");
        assert_eq!(rsdp[0..20].iter().fold(0u8, |a, &b| a.wrapping_add(b)), 0);
        assert_eq!(rsdp[0..36].iter().fold(0u8, |a, &b| a.wrapping_add(b)), 0);

        let xsdt_pa = u64::from_le_bytes(rsdp[24..32].try_into().unwrap());
        let xsdt_off = (xsdt_pa - tables_base) as usize;
        assert_eq!(&tables[xsdt_off..xsdt_off + 4], b"XSDT");
        let xsdt_len = u32::from_le_bytes(tables[xsdt_off + 4..xsdt_off + 8].try_into().unwrap()) as usize;
        assert_eq!(
            tables[xsdt_off..xsdt_off + xsdt_len]
                .iter()
                .fold(0u8, |a, &b| a.wrapping_add(b)),
            0
        );

        // Verify every XSDT entry plus FADT.X_DSDT has valid checksum == 0.
        let mut sigs = Vec::new();
        for pos in (xsdt_off + 36..xsdt_off + xsdt_len).step_by(8) {
            let entry_pa = u64::from_le_bytes(tables[pos..pos + 8].try_into().unwrap());
            let off = (entry_pa - tables_base) as usize;
            let sig = std::str::from_utf8(&tables[off..off + 4]).unwrap().to_string();
            let len = u32::from_le_bytes(tables[off + 4..off + 8].try_into().unwrap()) as usize;
            assert_eq!(
                tables[off..off + len].iter().fold(0u8, |a, &b| a.wrapping_add(b)),
                0,
                "bad ACPI checksum for {sig}"
            );
            if sig == "FACP" {
                let dsdt_pa = u64::from_le_bytes(tables[off + 140..off + 148].try_into().unwrap());
                let dsdt_off = (dsdt_pa - tables_base) as usize;
                assert_eq!(&tables[dsdt_off..dsdt_off + 4], b"DSDT");
                let dsdt_len =
                    u32::from_le_bytes(tables[dsdt_off + 4..dsdt_off + 8].try_into().unwrap())
                        as usize;
                assert_eq!(
                    tables[dsdt_off..dsdt_off + dsdt_len]
                        .iter()
                        .fold(0u8, |a, &b| a.wrapping_add(b)),
                    0,
                    "bad DSDT checksum"
                );
            }
            sigs.push(sig);
        }
        assert_eq!(sigs, vec!["FACP", "APIC", "GTDT", "MCFG", "SPCR", "PPTT"]);
    }

    #[test]
    fn madt_gic_msi_frame_encodes_spi_count_before_spi_base() {
        // ACPI 6.3 Table 5-69: [20..22] = SPI Count, [22..24] = SPI Base.
        let msi = build_madt_gic_msi_frame(7, 0x0802_0000, 96, 32);
        assert_eq!(msi[0], 0x0D);
        assert_eq!(msi[1], 24);
        assert_eq!(&msi[2..4], &[0, 0]);
        assert_eq!(u32::from_le_bytes(msi[4..8].try_into().unwrap()), 7);
        assert_eq!(
            u64::from_le_bytes(msi[8..16].try_into().unwrap()),
            0x0802_0000
        );
        assert_eq!(u32::from_le_bytes(msi[16..20].try_into().unwrap()), 1);
        assert_eq!(u16::from_le_bytes(msi[20..22].try_into().unwrap()), 32);
        assert_eq!(u16::from_le_bytes(msi[22..24].try_into().unwrap()), 96);

        // Verify the emitted MADT subtable contains the GIC MSI Frame with matching offsets.
        let madt = build_madt(4);
        let mut off = 44usize; // 36B SDT header + 8B MADT fixed header
        let mut found_msi = None;
        while off < madt.len() {
            let sub_type = madt[off];
            let sub_len = madt[off + 1] as usize;
            assert!(sub_len >= 2 && off + sub_len <= madt.len());
            if sub_type == 0x0D {
                found_msi = Some(&madt[off..off + sub_len]);
                break;
            }
            off += sub_len;
        }
        let sub = found_msi.expect("MADT contains GIC MSI Frame subtable (type 0x0D)");
        assert_eq!(sub.len(), 24);
        assert_eq!(
            u64::from_le_bytes(sub[8..16].try_into().unwrap()),
            UEFI_GICV2M_BASE
        );
        assert_eq!(u32::from_le_bytes(sub[16..20].try_into().unwrap()), 1);
        assert_eq!(
            u16::from_le_bytes(sub[20..22].try_into().unwrap()),
            GICV2M_SPI_COUNT as u16
        );
        assert_eq!(
            u16::from_le_bytes(sub[22..24].try_into().unwrap()),
            GICV2M_SPI_BASE_INTID as u16
        );
    }
}
