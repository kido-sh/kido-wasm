//! ARM64 UEFI (`ArmVirtQemu` / `QEMU_EFI.fd`) platform devices, ACPI 6.x tables, and FDT builder.

pub mod acpi;
pub mod fw_cfg;
pub mod pflash;
pub mod smbios;

use kido_arm64_core::{
    GicVersion, GICC_BASE, GICC_SIZE, GICD_BASE, GICD_SIZE, GICR_BASE, GICR_SIZE, TIMER_FREQ_HZ,
};
use vm_fdt::FdtWriter;

use crate::boot::{
    mpidr_to_dt_affinity, EcamLayout, FDT_MAX_SIZE, GIC_PHANDLE, PCIE_MMIO32_BASE,
    PCIE_MMIO32_SIZE, PCIE_MMIO64_BASE, PCIE_MMIO64_SIZE, PL011_BASE, PL011_SIZE, PL011_SPI,
    PL031_BASE, PL031_SIZE, PL031_SPI,
};
use crate::memory::GuestRam;

pub use acpi::{build_acpi_blobs, AcpiBlobs, AcpiConfig};
pub use fw_cfg::{
    FwCfg, RamfbConfig, DRM_FORMAT_ABGR8888, DRM_FORMAT_ARGB8888, DRM_FORMAT_XBGR8888,
    DRM_FORMAT_XRGB8888, FW_CFG_BASE, FW_CFG_REG_SIZE, FW_CFG_SIZE,
};
pub use pflash::{
    PflashCfi01, PFLASH0_BASE, PFLASH1_BASE, PFLASH_SECTOR_SIZE, PFLASH_SIZE, PFLASH_SIZE_USIZE,
};
pub use smbios::{
    build_smbios_blobs, SmbiosBlobs, SmbiosConfig, DEFAULT_PROCESSOR_NAME, SMBIOS_ANCHOR_FILE,
    SMBIOS_TABLES_FILE,
};

const CLK_PHANDLE: u32 = 0x8000;

/// Combined ARM64 UEFI platform device set (`pflash0` RO code, `pflash1` RW NVRAM, `fw_cfg`).
pub struct UefiPlatform {
    pub pflash0: PflashCfi01,
    pub pflash1: PflashCfi01,
    pub fw_cfg: FwCfg,
}

impl UefiPlatform {
    pub fn new(
        firmware: &[u8],
        vars: Option<&[u8]>,
        ram_size: u64,
        num_vcpus: u32,
        ecam: EcamLayout,
    ) -> Result<Self, String> {
        Self::new_with_processor_name(firmware, vars, ram_size, num_vcpus, ecam, None)
    }

    pub fn new_with_processor_name(
        firmware: &[u8],
        vars: Option<&[u8]>,
        ram_size: u64,
        num_vcpus: u32,
        ecam: EcamLayout,
        processor_name: Option<&str>,
    ) -> Result<Self, String> {
        let pflash0 = PflashCfi01::new_code(firmware)?;
        let pflash1 = PflashCfi01::new_vars(vars)?;
        let mut fw_cfg = FwCfg::new(ram_size, num_vcpus.clamp(1, u16::MAX as u32) as u16);

        let acpi = build_acpi_blobs(AcpiConfig { num_vcpus, ecam });
        fw_cfg.add_file(acpi::ACPI_TABLES_FILE, acpi.tables);
        fw_cfg.add_file(acpi::ACPI_RSDP_FILE, acpi.rsdp);
        fw_cfg.add_file(acpi::ACPI_LOADER_FILE, acpi.table_loader);

        let smbios = build_smbios_blobs(&SmbiosConfig {
            ram_base: crate::memory::RAM_BASE,
            ram_size,
            num_vcpus,
            processor_name,
        });
        fw_cfg.add_file(SMBIOS_ANCHOR_FILE, smbios.anchor);
        fw_cfg.add_file(SMBIOS_TABLES_FILE, smbios.tables);

        Ok(Self {
            pflash0,
            pflash1,
            fw_cfg,
        })
    }

    pub fn ramfb(&self) -> RamfbConfig {
        self.fw_cfg.ramfb()
    }

    /// Copy the active `etc/ramfb` framebuffer pixels from guest RAM as packed `RGBA8888`.
    pub fn copy_ramfb_rgba(&self, ram: &GuestRam) -> Option<(u32, u32, Vec<u8>)> {
        let fb = self.fw_cfg.ramfb();
        let total = fb.byte_len()?;
        let src = ram.slice(fb.addr, total).ok()?;
        let w = fb.width as usize;
        let h = fb.height as usize;
        let stride = fb.stride as usize;
        let mut rgba = vec![0u8; w * h * 4];
        let is_bgr = matches!(fb.fourcc, DRM_FORMAT_XRGB8888 | DRM_FORMAT_ARGB8888);
        for y in 0..h {
            let row = &src[y * stride..y * stride + w * 4];
            let dst = &mut rgba[y * w * 4..(y + 1) * w * 4];
            if is_bgr {
                for (s, d) in row.as_chunks::<4>().0.iter().zip(dst.as_chunks_mut::<4>().0) {
                    d[0] = s[2];
                    d[1] = s[1];
                    d[2] = s[0];
                    d[3] = 0xFF;
                }
            } else {
                for (s, d) in row.as_chunks::<4>().0.iter().zip(dst.as_chunks_mut::<4>().0) {
                    d[0] = s[0];
                    d[1] = s[1];
                    d[2] = s[2];
                    d[3] = 0xFF;
                }
            }
        }
        Some((fb.width, fb.height, rgba))
    }
}

/// Hardware configuration used to synthesize the QEMU `virt`-compatible DTB for EDK2 `ArmVirtQemu`.
pub struct UefiFdtConfig<'a> {
    pub ram_base: u64,
    pub ram_size: u64,
    pub cpu_mpidrs: &'a [u64],
    pub gic_version: GicVersion,
    pub ecam: EcamLayout,
    pub rng_seed: [u8; 32],
}

/// Build the initial QEMU `virt`-compatible DeviceTree consumed by EDK2 `ArmVirtQemu` at `RAM_BASE`.
///
/// Includes `/flash@0` (`cfi-flash`), `/fw-cfg@9020000` (`qemu,fw-cfg-mmio`, `dma-coherent`),
/// `/intc@8000000`, `/timer`, `/psci`, `/pl011@9000000`, `/pl031@9010000`, and `/pcie@10000000`.
pub fn build_uefi_fdt(cfg: &UefiFdtConfig<'_>) -> Result<Vec<u8>, String> {
    if cfg.cpu_mpidrs.is_empty() {
        return Err("cannot build UEFI FDT with zero CPUs".to_string());
    }

    let mut fdt = FdtWriter::new().map_err(|e| format!("FdtWriter::new: {e}"))?;
    let root = fdt.begin_node("").map_err(|e| format!("begin root: {e}"))?;
    fdt.property_u32("#address-cells", 2)
        .map_err(|e| format!("root #address-cells: {e}"))?;
    fdt.property_u32("#size-cells", 2)
        .map_err(|e| format!("root #size-cells: {e}"))?;
    fdt.property_u32("interrupt-parent", GIC_PHANDLE)
        .map_err(|e| format!("root interrupt-parent: {e}"))?;
    fdt.property_string("compatible", "linux,dummy-virt")
        .map_err(|e| format!("root compatible: {e}"))?;

    // /chosen
    let chosen = fdt
        .begin_node("chosen")
        .map_err(|e| format!("begin chosen: {e}"))?;
    fdt.property_string("stdout-path", "/pl011@9000000")
        .map_err(|e| format!("chosen stdout-path: {e}"))?;
    fdt.property("rng-seed", &cfg.rng_seed)
        .map_err(|e| format!("chosen rng-seed: {e}"))?;
    fdt.end_node(chosen)
        .map_err(|e| format!("end chosen: {e}"))?;

    // /aliases
    let aliases = fdt
        .begin_node("aliases")
        .map_err(|e| format!("begin aliases: {e}"))?;
    fdt.property_string("serial0", "/pl011@9000000")
        .map_err(|e| format!("aliases serial0: {e}"))?;
    fdt.end_node(aliases)
        .map_err(|e| format!("end aliases: {e}"))?;

    // /memory@40000000
    let mem_name = format!("memory@{:x}", cfg.ram_base);
    let memory = fdt
        .begin_node(&mem_name)
        .map_err(|e| format!("begin memory: {e}"))?;
    fdt.property_string("device_type", "memory")
        .map_err(|e| format!("memory device_type: {e}"))?;
    fdt.property_array_u64("reg", &[cfg.ram_base, cfg.ram_size])
        .map_err(|e| format!("memory reg: {e}"))?;
    fdt.end_node(memory)
        .map_err(|e| format!("end memory: {e}"))?;

    // /flash@0 (pflash0 RO code + pflash1 RW NVRAM)
    let flash = fdt
        .begin_node("flash@0")
        .map_err(|e| format!("begin flash: {e}"))?;
    fdt.property_string("compatible", "cfi-flash")
        .map_err(|e| format!("flash compatible: {e}"))?;
    fdt.property_array_u64(
        "reg",
        &[PFLASH0_BASE, PFLASH_SIZE, PFLASH1_BASE, PFLASH_SIZE],
    )
    .map_err(|e| format!("flash reg: {e}"))?;
    fdt.property_u32("bank-width", 4)
        .map_err(|e| format!("flash bank-width: {e}"))?;
    fdt.end_node(flash)
        .map_err(|e| format!("end flash: {e}"))?;

    // /fw-cfg@9020000
    let fw_cfg = fdt
        .begin_node("fw-cfg@9020000")
        .map_err(|e| format!("begin fw-cfg: {e}"))?;
    fdt.property_string("compatible", "qemu,fw-cfg-mmio")
        .map_err(|e| format!("fw-cfg compatible: {e}"))?;
    fdt.property_array_u64("reg", &[FW_CFG_BASE, FW_CFG_REG_SIZE])
        .map_err(|e| format!("fw-cfg reg: {e}"))?;
    fdt.property_null("dma-coherent")
        .map_err(|e| format!("fw-cfg dma-coherent: {e}"))?;
    fdt.end_node(fw_cfg)
        .map_err(|e| format!("end fw-cfg: {e}"))?;

    // /cpus
    let cpus = fdt
        .begin_node("cpus")
        .map_err(|e| format!("begin cpus: {e}"))?;
    fdt.property_u32("#address-cells", 1)
        .map_err(|e| format!("cpus #address-cells: {e}"))?;
    fdt.property_u32("#size-cells", 0)
        .map_err(|e| format!("cpus #size-cells: {e}"))?;
    for &raw_mpidr in cfg.cpu_mpidrs.iter() {
        let aff = mpidr_to_dt_affinity(raw_mpidr);
        let cpu_name = format!("cpu@{aff:x}");
        let cpu = fdt
            .begin_node(&cpu_name)
            .map_err(|e| format!("begin {cpu_name}: {e}"))?;
        fdt.property_string("device_type", "cpu")
            .map_err(|e| format!("cpu device_type: {e}"))?;
        fdt.property_string("compatible", "arm,cortex-a72")
            .map_err(|e| format!("cpu compatible: {e}"))?;
        fdt.property_string("enable-method", "psci")
            .map_err(|e| format!("cpu enable-method: {e}"))?;
        fdt.property_u32("reg", aff as u32)
            .map_err(|e| format!("cpu reg: {e}"))?;
        fdt.end_node(cpu)
            .map_err(|e| format!("end {cpu_name}: {e}"))?;
    }
    fdt.end_node(cpus).map_err(|e| format!("end cpus: {e}"))?;

    // /psci
    let psci = fdt
        .begin_node("psci")
        .map_err(|e| format!("begin psci: {e}"))?;
    fdt.property_string_list(
        "compatible",
        vec![
            "arm,psci-1.0".to_string(),
            "arm,psci-0.2".to_string(),
            "arm,psci".to_string(),
        ],
    )
    .map_err(|e| format!("psci compatible: {e}"))?;
    fdt.property_string("method", "hvc")
        .map_err(|e| format!("psci method: {e}"))?;
    fdt.end_node(psci).map_err(|e| format!("end psci: {e}"))?;

    // /timer
    let ppi_flags = match cfg.gic_version {
        GicVersion::V3 => 0x104,
        GicVersion::V2 => {
            let mask = (1u32 << cfg.cpu_mpidrs.len().min(8)) - 1;
            (mask << 8) | 0x4
        }
    };
    let timer = fdt
        .begin_node("timer")
        .map_err(|e| format!("begin timer: {e}"))?;
    fdt.property_string("compatible", "arm,armv8-timer")
        .map_err(|e| format!("timer compatible: {e}"))?;
    fdt.property_null("always-on")
        .map_err(|e| format!("timer always-on: {e}"))?;
    fdt.property_array_u32(
        "interrupts",
        &[
            1, 13, ppi_flags, // Secure physical timer (PPI 13 -> INTID 29)
            1, 14, ppi_flags, // Non-secure physical timer (PPI 14 -> INTID 30)
            1, 11, ppi_flags, // Virtual timer (PPI 11 -> INTID 27)
            1, 10, ppi_flags, // Hypervisor timer (PPI 10 -> INTID 26)
        ],
    )
    .map_err(|e| format!("timer interrupts: {e}"))?;
    fdt.end_node(timer)
        .map_err(|e| format!("end timer: {e}"))?;

    // /apb-pclk
    let clk = fdt
        .begin_node("apb-pclk")
        .map_err(|e| format!("begin apb-pclk: {e}"))?;
    fdt.property_string("compatible", "fixed-clock")
        .map_err(|e| format!("clk compatible: {e}"))?;
    fdt.property_u32("#clock-cells", 0)
        .map_err(|e| format!("clk #clock-cells: {e}"))?;
    fdt.property_u32("clock-frequency", TIMER_FREQ_HZ as u32)
        .map_err(|e| format!("clk clock-frequency: {e}"))?;
    fdt.property_string("clock-output-names", "clk24mhz")
        .map_err(|e| format!("clk clock-output-names: {e}"))?;
    fdt.property_phandle(CLK_PHANDLE)
        .map_err(|e| format!("clk phandle: {e}"))?;
    fdt.end_node(clk).map_err(|e| format!("end apb-pclk: {e}"))?;

    // /intc@8000000
    let intc = fdt
        .begin_node("intc@8000000")
        .map_err(|e| format!("begin intc: {e}"))?;
    match cfg.gic_version {
        GicVersion::V3 => {
            fdt.property_string("compatible", "arm,gic-v3")
                .map_err(|e| format!("intc compatible: {e}"))?;
        }
        GicVersion::V2 => {
            fdt.property_string("compatible", "arm,cortex-a15-gic")
                .map_err(|e| format!("intc compatible: {e}"))?;
        }
    }
    fdt.property_null("interrupt-controller")
        .map_err(|e| format!("intc interrupt-controller: {e}"))?;
    fdt.property_u32("#interrupt-cells", 3)
        .map_err(|e| format!("intc #interrupt-cells: {e}"))?;
    fdt.property_u32("#address-cells", 2)
        .map_err(|e| format!("intc #address-cells: {e}"))?;
    fdt.property_u32("#size-cells", 2)
        .map_err(|e| format!("intc #size-cells: {e}"))?;
    fdt.property_null("ranges")
        .map_err(|e| format!("intc ranges: {e}"))?;
    fdt.property_phandle(GIC_PHANDLE)
        .map_err(|e| format!("intc phandle: {e}"))?;
    match cfg.gic_version {
        GicVersion::V3 => {
            let gicr_total_size = (cfg.cpu_mpidrs.len() as u64) * GICR_SIZE;
            fdt.property_array_u64("reg", &[GICD_BASE, GICD_SIZE, GICR_BASE, gicr_total_size])
                .map_err(|e| format!("intc reg: {e}"))?;
        }
        GicVersion::V2 => {
            fdt.property_array_u64("reg", &[GICD_BASE, GICD_SIZE, GICC_BASE, GICC_SIZE])
                .map_err(|e| format!("intc reg: {e}"))?;
        }
    }
    fdt.end_node(intc).map_err(|e| format!("end intc: {e}"))?;

    // /pl011@9000000
    let pl011 = fdt
        .begin_node("pl011@9000000")
        .map_err(|e| format!("begin pl011: {e}"))?;
    fdt.property_string_list(
        "compatible",
        vec!["arm,pl011".to_string(), "arm,primecell".to_string()],
    )
    .map_err(|e| format!("pl011 compatible: {e}"))?;
    fdt.property_array_u64("reg", &[PL011_BASE, PL011_SIZE])
        .map_err(|e| format!("pl011 reg: {e}"))?;
    fdt.property_array_u32("interrupts", &[0, PL011_SPI, 4])
        .map_err(|e| format!("pl011 interrupts: {e}"))?;
    fdt.property_array_u32("clocks", &[CLK_PHANDLE, CLK_PHANDLE])
        .map_err(|e| format!("pl011 clocks: {e}"))?;
    fdt.property_string_list(
        "clock-names",
        vec!["uartclk".to_string(), "apb_pclk".to_string()],
    )
    .map_err(|e| format!("pl011 clock-names: {e}"))?;
    fdt.end_node(pl011)
        .map_err(|e| format!("end pl011: {e}"))?;

    // /pl031@9010000
    let pl031 = fdt
        .begin_node("pl031@9010000")
        .map_err(|e| format!("begin pl031: {e}"))?;
    fdt.property_string_list(
        "compatible",
        vec!["arm,pl031".to_string(), "arm,primecell".to_string()],
    )
    .map_err(|e| format!("pl031 compatible: {e}"))?;
    fdt.property_array_u64("reg", &[PL031_BASE, PL031_SIZE])
        .map_err(|e| format!("pl031 reg: {e}"))?;
    fdt.property_array_u32("interrupts", &[0, PL031_SPI, 4])
        .map_err(|e| format!("pl031 interrupts: {e}"))?;
    fdt.property_u32("clocks", CLK_PHANDLE)
        .map_err(|e| format!("pl031 clocks: {e}"))?;
    fdt.property_string("clock-names", "apb_pclk")
        .map_err(|e| format!("pl031 clock-names: {e}"))?;
    fdt.end_node(pl031)
        .map_err(|e| format!("end pl031: {e}"))?;

    // /pcie@10000000
    let pcie = fdt
        .begin_node("pcie@10000000")
        .map_err(|e| format!("begin pcie: {e}"))?;
    fdt.property_string("compatible", "pci-host-ecam-generic")
        .map_err(|e| format!("pcie compatible: {e}"))?;
    fdt.property_string("device_type", "pci")
        .map_err(|e| format!("pcie device_type: {e}"))?;
    fdt.property_null("dma-coherent")
        .map_err(|e| format!("pcie dma-coherent: {e}"))?;
    fdt.property_u32("#address-cells", 3)
        .map_err(|e| format!("pcie #address-cells: {e}"))?;
    fdt.property_u32("#size-cells", 2)
        .map_err(|e| format!("pcie #size-cells: {e}"))?;
    fdt.property_u32("#interrupt-cells", 1)
        .map_err(|e| format!("pcie #interrupt-cells: {e}"))?;
    fdt.property_u32("linux,pci-domain", 0)
        .map_err(|e| format!("pcie domain: {e}"))?;
    fdt.property_array_u32("bus-range", &[0, cfg.ecam.max_bus])
        .map_err(|e| format!("pcie bus-range: {e}"))?;
    fdt.property_array_u64("reg", &[cfg.ecam.base, cfg.ecam.size])
        .map_err(|e| format!("pcie reg: {e}"))?;

    let mut ranges = vec![
        0x0200_0000,
        (PCIE_MMIO32_BASE >> 32) as u32,
        PCIE_MMIO32_BASE as u32,
        (PCIE_MMIO32_BASE >> 32) as u32,
        PCIE_MMIO32_BASE as u32,
        (PCIE_MMIO32_SIZE >> 32) as u32,
        PCIE_MMIO32_SIZE as u32,
    ];
    if cfg.ecam.base >= 0x1_0000_0000 {
        ranges.extend_from_slice(&[
            0x4300_0000,
            (PCIE_MMIO64_BASE >> 32) as u32,
            PCIE_MMIO64_BASE as u32,
            (PCIE_MMIO64_BASE >> 32) as u32,
            PCIE_MMIO64_BASE as u32,
            (PCIE_MMIO64_SIZE >> 32) as u32,
            PCIE_MMIO64_SIZE as u32,
        ]);
    }
    fdt.property_array_u32("ranges", &ranges)
        .map_err(|e| format!("pcie ranges: {e}"))?;
    fdt.property_array_u32("interrupt-map-mask", &[0x1800, 0, 0, 0x7])
        .map_err(|e| format!("pcie interrupt-map-mask: {e}"))?;

    let mut irq_map = Vec::with_capacity(16 * 10);
    for dev in 0u32..4 {
        for pin in 1u32..=4 {
            let spi = 3 + ((dev + pin - 1) % 4);
            irq_map.extend_from_slice(&[
                dev << 11,
                0,
                0,
                pin,
                GIC_PHANDLE,
                0,
                0,
                0,
                spi,
                4,
            ]);
        }
    }
    fdt.property_array_u32("interrupt-map", &irq_map)
        .map_err(|e| format!("pcie interrupt-map: {e}"))?;
    fdt.end_node(pcie).map_err(|e| format!("end pcie: {e}"))?;

    fdt.end_node(root).map_err(|e| format!("end root: {e}"))?;
    let dtb = fdt.finish().map_err(|e| format!("FdtWriter::finish: {e}"))?;
    if dtb.len() > FDT_MAX_SIZE {
        return Err(format!(
            "UEFI FDT blob size {} exceeds {FDT_MAX_SIZE} byte limit",
            dtb.len()
        ));
    }
    Ok(dtb)
}
