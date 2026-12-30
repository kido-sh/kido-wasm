mod cow_file;
mod png_out;
mod smp;
mod wgpu_backend;
mod wisp_client;

use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use cow_file::CowFileDisk;
use kido_arm64_core::{ExitReason, GicVersion, MAX_VCPUS};
use kido_devices::memory::{RamAccessTracker, PLATFORM_MAX_RAM_SIZE};
use kido_devices::pci::{NullShmBarBackend, SharedMemoryRegion, ShmBarConfig};
use kido_devices::virtio::blk::BlockBackend;
use kido_devices::virtio::input::VirtioInput;
use kido_devices::virtio::rng::VirtioRng;
use kido_devices::Machine;
use kido_snapshot::disk_pack::native::{open_packed_disk_dir, pack_disk_file};
use kido_snapshot::disk_pack::{ChunkCompression, DEFAULT_CHUNK_SIZE};
use kido_snapshot::ram_cas::pack_lazy_snapshot_from_kwsn;
use kido_snapshot::{
    decompress_gzip_bounded, inspect_snapshot_header, restore_snapshot_with_metal, save_snapshot,
    SnapshotCompression, SNAPSHOT_VERSION_V2,
};
use kido_virtio_metal::{VirtioMetal, DEFAULT_METAL_PCI_SLOT, DEFAULT_METAL_SHM_MIB};
use kido_virtio_net::{VirtioNet, DEFAULT_GUEST_MAC, DEFAULT_NET_PCI_SLOT};
use wgpu_backend::WgpuMetalBackend;
use wisp_client::WispWsClient;

pub(crate) struct CliArgs {
    pub(crate) kernel: Option<PathBuf>,
    pub(crate) initrd: Option<PathBuf>,
    pub(crate) uefi: Option<PathBuf>,
    pub(crate) uefi_vars: Option<PathBuf>,
    pub(crate) disk: Option<PathBuf>,
    pub(crate) extra_disks: Vec<PathBuf>,
    pub(crate) cdroms: Vec<PathBuf>,
    pub(crate) screenshot_out: Option<PathBuf>,
    pub(crate) packed_disk: Option<PathBuf>,
    pub(crate) cpus: usize,
    pub(crate) memory_mib: usize,
    pub(crate) gic_version: GicVersion,
    pub(crate) boot_args: String,
    pub(crate) max_steps: u64,
    pub(crate) batch_size: u64,
    pub(crate) batch_explicit: bool,
    pub(crate) stop_on_undef: bool,
    pub(crate) quiet_stats: bool,
    pub(crate) no_net: bool,
    pub(crate) gpu: bool,
    pub(crate) no_gpu: bool,
    pub(crate) gpu_shm_mib: usize,
    pub(crate) wisp_url: Option<String>,
    pub(crate) wisp_origin: Option<String>,
    pub(crate) input_wait: Option<String>,
    pub(crate) input_send: Option<String>,
    pub(crate) exit_wait: Option<String>,
    pub(crate) save_snapshot: Option<PathBuf>,
    pub(crate) snapshot_waits: Vec<String>,
    pub(crate) snapshot_settle: u64,
    pub(crate) snapshot_compression: SnapshotCompression,
    pub(crate) snapshot_v2: bool,
    pub(crate) restore_snapshot: Option<PathBuf>,
    pub(crate) pack_disk_out: Option<PathBuf>,
    pub(crate) pack_lazy_out: Option<PathBuf>,
    pub(crate) lazy_name: Option<String>,
    pub(crate) hot_trace_insns: u64,
    pub(crate) chunk_size: usize,
    pub(crate) chunk_compression: ChunkCompression,
}

fn usage() -> ! {
    eprintln!(
        "usage:\n  \
         kido-wasm-run (--kernel PATH | --uefi PATH [--uefi-vars PATH]) [--initrd PATH]\n    \
           [--disk PATH | --packed-disk DIR] [--cdrom ISO]... [--screenshot-out PNG]\n    \
           [--cpus 1..=16] [--memory MIB] [--gic v2|v3] [--boot-args STR] [--max-steps N] [--batch N]\n    \
           [--wisp ws://HOST:PORT/PATH [--wisp-origin ORIGIN]] [--no-net] [--gpu [--gpu-shm-mib N] | --no-gpu]\n    \
           [--input-wait SUBSTR --input-send TEXT] [--exit-wait SUBSTR] [--stop-on-undef] [--quiet-stats]\n    \
           [--save-snapshot PATH [--snapshot-wait SUBSTR]... [--snapshot-settle N] [--snapshot-compression deflate|lz4|zstd|raw]]\n  \
         kido-wasm-run --restore-snapshot PATH [--disk PATH | --packed-disk DIR]\n    \
           [--wisp ws://HOST:PORT/PATH [--wisp-origin ORIGIN]]\n    \
           [--max-steps N] [--batch N] [--input-wait SUBSTR] [--input-send TEXT] [--exit-wait SUBSTR] [--quiet-stats]\n  \
         kido-wasm-run --pack-disk OUT_DIR --disk PATH [--chunk-size BYTES] [--chunk-compression deflate|lz4|raw]"
    );
    std::process::exit(2);
}

fn parse_args() -> Result<CliArgs, String> {
    let mut args = std::env::args().skip(1);
    let mut kernel: Option<PathBuf> = None;
    let mut initrd: Option<PathBuf> = None;
    let mut uefi: Option<PathBuf> = None;
    let mut uefi_vars: Option<PathBuf> = None;
    let mut disk: Option<PathBuf> = None;
    let mut extra_disks: Vec<PathBuf> = Vec::new();
    let mut cdroms: Vec<PathBuf> = Vec::new();
    let mut screenshot_out: Option<PathBuf> = None;
    let mut packed_disk: Option<PathBuf> = None;
    let mut cpus: usize = 1;
    let mut memory_mib: usize = 512;
    let mut gic_version = GicVersion::V3;
    let mut boot_args = String::from("serial=3");
    let mut max_steps: u64 = 2_000_000_000;
    let mut batch_size: u64 = 1_000_000;
    let mut batch_explicit = false;
    let mut stop_on_undef = false;
    let mut quiet_stats = false;
    let mut no_net = false;
    let mut gpu = false;
    let mut no_gpu = false;
    let mut gpu_shm_mib: usize = DEFAULT_METAL_SHM_MIB;
    let mut wisp_url: Option<String> = None;
    let mut wisp_origin: Option<String> = None;
    let mut input_wait: Option<String> = None;
    let mut input_send: Option<String> = None;
    let mut exit_wait: Option<String> = None;
    let mut save_snapshot_path: Option<PathBuf> = None;
    let mut snapshot_waits: Vec<String> = Vec::new();
    let mut snapshot_settle: u64 = 10_000_000;
    let mut snapshot_compression = SnapshotCompression::Deflate;
    let mut snapshot_v2 = false;
    let mut restore_snapshot_path: Option<PathBuf> = None;
    let mut pack_disk_out: Option<PathBuf> = None;
    let mut pack_lazy_out: Option<PathBuf> = None;
    let mut lazy_name: Option<String> = None;
    let mut hot_trace_insns: u64 = 12_000_000;
    let mut chunk_size: usize = DEFAULT_CHUNK_SIZE;
    let mut chunk_compression = ChunkCompression::Deflate;

    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--help" | "-h" => usage(),
            "--stop-on-undef" => {
                stop_on_undef = true;
                continue;
            }
            "--quiet-stats" => {
                quiet_stats = true;
                continue;
            }
            "--no-net" => {
                no_net = true;
                continue;
            }
            "--gpu" => {
                gpu = true;
                continue;
            }
            "--no-gpu" => {
                no_gpu = true;
                continue;
            }
            "--snapshot-v2" => {
                snapshot_v2 = true;
                continue;
            }
            _ => {}
        }
        let val = args
            .next()
            .ok_or_else(|| format!("missing value for {flag}"))?;
        match flag.as_str() {
            "--gpu-shm-mib" => {
                gpu_shm_mib = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --gpu-shm-mib '{val}'"))?;
            }
            "--kernel" => kernel = Some(PathBuf::from(val)),
            "--initrd" => initrd = Some(PathBuf::from(val)),
            "--uefi" => uefi = Some(PathBuf::from(val)),
            "--uefi-vars" => uefi_vars = Some(PathBuf::from(val)),
            "--disk" => {
                if disk.is_none() {
                    disk = Some(PathBuf::from(val));
                } else {
                    extra_disks.push(PathBuf::from(val));
                }
            }
            "--cdrom" => cdroms.push(PathBuf::from(val)),
            "--screenshot-out" => screenshot_out = Some(PathBuf::from(val)),
            "--packed-disk" => packed_disk = Some(PathBuf::from(val)),
            "--cpus" => {
                cpus = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --cpus '{val}'"))?;
            }
            "--memory" => {
                memory_mib = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --memory '{val}'"))?;
            }
            "--gic" => {
                gic_version = match val.as_str() {
                    "v2" | "2" => GicVersion::V2,
                    "v3" | "3" => GicVersion::V3,
                    _ => return Err(format!("invalid --gic '{val}' (expected v2 or v3)")),
                };
            }
            "--boot-args" => boot_args = val,
            "--max-steps" => {
                max_steps = val
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --max-steps '{val}'"))?;
            }
            "--batch" => {
                batch_size = val
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --batch '{val}'"))?;
                batch_explicit = true;
            }
            "--wisp" => wisp_url = Some(val),
            "--wisp-origin" => wisp_origin = Some(val),
            "--input-wait" => input_wait = Some(val),
            "--input-send" => input_send = Some(val),
            "--exit-wait" => exit_wait = Some(val),
            "--save-snapshot" => save_snapshot_path = Some(PathBuf::from(val)),
            "--snapshot-wait" => snapshot_waits.push(val),
            "--snapshot-settle" => {
                snapshot_settle = val
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --snapshot-settle '{val}'"))?;
            }
            "--snapshot-compression" => {
                snapshot_compression = match val.as_str() {
                    "deflate" => SnapshotCompression::Deflate,
                    "lz4" => SnapshotCompression::Lz4,
                    "zstd" => SnapshotCompression::Zstd,
                    "raw" | "none" => SnapshotCompression::Raw,
                    _ => {
                        return Err(format!(
                            "invalid --snapshot-compression '{val}' (expected deflate|lz4|zstd|raw)"
                        ));
                    }
                };
            }
            "--restore-snapshot" => restore_snapshot_path = Some(PathBuf::from(val)),
            "--pack-disk" => pack_disk_out = Some(PathBuf::from(val)),
            "--pack-lazy-snapshot" => pack_lazy_out = Some(PathBuf::from(val)),
            "--lazy-name" => lazy_name = Some(val),
            "--hot-trace-insns" => {
                hot_trace_insns = val
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --hot-trace-insns '{val}'"))?;
            }
            "--chunk-size" => {
                chunk_size = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --chunk-size '{val}'"))?;
            }
            "--chunk-compression" => {
                chunk_compression = ChunkCompression::from_str_name(&val)?;
            }
            other => return Err(format!("unknown flag '{other}'")),
        }
    }

    if disk.is_some() && packed_disk.is_some() {
        return Err("cannot specify both --disk and --packed-disk".to_string());
    }

    if pack_disk_out.is_none()
        && pack_lazy_out.is_none()
        && restore_snapshot_path.is_none()
        && kernel.is_none()
        && uefi.is_none()
    {
        return Err(
            "--kernel, --uefi, --restore-snapshot, --pack-disk, or --pack-lazy-snapshot is required"
                .to_string(),
        );
    }
    if !(1..=MAX_VCPUS).contains(&cpus) {
        return Err(format!("--cpus {cpus} out of range 1..={MAX_VCPUS}"));
    }
    let max_memory_mib = PLATFORM_MAX_RAM_SIZE >> 20;
    if !(64..=max_memory_mib).contains(&memory_mib) {
        return Err(format!(
            "--memory {memory_mib} MiB out of range 64..={max_memory_mib}"
        ));
    }
    if !(16..=256).contains(&gpu_shm_mib) {
        return Err(format!("--gpu-shm-mib {gpu_shm_mib} MiB out of range 16..=256"));
    }

    if save_snapshot_path.is_some() && snapshot_waits.is_empty() {
        snapshot_waits.push("# ".to_string());
    }

    if wisp_url.is_some() && !batch_explicit {
        batch_size = 250_000;
    }

    Ok(CliArgs {
        kernel,
        initrd,
        uefi,
        uefi_vars,
        disk,
        extra_disks,
        cdroms,
        screenshot_out,
        packed_disk,
        cpus,
        memory_mib,
        gic_version,
        boot_args,
        max_steps,
        batch_size: batch_size.max(1),
        batch_explicit,
        stop_on_undef,
        quiet_stats,
        no_net,
        gpu,
        no_gpu,
        gpu_shm_mib,
        wisp_url,
        wisp_origin,
        input_wait,
        input_send,
        exit_wait,
        save_snapshot: save_snapshot_path,
        snapshot_waits,
        snapshot_settle,
        snapshot_compression,
        snapshot_v2,
        restore_snapshot: restore_snapshot_path,
        pack_disk_out,
        pack_lazy_out,
        lazy_name,
        hot_trace_insns,
        chunk_size,
        chunk_compression,
    })
}

pub(crate) fn host_epoch_secs() -> i64 {
    if let Ok(raw) = std::env::var("KIDO_BAKE_EPOCH") {
        if let Ok(v) = raw.trim().parse::<i64>() {
            if v > 0 {
                return v;
            }
        }
    }
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(1_750_000_000)
}

pub(crate) fn deterministic_rng_seed(epoch: i64) -> [u8; 32] {
    let mut seed = [0u8; 32];
    let mut state = (epoch as u64) ^ 0x9E37_79B9_7F4A_7C15;
    for chunk in seed.as_chunks_mut::<8>().0 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *chunk = state.to_le_bytes();
    }
    seed
}

pub(crate) fn open_disk_backend(cfg: &CliArgs) -> Result<Option<Box<dyn BlockBackend>>, String> {
    if let Some(ref disk_path) = cfg.disk {
        let cow = CowFileDisk::open_readonly(disk_path)?;
        return Ok(Some(Box::new(cow)));
    }
    if let Some(ref packed_dir) = cfg.packed_disk {
        let (disk, _) = open_packed_disk_dir(packed_dir)?;
        return Ok(Some(Box::new(disk)));
    }
    Ok(None)
}

fn main() {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("kido-wasm-run: {e}");
            std::process::exit(2);
        }
    };

    if let Err(e) = run(cfg) {
        eprintln!("kido-wasm-run: {e}");
        std::process::exit(1);
    }
}

fn run(cfg: CliArgs) -> Result<(), String> {
    // Mode 1: Sparse chunked disk packer
    if let Some(ref out_dir) = cfg.pack_disk_out {
        let disk_path = cfg
            .disk
            .as_ref()
            .ok_or_else(|| "--pack-disk requires --disk PATH".to_string())?;
        let t0 = Instant::now();
        let report = pack_disk_file(disk_path, out_dir, cfg.chunk_size, cfg.chunk_compression)?;
        let secs = t0.elapsed().as_secs_f64();
        let raw_mib = (report.total_bytes as f64) / (1024.0 * 1024.0);
        let packed_mib = (report.packed_bytes as f64) / (1024.0 * 1024.0);
        let pct = (report.present_chunks as f64) * 100.0 / (report.total_chunks.max(1) as f64);
        eprintln!(
            "[kido-wasm] packed disk '{}' -> '{}' in {:.2}s: {}/{} non-zero chunks ({:.2}%), chunk={}KiB, comp={}, raw={:.1}MiB -> packed={:.2}MiB",
            disk_path.display(),
            out_dir.display(),
            secs,
            report.present_chunks,
            report.total_chunks,
            pct,
            report.chunk_size / 1024,
            report.compression.as_str(),
            raw_mib,
            packed_mib,
        );
        return Ok(());
    }

    // Mode 1b: 64 KiB Content-Addressed Lazy Boot Snapshot Packer with Hot Working Set Tracing
    if let Some(ref out_dir) = cfg.pack_lazy_out {
        let snap_path = cfg
            .restore_snapshot
            .as_ref()
            .ok_or_else(|| "--pack-lazy-snapshot requires --restore-snapshot PATH".to_string())?;
        let stem = cfg.lazy_name.clone().unwrap_or_else(|| {
            snap_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("snapshot")
                .to_string()
        });
        let t0 = Instant::now();
        let snap_bytes = fs::read(snap_path)
            .map_err(|e| format!("read snapshot '{}': {e}", snap_path.display()))?;
        let mut backends: Vec<Box<dyn BlockBackend>> = Vec::new();
        if let Some(backend) = open_disk_backend(&cfg)? {
            backends.push(backend);
        }
        let (mut vm, _hdr) = restore_snapshot_with_metal(&snap_bytes, backends, |metal_snap| {
            let dev = VirtioMetal::new_unavailable(
                metal_snap.shm_size,
                "VirtIO-Metal disabled during hot-set trace",
            )?;
            let shm_cfg = ShmBarConfig::new(metal_snap.shm_size, Arc::new(NullShmBarBackend))?;
            Ok((Box::new(dev), shm_cfg))
        })?;
        let tracker = Arc::new(RamAccessTracker::new(vm.bus.ram.len()));
        vm.bus.ram.set_access_tracker(Some(Arc::clone(&tracker)));
        let probe_cmd = cfg.input_send.as_deref().unwrap_or("\n");
        vm.push_console_input(probe_cmd.as_bytes());
        let mut remaining = cfg.hot_trace_insns;
        while remaining > 0 {
            let step = remaining.min(1_000_000);
            let out = vm.step_batch(step);
            remaining = remaining.saturating_sub(out.executed.max(1));
            if !matches!(out.reason, ExitReason::StepLimit | ExitReason::WfiIdle) {
                break;
            }
        }
        let touched = tracker.touched_chunks();
        drop(vm);
        let stats = pack_lazy_snapshot_from_kwsn(&snap_bytes, &touched, out_dir, &stem)?;
        let secs = t0.elapsed().as_secs_f64();
        eprintln!(
            "[kido-wasm] packed lazy snapshot '{}' -> '{}/boot-{}.kwsb' in {:.2}s: \
             boot={:.2}MiB (state={:.1}KiB hot={:.2}MiB), chunks={}/{} nonzero (hot={} cold={}), \
             cas_new={} ({:.2}MiB) cas_reused={}",
            snap_path.display(),
            out_dir.display(),
            stem,
            secs,
            stats.boot_bundle_bytes as f64 / (1024.0 * 1024.0),
            stats.state_comp_bytes as f64 / 1024.0,
            stats.hot_comp_bytes as f64 / (1024.0 * 1024.0),
            stats.nonzero_chunks,
            stats.total_chunks,
            stats.hot_chunks,
            stats.cold_chunks,
            stats.new_cas_chunks,
            stats.new_cas_bytes as f64 / (1024.0 * 1024.0),
            stats.reused_cas_chunks,
        );
        return Ok(());
    }

    // Route multi-vCPU runs (and v2 SMP snapshots) to the multi-threaded SMP runner.
    let use_smp = cfg.cpus > 1
        || cfg.snapshot_v2
        || cfg
            .restore_snapshot
            .as_ref()
            .and_then(|p| fs::read(p).ok())
            .and_then(|b| inspect_snapshot_header(&b).ok())
            .is_some_and(|hdr| hdr.version == SNAPSHOT_VERSION_V2);
    if use_smp && cfg.pack_disk_out.is_none() {
        return smp::run_smp(cfg);
    }

    // Mode 2: Restore warm snapshot OR Mode 3: Cold boot
    let is_restored;
    let mut vm = if let Some(ref snap_path) = cfg.restore_snapshot {
        is_restored = true;
        let t0 = Instant::now();
        let snap_bytes = fs::read(snap_path)
            .map_err(|e| format!("read snapshot '{}': {e}", snap_path.display()))?;
        let mut backends: Vec<Box<dyn BlockBackend>> = Vec::new();
        if let Some(backend) = open_disk_backend(&cfg)? {
            backends.push(backend);
        }
        let no_gpu = cfg.no_gpu;
        let quiet_stats = cfg.quiet_stats;
        let (mut restored, hdr) = restore_snapshot_with_metal(&snap_bytes, backends, |metal_snap| {
            if no_gpu {
                let dev = VirtioMetal::new_unavailable(
                    metal_snap.shm_size,
                    "VirtIO-Metal disabled via --no-gpu",
                )?;
                let shm_cfg =
                    ShmBarConfig::new(metal_snap.shm_size, Arc::new(NullShmBarBackend))?;
                return Ok((Box::new(dev), shm_cfg));
            }
            let shm_len = usize::try_from(metal_snap.shm_size)
                .map_err(|_| "snapshot Metal SHM size overflows usize".to_string())?;
            let shm = SharedMemoryRegion::new(shm_len)?;
            let shm_cfg = ShmBarConfig::from_region(&shm)?;
            let wgpu_backend = WgpuMetalBackend::new()?;
            if !quiet_stats {
                eprintln!(
                    "[kido-wasm] virtio-metal restored: {} (shm={}MiB)",
                    wgpu_backend.adapter_name(),
                    shm_len / (1024 * 1024)
                );
            }
            let dev = VirtioMetal::new(shm, Box::new(wgpu_backend));
            Ok((Box::new(dev), shm_cfg))
        })?;
        restored.cpu.stop_on_undef = cfg.stop_on_undef;
        let restore_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if !cfg.quiet_stats {
            eprintln!(
                "[kido-wasm] restored snapshot '{}' in {:.1}ms (RAM={}MiB comp={} file={:.2}MiB pc={:#018x})",
                snap_path.display(),
                restore_ms,
                hdr.ram_size / (1024 * 1024),
                hdr.compression.name(),
                (snap_bytes.len() as f64) / (1024.0 * 1024.0),
                restored.cpu.pc,
            );
        }
        restored
    } else {
        is_restored = false;
        let epoch = host_epoch_secs();
        let ram_bytes = cfg.memory_mib * 1024 * 1024;
        let mut vm = Machine::new_with_gic(ram_bytes, epoch, cfg.gic_version)?;
        vm.cpu.stop_on_undef = cfg.stop_on_undef;

        if cfg.uefi.is_some() {
            vm.enable_uefi_msi();
        }

        if let Some(backend) = open_disk_backend(&cfg)? {
            vm.attach_blk(backend)?;
        }
        for extra_path in &cfg.extra_disks {
            let cow = CowFileDisk::open_readonly(extra_path)?;
            vm.attach_blk(Box::new(cow))?;
        }
        for iso_path in &cfg.cdroms {
            let iso = CowFileDisk::open_immutable(iso_path)?;
            vm.attach_blk_with_block_size(Box::new(iso), 2048)?;
        }
        if cfg.uefi.is_some() {
            vm.attach_virtio_device_with_shm(Box::new(VirtioRng::new(epoch as u64)), None)?;
            vm.attach_virtio_device_with_shm(Box::new(VirtioInput::keyboard()), None)?;
            vm.attach_virtio_device_with_shm(Box::new(VirtioInput::tablet()), None)?;
        }
        if !cfg.no_net {
            if cfg.uefi.is_some() {
                vm.attach_virtio_device_with_shm(Box::new(VirtioNet::new(DEFAULT_GUEST_MAC)), None)?;
            } else {
                vm.attach_virtio_device(
                    DEFAULT_NET_PCI_SLOT,
                    Box::new(VirtioNet::new(DEFAULT_GUEST_MAC)),
                )?;
            }
        }
        if cfg.gpu && !cfg.no_gpu {
            let shm_bytes = cfg.gpu_shm_mib * 1024 * 1024;
            let shm = SharedMemoryRegion::new(shm_bytes)?;
            let shm_cfg = ShmBarConfig::from_region(&shm)?;
            let wgpu_backend = WgpuMetalBackend::new()?;
            if !cfg.quiet_stats {
                eprintln!(
                    "[kido-wasm] virtio-metal ready: {} (slot={}, shm={}MiB)",
                    wgpu_backend.adapter_name(),
                    DEFAULT_METAL_PCI_SLOT,
                    cfg.gpu_shm_mib
                );
            }
            let metal = VirtioMetal::new(shm, Box::new(wgpu_backend));
            vm.attach_virtio_device_at_with_shm(
                DEFAULT_METAL_PCI_SLOT,
                Box::new(metal),
                Some(shm_cfg),
            )?;
        }

        if let Some(ref uefi_path) = cfg.uefi {
            let fw_bytes = fs::read(uefi_path)
                .map_err(|e| format!("read UEFI firmware '{}': {e}", uefi_path.display()))?;
            let vars_bytes = match &cfg.uefi_vars {
                Some(p) => Some(
                    fs::read(p).map_err(|e| format!("read UEFI vars '{}': {e}", p.display()))?,
                ),
                None => None,
            };
            vm.load_uefi(&fw_bytes, vars_bytes.as_deref(), deterministic_rng_seed(epoch))?;
            if !cfg.quiet_stats {
                eprintln!(
                    "[kido-wasm] UEFI RAM={}MiB firmware='{}' ({} KiB) cdroms={} disks={}",
                    cfg.memory_mib,
                    uefi_path.display(),
                    fw_bytes.len() / 1024,
                    cfg.cdroms.len(),
                    usize::from(cfg.disk.is_some() || cfg.packed_disk.is_some())
                        + cfg.extra_disks.len(),
                );
            }
        } else {
            let kernel_path = cfg.kernel.as_ref().unwrap();
            let kernel_bytes = fs::read(kernel_path)
                .map_err(|e| format!("read kernel '{}': {e}", kernel_path.display()))?;
            let initrd_bytes = match &cfg.initrd {
                Some(p) => {
                    let raw =
                        fs::read(p).map_err(|e| format!("read initrd '{}': {e}", p.display()))?;
                    if raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
                        decompress_gzip_bounded(&raw, 128 * 1024 * 1024)?
                    } else {
                        raw
                    }
                }
                None => Vec::new(),
            };
            let loaded = vm.load_images(
                &kernel_bytes,
                &initrd_bytes,
                &cfg.boot_args,
                deterministic_rng_seed(epoch),
            )?;

            if !cfg.quiet_stats {
                eprintln!(
                    "[kido-wasm] RAM={}MiB kernel={:#x} initrd={:#x}..{:#x} bootargs=\"{}\"",
                    cfg.memory_mib,
                    loaded.kernel_gpa,
                    loaded.initrd_gpa,
                    loaded.initrd_end,
                    cfg.boot_args
                );
            }
        }
        vm
    };

    let _ = cfg.batch_explicit;
    let mut wisp_client: Option<WispWsClient> = match &cfg.wisp_url {
        Some(url) => {
            let client = WispWsClient::connect(url, cfg.wisp_origin.as_deref())?;
            vm.set_wisp_connected(true);
            if !cfg.quiet_stats {
                eprintln!("[kido-wasm] connected to Wisp relay '{url}'");
            }
            Some(client)
        }
        None => None,
    };

    let start = Instant::now();
    let mut total_steps = 0u64;
    let mut final_reason = ExitReason::StepLimit;
    let mut stdout = io::stdout().lock();
    let mut recent_console = String::new();
    let mut input_matched_at: Option<u64> = None;
    let mut input_sent = false;
    let mut snap_wait_stage: usize = 0;
    let mut snap_matched_at: Option<u64> = None;
    let mut exit_matched = false;
    let pending_input = cfg
        .input_send
        .as_ref()
        .map(|s| s.replace("\\r", "\r").replace("\\n", "\n"));

    // On warm-snapshot restore with --input-send and no --input-wait, inject immediately.
    if is_restored && cfg.input_wait.is_none() {
        if let Some(ref send) = pending_input {
            vm.push_console_input(send.as_bytes());
            input_sent = true;
            if !cfg.quiet_stats {
                eprintln!(
                    "[kido-wasm] injected {} console input bytes immediately after restore",
                    send.len()
                );
            }
        }
    }

    while total_steps < cfg.max_steps {
        vm.poll_network(start.elapsed().as_millis() as u64);
        if let Some(ref mut ws) = wisp_client {
            for frame in ws.poll_rx() {
                vm.push_wisp_rx_frame(&frame);
            }
            while let Some(frame) = vm.drain_wisp_tx_frame() {
                ws.send_binary(&frame);
            }
            ws.flush();
            if ws.is_closed() {
                vm.set_wisp_connected(false);
                wisp_client = None;
            }
        }

        let step_budget = cfg.batch_size.min(cfg.max_steps - total_steps);
        let outcome = vm.step_batch(step_budget);
        total_steps += outcome.executed;

        vm.poll_network(start.elapsed().as_millis() as u64);
        if let Some(ref mut ws) = wisp_client {
            while let Some(frame) = vm.drain_wisp_tx_frame() {
                ws.send_binary(&frame);
            }
            for frame in ws.poll_rx() {
                vm.push_wisp_rx_frame(&frame);
            }
            ws.flush();
            if ws.is_closed() {
                vm.set_wisp_connected(false);
                wisp_client = None;
            }
        }

        let out = vm.take_console_output();
        if !out.is_empty() {
            let _ = stdout.write_all(&out);
            let _ = stdout.flush();
            if (input_matched_at.is_none() && cfg.input_wait.is_some())
                || (snap_matched_at.is_none() && cfg.save_snapshot.is_some())
                || cfg.exit_wait.is_some()
            {
                recent_console.push_str(&String::from_utf8_lossy(&out));
                if recent_console.len() > 8192 {
                    let target = recent_console.len() - 4096;
                    let mut trim = target;
                    while trim < recent_console.len() && !recent_console.is_char_boundary(trim) {
                        trim += 1;
                    }
                    recent_console.drain(..trim);
                }
                if input_matched_at.is_none() {
                    if let Some(wait) = &cfg.input_wait {
                        if recent_console.contains(wait.as_str()) {
                            input_matched_at = Some(total_steps);
                            if !cfg.quiet_stats {
                                eprintln!("\n[kido-wasm] input-wait matched at insns={total_steps}");
                            }
                        }
                    }
                }
                if let Some(wait) = &cfg.exit_wait {
                    if recent_console.contains(wait.as_str()) {
                        exit_matched = true;
                    }
                }
                if snap_matched_at.is_none()
                    && cfg.save_snapshot.is_some()
                    && (pending_input.is_none() || input_sent)
                {
                    while let Some(wait) = cfg.snapshot_waits.get(snap_wait_stage) {
                        if let Some(pos) = recent_console.find(wait.as_str()) {
                            let end = pos + wait.len();
                            recent_console.drain(..end);
                            snap_wait_stage += 1;
                            if !cfg.quiet_stats {
                                eprintln!(
                                    "\n[kido-wasm] snapshot-wait[{snap_wait_stage}/{}] '{wait}' matched at insns={total_steps}",
                                    cfg.snapshot_waits.len()
                                );
                            }
                            if snap_wait_stage == cfg.snapshot_waits.len() {
                                snap_matched_at = Some(total_steps);
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                }
            }
        }

        if exit_matched {
            final_reason = ExitReason::StepLimit;
            break;
        }

        if let (Some(snap_path), Some(matched_at)) = (&cfg.save_snapshot, snap_matched_at) {
            let settled = total_steps.saturating_sub(matched_at) >= cfg.snapshot_settle
                || outcome.reason == ExitReason::WfiIdle;
            if settled {
                // Drain any residual TX bytes before capturing snapshot.
                let tail = vm.take_console_output();
                if !tail.is_empty() {
                    let _ = stdout.write_all(&tail);
                    let _ = stdout.flush();
                }
                let t_save = Instant::now();
                let (snap_bytes, stats) = save_snapshot(&vm, cfg.snapshot_compression)?;
                if let Some(parent) = snap_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        fs::create_dir_all(parent)
                            .map_err(|e| format!("create '{}': {e}", parent.display()))?;
                    }
                }
                fs::write(snap_path, &snap_bytes)
                    .map_err(|e| format!("write snapshot '{}': {e}", snap_path.display()))?;
                let save_secs = t_save.elapsed().as_secs_f64();
                let uncomp_mib = (stats.uncompressed_bytes as f64) / (1024.0 * 1024.0);
                let total_mib = (stats.total_bytes as f64) / (1024.0 * 1024.0);
                let ratio = (stats.ram_bytes as f64) / (stats.total_bytes.max(1) as f64);
                eprintln!(
                    "\n[kido-wasm] saved warm snapshot '{}' in {:.2}s: pages={}/{} ({:.1}% non-zero), dirty_blk={}, raw_payload={:.2}MiB -> file={:.2}MiB (comp={}, {:.1}x vs RAM)",
                    snap_path.display(),
                    save_secs,
                    stats.present_pages,
                    stats.total_pages,
                    (stats.present_pages as f64) * 100.0 / (stats.total_pages.max(1) as f64),
                    stats.dirty_disk_blocks,
                    uncomp_mib,
                    total_mib,
                    stats.compression.name(),
                    ratio,
                );
                return Ok(());
            }
        }

        if !input_sent {
            if let (Some(matched_at), Some(send)) = (input_matched_at, &pending_input) {
                if total_steps.saturating_sub(matched_at) >= 10_000_000
                    || outcome.reason == ExitReason::WfiIdle
                {
                    vm.push_console_input(send.as_bytes());
                    input_sent = true;
                    recent_console.clear();
                    if !cfg.quiet_stats {
                        eprintln!(
                            "\n[kido-wasm] injected {} console input bytes at insns={total_steps}",
                            send.len()
                        );
                    }
                }
            }
        }

        let waiting_for_io = wisp_client.is_some()
            || cfg.exit_wait.is_some()
            || (cfg.save_snapshot.is_some() && snap_matched_at.is_none())
            || (pending_input.is_some() && !input_sent);
        if outcome.reason == ExitReason::WfiIdle && waiting_for_io {
            thread::sleep(Duration::from_millis(2));
            continue;
        }

        if outcome.reason != ExitReason::StepLimit {
            final_reason = outcome.reason;
            break;
        }
    }

    if cfg.save_snapshot.is_some() && snap_matched_at.is_none() {
        let pending = cfg
            .snapshot_waits
            .get(snap_wait_stage)
            .map(String::as_str)
            .unwrap_or("");
        return Err(format!(
            "snapshot-wait[{}/{}] {pending:?} was not observed before reaching max-steps {}",
            snap_wait_stage + 1,
            cfg.snapshot_waits.len(),
            cfg.max_steps
        ));
    }

    if let Some(ref png_path) = cfg.screenshot_out {
        if let Some((w, h, rgba)) = vm.copy_ramfb_rgba() {
            let ratio = png_out::write_rgba_png(png_path, w, h, &rgba)?;
            if !cfg.quiet_stats {
                eprintln!(
                    "[kido-wasm] saved ramfb screenshot '{}' ({w}x{h}, nonBlackRatio={ratio:.4})",
                    png_path.display()
                );
            }
        } else if !cfg.quiet_stats {
            eprintln!(
                "[kido-wasm] warning: --screenshot-out '{}' requested but ramfb is not active",
                png_path.display()
            );
        }
    }

    let elapsed = start.elapsed();
    let secs = elapsed.as_secs_f64().max(1e-9);
    let mips = (total_steps as f64) / secs / 1_000_000.0;

    if !cfg.quiet_stats {
        eprintln!(
            "\n[kido-wasm] exit={final_reason:?} insns={total_steps} elapsed={secs:.3}s speed={mips:.2} MIPS"
        );
        eprintln!(
            "[kido-wasm] pc={:#018x} el={} mmu={} esr={:#x} far={:#x} vbar={:#x}",
            vm.cpu.pc,
            vm.cpu.current_el(),
            vm.cpu.mmu_enabled(),
            vm.cpu.sys.esr_el1,
            vm.cpu.sys.far_el1,
            vm.cpu.sys.vbar_el1,
        );
        eprintln!(
            "[kido-wasm] cntvct={} virt_ctl={:#x} virt_cval={} rx_fifo={}",
            vm.cpu.timer.counter(vm.cpu.insn_count),
            vm.cpu.timer.virt_ctl(vm.cpu.insn_count),
            vm.cpu.timer.virt_cval(),
            vm.bus.pl011.rx_fifo_len(),
        );
        if !vm.cpu.undef_log.is_empty() {
            eprintln!("[kido-wasm] undefined insns seen ({}):", vm.cpu.undef_log.len());
            for &(pc, insn) in vm.cpu.undef_log.iter().take(16) {
                eprintln!("  pc={pc:#018x} insn={insn:#010x}");
            }
        }
        if !vm.cpu.unknown_sysregs.is_empty() {
            eprintln!(
                "[kido-wasm] unknown sysregs seen ({}):",
                vm.cpu.unknown_sysregs.len()
            );
            for &(key, is_write, pc) in vm.cpu.unknown_sysregs.iter().take(16) {
                let op0 = (key >> 14) & 3;
                let op1 = (key >> 11) & 7;
                let crn = (key >> 7) & 0xF;
                let crm = (key >> 3) & 0xF;
                let op2 = key & 7;
                eprintln!(
                    "  {} S{op0}_{op1}_C{crn}_C{crm}_{op2} at pc={pc:#018x}",
                    if is_write { "MSR" } else { "MRS" }
                );
            }
        }
    }

    Ok(())
}
