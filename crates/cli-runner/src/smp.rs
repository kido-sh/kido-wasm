use std::fs;
use std::io::{self, Write};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use kido_arm64_core::{ExitReason, MAX_VCPUS, VCPU_STATE_OFF};
use kido_devices::pci::{NullShmBarBackend, SharedMemoryRegion, ShmBarConfig};
use kido_devices::virtio::blk::BlockBackend;
use kido_devices::virtio::input::VirtioInput;
use kido_devices::virtio::rng::VirtioRng;
use kido_devices::SmpMachine;
use kido_snapshot::{
    decompress_gzip_bounded, restore_smp_snapshot_with_metal, save_smp_snapshot,
};
use kido_virtio_metal::{VirtioMetal, DEFAULT_METAL_PCI_SLOT};
use kido_virtio_net::{VirtioNet, DEFAULT_GUEST_MAC, DEFAULT_NET_PCI_SLOT};

use crate::cow_file::CowFileDisk;
use crate::png_out;
use crate::wgpu_backend::WgpuMetalBackend;
use crate::wisp_client::WispWsClient;
use crate::{deterministic_rng_seed, host_epoch_secs, open_disk_backend, CliArgs};

const MAX_INITRD_UNCOMPRESSED: usize = 128 * 1024 * 1024;

fn maybe_gunzip(bytes: Vec<u8>) -> Result<Vec<u8>, String> {
    if bytes.len() >= 2 && bytes[0] == 0x1f && bytes[1] == 0x8b {
        decompress_gzip_bounded(&bytes, MAX_INITRD_UNCOMPRESSED)
    } else {
        Ok(bytes)
    }
}

pub fn run_smp(cfg: CliArgs) -> Result<(), String> {
    let is_restored;
    let vm: Arc<SmpMachine> = if let Some(ref snap_path) = cfg.restore_snapshot {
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
        let (restored, hdr) =
            restore_smp_snapshot_with_metal(&snap_bytes, cfg.cpus, backends, |metal_snap| {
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
        restored.set_stop_on_undef(cfg.stop_on_undef);
        let restore_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if !cfg.quiet_stats {
            eprintln!(
                "[kido-wasm] restored SMP snapshot '{}' (v{}, {} vCPUs) in {:.1}ms (RAM={}MiB comp={} file={:.2}MiB)",
                snap_path.display(),
                hdr.version,
                restored.num_vcpus,
                restore_ms,
                hdr.ram_size / (1024 * 1024),
                hdr.compression.name(),
                (snap_bytes.len() as f64) / (1024.0 * 1024.0),
            );
        }
        Arc::new(restored)
    } else {
        is_restored = false;
        let epoch = host_epoch_secs();
        let ram_bytes = cfg.memory_mib * 1024 * 1024;
        let vm = Arc::new(SmpMachine::new(cfg.cpus, ram_bytes, epoch)?);
        vm.set_stop_on_undef(cfg.stop_on_undef);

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
                    "[kido-wasm] SMP UEFI vCPUs={} RAM={}MiB firmware='{}' ({} KiB) cdroms={}",
                    vm.num_vcpus,
                    cfg.memory_mib,
                    uefi_path.display(),
                    fw_bytes.len() / 1024,
                    cfg.cdroms.len(),
                );
            }
        } else {
            let kernel_path = cfg.kernel.as_ref().unwrap();
            let kernel_bytes = fs::read(kernel_path)
                .map_err(|e| format!("read kernel '{}': {e}", kernel_path.display()))?;
            let initrd_bytes = match &cfg.initrd {
                Some(p) => maybe_gunzip(
                    fs::read(p).map_err(|e| format!("read initrd '{}': {e}", p.display()))?,
                )?,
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
                    "[kido-wasm] SMP vCPUs={} RAM={}MiB kernel={:#x} initrd={:#x}..{:#x} bootargs=\"{}\"",
                    vm.num_vcpus,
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

    // In headless cli-runner mode, allow fast-forward ONLY when ALL online vCPUs are simultaneously WFI.
    vm.shared.fast_forward_all_wfi.store(1, Ordering::Release);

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

    // Spawn secondary vCPU threads (1..num_vcpus).
    let mut secondary_handles = Vec::with_capacity(vm.num_vcpus.saturating_sub(1));
    let mut secondary_mask: u32 = 0;
    let sec_batch = cfg.batch_size.clamp(16_384, 250_000);
    for vcpu_id in 1..vm.num_vcpus {
        secondary_mask |= 1u32 << vcpu_id;
        let vm_clone = Arc::clone(&vm);
        let handle = thread::Builder::new()
            .name(format!("kido-vcpu-{vcpu_id}"))
            .spawn(move || {
                while vm_clone.shared.halt_requested.load(Ordering::Acquire) == 0 {
                    let out = vm_clone.step_vcpu(vcpu_id, sec_batch, 10);
                    if matches!(
                        out.reason,
                        ExitReason::SystemOff
                            | ExitReason::SystemReset
                            | ExitReason::UndefinedInstruction { .. }
                            | ExitReason::FaultLoop { .. }
                    ) {
                        vm_clone.shared.request_halt(match out.reason {
                            ExitReason::SystemOff => 2,
                            ExitReason::SystemReset => 3,
                            _ => 5,
                        });
                        break;
                    }
                }
            })
            .map_err(|e| format!("spawn vcpu {vcpu_id} thread: {e}"))?;
        secondary_handles.push(handle);
    }

    let start = Instant::now();
    let initial_per_cpu: Vec<u64> = (0..vm.num_vcpus)
        .map(|i| vm.shared.vcpus[i].insn_count_shared.load(Ordering::Relaxed))
        .collect();
    let initial_insns: u64 = initial_per_cpu.iter().sum();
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

    let v0_batch = cfg.batch_size.clamp(16_384, 250_000);
    loop {
        let total_insns = vm.shared.total_insns().saturating_sub(initial_insns);
        if total_insns >= cfg.max_steps {
            break;
        }
        if vm.shared.halt_requested.load(Ordering::Acquire) != 0 {
            let code = vm.shared.halt_code.load(Ordering::Acquire);
            final_reason = match code {
                2 => ExitReason::SystemOff,
                3 => ExitReason::SystemReset,
                _ => ExitReason::CpuOff,
            };
            break;
        }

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

        let step_budget = v0_batch.min(cfg.max_steps.saturating_sub(total_insns).max(1));
        let outcome = vm.step_vcpu(0, step_budget, 2);
        let total_steps = vm.shared.total_insns().saturating_sub(initial_insns);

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
                                eprintln!(
                                    "\n[kido-wasm] input-wait matched at total_insns={total_steps}"
                                );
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
                                    "\n[kido-wasm] snapshot-wait[{snap_wait_stage}/{}] '{wait}' matched at total_insns={total_steps}",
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
                let paused = vm.pause_all_secondaries(secondary_mask, 5_000);
                if !paused {
                    vm.resume_all();
                    return Err("timed out waiting for secondary vCPUs to reach snapshot barrier".to_string());
                }
                let tail = vm.take_console_output();
                if !tail.is_empty() {
                    let _ = stdout.write_all(&tail);
                    let _ = stdout.flush();
                }
                let t_save = Instant::now();
                let (snap_bytes, stats) = save_smp_snapshot(&vm, cfg.snapshot_compression)?;
                vm.resume_all();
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
                    "\n[kido-wasm] saved SMP v2 snapshot ({} vCPUs) '{}' in {:.2}s: pages={}/{} ({:.1}% non-zero), dirty_blk={}, raw_payload={:.2}MiB -> file={:.2}MiB (comp={}, {:.1}x vs RAM)",
                    vm.num_vcpus,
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
                vm.shared.request_halt(2);
                for h in secondary_handles {
                    let _ = h.join();
                }
                return Ok(());
            }
        }

        if !input_sent {
            if let (Some(matched_at), Some(send)) = (input_matched_at, &pending_input) {
                if total_steps.saturating_sub(matched_at) >= 2_000_000
                    || outcome.reason == ExitReason::WfiIdle
                {
                    vm.push_console_input(send.as_bytes());
                    input_sent = true;
                    recent_console.clear();
                    if !cfg.quiet_stats {
                        eprintln!(
                            "\n[kido-wasm] injected {} console input bytes at total_insns={total_steps}",
                            send.len()
                        );
                    }
                }
            }
        }

        if outcome.reason == ExitReason::WfiIdle {
            let waiting_for_io = wisp_client.is_some()
                || cfg.exit_wait.is_some()
                || (cfg.save_snapshot.is_some() && snap_matched_at.is_none())
                || (pending_input.is_some() && !input_sent)
                || vm.shared.online_running_mask.load(Ordering::Acquire) != 0;
            if waiting_for_io {
                // Only sleep briefly when another vCPU is running or waiting on host I/O.
                if vm.shared.online_running_mask.load(Ordering::Acquire) != 0 {
                    thread::sleep(Duration::from_millis(1));
                }
                continue;
            }
        }

        if outcome.reason != ExitReason::StepLimit && outcome.reason != ExitReason::WfiIdle {
            final_reason = outcome.reason;
            break;
        }
    }

    vm.shared.request_halt(2);
    for h in secondary_handles {
        let _ = h.join();
    }
    let tail_console = vm.take_console_output_blocking();
    if !tail_console.is_empty() {
        let _ = stdout.write_all(&tail_console);
        let _ = stdout.flush();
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
                    "[kido-wasm] saved SMP ramfb screenshot '{}' ({w}x{h}, nonBlackRatio={ratio:.4})",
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
    let total_steps = vm.shared.total_insns().saturating_sub(initial_insns);
    let mips = (total_steps as f64) / secs / 1_000_000.0;

    if !cfg.quiet_stats {
        let mut per_cpu = Vec::with_capacity(vm.num_vcpus.min(MAX_VCPUS));
        let mut online_count = 0usize;
        for (i, &init_c) in initial_per_cpu.iter().enumerate().take(vm.num_vcpus) {
            let insns = vm.shared.vcpus[i]
                .insn_count_shared
                .load(Ordering::Relaxed)
                .saturating_sub(init_c);
            let st = vm.shared.vcpus[i].state.load(Ordering::Relaxed);
            if st != VCPU_STATE_OFF || insns > 0 {
                online_count += 1;
            }
            per_cpu.push(format!("cpu{i}={:.2}M", insns as f64 / 1_000_000.0));
        }
        eprintln!(
            "\n[kido-wasm] SMP({}/{} active) exit={final_reason:?} total_insns={total_steps} elapsed={secs:.3}s aggregate_speed={mips:.2} MIPS",
            online_count, vm.num_vcpus
        );
        eprintln!("[kido-wasm] per-cpu: {}", per_cpu.join(" "));
    }

    Ok(())
}
