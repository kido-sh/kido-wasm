mod cow_file;

use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use cow_file::CowFileDisk;
use kido_arm64_core::{ExitReason, GicVersion};
use kido_devices::Machine;

struct CliArgs {
    kernel: PathBuf,
    initrd: Option<PathBuf>,
    disk: Option<PathBuf>,
    memory_mib: usize,
    gic_version: GicVersion,
    boot_args: String,
    max_steps: u64,
    batch_size: u64,
    stop_on_undef: bool,
    quiet_stats: bool,
    input_wait: Option<String>,
    input_send: Option<String>,
}

fn usage() -> ! {
    eprintln!(
        "usage: kido-wasm-run --kernel PATH [--initrd PATH] [--disk PATH] \
         [--memory MIB] [--gic v2|v3] [--boot-args STR] [--max-steps N] [--batch N] \
         [--input-wait SUBSTR --input-send TEXT] [--stop-on-undef] [--quiet-stats]"
    );
    std::process::exit(2);
}

fn parse_args() -> Result<CliArgs, String> {
    let mut args = std::env::args().skip(1);
    let mut kernel: Option<PathBuf> = None;
    let mut initrd: Option<PathBuf> = None;
    let mut disk: Option<PathBuf> = None;
    let mut memory_mib: usize = 512;
    let mut gic_version = GicVersion::V3;
    let mut boot_args = String::from("serial=3");
    let mut max_steps: u64 = 2_000_000_000;
    let mut batch_size: u64 = 1_000_000;
    let mut stop_on_undef = false;
    let mut quiet_stats = false;
    let mut input_wait: Option<String> = None;
    let mut input_send: Option<String> = None;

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
            _ => {}
        }
        let val = args
            .next()
            .ok_or_else(|| format!("missing value for {flag}"))?;
        match flag.as_str() {
            "--kernel" => kernel = Some(PathBuf::from(val)),
            "--initrd" => initrd = Some(PathBuf::from(val)),
            "--disk" => disk = Some(PathBuf::from(val)),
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
            }
            "--input-wait" => input_wait = Some(val),
            "--input-send" => input_send = Some(val),
            other => return Err(format!("unknown flag '{other}'")),
        }
    }

    let kernel = kernel.ok_or_else(|| "--kernel is required".to_string())?;
    if !(64..=2048).contains(&memory_mib) {
        return Err(format!("--memory {memory_mib} MiB out of range 64..=2048"));
    }

    Ok(CliArgs {
        kernel,
        initrd,
        disk,
        memory_mib,
        gic_version,
        boot_args,
        max_steps,
        batch_size: batch_size.max(1),
        stop_on_undef,
        quiet_stats,
        input_wait,
        input_send,
    })
}

fn host_epoch_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(1_750_000_000)
}

fn deterministic_rng_seed(epoch: i64) -> [u8; 32] {
    let mut seed = [0u8; 32];
    let mut state = (epoch as u64) ^ 0x9E37_79B9_7F4A_7C15;
    for chunk in seed.chunks_exact_mut(8) {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        chunk.copy_from_slice(&state.to_le_bytes());
    }
    seed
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
    let kernel_bytes = fs::read(&cfg.kernel)
        .map_err(|e| format!("read kernel '{}': {e}", cfg.kernel.display()))?;
    let initrd_bytes = match &cfg.initrd {
        Some(p) => fs::read(p).map_err(|e| format!("read initrd '{}': {e}", p.display()))?,
        None => Vec::new(),
    };

    let epoch = host_epoch_secs();
    let ram_bytes = cfg.memory_mib * 1024 * 1024;
    let mut vm = Machine::new_with_gic(ram_bytes, epoch, cfg.gic_version)?;
    vm.cpu.stop_on_undef = cfg.stop_on_undef;

    if let Some(ref disk_path) = cfg.disk {
        let cow = CowFileDisk::open_readonly(disk_path)?;
        vm.attach_blk(Box::new(cow))?;
    }

    let loaded = vm.load_images(
        &kernel_bytes,
        &initrd_bytes,
        &cfg.boot_args,
        deterministic_rng_seed(epoch),
    )?;

    if !cfg.quiet_stats {
        eprintln!(
            "[kido-wasm] RAM={}MiB kernel={:#x} initrd={:#x}..{:#x} bootargs=\"{}\"",
            cfg.memory_mib, loaded.kernel_gpa, loaded.initrd_gpa, loaded.initrd_end, cfg.boot_args
        );
    }

    let start = Instant::now();
    let mut total_steps = 0u64;
    let mut final_reason = ExitReason::StepLimit;
    let mut stdout = io::stdout().lock();
    let mut recent_console = String::new();
    let mut input_matched_at: Option<u64> = None;
    let mut input_sent = false;
    let pending_input = cfg
        .input_send
        .as_ref()
        .map(|s| s.replace("\\r", "\r").replace("\\n", "\n"));

    while total_steps < cfg.max_steps {
        let step_budget = cfg.batch_size.min(cfg.max_steps - total_steps);
        let outcome = vm.step_batch(step_budget);
        total_steps += outcome.executed;

        let out = vm.take_console_output();
        if !out.is_empty() {
            let _ = stdout.write_all(&out);
            let _ = stdout.flush();
            if input_matched_at.is_none() && cfg.input_wait.is_some() {
                recent_console.push_str(&String::from_utf8_lossy(&out));
                if recent_console.len() > 4096 {
                    let trim = recent_console.len() - 2048;
                    recent_console.drain(..trim);
                }
                if let Some(wait) = &cfg.input_wait {
                    if recent_console.contains(wait.as_str()) {
                        input_matched_at = Some(total_steps);
                        if !cfg.quiet_stats {
                            eprintln!("\n[kido-wasm] input-wait matched at insns={total_steps}");
                        }
                    }
                }
            }
        }
        if !input_sent {
            if let (Some(matched_at), Some(send)) = (input_matched_at, &pending_input) {
                if total_steps.saturating_sub(matched_at) >= 10_000_000 {
                    vm.push_console_input(send.as_bytes());
                    input_sent = true;
                    if !cfg.quiet_stats {
                        eprintln!(
                            "\n[kido-wasm] injected {} console input bytes at insns={total_steps}",
                            send.len()
                        );
                    }
                }
            }
        }

        if outcome.reason != ExitReason::StepLimit {
            final_reason = outcome.reason;
            break;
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
