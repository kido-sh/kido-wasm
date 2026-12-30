use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use kido_arm64_core::{ExitReason, StepOutcome, MAX_VCPUS};
use kido_devices::SmpMachine;
use kido_devices::Machine;
use kido_snapshot::{
    save_smp_snapshot_chunked, save_snapshot_chunked, ChunkedSnapshotBuf, SnapshotCompression,
    SnapshotStats,
};

struct SmpRegistry {
    generation: u32,
    active: Option<Arc<SmpMachine>>,
}

static SMP_GLOBAL: Mutex<SmpRegistry> = Mutex::new(SmpRegistry {
    generation: 0,
    active: None,
});

/// Count of secondary Web Workers currently executing inside Rust SMP exports.
/// Primary worker waits for this counter to reach 0 before terminating workers or
/// freeing their stacks/TLS so `Arc<SmpMachine>` and allocator locks never leak.
static SMP_ACTIVE_WORKERS: AtomicU32 = AtomicU32::new(0);

/// RAII guard that tracks secondary worker entry/exit across Rust SMP FFI calls.
/// Declare this BEFORE cloning `Arc<SmpMachine>` so LIFO drop order guarantees the
/// `Arc` drops before the active-worker counter decrements.
pub(crate) struct ActiveWorkerGuard;

impl ActiveWorkerGuard {
    #[inline]
    pub(crate) fn enter() -> Self {
        SMP_ACTIVE_WORKERS.fetch_add(1, Ordering::AcqRel);
        Self
    }
}

impl Drop for ActiveWorkerGuard {
    #[inline]
    fn drop(&mut self) {
        SMP_ACTIVE_WORKERS.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Register a newly booted or restored `SmpMachine` globally so secondary Web Workers
/// (`smp-worker.js`) can attach to it in shared Wasm linear memory.
pub fn register_smp_machine(vm: Arc<SmpMachine>) -> u32 {
    let mut reg = SMP_GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(prev) = reg.active.take() {
        prev.shared.request_halt(2);
    }
    reg.generation = reg.generation.wrapping_add(1).max(1);
    reg.active = Some(vm);
    reg.generation
}

/// Signal halt on any active global `SmpMachine` and clear the registry.
pub fn clear_smp_machine() {
    let mut reg = SMP_GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(prev) = reg.active.take() {
        prev.shared.request_halt(2);
    }
}

pub fn active_smp_generation() -> u32 {
    let reg = SMP_GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    if reg.active.is_some() {
        reg.generation
    } else {
        0
    }
}

pub fn get_smp_machine_for_gen(expected_gen: u32) -> Option<Arc<SmpMachine>> {
    let reg = SMP_GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    if reg.generation == expected_gen {
        reg.active.as_ref().map(Arc::clone)
    } else {
        None
    }
}

pub fn active_smp_machine() -> Option<Arc<SmpMachine>> {
    let reg = SMP_GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    reg.active.as_ref().map(Arc::clone)
}

/// Unified wrapper over single-vCPU `Machine` and multi-vCPU `SmpMachine`.
#[allow(clippy::large_enum_variant)]
pub enum ActiveMachine {
    Single(Machine),
    Smp(Arc<SmpMachine>),
}

impl ActiveMachine {
    pub fn pc(&self) -> u64 {
        match self {
            Self::Single(m) => m.cpu.pc,
            Self::Smp(s) => s.shared.vcpus[0].pc_shared.load(Ordering::Relaxed),
        }
    }

    pub fn insn_count(&self) -> u64 {
        match self {
            Self::Single(m) => m.cpu.insn_count,
            Self::Smp(s) => s.shared.total_insns(),
        }
    }

    pub fn ram_len(&self) -> usize {
        match self {
            Self::Single(m) => m.bus.ram.len(),
            Self::Smp(s) => s.ram.len(),
        }
    }

    pub fn ramfb_direct_view(&self) -> Option<(kido_devices::uefi::RamfbConfig, usize, usize)> {
        let (fb, ram) = match self {
            Self::Single(m) => (m.ramfb()?, &m.bus.ram),
            Self::Smp(s) => (s.ramfb()?, &s.ram),
        };
        let byte_len = fb.byte_len()?;
        let off = usize::try_from(fb.addr.checked_sub(ram.base())?).ok()?;
        let end = off.checked_add(byte_len)?;
        if end > ram.len() {
            return None;
        }
        let host_ptr = (ram.raw_ptr() as usize).checked_add(off)?;
        Some((fb, host_ptr, byte_len))
    }

    pub fn step_batch(&mut self, max_steps: u64) -> StepOutcome {
        match self {
            Self::Single(m) => m.step_batch(max_steps),
            Self::Smp(s) => s.step_vcpu(0, max_steps, 0),
        }
    }

    pub fn step_batch_with_time_and_jit<F>(
        &mut self,
        max_steps: u64,
        host_now_ns: Option<u64>,
        jit_invoke: &mut F,
    ) -> StepOutcome
    where
        F: FnMut(&mut kido_arm64_core::Cpu, &mut kido_devices::MachineBus, u32, u32) -> u32,
    {
        match self {
            Self::Single(m) => m.step_batch_with_time_and_jit(max_steps, host_now_ns, jit_invoke),
            Self::Smp(s) => {
                if let Some(now_ns) = host_now_ns {
                    s.shared.clock.set_wall_clock_enabled(true);
                    if s.shared.online_running_mask.load(Ordering::Acquire) != 0 {
                        s.shared.clock.update_host_ns(now_ns);
                    } else {
                        s.shared.clock.record_host_ns(now_ns);
                    }
                }
                s.step_vcpu_with_jit(0, max_steps, 0, &mut crate::jit_bridge::invoke_jit_slot_smp)
            }
        }
    }

    pub fn next_timer_deadline_ns(&self) -> Option<u64> {
        match self {
            Self::Single(m) => m.cpu.next_timer_deadline_ns,
            Self::Smp(s) => s.next_timer_deadline_ns(),
        }
    }

    pub fn take_console_output(&mut self) -> Vec<u8> {
        match self {
            Self::Single(m) => m.take_console_output(),
            Self::Smp(s) => s.take_console_output(),
        }
    }

    pub fn push_console_input(&mut self, bytes: &[u8]) {
        match self {
            Self::Single(m) => m.push_console_input(bytes),
            Self::Smp(s) => s.push_console_input(bytes),
        }
    }

    pub fn set_wisp_connected(&mut self, connected: bool) {
        match self {
            Self::Single(m) => m.set_wisp_connected(connected),
            Self::Smp(s) => s.set_wisp_connected(connected),
        }
    }

    pub fn poll_network(&mut self, now_ms: u64) {
        match self {
            Self::Single(m) => m.poll_network(now_ms),
            Self::Smp(s) => {
                s.shared.clock.update_host_ms(now_ms as f64);
                s.poll_network(now_ms);
            }
        }
    }

    pub fn drain_wisp_tx_frame(&mut self) -> Option<Vec<u8>> {
        match self {
            Self::Single(m) => m.drain_wisp_tx_frame(),
            Self::Smp(s) => s.drain_wisp_tx_frame(),
        }
    }

    pub fn push_wisp_rx_frame(&mut self, frame: &[u8]) {
        match self {
            Self::Single(m) => m.push_wisp_rx_frame(frame),
            Self::Smp(s) => s.push_wisp_rx_frame(frame),
        }
    }

    pub fn wisp_stream_rx_room(&self, stream_id: u32) -> Option<usize> {
        match self {
            Self::Single(m) => m.wisp_stream_rx_room(stream_id),
            Self::Smp(s) => s.wisp_stream_rx_room(stream_id),
        }
    }

    pub fn metal_reset_gen(&self) -> u64 {
        match self {
            Self::Single(m) => m.metal_reset_gen(),
            Self::Smp(s) => s.metal_reset_gen(),
        }
    }

    pub fn set_metal_host_checkpoint(&mut self, blob: Vec<u8>) {
        match self {
            Self::Single(m) => m.set_metal_host_checkpoint(blob),
            Self::Smp(s) => s.set_metal_host_checkpoint(blob),
        }
    }

    pub fn metal_push_input_events(&mut self, raw_events: &[u8]) -> u32 {
        match self {
            Self::Single(m) => m.metal_push_input_events(raw_events),
            Self::Smp(s) => s.metal_push_input_events(raw_events),
        }
    }

    pub fn push_virtio_input_events(
        &mut self,
        profile: u8,
        events: &[kido_devices::virtio::VirtioInputEvent],
    ) -> bool {
        match self {
            Self::Single(m) => m.push_virtio_input_events(profile, events),
            Self::Smp(s) => s.push_virtio_input_events(profile, events),
        }
    }

    pub fn metal_set_input_caps(&mut self, tier: u32, source_max_hz: u32, cap_flags: u32) {
        match self {
            Self::Single(m) => m.metal_set_input_caps(tier, source_max_hz, cap_flags),
            Self::Smp(s) => s.metal_set_input_caps(tier, source_max_hz, cap_flags),
        }
    }

    pub fn metal_clear_input_queue(&mut self) {
        match self {
            Self::Single(m) => m.metal_clear_input_queue(),
            Self::Smp(s) => s.metal_clear_input_queue(),
        }
    }

    pub fn flush_metal_completions(&mut self) {
        match self {
            Self::Single(m) => m.flush_metal_completions(),
            Self::Smp(s) => s.flush_metal_completions(),
        }
    }

    pub fn has_pending_metal_req(&self) -> bool {
        match self {
            Self::Single(m) => m.has_pending_metal_req(),
            Self::Smp(s) => s.has_pending_metal_req(),
        }
    }

    pub fn take_metal_req(&mut self) -> Option<Vec<u8>> {
        match self {
            Self::Single(m) => m.take_metal_req(),
            Self::Smp(s) => s.take_metal_req(),
        }
    }

    pub fn complete_metal_req(
        &mut self,
        req_id: u64,
        status: i32,
        arg0: u64,
        arg1: u64,
        extra: &[u8],
    ) -> Result<(), String> {
        match self {
            Self::Single(m) => m.complete_metal_req(req_id, status, arg0, arg1, extra),
            Self::Smp(s) => s.complete_metal_req(req_id, status, arg0, arg1, extra),
        }
    }

    pub fn check_metal_snapshot_idle(&self) -> Result<(), String> {
        match self {
            Self::Single(m) => m.check_metal_snapshot_idle(),
            Self::Smp(s) => s.check_metal_snapshot_idle(),
        }
    }

    pub fn save_snapshot_chunked(
        &self,
        comp: SnapshotCompression,
    ) -> Result<(ChunkedSnapshotBuf, SnapshotStats), String> {
        match self {
            Self::Single(m) => save_snapshot_chunked(m, comp),
            Self::Smp(s) => save_smp_snapshot_chunked(s, comp),
        }
    }
}

/// Returns `1` if this Wasm binary was compiled with `+atomics` shared-memory SMP support, `0` otherwise.
#[no_mangle]
pub extern "C" fn vm_is_smp_build() -> u32 {
    #[cfg(target_feature = "atomics")]
    {
        1
    }
    #[cfg(not(target_feature = "atomics"))]
    {
        0
    }
}

/// Return the active global SMP VM generation ID (0 if single-vCPU or inactive).
#[no_mangle]
pub extern "C" fn vm_smp_generation() -> u32 {
    active_smp_generation()
}

/// Return the number of configured vCPUs in the active SMP VM (or 1 if single-vCPU).
#[no_mangle]
pub extern "C" fn vm_smp_num_vcpus() -> u32 {
    match active_smp_machine() {
        Some(s) => s.num_vcpus as u32,
        None => 1,
    }
}

/// Entrypoint called in a loop by secondary Web Workers (`smp-worker.js`).
///
/// Returns executed instructions (`>= 0`), or `-1` when the VM generation ended or halted.
#[no_mangle]
pub extern "C" fn vm_smp_worker_step(
    vcpu_id: u32,
    generation: u32,
    max_insns: u32,
    max_wait_ms: u32,
) -> i32 {
    let _worker_guard = ActiveWorkerGuard::enter();
    let Some(smp) = get_smp_machine_for_gen(generation) else {
        return -1;
    };
    if smp.shared.halt_requested.load(Ordering::Acquire) != 0 {
        return -1;
    }
    let out = smp.step_vcpu_with_jit(
        vcpu_id as usize,
        max_insns as u64,
        max_wait_ms as u64,
        &mut crate::jit_bridge::invoke_jit_slot_smp,
    );
    if matches!(
        out.reason,
        ExitReason::SystemOff
            | ExitReason::SystemReset
            | ExitReason::UndefinedInstruction { .. }
            | ExitReason::FaultLoop { .. }
    ) {
        let code = match out.reason {
            ExitReason::SystemOff => 2,
            ExitReason::SystemReset => 3,
            _ => 5,
        };
        smp.shared.request_halt(code);
        return -1;
    }
    if smp.shared.halt_requested.load(Ordering::Acquire) != 0 {
        return -1;
    }
    out.executed.min(i32::MAX as u64) as i32
}

/// Pause all secondary SMP workers at a clean barrier before capturing a `.kwsn` v2 snapshot.
/// Returns `1` if all workers in `expected_mask` acknowledged the pause, `0` on timeout.
#[no_mangle]
pub extern "C" fn vm_smp_pause_secondaries(expected_mask: u32, max_spins: u32) -> i32 {
    let Some(smp) = active_smp_machine() else {
        return 1;
    };
    i32::from(smp.pause_all_secondaries(expected_mask, max_spins))
}

/// Resume secondary SMP workers after capturing a snapshot.
#[no_mangle]
pub extern "C" fn vm_smp_resume_secondaries() {
    if let Some(smp) = active_smp_machine() {
        smp.resume_all();
    }
}

/// Signal halt and wake all secondary SMP workers cleanly.
#[no_mangle]
pub extern "C" fn vm_smp_stop() {
    clear_smp_machine();
}

/// Return the number of secondary SMP Web Workers currently executing inside Rust exports.
#[no_mangle]
pub extern "C" fn vm_smp_active_workers() -> u32 {
    SMP_ACTIVE_WORKERS.load(Ordering::Acquire)
}

/// Return pointer to vCPU 0's `AtomicU32` `wake_futex` in shared linear memory for JS `Atomics.waitAsync`,
/// or null if SMP is not active.
#[no_mangle]
pub extern "C" fn vm_smp_wake_futex_ptr() -> *const u32 {
    match active_smp_machine() {
        Some(s) => &s.shared.vcpus[0].wake_futex as *const std::sync::atomic::AtomicU32 as *const u32,
        None => std::ptr::null(),
    }
}

/// Wake vCPU 0's `wake_futex` (cancels any pending `Atomics.waitAsync` cleanly on JS wakeup).
#[no_mangle]
pub extern "C" fn vm_smp_wake_vcpu0() {
    if let Some(s) = active_smp_machine() {
        s.shared.wake_vcpu(0);
    }
}

/// Wake all vCPUs' `wake_futex`es (used on `kirito-invalidate` and background-to-foreground return).
#[no_mangle]
pub extern "C" fn vm_smp_wake_all() {
    if let Some(s) = active_smp_machine() {
        s.shared.wake_all();
    }
}

/// Return lock-free bitmask of vCPUs currently executing guest instructions (0 when all WFI idle).
#[no_mangle]
pub extern "C" fn vm_smp_running_mask() -> u32 {
    match active_smp_machine() {
        Some(s) => s.shared.online_running_mask.load(Ordering::Acquire),
        None => 0,
    }
}

/// Snapshot vCPU 0's `wake_futex` sequence if safe to sleep in `Atomics.waitAsync`, or `-1.0` if work is pending.
#[no_mangle]
pub extern "C" fn vm_smp_vcpu0_idle_seq() -> f64 {
    match active_smp_machine() {
        Some(s) => match s.vcpu0_idle_wait_seq() {
            Some(seq) => seq as f64,
            None => -1.0,
        },
        None => -1.0,
    }
}

/// Coalesced idle WFI floor (350 ms) for secondary vCPUs while the browser tab is hidden.
const HIDDEN_MIN_WAIT_NS: u64 = 350_000_000;

/// Toggle hidden-tab idle coalescing for secondary vCPUs (wakes all vCPUs immediately on visible).
#[no_mangle]
pub extern "C" fn vm_smp_set_hidden(hidden: u32) {
    if let Some(s) = active_smp_machine() {
        let floor = if hidden != 0 { HIDDEN_MIN_WAIT_NS } else { 0 };
        s.shared.hidden_min_wait_ns.store(floor, Ordering::Release);
        if hidden == 0 {
            s.shared.wake_all();
        }
    }
}

/// Write 36 `u64` SMP telemetry values (288 bytes) lock-free into `out_ptr`:
/// - `[0]`: `num_vcpus`
/// - `[1]`: `online_mask`
/// - `[2]`: `running_mask`
/// - `[3]`: `total_insns`
/// - `[4..20]`: per-vCPU `insn_count[0..16]`
/// - `[20..36]`: per-vCPU `state[0..16]` (`0=off, 1=booting, 2=running, 3=wfi, 4=halted`)
///
/// # Safety
/// `out_ptr` must be valid for 36 writable `u64` elements (288 bytes).
#[no_mangle]
pub unsafe extern "C" fn vm_smp_stats(out_ptr: *mut u64) {
    if out_ptr.is_null() || (out_ptr as usize).checked_add(36 * 8).is_none() {
        return;
    }
    let mut vals = [0u64; 36];
    if let Some(smp) = active_smp_machine() {
        vals[0] = smp.num_vcpus as u64;
        vals[1] = smp.shared.online_mask() as u64;
        vals[2] = smp.shared.online_running_mask.load(Ordering::Relaxed) as u64;
        vals[3] = smp.shared.total_insns();
        for i in 0..smp.num_vcpus.min(MAX_VCPUS) {
            vals[4 + i] = smp.shared.vcpus[i]
                .insn_count_shared
                .load(Ordering::Relaxed);
            vals[20 + i] = smp.shared.vcpus[i].state.load(Ordering::Relaxed) as u64;
        }
    } else {
        vals[0] = 1;
        vals[1] = 1;
        vals[2] = 1;
        vals[20] = 2; // VCPU_STATE_RUNNING
    }
    for (i, v) in vals.into_iter().enumerate() {
        unsafe { out_ptr.add(i).write_unaligned(v) };
    }
}
