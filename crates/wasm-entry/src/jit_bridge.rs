use std::cell::Cell;

use kido_arm64_core::{
    exec, mmu, Cpu, JitCpuState, JitEntryFn, SystemBus, JIT_CODE_PAGE_SHIFT, JIT_CODE_PAGE_SIZE,
    JIT_EXIT_BUDGET, JIT_EXIT_EXCEPTION, JIT_EXIT_FALLBACK, JIT_EXIT_NONE, JIT_EXIT_SMC,
    JIT_EXIT_WFI,
};
use kido_devices::MachineBus;

use crate::smp::ActiveMachine;
use crate::{try_with_state, RuntimeState};

#[cfg(not(target_arch = "wasm32"))]
use std::cell::RefCell;
#[cfg(not(target_arch = "wasm32"))]
use std::collections::BTreeMap;

#[derive(Clone, Copy)]
struct ActiveJitHost {
    cpu: *mut Cpu,
    bus: *mut MachineBus,
}

thread_local! {
    /// Active `(cpu, bus)` raw pointers while a JIT block is executing via `call_indirect`.
    /// Avoids `RefCell` re-entrancy conflicts when compiled Wasm calls back into `env.jit_*`.
    static ACTIVE_JIT_HOST: Cell<Option<ActiveJitHost>> = const { Cell::new(None) };
}

#[cfg(not(target_arch = "wasm32"))]
thread_local! {
    static NATIVE_JIT_TABLE: RefCell<BTreeMap<u32, JitEntryFn>> = const { RefCell::new(BTreeMap::new()) };
}

struct ActiveJitGuard {
    prev: Option<ActiveJitHost>,
}

impl ActiveJitGuard {
    fn enter(cpu: *mut Cpu, bus: *mut MachineBus) -> Self {
        let prev = ACTIVE_JIT_HOST.with(|c| c.replace(Some(ActiveJitHost { cpu, bus })));
        Self { prev }
    }
}

impl Drop for ActiveJitGuard {
    fn drop(&mut self) {
        ACTIVE_JIT_HOST.with(|c| c.set(self.prev));
    }
}

#[inline(never)]
extern "C" fn jit_table_type_sentinel(_cpu_ptr: u32, _pc_off: u32) -> u32 {
    JIT_EXIT_FALLBACK
}

/// Register a native mock JIT function for a table slot in non-wasm32 unit tests.
#[cfg(not(target_arch = "wasm32"))]
pub fn register_native_jit_fn(slot: u32, f: JitEntryFn) {
    NATIVE_JIT_TABLE.with(|tbl| {
        tbl.borrow_mut().insert(slot, f);
    });
}

/// Clear all native mock JIT test functions.
#[cfg(not(target_arch = "wasm32"))]
pub fn clear_native_jit_fns() {
    NATIVE_JIT_TABLE.with(|tbl| {
        tbl.borrow_mut().clear();
    });
}

/// Invoke compiled JIT page slot through Wasm `__indirect_function_table` with zero JS crossings.
pub(crate) fn invoke_jit_slot(
    cpu: &mut Cpu,
    bus: &mut MachineBus,
    slot: u32,
    pc_off: u32,
) -> u32 {
    let state_ptr = (&mut *cpu.jit_state as *mut JitCpuState) as usize as u32;
    let cpu_ptr = cpu as *mut Cpu;
    let bus_ptr = bus as *mut MachineBus;
    let exit = {
        let _guard = ActiveJitGuard::enter(cpu_ptr, bus_ptr);
        dispatch_raw_slot(slot, state_ptr, pc_off)
    };
    cpu.sync_from_jit_state();
    exit
}

#[inline(always)]
fn dispatch_raw_slot(slot: u32, state_ptr: u32, pc_off: u32) -> u32 {
    if slot == 0 {
        return JIT_EXIT_FALLBACK;
    }
    #[cfg(target_arch = "wasm32")]
    {
        // SAFETY: `slot` was validated against `[jit_table_base, jit_table_base + jit_table_cap)`
        // and populated in JS `__indirect_function_table` with a `(param i32 i32) (result i32)`
        // entrypoint compiled for this PA page.
        let func: JitEntryFn = unsafe { core::mem::transmute::<usize, JitEntryFn>(slot as usize) };
        func(state_ptr, pc_off)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let maybe_fn = NATIVE_JIT_TABLE.with(|tbl| tbl.borrow().get(&slot).copied());
        match maybe_fn {
            Some(func) => func(state_ptr, pc_off),
            None => JIT_EXIT_FALLBACK,
        }
    }
}

fn with_active_jit_host<R: Copy>(default: R, f: impl FnOnce(&mut Cpu, &mut MachineBus) -> R) -> R {
    let active = ACTIVE_JIT_HOST.with(|c| c.get());
    if let Some(host) = active {
        // SAFETY: Single-threaded Wasm/worker execution; the outer `invoke_jit_slot` frame holds
        // no live `&mut` references while the JIT block executes `call_indirect` -> `jit_*`.
        let cpu = unsafe { &mut *host.cpu };
        let bus = unsafe { &mut *host.bus };
        return f(cpu, bus);
    }
    try_with_state(default, |st| {
        let Some(ActiveMachine::Single(ref mut machine)) = st.machine else {
            return default;
        };
        f(&mut machine.cpu, &mut machine.bus)
    })
}

fn sync_tlb_meta_to_jit_state(cpu: &mut Cpu, bus: &MachineBus) {
    let el = cpu.current_el();
    let pan_active = el == 1 && (cpu.pstate & kido_arm64_core::cpu::PSTATE_PAN) != 0;
    let tlb_gen_shifted = if cpu.mmu_enabled() {
        cpu.tlb_gen << 8
    } else {
        0
    };
    let st = &mut *cpu.jit_state;
    st.tlb_gen_shifted = tlb_gen_shifted;
    st.tlb_page_shift = cpu.tlb_page_shift;
    st.ram_base_ptr = bus.ram().as_ptr() as usize as u32;
    st.el_perm_read = mmu::fast_tlb_req_perm(el, mmu::AccessType::Read, pan_active);
    st.el_perm_write = mmu::fast_tlb_req_perm(el, mmu::AccessType::Write, pan_active);
    st.jit_epoch = cpu.jit_epoch;
    st.excl_valid = u32::from(cpu.excl.valid);
}

fn sync_exception_to_jit_state(cpu: &mut Cpu, bus: &MachineBus, fault_va: u64) {
    let sp_active = cpu.read_sp();
    let st = &mut *cpu.jit_state;
    st.sp_el0 = cpu.sp_el0;
    st.sp_el1 = cpu.sp_el1;
    st.sp_active = sp_active;
    st.pc = cpu.pc;
    st.pstate = cpu.pstate;
    st.exit_reason = JIT_EXIT_EXCEPTION;
    st.exit_arg = fault_va;
    sync_tlb_meta_to_jit_state(cpu, bus);
}

#[inline]
fn resolve_vreg_index(cpu_ptr: u32, vreg_or_ptr: u32) -> Option<usize> {
    if vreg_or_ptr < 32 {
        return Some(vreg_or_ptr as usize);
    }
    let v_base = cpu_ptr.checked_add(288)?;
    let v_end = cpu_ptr.checked_add(800)?;
    if vreg_or_ptr >= v_base && vreg_or_ptr < v_end {
        let off = vreg_or_ptr - v_base;
        if (off & 15) == 0 {
            return Some((off >> 4) as usize);
        }
    }
    None
}

// ============================================================================
// Exported slow helpers imported by compiled Wasm JIT modules as `env.*`
// ============================================================================

/// Slow-path guest memory load (TLB miss, page-cross, MMIO, or fault) called from JIT.
/// `size` is 1, 2, 4, or 8 bytes; returns zero-extended value (or 0 with `exit_reason` set on fault).
#[no_mangle]
pub extern "C" fn jit_slow_load(_cpu_ptr: u32, va: u64, size: u32) -> u64 {
    with_active_jit_host(0, |cpu, bus| {
        cpu.pc = cpu.jit_state.pc;
        cpu.pstate = cpu.jit_state.pstate;
        cpu.excl.valid = cpu.jit_state.excl_valid != 0;

        let res = match size {
            1 => mmu::load_u8(cpu, bus, va).map(u64::from),
            2 => mmu::load_u16(cpu, bus, va).map(u64::from),
            4 => mmu::load_u32(cpu, bus, va).map(u64::from),
            8 => mmu::load_u64(cpu, bus, va),
            _ => None,
        };

        match res {
            Some(val) => {
                cpu.jit_state.exit_reason = JIT_EXIT_NONE;
                sync_tlb_meta_to_jit_state(cpu, bus);
                val
            }
            None => {
                sync_exception_to_jit_state(cpu, bus, va);
                0
            }
        }
    })
}

/// Slow-path guest memory store (TLB miss, page-cross, MMIO, SMC, or fault) called from JIT.
/// Returns `0` on success, `JIT_EXIT_SMC` if a JIT code page was modified, or `JIT_EXIT_EXCEPTION` on fault.
#[no_mangle]
pub extern "C" fn jit_slow_store(_cpu_ptr: u32, va: u64, val: u64, size: u32) -> u32 {
    with_active_jit_host(JIT_EXIT_EXCEPTION, |cpu, bus| {
        cpu.pc = cpu.jit_state.pc;
        cpu.pstate = cpu.jit_state.pstate;
        cpu.excl.valid = cpu.jit_state.excl_valid != 0;
        let prev_epoch = cpu.jit_epoch;

        let ok = match size {
            1 => mmu::store_u8(cpu, bus, va, val as u8),
            2 => mmu::store_u16(cpu, bus, va, val as u16),
            4 => mmu::store_u32(cpu, bus, va, val as u32),
            8 => mmu::store_u64(cpu, bus, va, val),
            _ => false,
        };

        if !ok {
            sync_exception_to_jit_state(cpu, bus, va);
            return JIT_EXIT_EXCEPTION;
        }
        sync_tlb_meta_to_jit_state(cpu, bus);
        if cpu.jit_epoch != prev_epoch {
            cpu.jit_state.exit_reason = JIT_EXIT_SMC;
            cpu.jit_state.exit_arg = va;
            JIT_EXIT_SMC
        } else {
            cpu.jit_state.exit_reason = JIT_EXIT_NONE;
            JIT_EXIT_NONE
        }
    })
}

/// Slow-path 128-bit vector load into `JitCpuState.v[dst_vreg]` (supports register index `0..31`
/// or a linear-memory pointer to `&JitCpuState.v[idx]`).
#[no_mangle]
pub extern "C" fn jit_slow_load_v128(cpu_ptr: u32, va: u64, dst_vreg: u32) -> u32 {
    with_active_jit_host(JIT_EXIT_EXCEPTION, |cpu, bus| {
        let Some(idx) = resolve_vreg_index(cpu_ptr, dst_vreg) else {
            cpu.jit_state.exit_reason = JIT_EXIT_EXCEPTION;
            return JIT_EXIT_EXCEPTION;
        };
        cpu.pc = cpu.jit_state.pc;
        cpu.pstate = cpu.jit_state.pstate;
        cpu.excl.valid = cpu.jit_state.excl_valid != 0;

        match mmu::load_u128(cpu, bus, va) {
            Some(val) => {
                cpu.v[idx] = val;
                cpu.jit_state.v[idx] = val;
                cpu.jit_state.exit_reason = JIT_EXIT_NONE;
                sync_tlb_meta_to_jit_state(cpu, bus);
                JIT_EXIT_NONE
            }
            None => {
                sync_exception_to_jit_state(cpu, bus, va);
                JIT_EXIT_EXCEPTION
            }
        }
    })
}

/// Slow-path 128-bit vector store from `JitCpuState.v[src_vreg]` (supports register index `0..31`
/// or a linear-memory pointer to `&JitCpuState.v[idx]`).
#[no_mangle]
pub extern "C" fn jit_slow_store_v128(cpu_ptr: u32, va: u64, src_vreg: u32) -> u32 {
    with_active_jit_host(JIT_EXIT_EXCEPTION, |cpu, bus| {
        let Some(idx) = resolve_vreg_index(cpu_ptr, src_vreg) else {
            cpu.jit_state.exit_reason = JIT_EXIT_EXCEPTION;
            return JIT_EXIT_EXCEPTION;
        };
        cpu.pc = cpu.jit_state.pc;
        cpu.pstate = cpu.jit_state.pstate;
        cpu.excl.valid = cpu.jit_state.excl_valid != 0;
        let val = cpu.jit_state.v[idx];
        let prev_epoch = cpu.jit_epoch;

        if !mmu::store_u128(cpu, bus, va, val) {
            sync_exception_to_jit_state(cpu, bus, va);
            return JIT_EXIT_EXCEPTION;
        }
        sync_tlb_meta_to_jit_state(cpu, bus);
        if cpu.jit_epoch != prev_epoch {
            cpu.jit_state.exit_reason = JIT_EXIT_SMC;
            cpu.jit_state.exit_arg = va;
            JIT_EXIT_SMC
        } else {
            cpu.jit_state.exit_reason = JIT_EXIT_NONE;
            JIT_EXIT_NONE
        }
    })
}

/// Execute exactly one ARM64 instruction at `JitCpuState.pc` via the exact interpreter.
/// Used for rare system/barrier/privileged instructions without exiting the JIT page loop unless needed.
#[no_mangle]
pub extern "C" fn jit_interp_one(_cpu_ptr: u32) -> u32 {
    with_active_jit_host(JIT_EXIT_FALLBACK, |cpu, bus| {
        cpu.sync_from_jit_state();
        let prev_el = cpu.current_el();
        let prev_mmu = cpu.mmu_enabled();
        let prev_epoch = cpu.jit_epoch;
        let budget_left = cpu.jit_state.insn_budget.saturating_sub(1);

        let pc = cpu.pc;
        if let Some(insn) = mmu::fetch_insn_slow(cpu, bus, pc) {
            cpu.insn_count += 1;
            cpu.interp_insns_executed += 1;
            exec::execute_insn(cpu, bus, insn);
        } else {
            cpu.insn_count += 1;
            cpu.interp_insns_executed += 1;
        }

        cpu.sync_to_jit_state(bus, budget_left);
        let reason = if cpu.wfi_waiting {
            JIT_EXIT_WFI
        } else if cpu.halt_reason.is_some() || bus.should_yield_batch() {
            JIT_EXIT_BUDGET
        } else if cpu.jit_epoch != prev_epoch {
            JIT_EXIT_SMC
        } else if cpu.current_el() != prev_el || cpu.mmu_enabled() != prev_mmu {
            JIT_EXIT_EXCEPTION
        } else {
            JIT_EXIT_NONE
        };
        cpu.jit_state.exit_reason = reason;
        reason
    })
}

/// Fast 64-byte `DC ZVA` zeroing helper callable directly from compiled JIT code.
#[no_mangle]
pub extern "C" fn jit_dc_zva(_cpu_ptr: u32, va: u64) -> u32 {
    with_active_jit_host(JIT_EXIT_EXCEPTION, |cpu, bus| {
        cpu.pc = cpu.jit_state.pc;
        cpu.pstate = cpu.jit_state.pstate;
        cpu.excl.valid = cpu.jit_state.excl_valid != 0;
        let prev_epoch = cpu.jit_epoch;

        if !mmu::zero_line_64(cpu, bus, va) {
            sync_exception_to_jit_state(cpu, bus, va & !63);
            return JIT_EXIT_EXCEPTION;
        }
        sync_tlb_meta_to_jit_state(cpu, bus);
        if cpu.jit_epoch != prev_epoch {
            cpu.jit_state.exit_reason = JIT_EXIT_SMC;
            cpu.jit_state.exit_arg = va & !63;
            JIT_EXIT_SMC
        } else {
            cpu.jit_state.exit_reason = JIT_EXIT_NONE;
            JIT_EXIT_NONE
        }
    })
}

// ============================================================================
// Exported JIT pool management & telemetry FFI hooks for `vm-worker.js`
// ============================================================================

/// Initialize JIT hot-page profiling and record the pre-grown `__indirect_function_table` range.
#[no_mangle]
pub extern "C" fn vm_jit_init(table_base: u32, table_capacity: u32, hot_threshold: u32) -> i32 {
    // Keep `(i32, i32) -> i32` function type live in `__indirect_function_table` under LTO.
    let _ = core::hint::black_box(jit_table_type_sentinel as JitEntryFn);
    try_with_state(-1, |st| {
        st.last_error.clear();
        let Some(ref mut active) = st.machine else {
            return st.set_error("VM not initialized".to_string());
        };
        if table_base == 0 || table_capacity == 0 || table_base.checked_add(table_capacity).is_none()
        {
            return st.set_error("invalid JIT table range".to_string());
        }
        st.jit_table_base = table_base;
        st.jit_table_capacity = table_capacity;
        if let ActiveMachine::Single(ref mut machine) = active {
            let ram_len = machine.bus.ram.len();
            machine.cpu.init_jit_for_ram(ram_len, hot_threshold);
            machine.cpu.sync_to_jit_state(&machine.bus, 0);
        }
        0
    })
}

/// Linear-memory pointer to the VM's 16-byte-aligned 896-byte `JitCpuState`.
#[no_mangle]
pub extern "C" fn vm_jit_get_cpu_state_ptr() -> u32 {
    try_with_state(0, |st| {
        let Some(ActiveMachine::Single(ref mut machine)) = st.machine else {
            return 0;
        };
        machine.cpu.sync_to_jit_state(&machine.bus, 0);
        (&*machine.cpu.jit_state as *const JitCpuState) as usize as u32
    })
}

/// Dequeue the next hot 4 KiB page ready for async JIT compilation.
/// Returns `1` if a request was written, `0` if none pending, `-1` on invalid pointers / no VM.
///
/// # Safety
/// All four output pointers must be non-null and writable for their respective element sizes.
#[no_mangle]
pub unsafe extern "C" fn vm_jit_poll_compile_request(
    out_pa_ptr: *mut u64,
    out_va_ptr: *mut u64,
    out_ram_ptr: *mut u32,
    out_len_ptr: *mut u32,
) -> i32 {
    if out_pa_ptr.is_null()
        || out_va_ptr.is_null()
        || out_ram_ptr.is_null()
        || out_len_ptr.is_null()
    {
        return -1;
    }
    try_with_state(-1, |st| {
        let Some(ActiveMachine::Single(ref mut machine)) = st.machine else {
            return 0;
        };
        let ram_base = machine.bus.ram_base();
        let ram_len = machine.bus.ram.len();
        let ram_host_ptr = machine.bus.ram().as_ptr() as usize;
        while let Some((pa_4k, va_4k)) = machine.cpu.jit_compile_queue.pop_front() {
            let Some(off_u64) = pa_4k.checked_sub(ram_base) else {
                continue;
            };
            let Ok(off) = usize::try_from(off_u64) else {
                continue;
            };
            if off.checked_add(JIT_CODE_PAGE_SIZE).is_none_or(|e| e > ram_len) {
                continue;
            }
            let p4k = off >> JIT_CODE_PAGE_SHIFT;
            // Skip if already compiled in the meantime.
            if p4k < machine.cpu.jit_page_slots.len() && machine.cpu.jit_page_slots[p4k] != 0 {
                continue;
            }
            let host_ptr = ram_host_ptr.wrapping_add(off) as u32;
            unsafe {
                out_pa_ptr.write_unaligned(pa_4k);
                out_va_ptr.write_unaligned(va_4k);
                out_ram_ptr.write_unaligned(host_ptr);
                out_len_ptr.write_unaligned(JIT_CODE_PAGE_SIZE as u32);
            }
            return 1;
        }
        0
    })
}

/// Register a newly instantiated Wasm JIT module slot in `__indirect_function_table`
/// for physical 4 KiB page `pa` (with virtual address hint `va`).
#[no_mangle]
pub extern "C" fn vm_jit_register_compiled_page(pa: u64, va: u64, table_slot: u32) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        if !validate_table_slot(st, table_slot) {
            return st.set_error(format!("JIT table slot {table_slot} out of bounds"));
        }
        let Some(ActiveMachine::Single(ref mut machine)) = st.machine else {
            return st.set_error("VM not initialized".to_string());
        };
        if machine.cpu.jit_page_slots.is_empty() {
            let ram_len = machine.bus.ram.len();
            machine.cpu.init_jit_for_ram(ram_len, 0);
        }
        let ram_base = machine.bus.ram_base();
        match machine.cpu.register_jit_page(pa, va, table_slot, ram_base) {
            Ok(()) => 0,
            Err(e) => st.set_error(e.to_string()),
        }
    })
}

/// Drain up to `max_count` SMC / `IC IVAU` invalidated 4 KiB PAs (`u64::MAX` = flush all)
/// into `out_pa_ptr` so JS can clear and recycle `__indirect_function_table` slots.
///
/// # Safety
/// `out_pa_ptr` must be valid for `max_count` writable `u64` elements when `max_count > 0`.
#[no_mangle]
pub unsafe extern "C" fn vm_jit_poll_invalidations(out_pa_ptr: *mut u64, max_count: u32) -> i32 {
    if max_count == 0 {
        return 0;
    }
    if out_pa_ptr.is_null() {
        return -1;
    }
    let Some(byte_len) = (max_count as usize).checked_mul(8) else {
        return -1;
    };
    if (out_pa_ptr as usize).checked_add(byte_len).is_none() {
        return -1;
    }
    try_with_state(-1, |st| {
        let Some(ActiveMachine::Single(ref mut machine)) = st.machine else {
            return 0;
        };
        let mut count = 0usize;
        let limit = max_count as usize;
        while count < limit {
            let Some(pa) = machine.cpu.jit_invalidations.pop_front() else {
                break;
            };
            unsafe { out_pa_ptr.add(count).write_unaligned(pa) };
            count += 1;
        }
        count as i32
    })
}

/// Write 8 `u64` JIT & runtime telemetry counters into `out_ptr`:
/// `[jit_blocks, jit_insns, interp_insns, tlb_misses, wfi_idle_count, jit_invalidations, jit_epoch, jit_queue_len]`.
///
/// # Safety
/// `out_ptr` must be valid for 8 writable `u64` elements (64 bytes).
#[no_mangle]
pub unsafe extern "C" fn vm_jit_stats(out_ptr: *mut u64) {
    if out_ptr.is_null() || (out_ptr as usize).checked_add(64).is_none() {
        return;
    }
    let vals = try_with_state([0u64; 8], |st| match st.machine {
        Some(ActiveMachine::Single(ref m)) => [
            m.cpu.jit_blocks_compiled,
            m.cpu.jit_insns_executed,
            m.cpu.interp_insns_executed,
            m.cpu.tlb_misses,
            m.cpu.wfi_idle_count,
            m.cpu.jit_invalidations_total,
            m.cpu.jit_epoch as u64,
            m.cpu.jit_compile_queue.len() as u64,
        ],
        _ => [0; 8],
    });
    for (i, v) in vals.into_iter().enumerate() {
        unsafe { out_ptr.add(i).write_unaligned(v) };
    }
}

/// Directly invoke `table_slot` via Rust `call_indirect` passing `(state_ptr, pc_off)` with
/// `ACTIVE_JIT_HOST` installed (used to verify zero-JS-crossing Wasm table dispatch + `env.memory`
/// + `env.jit_slow_load` on a scratch `JitCpuState` without mutating the live guest registers).
#[no_mangle]
pub extern "C" fn vm_jit_probe_slot(table_slot: u32, state_ptr: u32, pc_off: u32) -> u32 {
    let valid_and_machine = try_with_state(None, |st| {
        if !validate_table_slot(st, table_slot) {
            return None;
        }
        st.machine.take()
    });
    let Some(mut active) = valid_and_machine else {
        return u32::MAX;
    };
    let res = match active {
        ActiveMachine::Single(ref mut machine) => {
            let cpu_ptr = &mut machine.cpu as *mut Cpu;
            let bus_ptr = &mut machine.bus as *mut MachineBus;
            let _guard = ActiveJitGuard::enter(cpu_ptr, bus_ptr);
            dispatch_raw_slot(table_slot, state_ptr, pc_off)
        }
        ActiveMachine::Smp(_) => u32::MAX,
    };
    try_with_state((), |st| {
        st.machine = Some(active);
    });
    res
}

fn validate_table_slot(st: &RuntimeState, slot: u32) -> bool {
    if slot == 0 {
        return false;
    }
    if st.jit_table_capacity == 0 {
        return true;
    }
    let end = st.jit_table_base.saturating_add(st.jit_table_capacity);
    slot >= st.jit_table_base && slot < end
}
