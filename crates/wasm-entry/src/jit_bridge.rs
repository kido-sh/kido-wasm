use std::cell::Cell;
use std::slice;
use std::sync::atomic::Ordering;

use kido_arm64_core::cpu::{PSTATE_F, PSTATE_I};
use kido_arm64_core::{
    exec, mmu, Cpu, JitCpuState, JitEntryFn, SystemBus, JIT_CODE_PAGE_SHIFT, JIT_CODE_PAGE_SIZE,
    JIT_EXIT_FAULT, JIT_EXIT_INTERP_ONE, JIT_EXIT_SMC, JIT_EXIT_WFI, JIT_EXIT_YIELD, JIT_HELPER_OK,
};
use kido_devices::{MachineBus, SmpVcpuBus};
use kido_kirito::{compile_page, compile_region, ChainMode, CompileOptions};

use crate::smp::{get_smp_machine_for_gen, ActiveMachine};
use crate::{try_with_state, RuntimeState};

#[cfg(not(target_arch = "wasm32"))]
use std::cell::RefCell;
#[cfg(not(target_arch = "wasm32"))]
use std::collections::BTreeMap;

/// Per-entry Kirito Wasm output cap (256 KiB), 1c multi-page region cap (32 KiB / 40 blocks / 4 pages),
/// and SMP 16 KiB single-guest-page region cap (64 KiB / 80 blocks).
const KIRITO_MAX_WASM_BYTES: usize = 256 * 1024;
const KIRITO_REGION_MAX_WASM_BYTES: usize = 32 * 1024;
const KIRITO_REGION_MAX_BLOCKS: usize = 40;
const KIRITO_SMP_REGION_MAX_WASM_BYTES: usize = 64 * 1024;
const KIRITO_SMP_REGION_MAX_BLOCKS: usize = 80;
const KIRITO_REGION_MAX_PAGES: usize = 4;
const KIRITO_REGION_MAX_SPAN: i64 = 256 * 1024;
const KIRITO_MAX_BLOCKS: usize = 80;
const MAX_EXTRA_ENTRIES: usize = 64;
const CPACR_FPEN_SHIFT: u32 = 20;
const JIT_PAGE_MASK: u64 = (JIT_CODE_PAGE_SIZE as u64) - 1;
const JIT_INSN_MASK: u32 = ((JIT_CODE_PAGE_SIZE as u32) - 1) & !3;
const JIT_RETRY_BLOCKS: usize = 24;

/// Bitmask flags for `vm_kirito_set_features` / `vm_kirito_get_features`.
pub(crate) const KIRITO_FEAT_BRANCH_HINTS: u32 = 1 << 0;
pub(crate) const KIRITO_FEAT_RELAXED_SIMD: u32 = 1 << 1;
pub(crate) const KIRITO_FEAT_WIDE_ARITHMETIC: u32 = 1 << 2;
pub(crate) const KIRITO_FEAT_TLB_REFILL: u32 = 1 << 3;
const KIRITO_FEAT_KNOWN_MASK: u32 = KIRITO_FEAT_BRANCH_HINTS
    | KIRITO_FEAT_RELAXED_SIMD
    | KIRITO_FEAT_WIDE_ARITHMETIC
    | KIRITO_FEAT_TLB_REFILL;

#[derive(Clone, Copy)]
enum ActiveJitBus {
    Single(*mut MachineBus),
    Smp(*mut SmpVcpuBus),
}

#[derive(Clone, Copy)]
struct ActiveJitHost {
    cpu: *mut Cpu,
    bus: ActiveJitBus,
}

thread_local! {
    /// Active `(cpu, bus)` raw pointers while a Kirito JIT block is executing via `call_indirect`.
    /// Each Web Worker has its own thread-local slot, avoiding `RefCell`/mutex re-entrancy conflicts
    /// when compiled Wasm calls back into `env.jit_*` on either 1-vCPU or 16-vCPU SMP!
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
    fn enter_single(cpu: *mut Cpu, bus: *mut MachineBus) -> Self {
        let prev = ACTIVE_JIT_HOST.with(|c| {
            c.replace(Some(ActiveJitHost {
                cpu,
                bus: ActiveJitBus::Single(bus),
            }))
        });
        Self { prev }
    }

    fn enter_smp(cpu: *mut Cpu, bus: *mut SmpVcpuBus) -> Self {
        let prev = ACTIVE_JIT_HOST.with(|c| {
            c.replace(Some(ActiveJitHost {
                cpu,
                bus: ActiveJitBus::Smp(bus),
            }))
        });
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
    JIT_EXIT_INTERP_ONE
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

/// Invoke compiled Kirito JIT page slot through Wasm `__indirect_function_table` (1-vCPU).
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
        let _guard = ActiveJitGuard::enter_single(cpu_ptr, bus_ptr);
        dispatch_raw_slot(slot, state_ptr, pc_off)
    };
    cpu.sync_from_jit_state();
    exit
}

/// Invoke compiled Kirito JIT page slot through this Worker's local `__indirect_function_table` (SMP).
pub(crate) fn invoke_jit_slot_smp(
    cpu: &mut Cpu,
    bus: &mut SmpVcpuBus,
    slot: u32,
    pc_off: u32,
) -> u32 {
    let state_ptr = (&mut *cpu.jit_state as *mut JitCpuState) as usize as u32;
    let cpu_ptr = cpu as *mut Cpu;
    let bus_ptr = bus as *mut SmpVcpuBus;
    let exit = {
        let _guard = ActiveJitGuard::enter_smp(cpu_ptr, bus_ptr);
        dispatch_raw_slot(slot, state_ptr, pc_off)
    };
    cpu.sync_from_jit_state();
    exit
}

#[inline(always)]
fn dispatch_raw_slot(slot: u32, state_ptr: u32, pc_off: u32) -> u32 {
    if slot == 0 {
        return JIT_EXIT_INTERP_ONE;
    }
    #[cfg(target_arch = "wasm32")]
    {
        // SAFETY: `slot` was validated against `[jit_table_base, jit_table_base + jit_table_cap)`
        // and populated in THIS Worker's `__indirect_function_table` with a compiled Kirito
        // `(param i32 i32) (result i32)` entrypoint BEFORE registering it into this vCPU's table.
        let func: JitEntryFn = unsafe { core::mem::transmute::<usize, JitEntryFn>(slot as usize) };
        func(state_ptr, pc_off)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let maybe_fn = NATIVE_JIT_TABLE.with(|tbl| tbl.borrow().get(&slot).copied());
        match maybe_fn {
            Some(func) => func(state_ptr, pc_off),
            None => JIT_EXIT_INTERP_ONE,
        }
    }
}

fn sync_tlb_meta_to_jit_state<B: SystemBus>(cpu: &mut Cpu, bus: &B) {
    let el = cpu.current_el();
    let pan_active = el == 1 && (cpu.pstate & kido_arm64_core::cpu::PSTATE_PAN) != 0;
    let tlb_gen_shifted = if cpu.mmu_enabled() {
        cpu.tlb_gen << 8
    } else {
        0
    };
    let ram_base_ptr = bus.ram_raw_ptr() as usize as u32;
    let ram_base = bus.ram_base();
    let ram_len = bus.ram_len() as u64;
    let excl_host_granule = if !bus.is_smp()
        && cpu.excl.valid
        && cpu.excl.pa_granule >= ram_base
        && (cpu.excl.pa_granule - ram_base) < ram_len
    {
        ram_base_ptr.wrapping_add((cpu.excl.pa_granule - ram_base) as u32)
    } else {
        u32::MAX
    };
    let st = &mut *cpu.jit_state;
    st.tlb_gen_shifted = tlb_gen_shifted;
    st.tlb_ptr = cpu.fast_tlb.as_ptr() as usize as u32;
    st.tlb_page_shift = cpu.tlb_page_shift;
    st.ram_base_ptr = ram_base_ptr;
    st.el_perm_read = mmu::fast_tlb_req_perm(el, mmu::AccessType::Read, pan_active);
    st.el_perm_write = mmu::fast_tlb_req_perm(el, mmu::AccessType::Write, pan_active);
    st.jit_chain_ptr = cpu.jit_chain.as_ptr() as usize as u32;
    st.jit_epoch = cpu.jit_epoch;
    st.excl_valid = u32::from(cpu.excl.valid);
    st.excl_host_granule = excl_host_granule;
}

fn sync_exception_to_jit_state<B: SystemBus>(cpu: &mut Cpu, bus: &B, fault_va: u64) {
    let sp_active = cpu.read_sp();
    let st = &mut *cpu.jit_state;
    st.sp_el0 = cpu.sp_el0;
    st.sp_el1 = cpu.sp_el1;
    st.sp_active = sp_active;
    st.pc = cpu.pc;
    st.pstate = cpu.pstate;
    st.exit_reason = JIT_EXIT_FAULT;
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

fn slow_load_impl<B: SystemBus>(cpu: &mut Cpu, bus: &mut B, va: u64, size_flags: u32) -> u64 {
    cpu.pc = cpu.jit_state.pc;
    cpu.pstate = cpu.jit_state.pstate;
    cpu.write_sp(cpu.jit_state.sp_active);
    cpu.excl.valid = cpu.jit_state.excl_valid != 0;

    let size = size_flags & 0x0F;
    let res = match size {
        1 => mmu::load_u8(cpu, bus, va).map(u64::from),
        2 => mmu::load_u16(cpu, bus, va).map(u64::from),
        4 => mmu::load_u32(cpu, bus, va).map(u64::from),
        8 => mmu::load_u64(cpu, bus, va),
        _ => None,
    };

    match res {
        Some(val) => {
            cpu.jit_state.exit_reason = JIT_HELPER_OK;
            sync_tlb_meta_to_jit_state(cpu, bus);
            val
        }
        None => {
            sync_exception_to_jit_state(cpu, bus, va);
            0
        }
    }
}

fn slow_store_impl<B: SystemBus>(
    cpu: &mut Cpu,
    bus: &mut B,
    va: u64,
    val: u64,
    size_flags: u32,
) -> u32 {
    cpu.pc = cpu.jit_state.pc;
    cpu.pstate = cpu.jit_state.pstate;
    cpu.write_sp(cpu.jit_state.sp_active);
    cpu.excl.valid = cpu.jit_state.excl_valid != 0;
    let prev_epoch = cpu.jit_epoch;

    let size = size_flags & 0x0F;
    let ok = match size {
        1 => mmu::store_u8(cpu, bus, va, val as u8),
        2 => mmu::store_u16(cpu, bus, va, val as u16),
        4 => mmu::store_u32(cpu, bus, va, val as u32),
        8 => mmu::store_u64(cpu, bus, va, val),
        _ => false,
    };

    if !ok {
        sync_exception_to_jit_state(cpu, bus, va);
        return JIT_EXIT_FAULT;
    }
    sync_tlb_meta_to_jit_state(cpu, bus);
    if cpu.jit_epoch != prev_epoch {
        cpu.jit_state.exit_reason = JIT_EXIT_SMC;
        cpu.jit_state.exit_arg = va;
        JIT_EXIT_SMC
    } else {
        cpu.jit_state.exit_reason = JIT_HELPER_OK;
        JIT_HELPER_OK
    }
}

fn slow_load_v128_impl<B: SystemBus>(
    cpu: &mut Cpu,
    bus: &mut B,
    cpu_ptr: u32,
    va: u64,
    dst_vreg: u32,
) -> u32 {
    let Some(idx) = resolve_vreg_index(cpu_ptr, dst_vreg) else {
        cpu.jit_state.exit_reason = JIT_EXIT_FAULT;
        return JIT_EXIT_FAULT;
    };
    cpu.pc = cpu.jit_state.pc;
    cpu.pstate = cpu.jit_state.pstate;
    cpu.write_sp(cpu.jit_state.sp_active);
    cpu.excl.valid = cpu.jit_state.excl_valid != 0;

    match mmu::load_u128(cpu, bus, va) {
        Some(val) => {
            cpu.v[idx] = val;
            cpu.jit_state.v[idx] = val;
            cpu.jit_state.exit_reason = JIT_HELPER_OK;
            sync_tlb_meta_to_jit_state(cpu, bus);
            JIT_HELPER_OK
        }
        None => {
            sync_exception_to_jit_state(cpu, bus, va);
            JIT_EXIT_FAULT
        }
    }
}

fn slow_store_v128_impl<B: SystemBus>(
    cpu: &mut Cpu,
    bus: &mut B,
    cpu_ptr: u32,
    va: u64,
    src_vreg: u32,
) -> u32 {
    let Some(idx) = resolve_vreg_index(cpu_ptr, src_vreg) else {
        cpu.jit_state.exit_reason = JIT_EXIT_FAULT;
        return JIT_EXIT_FAULT;
    };
    cpu.pc = cpu.jit_state.pc;
    cpu.pstate = cpu.jit_state.pstate;
    cpu.write_sp(cpu.jit_state.sp_active);
    cpu.excl.valid = cpu.jit_state.excl_valid != 0;
    let val = cpu.jit_state.v[idx];
    let prev_epoch = cpu.jit_epoch;

    if !mmu::store_u128(cpu, bus, va, val) {
        sync_exception_to_jit_state(cpu, bus, va);
        return JIT_EXIT_FAULT;
    }
    sync_tlb_meta_to_jit_state(cpu, bus);
    if cpu.jit_epoch != prev_epoch {
        cpu.jit_state.exit_reason = JIT_EXIT_SMC;
        cpu.jit_state.exit_arg = va;
        JIT_EXIT_SMC
    } else {
        cpu.jit_state.exit_reason = JIT_HELPER_OK;
        JIT_HELPER_OK
    }
}

fn interp_one_impl<B: SystemBus>(cpu: &mut Cpu, bus: &mut B, pc: u64) -> u32 {
    cpu.jit_state.pc = pc;
    cpu.sync_from_jit_state();
    let prev_el = cpu.current_el();
    let prev_mmu = cpu.mmu_enabled();
    let prev_epoch = cpu.jit_epoch;
    let prev_budget = cpu.jit_state.insn_budget;
    let prev_pstate = cpu.pstate;
    let mut fetched_insn = 0u32;

    if let Some(insn) = mmu::fetch_insn_slow(cpu, bus, pc) {
        fetched_insn = insn;
        cpu.insn_count += 1;
        exec::execute_insn(cpu, bus, insn);
    } else {
        cpu.insn_count += 1;
    }

    // Preserve `prev_budget` verbatim: Kirito decrements `l_budget` by 1 upon return `0`.
    cpu.sync_to_jit_state(bus, prev_budget);
    // Immediately yield back to `step_batch_inner` whenever a system/exception/MMIO instruction
    // (such as `MSR DAIFClr`, `MSR DAIF`, `MSR ICC_PMR_EL1`, or timer/GIC writes) can make a
    // pending IRQ/FIQ newly deliverable. Pure ALU/FP/SIMD instructions cannot unmask DAIF or
    // modify GIC/timer state, so skip the GIC lock/poll on those fallback paths.
    let maybe_irq_changed = fetched_insn == 0
        || cpu.pstate != prev_pstate
        || (fetched_insn & 0x1C00_0000) == 0x1400_0000
        || (fetched_insn & 0x0A00_0000) == 0x0800_0000;
    let irq_ready = maybe_irq_changed
        && (((cpu.pstate & PSTATE_F) == 0 && bus.has_pending_fiq())
            || ((cpu.pstate & PSTATE_I) == 0 && bus.has_pending_irq()));
    let reason = if cpu.wfi_waiting {
        JIT_EXIT_WFI
    } else if irq_ready
        || cpu.halt_reason.is_some()
        || bus.should_yield_batch()
        || bus.needs_immediate_safepoint()
    {
        JIT_EXIT_YIELD
    } else if cpu.jit_epoch != prev_epoch {
        JIT_EXIT_SMC
    } else if cpu.current_el() != prev_el || cpu.mmu_enabled() != prev_mmu {
        JIT_EXIT_FAULT
    } else {
        JIT_HELPER_OK
    };
    cpu.jit_state.exit_reason = reason;
    reason
}

fn dc_zva_impl<B: SystemBus>(cpu: &mut Cpu, bus: &mut B, va: u64) -> u32 {
    cpu.pc = cpu.jit_state.pc;
    cpu.pstate = cpu.jit_state.pstate;
    cpu.write_sp(cpu.jit_state.sp_active);
    cpu.excl.valid = cpu.jit_state.excl_valid != 0;
    let prev_epoch = cpu.jit_epoch;

    if !mmu::zero_line_64(cpu, bus, va) {
        sync_exception_to_jit_state(cpu, bus, va & !63);
        return JIT_EXIT_FAULT;
    }
    sync_tlb_meta_to_jit_state(cpu, bus);
    if cpu.jit_epoch != prev_epoch {
        cpu.jit_state.exit_reason = JIT_EXIT_SMC;
        cpu.jit_state.exit_arg = va & !63;
        JIT_EXIT_SMC
    } else {
        cpu.jit_state.exit_reason = JIT_HELPER_OK;
        JIT_HELPER_OK
    }
}

macro_rules! dispatch_active_jit_host {
    ($default:expr, |$cpu:ident, $bus:ident| $body:expr) => {{
        let active = ACTIVE_JIT_HOST.with(|c| c.get());
        if let Some(host) = active {
            match host.bus {
                ActiveJitBus::Single(bptr) => {
                    let $cpu = unsafe { &mut *host.cpu };
                    let $bus = unsafe { &mut *bptr };
                    $body
                }
                ActiveJitBus::Smp(bptr) => {
                    let $cpu = unsafe { &mut *host.cpu };
                    let $bus = unsafe { &mut *bptr };
                    $body
                }
            }
        } else {
            try_with_state($default, |st| {
                let Some(ActiveMachine::Single(ref mut machine)) = st.machine else {
                    return $default;
                };
                let $cpu = &mut machine.cpu;
                let $bus = &mut machine.bus;
                $body
            })
        }
    }};
}

// ============================================================================
// Exported slow helpers imported by compiled Kirito Wasm JIT modules as `env.*`
// ============================================================================

/// Slow-path guest memory load (TLB miss, page-cross, MMIO, or fault) called from Kirito JIT.
/// `size_flags` low 4 bits hold unsigned width (`1 | 2 | 4 | 8`); Kirito applies sign-ext inline.
#[no_mangle]
pub extern "C" fn jit_slow_load(_cpu_ptr: u32, va: u64, size_flags: u32) -> u64 {
    dispatch_active_jit_host!(0, |cpu, bus| slow_load_impl(cpu, bus, va, size_flags))
}

/// Slow-path guest memory store (TLB miss, page-cross, MMIO, SMC, or fault) called from Kirito JIT.
/// Returns `0` on success, `JIT_EXIT_SMC` (4) if JIT code page was modified, or `JIT_EXIT_FAULT` (3).
#[no_mangle]
pub extern "C" fn jit_slow_store(_cpu_ptr: u32, va: u64, val: u64, size_flags: u32) -> u32 {
    dispatch_active_jit_host!(JIT_EXIT_FAULT, |cpu, bus| {
        slow_store_impl(cpu, bus, va, val, size_flags)
    })
}

/// Slow-path 128-bit vector load into `JitCpuState.v[dst_vreg]`.
#[no_mangle]
pub extern "C" fn jit_slow_load_v128(cpu_ptr: u32, va: u64, dst_vreg: u32) -> u32 {
    dispatch_active_jit_host!(JIT_EXIT_FAULT, |cpu, bus| {
        slow_load_v128_impl(cpu, bus, cpu_ptr, va, dst_vreg)
    })
}

/// Slow-path 128-bit vector store from `JitCpuState.v[src_vreg]`.
#[no_mangle]
pub extern "C" fn jit_slow_store_v128(cpu_ptr: u32, va: u64, src_vreg: u32) -> u32 {
    dispatch_active_jit_host!(JIT_EXIT_FAULT, |cpu, bus| {
        slow_store_v128_impl(cpu, bus, cpu_ptr, va, src_vreg)
    })
}

/// Execute exactly one ARM64 instruction at `pc` via the exact interpreter.
/// Signature `(cpu_ptr: i32, pc: i64) -> i32` matches `kido-kirito` `env.jit_interp_one`.
#[no_mangle]
pub extern "C" fn jit_interp_one(_cpu_ptr: u32, pc: u64) -> u32 {
    dispatch_active_jit_host!(JIT_EXIT_FAULT, |cpu, bus| interp_one_impl(cpu, bus, pc))
}

/// Fast 64-byte `DC ZVA` zeroing helper callable directly from compiled Kirito JIT code.
#[no_mangle]
pub extern "C" fn jit_dc_zva(_cpu_ptr: u32, va: u64) -> u32 {
    dispatch_active_jit_host!(JIT_EXIT_FAULT, |cpu, bus| dc_zva_impl(cpu, bus, va))
}

/// Pure, no-fault Fast-TLB refill helper called on cold Fast-TLB misses inside Kirito JIT.
/// Returns non-zero `host_ram_ptr` on a clean RAM mapping, or `0` to bail to `$SlowMemExit`.
#[no_mangle]
pub extern "C" fn jit_tlb_refill(_cpu_ptr: u32, va: u64, is_write: u32) -> u32 {
    dispatch_active_jit_host!(0, |cpu, bus| {
        kido_arm64_core::mmu::refill_fast_tlb_nofault(cpu, bus, va, is_write != 0)
    })
}

// ============================================================================
// Live Kirito ARM64 -> Wasm page compiler FFI exports
// ============================================================================

/// Compile a hot 4 KiB guest ARM64 code page at physical address `pa` (with virtual trigger PC `va`)
/// using `kido-kirito`, storing the emitted `.wasm` module in `vm_kirito_out_ptr()` and the
/// compiled block entry offsets in `vm_kirito_entries_ptr()` / `vm_kirito_entries_len()`.
///
/// Returns emitted `.wasm` byte length (`> 0`), `0` if skipped (empty / size cap), or `-1` on error.
///
/// # Safety
/// `extra_entries_ptr` must be valid for `extra_entries_len` readable `u32` elements when non-zero.
#[no_mangle]
pub unsafe extern "C" fn vm_kirito_compile_page(
    pa: u64,
    va: u64,
    extra_entries_ptr: *const u32,
    extra_entries_len: u32,
    smp: u32,
    shared_memory_max_pages: u32,
) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        st.kirito_wasm_out.clear();
        st.kirito_entries_out.clear();

        let extra_entries: &[u32] = if extra_entries_len == 0 || extra_entries_ptr.is_null() {
            &[]
        } else {
            let len = (extra_entries_len as usize).min(MAX_EXTRA_ENTRIES);
            unsafe { slice::from_raw_parts(extra_entries_ptr, len) }
        };

        let pa_4k = pa & !JIT_PAGE_MASK;
        let va_4k = va & !JIT_PAGE_MASK;
        let trigger_off = (va as u32) & JIT_INSN_MASK;

        let mut code_buf = [0u8; JIT_CODE_PAGE_SIZE];
        let (read_ok, fp_trapped) = match st.machine {
            Some(ActiveMachine::Single(ref m)) => {
                let ok = m.bus.ram.read_slice(pa_4k, &mut code_buf).is_ok();
                let fpen = (m.cpu.sys.cpacr_el1 >> CPACR_FPEN_SHIFT) & 3;
                (ok, fpen == 0 || fpen == 2)
            }
            Some(ActiveMachine::Smp(ref s)) => {
                let ok = s.ram.read_slice(pa_4k, &mut code_buf).is_ok();
                (ok, false)
            }
            None => return st.set_error("VM not initialized".to_string()),
        };
        if !read_ok {
            return 0;
        }

        // Demand-driven entry list: compile ONLY observed entry points (`trigger_off` +
        // `extra_entries`) plus all blocks & BL/BLR return sites reachable from them.
        let mut entry_offsets: Vec<u32> = Vec::with_capacity(extra_entries.len() + 1);
        entry_offsets.push(trigger_off);
        for &off in extra_entries {
            let aligned = off & JIT_INSN_MASK;
            if aligned < (JIT_CODE_PAGE_SIZE as u32) && !entry_offsets.contains(&aligned) {
                entry_offsets.push(aligned);
            }
        }

        let is_smp = smp != 0;
        let feats = st.kirito_features;
        let mut opts = CompileOptions {
            base_va: va_4k,
            page_size: JIT_CODE_PAGE_SIZE as u32,
            entry_offsets,
            enable_simd: true,
            enable_tail_call_chaining: true,
            chain_mode: ChainMode::ExactPc,
            max_blocks: if is_smp {
                KIRITO_SMP_REGION_MAX_BLOCKS
            } else {
                KIRITO_REGION_MAX_BLOCKS
            },
            max_insns_per_block: 128,
            fp_trapped,
            enable_base_cache: true,
            enable_structured_loops: true,
            side_exit_slow_mem: true,
            enable_tlb_refill: (feats & KIRITO_FEAT_TLB_REFILL) != 0,
            enable_branch_hints: (feats & KIRITO_FEAT_BRANCH_HINTS) != 0,
            enable_relaxed_simd: (feats & KIRITO_FEAT_RELAXED_SIMD) != 0,
            enable_wide_arithmetic: (feats & KIRITO_FEAT_WIDE_ARITHMETIC) != 0,
            smp: is_smp,
            shared_memory_max_pages: if shared_memory_max_pages > 0 {
                Some(shared_memory_max_pages)
            } else {
                None
            },
            max_wasm_bytes: if is_smp {
                KIRITO_SMP_REGION_MAX_WASM_BYTES
            } else {
                KIRITO_REGION_MAX_WASM_BYTES
            },
        };

        // In single-core mode, allow multi-page region discovery across up to 8 mapped executable
        // 4 KiB pages within +/- 256 KiB of `va_4k` so hot direct `BL`/`RET` call trees execute
        // intra-module with zero register flush/reload and zero `return_call_indirect`.
        let mut dep_pages: Vec<(i32, u64, u64)> = Vec::new();
        // In SMP mode, when the guest uses 16 KiB pages (`TG0/TG1 = 16K`), compile an aligned
        // 16 KiB region covering all 4 contiguous 4 KiB subpages inside the same guest page.
        // Because all 4 subpages share one 16 KiB guest page translation, the resulting Wasm
        // unit stays 100% position-independent across ASIDs and workers with zero cross-page
        // translation dependencies, eliminating `lookup_bid` and `return_call_indirect` within
        // every 16 KiB Mach-O / JIT page.
        let mut smp_page_hash: Option<u64> = None;
        let compiled = if smp == 0 {
            if let Some(ActiveMachine::Single(ref mut m)) = st.machine {
                let ram_base = m.bus.ram_base();
                let ram_len = m.bus.ram_len() as u64;
                let mut page_cache: Vec<(u64, u64, [u8; JIT_CODE_PAGE_SIZE])> =
                    Vec::with_capacity(KIRITO_REGION_MAX_PAGES);
                page_cache.push((va_4k, pa_4k, code_buf));
                let mut failed_vas: Vec<u64> = Vec::new();

                let region_res = compile_region(&opts, |target_va| {
                    if (target_va & 3) != 0 {
                        return None;
                    }
                    let target_va_4k = target_va & !JIT_PAGE_MASK;
                    let off = (target_va & JIT_PAGE_MASK) as usize;
                    if let Some((_, _, bytes)) =
                        page_cache.iter().find(|&&(v, _, _)| v == target_va_4k)
                    {
                        return Some(u32::from_le_bytes([
                            bytes[off],
                            bytes[off + 1],
                            bytes[off + 2],
                            bytes[off + 3],
                        ]));
                    }
                    if page_cache.len() >= KIRITO_REGION_MAX_PAGES
                        || failed_vas.contains(&target_va_4k)
                    {
                        return None;
                    }
                    // Restrict to same address-space half and +/- 256 KiB Mach-O segment span.
                    if ((target_va_4k ^ va_4k) >> 55) != 0 {
                        failed_vas.push(target_va_4k);
                        return None;
                    }
                    let delta = target_va_4k.wrapping_sub(va_4k) as i64;
                    if !(-KIRITO_REGION_MAX_SPAN..=KIRITO_REGION_MAX_SPAN).contains(&delta) {
                        failed_vas.push(target_va_4k);
                        return None;
                    }
                    let Some(dep_pa) =
                        mmu::translate_va_to_pa_exec_nofault(&m.cpu, &mut m.bus, target_va_4k)
                    else {
                        failed_vas.push(target_va_4k);
                        return None;
                    };
                    let dep_pa_4k = dep_pa & !JIT_PAGE_MASK;
                    let Some(ram_off) = dep_pa_4k.checked_sub(ram_base) else {
                        failed_vas.push(target_va_4k);
                        return None;
                    };
                    if ram_off + (JIT_CODE_PAGE_SIZE as u64) > ram_len {
                        failed_vas.push(target_va_4k);
                        return None;
                    }
                    let dep_p4k = (ram_off >> JIT_CODE_PAGE_SHIFT) as usize;
                    if dep_p4k < m.cpu.jit_hot_counts.len()
                        && m.cpu.jit_hot_counts[dep_p4k] == u16::MAX
                    {
                        // Never pull an SMC-thrashing `no_jit` page into a multi-page region.
                        failed_vas.push(target_va_4k);
                        return None;
                    }
                    let mut buf = [0u8; JIT_CODE_PAGE_SIZE];
                    if m.bus.ram.read_slice(dep_pa_4k, &mut buf).is_err() {
                        failed_vas.push(target_va_4k);
                        return None;
                    }
                    let dep_hash = Cpu::hash_code_page_bytes(&buf);
                    dep_pages.push((delta as i32, dep_pa_4k, dep_hash));
                    page_cache.push((target_va_4k, dep_pa_4k, buf));
                    Some(u32::from_le_bytes([
                        buf[off],
                        buf[off + 1],
                        buf[off + 2],
                        buf[off + 3],
                    ]))
                });

                match region_res {
                    Ok(c) => Ok(c),
                    Err(kido_kirito::CompileError::OutputTooLarge { .. }) => {
                        dep_pages.clear();
                        opts.max_blocks = JIT_RETRY_BLOCKS;
                        opts.max_wasm_bytes = KIRITO_MAX_WASM_BYTES;
                        compile_page(&code_buf, &opts)
                    }
                    Err(e) => Err(e),
                }
            } else {
                opts.max_blocks = JIT_RETRY_BLOCKS;
                opts.max_wasm_bytes = KIRITO_MAX_WASM_BYTES;
                compile_page(&code_buf, &opts)
            }
        } else if let Some(ActiveMachine::Smp(ref s)) = st.machine {
            let ram_base = s.ram.base();
            let ram_len = s.ram.len() as u64;
            let pa_16k = pa_4k & !0x3FFF;
            let va_16k = va_4k & !0x3FFF;
            let has_16k_ram = pa_16k >= ram_base
                && (pa_16k - ram_base).saturating_add(0x4000) <= ram_len;

            let mut region_buf = [0u8; 16384];
            let read_16k_ok = has_16k_ram && s.ram.read_slice(pa_16k, &mut region_buf).is_ok();
            if read_16k_ok {
                smp_page_hash = Some(Cpu::hash_code_page_bytes(&region_buf));
            }

            let tg_is_16k = {
                let g = s.vcpus[0].lock().unwrap_or_else(|e| e.into_inner());
                let tcr = g.cpu.sys.tcr_el1;
                if (va_4k >> 55) != 0 {
                    ((tcr >> 30) & 3) == 1 // TG1 == 16 KiB
                } else {
                    ((tcr >> 14) & 3) == 2 // TG0 == 16 KiB
                }
            };
            let any_subpage_thrashing = if read_16k_ok {
                let base_p4k = ((pa_16k - ram_base) >> JIT_CODE_PAGE_SHIFT) as usize;
                s.shared.jit_smc_counts.get().is_some_and(|cnts| {
                    (0..4).any(|sub| {
                        let idx = base_p4k + sub;
                        idx < cnts.len()
                            && cnts[idx].load(Ordering::Relaxed)
                                > kido_arm64_core::JIT_SMC_THRASH_LIMIT
                    })
                })
            } else {
                false
            };

            if read_16k_ok
                && tg_is_16k
                && !any_subpage_thrashing
                && (pa_4k & 0x3FFF) == (va_4k & 0x3FFF)
            {
                let region_res = compile_region(&opts, |target_va| {
                    if (target_va & 3) != 0 {
                        return None;
                    }
                    if target_va < va_16k || target_va >= va_16k.wrapping_add(0x4000) {
                        return None;
                    }
                    let off = (target_va - va_16k) as usize;
                    Some(u32::from_le_bytes([
                        region_buf[off],
                        region_buf[off + 1],
                        region_buf[off + 2],
                        region_buf[off + 3],
                    ]))
                });
                match region_res {
                    Ok(c) => Ok(c),
                    Err(kido_kirito::CompileError::OutputTooLarge { .. }) => {
                        opts.max_blocks = JIT_RETRY_BLOCKS;
                        opts.max_wasm_bytes = KIRITO_MAX_WASM_BYTES;
                        compile_page(&code_buf, &opts)
                    }
                    Err(e) => Err(e),
                }
            } else {
                opts.max_blocks = JIT_RETRY_BLOCKS;
                opts.max_wasm_bytes = KIRITO_MAX_WASM_BYTES;
                match compile_page(&code_buf, &opts) {
                    Ok(c) => Ok(c),
                    Err(kido_kirito::CompileError::OutputTooLarge { .. }) => {
                        opts.max_blocks = 16;
                        compile_page(&code_buf, &opts)
                    }
                    Err(e) => Err(e),
                }
            }
        } else {
            opts.max_blocks = JIT_RETRY_BLOCKS;
            opts.max_wasm_bytes = KIRITO_MAX_WASM_BYTES;
            match compile_page(&code_buf, &opts) {
                Ok(c) => Ok(c),
                Err(kido_kirito::CompileError::OutputTooLarge { .. }) => {
                    opts.max_blocks = 16;
                    compile_page(&code_buf, &opts)
                }
                Err(e) => Err(e),
            }
        };

        let compiled_hash = smp_page_hash.unwrap_or_else(|| Cpu::hash_code_page_bytes(&code_buf));
        match compiled {
            Ok(compiled) => {
                let Ok(len_i32) = i32::try_from(compiled.wasm_bytes.len()) else {
                    return 0;
                };
                if !dep_pages.is_empty() {
                    if st.kirito_pending_deps.len() >= 256 {
                        st.kirito_pending_deps.clear();
                    }
                    st.kirito_pending_deps
                        .insert((pa_4k, compiled_hash), dep_pages);
                }
                st.kirito_wasm_out = compiled.wasm_bytes;
                st.kirito_entries_out = compiled.block_entries.iter().map(|&(off, _)| off).collect();
                st.kirito_page_hash = compiled_hash;
                len_i32
            }
            Err(_) => {
                st.kirito_page_hash = 0;
                0
            }
        }
    })
}

/// 64-bit content hash of the guest 4 KiB page captured at the exact moment `vm_kirito_compile_page`
/// read guest RAM (used to reject stale async `WebAssembly.compile` installs if guest RAM changed).
#[no_mangle]
pub extern "C" fn vm_kirito_page_hash() -> u64 {
    try_with_state(0, |st| st.kirito_page_hash)
}

/// Pointer to the most recently compiled Kirito `.wasm` binary bytes.
#[no_mangle]
pub extern "C" fn vm_kirito_out_ptr() -> *const u8 {
    try_with_state(std::ptr::null(), |st| st.kirito_wasm_out.as_ptr())
}

/// Pointer to the compiled `block_entries` byte offsets (`u32` array) for the last compiled page.
#[no_mangle]
pub extern "C" fn vm_kirito_entries_ptr() -> *const u32 {
    try_with_state(std::ptr::null(), |st| st.kirito_entries_out.as_ptr())
}

/// Number of `u32` entry offsets in `vm_kirito_entries_ptr()`.
#[no_mangle]
pub extern "C" fn vm_kirito_entries_len() -> u32 {
    try_with_state(0, |st| st.kirito_entries_out.len() as u32)
}

/// Configure runtime-probed Kirito compiler feature bitmask
/// (bit 0 = branch hints, bit 1 = relaxed SIMD FMA, bit 2 = wide arithmetic, bit 3 = inline TLB refill).
#[no_mangle]
pub extern "C" fn vm_kirito_set_features(mask: u32) -> u32 {
    let clamped = mask & KIRITO_FEAT_KNOWN_MASK;
    try_with_state(0, |st| {
        st.kirito_features = clamped;
        st.kirito_features
    })
}

/// Read the active Kirito compiler feature bitmask.
#[no_mangle]
pub extern "C" fn vm_kirito_get_features() -> u32 {
    try_with_state(0, |st| st.kirito_features)
}

// ============================================================================
// Exported JIT pool management & telemetry FFI hooks for `vm-worker.js` / `smp-worker.js`
// ============================================================================

/// Initialize Kirito JIT hot-page profiling and record the pre-grown `__indirect_function_table` range.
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
        match active {
            ActiveMachine::Single(ref mut machine) => {
                let ram_len = machine.bus.ram.len();
                machine.cpu.init_jit_for_ram(ram_len, hot_threshold);
                machine.cpu.sync_to_jit_state(&machine.bus, 0);
            }
            ActiveMachine::Smp(ref smp) => {
                let ram_len = smp.ram.len();
                smp.shared.init_jit_for_ram(ram_len);
                smp.shared.reset_jit_state();
                let smc_epoch = smp.shared.jit_smc_epoch.load(Ordering::Acquire);
                for vslot in &smp.vcpus {
                    let mut g = vslot.lock().unwrap_or_else(|e| e.into_inner());
                    g.cpu.init_jit_for_ram(ram_len, hot_threshold);
                    g.cpu.local_jit_smc_epoch = smc_epoch;
                    let kido_devices::smp::SmpVcpuSlot { cpu, bus } = &mut *g;
                    cpu.sync_to_jit_state(bus, 0);
                }
            }
        }
        0
    })
}

/// Linear-memory pointer to the VM's 16-byte-aligned `JitCpuState` (vCPU 0).
#[no_mangle]
pub extern "C" fn vm_jit_get_cpu_state_ptr() -> u32 {
    try_with_state(0, |st| match st.machine {
        Some(ActiveMachine::Single(ref mut machine)) => {
            machine.cpu.sync_to_jit_state(&machine.bus, 0);
            (&*machine.cpu.jit_state as *const JitCpuState) as usize as u32
        }
        Some(ActiveMachine::Smp(ref smp)) => {
            let mut g = smp.vcpus[0].lock().unwrap_or_else(|e| e.into_inner());
            let kido_devices::smp::SmpVcpuSlot { cpu, bus } = &mut *g;
            cpu.sync_to_jit_state(bus, 0);
            (&*cpu.jit_state as *const JitCpuState) as usize as u32
        }
        None => 0,
    })
}

/// Byte offset of `JitCpuState.insn_count` exported directly from the canonical ABI struct.
#[no_mangle]
pub extern "C" fn vm_jit_insn_count_offset() -> u32 {
    core::mem::offset_of!(JitCpuState, insn_count) as u32
}

/// Byte offset of `JitCpuState.pc` exported directly from the canonical ABI struct.
#[no_mangle]
pub extern "C" fn vm_jit_pc_offset() -> u32 {
    core::mem::offset_of!(JitCpuState, pc) as u32
}

/// Byte size of `JitCpuState` exported directly from the canonical ABI struct.
#[no_mangle]
pub extern "C" fn vm_jit_cpu_state_size() -> u32 {
    core::mem::size_of::<JitCpuState>() as u32
}

/// Dequeue the next hot 4 KiB page ready for async Kirito JIT compilation.
/// Writes `out_va = va_4k | entry_off` so the compiler seeds the exact hot entry offset.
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
    try_with_state(-1, |st| match st.machine {
        Some(ActiveMachine::Single(ref mut machine)) => {
            let ram_base = machine.bus.ram_base();
            let ram_len = machine.bus.ram.len();
            let ram_host_ptr = machine.bus.ram_raw_ptr() as usize;
            while let Some((pa_4k, va_4k, entry_off)) = machine.cpu.jit_compile_queue.pop_front() {
                let Some(off_u64) = pa_4k.checked_sub(ram_base) else {
                    continue;
                };
                let Ok(off) = usize::try_from(off_u64) else {
                    continue;
                };
                if off.checked_add(JIT_CODE_PAGE_SIZE).is_none_or(|e| e > ram_len) {
                    continue;
                }
                let host_ptr = ram_host_ptr.wrapping_add(off) as u32;
                unsafe {
                    out_pa_ptr.write_unaligned(pa_4k);
                    out_va_ptr.write_unaligned(va_4k | ((entry_off & JIT_INSN_MASK) as u64));
                    out_ram_ptr.write_unaligned(host_ptr);
                    out_len_ptr.write_unaligned(JIT_CODE_PAGE_SIZE as u32);
                }
                return 1;
            }
            0
        }
        Some(ActiveMachine::Smp(ref smp)) => {
            let ram_base = smp.ram.base();
            let ram_len = smp.ram.len();
            let ram_host_ptr = smp.ram.raw_ptr() as usize;
            let mut q = smp
                .shared
                .jit_compile_queue
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            while let Some((pa_4k, va_4k, entry_off)) = q.pop_front() {
                let Some(off_u64) = pa_4k.checked_sub(ram_base) else {
                    continue;
                };
                let Ok(off) = usize::try_from(off_u64) else {
                    continue;
                };
                if off.checked_add(JIT_CODE_PAGE_SIZE).is_none_or(|e| e > ram_len) {
                    continue;
                }
                let host_ptr = ram_host_ptr.wrapping_add(off) as u32;
                unsafe {
                    out_pa_ptr.write_unaligned(pa_4k);
                    out_va_ptr.write_unaligned(va_4k | ((entry_off & JIT_INSN_MASK) as u64));
                    out_ram_ptr.write_unaligned(host_ptr);
                    out_len_ptr.write_unaligned(JIT_CODE_PAGE_SIZE as u32);
                }
                return 1;
            }
            smp.shared
                .jit_compile_yield_hint
                .store(0, Ordering::Release);
            0
        }
        None => -1,
    })
}

/// Register a compiled Kirito page slot in vCPU 0's `__indirect_function_table` with explicit
/// compiled `block_entries` offsets (seeding `jit_chain` for zero-collision cross-page tail calls).
///
/// # Safety
/// `entries_ptr` must be valid for `entries_len` readable `u32` elements when non-zero.
#[no_mangle]
pub unsafe extern "C" fn vm_jit_register_compiled_page_entries(
    pa: u64,
    va: u64,
    table_slot: u32,
    entries_ptr: *const u32,
    entries_len: u32,
    expected_hash: u64,
) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        if !validate_table_slot(st, table_slot) {
            return st.set_error(format!("JIT table slot {table_slot} out of bounds"));
        }
        let entries: &[u32] = if entries_len == 0 || entries_ptr.is_null() {
            &[]
        } else {
            let len = (entries_len as usize).min(KIRITO_MAX_BLOCKS);
            unsafe { slice::from_raw_parts(entries_ptr, len) }
        };
        match st.machine {
            Some(ActiveMachine::Single(ref mut machine)) => {
                if machine.cpu.jit_page_slots.is_empty() {
                    let ram_len = machine.bus.ram.len();
                    machine.cpu.init_jit_for_ram(ram_len, 0);
                }
                let ram_base = machine.bus.ram_base();
                let pa_4k = pa & !JIT_PAGE_MASK;
                let mut page_buf = [0u8; JIT_CODE_PAGE_SIZE];
                let page_hash = if machine.bus.ram.read_slice(pa_4k, &mut page_buf).is_ok() {
                    Cpu::hash_code_page_bytes(&page_buf)
                } else {
                    0
                };
                // Reject stale async WebAssembly.compile install if guest RAM mutated while compiling!
                if expected_hash != 0 && page_hash != expected_hash {
                    return -2;
                }
                let pending_deps = if expected_hash != 0 {
                    st.kirito_pending_deps.remove(&(pa_4k, expected_hash))
                } else {
                    None
                };
                if let Some(ref deps) = pending_deps {
                    for &(_, dep_pa, dep_hash) in deps {
                        if machine.bus.ram.read_slice(dep_pa, &mut page_buf).is_err()
                            || Cpu::hash_code_page_bytes(&page_buf) != dep_hash
                        {
                            return -2;
                        }
                    }
                }
                match machine
                    .cpu
                    .register_jit_page_entries(pa, va, table_slot, entries, ram_base)
                {
                    Ok(()) => {
                        machine.cpu.set_jit_page_hash(pa, page_hash, ram_base);
                        if let Some(ref deps) = pending_deps {
                            machine
                                .cpu
                                .register_jit_region_deps(pa_4k, va, deps, ram_base);
                        }
                        0
                    }
                    Err(e) => st.set_error(e.to_string()),
                }
            }
            Some(ActiveMachine::Smp(ref smp)) => {
                let ram_base = smp.ram.base();
                let ram_len = smp.ram.len() as u64;
                let pa_4k = pa & !JIT_PAGE_MASK;
                let pa_16k = pa_4k & !0x3FFF;
                let page_hash = if pa_16k >= ram_base
                    && (pa_16k - ram_base).saturating_add(0x4000) <= ram_len
                {
                    let mut buf_16k = [0u8; 16384];
                    if smp.ram.read_slice(pa_16k, &mut buf_16k).is_ok() {
                        Cpu::hash_code_page_bytes(&buf_16k)
                    } else {
                        0
                    }
                } else {
                    let mut page_buf = [0u8; JIT_CODE_PAGE_SIZE];
                    if smp.ram.read_slice(pa_4k, &mut page_buf).is_ok() {
                        Cpu::hash_code_page_bytes(&page_buf)
                    } else {
                        0
                    }
                };
                if expected_hash != 0 && page_hash != expected_hash {
                    return -2;
                }
                let was_compiled = smp
                    .shared
                    .pa_page_has_jit_code(pa_4k, JIT_CODE_PAGE_SHIFT, ram_base);
                smp.shared.mark_jit_page_compiled(pa_4k, ram_base);
                if !was_compiled {
                    // Quiesce any peer vCPU holding a writable Fast-TLB entry without `HAS_JIT_CODE`
                    // for this page so guest stores always trap for SMC invalidation.
                    let ep = smp
                        .shared
                        .broadcast_tlb_op(0, kido_arm64_core::TlbShootdownOp::ProtectPa(pa_4k));
                    smp.shared.wait_tlb_shootdown(0, ep, || {});
                }
                let res = {
                    let mut g = smp.vcpus[0].lock().unwrap_or_else(|e| e.into_inner());
                    if g.cpu.jit_page_slots.is_empty() {
                        let ram_len = smp.ram.len();
                        g.cpu.init_jit_for_ram(ram_len, 0);
                    }
                    let r = g
                        .cpu
                        .register_jit_page_entries(pa, va, table_slot, entries, ram_base);
                    if r.is_ok() {
                        g.cpu.set_jit_page_hash(pa, page_hash, ram_base);
                    }
                    r
                };
                match res {
                    Ok(()) => {
                        if !was_compiled {
                            smp.shared.jit_blocks_compiled.fetch_add(1, Ordering::Relaxed);
                        }
                        0
                    }
                    Err(e) => st.set_error(e.to_string()),
                }
            }
            None => st.set_error("VM not initialized".to_string()),
        }
    })
}

/// Register a newly instantiated Kirito Wasm JIT module slot for physical 4 KiB page `pa`.
#[no_mangle]
pub extern "C" fn vm_jit_register_compiled_page(pa: u64, va: u64, table_slot: u32) -> i32 {
    let single_off = (va as u32) & JIT_INSN_MASK;
    unsafe { vm_jit_register_compiled_page_entries(pa, va, table_slot, &single_off, 1, 0) }
}

/// Register a pre-compiled Kirito page slot locally into secondary vCPU `vcpu_id` AFTER
/// `smp-worker.js` has instantiated the shared `WebAssembly.Module` into its local table.
/// Guarantees zero null-table traps and zero stale installs across 16 workers!
///
/// # Safety
/// `entries_ptr` must be valid for `entries_len` readable `u32` elements when non-zero.
#[no_mangle]
pub unsafe extern "C" fn vm_smp_jit_register_vcpu_page(
    vcpu_id: u32,
    generation: u32,
    pa: u64,
    va: u64,
    table_slot: u32,
    entries_ptr: *const u32,
    entries_len: u32,
    expected_hash: u64,
) -> i32 {
    let _worker_guard = crate::smp::ActiveWorkerGuard::enter();
    let Some(smp) = get_smp_machine_for_gen(generation) else {
        return -1;
    };
    let vid = vcpu_id as usize;
    if vid == 0 || vid >= smp.num_vcpus || table_slot == 0 {
        return -1;
    }
    let ram_base = smp.ram.base();
    let ram_len = smp.ram.len() as u64;
    let pa_4k = pa & !JIT_PAGE_MASK;
    // Skip install if page was already SMC-invalidated while postMessage was in flight!
    if !smp
        .shared
        .pa_page_has_jit_code(pa_4k, JIT_CODE_PAGE_SHIFT, ram_base)
    {
        return 0;
    }
    let entries: &[u32] = if entries_len == 0 || entries_ptr.is_null() {
        &[]
    } else {
        let len = (entries_len as usize).min(KIRITO_MAX_BLOCKS);
        unsafe { slice::from_raw_parts(entries_ptr, len) }
    };
    let pa_16k = pa_4k & !0x3FFF;
    let page_hash = if pa_16k >= ram_base && (pa_16k - ram_base).saturating_add(0x4000) <= ram_len
    {
        let mut buf_16k = [0u8; 16384];
        if smp.ram.read_slice(pa_16k, &mut buf_16k).is_ok() {
            Cpu::hash_code_page_bytes(&buf_16k)
        } else {
            0
        }
    } else {
        let mut page_buf = [0u8; JIT_CODE_PAGE_SIZE];
        if smp.ram.read_slice(pa_4k, &mut page_buf).is_ok() {
            Cpu::hash_code_page_bytes(&page_buf)
        } else {
            0
        }
    };
    if expected_hash != 0 && page_hash != expected_hash {
        return -2;
    }
    let mut g = smp.vcpus[vid].lock().unwrap_or_else(|e| e.into_inner());
    if g.cpu.jit_page_slots.is_empty() {
        g.cpu.init_jit_for_ram(smp.ram.len(), 0);
    }
    match g
        .cpu
        .register_jit_page_entries(pa_4k, va, table_slot, entries, ram_base)
    {
        Ok(()) => {
            g.cpu.set_jit_page_hash(pa_4k, page_hash, ram_base);
            0
        }
        Err(_) => -1,
    }
}

/// Increment and return the SMP Kirito broadcast install sequence number so busy secondary
/// workers yield cleanly to install newly compiled modules in microseconds.
#[no_mangle]
pub extern "C" fn vm_smp_jit_notify_posted() -> u32 {
    try_with_state(0, |st| match st.machine {
        Some(ActiveMachine::Smp(ref smp)) => smp
            .shared
            .jit_install_posted_seq
            .fetch_add(1, Ordering::Release)
            .wrapping_add(1),
        _ => 0,
    })
}

/// Record that secondary vCPU `vcpu_id` has processed Kirito install messages up to `seq`.
#[no_mangle]
pub extern "C" fn vm_smp_jit_mark_installed(vcpu_id: u32, generation: u32, seq: u32) {
    let _worker_guard = crate::smp::ActiveWorkerGuard::enter();
    let Some(smp) = get_smp_machine_for_gen(generation) else {
        return;
    };
    let vid = vcpu_id as usize;
    if vid == 0 || vid >= smp.num_vcpus || seq == 0 {
        return;
    }
    let seen = &smp.shared.vcpus[vid].jit_install_seen_seq;
    let mut cur = seen.load(Ordering::Relaxed);
    while seq.wrapping_sub(cur) < 0x8000_0000 && seq != cur {
        match seen.compare_exchange_weak(cur, seq, Ordering::Release, Ordering::Relaxed) {
            Ok(_) => break,
            Err(next) => cur = next,
        }
    }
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
        let limit = max_count as usize;
        let mut count = 0usize;
        match st.machine {
            Some(ActiveMachine::Single(ref mut machine)) => {
                while count < limit {
                    let Some(pa) = machine.cpu.jit_invalidations.pop_front() else {
                        break;
                    };
                    unsafe { out_pa_ptr.add(count).write_unaligned(pa) };
                    count += 1;
                }
            }
            Some(ActiveMachine::Smp(ref smp)) => {
                let mut inv = smp
                    .shared
                    .jit_host_invalidations
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                while count < limit {
                    let Some(pa) = inv.pop_front() else {
                        break;
                    };
                    unsafe { out_pa_ptr.add(count).write_unaligned(pa) };
                    count += 1;
                }
            }
            None => return 0,
        }
        count as i32
    })
}

/// Toggle deferred JIT profiling & compilation during sustained idle or hidden WFI sleep
/// (works for both single-vCPU and SMP; already-compiled JIT pages continue running at full speed).
#[no_mangle]
pub extern "C" fn vm_jit_set_compile_paused(paused: u32) {
    let flag = paused != 0;
    try_with_state((), |st| match st.machine {
        Some(ActiveMachine::Single(ref mut m)) => {
            m.cpu.jit_compile_paused = flag;
        }
        Some(ActiveMachine::Smp(ref smp)) => {
            smp.shared
                .jit_compile_paused
                .store(u32::from(flag), Ordering::Release);
        }
        None => {}
    });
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
        Some(ActiveMachine::Smp(ref smp)) => {
            let qlen = smp
                .shared
                .jit_compile_queue
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .len() as u64;
            [
                smp.shared.jit_blocks_compiled.load(Ordering::Relaxed),
                smp.shared.jit_insns_executed.load(Ordering::Relaxed),
                smp.shared.interp_insns_executed.load(Ordering::Relaxed),
                smp.shared.tlb_misses_total.load(Ordering::Relaxed),
                smp.shared.wfi_idle_count.load(Ordering::Relaxed),
                smp.shared.jit_invalidations_total.load(Ordering::Relaxed),
                smp.shared.jit_smc_epoch.load(Ordering::Relaxed) as u64,
                qlen,
            ]
        }
        None => [0; 8],
    });
    for (i, v) in vals.into_iter().enumerate() {
        unsafe { out_ptr.add(i).write_unaligned(v) };
    }
}

/// Directly invoke `table_slot` via Rust `call_indirect` passing `(state_ptr, pc_off)` with
/// `ACTIVE_JIT_HOST` installed (verifies zero-JS-crossing Wasm table dispatch + `env.memory`
/// + `env.jit_slow_load` on a scratch `JitCpuState` without mutating live guest registers).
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
            let saved = (
                machine.cpu.pc,
                machine.cpu.pstate,
                machine.cpu.sp_el0,
                machine.cpu.sp_el1,
                machine.cpu.sys.esr_el1,
                machine.cpu.sys.elr_el1,
                machine.cpu.sys.far_el1,
                machine.cpu.sys.spsr_el1,
                machine.cpu.excl,
            );
            let cpu_ptr = &mut machine.cpu as *mut Cpu;
            let bus_ptr = &mut machine.bus as *mut MachineBus;
            let r = {
                let _guard = ActiveJitGuard::enter_single(cpu_ptr, bus_ptr);
                dispatch_raw_slot(table_slot, state_ptr, pc_off)
            };
            machine.cpu.pc = saved.0;
            machine.cpu.pstate = saved.1;
            machine.cpu.sp_el0 = saved.2;
            machine.cpu.sp_el1 = saved.3;
            machine.cpu.sys.esr_el1 = saved.4;
            machine.cpu.sys.elr_el1 = saved.5;
            machine.cpu.sys.far_el1 = saved.6;
            machine.cpu.sys.spsr_el1 = saved.7;
            machine.cpu.excl = saved.8;
            r
        }
        ActiveMachine::Smp(ref smp) => {
            let mut g = smp.vcpus[0].lock().unwrap_or_else(|e| e.into_inner());
            let kido_devices::smp::SmpVcpuSlot { cpu, bus } = &mut *g;
            let saved = (
                cpu.pc,
                cpu.pstate,
                cpu.sp_el0,
                cpu.sp_el1,
                cpu.sys.esr_el1,
                cpu.sys.elr_el1,
                cpu.sys.far_el1,
                cpu.sys.spsr_el1,
                cpu.excl,
            );
            let cpu_ptr = cpu as *mut Cpu;
            let bus_ptr = bus as *mut SmpVcpuBus;
            let r = {
                let _guard = ActiveJitGuard::enter_smp(cpu_ptr, bus_ptr);
                dispatch_raw_slot(table_slot, state_ptr, pc_off)
            };
            cpu.pc = saved.0;
            cpu.pstate = saved.1;
            cpu.sp_el0 = saved.2;
            cpu.sp_el1 = saved.3;
            cpu.sys.esr_el1 = saved.4;
            cpu.sys.elr_el1 = saved.5;
            cpu.sys.far_el1 = saved.6;
            cpu.sys.spsr_el1 = saved.7;
            cpu.excl = saved.8;
            r
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use kido_devices::Machine;

    #[test]
    fn interp_one_yields_immediately_when_daifclr_unmasks_pending_irq() {
        let mut vm = Machine::new(256 * 1024, 0).expect("machine");
        let pc = 0x4000_1000u64;
        // `msr DAIFClr, #0x7` (0xd503_47ff) clears D, A, I, F masks (bits 8..6: I & F).
        let msr_daifclr: u32 = 0xd503_47ff;
        vm.bus.ram.write_slice(pc, &msr_daifclr.to_le_bytes()).unwrap();
        vm.cpu.reset_boot(pc, 0);
        vm.cpu.pstate |= PSTATE_I | PSTATE_F;

        // Configure GICv3 distributor + redistributor: SPI 36 in Group 1 (IRQ), PPI 27 in Group 0 (FIQ).
        vm.bus.gic.write_dist(0x000, 4, 0x13); // ARE | EnableGrp1 | EnableGrp0
        vm.bus.gic.write_dist(0x084, 4, 0xFFFF_FFFF); // SPIs in Group 1
        vm.bus.gic.write_dist(0x104, 4, 1 << (36 - 32)); // Enable SPI 36
        vm.bus.gic.write_redist(0x0014, 4, 0); // Clear ProcessorSleep
        vm.bus.gic.write_redist(0x10080, 4, 0); // PPIs in Group 0 (FIQ)
        vm.bus.gic.write_redist(0x10100, 4, 1 << 27); // Enable PPI 27
        vm.bus.gic.write_icc_pmr(0xFF);
        vm.bus.gic.write_icc_igrpen0(1);
        vm.bus.gic.write_icc_igrpen1(1);

        // 1. With no pending IRQ/FIQ, `MSR DAIFClr` returns JIT_HELPER_OK.
        vm.cpu.sync_to_jit_state(&vm.bus, 1000);
        assert_eq!(interp_one_impl(&mut vm.cpu, &mut vm.bus, pc), JIT_HELPER_OK);

        // 2. With pending Group 1 IRQ, `MSR DAIFClr` must return JIT_EXIT_YIELD immediately.
        vm.cpu.pc = pc;
        vm.cpu.pstate |= PSTATE_I | PSTATE_F;
        vm.bus.gic.set_spi_level(4, true);
        assert!(vm.bus.has_pending_irq());
        vm.cpu.sync_to_jit_state(&vm.bus, 1000);
        assert_eq!(
            interp_one_impl(&mut vm.cpu, &mut vm.bus, pc),
            JIT_EXIT_YIELD,
            "MSR DAIFClr with pending IRQ must yield immediately"
        );
        assert_eq!(vm.cpu.pstate & PSTATE_I, 0);
        assert_eq!(vm.cpu.pc, pc + 4);

        // 3. With pending Group 0 FIQ (XNU timer), `MSR DAIFClr` must return JIT_EXIT_YIELD immediately.
        vm.bus.gic.set_spi_level(4, false);
        vm.bus.gic.set_irq_level(27, true);
        assert!(vm.bus.has_pending_fiq());
        vm.cpu.pc = pc;
        vm.cpu.pstate |= PSTATE_I | PSTATE_F;
        vm.cpu.sync_to_jit_state(&vm.bus, 1000);
        assert_eq!(
            interp_one_impl(&mut vm.cpu, &mut vm.bus, pc),
            JIT_EXIT_YIELD,
            "MSR DAIFClr with pending FIQ must yield immediately"
        );
        assert_eq!(vm.cpu.pstate & PSTATE_F, 0);
    }
}
