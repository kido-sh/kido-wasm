use std::cell::Cell;
use std::slice;
use std::sync::atomic::Ordering;

use kido_arm64_core::cpu::{PSTATE_F, PSTATE_I};
use kido_arm64_core::{
    exec, mmu, Cpu, JitCpuState, JitEntryFn, SystemBus, JIT_CODE_PAGE_SHIFT, JIT_CODE_PAGE_SIZE,
    JIT_EXIT_BRANCH_MISS, JIT_EXIT_FAULT, JIT_EXIT_INTERP_ONE, JIT_EXIT_NONE, JIT_EXIT_SMC,
    JIT_EXIT_WFI, JIT_EXIT_YIELD, JIT_HELPER_OK,
};
use kido_devices::{MachineBus, SmpVcpuBus};
use kido_kirito::{
    compile_code_snapshot, compile_page, compile_region, ChainMode, CompileOptions,
    SnapshotCompileRequest, KIRITO_ABI_VERSION, KIRITO_FEAT_KNOWN_MASK, KIRITO_FEAT_RELAXED_SIMD,
    KIRITO_FEAT_TLB_REFILL, KIRITO_FEAT_WIDE_ARITHMETIC, KIRITO_FLAG_ALLOW_16K_REGION,
    KIRITO_FLAG_FP_TRAPPED, KIRITO_FLAG_MEMORY64, KIRITO_FLAG_PAUTH_ENABLED, KIRITO_FLAG_SMP,
    KIRITO_FLAG_TG_16K,
    KIRITO_MAX_EXTRA_ENTRIES, KIRITO_MAX_WASM_BYTES, KIRITO_REGION_16K_SIZE,
    KIRITO_REGION_MAX_BLOCKS, KIRITO_REGION_MAX_WASM_BYTES, KIRITO_RETRY_BLOCKS,
};
pub(crate) use kido_kirito::KIRITO_FEAT_BRANCH_HINTS;

use crate::smp::{get_smp_machine_for_gen, ActiveMachine};
use crate::{try_with_state, RuntimeState};

#[cfg(not(target_family = "wasm"))]
use std::cell::RefCell;
#[cfg(not(target_family = "wasm"))]
use std::collections::BTreeMap;

/// Multi-page region discovery bounds for single-vCPU inline compilation and snapshot header ABI.
const KIRITO_REGION_MAX_PAGES: usize = 4;
const KIRITO_REGION_MAX_SPAN: i64 = 256 * 1024;
const KIRITO_MAX_BLOCKS: usize = 80;
const KIRITO_SNAPSHOT_HEADER_BYTES: usize = 16;
const CPACR_FPEN_SHIFT: u32 = 20;
const JIT_PAGE_MASK: u64 = (JIT_CODE_PAGE_SIZE as u64) - 1;
const JIT_INSN_MASK: u32 = ((JIT_CODE_PAGE_SIZE as u32) - 1) & !3;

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

#[cfg(not(target_family = "wasm"))]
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
extern "C" fn jit_table_type_sentinel(_cpu_ptr: usize, _pc_off: u32) -> u32 {
    JIT_EXIT_INTERP_ONE
}

/// Register a native mock JIT function for a table slot in non-wasm unit tests.
#[cfg(not(target_family = "wasm"))]
pub fn register_native_jit_fn(slot: u32, f: JitEntryFn) {
    NATIVE_JIT_TABLE.with(|tbl| {
        tbl.borrow_mut().insert(slot, f);
    });
}

/// Clear all native mock JIT test functions.
#[cfg(not(target_family = "wasm"))]
pub fn clear_native_jit_fns() {
    NATIVE_JIT_TABLE.with(|tbl| {
        tbl.borrow_mut().clear();
    });
}

/// Invoke compiled Kirito JIT page slot through Wasm `__indirect_function_table` (1-vCPU),
/// zero-copy re-dispatching `JIT_EXIT_BRANCH_MISS` targets that are already compiled and TLB-hot.
pub(crate) fn invoke_jit_slot(
    cpu: &mut Cpu,
    bus: &mut MachineBus,
    mut slot: u32,
    mut pc_off: u32,
) -> u32 {
    let mut hops = 0u32;
    let exit = loop {
        let pre_insns = cpu.jit_state.insn_count;
        let state_ptr = (&mut *cpu.jit_state as *mut JitCpuState) as usize;
        let exit = {
            let _guard = ActiveJitGuard::enter_single(cpu as *mut Cpu, bus as *mut MachineBus);
            dispatch_raw_slot(slot, state_ptr, pc_off)
        };
        if exit != JIT_EXIT_BRANCH_MISS
            || cpu.jit_state.insn_count == pre_insns
            || cpu.jit_state.insn_budget <= 0
            || hops >= 64
            || bus.should_yield_batch()
            || bus.needs_immediate_safepoint()
        {
            break exit;
        }
        let next_pc = cpu.jit_state.pc;
        let next_pstate = cpu.jit_state.pstate;
        let Some((next_slot, next_off)) =
            cpu.resolve_compiled_jit_target_fast(bus, next_pc, next_pstate, true)
        else {
            break JIT_EXIT_BRANCH_MISS;
        };
        cpu.jit_state.exit_reason = JIT_EXIT_NONE;
        slot = next_slot;
        pc_off = next_off;
        hops += 1;
    };
    cpu.sync_from_jit_state();
    exit
}

/// Invoke compiled Kirito JIT page slot through this Worker's local `__indirect_function_table` (SMP),
/// zero-copy re-dispatching `JIT_EXIT_BRANCH_MISS` targets that are already compiled and TLB-hot.
pub(crate) fn invoke_jit_slot_smp(
    cpu: &mut Cpu,
    bus: &mut SmpVcpuBus,
    mut slot: u32,
    mut pc_off: u32,
) -> u32 {
    let mut hops = 0u32;
    let exit = loop {
        let pre_insns = cpu.jit_state.insn_count;
        let state_ptr = (&mut *cpu.jit_state as *mut JitCpuState) as usize;
        let exit = {
            let _guard = ActiveJitGuard::enter_smp(cpu as *mut Cpu, bus as *mut SmpVcpuBus);
            dispatch_raw_slot(slot, state_ptr, pc_off)
        };
        if exit != JIT_EXIT_BRANCH_MISS
            || cpu.jit_state.insn_count == pre_insns
            || cpu.jit_state.insn_budget <= 0
            || hops >= 64
            || bus.should_yield_batch()
            || bus.needs_immediate_safepoint()
            || bus.shared.tlb_global_epoch.load(Ordering::Acquire) != cpu.local_tlb_epoch
            || bus.shared.jit_smc_epoch.load(Ordering::Acquire) != cpu.local_jit_smc_epoch
        {
            break exit;
        }
        let next_pc = cpu.jit_state.pc;
        let next_pstate = cpu.jit_state.pstate;
        let Some((next_slot, next_off)) =
            cpu.resolve_compiled_jit_target_fast(bus, next_pc, next_pstate, true)
        else {
            break JIT_EXIT_BRANCH_MISS;
        };
        cpu.jit_state.exit_reason = JIT_EXIT_NONE;
        slot = next_slot;
        pc_off = next_off;
        hops += 1;
    };
    cpu.sync_from_jit_state();
    exit
}

#[inline(always)]
fn dispatch_raw_slot(slot: u32, state_ptr: usize, pc_off: u32) -> u32 {
    if slot == 0 {
        return JIT_EXIT_INTERP_ONE;
    }
    #[cfg(target_family = "wasm")]
    {
        // SAFETY: `slot` was validated against `[jit_table_base, jit_table_base + jit_table_cap)`
        // and populated in THIS Worker's `__indirect_function_table` with a compiled Kirito
        // `(param usize i32) (result i32)` entrypoint BEFORE registering it into this vCPU's table.
        let func: JitEntryFn = unsafe { core::mem::transmute::<usize, JitEntryFn>(slot as usize) };
        func(state_ptr, pc_off)
    }
    #[cfg(not(target_family = "wasm"))]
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
    let ram_base_addr = bus.ram_raw_ptr() as usize;
    let ram_base_ptr = ram_base_addr as u32;
    let ram_base = bus.ram_base();
    let ram_len = bus.ram_len() as u64;
    let (excl_host_granule, excl_host_granule64) = if cpu.excl.valid
        && cpu.excl.pa_granule >= ram_base
        && (cpu.excl.pa_granule - ram_base) < ram_len
    {
        let off = cpu.excl.pa_granule - ram_base;
        (
            ram_base_ptr.wrapping_add(off as u32),
            (ram_base_addr as u64).wrapping_add(off),
        )
    } else {
        (u32::MAX, u64::MAX)
    };
    let tlb_addr = cpu.fast_tlb.as_ptr() as usize;
    let chain_addr = cpu.jit_chain.as_ptr() as usize;
    let st = &mut *cpu.jit_state;
    st.tlb_gen_shifted = tlb_gen_shifted;
    st.tlb_ptr = tlb_addr as u32;
    st.tlb_page_shift = cpu.tlb_page_shift;
    st.ram_base_ptr = ram_base_ptr;
    st.el_perm_read = mmu::fast_tlb_req_perm(el, mmu::AccessType::Read, pan_active);
    st.el_perm_write = mmu::fast_tlb_req_perm(el, mmu::AccessType::Write, pan_active);
    st.jit_chain_ptr = chain_addr as u32;
    st.jit_epoch = cpu.jit_epoch;
    st.jit_kernel_epoch = cpu.jit_kernel_epoch;
    st.excl_valid = u32::from(cpu.excl.valid);
    st.excl_host_granule = excl_host_granule;
    st.tlb_ptr64 = tlb_addr as u64;
    st.ram_base_ptr64 = ram_base_addr as u64;
    st.jit_chain_ptr64 = chain_addr as u64;
    st.excl_host_granule64 = excl_host_granule64;
    st.pending_tlbi_ish = u32::from(cpu.pending_tlbi_ish);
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
fn resolve_vreg_index(cpu_ptr: usize, vreg_or_ptr: u32) -> Option<usize> {
    if vreg_or_ptr < 32 {
        return Some(vreg_or_ptr as usize);
    }
    let v_addr = vreg_or_ptr as usize;
    let v_base = cpu_ptr.checked_add(288)?;
    let v_end = cpu_ptr.checked_add(800)?;
    if v_addr >= v_base && v_addr < v_end {
        let off = v_addr - v_base;
        if (off & 15) == 0 {
            return Some(off >> 4);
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

    if bus.needs_immediate_safepoint() {
        bus.smp_safepoint(cpu);
    }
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
    let prev_k_epoch = cpu.jit_kernel_epoch;

    let size = size_flags & 0x0F;
    let ok = match size {
        1 => mmu::store_u8(cpu, bus, va, val as u8),
        2 => mmu::store_u16(cpu, bus, va, val as u16),
        4 => mmu::store_u32(cpu, bus, va, val as u32),
        8 => mmu::store_u64(cpu, bus, va, val),
        _ => false,
    };

    if bus.needs_immediate_safepoint() {
        bus.smp_safepoint(cpu);
    }
    if !ok {
        sync_exception_to_jit_state(cpu, bus, va);
        return JIT_EXIT_FAULT;
    }
    sync_tlb_meta_to_jit_state(cpu, bus);
    if cpu.jit_epoch != prev_epoch || cpu.jit_kernel_epoch != prev_k_epoch {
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
    cpu_ptr: usize,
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

    let res = mmu::load_u128(cpu, bus, va);
    if bus.needs_immediate_safepoint() {
        bus.smp_safepoint(cpu);
    }
    match res {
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
    cpu_ptr: usize,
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
    let prev_k_epoch = cpu.jit_kernel_epoch;

    let ok = mmu::store_u128(cpu, bus, va, val);
    if bus.needs_immediate_safepoint() {
        bus.smp_safepoint(cpu);
    }
    if !ok {
        sync_exception_to_jit_state(cpu, bus, va);
        return JIT_EXIT_FAULT;
    }
    sync_tlb_meta_to_jit_state(cpu, bus);
    if cpu.jit_epoch != prev_epoch || cpu.jit_kernel_epoch != prev_k_epoch {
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
    let prev_k_epoch = cpu.jit_kernel_epoch;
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

    let had_resync = bus.needs_immediate_safepoint();
    if had_resync {
        bus.smp_safepoint(cpu);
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
    } else if irq_ready || had_resync || cpu.halt_reason.is_some() || bus.should_yield_batch() {
        JIT_EXIT_YIELD
    } else if cpu.jit_epoch != prev_epoch || cpu.jit_kernel_epoch != prev_k_epoch {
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
    let prev_k_epoch = cpu.jit_kernel_epoch;

    if !mmu::zero_line_64(cpu, bus, va) {
        sync_exception_to_jit_state(cpu, bus, va & !63);
        return JIT_EXIT_FAULT;
    }
    sync_tlb_meta_to_jit_state(cpu, bus);
    if cpu.jit_epoch != prev_epoch || cpu.jit_kernel_epoch != prev_k_epoch {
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
pub extern "C" fn jit_slow_load(_cpu_ptr: usize, va: u64, size_flags: u32) -> u64 {
    dispatch_active_jit_host!(0, |cpu, bus| slow_load_impl(cpu, bus, va, size_flags))
}

/// Slow-path guest memory store (TLB miss, page-cross, MMIO, SMC, or fault) called from Kirito JIT.
/// Returns `0` on success, `JIT_EXIT_SMC` (4) if JIT code page was modified, or `JIT_EXIT_FAULT` (3).
#[no_mangle]
pub extern "C" fn jit_slow_store(_cpu_ptr: usize, va: u64, val: u64, size_flags: u32) -> u32 {
    dispatch_active_jit_host!(JIT_EXIT_FAULT, |cpu, bus| {
        slow_store_impl(cpu, bus, va, val, size_flags)
    })
}

/// Slow-path 128-bit vector load into `JitCpuState.v[dst_vreg]`.
#[no_mangle]
pub extern "C" fn jit_slow_load_v128(cpu_ptr: usize, va: u64, dst_vreg: u32) -> u32 {
    dispatch_active_jit_host!(JIT_EXIT_FAULT, |cpu, bus| {
        slow_load_v128_impl(cpu, bus, cpu_ptr, va, dst_vreg)
    })
}

/// Slow-path 128-bit vector store from `JitCpuState.v[src_vreg]`.
#[no_mangle]
pub extern "C" fn jit_slow_store_v128(cpu_ptr: usize, va: u64, src_vreg: u32) -> u32 {
    dispatch_active_jit_host!(JIT_EXIT_FAULT, |cpu, bus| {
        slow_store_v128_impl(cpu, bus, cpu_ptr, va, src_vreg)
    })
}

/// Execute exactly one ARM64 instruction at `pc` via the exact interpreter.
/// Signature `(cpu_ptr: usize, pc: i64) -> i32` matches `kido-kirito` `env.jit_interp_one`.
#[no_mangle]
pub extern "C" fn jit_interp_one(_cpu_ptr: usize, pc: u64) -> u32 {
    dispatch_active_jit_host!(JIT_EXIT_FAULT, |cpu, bus| interp_one_impl(cpu, bus, pc))
}

/// Fast 64-byte `DC ZVA` zeroing helper callable directly from compiled Kirito JIT code.
#[no_mangle]
pub extern "C" fn jit_dc_zva(_cpu_ptr: usize, va: u64) -> u32 {
    dispatch_active_jit_host!(JIT_EXIT_FAULT, |cpu, bus| dc_zva_impl(cpu, bus, va))
}

/// Pure, no-fault Fast-TLB refill helper called on cold Fast-TLB misses inside Kirito JIT.
/// Returns non-zero `host_ram_ptr` on a clean RAM mapping, or `0` to bail to `$SlowMemExit`.
#[no_mangle]
pub extern "C" fn jit_tlb_refill(_cpu_ptr: usize, va: u64, is_write: u32) -> usize {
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

        let extra_entries: &[u32] = if extra_entries_len == 0 {
            &[]
        } else {
            if extra_entries_ptr.is_null() || !(extra_entries_ptr as usize).is_multiple_of(4) {
                return -1;
            }
            let len = (extra_entries_len as usize).min(KIRITO_MAX_EXTRA_ENTRIES);
            if (extra_entries_ptr as usize).checked_add(len * 4).is_none() {
                return -1;
            }
            unsafe { slice::from_raw_parts(extra_entries_ptr, len) }
        };

        let _ = smp;
        let pa_4k = pa & !JIT_PAGE_MASK;
        let va_4k = va & !JIT_PAGE_MASK;
        let trigger_off = (va as u32) & JIT_INSN_MASK;
        let is_smp = matches!(st.machine, Some(ActiveMachine::Smp(_)));
        let feats = st.kirito_features;

        // Delegate SMP (16 KiB and 4 KiB) compiles to the canonical `kido_kirito::compile_code_snapshot`
        // so inline fallback and the off-vCPU compiler worker stay bit-for-bit identical.
        if is_smp {
            let mut snap_buf = [0u8; KIRITO_REGION_16K_SIZE];
            let Some((code_len, flags)) =
                capture_kirito_snapshot(st, pa_4k, va_4k, &mut snap_buf)
            else {
                return if st.machine.is_none() {
                    st.set_error("VM not initialized".to_string())
                } else {
                    0
                };
            };
            let req = SnapshotCompileRequest {
                pa,
                va,
                code: &snap_buf[..code_len],
                extra_entries,
                flags,
                features: feats,
                shared_memory_max_pages,
            };
            return match compile_code_snapshot(&req) {
                Ok(out) => {
                    let Ok(len_i32) = i32::try_from(out.compiled.wasm_bytes.len()) else {
                        return 0;
                    };
                    st.kirito_wasm_out = out.compiled.wasm_bytes;
                    st.kirito_entries_out = out
                        .compiled
                        .block_entries
                        .iter()
                        .map(|&(off, _)| off)
                        .collect();
                    st.kirito_page_hash = out.page_hash;
                    len_i32
                }
                Err(_) => {
                    st.kirito_page_hash = 0;
                    0
                }
            };
        }

        let mut code_buf = [0u8; JIT_CODE_PAGE_SIZE];
        let (read_ok, fp_trapped, pauth_enabled, tg_is_16k) = match st.machine {
            Some(ActiveMachine::Single(ref m)) => {
                let ok = m.bus.ram.read_slice(pa_4k, &mut code_buf).is_ok();
                let fpen = (m.cpu.sys.cpacr_el1 >> CPACR_FPEN_SHIFT) & 3;
                (
                    ok,
                    fpen == 0 || fpen == 2,
                    m.cpu.pauth_active(),
                    va_uses_16k_granule(m.cpu.sys.tcr_el1, va_4k),
                )
            }
            Some(ActiveMachine::Smp(_)) => unreachable!("SMP handled above"),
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

        let mut opts = CompileOptions {
            base_va: va_4k,
            page_size: JIT_CODE_PAGE_SIZE as u32,
            entry_offsets,
            enable_simd: true,
            enable_tail_call_chaining: true,
            chain_mode: ChainMode::ExactPc,
            max_blocks: KIRITO_REGION_MAX_BLOCKS,
            max_insns_per_block: 128,
            fp_trapped,
            pauth_enabled,
            enable_base_cache: true,
            enable_structured_loops: true,
            side_exit_slow_mem: true,
            enable_tlb_refill: (feats & KIRITO_FEAT_TLB_REFILL) != 0 || !tg_is_16k,
            enable_branch_hints: (feats & KIRITO_FEAT_BRANCH_HINTS) != 0,
            enable_relaxed_simd: (feats & KIRITO_FEAT_RELAXED_SIMD) != 0,
            enable_wide_arithmetic: (feats & KIRITO_FEAT_WIDE_ARITHMETIC) != 0,
            smp: false,
            shared_memory_max_pages: if shared_memory_max_pages > 0 {
                Some(shared_memory_max_pages)
            } else {
                None
            },
            memory64: cfg!(target_arch = "wasm64"),
            max_wasm_bytes: KIRITO_REGION_MAX_WASM_BYTES,
        };

        // In single-core inline mode, allow multi-page region discovery across up to 4 mapped
        // executable 4 KiB pages within +/- 256 KiB of `va_4k`.
        let mut dep_pages: Vec<(i32, u64, u64)> = Vec::new();
        let compiled = if let Some(ActiveMachine::Single(ref mut m)) = st.machine {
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
                    opts.max_blocks = KIRITO_RETRY_BLOCKS;
                    opts.max_wasm_bytes = KIRITO_MAX_WASM_BYTES;
                    compile_page(&code_buf, &opts)
                }
                Err(e) => Err(e),
            }
        } else {
            return 0;
        };

        let compiled_hash = Cpu::hash_code_page_bytes(&code_buf);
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

/// Capture either an aligned 16 KiB guest code region or a single 4 KiB page from live guest
/// RAM along with its canonical `KIRITO_FLAG_*` bitmask.
fn capture_kirito_snapshot(
    st: &mut RuntimeState,
    pa_4k: u64,
    va_4k: u64,
    dst: &mut [u8],
) -> Option<(usize, u32)> {
    let mem64_flag = if cfg!(target_arch = "wasm64") {
        KIRITO_FLAG_MEMORY64
    } else {
        0
    };
    let can_fit_16k = dst.len() >= KIRITO_REGION_16K_SIZE;
    if dst.len() < JIT_CODE_PAGE_SIZE {
        return None;
    }

    match st.machine {
        Some(ActiveMachine::Smp(ref s)) => {
            let tg_is_16k = smp_va_uses_16k_granule(s, va_4k);
            let ram_base = s.ram.base();
            let ram_len = s.ram.len() as u64;
            let pa_16k = pa_4k & !0x3FFF;
            let has_16k_ram = tg_is_16k
                && can_fit_16k
                && (pa_4k & 0x3FFF) == (va_4k & 0x3FFF)
                && pa_16k >= ram_base
                && (pa_16k - ram_base).saturating_add(KIRITO_REGION_16K_SIZE as u64) <= ram_len;
            let any_subpage_thrashing = if has_16k_ram {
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

            let mut flags = KIRITO_FLAG_SMP | mem64_flag;
            if tg_is_16k {
                flags |= KIRITO_FLAG_TG_16K;
            }
            if Cpu::PAUTH_ACTIVE {
                flags |= KIRITO_FLAG_PAUTH_ENABLED;
            }
            if has_16k_ram
                && !any_subpage_thrashing
                && s.ram
                    .read_slice(pa_16k, &mut dst[..KIRITO_REGION_16K_SIZE])
                    .is_ok()
            {
                flags |= KIRITO_FLAG_ALLOW_16K_REGION;
                return Some((KIRITO_REGION_16K_SIZE, flags));
            }
            s.ram
                .read_slice(pa_4k, &mut dst[..JIT_CODE_PAGE_SIZE])
                .ok()?;
            Some((JIT_CODE_PAGE_SIZE, flags))
        }
        Some(ActiveMachine::Single(ref m)) => {
            let tg_is_16k = va_uses_16k_granule(m.cpu.sys.tcr_el1, va_4k);
            let fpen = (m.cpu.sys.cpacr_el1 >> CPACR_FPEN_SHIFT) & 3;
            let fp_trapped = fpen == 0 || fpen == 2;
            let mut flags = mem64_flag;
            if tg_is_16k {
                flags |= KIRITO_FLAG_TG_16K;
            }
            if fp_trapped {
                flags |= KIRITO_FLAG_FP_TRAPPED;
            }
            if m.cpu.pauth_active() {
                flags |= KIRITO_FLAG_PAUTH_ENABLED;
            }
            let _ = can_fit_16k;
            m.bus
                .ram
                .read_slice(pa_4k, &mut dst[..JIT_CODE_PAGE_SIZE])
                .ok()?;
            Some((JIT_CODE_PAGE_SIZE, flags))
        }
        None => None,
    }
}

/// Snapshot guest code bytes (`4096` or `16384`) and compiler metadata into `out_buf_ptr`
/// for off-vCPU Kirito compilation.
///
/// Header layout (`16` bytes at `out_buf_ptr[0..16]`, little-endian):
/// - `[0..4]`: `code_len` (`4096` or `16384`)
/// - `[4..8]`: `flags` (`KIRITO_FLAG_*` bitmask)
/// - `[8..12]`: `features` (`st.kirito_features`)
/// - `[12..16]`: `reserved` (`0`)
///
/// Followed immediately by `code_len` bytes of guest code at `out_buf_ptr[16..16 + code_len]`.
///
/// Returns `code_len` (`> 0`) on success, `0` if skipped/unreadable, or `-1` on invalid arguments.
///
/// # Safety
/// `out_buf_ptr` must be valid for `out_buf_cap` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn vm_kirito_snapshot_page(
    pa: u64,
    va: u64,
    _smp: u32,
    out_buf_ptr: *mut u8,
    out_buf_cap: u32,
) -> i32 {
    let cap = out_buf_cap as usize;
    if out_buf_ptr.is_null() || cap < KIRITO_SNAPSHOT_HEADER_BYTES + JIT_CODE_PAGE_SIZE {
        return -1;
    }
    let bounded_cap = cap.min(KIRITO_SNAPSHOT_HEADER_BYTES + KIRITO_REGION_16K_SIZE);
    if (out_buf_ptr as usize).checked_add(bounded_cap).is_none() {
        return -1;
    }
    try_with_state(-1, |st| {
        st.last_error.clear();
        if st.machine.is_none() {
            return st.set_error("VM not initialized".to_string());
        }
        let pa_4k = pa & !JIT_PAGE_MASK;
        let va_4k = va & !JIT_PAGE_MASK;
        let out = unsafe { slice::from_raw_parts_mut(out_buf_ptr, bounded_cap) };
        let features = st.kirito_features;
        let Some((code_len, flags)) =
            capture_kirito_snapshot(st, pa_4k, va_4k, &mut out[KIRITO_SNAPSHOT_HEADER_BYTES..])
        else {
            return 0;
        };
        out[0..4].copy_from_slice(&(code_len as u32).to_le_bytes());
        out[4..8].copy_from_slice(&flags.to_le_bytes());
        out[8..12].copy_from_slice(&features.to_le_bytes());
        out[12..16].copy_from_slice(&0u32.to_le_bytes());
        code_len as i32
    })
}

/// Binary ABI version shared with `kido-kirito-wasm::kirito_abi_version`.
#[no_mangle]
pub extern "C" fn vm_kirito_abi_version() -> u32 {
    KIRITO_ABI_VERSION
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
        st.last_jit_register_smc_epoch = 0;
        st.kirito_pending_deps.clear();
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
                for (vid, vslot) in smp.vcpus.iter().enumerate() {
                    let mut g = vslot.lock().unwrap_or_else(|e| e.into_inner());
                    g.cpu.init_jit_for_ram(ram_len, hot_threshold);
                    g.cpu.local_jit_smc_epoch = smc_epoch;
                    smp.shared.ack_jit_smc_epoch(vid, smc_epoch);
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
pub extern "C" fn vm_jit_get_cpu_state_ptr() -> usize {
    try_with_state(0, |st| match st.machine {
        Some(ActiveMachine::Single(ref mut machine)) => {
            machine.cpu.sync_to_jit_state(&machine.bus, 0);
            (&*machine.cpu.jit_state as *const JitCpuState) as usize
        }
        Some(ActiveMachine::Smp(ref smp)) => {
            let mut g = smp.vcpus[0].lock().unwrap_or_else(|e| e.into_inner());
            let kido_devices::smp::SmpVcpuSlot { cpu, bus } = &mut *g;
            cpu.sync_to_jit_state(bus, 0);
            (&*cpu.jit_state as *const JitCpuState) as usize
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
                let host_ptr = {
                    let addr = ram_host_ptr.wrapping_add(off);
                    #[cfg(target_arch = "wasm64")]
                    {
                        ((addr >> 12) as u32).max(1)
                    }
                    #[cfg(not(target_arch = "wasm64"))]
                    {
                        addr as u32
                    }
                };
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
                let host_ptr = {
                    let addr = ram_host_ptr.wrapping_add(off);
                    #[cfg(target_arch = "wasm64")]
                    {
                        ((addr >> 12) as u32).max(1)
                    }
                    #[cfg(not(target_arch = "wasm64"))]
                    {
                        addr as u32
                    }
                };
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
        let entries: &[u32] = if entries_len == 0 {
            &[]
        } else {
            if entries_ptr.is_null() || !(entries_ptr as usize).is_multiple_of(4) {
                return -1;
            }
            let len = (entries_len as usize).min(KIRITO_MAX_BLOCKS);
            if (entries_ptr as usize).checked_add(len * 4).is_none() {
                return -1;
            }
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
                match register_smp_primary_jit_page(smp, pa, va, table_slot, entries, expected_hash)
                {
                    Ok((rc, reg_epoch)) => {
                        st.last_jit_register_smc_epoch = if rc == 0 { reg_epoch } else { 0 };
                        rc
                    }
                    Err(e) => {
                        st.last_jit_register_smc_epoch = 0;
                        st.set_error(e.to_string())
                    }
                }
            }
            None => st.set_error("VM not initialized".to_string()),
        }
    })
}

#[inline]
fn va_uses_16k_granule(tcr: u64, va: u64) -> bool {
    if (va >> 55) != 0 {
        ((tcr >> 30) & 3) == 1 // TG1 == 16 KiB
    } else {
        ((tcr >> 14) & 3) == 2 // TG0 == 16 KiB
    }
}

#[inline]
fn smp_va_uses_16k_granule(smp: &kido_devices::SmpMachine, va: u64) -> bool {
    let g = smp.vcpus[0].lock().unwrap_or_else(|e| e.into_inner());
    va_uses_16k_granule(g.cpu.sys.tcr_el1, va)
}

/// Hash the live SMP code granule covering `pa_4k` (aligned 16 KiB granule when `is_16k` is true,
/// or exact 4 KiB page otherwise), tagged with bit 0 = `is_16k`.
fn hash_smp_code_page(ram: &kido_devices::memory::GuestRam, pa_4k: u64, is_16k: bool) -> u64 {
    let ram_base = ram.base();
    let ram_len = ram.len() as u64;
    let pa_16k = pa_4k & !0x3FFF;
    if is_16k && pa_16k >= ram_base && (pa_16k - ram_base).saturating_add(0x4000) <= ram_len {
        let mut buf_16k = [0u8; 16384];
        if ram.read_slice(pa_16k, &mut buf_16k).is_ok() {
            Cpu::tag_smp_code_page_hash(Cpu::hash_code_page_bytes(&buf_16k), true)
        } else {
            0
        }
    } else {
        let mut page_buf = [0u8; JIT_CODE_PAGE_SIZE];
        if ram.read_slice(pa_4k, &mut page_buf).is_ok() {
            Cpu::tag_smp_code_page_hash(Cpu::hash_code_page_bytes(&page_buf), false)
        } else {
            0
        }
    }
}

/// Register a compiled Kirito page into SMP vCPU 0 with strict shootdown, SMC sync,
/// and post-quiescence hash/protection/epoch verification before committing.
/// Returns `(status_rc, commit_smc_epoch)` where `commit_smc_epoch` is the SMC epoch at
/// which `pa` was verified clean for cross-worker install staleness checks.
fn register_smp_primary_jit_page(
    smp: &kido_devices::SmpMachine,
    pa: u64,
    va: u64,
    table_slot: u32,
    entries: &[u32],
    expected_hash: u64,
) -> Result<(i32, u64), &'static str> {
    let ram_base = smp.ram.base();
    let pa_4k = pa & !JIT_PAGE_MASK;
    let va_4k = va & !JIT_PAGE_MASK;
    let is_16k = if expected_hash != 0 {
        (expected_hash & 1) != 0
    } else {
        smp_va_uses_16k_granule(smp, va)
    };
    // Fast pre-check before triggering cross-vCPU ProtectPa shootdown: reject immediately
    // if guest RAM already mutated while async compilation was in flight.
    if expected_hash != 0 && hash_smp_code_page(&smp.ram, pa_4k, is_16k) != expected_hash {
        return Ok((-2, 0));
    }

    smp.shared.init_jit_for_ram(smp.ram.len());
    let was_compiled = smp.shared.mark_jit_page_compiled(pa_4k, ram_base);
    if !was_compiled {
        // Quiesce any peer vCPU holding a writable Fast-TLB entry without `HAS_JIT_CODE`
        // for this page so subsequent guest stores always trap for SMC invalidation.
        // vCPU 0 is outside `step_batch` here, so do not advance its `tlb_ack_epoch`;
        // `smp_enter_batch` will drain all pending shootdowns before vCPU 0 resumes.
        let ep = smp
            .shared
            .broadcast_tlb_op(kido_arm64_core::TlbShootdownOp::ProtectPa(pa_4k));
        smp.shared.wait_tlb_shootdown(0, ep, || None);
    }

    let mut rebind_invalidated = false;
    let outcome: Result<Option<u64>, &'static str> = {
        let mut g = smp.vcpus[0].lock().unwrap_or_else(|e| e.into_inner());
        if !was_compiled {
            g.cpu.protect_pa_in_fast_tlb(pa_4k, ram_base);
        }
        if g.cpu.jit_page_slots.is_empty() {
            g.cpu.init_jit_for_ram(smp.ram.len(), 0);
        }
        // Drain all cross-core SMC invalidations published before or during shootdown FIRST.
        g.cpu.sync_smp_jit_invalidations(&smp.shared, ram_base);
        smp.shared.ack_jit_smc_epoch(0, g.cpu.local_jit_smc_epoch);
        let mut synced_epoch = g.cpu.local_jit_smc_epoch;

        // Post-quiescence verification: page must remain write-protected in the shared
        // bitmap, live guest RAM must still match `expected_hash`, and `jit_smc_epoch`
        // must not have advanced past `synced_epoch`.
        let still_protected = smp
            .shared
            .pa_page_has_jit_code(pa_4k, JIT_CODE_PAGE_SHIFT, ram_base);
        let page_hash = if still_protected {
            hash_smp_code_page(&smp.ram, pa_4k, is_16k)
        } else {
            0
        };
        let hash_matches = page_hash != 0 && (expected_hash == 0 || page_hash == expected_hash);
        let epoch_unchanged = smp.shared.jit_smc_epoch.load(Ordering::Acquire) == synced_epoch;

        if !still_protected || !hash_matches || !epoch_unchanged {
            Ok(None)
        } else {
            // Detect cross-half VA rebind using bit 55 (TTBR1 vs TTBR0, ignoring TBI top byte
            // [63:56]) on BOTH the globally shared VA-half bitmap (immune to local SMC ring
            // overflow on vCPU 0) and vCPU 0's local page table.
            let new_is_kern = ((va_4k >> 55) & 1) != 0;
            let shared_cross_half =
                was_compiled && smp.shared.jit_pa_is_kern_half(pa_4k, ram_base) != new_is_kern;
            let local_cross_half = pa_4k
                .checked_sub(ram_base)
                .map(|off| (off >> JIT_CODE_PAGE_SHIFT) as usize)
                .filter(|&p| p < g.cpu.jit_page_slots.len())
                .is_some_and(|p4k| {
                    g.cpu.jit_page_slots[p4k] != 0
                        && (((g.cpu.jit_page_vas[p4k] ^ va_4k) >> 55) & 1) != 0
                });
            if shared_cross_half || local_cross_half {
                rebind_invalidated = true;
                smp.shared.record_jit_rebind_invalidation(pa_4k);
                g.cpu.sync_smp_jit_invalidations(&smp.shared, ram_base);
                smp.shared.ack_jit_smc_epoch(0, g.cpu.local_jit_smc_epoch);
                synced_epoch = g.cpu.local_jit_smc_epoch;
            }
            if !smp
                .shared
                .pa_page_has_jit_code(pa_4k, JIT_CODE_PAGE_SHIFT, ram_base)
                || smp.shared.jit_smc_epoch.load(Ordering::Acquire) != synced_epoch
            {
                Ok(None)
            } else {
                match g
                    .cpu
                    .register_jit_page_entries(pa, va, table_slot, entries, ram_base)
                {
                    Ok(()) => {
                        smp.shared.set_jit_pa_kern_half(pa_4k, ram_base, new_is_kern);
                        g.cpu.set_jit_page_hash(pa, page_hash, ram_base);
                        if smp.shared.jit_smc_epoch.load(Ordering::Acquire) != synced_epoch
                            || !smp
                                .shared
                                .pa_page_has_jit_code(pa_4k, JIT_CODE_PAGE_SHIFT, ram_base)
                        {
                            g.cpu.sync_smp_jit_invalidations(&smp.shared, ram_base);
                            smp.shared.ack_jit_smc_epoch(0, g.cpu.local_jit_smc_epoch);
                            if !smp
                                .shared
                                .pa_page_has_jit_code(pa_4k, JIT_CODE_PAGE_SHIFT, ram_base)
                                || smp.shared.pa_invalidated_since(pa_4k, synced_epoch)
                            {
                                g.cpu.invalidate_jit_code_pa_local(pa_4k, ram_base);
                                Ok(None)
                            } else {
                                Ok(Some(synced_epoch))
                            }
                        } else {
                            Ok(Some(synced_epoch))
                        }
                    }
                    Err(e) => Err(e),
                }
            }
        }
    };

    match outcome {
        Ok(Some(reg_epoch)) => {
            if !was_compiled {
                smp.shared.jit_blocks_compiled.fetch_add(1, Ordering::Relaxed);
            }
            Ok((0, reg_epoch))
        }
        Ok(None) => {
            if !was_compiled || rebind_invalidated {
                smp.shared.unmark_jit_page_aborted(pa_4k, ram_base);
            }
            Ok((-2, 0))
        }
        Err(e) => {
            if !was_compiled || rebind_invalidated {
                smp.shared.unmark_jit_page_aborted(pa_4k, ram_base);
            }
            Err(e)
        }
    }
}

/// Register a pre-compiled Kirito page into secondary SMP vCPU `vid` only after syncing
/// pending SMC invalidations and re-verifying protection, live RAM hash, and SMC epoch.
#[allow(clippy::too_many_arguments)]
fn register_smp_secondary_jit_page(
    smp: &kido_devices::SmpMachine,
    vid: usize,
    pa: u64,
    va: u64,
    table_slot: u32,
    entries: &[u32],
    expected_hash: u64,
    install_smc_epoch: u64,
) -> i32 {
    if vid == 0 || vid >= smp.num_vcpus || table_slot == 0 {
        return -1;
    }
    let ram_base = smp.ram.base();
    let pa_4k = pa & !JIT_PAGE_MASK;
    let mut g = smp.vcpus[vid].lock().unwrap_or_else(|e| e.into_inner());
    if g.cpu.jit_page_slots.is_empty() {
        g.cpu.init_jit_for_ram(smp.ram.len(), 0);
    }
    // Always drain pending cross-core SMC/rebind invalidations and update `jit_smc_ack_epoch`
    // before any early exit so stale local slots are evicted immediately.
    g.cpu.sync_smp_jit_invalidations(&smp.shared, ram_base);
    smp.shared.ack_jit_smc_epoch(vid, g.cpu.local_jit_smc_epoch);
    let synced_epoch = g.cpu.local_jit_smc_epoch;

    if !smp
        .shared
        .pa_page_has_jit_code(pa_4k, JIT_CODE_PAGE_SHIFT, ram_base)
        || (install_smc_epoch != 0 && smp.shared.pa_invalidated_since(pa_4k, install_smc_epoch))
    {
        return -2;
    }
    let is_16k = if expected_hash != 0 {
        (expected_hash & 1) != 0
    } else {
        va_uses_16k_granule(g.cpu.sys.tcr_el1, va)
    };
    let page_hash = hash_smp_code_page(&smp.ram, pa_4k, is_16k);
    if page_hash == 0 || (expected_hash != 0 && page_hash != expected_hash) {
        return -2;
    }
    if smp.shared.jit_smc_epoch.load(Ordering::Acquire) != synced_epoch {
        return -2;
    }
    match g
        .cpu
        .register_jit_page_entries(pa_4k, va, table_slot, entries, ram_base)
    {
        Ok(()) => {
            g.cpu.set_jit_page_hash(pa_4k, page_hash, ram_base);
            if smp.shared.jit_smc_epoch.load(Ordering::Acquire) != synced_epoch
                || !smp
                    .shared
                    .pa_page_has_jit_code(pa_4k, JIT_CODE_PAGE_SHIFT, ram_base)
            {
                g.cpu.sync_smp_jit_invalidations(&smp.shared, ram_base);
                smp.shared.ack_jit_smc_epoch(vid, g.cpu.local_jit_smc_epoch);
                if !smp
                    .shared
                    .pa_page_has_jit_code(pa_4k, JIT_CODE_PAGE_SHIFT, ram_base)
                    || (install_smc_epoch != 0
                        && smp.shared.pa_invalidated_since(pa_4k, install_smc_epoch))
                {
                    g.cpu.invalidate_jit_code_pa_local(pa_4k, ram_base);
                    return -2;
                }
            }
            0
        }
        Err(_) => -1,
    }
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
    install_smc_epoch: u64,
) -> i32 {
    let _worker_guard = crate::smp::ActiveWorkerGuard::enter();
    let Some(smp) = get_smp_machine_for_gen(generation) else {
        return -1;
    };
    let entries: &[u32] = if entries_len == 0 {
        &[]
    } else {
        if entries_ptr.is_null() || !(entries_ptr as usize).is_multiple_of(4) {
            return -1;
        }
        let len = (entries_len as usize).min(KIRITO_MAX_BLOCKS);
        if (entries_ptr as usize).checked_add(len * 4).is_none() {
            return -1;
        }
        unsafe { slice::from_raw_parts(entries_ptr, len) }
    };
    register_smp_secondary_jit_page(
        &smp,
        vcpu_id as usize,
        pa,
        va,
        table_slot,
        entries,
        expected_hash,
        install_smc_epoch,
    )
}

/// Drain pending cross-core SMP JIT SMC invalidations onto secondary vCPU `vcpu_id`
/// and acknowledge its `jit_smc_ack_epoch` so slot recycling stays strictly ABA-free.
#[no_mangle]
pub extern "C" fn vm_smp_jit_sync_invalidations(vcpu_id: u32, generation: u32) -> u64 {
    let _worker_guard = crate::smp::ActiveWorkerGuard::enter();
    let Some(smp) = get_smp_machine_for_gen(generation) else {
        return 0;
    };
    let vid = vcpu_id as usize;
    if vid >= smp.num_vcpus {
        return 0;
    }
    let ram_base = smp.ram.base();
    let mut g = smp.vcpus[vid].lock().unwrap_or_else(|e| e.into_inner());
    g.cpu.sync_smp_jit_invalidations(&smp.shared, ram_base);
    let epoch = g.cpu.local_jit_smc_epoch;
    smp.shared.ack_jit_smc_epoch(vid, epoch);
    epoch
}

fn evict_smp_jit_page(smp: &kido_devices::SmpMachine, pa: u64) -> u64 {
    let ram_base = smp.ram.base();
    let Some(epoch) = smp.shared.record_jit_eviction(pa, ram_base) else {
        return 0;
    };
    let mut g = smp.vcpus[0].lock().unwrap_or_else(|e| e.into_inner());
    g.cpu.sync_smp_jit_invalidations(&smp.shared, ram_base);
    smp.shared.ack_jit_smc_epoch(0, g.cpu.local_jit_smc_epoch);
    epoch
}

/// Evict all code compiled for physical page `pa` so the host can reclaim its table slots.
/// Returns the SMC epoch every vCPU must acknowledge before those slots are cleared or reused,
/// or `0` if nothing was evicted (not an SMP VM, or a vCPU is too far behind; retry later).
#[no_mangle]
pub extern "C" fn vm_smp_jit_evict_page(pa: u64) -> u64 {
    try_with_state(0, |st| match st.machine {
        Some(ActiveMachine::Smp(ref smp)) => evict_smp_jit_page(smp, pa),
        _ => 0,
    })
}

/// Return `1` iff physical page `pa` is still JIT-active and was NOT invalidated or rebound
/// after `install_smc_epoch` (called by secondary workers BEFORE writing `wasmTable[slot]`).
#[no_mangle]
pub extern "C" fn vm_smp_jit_can_install_page(
    generation: u32,
    pa: u64,
    install_smc_epoch: u64,
) -> u32 {
    let _worker_guard = crate::smp::ActiveWorkerGuard::enter();
    let Some(smp) = get_smp_machine_for_gen(generation) else {
        return 0;
    };
    let pa_4k = pa & !JIT_PAGE_MASK;
    let active = smp
        .shared
        .pa_page_has_jit_code(pa_4k, JIT_CODE_PAGE_SHIFT, smp.ram.base());
    if !active {
        return 0;
    }
    if install_smc_epoch != 0 && smp.shared.pa_invalidated_since(pa_4k, install_smc_epoch) {
        return 0;
    }
    1
}

/// SMP JIT SMC epoch recorded when the most recent `vm_jit_register_compiled_page_entries`
/// committed (`>= 1` in SMP mode, `0` if unavailable or non-SMP).
#[no_mangle]
pub extern "C" fn vm_smp_jit_last_register_smc_epoch() -> u64 {
    try_with_state(0, |st| st.last_jit_register_smc_epoch)
}

/// Return `1` iff every vCPU has drained cross-core SMC invalidations through `min_smc_epoch`
/// (when non-zero) and every secondary worker has processed installs through `min_install_seq`
/// (when non-zero).
#[no_mangle]
pub extern "C" fn vm_smp_jit_all_vcpus_synced_smc_epoch(
    min_smc_epoch: u64,
    min_install_seq: u64,
) -> u32 {
    try_with_state(0, |st| match st.machine {
        Some(ActiveMachine::Smp(ref smp)) => {
            u32::from(smp.shared.all_vcpus_synced_jit_smc(min_smc_epoch, min_install_seq))
        }
        Some(ActiveMachine::Single(_)) => 1,
        None => 0,
    })
}

/// Increment and return the SMP Kirito broadcast install sequence number (`>= 1` in SMP)
/// so busy secondary workers yield cleanly to install newly compiled modules in microseconds.
#[no_mangle]
pub extern "C" fn vm_smp_jit_notify_posted() -> u64 {
    try_with_state(0, |st| match st.machine {
        Some(ActiveMachine::Smp(ref smp)) => {
            smp.shared
                .jit_install_posted_seq
                .fetch_add(1, Ordering::Release)
                + 1
        }
        _ => 0,
    })
}

/// Record that secondary vCPU `vcpu_id` has processed Kirito install messages up to `seq`.
#[no_mangle]
pub extern "C" fn vm_smp_jit_mark_installed(vcpu_id: u32, generation: u32, seq: u64) {
    let _worker_guard = crate::smp::ActiveWorkerGuard::enter();
    let Some(smp) = get_smp_machine_for_gen(generation) else {
        return;
    };
    let vid = vcpu_id as usize;
    if vid == 0 || vid >= smp.num_vcpus || seq == 0 {
        return;
    }
    let seen = &smp.shared.vcpus[vid].jit_install_seen_seq;
    if seen.load(Ordering::Relaxed) < seq {
        seen.fetch_max(seq, Ordering::AcqRel);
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
                {
                    let mut inv = smp
                        .shared
                        .jit_host_invalidations
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    while count < limit {
                        let Some((_, pa)) = inv.pop_front() else {
                            break;
                        };
                        unsafe { out_pa_ptr.add(count).write_unaligned(pa) };
                        count += 1;
                    }
                }
                if count > 0 {
                    let ram_base = smp.ram.base();
                    let mut g0 = smp.vcpus[0].lock().unwrap_or_else(|e| e.into_inner());
                    g0.cpu.sync_smp_jit_invalidations(&smp.shared, ram_base);
                    smp.shared.ack_jit_smc_epoch(0, g0.cpu.local_jit_smc_epoch);
                }
            }
            None => return 0,
        }
        count as i32
    })
}

/// Drain up to `max_pairs` `(pa, inv_epoch)` host invalidation pairs (`u64::MAX` = flush all)
/// interleaved as `[pa_0, inv_epoch_0, pa_1, inv_epoch_1, ...]` into `out_pairs_ptr`.
/// Each pair carries the exact monotonic 64-bit `inv_epoch` that triggered it so host JS
/// retires strictly records with `install_smc_epoch < inv_epoch` and quarantines slots
/// against `inv_epoch` with zero ring-overflow false positives.
///
/// # Safety
/// `out_pairs_ptr` must be valid for `max_pairs * 2` writable `u64` elements when `max_pairs > 0`.
#[no_mangle]
pub unsafe extern "C" fn vm_jit_poll_invalidations_with_epochs(
    out_pairs_ptr: *mut u64,
    max_pairs: u32,
) -> i32 {
    if max_pairs == 0 {
        return 0;
    }
    if out_pairs_ptr.is_null() {
        return -1;
    }
    let Some(byte_len) = (max_pairs as usize).checked_mul(16) else {
        return -1;
    };
    if (out_pairs_ptr as usize).checked_add(byte_len).is_none() {
        return -1;
    }
    try_with_state(-1, |st| {
        let limit = max_pairs as usize;
        let mut count = 0usize;
        match st.machine {
            Some(ActiveMachine::Single(ref mut machine)) => {
                while count < limit {
                    let Some(pa) = machine.cpu.jit_invalidations.pop_front() else {
                        break;
                    };
                    unsafe {
                        out_pairs_ptr.add(count * 2).write_unaligned(pa);
                        out_pairs_ptr.add(count * 2 + 1).write_unaligned(0);
                    }
                    count += 1;
                }
            }
            Some(ActiveMachine::Smp(ref smp)) => {
                {
                    let mut inv = smp
                        .shared
                        .jit_host_invalidations
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    while count < limit {
                        let Some((inv_epoch, pa)) = inv.pop_front() else {
                            break;
                        };
                        unsafe {
                            out_pairs_ptr.add(count * 2).write_unaligned(pa);
                            out_pairs_ptr.add(count * 2 + 1).write_unaligned(inv_epoch);
                        }
                        count += 1;
                    }
                }
                if count > 0 {
                    let ram_base = smp.ram.base();
                    let mut g0 = smp.vcpus[0].lock().unwrap_or_else(|e| e.into_inner());
                    g0.cpu.sync_smp_jit_invalidations(&smp.shared, ram_base);
                    smp.shared.ack_jit_smc_epoch(0, g0.cpu.local_jit_smc_epoch);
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
                smp.shared.jit_smc_epoch.load(Ordering::Relaxed),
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
pub extern "C" fn vm_jit_probe_slot(table_slot: u32, state_ptr: usize, pc_off: u32) -> u32 {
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

    fn write_smp_insn_atomic(ram: &kido_devices::memory::GuestRam, pa: u64, insn: u32) {
        use std::sync::atomic::AtomicU32;
        let off = (pa - ram.base()) as usize;
        assert_eq!(off & 3, 0);
        assert!(off + 4 <= ram.len());
        // SAFETY: `off` is 4-byte aligned and in bounds of the pinned `GuestRam` backing.
        unsafe {
            AtomicU32::from_ptr(ram.raw_ptr().add(off) as *mut u32)
                .store(insn, Ordering::Release);
        }
    }

    #[test]
    fn smp_jit_primary_install_rejects_ram_mutation_during_protect_pa_shootdown() {
        use kido_devices::SmpMachine;
        use std::sync::Arc;

        let mut smp_inner = SmpMachine::new(2, 256 * 1024, 0).expect("smp machine");
        let ram_base = smp_inner.ram.base();
        let pa_4k = ram_base + 0x10000;
        let va_4k = pa_4k;

        // Seed initial ARM64 instructions (`mov x0, #1; ret`) and capture expected hash.
        let orig_insns: [u32; 2] = [0xD280_0020, 0xD65F_03C0];
        let mut orig_bytes = [0u8; 8];
        orig_bytes[0..4].copy_from_slice(&orig_insns[0].to_le_bytes());
        orig_bytes[4..8].copy_from_slice(&orig_insns[1].to_le_bytes());
        smp_inner.ram.write_slice(pa_4k, &orig_bytes).unwrap();
        let smp = Arc::new(smp_inner);
        let expected_hash =
            hash_smp_code_page(&smp.ram, pa_4k, smp_va_uses_16k_granule(&smp, va_4k));
        assert_ne!(expected_hash, 0);

        smp.shared.init_jit_for_ram(smp.ram.len());
        {
            let mut g0 = smp.vcpus[0].lock().unwrap();
            g0.cpu.init_jit_for_ram(smp.ram.len(), 4);
            g0.cpu.local_jit_smc_epoch = smp.shared.jit_smc_epoch.load(Ordering::Acquire);
        }

        // Case 1: Peer vCPU 1 mutates guest RAM via an unprotected TLB entry DURING
        // ProtectPa shootdown (after the initial pre-check passed, before acking ProtectPa).
        let ep_before = smp.shared.enter_running(1);
        let smp_peer = Arc::clone(&smp);
        let peer = std::thread::spawn(move || {
            while smp_peer.shared.tlb_global_epoch.load(Ordering::Acquire) == ep_before {
                std::thread::yield_now();
            }
            let target_ep = smp_peer.shared.tlb_global_epoch.load(Ordering::Acquire);
            // Mutate guest RAM (`mov x0, #2`) before acknowledging ProtectPa.
            write_smp_insn_atomic(&smp_peer.ram, pa_4k, 0xD280_0040);
            smp_peer.shared.vcpus[1]
                .tlb_ack_epoch
                .store(target_ep, Ordering::Release);
        });

        let (rc, _) = register_smp_primary_jit_page(&smp, pa_4k, va_4k, 77, &[0], expected_hash)
            .expect("registration must return status code");
        peer.join().unwrap();
        smp.shared.leave_running(1);

        assert_eq!(
            rc, -2,
            "stale compiled page must be rejected when RAM mutates during ProtectPa shootdown"
        );
        assert!(
            !smp.shared
                .pa_page_has_jit_code(pa_4k, JIT_CODE_PAGE_SHIFT, ram_base),
            "rejected first install must roll back shared jit_code_bitmap"
        );
        {
            let g0 = smp.vcpus[0].lock().unwrap();
            let p4k = ((pa_4k - ram_base) >> JIT_CODE_PAGE_SHIFT) as usize;
            assert_eq!(
                g0.cpu.jit_page_slots[p4k], 0,
                "vCPU 0 must never install a rejected JIT table slot"
            );
        }
        // Re-enqueueing the updated page must still be allowed (jit_queued_bitmap rolled back).
        assert!(smp.shared.enqueue_jit_compile(pa_4k, va_4k, 0, ram_base));
        assert_eq!(smp.shared.jit_compile_queue.lock().unwrap().len(), 1);
    }

    #[test]
    fn smp_jit_primary_install_rejects_smc_invalidation_during_shootdown_even_without_hash() {
        use kido_devices::SmpMachine;
        use std::sync::Arc;

        let mut smp_inner = SmpMachine::new(2, 256 * 1024, 0).expect("smp machine");
        let ram_base = smp_inner.ram.base();
        let pa_4k = ram_base + 0x14000;
        let va_4k = pa_4k;

        let orig_insn: u32 = 0xD503_201F; // NOP
        smp_inner
            .ram
            .write_slice(pa_4k, &orig_insn.to_le_bytes())
            .unwrap();
        let smp = Arc::new(smp_inner);
        smp.shared.init_jit_for_ram(smp.ram.len());
        {
            let mut g0 = smp.vcpus[0].lock().unwrap();
            g0.cpu.init_jit_for_ram(smp.ram.len(), 4);
            g0.cpu.local_jit_smc_epoch = smp.shared.jit_smc_epoch.load(Ordering::Acquire);
        }

        // Peer traps SMC during ProtectPa shootdown (clearing jit_code_bitmap and bumping
        // jit_smc_epoch) while keeping identical RAM bytes (ABA / expected_hash = 0).
        let ep_before = smp.shared.enter_running(1);
        let smp_peer = Arc::clone(&smp);
        let peer = std::thread::spawn(move || {
            while smp_peer.shared.tlb_global_epoch.load(Ordering::Acquire) == ep_before {
                std::thread::yield_now();
            }
            let target_ep = smp_peer.shared.tlb_global_epoch.load(Ordering::Acquire);
            assert!(smp_peer.shared.invalidate_jit_pa(pa_4k, ram_base));
            smp_peer.shared.vcpus[1]
                .tlb_ack_epoch
                .store(target_ep, Ordering::Release);
        });

        let (rc, _) = register_smp_primary_jit_page(&smp, pa_4k, va_4k, 88, &[0], 0)
            .expect("registration must return status code");
        peer.join().unwrap();
        smp.shared.leave_running(1);

        assert_eq!(
            rc, -2,
            "SMC invalidation consumed during shootdown must reject stale install"
        );
        assert!(!smp
            .shared
            .pa_page_has_jit_code(pa_4k, JIT_CODE_PAGE_SHIFT, ram_base));
        let g0 = smp.vcpus[0].lock().unwrap();
        let p4k = ((pa_4k - ram_base) >> JIT_CODE_PAGE_SHIFT) as usize;
        assert_eq!(
            g0.cpu.jit_page_slots[p4k], 0,
            "vCPU 0 must not overwrite consumed SMC invalidation with a stale slot"
        );
        assert_eq!(
            g0.cpu.local_jit_smc_epoch,
            smp.shared.jit_smc_epoch.load(Ordering::Acquire)
        );
    }

    #[test]
    fn smp_jit_secondary_install_rejects_pre_commit_ram_mutation_and_smc_invalidation() {
        use kido_devices::SmpMachine;
        use std::sync::atomic::AtomicBool;
        use std::sync::Arc;

        let mut smp_inner = SmpMachine::new(2, 256 * 1024, 0).expect("smp machine");
        let ram_base = smp_inner.ram.base();
        let pa_4k = ram_base + 0x18000;
        let va_4k = pa_4k;

        let orig_insn: u32 = 0xD280_0020; // mov x0, #1
        smp_inner
            .ram
            .write_slice(pa_4k, &orig_insn.to_le_bytes())
            .unwrap();
        let smp = Arc::new(smp_inner);
        let expected_hash =
            hash_smp_code_page(&smp.ram, pa_4k, smp_va_uses_16k_granule(&smp, va_4k));
        smp.shared.init_jit_for_ram(smp.ram.len());
        {
            let mut g0 = smp.vcpus[0].lock().unwrap();
            g0.cpu.init_jit_for_ram(smp.ram.len(), 4);
            g0.cpu.local_jit_smc_epoch = smp.shared.jit_smc_epoch.load(Ordering::Acquire);
            let mut g1 = smp.vcpus[1].lock().unwrap();
            g1.cpu.init_jit_for_ram(smp.ram.len(), 4);
            g1.cpu.local_jit_smc_epoch = smp.shared.jit_smc_epoch.load(Ordering::Acquire);
        }

        // First install cleanly on vCPU 0.
        let (rc0, reg_epoch) =
            register_smp_primary_jit_page(&smp, pa_4k, va_4k, 99, &[0], expected_hash).unwrap();
        assert_eq!(rc0, 0);

        // Hold vCPU 1's lock so secondary registration passes the initial fast pre-check,
        // then mutate guest RAM and fire SMC invalidation BEFORE releasing vCPU 1's lock.
        let vcpu1_guard = smp.vcpus[1].lock().unwrap();
        let started = Arc::new(AtomicBool::new(false));
        let smp_sec = Arc::clone(&smp);
        let started_sec = Arc::clone(&started);
        let handle = std::thread::spawn(move || {
            started_sec.store(true, Ordering::Release);
            register_smp_secondary_jit_page(
                &smp_sec,
                1,
                pa_4k,
                va_4k,
                99,
                &[0],
                expected_hash,
                reg_epoch,
            )
        });
        while !started.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        std::thread::sleep(std::time::Duration::from_millis(5));

        write_smp_insn_atomic(&smp.ram, pa_4k, 0xD280_0060); // mov x0, #3
        assert!(smp.shared.invalidate_jit_pa(pa_4k, ram_base));
        drop(vcpu1_guard);

        let rc = handle.join().unwrap();
        assert_eq!(
            rc, -2,
            "secondary vCPU install must reject stale slot after pre-commit SMC invalidation"
        );
        let g1 = smp.vcpus[1].lock().unwrap();
        let p4k = ((pa_4k - ram_base) >> JIT_CODE_PAGE_SHIFT) as usize;
        assert_eq!(
            g1.cpu.jit_page_slots[p4k], 0,
            "secondary vCPU must never install a stale JIT slot after sync consumes SMC"
        );
        assert!(!g1.cpu.pa_page_has_jit_code(pa_4k, JIT_CODE_PAGE_SHIFT, ram_base));
    }

    #[test]
    fn smp_jit_ffi_compile_and_register_rejects_mid_compile_mutation_and_installs_clean_page() {
        use kido_devices::SmpMachine;
        use std::sync::Arc;

        let mut smp_inner = SmpMachine::new(2, 256 * 1024, 0).expect("smp machine");
        let ram_base = smp_inner.ram.base();
        let pa_4k = ram_base + 0x1C000;
        let va_4k = pa_4k;

        // `mov x0, #42; ret`
        let insns_v1: [u32; 2] = [0xD280_0540, 0xD65F_03C0];
        let mut bytes_v1 = [0u8; 8];
        bytes_v1[0..4].copy_from_slice(&insns_v1[0].to_le_bytes());
        bytes_v1[4..8].copy_from_slice(&insns_v1[1].to_le_bytes());
        smp_inner.ram.write_slice(pa_4k, &bytes_v1).unwrap();

        let smp = Arc::new(smp_inner);
        try_with_state((), |st| {
            st.machine = Some(ActiveMachine::Smp(Arc::clone(&smp)));
        });
        assert_eq!(vm_jit_init(100, 64, 4), 0);

        let entry_off = 0u32;
        let wasm_len = unsafe { vm_kirito_compile_page(pa_4k, va_4k, &entry_off, 1, 1, 0) };
        assert!(wasm_len > 0, "expected valid compiled Wasm output");
        let stale_hash = vm_kirito_page_hash();
        assert_ne!(stale_hash, 0);

        // Simulate guest RAM mutation mid-compile (`mov x0, #99`) before registering.
        write_smp_insn_atomic(&smp.ram, pa_4k, 0xD280_0C60);
        let rc_stale = unsafe {
            vm_jit_register_compiled_page_entries(pa_4k, va_4k, 100, &entry_off, 1, stale_hash)
        };
        assert_eq!(
            rc_stale, -2,
            "FFI registration must reject stale hash after mid-compile RAM mutation"
        );
        assert!(!smp
            .shared
            .pa_page_has_jit_code(pa_4k, JIT_CODE_PAGE_SHIFT, ram_base));

        // Recompiling against the mutated RAM and registering with the fresh hash must succeed.
        let wasm_len_fresh = unsafe { vm_kirito_compile_page(pa_4k, va_4k, &entry_off, 1, 1, 0) };
        assert!(wasm_len_fresh > 0);
        let fresh_hash = vm_kirito_page_hash();
        assert_ne!(fresh_hash, stale_hash);
        let rc_fresh = unsafe {
            vm_jit_register_compiled_page_entries(pa_4k, va_4k, 101, &entry_off, 1, fresh_hash)
        };
        assert_eq!(rc_fresh, 0, "fresh compiled page must register cleanly");
        assert!(smp
            .shared
            .pa_page_has_jit_code(pa_4k, JIT_CODE_PAGE_SHIFT, ram_base));

        // Clean up thread-local machine state.
        try_with_state((), |st| {
            st.machine = None;
        });
    }

    #[test]
    fn smp_4k_ic_verify_preserves_code_page_when_sibling_4k_dma_mutates() {
        use kido_devices::SmpMachine;
        use std::sync::Arc;

        let mut smp_inner = SmpMachine::new(2, 256 * 1024, 0).expect("smp machine");
        let ram_base = smp_inner.ram.base();
        let pa_code_4k = ram_base + 0x20000; // aligned 16K base
        let pa_sibling_4k = pa_code_4k + 0x1000; // adjacent 4K data page inside same 16K frame
        let va_4k = pa_code_4k;

        // Seed `mov x0, #7; ret` in `pa_code_4k` and data in `pa_sibling_4k`.
        let insns: [u32; 2] = [0xD280_00E0, 0xD65F_03C0];
        let mut bytes = [0u8; 8];
        bytes[0..4].copy_from_slice(&insns[0].to_le_bytes());
        bytes[4..8].copy_from_slice(&insns[1].to_le_bytes());
        smp_inner.ram.write_slice(pa_code_4k, &bytes).unwrap();
        smp_inner
            .ram
            .write_slice(pa_sibling_4k, &0x1122_3344u32.to_le_bytes())
            .unwrap();

        let smp = Arc::new(smp_inner);
        smp.shared.init_jit_for_ram(smp.ram.len());
        {
            let mut g0 = smp.vcpus[0].lock().unwrap();
            g0.cpu.init_jit_for_ram(smp.ram.len(), 4);
            g0.cpu.local_jit_smc_epoch = smp.shared.jit_smc_epoch.load(Ordering::Acquire);
        }

        // Register a 4 KiB SMP code page (bit 0 of tagged hash == 0).
        let hash_4k = hash_smp_code_page(&smp.ram, pa_code_4k, false);
        assert_ne!(hash_4k, 0);
        assert_eq!(hash_4k & 1, 0, "4 KiB SMP hash must clear granule tag bit 0");
        assert_eq!(
            register_smp_primary_jit_page(&smp, pa_code_4k, va_4k, 55, &[0], hash_4k)
                .unwrap()
                .0,
            0
        );

        // Mutate the adjacent 4 KiB sibling via DMA and run `verify_ic_all` (IC IALLUIS).
        write_smp_insn_atomic(&smp.ram, pa_sibling_4k, 0xDEAD_BEEF);
        smp.ram.commit_dma_write(pa_sibling_4k, 4);
        {
            let mut g0 = smp.vcpus[0].lock().unwrap();
            let kido_devices::smp::SmpVcpuSlot { cpu, bus } = &mut *g0;
            cpu.verify_ic_all(bus);
            let p4k = ((pa_code_4k - ram_base) >> JIT_CODE_PAGE_SHIFT) as usize;
            assert_eq!(
                cpu.jit_page_slots[p4k], 55,
                "4 KiB SMP code page must survive IC IALLU when only sibling 4 KiB page changed"
            );
        }

        // Mutating the 4 KiB code page itself via DMA must invalidate it on `verify_ic_all`.
        write_smp_insn_atomic(&smp.ram, pa_code_4k, 0xD280_0100);
        smp.ram.commit_dma_write(pa_code_4k, 4);
        {
            let mut g0 = smp.vcpus[0].lock().unwrap();
            let kido_devices::smp::SmpVcpuSlot { cpu, bus } = &mut *g0;
            cpu.verify_ic_all(bus);
            let p4k = ((pa_code_4k - ram_base) >> JIT_CODE_PAGE_SHIFT) as usize;
            assert_eq!(
                cpu.jit_page_slots[p4k], 0,
                "4 KiB SMP code page must invalidate on IC IALLU when its own RAM changed"
            );
        }
    }

    #[test]
    fn smp_jit_secondary_rejects_aba_recompiled_install_and_gates_slot_recycle() {
        use kido_devices::SmpMachine;
        use std::sync::Arc;

        let mut smp_inner = SmpMachine::new(2, 256 * 1024, 0).expect("smp machine");
        let ram_base = smp_inner.ram.base();
        let pa_4k = ram_base + 0x24000;
        let va_4k = pa_4k;

        let insns: [u32; 2] = [0xD280_0020, 0xD65F_03C0];
        let mut bytes = [0u8; 8];
        bytes[0..4].copy_from_slice(&insns[0].to_le_bytes());
        bytes[4..8].copy_from_slice(&insns[1].to_le_bytes());
        smp_inner.ram.write_slice(pa_4k, &bytes).unwrap();

        let smp = Arc::new(smp_inner);
        smp.shared.init_jit_for_ram(smp.ram.len());
        let init_ep = smp.shared.jit_smc_epoch.load(Ordering::Acquire);
        for (vid, vslot) in smp.vcpus.iter().enumerate() {
            let mut g = vslot.lock().unwrap();
            g.cpu.init_jit_for_ram(smp.ram.len(), 4);
            g.cpu.local_jit_smc_epoch = init_ep;
            smp.shared.ack_jit_smc_epoch(vid, init_ep);
        }

        let hash_h = hash_smp_code_page(&smp.ram, pa_4k, false);
        // 1. Compile and register PA at slot 90 (generation epoch_1).
        let (rc1, ep1) =
            register_smp_primary_jit_page(&smp, pa_4k, va_4k, 90, &[0], hash_h).unwrap();
        assert_eq!(rc1, 0);
        assert!(ep1 >= 1);
        let seq1 = smp
            .shared
            .jit_install_posted_seq
            .fetch_add(1, Ordering::Release)
            + 1;

        // 2. SMC-invalidate PA at epoch_2, then recompile identical bytes into slot 91.
        assert!(smp.shared.invalidate_jit_pa(pa_4k, ram_base));
        let inv_ep = smp.shared.jit_smc_epoch.load(Ordering::Acquire);
        assert!(inv_ep > ep1);
        let (rc2, ep2) =
            register_smp_primary_jit_page(&smp, pa_4k, va_4k, 91, &[0], hash_h).unwrap();
        assert_eq!(rc2, 0);
        assert_eq!(ep2, inv_ep);

        // Slot 90 must NOT be recyclable until vCPU 1 drains `inv_ep` and processes `seq1`.
        assert!(
            !smp.shared.all_vcpus_synced_jit_smc(inv_ep, seq1),
            "slot 90 must remain quarantined while vCPU 1 lags SMC epoch and install seq"
        );

        // 3. Delayed secondary install for stale slot 90 (identical RAM hash!) must be rejected.
        let rc_stale =
            register_smp_secondary_jit_page(&smp, 1, pa_4k, va_4k, 90, &[0], hash_h, ep1);
        assert_eq!(
            rc_stale, -2,
            "delayed secondary install from pre-SMC epoch must be rejected even on identical hash"
        );
        // Rejected install still drained `inv_ep` on vCPU 1, but `seq1` is not marked seen yet.
        assert!(smp.shared.all_vcpus_synced_jit_smc(inv_ep, 0));
        assert!(!smp.shared.all_vcpus_synced_jit_smc(inv_ep, seq1));

        // Marking `seq1` processed releases slot 90 from quarantine.
        smp.shared.vcpus[1]
            .jit_install_seen_seq
            .store(seq1, Ordering::Release);
        assert!(smp.shared.all_vcpus_synced_jit_smc(inv_ep, seq1));

        // 4. Fresh secondary install for slot 91 (post-SMC epoch `ep2`) succeeds cleanly.
        let rc_fresh =
            register_smp_secondary_jit_page(&smp, 1, pa_4k, va_4k, 91, &[0], hash_h, ep2);
        assert_eq!(rc_fresh, 0);
        let g1 = smp.vcpus[1].lock().unwrap();
        let p4k = ((pa_4k - ram_base) >> JIT_CODE_PAGE_SHIFT) as usize;
        assert_eq!(g1.cpu.jit_page_slots[p4k], 91);
    }

    #[test]
    fn smp_jit_cross_half_rebind_invalidates_secondary_without_smc_thrash() {
        use kido_devices::SmpMachine;
        use std::sync::Arc;

        let mut smp_inner = SmpMachine::new(2, 256 * 1024, 0).expect("smp machine");
        let ram_base = smp_inner.ram.base();
        let pa_4k = ram_base + 0x28000;
        let user_va = 0x0000_0001_0002_8000u64;
        let kern_va = 0xFFFF_FE00_0002_8000u64;

        let insns: [u32; 2] = [0xD280_00E0, 0xD65F_03C0];
        let mut bytes = [0u8; 8];
        bytes[0..4].copy_from_slice(&insns[0].to_le_bytes());
        bytes[4..8].copy_from_slice(&insns[1].to_le_bytes());
        smp_inner.ram.write_slice(pa_4k, &bytes).unwrap();

        let smp = Arc::new(smp_inner);
        smp.shared.init_jit_for_ram(smp.ram.len());
        // Position epoch at u32::MAX so the cross-half rebind crosses the 32-bit boundary cleanly!
        let boundary = u32::MAX as u64;
        smp.shared.jit_smc_epoch.store(boundary, Ordering::Release);
        for (vid, vslot) in smp.vcpus.iter().enumerate() {
            let mut g = vslot.lock().unwrap();
            g.cpu.init_jit_for_ram(smp.ram.len(), 4);
            g.cpu.local_jit_smc_epoch = boundary;
            smp.shared.vcpus[vid]
                .jit_smc_ack_epoch
                .store(boundary, Ordering::Release);
        }

        let hash_4k = hash_smp_code_page(&smp.ram, pa_4k, false);
        let (rc_u0, ep_u) =
            register_smp_primary_jit_page(&smp, pa_4k, user_va, 120, &[0], hash_4k).unwrap();
        assert_eq!(rc_u0, 0);
        assert_eq!(ep_u, boundary);
        assert_eq!(
            register_smp_secondary_jit_page(&smp, 1, pa_4k, user_va, 120, &[0], hash_4k, ep_u),
            0
        );

        let sec_ep_before = smp.vcpus[1].lock().unwrap().cpu.jit_epoch;
        // Rebind same physical page into kernel VA half: crosses 2^32 without wrapping to 0.
        let (rc_k0, ep_k) =
            register_smp_primary_jit_page(&smp, pa_4k, kern_va, 121, &[0], hash_4k).unwrap();
        assert_eq!(rc_k0, 0);
        assert_eq!(ep_k, boundary + 1);
        assert!(
            smp.shared.pa_invalidated_since(pa_4k, boundary),
            "old user-half install epoch must be marked invalidated past 2^32 boundary"
        );
        assert!(
            !smp.shared.pa_invalidated_since(pa_4k, ep_k),
            "new kernel-half install epoch must remain valid"
        );
        assert!(
            !smp.shared.all_vcpus_synced_jit_smc(ep_k, 0),
            "rebind must block recycling while vCPU 1 lags behind ep_k"
        );
        assert!(
            smp.shared
                .pa_page_has_jit_code(pa_4k, JIT_CODE_PAGE_SHIFT, ram_base),
            "cross-half rebind must preserve shared jit_code_bitmap write protection"
        );
        // Host invalidation queue must also contain `(ep_k, pa_4k)` so aborted rebinds still retire old slots.
        {
            let inv = smp.shared.jit_host_invalidations.lock().unwrap();
            assert_eq!(inv.back().copied(), Some((ep_k, pa_4k)));
        }

        // Secondary vCPU draining rebind invalidation drops slot 120 and bumps jit_epoch
        // without incrementing SMC thrash count.
        {
            let mut g1 = smp.vcpus[1].lock().unwrap();
            g1.cpu.sync_smp_jit_invalidations(&smp.shared, ram_base);
            smp.shared.ack_jit_smc_epoch(1, g1.cpu.local_jit_smc_epoch);
            let p4k = ((pa_4k - ram_base) >> JIT_CODE_PAGE_SHIFT) as usize;
            assert_eq!(g1.cpu.jit_page_slots[p4k], 0);
            assert_ne!(g1.cpu.jit_epoch, sec_ep_before);
            assert_eq!(g1.cpu.jit_smc_counts[p4k], 0);
        }
        assert!(smp.shared.all_vcpus_synced_jit_smc(ep_k, 0));
        assert_eq!(
            register_smp_secondary_jit_page(&smp, 1, pa_4k, kern_va, 121, &[0], hash_4k, ep_k),
            0
        );
    }

    #[test]
    fn smp_jit_evicted_page_rejects_stale_install_and_recompiles_without_smc_thrash() {
        use kido_devices::SmpMachine;

        let mut smp = SmpMachine::new(2, 256 * 1024, 0).expect("smp machine");
        let ram_base = smp.ram.base();
        let pa = ram_base + 0x2C000;
        let p4k = ((pa - ram_base) >> JIT_CODE_PAGE_SHIFT) as usize;
        smp.ram.write_slice(pa, &0xD65F_03C0u32.to_le_bytes()).unwrap();
        smp.shared.init_jit_for_ram(smp.ram.len());
        for vslot in &smp.vcpus {
            vslot.lock().unwrap().cpu.init_jit_for_ram(smp.ram.len(), 4);
        }
        let hash = hash_smp_code_page(&smp.ram, pa, false);

        for round in 0..20u32 {
            let slot = 200 + round;
            let (rc, install_ep) =
                register_smp_primary_jit_page(&smp, pa, pa, slot, &[0], hash).unwrap();
            assert_eq!(rc, 0, "round {round}: evicted page must stay compilable");

            let evict_ep = evict_smp_jit_page(&smp, pa);
            assert!(evict_ep > install_ep);
            assert_eq!(smp.vcpus[0].lock().unwrap().cpu.jit_page_slots[p4k], 0);
            assert!(
                !smp.shared.all_vcpus_synced_jit_smc(evict_ep, 0),
                "slot must stay quarantined until vCPU 1 acknowledges the eviction"
            );
            assert_eq!(
                register_smp_secondary_jit_page(&smp, 1, pa, pa, slot, &[0], hash, install_ep),
                -2,
                "install posted before the eviction must not resurrect the slot"
            );
            assert!(smp.shared.all_vcpus_synced_jit_smc(evict_ep, 0));
        }
        assert_eq!(
            smp.shared.jit_smc_counts.get().unwrap()[p4k].load(Ordering::Relaxed),
            0
        );
        assert_eq!(evict_smp_jit_page(&smp, ram_base - 0x1000), 0);
    }

    #[test]
    fn kirito_snapshot_page_captures_4k_and_16k_header_and_rejects_short_buffer() {
        use kido_devices::SmpMachine;
        use std::sync::Arc;

        let mut smp_inner = SmpMachine::new(2, 256 * 1024, 0).expect("smp machine");
        let ram_base = smp_inner.ram.base();
        let pa_16k = ram_base + 0x20000;
        let va_16k = pa_16k;
        smp_inner
            .ram
            .write_slice(pa_16k, &0xD280_0540u32.to_le_bytes())
            .unwrap();
        smp_inner
            .ram
            .write_slice(pa_16k + 0x1000, &0xD65F_03C0u32.to_le_bytes())
            .unwrap();

        let smp = Arc::new(smp_inner);
        try_with_state((), |st| {
            st.machine = Some(ActiveMachine::Smp(Arc::clone(&smp)));
        });
        assert_eq!(vm_jit_init(100, 64, 4), 0);

        let mut small = [0u8; 256];
        let err_rc = unsafe {
            vm_kirito_snapshot_page(pa_16k, va_16k, 1, small.as_mut_ptr(), small.len() as u32)
        };
        assert_eq!(err_rc, -1, "buffer smaller than header + 4 KiB must fail");

        let mut out = [0u8; KIRITO_SNAPSHOT_HEADER_BYTES + KIRITO_REGION_16K_SIZE];
        // Default TCR_EL1 uses 4 KiB granule -> captures 4096 bytes.
        let len_4k = unsafe {
            vm_kirito_snapshot_page(pa_16k, va_16k, 1, out.as_mut_ptr(), out.len() as u32)
        };
        assert_eq!(len_4k, JIT_CODE_PAGE_SIZE as i32);
        let hdr_len = u32::from_le_bytes(out[0..4].try_into().unwrap());
        let hdr_flags = u32::from_le_bytes(out[4..8].try_into().unwrap());
        assert_eq!(hdr_len, JIT_CODE_PAGE_SIZE as u32);
        assert_ne!(hdr_flags & KIRITO_FLAG_SMP, 0);
        assert_eq!(hdr_flags & KIRITO_FLAG_ALLOW_16K_REGION, 0);
        assert_eq!(
            u32::from_le_bytes(out[16..20].try_into().unwrap()),
            0xD280_0540
        );

        // Configure TG0 = 16 KiB (bits [15:14] = 0b10) -> captures full 16 KiB aligned region.
        {
            let mut g0 = smp.vcpus[0].lock().unwrap();
            g0.cpu.sys.tcr_el1 = 2 << 14;
        }
        let len_16k = unsafe {
            vm_kirito_snapshot_page(pa_16k, va_16k, 1, out.as_mut_ptr(), out.len() as u32)
        };
        assert_eq!(len_16k, KIRITO_REGION_16K_SIZE as i32);
        let hdr_flags_16k = u32::from_le_bytes(out[4..8].try_into().unwrap());
        assert_ne!(hdr_flags_16k & KIRITO_FLAG_TG_16K, 0);
        assert_ne!(hdr_flags_16k & KIRITO_FLAG_ALLOW_16K_REGION, 0);
        assert_eq!(
            u32::from_le_bytes(
                out[KIRITO_SNAPSHOT_HEADER_BYTES + 0x1000..KIRITO_SNAPSHOT_HEADER_BYTES + 0x1004]
                    .try_into()
                    .unwrap()
            ),
            0xD65F_03C0
        );

        // Compiling the captured snapshot produces the exact same page_hash as inline compile.
        let compiled = compile_code_snapshot(&SnapshotCompileRequest {
            pa: pa_16k,
            va: va_16k,
            code: &out[KIRITO_SNAPSHOT_HEADER_BYTES..KIRITO_SNAPSHOT_HEADER_BYTES + KIRITO_REGION_16K_SIZE],
            extra_entries: &[0],
            flags: hdr_flags_16k,
            features: vm_kirito_get_features(),
            shared_memory_max_pages: 0,
        })
        .expect("snapshot compile");
        assert!(compiled.used_16k_region);
        assert_eq!(
            compiled.page_hash,
            hash_smp_code_page(&smp.ram, pa_16k, true)
        );
        assert_eq!(vm_kirito_abi_version(), KIRITO_ABI_VERSION);

        // Null entries_ptr with non-zero entries_len must be rejected.
        let bad_reg = unsafe {
            vm_jit_register_compiled_page_entries(pa_16k, va_16k, 100, std::ptr::null(), 1, 0)
        };
        assert_eq!(bad_reg, -1);

        try_with_state((), |st| {
            st.machine = None;
        });
    }
}
