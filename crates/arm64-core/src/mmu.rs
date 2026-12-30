use crate::cpu::{Cpu, PSTATE_PAN};
use crate::exception::{self, ExceptionClass};
use crate::jit_abi::{
    FastTlbEntry, FAST_TLB_FLAG_HAS_JIT_CODE, FAST_TLB_GEN_MASK, FAST_TLB_PERM_PAN_OK,
};
use crate::SystemBus;

#[cfg(target_pointer_width = "64")]
pub const TLB_SIZE: usize = 4096;
#[cfg(not(target_pointer_width = "64"))]
pub const TLB_SIZE: usize = 2048;
pub const TLB_MASK: usize = TLB_SIZE - 1;

pub const PERM_EL1_R: u8 = 1 << 0;
pub const PERM_EL1_W: u8 = 1 << 1;
pub const PERM_EL1_X: u8 = 1 << 2;
pub const PERM_EL0_R: u8 = 1 << 3;
pub const PERM_EL0_W: u8 = 1 << 4;
pub const PERM_EL0_X: u8 = 1 << 5;
pub const PERM_PAN_BLOCK: u8 = 1 << 6;

/// Cold auxiliary TLB metadata paired 1:1 with `FastTlbEntry`.
/// Never touched on fast RAM hits; consulted on MMIO hits, TLBI, ASID switches, and misses.
#[derive(Clone, Copy)]
pub struct TlbAux {
    pub va_page: u64,
    pub pa_page: u64,
    pub ram_off: usize,
    pub gen: u32,
    pub asid: u16,
    pub perms: u8,
    pub global: bool,
    pub block_shift: u8,
}

impl TlbAux {
    pub const fn empty() -> Self {
        Self {
            va_page: u64::MAX,
            pa_page: 0,
            ram_off: usize::MAX,
            gen: 0,
            asid: 0,
            perms: 0,
            global: false,
            block_shift: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccessType {
    Read,
    Write,
    Exec,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalkResult {
    pub pa: u64,
    pub perms: u8,
    pub global: bool,
    pub attr_indx: u8,
    pub sh: u8,
    pub block_shift: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalkFault {
    pub fsc: u32,
}

/// Compute the active TLB granule shift (`12` = 4 KiB, `14` = 16 KiB, `16` = 64 KiB)
/// from `TCR_EL1`. When both `TTBR0` and `TTBR1` use 16 KiB (XNU), returns `14`.
#[inline]
pub const fn compute_tlb_page_shift(tcr: u64) -> u32 {
    let tg0 = (tcr >> 14) & 3;
    let tg1 = (tcr >> 30) & 3;
    let s0 = match tg0 {
        0b00 => 12u32,
        0b10 => 14u32,
        0b01 => 16u32,
        _ => 12u32,
    };
    let s1 = match tg1 {
        0b10 => 12u32,
        0b01 => 14u32,
        0b11 => 16u32,
        _ => 12u32,
    };
    let epd0 = ((tcr >> 7) & 1) != 0;
    let epd1 = ((tcr >> 23) & 1) != 0;
    if epd0 && !epd1 {
        s1
    } else if (epd1 && !epd0) || s0 <= s1 {
        s0
    } else {
        s1
    }
}

#[inline(always)]
fn req_perm_bit(el: u8, access: AccessType) -> u8 {
    match (el, access) {
        (0, AccessType::Read) => PERM_EL0_R,
        (0, AccessType::Write) => PERM_EL0_W,
        (0, AccessType::Exec) => PERM_EL0_X,
        (_, AccessType::Read) => PERM_EL1_R,
        (_, AccessType::Write) => PERM_EL1_W,
        (_, AccessType::Exec) => PERM_EL1_X,
    }
}

/// Encode `WalkResult::perms` into the 7-bit permission field stored in `FastTlbEntry::meta`.
/// Bit 6 is inverted to `FAST_TLB_PERM_PAN_OK` (1 when kernel-only, 0 when EL0-accessible)
/// so one `(meta & mask) == expected` check enforces `tlb_gen`, EL, R/W, PAN, and `!has_jit_code`.
#[inline(always)]
pub const fn encode_fast_tlb_perms(perms: u8) -> u32 {
    let base = (perms & 0x3F) as u32;
    let pan_ok = if (perms & PERM_PAN_BLOCK) == 0 {
        FAST_TLB_PERM_PAN_OK as u32
    } else {
        0
    };
    base | pan_ok
}

/// Required `FastTlbEntry::meta` permission bits for `(el, access, pan_active)`.
#[inline(always)]
pub const fn fast_tlb_req_perm(el: u8, access: AccessType, pan_active: bool) -> u32 {
    match (el, access) {
        (0, AccessType::Read) => PERM_EL0_R as u32,
        (0, AccessType::Write) => PERM_EL0_W as u32,
        (0, AccessType::Exec) => PERM_EL0_X as u32,
        (_, AccessType::Read) => {
            if pan_active {
                (PERM_EL1_R | FAST_TLB_PERM_PAN_OK) as u32
            } else {
                PERM_EL1_R as u32
            }
        }
        (_, AccessType::Write) => {
            if pan_active {
                (PERM_EL1_W | FAST_TLB_PERM_PAN_OK) as u32
            } else {
                PERM_EL1_W as u32
            }
        }
        (_, AccessType::Exec) => PERM_EL1_X as u32,
    }
}

#[inline(always)]
pub(crate) fn untag_va(tcr: u64, va: u64, is_exec: bool) -> u64 {
    let high = ((va >> 55) & 1) != 0;
    let tbi = if high {
        ((tcr >> 38) & 1) != 0 && (!is_exec || ((tcr >> 52) & 1) == 0)
    } else {
        ((tcr >> 37) & 1) != 0 && (!is_exec || ((tcr >> 51) & 1) == 0)
    };
    if tbi {
        (((va << 8) as i64) >> 8) as u64
    } else {
        va
    }
}

/// Perform a full ARMv8-A Stage-1 VMSAv8-64 translation table walk.
/// Supports 4 KiB, 16 KiB, and 64 KiB granules for both TTBR0_EL1 and TTBR1_EL1.
pub fn walk_stage1<B: SystemBus>(
    cpu: &Cpu,
    bus: &mut B,
    raw_va: u64,
    el: u8,
    access: AccessType,
) -> Result<WalkResult, WalkFault> {
    let tcr = cpu.sys.tcr_el1;
    let is_exec = access == AccessType::Exec;
    let va = untag_va(tcr, raw_va, is_exec);
    let is_upper = ((va >> 55) & 1) != 0;

    let (ttbr, tsz, epd, page_shift) = if is_upper {
        let t1sz = ((tcr >> 16) & 0x3F) as u32;
        let epd1 = ((tcr >> 23) & 1) != 0;
        let tg1 = (tcr >> 30) & 3;
        let shift = match tg1 {
            0b10 => 12u32, // 4 KiB
            0b01 => 14u32, // 16 KiB
            0b11 => 16u32, // 64 KiB
            _ => return Err(WalkFault { fsc: 0x04 }),
        };
        (cpu.sys.ttbr1_el1, t1sz, epd1, shift)
    } else {
        let t0sz = (tcr & 0x3F) as u32;
        let epd0 = ((tcr >> 7) & 1) != 0;
        let tg0 = (tcr >> 14) & 3;
        let shift = match tg0 {
            0b00 => 12u32, // 4 KiB
            0b10 => 14u32, // 16 KiB
            0b01 => 16u32, // 64 KiB
            _ => return Err(WalkFault { fsc: 0x04 }),
        };
        (cpu.sys.ttbr0_el1, t0sz, epd0, shift)
    };

    if epd || !(16..=39).contains(&tsz) {
        return Err(WalkFault { fsc: 0x04 });
    }

    let ia_bits = 64 - tsz;
    // Verify canonical top bits [63 : ia_bits] match is_upper.
    let top_bits = va >> ia_bits;
    let expected_top = if is_upper {
        (1u64 << tsz) - 1
    } else {
        0
    };
    if top_bits != expected_top {
        return Err(WalkFault { fsc: 0x04 });
    }

    let stride = page_shift - 3; // 9 (4K), 11 (16K), 13 (64K)
    let levels_needed = (ia_bits - page_shift).div_ceil(stride);
    if levels_needed == 0 || levels_needed > 4 {
        return Err(WalkFault { fsc: 0x04 });
    }
    let start_level = 4 - levels_needed;

    let start_shift = page_shift + (3 - start_level) * stride;
    let init_index_bits = ia_bits - start_shift;
    let init_align = (1u64 << (init_index_bits + 3)).max(64);
    let mut table_base = ttbr & 0x0000_FFFF_FFFF_FFFF & !(init_align - 1);

    let mut ap_table: u64 = 0;
    let mut uxn_table: u64 = 0;
    let mut pxn_table: u64 = 0;
    let page_mask = (1u64 << page_shift) - 1;

    let mut level = start_level;
    let (desc, block_shift) = loop {
        let shift = page_shift + (3 - level) * stride;
        let idx_bits = if level == start_level {
            init_index_bits
        } else {
            stride
        };
        let index = (va >> shift) & ((1u64 << idx_bits) - 1);
        let desc_pa = table_base + index * 8;
        let desc = bus.read_phys_u64(desc_pa);

        if (desc & 1) == 0 {
            return Err(WalkFault { fsc: 0x04 + level });
        }

        if level < 3 {
            if (desc & 2) != 0 {
                // Table descriptor
                ap_table |= (desc >> 61) & 3;
                uxn_table |= (desc >> 60) & 1;
                pxn_table |= (desc >> 59) & 1;
                table_base = desc & 0x0000_FFFF_FFFF_FFFF & !page_mask;
                level += 1;
                continue;
            } else {
                // Block descriptor: check allowed levels per granule
                let block_ok = match page_shift {
                    12 => level == 1 || level == 2,
                    14 => level == 2,
                    16 => level == 2,
                    _ => false,
                };
                if !block_ok {
                    return Err(WalkFault { fsc: 0x04 + level });
                }
                break (desc, shift);
            }
        } else {
            // Level 3 page descriptor requires bits[1:0] == 0b11
            if (desc & 2) == 0 {
                return Err(WalkFault { fsc: 0x07 });
            }
            break (desc, page_shift);
        }
    };

    // Access Flag check (AF = bit 10)
    if ((desc >> 10) & 1) == 0 {
        return Err(WalkFault { fsc: 0x08 + level });
    }

    // Effective permissions combining leaf AP[2:1], UXN, PXN with hierarchical table attrs
    let ap1 = ((desc >> 6) & 1) & !(ap_table & 1);
    let ap2 = ((desc >> 7) & 1) | ((ap_table >> 1) & 1);
    let uxn = ((desc >> 54) & 1) | uxn_table;
    let pxn = ((desc >> 53) & 1) | pxn_table;
    let wxn = ((cpu.sys.sctlr_el1 >> 19) & 1) != 0;

    let mut perms: u8 = PERM_EL1_R;
    if ap2 == 0 {
        perms |= PERM_EL1_W;
    }
    if ap1 != 0 {
        perms |= PERM_EL0_R | PERM_PAN_BLOCK;
        if ap2 == 0 {
            perms |= PERM_EL0_W;
        }
    }
    // EL1 exec: PXN==0, not EL0-writable, and WXN check
    if pxn == 0 && !(ap1 != 0 && ap2 == 0) && !(wxn && ap2 == 0) {
        perms |= PERM_EL1_X;
    }
    // EL0 exec: EL0-accessible, UXN==0, and WXN check
    if ap1 != 0 && uxn == 0 && !(wxn && ap2 == 0) {
        perms |= PERM_EL0_X;
    }

    let req = req_perm_bit(el, access);
    let pan_blocked = el == 1
        && !is_exec
        && (cpu.pstate & PSTATE_PAN) != 0
        && (perms & PERM_PAN_BLOCK) != 0;
    if (perms & req) == 0 || pan_blocked {
        return Err(WalkFault { fsc: 0x0C + level });
    }

    let block_mask = (1u64 << block_shift) - 1;
    let oa_mask = 0x0000_FFFF_FFFF_FFFF & !block_mask;
    let pa = (desc & oa_mask) | (va & block_mask);

    // Entries from TTBR1 without nG=1 are global; TTBR0 entries are tagged by ASID unless nG=0.
    let ng = ((desc >> 11) & 1) != 0;
    let global = !ng;
    let attr_indx = ((desc >> 2) & 7) as u8;
    let sh = ((desc >> 8) & 3) as u8;

    Ok(WalkResult {
        pa,
        perms,
        global,
        attr_indx,
        sh,
        block_shift,
    })
}

/// Non-faulting VA -> PA lookup used by `IC IVAU` for per-page JIT invalidation.
pub fn translate_va_to_pa_nofault<B: SystemBus>(
    cpu: &Cpu,
    bus: &mut B,
    raw_va: u64,
) -> Option<u64> {
    if !cpu.mmu_enabled() {
        return Some(raw_va & 0x0000_FFFF_FFFF_FFFF);
    }
    let page_shift = cpu.tlb_page_shift;
    let page_mask = (1u64 << page_shift) - 1;
    let va = untag_va(cpu.sys.tcr_el1, raw_va, false);
    let va_vpn = va >> page_shift;
    let idx = (va_vpn as usize) & TLB_MASK;
    let entry = cpu.fast_tlb[idx];
    if entry.va_page == va_vpn && (entry.meta & FAST_TLB_GEN_MASK) == (cpu.tlb_gen << 8) {
        let ram_off = crate::jit_abi::decode_fast_tlb_ram_off(entry.host_ram_ptr, bus.ram_raw_ptr());
        return Some(
            bus.ram_base()
                .wrapping_add(ram_off as u64)
                .wrapping_add(va & page_mask),
        );
    }
    let el = cpu.current_el();
    walk_stage1(cpu, bus, raw_va, el, AccessType::Read)
        .or_else(|_| walk_stage1(cpu, bus, raw_va, 1, AccessType::Read))
        .ok()
        .map(|r| r.pa)
}

/// Translate `raw_va` to a physical address WITHOUT faulting, requiring executable permission
/// for the address-space half (`EL0` for TTBR0 user VAs, `EL1` for TTBR1 kernel VAs).
pub fn translate_va_to_pa_exec_nofault<B: SystemBus>(
    cpu: &Cpu,
    bus: &mut B,
    raw_va: u64,
) -> Option<u64> {
    if !cpu.mmu_enabled() {
        return Some(raw_va & 0x0000_FFFF_FFFF_FFFF);
    }
    let va = untag_va(cpu.sys.tcr_el1, raw_va, true);
    let el = if ((va >> 55) & 1) != 0 { 1 } else { 0 };
    let page_shift = cpu.tlb_page_shift;
    let page_mask = (1u64 << page_shift) - 1;
    let va_vpn = va >> page_shift;
    let idx = (va_vpn as usize) & TLB_MASK;
    let entry = cpu.fast_tlb[idx];
    let exec_perm = fast_tlb_req_perm(el, AccessType::Exec, false);
    if entry.va_page == va_vpn
        && (entry.meta & (FAST_TLB_GEN_MASK | exec_perm)) == ((cpu.tlb_gen << 8) | exec_perm)
    {
        let ram_off = crate::jit_abi::decode_fast_tlb_ram_off(entry.host_ram_ptr, bus.ram_raw_ptr());
        return Some(
            bus.ram_base()
                .wrapping_add(ram_off as u64)
                .wrapping_add(va & page_mask),
        );
    }
    walk_stage1(cpu, bus, raw_va, el, AccessType::Exec)
        .ok()
        .map(|r| r.pa)
}

/// Evaluate `AT S1E1R/W` and `AT S1E0R/W`, returning the architectural `PAR_EL1` value.
pub fn address_translate_par<B: SystemBus>(
    cpu: &Cpu,
    bus: &mut B,
    va: u64,
    target_el: u8,
    is_write: bool,
) -> u64 {
    if !cpu.mmu_enabled() {
        return (va & 0x0000_FFFF_FFFF_F000) | (0xFFu64 << 56);
    }
    let access = if is_write {
        AccessType::Write
    } else {
        AccessType::Read
    };
    match walk_stage1(cpu, bus, va, target_el, access) {
        Ok(res) => {
            let mair_byte = (cpu.sys.mair_el1 >> ((res.attr_indx as u32) * 8)) & 0xFF;
            (res.pa & 0x0000_FFFF_FFFF_F000) | (mair_byte << 56) | ((res.sh as u64) << 7)
        }
        Err(fault) => 1u64 | (((fault.fsc & 0x3F) as u64) << 1),
    }
}

/// Translate `raw_va` using the direct-mapped 16-byte `FastTlbEntry` cache (dynamically
/// indexed at 16 KiB under XNU, or 4 KiB / 64 KiB granules), filling on miss.
#[inline(always)]
pub fn translate<B: SystemBus>(
    cpu: &mut Cpu,
    bus: &mut B,
    raw_va: u64,
    el: u8,
    access: AccessType,
) -> Result<(u64, usize), WalkFault> {
    let page_shift = cpu.tlb_page_shift;
    let page_size = cpu.tlb_page_size;
    let page_mask = cpu.tlb_page_mask;

    if !cpu.mmu_enabled() {
        let pa = raw_va & 0x0000_FFFF_FFFF_FFFF;
        let off = bus
            .ram_offset(pa & !page_mask, page_size)
            .unwrap_or(usize::MAX);
        if access == AccessType::Write && off != usize::MAX {
            bus.mark_ram_dirty(off, page_size);
            cpu.invalidate_jit_code_pa_with_bus(bus, pa);
        }
        return Ok((pa, off));
    }

    let is_exec = access == AccessType::Exec;
    let va = untag_va(cpu.sys.tcr_el1, raw_va, is_exec);
    let va_vpn = va >> page_shift;
    let idx = (va_vpn as usize) & TLB_MASK;
    let pan_active = el == 1 && !is_exec && (cpu.pstate & PSTATE_PAN) != 0;
    let tlb_gen_shifted = cpu.tlb_gen_shifted;
    let fast_req = fast_tlb_req_perm(el, access, pan_active);

    // Fast path: 16-byte FastTlbEntry RAM hit (fits in 32 KiB L1d; zero tlb_aux touch!).
    // On writes, FAST_TLB_FLAG_HAS_JIT_CODE must be 0 so stores to JIT pages trap to SMC handling.
    let entry = cpu.fast_tlb[idx];
    let check_mask = if access == AccessType::Write {
        FAST_TLB_GEN_MASK | FAST_TLB_FLAG_HAS_JIT_CODE | fast_req
    } else {
        FAST_TLB_GEN_MASK | fast_req
    };
    let expected = tlb_gen_shifted | fast_req;

    if entry.va_page == va_vpn && (entry.meta & check_mask) == expected {
        let ram_off = crate::jit_abi::decode_fast_tlb_ram_off(entry.host_ram_ptr, bus.ram_raw_ptr());
        let pa = bus
            .ram_base()
            .wrapping_add(ram_off as u64)
            .wrapping_add(va & page_mask);
        return Ok((pa, ram_off));
    }

    let va_page = va & !page_mask;
    translate_slow(cpu, bus, raw_va, va, va_page, va_vpn, idx, el, access, pan_active)
}

#[inline]
fn smp_tlb_epoch_changed<B: SystemBus>(bus: &B, start_ep: Option<u64>) -> bool {
    start_ep.is_some_and(|ep| {
        bus.smp_shared().is_some_and(|s| {
            s.tlb_global_epoch
                .load(std::sync::atomic::Ordering::SeqCst)
                != ep
        })
    })
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn record_tlb_aux_metadata(
    cpu: &mut Cpu,
    idx: usize,
    va_page: u64,
    pa_page: u64,
    ram_off: usize,
    asid: u16,
    perms: u8,
    global: bool,
    block_shift: u8,
) {
    cpu.tlb_aux[idx] = TlbAux {
        va_page,
        pa_page,
        ram_off,
        gen: cpu.tlb_gen,
        asid,
        perms,
        global,
        block_shift,
    };
    if block_shift > 0 {
        cpu.note_tlb_block(block_shift, va_page, global);
    }
    cpu.set_non_global_tlb_slot(idx, !global);
    if !global && (va_page >> 55) != 0 {
        cpu.has_non_global_kernel_tlb = true;
    } else if global && (va_page >> 55) == 0 {
        cpu.has_global_user_tlb = true;
    }
}

#[cold]
#[allow(clippy::too_many_arguments)]
fn translate_slow<B: SystemBus>(
    cpu: &mut Cpu,
    bus: &mut B,
    raw_va: u64,
    va: u64,
    va_page: u64,
    va_vpn: u64,
    idx: usize,
    el: u8,
    access: AccessType,
    pan_active: bool,
) -> Result<(u64, usize), WalkFault> {
    let page_shift = cpu.tlb_page_shift;
    let page_size = 1usize << page_shift;
    let page_mask = (page_size as u64) - 1;
    let tlb_gen_shifted = cpu.tlb_gen << 8;
    let fast_req = fast_tlb_req_perm(el, access, pan_active);

    // 1. Check if this was a write hit to a RAM page carrying compiled JIT code (SMC!).
    if access == AccessType::Write {
        let entry = cpu.fast_tlb[idx];
        let smc_mask = FAST_TLB_GEN_MASK | fast_req;
        if entry.va_page == va_vpn
            && (entry.meta & smc_mask) == (tlb_gen_shifted | fast_req)
            && (entry.meta & FAST_TLB_FLAG_HAS_JIT_CODE) != 0
        {
            let ram_off = crate::jit_abi::decode_fast_tlb_ram_off(entry.host_ram_ptr, bus.ram_raw_ptr());
            let pa_page = bus.ram_base().wrapping_add(ram_off as u64);
            let pa = pa_page.wrapping_add(va & page_mask);
            cpu.invalidate_jit_code_pa_with_bus(bus, pa);
            if !cpu.pa_page_has_jit_code_with_bus(bus, pa_page, page_shift) {
                cpu.fast_tlb[idx].meta &= !FAST_TLB_FLAG_HAS_JIT_CODE;
            }
            return Ok((pa, ram_off));
        }
    }

    // 2. Check cached MMIO entry in cold `tlb_aux` (kept out of FastTlbEntry so JIT traps MMIO).
    let asid = cpu.active_asid();
    let req = req_perm_bit(el, access);
    let aux = cpu.tlb_aux[idx];
    if aux.gen == cpu.tlb_gen
        && aux.ram_off == usize::MAX
        && aux.va_page == va_page
        && (aux.global || aux.asid == asid)
        && (aux.perms & req) == req
        && !(pan_active && (aux.perms & PERM_PAN_BLOCK) != 0)
    {
        return Ok((aux.pa_page | (va & page_mask), usize::MAX));
    }

    // 3. True TLB miss -> full Stage-1 page table walk.
    let start_tlbi_epoch = bus.smp_shared().map(|s| {
        s.tlb_global_epoch
            .load(std::sync::atomic::Ordering::Acquire)
    });
    let mut can_cache_tlb = !bus.needs_immediate_safepoint()
        && start_tlbi_epoch.is_none_or(|ep| ep == cpu.local_tlb_epoch);

    cpu.tlb_misses += 1;
    if let Some(shared) = bus.smp_shared() {
        shared
            .tlb_misses_total
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let res = walk_stage1(cpu, bus, raw_va, el, access)?;
    let pa_page = res.pa & !page_mask;
    let ram_off = bus.ram_offset(pa_page, page_size).unwrap_or(usize::MAX);

    let block_shift = if res.block_shift > page_shift {
        res.block_shift as u8
    } else {
        0
    };

    let has_jit = if ram_off != usize::MAX {
        if access == AccessType::Write {
            bus.mark_ram_dirty(ram_off, page_size);
            cpu.invalidate_jit_code_pa_with_bus(bus, res.pa);
        } else if (res.perms & (PERM_EL1_W | PERM_EL0_W)) != 0 {
            bus.mark_ram_dirty(ram_off, page_size);
        }
        cpu.pa_page_has_jit_code_with_bus(bus, pa_page, page_shift)
    } else {
        false
    };

    if can_cache_tlb && smp_tlb_epoch_changed(bus, start_tlbi_epoch) {
        can_cache_tlb = false;
    }
    if can_cache_tlb {
        record_tlb_aux_metadata(
            cpu,
            idx,
            va_page,
            pa_page,
            ram_off,
            asid,
            res.perms,
            res.global,
            block_shift,
        );
        cpu.fast_tlb[idx] = if ram_off != usize::MAX {
            let host_ram_ptr = crate::jit_abi::encode_fast_tlb_host_ptr(bus.ram_raw_ptr(), ram_off);
            let meta = tlb_gen_shifted
                | if has_jit { FAST_TLB_FLAG_HAS_JIT_CODE } else { 0 }
                | encode_fast_tlb_perms(res.perms);
            FastTlbEntry {
                va_page: va_vpn,
                host_ram_ptr,
                meta,
            }
        } else {
            FastTlbEntry::empty()
        };
    }

    Ok((res.pa, ram_off))
}

/// Pure, no-fault Fast-TLB refill for Kirito JIT cold TLB misses.
///
/// Walks Stage-1 page tables without mutating any guest architectural state (GPRs, flags,
/// exceptions, or JIT code invalidation). Returns non-zero `host_ram_ptr` (page base in Wasm
/// linear memory) on a clean RAM mapping with required permissions (and `!HAS_JIT_CODE` on
/// writes), or `0` to bail to the exact slow path (fault, MMIO, SMC, or MMU-off).
pub fn refill_fast_tlb_nofault<B: SystemBus>(
    cpu: &mut Cpu,
    bus: &mut B,
    raw_va: u64,
    is_write: bool,
) -> usize {
    if !cpu.mmu_enabled() || bus.needs_immediate_safepoint() {
        return 0;
    }
    let el = cpu.current_el();
    let access = if is_write {
        AccessType::Write
    } else {
        AccessType::Read
    };
    let page_shift = cpu.tlb_page_shift;
    let page_size = 1usize << page_shift;
    let page_mask = (page_size as u64) - 1;
    let va = untag_va(cpu.sys.tcr_el1, raw_va, false);
    let va_page = va & !page_mask;
    let va_vpn = va >> page_shift;
    let idx = (va_vpn as usize) & TLB_MASK;
    let tlb_gen_shifted = cpu.tlb_gen_shifted;
    let pan_active = el == 1 && (cpu.pstate & PSTATE_PAN) != 0;
    let fast_req = fast_tlb_req_perm(el, access, pan_active);

    // If a write already hits a cached Fast-TLB entry marked HAS_JIT_CODE, bail immediately to SMC.
    if is_write {
        let entry = cpu.fast_tlb[idx];
        let smc_mask = FAST_TLB_GEN_MASK | fast_req;
        if entry.va_page == va_vpn
            && (entry.meta & smc_mask) == (tlb_gen_shifted | fast_req)
            && (entry.meta & FAST_TLB_FLAG_HAS_JIT_CODE) != 0
        {
            return 0;
        }
    }

    // Cached MMIO entry in cold `tlb_aux`: bail to slow path.
    let asid = cpu.active_asid();
    let req = req_perm_bit(el, access);
    let aux = cpu.tlb_aux[idx];
    if aux.gen == cpu.tlb_gen
        && aux.ram_off == usize::MAX
        && aux.va_page == va_page
        && (aux.global || aux.asid == asid)
        && (aux.perms & req) == req
        && !(pan_active && (aux.perms & PERM_PAN_BLOCK) != 0)
    {
        return 0;
    }

    // Snapshot SMP TLBI shootdown epoch before walking Stage-1 page tables.
    // If this vCPU is behind or a peer broadcasts a TLBI during the walk, bail cleanly
    // to the outer loop so pending shootdowns are drained before filling fast_tlb.
    let start_tlbi_epoch = bus.smp_shared().map(|s| {
        s.tlb_global_epoch
            .load(std::sync::atomic::Ordering::Acquire)
    });
    if let Some(ep) = start_tlbi_epoch {
        if ep != cpu.local_tlb_epoch {
            return 0;
        }
    }

    // Stage-1 walk (pure read-only on error -> zero architectural side effects).
    cpu.tlb_misses += 1;
    if let Some(shared) = bus.smp_shared() {
        shared
            .tlb_misses_total
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let Ok(res) = walk_stage1(cpu, bus, raw_va, el, access) else {
        return 0;
    };
    let block_shift = if res.block_shift > page_shift {
        res.block_shift as u8
    } else {
        0
    };
    let pa_page = res.pa & !page_mask;
    let ram_off = bus.ram_offset(pa_page, page_size).unwrap_or(usize::MAX);
    if ram_off == usize::MAX {
        if smp_tlb_epoch_changed(bus, start_tlbi_epoch) {
            return 0;
        }
        record_tlb_aux_metadata(
            cpu,
            idx,
            va_page,
            pa_page,
            usize::MAX,
            asid,
            res.perms,
            res.global,
            block_shift,
        );
        cpu.fast_tlb[idx] = FastTlbEntry::empty();
        return 0;
    }

    let has_jit = cpu.pa_page_has_jit_code_with_bus(bus, pa_page, page_shift);
    if smp_tlb_epoch_changed(bus, start_tlbi_epoch) {
        return 0;
    }
    if is_write && has_jit {
        // Must trap to exact SMC invalidation path outside the JIT block.
        return 0;
    }

    // Mark writable RAM pages dirty immediately on first TLB fill (matching `translate_slow`)
    // so subsequent stores to the same page hit Fast-TLB without a second page-table walk,
    // while keeping `!HAS_JIT_CODE` SMC write traps intact.
    if is_write || (res.perms & (PERM_EL0_W | PERM_EL1_W)) != 0 {
        bus.mark_ram_dirty(ram_off, page_size);
    }

    record_tlb_aux_metadata(
        cpu,
        idx,
        va_page,
        pa_page,
        ram_off,
        asid,
        res.perms,
        res.global,
        block_shift,
    );

    let host_ram_addr = (bus.ram_raw_ptr() as usize).wrapping_add(ram_off);
    let host_ram_ptr = crate::jit_abi::encode_fast_tlb_host_ptr(bus.ram_raw_ptr(), ram_off);
    let meta = tlb_gen_shifted
        | if has_jit { FAST_TLB_FLAG_HAS_JIT_CODE } else { 0 }
        | encode_fast_tlb_perms(res.perms);
    cpu.fast_tlb[idx] = FastTlbEntry {
        va_page: va_vpn,
        host_ram_ptr,
        meta,
    };
    host_ram_addr
}

#[cold]
pub fn fetch_insn_slow<B: SystemBus>(cpu: &mut Cpu, bus: &mut B, pc: u64) -> Option<u32> {
    if (pc & 3) != 0 {
        exception::take_sync_exception(cpu, ExceptionClass::PcAlignment, 0, Some(pc));
        return None;
    }
    let el = cpu.current_el();
    let tlb_mask = cpu.tlb_page_mask;
    let start_tlbi_epoch = bus.smp_shared().map(|s| {
        s.tlb_global_epoch
            .load(std::sync::atomic::Ordering::Acquire)
    });
    let mut can_cache_fetch = !bus.needs_immediate_safepoint()
        && start_tlbi_epoch.is_none_or(|ep| ep == cpu.local_tlb_epoch);
    match translate(cpu, bus, pc, el, AccessType::Exec) {
        Ok((pa, ram_off)) => {
            if ram_off != usize::MAX {
                let pa_tlb_page = pa & !tlb_mask;
                // If any 4 KiB subpage in this 16 KiB TLB page carries compiled JIT code, clamp
                // the fetch cache window to 4 KiB so crossing into that 4 KiB page dispatches JIT.
                let fmask = if cpu.jit_enabled
                    && cpu.pa_page_has_jit_code_with_bus(bus, pa_tlb_page, cpu.tlb_page_shift)
                {
                    0xFFF
                } else {
                    tlb_mask
                };
                if can_cache_fetch && smp_tlb_epoch_changed(bus, start_tlbi_epoch) {
                    can_cache_fetch = false;
                }
                let off = ram_off + (pc & tlb_mask) as usize;
                let word = bus.ram_read_u32(off);
                if can_cache_fetch {
                    let sub_off = ((pa & tlb_mask) & !fmask) as usize;
                    cpu.fetch_page_mask = fmask;
                    cpu.fetch_va_page = pc & !fmask;
                    cpu.fetch_pa_page = pa & !fmask;
                    cpu.fetch_ram_off = ram_off + sub_off;
                    cpu.fetch_gen = cpu.tlb_gen;
                    cpu.fetch_el = el;
                } else {
                    cpu.invalidate_fetch_cache();
                }
                Some(word)
            } else {
                Some(bus.read_phys_u32(pa))
            }
        }
        Err(fault) => {
            let ec = if el == 0 {
                ExceptionClass::InsnAbortLower
            } else {
                ExceptionClass::InsnAbortSame
            };
            exception::take_sync_exception(cpu, ec, fault.fsc & 0x3F, Some(pc));
            None
        }
    }
}

#[cold]
pub(crate) fn take_data_abort(cpu: &mut Cpu, va: u64, is_write: bool, fsc: u32) {
    let ec = if cpu.current_el() == 0 {
        ExceptionClass::DataAbortLower
    } else {
        ExceptionClass::DataAbortSame
    };
    let iss = (u32::from(is_write) << 6) | (fsc & 0x3F);
    exception::take_sync_exception(cpu, ec, iss, Some(va));
}

/// Fast `DC ZVA`: 1 TLB translate + 64-byte `slice.fill(0)` on RAM.
#[inline(always)]
pub fn zero_line_64<B: SystemBus>(cpu: &mut Cpu, bus: &mut B, raw_va: u64) -> bool {
    let va = raw_va & !63u64;
    let el = cpu.current_el();
    let page_mask = cpu.tlb_page_mask as usize;
    match translate(cpu, bus, va, el, AccessType::Write) {
        Ok((pa, ram_off)) => {
            if cpu.excl.valid && (pa & !0x3F) == cpu.excl.pa_granule {
                cpu.excl.valid = false;
            }
            if ram_off != usize::MAX {
                let off = ram_off + ((pa as usize) & page_mask);
                if bus.is_smp() {
                    for i in 0..8usize {
                        bus.ram_write_u64(off + i * 8, 0);
                    }
                } else {
                    bus.ram_mut()[off..off + 64].fill(0);
                }
            } else {
                for i in 0..8u64 {
                    bus.write_phys_u64(pa + i * 8, 0);
                }
            }
            true
        }
        Err(f) => {
            take_data_abort(cpu, va, true, f.fsc);
            false
        }
    }
}

#[inline(always)]
pub fn load_u8<B: SystemBus>(cpu: &mut Cpu, bus: &mut B, va: u64) -> Option<u8> {
    let el = cpu.current_el();
    let page_mask = cpu.tlb_page_mask as usize;
    match translate(cpu, bus, va, el, AccessType::Read) {
        Ok((pa, ram_off)) => {
            if ram_off != usize::MAX {
                Some(bus.ram_read_u8(ram_off + ((pa as usize) & page_mask)))
            } else {
                Some(bus.read_phys_u8(pa))
            }
        }
        Err(f) => {
            take_data_abort(cpu, va, false, f.fsc);
            None
        }
    }
}

#[inline(always)]
pub fn load_u16<B: SystemBus>(cpu: &mut Cpu, bus: &mut B, va: u64) -> Option<u16> {
    let el = cpu.current_el();
    let page_size = cpu.tlb_page_size;
    let page_off = (va as usize) & (page_size - 1);
    if page_off <= page_size - 2 {
        match translate(cpu, bus, va, el, AccessType::Read) {
            Ok((pa, ram_off)) => {
                if ram_off != usize::MAX {
                    Some(bus.ram_read_u16(ram_off + page_off))
                } else {
                    Some(bus.read_phys_u16(pa))
                }
            }
            Err(f) => {
                take_data_abort(cpu, va, false, f.fsc);
                None
            }
        }
    } else {
        let b0 = load_u8(cpu, bus, va)?;
        let b1 = load_u8(cpu, bus, va.wrapping_add(1))?;
        Some(u16::from_le_bytes([b0, b1]))
    }
}

#[inline(always)]
pub fn load_u32<B: SystemBus>(cpu: &mut Cpu, bus: &mut B, va: u64) -> Option<u32> {
    let el = cpu.current_el();
    let page_size = cpu.tlb_page_size;
    let page_off = (va as usize) & (page_size - 1);
    if page_off <= page_size - 4 {
        match translate(cpu, bus, va, el, AccessType::Read) {
            Ok((pa, ram_off)) => {
                if ram_off != usize::MAX {
                    Some(bus.ram_read_u32(ram_off + page_off))
                } else {
                    Some(bus.read_phys_u32(pa))
                }
            }
            Err(f) => {
                take_data_abort(cpu, va, false, f.fsc);
                None
            }
        }
    } else {
        let mut bytes = [0u8; 4];
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = load_u8(cpu, bus, va.wrapping_add(i as u64))?;
        }
        Some(u32::from_le_bytes(bytes))
    }
}

#[inline(always)]
pub fn load_u64<B: SystemBus>(cpu: &mut Cpu, bus: &mut B, va: u64) -> Option<u64> {
    let el = cpu.current_el();
    let page_size = cpu.tlb_page_size;
    let page_off = (va as usize) & (page_size - 1);
    if page_off <= page_size - 8 {
        match translate(cpu, bus, va, el, AccessType::Read) {
            Ok((pa, ram_off)) => {
                if ram_off != usize::MAX {
                    Some(bus.ram_read_u64(ram_off + page_off))
                } else {
                    Some(bus.read_phys_u64(pa))
                }
            }
            Err(f) => {
                take_data_abort(cpu, va, false, f.fsc);
                None
            }
        }
    } else {
        let mut bytes = [0u8; 8];
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = load_u8(cpu, bus, va.wrapping_add(i as u64))?;
        }
        Some(u64::from_le_bytes(bytes))
    }
}

#[inline(always)]
pub fn load_u128<B: SystemBus>(cpu: &mut Cpu, bus: &mut B, va: u64) -> Option<u128> {
    let el = cpu.current_el();
    let page_size = cpu.tlb_page_size;
    let page_off = (va as usize) & (page_size - 1);
    if page_off <= page_size - 16 {
        match translate(cpu, bus, va, el, AccessType::Read) {
            Ok((pa, ram_off)) => {
                if ram_off != usize::MAX {
                    let off = ram_off + page_off;
                    let lo = bus.ram_read_u64(off);
                    let hi = bus.ram_read_u64(off + 8);
                    Some((lo as u128) | ((hi as u128) << 64))
                } else {
                    let lo = bus.read_phys_u64(pa);
                    let hi = bus.read_phys_u64(pa.wrapping_add(8));
                    Some((lo as u128) | ((hi as u128) << 64))
                }
            }
            Err(f) => {
                take_data_abort(cpu, va, false, f.fsc);
                None
            }
        }
    } else {
        let lo = load_u64(cpu, bus, va)?;
        let hi = load_u64(cpu, bus, va.wrapping_add(8))?;
        Some((lo as u128) | ((hi as u128) << 64))
    }
}

#[inline(always)]
pub fn store_u8<B: SystemBus>(cpu: &mut Cpu, bus: &mut B, va: u64, val: u8) -> bool {
    let el = cpu.current_el();
    let page_mask = cpu.tlb_page_mask as usize;
    match translate(cpu, bus, va, el, AccessType::Write) {
        Ok((pa, ram_off)) => {
            if cpu.excl.valid && (pa & !0x3F) == cpu.excl.pa_granule {
                cpu.excl.valid = false;
            }
            if ram_off != usize::MAX {
                bus.ram_write_u8(ram_off + ((pa as usize) & page_mask), val);
            } else {
                bus.write_phys_u8(pa, val);
            }
            true
        }
        Err(f) => {
            take_data_abort(cpu, va, true, f.fsc);
            false
        }
    }
}

#[inline(always)]
pub fn store_u16<B: SystemBus>(cpu: &mut Cpu, bus: &mut B, va: u64, val: u16) -> bool {
    let el = cpu.current_el();
    let page_size = cpu.tlb_page_size;
    let page_off = (va as usize) & (page_size - 1);
    if page_off <= page_size - 2 {
        match translate(cpu, bus, va, el, AccessType::Write) {
            Ok((pa, ram_off)) => {
                if cpu.excl.valid && (pa & !0x3F) == cpu.excl.pa_granule {
                    cpu.excl.valid = false;
                }
                if ram_off != usize::MAX {
                    bus.ram_write_u16(ram_off + page_off, val);
                } else {
                    bus.write_phys_u16(pa, val);
                }
                true
            }
            Err(f) => {
                take_data_abort(cpu, va, true, f.fsc);
                false
            }
        }
    } else {
        let bytes = val.to_le_bytes();
        // Verify second page before writing first byte for atomicity on page-crossing fault.
        if let Err(f) = translate(cpu, bus, va.wrapping_add(1), el, AccessType::Write) {
            take_data_abort(cpu, va.wrapping_add(1), true, f.fsc);
            return false;
        }
        store_u8(cpu, bus, va, bytes[0]) && store_u8(cpu, bus, va.wrapping_add(1), bytes[1])
    }
}

#[inline(always)]
pub fn store_u32<B: SystemBus>(cpu: &mut Cpu, bus: &mut B, va: u64, val: u32) -> bool {
    let el = cpu.current_el();
    let page_size = cpu.tlb_page_size;
    let page_off = (va as usize) & (page_size - 1);
    if page_off <= page_size - 4 {
        match translate(cpu, bus, va, el, AccessType::Write) {
            Ok((pa, ram_off)) => {
                if cpu.excl.valid && (pa & !0x3F) == cpu.excl.pa_granule {
                    cpu.excl.valid = false;
                }
                if ram_off != usize::MAX {
                    bus.ram_write_u32(ram_off + page_off, val);
                } else {
                    bus.write_phys_u32(pa, val);
                }
                true
            }
            Err(f) => {
                take_data_abort(cpu, va, true, f.fsc);
                false
            }
        }
    } else {
        if let Err(f) = translate(cpu, bus, va.wrapping_add(3), el, AccessType::Write) {
            take_data_abort(cpu, va.wrapping_add(3), true, f.fsc);
            return false;
        }
        let bytes = val.to_le_bytes();
        for (i, &b) in bytes.iter().enumerate() {
            if !store_u8(cpu, bus, va.wrapping_add(i as u64), b) {
                return false;
            }
        }
        true
    }
}

#[inline(always)]
pub fn store_u64<B: SystemBus>(cpu: &mut Cpu, bus: &mut B, va: u64, val: u64) -> bool {
    let el = cpu.current_el();
    let page_size = cpu.tlb_page_size;
    let page_off = (va as usize) & (page_size - 1);
    if page_off <= page_size - 8 {
        match translate(cpu, bus, va, el, AccessType::Write) {
            Ok((pa, ram_off)) => {
                if cpu.excl.valid && (pa & !0x3F) == cpu.excl.pa_granule {
                    cpu.excl.valid = false;
                }
                if ram_off != usize::MAX {
                    bus.ram_write_u64(ram_off + page_off, val);
                } else {
                    bus.write_phys_u64(pa, val);
                }
                true
            }
            Err(f) => {
                take_data_abort(cpu, va, true, f.fsc);
                false
            }
        }
    } else {
        if let Err(f) = translate(cpu, bus, va.wrapping_add(7), el, AccessType::Write) {
            take_data_abort(cpu, va.wrapping_add(7), true, f.fsc);
            return false;
        }
        let bytes = val.to_le_bytes();
        for (i, &b) in bytes.iter().enumerate() {
            if !store_u8(cpu, bus, va.wrapping_add(i as u64), b) {
                return false;
            }
        }
        true
    }
}

#[inline(always)]
pub fn store_u128<B: SystemBus>(cpu: &mut Cpu, bus: &mut B, va: u64, val: u128) -> bool {
    let el = cpu.current_el();
    let page_size = cpu.tlb_page_size;
    let page_off = (va as usize) & (page_size - 1);
    if page_off <= page_size - 16 {
        match translate(cpu, bus, va, el, AccessType::Write) {
            Ok((pa, ram_off)) => {
                if cpu.excl.valid
                    && ((pa & !0x3F) == cpu.excl.pa_granule
                        || (pa.wrapping_add(15) & !0x3F) == cpu.excl.pa_granule)
                {
                    cpu.excl.valid = false;
                }
                if ram_off != usize::MAX {
                    let off = ram_off + page_off;
                    bus.ram_write_u64(off, val as u64);
                    bus.ram_write_u64(off + 8, (val >> 64) as u64);
                } else {
                    bus.write_phys_u64(pa, val as u64);
                    bus.write_phys_u64(pa.wrapping_add(8), (val >> 64) as u64);
                }
                true
            }
            Err(f) => {
                take_data_abort(cpu, va, true, f.fsc);
                false
            }
        }
    } else {
        // Pre-check upper half so a 16-byte store crossing pages faults cleanly before partial write.
        if let Err(f) = translate(cpu, bus, va.wrapping_add(15), el, AccessType::Write) {
            take_data_abort(cpu, va.wrapping_add(15), true, f.fsc);
            return false;
        }
        store_u64(cpu, bus, va, val as u64)
            && store_u64(cpu, bus, va.wrapping_add(8), (val >> 64) as u64)
    }
}

/// Load with explicit privilege level (used by LDTR/LDTRB/LDTRH/LDTRSW/etc.).
pub fn load_unpriv_u64<B: SystemBus>(
    cpu: &mut Cpu,
    bus: &mut B,
    va: u64,
    size: usize,
) -> Option<u64> {
    let page_mask = cpu.tlb_page_mask as usize;
    let mut val = 0u64;
    for i in 0..size {
        let addr = va.wrapping_add(i as u64);
        match translate(cpu, bus, addr, 0, AccessType::Read) {
            Ok((pa, ram_off)) => {
                let b = if ram_off != usize::MAX {
                    bus.ram_read_u8(ram_off + ((pa as usize) & page_mask))
                } else {
                    bus.read_phys_u8(pa)
                };
                val |= (b as u64) << (i * 8);
            }
            Err(f) => {
                take_data_abort(cpu, addr, false, f.fsc);
                return None;
            }
        }
    }
    Some(val)
}

/// Store with explicit privilege level (used by STTR/STTRB/STTRH).
pub fn store_unpriv<B: SystemBus>(
    cpu: &mut Cpu,
    bus: &mut B,
    va: u64,
    size: usize,
    val: u64,
) -> bool {
    let page_mask = cpu.tlb_page_mask as usize;
    for i in 0..size {
        let addr = va.wrapping_add(i as u64);
        if let Err(f) = translate(cpu, bus, addr, 0, AccessType::Write) {
            take_data_abort(cpu, addr, true, f.fsc);
            return false;
        }
    }
    for i in 0..size {
        let addr = va.wrapping_add(i as u64);
        let b = ((val >> (i * 8)) & 0xFF) as u8;
        if let Ok((pa, ram_off)) = translate(cpu, bus, addr, 0, AccessType::Write) {
            if ram_off != usize::MAX {
                bus.ram_write_u8(ram_off + ((pa as usize) & page_mask), b);
            } else {
                bus.write_phys_u8(pa, b);
            }
        }
    }
    true
}
