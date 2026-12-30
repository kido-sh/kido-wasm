use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
#[cfg(not(target_family = "wasm"))]
use std::sync::Condvar;
use std::sync::{Mutex, OnceLock};
#[cfg(not(target_family = "wasm"))]
use std::time::{Duration, Instant};

use crate::gic::{GicVersion, GIC_NUM_IRQS};
use crate::jit_abi::{JIT_CODE_PAGE_SHIFT, JIT_SMC_THRASH_LIMIT};
use crate::timer::{TIMER_FREQ_HZ, TIMER_PPI_PHYS, TIMER_PPI_VIRT};

/// Maximum vCPUs supported by the SMP engine (Aff0 = 0..15, matching GICv3 SGI TargetList).
pub const MAX_VCPUS: usize = 16;

/// Number of striped 64-byte granule spinlocks for 128-bit pair atomics (`LDXP`/`STXP`/`CASP`).
pub const STRIPED_LOCK_COUNT: usize = 4096;

/// Per-vCPU GICv3 redistributor frame stride (RD_base 64 KiB + SGI_base 64 KiB).
pub const GICR_VCPU_STRIDE: u64 = 0x20000;

const GICD_CTLR_DS: u32 = 1 << 6;
const SPURIOUS_INTID: u32 = 1023;
const SPI_WORDS: usize = (GIC_NUM_IRQS - 32) / 32; // 3 words (INTID 32..127)
const SPI_COUNT: usize = GIC_NUM_IRQS - 32; // 96

/// Guest instructions per 24 MHz tick per active core (interpreter / slow-execution safety cap).
const SMP_INSNS_PER_TICK: u64 = 4;
/// Cap single active wall-clock sync step (10 ms) so host stalls never trigger XNU 125 ms `lock_ticket` panic.
const SMP_WALL_STEP_CAP_NS: u64 = 10_000_000;
/// Cap single all-WFI idle wall-clock step (500 ms) so backgrounded tabs stay 1.0x real time.
const SMP_IDLE_WALL_CAP_NS: u64 = 500_000_000;
/// Minimum host ns between active wall-clock ceiling updates (100 us = 2,400 ticks at 24 MHz).
const SMP_WALL_QUANTUM_NS: u64 = 100_000;
/// Maximum ticks wall ceiling may lead `virtual_ticks` (10 ms at 24 MHz) so slow runs never bank catch-up debt.
const SMP_WALL_LEAD_TICKS: u64 = TIMER_FREQ_HZ / 100;
/// Minimum elapsed ns before advancing idle wall clock (1 us = 24 ticks, avoids sub-tick loss).
const SMP_IDLE_MIN_NS: u64 = 1_000;
/// Brief `WFE` futex sleep timeout on wasm atomics (20 us).
#[cfg(all(target_family = "wasm", target_feature = "atomics"))]
const SMP_WFE_WAIT_NS: u64 = 20_000;
/// Bounded ring capacity for cross-core SMP JIT SMC invalidation events.
const JIT_SMC_LOG_CAP: usize = 1024;
/// Largest per-vCPU backlog of unread SMC events at which host evictions may still append,
/// leaving the rest of the ring free for guest SMC.
const JIT_EVICT_MAX_BACKLOG: u64 = (JIT_SMC_LOG_CAP / 2) as u64;
/// Low-bit tag on `jit_smc_events` PA entries indicating a cross-half VA rebind or host
/// eviction (not guest SMC).
pub const JIT_SMC_EVENT_REBIND_FLAG: u64 = 1;
/// Maximum queued hot-page compile requests across all SMP vCPUs.
const JIT_SMP_COMPILE_QUEUE_CAP: usize = 1024;

/// Architectural / scheduler power state of a vCPU.
pub const VCPU_STATE_OFF: u32 = 0;
pub const VCPU_STATE_BOOTING: u32 = 1;
pub const VCPU_STATE_RUNNING: u32 = 2;
pub const VCPU_STATE_WFI: u32 = 3;
pub const VCPU_STATE_HALTED: u32 = 4;
/// Transient internal state while `PSCI_CPU_ON` populates `boot_pc` and `boot_x0`.
const VCPU_STATE_STARTING: u32 = 5;

/// PSCI return codes.
pub const PSCI_RET_SUCCESS: u64 = 0;
pub const PSCI_RET_NOT_SUPPORTED: u64 = (-1i64) as u64;
pub const PSCI_RET_INVALID_PARAMETERS: u64 = (-2i64) as u64;
pub const PSCI_RET_ALREADY_ON: u64 = (-4i64) as u64;
pub const PSCI_RET_ON_PENDING: u64 = (-5i64) as u64;

/// PSCI_AFFINITY_INFO states.
pub const PSCI_AFFINITY_ON: u64 = 0;
pub const PSCI_AFFINITY_OFF: u64 = 1;
pub const PSCI_AFFINITY_ON_PENDING: u64 = 2;

/// Native wakeup primitive pairing an `AtomicU32` futex word with a `Condvar`.
#[cfg(not(target_family = "wasm"))]
struct NativeWake {
    lock: Mutex<()>,
    cv: Condvar,
}

#[cfg(not(target_family = "wasm"))]
impl NativeWake {
    fn new() -> Self {
        Self {
            lock: Mutex::new(()),
            cv: Condvar::new(),
        }
    }

    fn notify_all(&self) {
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.cv.notify_all();
    }

    fn wait_timeout(&self, futex: &AtomicU32, expected: u32, timeout_ns: u64) {
        let g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        if futex.load(Ordering::Acquire) != expected {
            return;
        }
        let dur = Duration::from_nanos(timeout_ns);
        let _ = self.cv.wait_timeout(g, dur);
    }
}

/// Wait on `futex` while its value equals `expected`, up to `timeout_ns` nanoseconds.
#[inline]
fn atomic_wait32(
    futex: &AtomicU32,
    expected: u32,
    timeout_ns: u64,
    #[cfg(not(target_family = "wasm"))] native_wake: &NativeWake,
) {
    #[cfg(all(target_family = "wasm", target_feature = "atomics"))]
    {
        if futex.load(Ordering::Acquire) != expected {
            return;
        }
        let ns_i64 = timeout_ns.min(i64::MAX as u64) as i64;
        // SAFETY: `futex` is a valid 4-byte aligned `AtomicU32` in shared linear memory.
        unsafe {
            #[cfg(target_arch = "wasm32")]
            let _ = core::arch::wasm32::memory_atomic_wait32(
                futex as *const AtomicU32 as *mut i32,
                expected as i32,
                ns_i64,
            );
            #[cfg(target_arch = "wasm64")]
            let _ = core::arch::wasm64::memory_atomic_wait32(
                futex as *const AtomicU32 as *mut i32,
                expected as i32,
                ns_i64,
            );
        }
    }
    #[cfg(all(target_family = "wasm", not(target_feature = "atomics")))]
    {
        let _ = (futex, expected, timeout_ns);
    }
    #[cfg(not(target_family = "wasm"))]
    {
        native_wake.wait_timeout(futex, expected, timeout_ns);
    }
}

/// Wake waiters blocked on `futex`.
#[inline]
fn atomic_notify32(
    futex: &AtomicU32,
    #[cfg(not(target_family = "wasm"))] native_wake: &NativeWake,
) {
    futex.fetch_add(1, Ordering::Release);
    #[cfg(all(target_family = "wasm", target_feature = "atomics"))]
    {
        // SAFETY: `futex` is a valid 4-byte aligned `AtomicU32` in shared linear memory.
        unsafe {
            #[cfg(target_arch = "wasm32")]
            let _ = core::arch::wasm32::memory_atomic_notify(
                futex as *const AtomicU32 as *mut i32,
                u32::MAX,
            );
            #[cfg(target_arch = "wasm64")]
            let _ = core::arch::wasm64::memory_atomic_notify(
                futex as *const AtomicU32 as *mut i32,
                u32::MAX,
            );
        }
    }
    #[cfg(not(target_family = "wasm"))]
    {
        native_wake.notify_all();
    }
}

/// Cache-line-striped spinlock + generation counter for 128-bit `LDXP`/`STXP`/`CASP`.
#[repr(C, align(8))]
pub struct StripeLock {
    pub lock: AtomicU32,
    pub gen: AtomicU32,
}

impl StripeLock {
    pub const fn new() -> Self {
        Self {
            lock: AtomicU32::new(0),
            gen: AtomicU32::new(0),
        }
    }

    #[inline]
    pub fn acquire(&self) {
        let mut spins = 0u32;
        while self
            .lock
            .compare_exchange_weak(0, 1, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            spins = spins.wrapping_add(1);
            if spins < 64 {
                std::hint::spin_loop();
            } else {
                #[cfg(not(target_family = "wasm"))]
                std::thread::yield_now();
                #[cfg(target_family = "wasm")]
                std::hint::spin_loop();
            }
        }
    }

    #[inline]
    pub fn release(&self) {
        self.lock.store(0, Ordering::Release);
    }
}

impl Default for StripeLock {
    fn default() -> Self {
        Self::new()
    }
}

/// RAII guard for 1 or 2 ordered stripe locks (prevents AB/BA deadlock on line-crossing pairs).
pub struct StripeGuard<'a> {
    first: &'a StripeLock,
    second: Option<&'a StripeLock>,
}

impl<'a> StripeGuard<'a> {
    #[inline]
    pub fn gen(&self) -> u32 {
        self.first.gen.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn bump_gen(&self) {
        self.first.gen.fetch_add(1, Ordering::Release);
        if let Some(s) = self.second {
            s.gen.fetch_add(1, Ordering::Release);
        }
    }
}

impl Drop for StripeGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        if let Some(s) = self.second {
            s.release();
        }
        self.first.release();
    }
}

/// Lock-free per-vCPU GICv3 Redistributor state (banked SGI 0..15 + PPI 16..31).
#[repr(C, align(64))]
pub struct GicRedistCpu {
    pub waker: AtomicU32,
    pub igroup0: AtomicU32,
    pub enabled0: AtomicU32,
    pub pending0: AtomicU32,
    pub level0: AtomicU32,
    pub active0: AtomicU32,
    pub icfgr1: AtomicU32,
    pub igrpmod0: AtomicU32,
    /// 32 priority bytes (INTID 0..31) packed as 8 little-endian `AtomicU32`s.
    pub priority0: [AtomicU32; 8],
}

impl GicRedistCpu {
    pub fn new() -> Self {
        Self {
            waker: AtomicU32::new(0x6), // ProcessorSleep | ChildrenAsleep
            igroup0: AtomicU32::new(0),
            enabled0: AtomicU32::new(0),
            pending0: AtomicU32::new(0),
            level0: AtomicU32::new(0),
            active0: AtomicU32::new(0),
            icfgr1: AtomicU32::new(0),
            igrpmod0: AtomicU32::new(0),
            priority0: std::array::from_fn(|_| AtomicU32::new(0)),
        }
    }

    #[inline]
    pub fn priority_byte(&self, intid: usize) -> u8 {
        let word = self.priority0[intid >> 2].load(Ordering::Relaxed);
        ((word >> ((intid & 3) * 8)) & 0xFF) as u8
    }

    #[inline]
    pub fn set_priority_byte(&self, intid: usize, val: u8) {
        let shift = (intid & 3) * 8;
        let mask = !(0xFFu32 << shift);
        let bits = (val as u32) << shift;
        let slot = &self.priority0[intid >> 2];
        let mut cur = slot.load(Ordering::Relaxed);
        while let Err(next) = slot.compare_exchange_weak(
            cur,
            (cur & mask) | bits,
            Ordering::AcqRel,
            Ordering::Relaxed,
        ) {
            cur = next;
        }
    }

    #[inline]
    pub fn is_enabled(&self, intid: u32) -> bool {
        if intid >= 32 {
            return false;
        }
        (self.enabled0.load(Ordering::Acquire) & (1u32 << intid)) != 0
    }

    #[inline]
    pub fn set_ppi_level(&self, intid: u32, asserted: bool) -> bool {
        if intid >= 32 {
            return false;
        }
        let bit = 1u32 << intid;
        if ((self.level0.load(Ordering::Relaxed) & bit) != 0) == asserted {
            return false;
        }
        if asserted {
            let prev = self.level0.fetch_or(bit, Ordering::Release);
            if (prev & bit) == 0 {
                // If configured as edge-triggered in icfgr1, also latch pending.
                if intid >= 16 {
                    let shift = (intid - 16) * 2 + 1;
                    if ((self.icfgr1.load(Ordering::Relaxed) >> shift) & 1) != 0 {
                        self.pending0.fetch_or(bit, Ordering::Release);
                    }
                }
                return true;
            }
            false
        } else {
            self.level0.fetch_and(!bit, Ordering::Release);
            false
        }
    }

    pub fn snapshot(&self, cpu_if: &GicCpuInterface) -> GicRedistCpuSnapshot {
        let mut priority0 = [0u8; 32];
        for (i, slot) in priority0.iter_mut().enumerate() {
            *slot = self.priority_byte(i);
        }
        GicRedistCpuSnapshot {
            waker: self.waker.load(Ordering::Acquire),
            igroup0: self.igroup0.load(Ordering::Acquire),
            enabled0: self.enabled0.load(Ordering::Acquire),
            pending0: self.pending0.load(Ordering::Acquire),
            level0: self.level0.load(Ordering::Acquire),
            active0: self.active0.load(Ordering::Acquire),
            icfgr1: self.icfgr1.load(Ordering::Acquire),
            igrpmod0: self.igrpmod0.load(Ordering::Acquire),
            priority0,
            cpu_ctlr: cpu_if.cpu_ctlr,
            pmr: cpu_if.pmr,
            bpr: cpu_if.bpr,
            bpr1: cpu_if.bpr1,
            icc_ctlr: cpu_if.icc_ctlr,
            active_prios: cpu_if.active_prios.clone(),
        }
    }

    pub fn restore(&self, snap: &GicRedistCpuSnapshot, cpu_if: &mut GicCpuInterface) {
        let sleep = snap.waker & (1 << 1);
        self.waker.store(sleep | (sleep << 1), Ordering::Release);
        self.igroup0.store(snap.igroup0, Ordering::Release);
        self.enabled0.store(snap.enabled0, Ordering::Release);
        self.pending0.store(snap.pending0, Ordering::Release);
        self.level0.store(snap.level0, Ordering::Release);
        self.active0.store(snap.active0, Ordering::Release);
        self.icfgr1.store(snap.icfgr1, Ordering::Release);
        self.igrpmod0.store(snap.igrpmod0, Ordering::Release);
        for (i, &p) in snap.priority0.iter().enumerate() {
            self.set_priority_byte(i, p);
        }
        cpu_if.cpu_ctlr = snap.cpu_ctlr & 0x3FF;
        cpu_if.pmr = snap.pmr & 0xFF;
        cpu_if.bpr = snap.bpr & 0x7;
        cpu_if.bpr1 = snap.bpr1 & 0x7;
        cpu_if.icc_ctlr = snap.icc_ctlr & 0x7F;
        cpu_if.active_prios = snap
            .active_prios
            .iter()
            .copied()
            .filter(|&(id, _)| (id as usize) < GIC_NUM_IRQS)
            .take(GIC_NUM_IRQS)
            .collect();
    }
}

impl Default for GicRedistCpu {
    fn default() -> Self {
        Self::new()
    }
}

/// Strictly vCPU-local GICv3 CPU Interface registers (`ICC_*_EL1`).
#[derive(Debug, Clone)]
pub struct GicCpuInterface {
    pub cpu_ctlr: u32,
    pub pmr: u32,
    pub bpr: u32,
    pub bpr1: u32,
    pub icc_ctlr: u32,
    pub active_prios: Vec<(u32, u8)>,
}

impl Default for GicCpuInterface {
    fn default() -> Self {
        Self::new()
    }
}

impl GicCpuInterface {
    pub fn new() -> Self {
        Self {
            cpu_ctlr: 1 << 3, // FIQEn
            pmr: 0,
            bpr: 0,
            bpr1: 0,
            icc_ctlr: 0,
            active_prios: Vec::with_capacity(16),
        }
    }

    #[inline]
    pub fn running_priority(&self) -> u8 {
        self.active_prios.last().map_or(0xFF, |&(_, p)| p)
    }
}

/// Serializable shared GICv3 Distributor state (SPIs 32..127).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GicDistSnapshot {
    pub version: GicVersion,
    pub dist_ctlr: u32,
    pub spi_igroup: [u32; SPI_WORDS],
    pub spi_enabled: [u32; SPI_WORDS],
    pub spi_pending: [u32; SPI_WORDS],
    pub spi_level: [u32; SPI_WORDS],
    pub spi_active: [u32; SPI_WORDS],
    pub spi_priority: [u8; SPI_COUNT],
    pub spi_target: [u8; SPI_COUNT],
    pub spi_irouter: [u64; SPI_COUNT],
    pub spi_icfgr: [u32; SPI_COUNT / 16],
}

/// Serializable per-vCPU GICv3 Redistributor + CPU interface state (INTIDs 0..31).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GicRedistCpuSnapshot {
    pub waker: u32,
    pub igroup0: u32,
    pub enabled0: u32,
    pub pending0: u32,
    pub level0: u32,
    pub active0: u32,
    pub icfgr1: u32,
    pub igrpmod0: u32,
    pub priority0: [u8; 32],
    pub cpu_ctlr: u32,
    pub pmr: u32,
    pub bpr: u32,
    pub bpr1: u32,
    pub icc_ctlr: u32,
    pub active_prios: Vec<(u32, u8)>,
}

/// Lock-free multi-vCPU GICv3 Distributor (SPIs 32..127) + Redistributors (`0..num_vcpus`).
pub struct SharedGic {
    pub num_vcpus: usize,
    pub dist_ctlr: AtomicU32,
    pub spi_igroup: [AtomicU32; SPI_WORDS],
    pub spi_enabled: [AtomicU32; SPI_WORDS],
    pub spi_pending: [AtomicU32; SPI_WORDS],
    pub spi_level: [AtomicU32; SPI_WORDS],
    pub spi_active: [AtomicU32; SPI_WORDS],
    /// 96 SPI priority bytes packed as 24 `AtomicU32`s.
    pub spi_priority: [AtomicU32; SPI_COUNT / 4],
    /// 96 SPI target bytes (GICv2 compat) packed as 24 `AtomicU32`s.
    pub spi_target: [AtomicU32; SPI_COUNT / 4],
    /// 96 SPI GICv3 IROUTER registers (INTID 32..127).
    pub spi_irouter: [AtomicU64; SPI_COUNT],
    /// 6 SPI ICFGR words (words 2..8 of GICD_ICFGR).
    pub spi_icfgr: [AtomicU32; SPI_COUNT / 16],
    /// Per-vCPU redistributors (0..MAX_VCPUS).
    pub redist: [GicRedistCpu; MAX_VCPUS],
}

impl SharedGic {
    pub fn new(num_vcpus: usize) -> Self {
        let clamped = num_vcpus.clamp(1, MAX_VCPUS);
        Self {
            num_vcpus: clamped,
            dist_ctlr: AtomicU32::new(GICD_CTLR_DS),
            spi_igroup: std::array::from_fn(|_| AtomicU32::new(0)),
            spi_enabled: std::array::from_fn(|_| AtomicU32::new(0)),
            spi_pending: std::array::from_fn(|_| AtomicU32::new(0)),
            spi_level: std::array::from_fn(|_| AtomicU32::new(0)),
            spi_active: std::array::from_fn(|_| AtomicU32::new(0)),
            spi_priority: std::array::from_fn(|_| AtomicU32::new(0)),
            spi_target: std::array::from_fn(|_| AtomicU32::new(0x0101_0101)),
            spi_irouter: std::array::from_fn(|_| AtomicU64::new(0)),
            spi_icfgr: std::array::from_fn(|_| AtomicU32::new(0)),
            redist: std::array::from_fn(|_| GicRedistCpu::new()),
        }
    }

    #[inline]
    pub fn gicr_region_size(&self) -> u64 {
        (self.num_vcpus as u64) * GICR_VCPU_STRIDE
    }

    #[inline]
    fn spi_priority_byte(&self, spi_idx: usize) -> u8 {
        let w = self.spi_priority[spi_idx >> 2].load(Ordering::Relaxed);
        ((w >> ((spi_idx & 3) * 8)) & 0xFF) as u8
    }

    #[inline]
    fn set_spi_priority_byte(&self, spi_idx: usize, val: u8) {
        let shift = (spi_idx & 3) * 8;
        let mask = !(0xFFu32 << shift);
        let bits = (val as u32) << shift;
        let slot = &self.spi_priority[spi_idx >> 2];
        let mut cur = slot.load(Ordering::Relaxed);
        while let Err(next) = slot.compare_exchange_weak(
            cur,
            (cur & mask) | bits,
            Ordering::AcqRel,
            Ordering::Relaxed,
        ) {
            cur = next;
        }
    }

    #[inline]
    fn spi_target_byte(&self, spi_idx: usize) -> u8 {
        let w = self.spi_target[spi_idx >> 2].load(Ordering::Relaxed);
        ((w >> ((spi_idx & 3) * 8)) & 0xFF) as u8
    }

    #[inline]
    fn set_spi_target_byte(&self, spi_idx: usize, val: u8) {
        let shift = (spi_idx & 3) * 8;
        let mask = !(0xFFu32 << shift);
        let bits = (val as u32) << shift;
        let slot = &self.spi_target[spi_idx >> 2];
        let mut cur = slot.load(Ordering::Relaxed);
        while let Err(next) = slot.compare_exchange_weak(
            cur,
            (cur & mask) | bits,
            Ordering::AcqRel,
            Ordering::Relaxed,
        ) {
            cur = next;
        }
    }

    #[inline]
    fn spi_is_edge(&self, spi_idx: usize) -> bool {
        let word = spi_idx / 16;
        let shift = (spi_idx % 16) * 2 + 1;
        ((self.spi_icfgr[word].load(Ordering::Relaxed) >> shift) & 1) != 0
    }

    /// Return whether SPI `spi_idx` (0-based, INTID = spi_idx + 32) routes to `vcpu_id`.
    #[inline]
    pub fn spi_routes_to(&self, spi_idx: usize, vcpu_id: usize) -> bool {
        let r = self.spi_irouter[spi_idx].load(Ordering::Relaxed);
        if (r & (1u64 << 31)) != 0 {
            // IRM=1: 1-of-N routing; any online vCPU may claim it.
            return true;
        }
        let aff_hi = r & 0x00FF_00FF_FF00;
        let aff0 = (r & 0xFF) as usize;
        if aff_hi == 0 && aff0 < self.num_vcpus {
            aff0 == vcpu_id
        } else {
            vcpu_id == 0
        }
    }

    /// Return the primary target vCPU to wake when SPI `spi_idx` asserts.
    #[inline]
    pub fn spi_wake_target(&self, spi_idx: usize) -> usize {
        let r = self.spi_irouter[spi_idx].load(Ordering::Relaxed);
        if (r & (1u64 << 31)) != 0 {
            return 0;
        }
        let aff_hi = r & 0x00FF_00FF_FF00;
        let aff0 = (r & 0xFF) as usize;
        if aff_hi == 0 && aff0 < self.num_vcpus {
            aff0
        } else {
            0
        }
    }

    /// Drive an SPI line (0-based -> INTID = spi + 32). Returns `Some(target_vcpu)` when
    /// newly asserted so the caller can wake the target vCPU.
    pub fn set_spi_level(&self, spi: u32, asserted: bool) -> Option<usize> {
        let spi_idx = spi as usize;
        if spi_idx >= SPI_COUNT {
            return None;
        }
        let w = spi_idx / 32;
        let bit = 1u32 << (spi_idx % 32);
        if asserted {
            let prev = self.spi_level[w].fetch_or(bit, Ordering::Release);
            if (prev & bit) == 0 {
                if self.spi_is_edge(spi_idx) {
                    self.spi_pending[w].fetch_or(bit, Ordering::Release);
                }
                return Some(self.spi_wake_target(spi_idx));
            }
            None
        } else {
            self.spi_level[w].fetch_and(!bit, Ordering::Release);
            None
        }
    }

    /// Latch an edge-triggered SPI (0-based -> INTID = spi + 32) for GICv2m MSI-X `SETSPI_NS`.
    pub fn pulse_spi(&self, spi: u32) -> Option<usize> {
        let spi_idx = spi as usize;
        if spi_idx >= SPI_COUNT {
            return None;
        }
        let w = spi_idx / 32;
        let bit = 1u32 << (spi_idx % 32);
        self.spi_pending[w].fetch_or(bit, Ordering::SeqCst);
        Some(self.spi_wake_target(spi_idx))
    }

    #[inline]
    fn grp0_enabled(&self, cpu_if: &GicCpuInterface) -> bool {
        (self.dist_ctlr.load(Ordering::Acquire) & 1) != 0 && (cpu_if.cpu_ctlr & 1) != 0
    }

    #[inline]
    fn grp1_enabled(&self, cpu_if: &GicCpuInterface) -> bool {
        let d = self.dist_ctlr.load(Ordering::Acquire);
        let dist_g1 = (d & 2) != 0 || (d & 4) != 0;
        dist_g1 && (cpu_if.cpu_ctlr & 2) != 0
    }

    /// Compute highest-priority pending interrupt visible to `vcpu_id`.
    pub fn highest_pending(
        &self,
        vcpu_id: usize,
        cpu_if: &GicCpuInterface,
        group_filter: Option<bool>,
    ) -> Option<(u32, u8, bool)> {
        let g0_en = self.grp0_enabled(cpu_if);
        let g1_en = self.grp1_enabled(cpu_if);
        if !g0_en && !g1_en {
            return None;
        }
        let pmr = (cpu_if.pmr & 0xFF) as u8;
        let limit = pmr.min(cpu_if.running_priority());
        if limit == 0 {
            return None;
        }

        let mut best: Option<(u32, u8, bool)> = None;

        // Banked SGIs + PPIs (INTID 0..31)
        let rd = &self.redist[vcpu_id];
        let eff0 = (rd.pending0.load(Ordering::Acquire) | rd.level0.load(Ordering::Acquire))
            & rd.enabled0.load(Ordering::Acquire)
            & !rd.active0.load(Ordering::Acquire);
        if eff0 != 0 {
            let igroup0 = rd.igroup0.load(Ordering::Acquire);
            let mut bits = eff0;
            while bits != 0 {
                let id = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let g1 = ((igroup0 >> id) & 1) != 0;
                if (g1 && !g1_en) || (!g1 && !g0_en) {
                    continue;
                }
                if let Some(want_g1) = group_filter {
                    if g1 != want_g1 {
                        continue;
                    }
                }
                let prio = rd.priority_byte(id);
                if prio < limit && best.is_none_or(|(_, bp, _)| prio < bp) {
                    best = Some((id as u32, prio, g1));
                }
            }
        }

        // Shared SPIs (INTID 32..127)
        for w in 0..SPI_WORDS {
            let eff = (self.spi_pending[w].load(Ordering::Acquire)
                | self.spi_level[w].load(Ordering::Acquire))
                & self.spi_enabled[w].load(Ordering::Acquire)
                & !self.spi_active[w].load(Ordering::Acquire);
            if eff == 0 {
                continue;
            }
            let igroup = self.spi_igroup[w].load(Ordering::Acquire);
            let mut bits = eff;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let spi_idx = w * 32 + tz;
                if !self.spi_routes_to(spi_idx, vcpu_id) {
                    continue;
                }
                let g1 = ((igroup >> tz) & 1) != 0;
                if (g1 && !g1_en) || (!g1 && !g0_en) {
                    continue;
                }
                if let Some(want_g1) = group_filter {
                    if g1 != want_g1 {
                        continue;
                    }
                }
                let prio = self.spi_priority_byte(spi_idx);
                if prio < limit && best.is_none_or(|(_, bp, _)| prio < bp) {
                    best = Some(((spi_idx + 32) as u32, prio, g1));
                }
            }
        }

        best
    }

    #[inline]
    pub fn has_pending_fiq(&self, vcpu_id: usize, cpu_if: &GicCpuInterface) -> bool {
        self.highest_pending(vcpu_id, cpu_if, Some(false)).is_some()
    }

    #[inline]
    pub fn has_pending_irq(&self, vcpu_id: usize, cpu_if: &GicCpuInterface) -> bool {
        self.highest_pending(vcpu_id, cpu_if, Some(true)).is_some()
    }

    #[inline]
    pub fn has_pending_any(&self, vcpu_id: usize, cpu_if: &GicCpuInterface) -> bool {
        self.highest_pending(vcpu_id, cpu_if, None).is_some()
    }

    /// Acknowledge highest-priority pending Group 0 (`is_group1 = false`) or Group 1 (`true`).
    pub fn icc_iar(&self, vcpu_id: usize, cpu_if: &mut GicCpuInterface, is_group1: bool) -> u64 {
        loop {
            let Some((intid, prio, _)) =
                self.highest_pending(vcpu_id, cpu_if, Some(is_group1))
            else {
                return SPURIOUS_INTID as u64;
            };
            let id = intid as usize;
            if id < 32 {
                let bit = 1u32 << id;
                let rd = &self.redist[vcpu_id];
                let prev = rd.active0.fetch_or(bit, Ordering::AcqRel);
                if (prev & bit) != 0 {
                    continue;
                }
                rd.pending0.fetch_and(!bit, Ordering::SeqCst);
                cpu_if.active_prios.push((intid, prio));
                return intid as u64;
            } else {
                let spi_idx = id - 32;
                let w = spi_idx / 32;
                let bit = 1u32 << (spi_idx % 32);
                let prev = self.spi_active[w].fetch_or(bit, Ordering::AcqRel);
                if (prev & bit) != 0 {
                    // Another vCPU claimed this 1-of-N SPI concurrently; rescan.
                    continue;
                }
                self.spi_pending[w].fetch_and(!bit, Ordering::SeqCst);
                cpu_if.active_prios.push((intid, prio));
                return intid as u64;
            }
        }
    }

    pub fn icc_eoir(&self, vcpu_id: usize, cpu_if: &mut GicCpuInterface, val: u64) {
        let intid = (val as u32) & 0x3FF;
        let eoi_mode = (cpu_if.icc_ctlr & (1 << 1)) != 0;
        if let Some(pos) = cpu_if.active_prios.iter().rposition(|&(id, _)| id == intid) {
            cpu_if.active_prios.remove(pos);
        }
        if !eoi_mode {
            self.deactivate_intid(vcpu_id, intid);
        }
    }

    pub fn deactivate_intid(&self, vcpu_id: usize, intid: u32) {
        let id = intid as usize;
        if id < 32 {
            self.redist[vcpu_id]
                .active0
                .fetch_and(!(1u32 << id), Ordering::Release);
        } else if id < GIC_NUM_IRQS {
            let spi_idx = id - 32;
            self.spi_active[spi_idx / 32]
                .fetch_and(!(1u32 << (spi_idx % 32)), Ordering::Release);
        }
    }

    /// Decode `ICC_SGI0R_EL1` or `ICC_SGI1R_EL1` and return a bitmask of target vCPUs signaled.
    pub fn write_icc_sgir(&self, sender_vcpu: usize, val: u64) -> u32 {
        let intid = ((val >> 24) & 0xF) as u32;
        let irm = ((val >> 40) & 1) != 0;
        let aff1 = (val >> 16) & 0xFF;
        let aff2 = (val >> 32) & 0xFF;
        let aff3 = (val >> 48) & 0xFF;
        let target_list = (val & 0xFFFF) as u32;
        let sgi_bit = 1u32 << intid;

        let mut woke_mask = 0u32;
        if irm {
            for (target, redist) in self.redist.iter().enumerate().take(self.num_vcpus) {
                if target != sender_vcpu {
                    redist.pending0.fetch_or(sgi_bit, Ordering::SeqCst);
                    woke_mask |= 1u32 << target;
                }
            }
        } else if aff1 == 0 && aff2 == 0 && aff3 == 0 {
            for (target, redist) in self.redist.iter().enumerate().take(self.num_vcpus) {
                if (target_list & (1u32 << target)) != 0 {
                    // Self-IPI is explicitly permitted and required by XNU PDArmCPU.cpp:419-428.
                    redist.pending0.fetch_or(sgi_bit, Ordering::SeqCst);
                    woke_mask |= 1u32 << target;
                }
            }
        }
        woke_mask
    }

    // ---- MMIO: GICD ----

    pub fn read_dist(&self, vcpu_id: usize, offset: u64, size: usize) -> u64 {
        if (0x6000..0x8000).contains(&offset) {
            let idx = ((offset - 0x6000) / 8) as usize;
            let val = if (32..GIC_NUM_IRQS).contains(&idx) {
                self.spi_irouter[idx - 32].load(Ordering::Acquire)
            } else {
                0
            };
            if size == 8 {
                return val;
            }
            let shift = ((offset & 7) * 8) as u32;
            let mask = if size == 4 {
                0xFFFF_FFFF
            } else {
                (1u64 << (size * 8)) - 1
            };
            return (val >> shift) & mask;
        }

        let aligned = offset & !3;
        let shift = ((offset & 3) * 8) as u32;
        let word = self.read_dist_u32(vcpu_id, aligned);
        let mask = match size {
            1 => 0xFF,
            2 => 0xFFFF,
            _ => 0xFFFF_FFFF,
        };
        ((word >> shift) & mask) as u64
    }

    fn read_dist_u32(&self, vcpu_id: usize, off: u64) -> u32 {
        let rd = &self.redist[vcpu_id];
        match off {
            0x000 => self.dist_ctlr.load(Ordering::Acquire),
            0x004 => {
                // ITLinesNumber = 3 (128 IRQs), CPUNumber = (num_vcpus - 1).min(7)
                let it_lines = ((GIC_NUM_IRQS / 32) - 1) as u32;
                let cpu_num = ((self.num_vcpus.saturating_sub(1)).min(7) as u32) << 5;
                it_lines | cpu_num
            }
            0x008 => 0x0200_043B,
            0x080..=0x0FC => {
                let idx = ((off - 0x080) >> 2) as usize;
                if idx == 0 {
                    rd.igroup0.load(Ordering::Acquire)
                } else if idx - 1 < SPI_WORDS {
                    self.spi_igroup[idx - 1].load(Ordering::Acquire)
                } else {
                    0
                }
            }
            0x100..=0x17C | 0x180..=0x1FC => {
                let base = if off < 0x180 { 0x100 } else { 0x180 };
                let idx = ((off - base) >> 2) as usize;
                if idx == 0 {
                    rd.enabled0.load(Ordering::Acquire)
                } else if idx - 1 < SPI_WORDS {
                    self.spi_enabled[idx - 1].load(Ordering::Acquire)
                } else {
                    0
                }
            }
            0x200..=0x27C | 0x280..=0x2FC => {
                let base = if off < 0x280 { 0x200 } else { 0x280 };
                let idx = ((off - base) >> 2) as usize;
                if idx == 0 {
                    rd.pending0.load(Ordering::Acquire) | rd.level0.load(Ordering::Acquire)
                } else if idx - 1 < SPI_WORDS {
                    self.spi_pending[idx - 1].load(Ordering::Acquire)
                        | self.spi_level[idx - 1].load(Ordering::Acquire)
                } else {
                    0
                }
            }
            0x300..=0x37C | 0x380..=0x3FC => {
                let base = if off < 0x380 { 0x300 } else { 0x380 };
                let idx = ((off - base) >> 2) as usize;
                if idx == 0 {
                    rd.active0.load(Ordering::Acquire)
                } else if idx - 1 < SPI_WORDS {
                    self.spi_active[idx - 1].load(Ordering::Acquire)
                } else {
                    0
                }
            }
            0x400..=0x7FC => {
                let base = (off - 0x400) as usize;
                let mut v = 0u32;
                for i in 0..4 {
                    let id = base + i;
                    let p = if id < 32 {
                        rd.priority_byte(id)
                    } else if id < GIC_NUM_IRQS {
                        self.spi_priority_byte(id - 32)
                    } else {
                        0
                    };
                    v |= (p as u32) << (i * 8);
                }
                v
            }
            0x800..=0xBFC => {
                let base = (off - 0x800) as usize;
                let mut v = 0u32;
                for i in 0..4 {
                    let id = base + i;
                    let t = if id < 32 {
                        1u8 << (vcpu_id.min(7))
                    } else if id < GIC_NUM_IRQS {
                        self.spi_target_byte(id - 32)
                    } else {
                        0
                    };
                    v |= (t as u32) << (i * 8);
                }
                v
            }
            0xC00..=0xCFC => {
                let idx = ((off - 0xC00) >> 2) as usize;
                match idx {
                    0 => 0xAAAA_AAAA,
                    1 => rd.icfgr1.load(Ordering::Acquire),
                    n if n - 2 < self.spi_icfgr.len() => {
                        self.spi_icfgr[n - 2].load(Ordering::Acquire)
                    }
                    _ => 0,
                }
            }
            0xFE0 | 0xFFE0 => 0x90,
            0xFE4 | 0xFFE4 => 0xB4,
            0xFE8 | 0xFFE8 => 0x3B, // ArchRev = 3
            0xFEC | 0xFFEC => 0x00,
            0xFF0 | 0xFFF0 => 0x0D,
            0xFF4 | 0xFFF4 => 0xF0,
            0xFF8 | 0xFFF8 => 0x05,
            0xFFC | 0xFFFC => 0xB1,
            _ => 0,
        }
    }

    /// Write GICD register. Returns a bitmask of vCPUs that should be woken if any pending IRQ changed.
    pub fn write_dist(&self, vcpu_id: usize, offset: u64, size: usize, val: u64) -> u32 {
        if (0x6000..0x8000).contains(&offset) {
            let idx = ((offset - 0x6000) / 8) as usize;
            if (32..GIC_NUM_IRQS).contains(&idx) {
                let spi_idx = idx - 32;
                if size == 8 {
                    self.spi_irouter[spi_idx].store(val, Ordering::Release);
                } else {
                    let shift = ((offset & 7) * 8) as u32;
                    let mask = if size == 4 {
                        0xFFFF_FFFF
                    } else {
                        (1u64 << (size * 8)) - 1
                    };
                    let slot = &self.spi_irouter[spi_idx];
                    let mut cur = slot.load(Ordering::Relaxed);
                    while let Err(next) = slot.compare_exchange_weak(
                        cur,
                        (cur & !(mask << shift)) | ((val & mask) << shift),
                        Ordering::AcqRel,
                        Ordering::Relaxed,
                    ) {
                        cur = next;
                    }
                }
                let target = self.spi_wake_target(spi_idx);
                return 1u32 << target;
            }
            return 0;
        }

        let rd = &self.redist[vcpu_id];
        if (0x400..0x800).contains(&offset) {
            let base = (offset - 0x400) as usize;
            for i in 0..size.min(4) {
                let id = base + i;
                let byte = ((val >> (i * 8)) & 0xFF) as u8;
                if id < 32 {
                    rd.set_priority_byte(id, byte);
                } else if id < GIC_NUM_IRQS {
                    self.set_spi_priority_byte(id - 32, byte);
                }
            }
            return 0;
        }
        if (0x800..0xC00).contains(&offset) {
            let base = (offset - 0x800) as usize;
            for i in 0..size.min(4) {
                let id = base + i;
                if (32..GIC_NUM_IRQS).contains(&id) {
                    self.set_spi_target_byte(id - 32, ((val >> (i * 8)) & 0xFF) as u8);
                }
            }
            return 0;
        }

        let off = offset & !3;
        let v = val as u32;
        match off {
            0x000 => {
                self.dist_ctlr
                    .store((v & 0x37) | GICD_CTLR_DS, Ordering::Release);
                return (1u32 << self.num_vcpus) - 1;
            }
            0x080..=0x0FC => {
                let idx = ((off - 0x080) >> 2) as usize;
                if idx == 0 {
                    rd.igroup0.store(v, Ordering::Release);
                } else if idx - 1 < SPI_WORDS {
                    self.spi_igroup[idx - 1].store(v, Ordering::Release);
                }
            }
            0x100..=0x17C => {
                let idx = ((off - 0x100) >> 2) as usize;
                if idx == 0 {
                    rd.enabled0.fetch_or(v, Ordering::Release);
                    return 1u32 << vcpu_id;
                } else if idx - 1 < SPI_WORDS {
                    self.spi_enabled[idx - 1].fetch_or(v, Ordering::Release);
                    return (1u32 << self.num_vcpus) - 1;
                }
            }
            0x180..=0x1FC => {
                let idx = ((off - 0x180) >> 2) as usize;
                if idx == 0 {
                    rd.enabled0.fetch_and(!v, Ordering::Release);
                } else if idx - 1 < SPI_WORDS {
                    self.spi_enabled[idx - 1].fetch_and(!v, Ordering::Release);
                }
            }
            0x200..=0x27C => {
                let idx = ((off - 0x200) >> 2) as usize;
                if idx == 0 {
                    rd.pending0.fetch_or(v, Ordering::Release);
                    return 1u32 << vcpu_id;
                } else if idx - 1 < SPI_WORDS {
                    self.spi_pending[idx - 1].fetch_or(v, Ordering::Release);
                    return (1u32 << self.num_vcpus) - 1;
                }
            }
            0x280..=0x2FC => {
                let idx = ((off - 0x280) >> 2) as usize;
                if idx == 0 {
                    rd.pending0.fetch_and(!v, Ordering::Release);
                } else if idx - 1 < SPI_WORDS {
                    self.spi_pending[idx - 1].fetch_and(!v, Ordering::Release);
                }
            }
            0x300..=0x37C => {
                let idx = ((off - 0x300) >> 2) as usize;
                if idx == 0 {
                    rd.active0.fetch_or(v, Ordering::Release);
                } else if idx - 1 < SPI_WORDS {
                    self.spi_active[idx - 1].fetch_or(v, Ordering::Release);
                }
            }
            0x380..=0x3FC => {
                let idx = ((off - 0x380) >> 2) as usize;
                if idx == 0 {
                    rd.active0.fetch_and(!v, Ordering::Release);
                } else if idx - 1 < SPI_WORDS {
                    self.spi_active[idx - 1].fetch_and(!v, Ordering::Release);
                }
            }
            0xC00..=0xCFC => {
                let idx = ((off - 0xC00) >> 2) as usize;
                if idx == 1 {
                    rd.icfgr1.store(v, Ordering::Release);
                } else if idx >= 2 && idx - 2 < self.spi_icfgr.len() {
                    self.spi_icfgr[idx - 2].store(v, Ordering::Release);
                }
            }
            _ => {}
        }
        0
    }

    // ---- MMIO: GICR (`0x20000` stride per vCPU) ----

    pub fn read_redist(&self, offset: u64, size: usize) -> u64 {
        let target_cpu = (offset / GICR_VCPU_STRIDE) as usize;
        if target_cpu >= self.num_vcpus {
            return 0;
        }
        let frame_off = offset % GICR_VCPU_STRIDE;
        let rd = &self.redist[target_cpu];

        if frame_off < 0x10000 {
            if (0x0008..0x0010).contains(&frame_off) {
                // GICR_TYPER:
                //   [63:32] Affinity_Value (Aff0 = target_cpu, Aff1..3 = 0)
                //   [23:8]  Processor_Number = target_cpu
                //   [4]     Last = 1 ONLY on target_cpu == num_vcpus - 1
                let last: u64 = if target_cpu + 1 == self.num_vcpus {
                    1 << 4
                } else {
                    0
                };
                let typer: u64 = ((target_cpu as u64) << 32) | ((target_cpu as u64) << 8) | last;
                if size == 8 {
                    return typer;
                }
                let shift = ((frame_off & 7) * 8) as u32;
                let mask = if size == 4 {
                    0xFFFF_FFFF
                } else {
                    (1u64 << (size * 8)) - 1
                };
                return (typer >> shift) & mask;
            }
            let word = match frame_off & !3 {
                0x0000 => 0,           // GICR_CTLR
                0x0004 => 0x0200_043B, // GICR_IIDR
                0x0014 => rd.waker.load(Ordering::Acquire),
                0xFFE0 => 0x90,
                0xFFE4 => 0xB4,
                0xFFE8 => 0x3B, // ArchRev = 3
                0xFFEC => 0x00,
                0xFFF0 => 0x0D,
                0xFFF4 => 0xF0,
                0xFFF8 => 0x05,
                0xFFFC => 0xB1,
                _ => 0,
            };
            let shift = ((frame_off & 3) * 8) as u32;
            let mask = match size {
                1 => 0xFF,
                2 => 0xFFFF,
                _ => 0xFFFF_FFFF,
            };
            return ((word >> shift) & mask) as u64;
        }

        let sgi_off = frame_off - 0x10000;
        if (0x0400..0x0420).contains(&sgi_off) {
            let base = (sgi_off - 0x0400) as usize;
            let mut v = 0u64;
            for i in 0..size.min(4) {
                if base + i < 32 {
                    v |= (rd.priority_byte(base + i) as u64) << (i * 8);
                }
            }
            return v;
        }
        let word = match sgi_off & !3 {
            0x0080 => rd.igroup0.load(Ordering::Acquire),
            0x0100 | 0x0180 => rd.enabled0.load(Ordering::Acquire),
            0x0200 | 0x0280 => rd.pending0.load(Ordering::Acquire) | rd.level0.load(Ordering::Acquire),
            0x0300 | 0x0380 => rd.active0.load(Ordering::Acquire),
            0x0C00 => 0xAAAA_AAAA,
            0x0C04 => rd.icfgr1.load(Ordering::Acquire),
            0x0D00 => rd.igrpmod0.load(Ordering::Acquire),
            _ => 0,
        };
        let shift = ((sgi_off & 3) * 8) as u32;
        let mask = match size {
            1 => 0xFF,
            2 => 0xFFFF,
            _ => 0xFFFF_FFFF,
        };
        ((word >> shift) & mask) as u64
    }

    /// Write GICR register. Returns `Some(target_cpu)` if that vCPU should be woken.
    pub fn write_redist(&self, offset: u64, size: usize, val: u64) -> Option<usize> {
        let target_cpu = (offset / GICR_VCPU_STRIDE) as usize;
        if target_cpu >= self.num_vcpus {
            return None;
        }
        let frame_off = offset % GICR_VCPU_STRIDE;
        let rd = &self.redist[target_cpu];

        if frame_off < 0x10000 {
            if (frame_off & !3) == 0x0014 {
                let sleep = (val as u32) & (1 << 1);
                rd.waker.store(sleep | (sleep << 1), Ordering::Release);
            }
            return None;
        }

        let sgi_off = frame_off - 0x10000;
        if (0x0400..0x0420).contains(&sgi_off) {
            let base = (sgi_off - 0x0400) as usize;
            for i in 0..size.min(4) {
                if base + i < 32 {
                    rd.set_priority_byte(base + i, ((val >> (i * 8)) & 0xFF) as u8);
                }
            }
            return Some(target_cpu);
        }

        let v = val as u32;
        match sgi_off & !3 {
            0x0080 => {
                rd.igroup0.store(v, Ordering::Release);
                Some(target_cpu)
            }
            0x0100 => {
                rd.enabled0.fetch_or(v, Ordering::Release);
                Some(target_cpu)
            }
            0x0180 => {
                rd.enabled0.fetch_and(!v, Ordering::Release);
                None
            }
            0x0200 => {
                rd.pending0.fetch_or(v, Ordering::Release);
                Some(target_cpu)
            }
            0x0280 => {
                rd.pending0.fetch_and(!v, Ordering::Release);
                None
            }
            0x0300 => {
                rd.active0.fetch_or(v, Ordering::Release);
                None
            }
            0x0380 => {
                rd.active0.fetch_and(!v, Ordering::Release);
                Some(target_cpu)
            }
            0x0C04 => {
                rd.icfgr1.store(v, Ordering::Release);
                None
            }
            0x0D00 => {
                rd.igrpmod0.store(v, Ordering::Release);
                None
            }
            _ => None,
        }
    }

    pub fn snapshot_dist(&self) -> GicDistSnapshot {
        let mut spi_priority = [0u8; SPI_COUNT];
        let mut spi_target = [0u8; SPI_COUNT];
        for i in 0..SPI_COUNT {
            spi_priority[i] = self.spi_priority_byte(i);
            spi_target[i] = self.spi_target_byte(i);
        }
        GicDistSnapshot {
            version: GicVersion::V3,
            dist_ctlr: self.dist_ctlr.load(Ordering::Acquire),
            spi_igroup: std::array::from_fn(|i| self.spi_igroup[i].load(Ordering::Acquire)),
            spi_enabled: std::array::from_fn(|i| self.spi_enabled[i].load(Ordering::Acquire)),
            spi_pending: std::array::from_fn(|i| self.spi_pending[i].load(Ordering::Acquire)),
            spi_level: std::array::from_fn(|i| self.spi_level[i].load(Ordering::Acquire)),
            spi_active: std::array::from_fn(|i| self.spi_active[i].load(Ordering::Acquire)),
            spi_priority,
            spi_target,
            spi_irouter: std::array::from_fn(|i| self.spi_irouter[i].load(Ordering::Acquire)),
            spi_icfgr: std::array::from_fn(|i| self.spi_icfgr[i].load(Ordering::Acquire)),
        }
    }

    pub fn restore_dist(&self, snap: &GicDistSnapshot) {
        self.dist_ctlr
            .store((snap.dist_ctlr & 0x37) | GICD_CTLR_DS, Ordering::Release);
        for i in 0..SPI_WORDS {
            self.spi_igroup[i].store(snap.spi_igroup[i], Ordering::Release);
            self.spi_enabled[i].store(snap.spi_enabled[i], Ordering::Release);
            self.spi_pending[i].store(snap.spi_pending[i], Ordering::Release);
            self.spi_level[i].store(snap.spi_level[i], Ordering::Release);
            self.spi_active[i].store(snap.spi_active[i], Ordering::Release);
        }
        for i in 0..SPI_COUNT {
            self.set_spi_priority_byte(i, snap.spi_priority[i]);
            self.set_spi_target_byte(i, snap.spi_target[i]);
            self.spi_irouter[i].store(snap.spi_irouter[i], Ordering::Release);
        }
        for (i, &v) in snap.spi_icfgr.iter().enumerate() {
            self.spi_icfgr[i].store(v, Ordering::Release);
        }
    }
}

/// Granular cross-vCPU TLB / IC shootdown operation recorded in `SmpShared`'s shootdown ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TlbShootdownOp {
    /// Full TLB + fetch cache flush (`TLBI VMALLE1IS`, `SCTLR`/`TCR` change, or ring overflow).
    All,
    /// Non-global ASID flush (`TLBI ASIDE1IS`), preserving global kernel `TTBR1` entries.
    Asid(u16),
    /// Targeted VA flush (`TLBI VAE1IS`/`VALE1IS`/`VAAE1IS`/`VAALE1IS`), preserving unrelated TLB entries.
    Va { va: u64, asid: Option<u16> },
    /// Instruction-cache synchronization (`IC IALLUIS`/`IC *IS`): flushes fetch cache without nuking data TLBs.
    IcSync,
    /// Mark matching Fast-TLB entries for 4 KiB physical page `pa_4k` with `HAS_JIT_CODE` (SMC protection).
    ProtectPa(u64),
}

const TLBI_RING_SIZE: usize = 64;

struct TlbShootdownRing {
    entries: [(u64, TlbShootdownOp); TLBI_RING_SIZE],
}

impl TlbShootdownRing {
    const fn new() -> Self {
        Self {
            entries: [(0, TlbShootdownOp::All); TLBI_RING_SIZE],
        }
    }
}

/// Per-vCPU shared control block for PSCI boot, wakeups, TLB shootdowns, and live telemetry.
#[repr(C, align(64))]
pub struct VcpuControlBlock {
    pub state: AtomicU32,
    pub wake_futex: AtomicU32,
    pub boot_pc: AtomicU64,
    pub boot_x0: AtomicU64,
    pub tlb_ack_epoch: AtomicU64,
    pub insn_count_shared: AtomicU64,
    pub pc_shared: AtomicU64,
    pub next_deadline_ticks: AtomicU64,
    /// Latest `jit_install_posted_seq` observed & installed by this secondary vCPU worker.
    pub jit_install_seen_seq: AtomicU64,
    /// Latest `jit_smc_epoch` drained onto this vCPU's local JIT tables.
    pub jit_smc_ack_epoch: AtomicU64,
    #[cfg(not(target_family = "wasm"))]
    native_wake: NativeWake,
}

impl VcpuControlBlock {
    pub fn new(initial_state: u32) -> Self {
        Self {
            state: AtomicU32::new(initial_state),
            wake_futex: AtomicU32::new(0),
            boot_pc: AtomicU64::new(0),
            boot_x0: AtomicU64::new(0),
            tlb_ack_epoch: AtomicU64::new(0),
            insn_count_shared: AtomicU64::new(0),
            pc_shared: AtomicU64::new(0),
            next_deadline_ticks: AtomicU64::new(u64::MAX),
            jit_install_seen_seq: AtomicU64::new(0),
            jit_smc_ack_epoch: AtomicU64::new(1),
            #[cfg(not(target_family = "wasm"))]
            native_wake: NativeWake::new(),
        }
    }

    #[inline]
    pub fn wake(&self) {
        #[cfg(not(target_family = "wasm"))]
        atomic_notify32(&self.wake_futex, &self.native_wake);
        #[cfg(target_family = "wasm")]
        atomic_notify32(&self.wake_futex);
    }

    #[inline]
    pub fn wait_timeout_ns(&self, expected: u32, timeout_ns: u64) {
        #[cfg(not(target_family = "wasm"))]
        atomic_wait32(&self.wake_futex, expected, timeout_ns, &self.native_wake);
        #[cfg(target_family = "wasm")]
        atomic_wait32(&self.wake_futex, expected, timeout_ns);
    }
}

#[cfg(all(target_family = "wasm", target_feature = "atomics"))]
#[link(wasm_import_module = "env")]
extern "C" {
    /// Host monotonic elapsed milliseconds since a shared origin (`performance.timeOrigin + performance.now() - origin`).
    fn host_now_ms() -> f64;
}

/// Shared monotonic 24 MHz ARM Generic Timer counter across all vCPUs.
///
/// Guarantees `CNTVCT_EL0` / `CNTPCT_EL0` is strictly monotonic across all vCPUs
/// so XNU's `rtclock` / `mach_absolute_time()` never moves backwards across thread migrations.
///
/// Supports two pacing modes:
/// 1. Deterministic mode (default for `cli-runner` / unit tests): advances proportionally to
///    guest instructions (`delta_insns / (4 * running_vcpus)`), keeping `.kwsn` v2 baking fast
///    and deterministic with zero `lock_ticket` panics.
/// 2. Wall-clock paced mode (browser interactive SMP): advances at `min(1.0x real 24 MHz wall
///    time, instruction-paced progress)` with a 10 ms single-step/lead cap. High-MIPS Kirito JIT
///    (10k-50k+ MIPS across 16 cores) stays locked to 1.0x real time with zero timer-IRQ storms
///    and zero cross-core cache-line contention, while slow interpreter boots or browser pauses
///    never trip XNU's 125 ms `lock_ticket.c:413` spinlock timeout.
pub struct SmpClock {
    /// Strictly monotonic shared 24 MHz counter ticks.
    virtual_ticks: AtomicU64,
    /// Maximum ticks allowed by host wall-clock time when `wall_clock_enabled` is true.
    wall_ceiling_ticks: AtomicU64,
    /// Host monotonic ns anchored for active wall-clock ceiling & all-WFI idle (`0` = unanchored).
    last_wall_ns: AtomicU64,
    /// Last host nanosecond timestamp supplied on wasm32 (`host_now_ms` / `vm_step_batch_with_time`).
    wasm_host_ns: AtomicU64,
    /// True when browser host wall-clock pacing caps virtual time at 1.0x real time.
    wall_clock_enabled: AtomicBool,
    /// Reference epoch on native hosts.
    #[cfg(not(target_family = "wasm"))]
    origin: Instant,
}

impl SmpClock {
    pub fn new(initial_ticks: u64) -> Self {
        Self {
            virtual_ticks: AtomicU64::new(initial_ticks),
            wall_ceiling_ticks: AtomicU64::new(initial_ticks),
            last_wall_ns: AtomicU64::new(0),
            wasm_host_ns: AtomicU64::new(0),
            wall_clock_enabled: AtomicBool::new(false),
            #[cfg(not(target_family = "wasm"))]
            origin: Instant::now(),
        }
    }

    /// Enable or disable 1.0x host wall-clock pacing ceiling for active SMP execution.
    #[inline]
    pub fn set_wall_clock_enabled(&self, enabled: bool) {
        self.wall_clock_enabled.store(enabled, Ordering::Release);
        if enabled {
            let cur = self.virtual_ticks.load(Ordering::Acquire);
            self.wall_ceiling_ticks.fetch_max(cur, Ordering::AcqRel);
        }
    }

    #[inline(always)]
    pub fn is_wall_clock_enabled(&self) -> bool {
        self.wall_clock_enabled.load(Ordering::Acquire)
    }

    #[inline]
    fn host_elapsed_ns(&self) -> u64 {
        #[cfg(not(target_family = "wasm"))]
        {
            self.origin.elapsed().as_nanos() as u64
        }
        #[cfg(all(target_family = "wasm", target_feature = "atomics"))]
        {
            let ms = unsafe { host_now_ms() };
            if ms.is_finite() && ms > 0.0 {
                let ns = (ms * 1_000_000.0) as u64;
                let prev = self.wasm_host_ns.fetch_max(ns, Ordering::Relaxed);
                prev.max(ns)
            } else {
                self.wasm_host_ns.load(Ordering::Relaxed)
            }
        }
        #[cfg(all(target_family = "wasm", not(target_feature = "atomics")))]
        {
            self.wasm_host_ns.load(Ordering::Relaxed)
        }
    }

    /// Record latest host monotonic ns without consuming `last_wall_ns` (used while all vCPUs are WFI).
    #[inline]
    pub fn record_host_ns(&self, now_ns: u64) {
        if now_ns != 0 {
            self.wasm_host_ns.fetch_max(now_ns, Ordering::Relaxed);
        }
    }

    /// Update host monotonic clock from nanoseconds and advance the wall-clock ceiling if enabled.
    #[inline]
    pub fn update_host_ns(&self, now_ns: u64) {
        if now_ns == 0 {
            return;
        }
        let prev = self.wasm_host_ns.fetch_max(now_ns, Ordering::Relaxed);
        let mono_ns = prev.max(now_ns);
        if self.wall_clock_enabled.load(Ordering::Relaxed) {
            let _ = self.sync_wall_clock_ns(mono_ns);
        }
    }

    /// Update host monotonic clock from milliseconds (used on `wasm32` via `performance.now()`).
    #[inline]
    pub fn update_host_ms(&self, now_ms: f64) {
        if now_ms.is_finite() && now_ms > 0.0 {
            let ns = (now_ms * 1_000_000.0) as u64;
            self.update_host_ns(ns);
        }
    }

    /// Sample the host monotonic clock and update the 1.0x wall-clock ceiling when enabled.
    #[inline]
    pub fn sample_wall_clock(&self) {
        if !self.wall_clock_enabled.load(Ordering::Relaxed) {
            return;
        }
        let now_ns = self.host_elapsed_ns();
        if now_ns != 0 {
            let _ = self.sync_wall_clock_ns(now_ns);
        }
    }

    /// Advance the 1.0x real-time wall-clock ceiling to `now_ns` (capped at 10 ms per step/lead).
    pub fn sync_wall_clock_ns(&self, now_ns: u64) -> u64 {
        if now_ns == 0 {
            return self.wall_ceiling_ticks.load(Ordering::Acquire);
        }
        let prev_ns = self.last_wall_ns.load(Ordering::Acquire);
        if prev_ns == 0 {
            if self
                .last_wall_ns
                .compare_exchange(0, now_ns, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                let cur = self.virtual_ticks.load(Ordering::Acquire);
                let prev_ceil = self.wall_ceiling_ticks.fetch_max(cur, Ordering::AcqRel);
                return prev_ceil.max(cur);
            }
            return self.wall_ceiling_ticks.load(Ordering::Acquire);
        }
        if now_ns <= prev_ns {
            return self.wall_ceiling_ticks.load(Ordering::Acquire);
        }
        let raw_delta_ns = now_ns - prev_ns;
        if raw_delta_ns < SMP_WALL_QUANTUM_NS {
            return self.wall_ceiling_ticks.load(Ordering::Acquire);
        }
        let capped_ns = raw_delta_ns.min(SMP_WALL_STEP_CAP_NS);
        let delta_ticks =
            ((capped_ns as u128) * (TIMER_FREQ_HZ as u128) / 1_000_000_000u128) as u64;
        if delta_ticks == 0 {
            return self.wall_ceiling_ticks.load(Ordering::Acquire);
        }
        let next_wall_ns = if raw_delta_ns <= SMP_WALL_STEP_CAP_NS {
            let used_ns =
                ((delta_ticks as u128) * 1_000_000_000u128 / (TIMER_FREQ_HZ as u128)) as u64;
            prev_ns.saturating_add(used_ns.max(1))
        } else {
            now_ns
        };
        if self
            .last_wall_ns
            .compare_exchange(prev_ns, next_wall_ns, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            let cur = self.virtual_ticks.load(Ordering::Acquire);
            let prev_ceil = self.wall_ceiling_ticks.load(Ordering::Acquire);
            let target = prev_ceil
                .max(cur)
                .saturating_add(delta_ticks)
                .min(cur.saturating_add(SMP_WALL_LEAD_TICKS));
            let old = self.wall_ceiling_ticks.fetch_max(target, Ordering::AcqRel);
            return old.max(target);
        }
        self.wall_ceiling_ticks.load(Ordering::Acquire)
    }

    /// Read current shared 24 MHz counter ticks (strictly monotonic across all vCPUs).
    #[inline(always)]
    pub fn now_ticks(&self) -> u64 {
        self.virtual_ticks.load(Ordering::Acquire)
    }

    #[inline(always)]
    pub fn virtual_ticks_ptr(&self) -> *const AtomicU64 {
        &self.virtual_ticks
    }

    /// Advance shared counter proportionally to executed instructions on running vCPUs.
    /// When wall-clock mode is enabled, strictly clamps at `wall_ceiling_ticks` (1.0x real time),
    /// returning with zero atomic writes once already at the real-time ceiling.
    #[inline]
    pub fn advance_from_insns(&self, delta_insns: u64, running_vcpus: u32) {
        if delta_insns == 0 {
            return;
        }
        let div = SMP_INSNS_PER_TICK.saturating_mul(running_vcpus.max(1) as u64);
        let ticks = (delta_insns / div).max(1);
        if !self.wall_clock_enabled.load(Ordering::Relaxed) {
            if self.last_wall_ns.load(Ordering::Relaxed) != 0 {
                self.last_wall_ns.store(0, Ordering::Relaxed);
            }
            self.virtual_ticks.fetch_add(ticks, Ordering::AcqRel);
            return;
        }
        let ceiling = self.wall_ceiling_ticks.load(Ordering::Acquire);
        let mut cur = self.virtual_ticks.load(Ordering::Acquire);
        if cur >= ceiling {
            return;
        }
        loop {
            if cur >= ceiling {
                return;
            }
            let next = cur.saturating_add(ticks).min(ceiling);
            match self.virtual_ticks.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Record the host timestamp when entering WFI idle if no wall anchor exists yet.
    #[inline]
    pub fn mark_idle_start(&self) {
        if self.last_wall_ns.load(Ordering::Relaxed) == 0 {
            let now_ns = self.host_elapsed_ns();
            if now_ns != 0 {
                let _ = self.last_wall_ns.compare_exchange(
                    0,
                    now_ns,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                );
            }
        }
    }

    /// Advance shared counter by real wall-clock delta up to `now_ns` while ALL online vCPUs are idle.
    pub fn advance_idle_wall_ns(&self, now_ns: u64) -> u64 {
        let ceil = self.wall_ceiling_ticks.load(Ordering::Acquire);
        let cur = self.virtual_ticks.fetch_max(ceil, Ordering::AcqRel).max(ceil);
        if now_ns == 0 {
            return cur;
        }
        let prev_ns = self.last_wall_ns.load(Ordering::Acquire);
        if prev_ns == 0 {
            let _ = self.last_wall_ns.compare_exchange(
                0,
                now_ns,
                Ordering::AcqRel,
                Ordering::Relaxed,
            );
            return cur;
        }
        if now_ns <= prev_ns {
            return cur;
        }
        let raw_delta_ns = now_ns - prev_ns;
        if raw_delta_ns < SMP_IDLE_MIN_NS {
            return cur;
        }
        let capped_ns = raw_delta_ns.min(SMP_IDLE_WALL_CAP_NS);
        let delta_ticks =
            ((capped_ns as u128) * (TIMER_FREQ_HZ as u128) / 1_000_000_000u128) as u64;
        if delta_ticks == 0 {
            return cur;
        }
        let next_wall_ns = if raw_delta_ns <= SMP_IDLE_WALL_CAP_NS {
            let used_ns =
                ((delta_ticks as u128) * 1_000_000_000u128 / (TIMER_FREQ_HZ as u128)) as u64;
            prev_ns.saturating_add(used_ns.max(1))
        } else {
            now_ns
        };
        if self
            .last_wall_ns
            .compare_exchange(prev_ns, next_wall_ns, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            let new_ticks = self.virtual_ticks.fetch_add(delta_ticks, Ordering::AcqRel) + delta_ticks;
            self.wall_ceiling_ticks.fetch_max(new_ticks, Ordering::AcqRel);
            return new_ticks;
        }
        self.virtual_ticks.load(Ordering::Acquire)
    }

    /// Advance shared counter by real wall-clock delta while ALL online vCPUs are idle in WFI.
    pub fn advance_idle_wall(&self) -> u64 {
        let now_ns = self.host_elapsed_ns();
        self.advance_idle_wall_ns(now_ns)
    }

    /// Advance the shared clock directly to at least `target_ticks` (only safe when ALL online
    /// vCPUs are simultaneously in WFI during headless fast-forward).
    pub fn advance_to(&self, target_ticks: u64) -> u64 {
        self.last_wall_ns.store(0, Ordering::Release);
        let prev = self.virtual_ticks.fetch_max(target_ticks, Ordering::AcqRel);
        let out = prev.max(target_ticks);
        self.wall_ceiling_ticks.fetch_max(out, Ordering::AcqRel);
        out
    }

    /// Reset clock base to `ticks` (used on snapshot restore).
    pub fn reset_to(&self, ticks: u64) {
        self.virtual_ticks.store(ticks, Ordering::Release);
        self.wall_ceiling_ticks.store(ticks, Ordering::Release);
        self.last_wall_ns.store(0, Ordering::Release);
    }

    /// Convert delta ticks at 24 MHz into nanoseconds.
    #[inline]
    pub fn ticks_to_ns(delta_ticks: u64) -> u64 {
        ((delta_ticks as u128) * 1_000_000_000u128 / (TIMER_FREQ_HZ as u128))
            .min(u64::MAX as u128) as u64
    }
}

/// Bounded deduplicated diagnostic logs mirrored from all vCPUs on cold undef/sysreg traps.
pub struct SmpDiagLogs {
    pub undefs: Vec<(u64, u32)>,
    pub unknown_sysregs: Vec<(u32, bool, u64)>,
}

impl SmpDiagLogs {
    fn new() -> Self {
        Self {
            undefs: Vec::new(),
            unknown_sysregs: Vec::new(),
        }
    }
}

/// Process-shared SMP coordination state shared across all `num_vcpus` workers/threads.
pub struct SmpShared {
    pub num_vcpus: usize,
    pub gic: SharedGic,
    pub clock: SmpClock,
    pub vcpus: [VcpuControlBlock; MAX_VCPUS],
    /// Bitmask of vCPUs currently actively executing guest instructions (excludes OFF/WFI/paused).
    pub online_running_mask: AtomicU32,
    /// Global TLB/IC shootdown epoch incremented on `TLBI *IS` and `IC *IS`.
    pub tlb_global_epoch: AtomicU64,
    /// Ring buffer of recent granular TLB/IC shootdown ops (accessed only when `epoch != local`).
    tlb_ring: Mutex<TlbShootdownRing>,
    /// Monotonic counter bumped on `SEV`.
    pub sev_epoch: AtomicU32,
    /// Number of vCPUs currently parked inside `wait_sev_brief` (checked lock-free by inline `STLR`/LSE).
    pub wfe_waiters: AtomicU32,
    /// Monotonic sequence bumped each time vCPU 0 broadcasts a compiled JIT page to secondary workers.
    pub jit_install_posted_seq: AtomicU64,
    /// Non-zero when snapshot / shutdown requests all vCPUs to pause at a safe barrier.
    pub pause_requested: AtomicU32,
    /// Non-zero when VM halted (`SYSTEM_OFF`, `SYSTEM_RESET`, stop requested).
    pub halt_requested: AtomicU32,
    /// Halt exit code (`ExitReason` discriminant) when `halt_requested != 0`.
    pub halt_code: AtomicU32,
    /// Count of secondary workers currently parked at the snapshot pause barrier.
    pub paused_ack_mask: AtomicU32,
    /// If non-zero, headless `cli-runner` may fast-forward shared clock when ALL online vCPUs are WFI.
    pub fast_forward_all_wfi: AtomicU32,
    /// 4096-entry striped spinlock + gen table for 128-bit pair atomics (`LDXP`/`STXP`/`CASP`).
    pub stripes: Box<[StripeLock; STRIPED_LOCK_COUNT]>,
    /// Shared 4 KiB physical page JIT code presence bitmap (for cross-core Fast-TLB SMC trap).
    pub jit_code_bitmap: OnceLock<Vec<AtomicU64>>,
    /// Shared 4 KiB physical page compiled VA-half bitmap (`1` = TTBR1 kernel half, `0` = TTBR0 user half).
    pub jit_pa_kern_half_bitmap: OnceLock<Vec<AtomicU64>>,
    /// Shared 4 KiB physical page queued/compiled/no_jit bitmap (deduplicates across all 16 cores).
    pub jit_queued_bitmap: OnceLock<Vec<AtomicU64>>,
    /// Shared per-4K-page SMC invalidation count (thrash breaker: `> JIT_SMC_THRASH_LIMIT` -> `no_jit`).
    pub jit_smc_counts: OnceLock<Vec<AtomicU8>>,
    /// Global SMP SMC invalidation epoch (checked lock-free on every vCPU safepoint).
    pub jit_smc_epoch: AtomicU64,
    /// Bounded ring of `(epoch, pa_4k)` invalidations so every secondary vCPU stays coherent.
    pub jit_smc_events: Mutex<VecDeque<(u64, u64)>>,
    /// Invalidated `(inv_epoch, pa_4k)` entries (`pa_4k == u64::MAX` = flush all) awaiting JS table cleanup.
    pub jit_host_invalidations: Mutex<VecDeque<(u64, u64)>>,
    /// Deduplicated hot-page compile requests `(pa_4k, va_4k, entry_off)` from ANY vCPU.
    pub jit_compile_queue: Mutex<VecDeque<(u64, u64, u32)>>,
    /// Edge-triggered wakeup hint telling vCPU 0 to yield its current batch for `pollJitRuntime()`.
    pub jit_compile_yield_hint: AtomicU32,
    /// Non-zero when PL011 TX FIFO has unread console bytes (avoids locking `devices` every slice).
    pub console_tx_pending: AtomicU32,
    /// Aggregate SMP JIT telemetry counters.
    pub jit_blocks_compiled: AtomicU64,
    pub jit_insns_executed: AtomicU64,
    pub interp_insns_executed: AtomicU64,
    pub jit_invalidations_total: AtomicU64,
    pub tlb_misses_total: AtomicU64,
    pub wfi_idle_count: AtomicU64,
    /// Minimum WFI sleep ns for secondary vCPUs when tab is hidden and all vCPUs are idle.
    pub hidden_min_wait_ns: AtomicU64,
    /// Non-zero when host defers cold JIT compilation during sustained idle or hidden sleep.
    pub jit_compile_paused: AtomicU32,
    /// Count of deduplicated undefined-instruction traps observed across all vCPUs.
    pub undef_log_count: AtomicU32,
    /// Count of deduplicated unknown system register accesses observed across all vCPUs.
    pub unknown_sysreg_count: AtomicU32,
    /// Cold lock holding deduplicated undef / unknown-sysreg records for host telemetry.
    pub diag_logs: Mutex<SmpDiagLogs>,
}

impl SmpShared {
    pub fn new(num_vcpus: usize) -> Self {
        let clamped = num_vcpus.clamp(1, MAX_VCPUS);
        let vcpus = std::array::from_fn(|i| {
            VcpuControlBlock::new(if i == 0 {
                VCPU_STATE_RUNNING
            } else {
                VCPU_STATE_OFF
            })
        });
        let stripes: Vec<StripeLock> = (0..STRIPED_LOCK_COUNT).map(|_| StripeLock::new()).collect();
        let stripes: Box<[StripeLock; STRIPED_LOCK_COUNT]> = stripes
            .into_boxed_slice()
            .try_into()
            .ok()
            .expect("striped lock count matches");
        Self {
            num_vcpus: clamped,
            gic: SharedGic::new(clamped),
            clock: SmpClock::new(0),
            vcpus,
            online_running_mask: AtomicU32::new(0),
            tlb_global_epoch: AtomicU64::new(1),
            tlb_ring: Mutex::new(TlbShootdownRing::new()),
            sev_epoch: AtomicU32::new(0),
            wfe_waiters: AtomicU32::new(0),
            jit_install_posted_seq: AtomicU64::new(0),
            pause_requested: AtomicU32::new(0),
            halt_requested: AtomicU32::new(0),
            halt_code: AtomicU32::new(0),
            paused_ack_mask: AtomicU32::new(0),
            fast_forward_all_wfi: AtomicU32::new(0),
            stripes,
            jit_code_bitmap: OnceLock::new(),
            jit_pa_kern_half_bitmap: OnceLock::new(),
            jit_queued_bitmap: OnceLock::new(),
            jit_smc_counts: OnceLock::new(),
            jit_smc_epoch: AtomicU64::new(1),
            jit_smc_events: Mutex::new(VecDeque::new()),
            jit_host_invalidations: Mutex::new(VecDeque::new()),
            jit_compile_queue: Mutex::new(VecDeque::new()),
            jit_compile_yield_hint: AtomicU32::new(0),
            console_tx_pending: AtomicU32::new(0),
            jit_blocks_compiled: AtomicU64::new(0),
            jit_insns_executed: AtomicU64::new(0),
            interp_insns_executed: AtomicU64::new(0),
            jit_invalidations_total: AtomicU64::new(0),
            tlb_misses_total: AtomicU64::new(0),
            wfi_idle_count: AtomicU64::new(0),
            hidden_min_wait_ns: AtomicU64::new(0),
            jit_compile_paused: AtomicU32::new(0),
            undef_log_count: AtomicU32::new(0),
            unknown_sysreg_count: AtomicU32::new(0),
            diag_logs: Mutex::new(SmpDiagLogs::new()),
        }
    }

    /// Mirror newly recorded cold undefined-instruction or unknown-sysreg entries from `cpu`.
    /// Fast path performs two integer comparisons with zero atomics or locks.
    #[inline]
    pub fn sync_diag_logs(
        &self,
        cpu: &crate::Cpu,
        synced_undefs: &mut usize,
        synced_sysregs: &mut usize,
    ) {
        if cpu.undef_log.len() <= *synced_undefs && cpu.unknown_sysregs.len() <= *synced_sysregs {
            return;
        }
        self.sync_diag_logs_cold(cpu, synced_undefs, synced_sysregs);
    }

    #[cold]
    fn sync_diag_logs_cold(
        &self,
        cpu: &crate::Cpu,
        synced_undefs: &mut usize,
        synced_sysregs: &mut usize,
    ) {
        let mut logs = self.diag_logs.lock().unwrap_or_else(|e| e.into_inner());
        if cpu.undef_log.len() > *synced_undefs {
            for &(pc, insn) in &cpu.undef_log[*synced_undefs..] {
                if logs.undefs.len() < 64 && !logs.undefs.iter().any(|&(_, i)| i == insn) {
                    logs.undefs.push((pc, insn));
                }
            }
            *synced_undefs = cpu.undef_log.len();
            self.undef_log_count
                .store(logs.undefs.len() as u32, Ordering::Release);
        }
        if cpu.unknown_sysregs.len() > *synced_sysregs {
            for &(key, is_write, pc) in &cpu.unknown_sysregs[*synced_sysregs..] {
                if logs.unknown_sysregs.len() < 128
                    && !logs
                        .unknown_sysregs
                        .iter()
                        .any(|&(k, w, _)| k == key && w == is_write)
                {
                    logs.unknown_sysregs.push((key, is_write, pc));
                }
            }
            *synced_sysregs = cpu.unknown_sysregs.len();
            self.unknown_sysreg_count
                .store(logs.unknown_sysregs.len() as u32, Ordering::Release);
        }
    }

    /// Clear mirrored diagnostic logs on full VM boot/reset.
    pub fn clear_diag_logs(&self) {
        let mut logs = self.diag_logs.lock().unwrap_or_else(|e| e.into_inner());
        logs.undefs.clear();
        logs.unknown_sysregs.clear();
        self.undef_log_count.store(0, Ordering::Release);
        self.unknown_sysreg_count.store(0, Ordering::Release);
    }

    #[inline]
    pub fn diag_undef_count(&self) -> u32 {
        self.undef_log_count.load(Ordering::Acquire)
    }

    pub fn diag_undef_entry(&self, idx: usize) -> Option<(u64, u32)> {
        let logs = self.diag_logs.lock().unwrap_or_else(|e| e.into_inner());
        logs.undefs.get(idx).copied()
    }

    #[inline]
    pub fn diag_unknown_sysreg_count(&self) -> u32 {
        self.unknown_sysreg_count.load(Ordering::Acquire)
    }

    pub fn diag_unknown_sysreg_entry(&self, idx: usize) -> Option<(u32, bool, u64)> {
        let logs = self.diag_logs.lock().unwrap_or_else(|e| e.into_inner());
        logs.unknown_sysregs.get(idx).copied()
    }

    /// Initialize shared 4 KiB physical page JIT bitmaps & thrash counters for `ram_bytes`.
    pub fn init_jit_for_ram(&self, ram_bytes: usize) {
        let num_4k = ram_bytes >> JIT_CODE_PAGE_SHIFT;
        let words = num_4k.div_ceil(64);
        let _ = self
            .jit_code_bitmap
            .get_or_init(|| (0..words).map(|_| AtomicU64::new(0)).collect());
        let _ = self
            .jit_pa_kern_half_bitmap
            .get_or_init(|| (0..words).map(|_| AtomicU64::new(0)).collect());
        let _ = self
            .jit_queued_bitmap
            .get_or_init(|| (0..words).map(|_| AtomicU64::new(0)).collect());
        let _ = self
            .jit_smc_counts
            .get_or_init(|| (0..num_4k).map(|_| AtomicU8::new(0)).collect());
    }

    /// Reset shared JIT state for a fresh VM / snapshot restore.
    pub fn reset_jit_state(&self) {
        if let Some(bm) = self.jit_code_bitmap.get() {
            for w in bm {
                w.store(0, Ordering::Release);
            }
        }
        if let Some(bm) = self.jit_pa_kern_half_bitmap.get() {
            for w in bm {
                w.store(0, Ordering::Release);
            }
        }
        if let Some(bm) = self.jit_queued_bitmap.get() {
            for w in bm {
                w.store(0, Ordering::Release);
            }
        }
        if let Some(cnts) = self.jit_smc_counts.get() {
            for c in cnts {
                c.store(0, Ordering::Relaxed);
            }
        }
        self.jit_compile_queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.jit_compile_yield_hint.store(0, Ordering::Release);
        self.jit_install_posted_seq.store(0, Ordering::Release);
        for v in &self.vcpus {
            v.jit_install_seen_seq.store(0, Ordering::Release);
        }
        self.jit_blocks_compiled.store(0, Ordering::Relaxed);
        self.jit_insns_executed.store(0, Ordering::Relaxed);
        self.interp_insns_executed.store(0, Ordering::Relaxed);
        self.jit_invalidations_total.store(0, Ordering::Relaxed);
        self.tlb_misses_total.store(0, Ordering::Relaxed);
        {
            let mut ev = self
                .jit_smc_events
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut inv = self
                .jit_host_invalidations
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let new_epoch = self.jit_smc_epoch.load(Ordering::Relaxed).saturating_add(1);
            ev.clear();
            ev.push_back((new_epoch, u64::MAX));
            inv.clear();
            self.jit_smc_epoch.store(new_epoch, Ordering::Release);
        }
    }

    /// Read the globally recorded VA-half bit for compiled physical page `pa_4k`
    /// (`true` = TTBR1 kernel half, `false` = TTBR0 user half).
    #[inline]
    pub fn jit_pa_is_kern_half(&self, pa_4k: u64, ram_base: u64) -> bool {
        let Some(bm) = self.jit_pa_kern_half_bitmap.get() else {
            return false;
        };
        let Some(off) = pa_4k.checked_sub(ram_base) else {
            return false;
        };
        let p4k = (off >> JIT_CODE_PAGE_SHIFT) as usize;
        let word = p4k >> 6;
        if word >= bm.len() {
            return false;
        }
        (bm[word].load(Ordering::Acquire) & (1u64 << (p4k & 63))) != 0
    }

    /// Record the globally compiled VA-half bit for physical page `pa_4k`.
    #[inline]
    pub fn set_jit_pa_kern_half(&self, pa_4k: u64, ram_base: u64, is_kern: bool) {
        let Some(bm) = self.jit_pa_kern_half_bitmap.get() else {
            return;
        };
        let Some(off) = pa_4k.checked_sub(ram_base) else {
            return;
        };
        let p4k = (off >> JIT_CODE_PAGE_SHIFT) as usize;
        let word = p4k >> 6;
        if word >= bm.len() {
            return;
        }
        let bit = 1u64 << (p4k & 63);
        if is_kern {
            bm[word].fetch_or(bit, Ordering::Release);
        } else {
            bm[word].fetch_and(!bit, Ordering::Release);
        }
    }

    /// Record that `vcpu_id` has drained all local JIT SMC invalidations through `epoch`.
    #[inline]
    pub fn ack_jit_smc_epoch(&self, vcpu_id: usize, epoch: u64) {
        if vcpu_id >= self.num_vcpus {
            return;
        }
        let ack = &self.vcpus[vcpu_id].jit_smc_ack_epoch;
        if ack.load(Ordering::Relaxed) >= epoch {
            return;
        }
        ack.fetch_max(epoch, Ordering::AcqRel);
    }

    /// Return `true` iff every vCPU has drained cross-core JIT SMC invalidations through
    /// `min_smc_epoch` (when non-zero) and every secondary worker has processed installs
    /// through `min_install_seq` (when non-zero). Both counters start at 1 / increment from 0
    /// as monotonic 64-bit integers and never wrap back to 0.
    #[inline]
    pub fn all_vcpus_synced_jit_smc(&self, min_smc_epoch: u64, min_install_seq: u64) -> bool {
        if min_smc_epoch != 0 {
            for vcpu in self.vcpus.iter().take(self.num_vcpus) {
                if vcpu.jit_smc_ack_epoch.load(Ordering::Acquire) < min_smc_epoch {
                    return false;
                }
            }
        }
        if min_install_seq != 0 {
            for vcpu in self.vcpus.iter().take(self.num_vcpus).skip(1) {
                if vcpu.jit_install_seen_seq.load(Ordering::Acquire) < min_install_seq {
                    return false;
                }
            }
        }
        true
    }

    /// Publish a cross-core JIT invalidation event for a cross-half VA rebind of `pa_4k`
    /// without clearing `jit_code_bitmap` write protection or incrementing `jit_smc_counts`.
    /// Also enqueues `(new_epoch, pa_4k)` into `jit_host_invalidations` so host JS retires
    /// old-half records cleanly even if the new-half registration subsequently aborts.
    pub fn record_jit_rebind_invalidation(&self, pa: u64) -> u64 {
        let pa_4k = pa & !0xFFF;
        let tagged_pa = pa_4k | JIT_SMC_EVENT_REBIND_FLAG;
        let mut ev = self
            .jit_smc_events
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut inv = self
            .jit_host_invalidations
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let next = self.jit_smc_epoch.load(Ordering::Relaxed).saturating_add(1);
        if ev.len() >= JIT_SMC_LOG_CAP {
            ev.pop_front();
        }
        ev.push_back((next, tagged_pa));
        inv.push_back((next, pa_4k));
        self.jit_smc_epoch.store(next, Ordering::Release);
        next
    }

    /// Publish a cross-core invalidation for a host eviction of the code compiled for `pa`.
    ///
    /// `jit_code_bitmap` stays set so guest stores keep trapping, and `jit_smc_counts` is left
    /// alone so evictions never trip the thrash breaker. Nothing is queued in
    /// `jit_host_invalidations`: the host already owns the evicted slots and quarantines them
    /// against the returned epoch, so a second notification could only free them twice.
    ///
    /// Returns `None` if `pa` is outside guest RAM or the slowest vCPU has too many unread
    /// events (overflowing the ring would make it drop all of its compiled code).
    pub fn record_jit_eviction(&self, pa: u64, ram_base: u64) -> Option<u64> {
        let pa_4k = pa & !0xFFF;
        let p4k = (pa_4k.checked_sub(ram_base)? >> JIT_CODE_PAGE_SHIFT) as usize;
        let queued = self.jit_queued_bitmap.get()?.get(p4k >> 6)?;
        let mut ev = self
            .jit_smc_events
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let next = self.jit_smc_epoch.load(Ordering::Relaxed).saturating_add(1);
        let slowest_ack = self.vcpus[..self.num_vcpus]
            .iter()
            .map(|v| v.jit_smc_ack_epoch.load(Ordering::Acquire))
            .min()?;
        if next.saturating_sub(slowest_ack) > JIT_EVICT_MAX_BACKLOG {
            return None;
        }
        if ev.len() >= JIT_SMC_LOG_CAP {
            ev.pop_front();
        }
        ev.push_back((next, pa_4k | JIT_SMC_EVENT_REBIND_FLAG));
        self.jit_smc_epoch.store(next, Ordering::Release);
        queued.fetch_and(!(1u64 << (p4k & 63)), Ordering::Release);
        Some(next)
    }

    /// Return `true` if `pa_4k` (or all pages) was invalidated or cross-half rebound strictly
    /// after `since_epoch` (or conservatively `true` if the event ring overflowed past `since_epoch`).
    /// Used exclusively to gate delayed secondary worker installs (never to retire live slots).
    pub fn pa_invalidated_since(&self, pa: u64, since_epoch: u64) -> bool {
        let pa_4k = pa & !0xFFF;
        if self.jit_smc_epoch.load(Ordering::Acquire) <= since_epoch {
            return false;
        }
        let ev = self
            .jit_smc_events
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let latest = self.jit_smc_epoch.load(Ordering::Acquire);
        if latest <= since_epoch {
            return false;
        }
        let missed = latest - since_epoch;
        if ev.is_empty() || missed > (ev.len() as u64) {
            return true;
        }
        let start_idx = ev.len() - (missed as usize);
        let mut expected_ep = since_epoch.saturating_add(1);
        for &(ep, raw_pa) in ev.iter().skip(start_idx) {
            if ep != expected_ep || raw_pa == u64::MAX || (raw_pa & !0xFFF) == pa_4k {
                return true;
            }
            expected_ep = expected_ep.saturating_add(1);
        }
        false
    }

    #[inline(always)]
    pub fn pa_page_has_jit_code(&self, pa_page: u64, page_shift: u32, ram_base: u64) -> bool {
        let Some(bm) = self.jit_code_bitmap.get() else {
            return false;
        };
        let Some(off) = pa_page.checked_sub(ram_base) else {
            return false;
        };
        let start_4k = (off >> JIT_CODE_PAGE_SHIFT) as usize;
        let word = start_4k >> 6;
        if word >= bm.len() {
            return false;
        }
        let count_4k = 1usize << page_shift.saturating_sub(JIT_CODE_PAGE_SHIFT);
        let mask = if count_4k >= 64 {
            u64::MAX
        } else {
            ((1u64 << count_4k) - 1) << (start_4k & 63)
        };
        (bm[word].load(Ordering::Acquire) & mask) != 0
    }

    /// Mark `pa_4k` as holding compiled JIT code in the shared bitmaps and return `true`
    /// if the page was already marked compiled before this call.
    #[inline]
    pub fn mark_jit_page_compiled(&self, pa_4k: u64, ram_base: u64) -> bool {
        let Some(off) = pa_4k.checked_sub(ram_base) else {
            return false;
        };
        let p4k = (off >> JIT_CODE_PAGE_SHIFT) as usize;
        let word = p4k >> 6;
        let bit = 1u64 << (p4k & 63);
        let was_compiled = if let Some(bm) = self.jit_code_bitmap.get() {
            if word < bm.len() {
                (bm[word].fetch_or(bit, Ordering::AcqRel) & bit) != 0
            } else {
                false
            }
        } else {
            false
        };
        if let Some(qb) = self.jit_queued_bitmap.get() {
            if word < qb.len() {
                qb[word].fetch_or(bit, Ordering::Release);
            }
        }
        was_compiled
    }

    /// Roll back a tentative `mark_jit_page_compiled` when pre-install verification aborts.
    /// Only clears `jit_queued_bitmap` if this call actually cleared `jit_code_bitmap`
    /// (preserving thrash state if a concurrent peer SMC already invalidated the page).
    #[inline]
    pub fn unmark_jit_page_aborted(&self, pa_4k: u64, ram_base: u64) {
        let Some(off) = pa_4k.checked_sub(ram_base) else {
            return;
        };
        let p4k = (off >> JIT_CODE_PAGE_SHIFT) as usize;
        let word = p4k >> 6;
        let bit = 1u64 << (p4k & 63);
        let cleared = if let Some(bm) = self.jit_code_bitmap.get() {
            if word < bm.len() {
                (bm[word].fetch_and(!bit, Ordering::AcqRel) & bit) != 0
            } else {
                false
            }
        } else {
            false
        };
        if !cleared {
            return;
        }
        let thrashing = self.jit_smc_counts.get().is_some_and(|cnts| {
            p4k < cnts.len() && cnts[p4k].load(Ordering::Relaxed) > JIT_SMC_THRASH_LIMIT
        });
        if !thrashing {
            if let Some(qb) = self.jit_queued_bitmap.get() {
                if word < qb.len() {
                    qb[word].fetch_and(!bit, Ordering::Release);
                }
            }
        }
    }

    /// Deduplicated hot-page compile enqueue from any vCPU (`0..num_vcpus`).
    /// Returns `true` if queued (or already queued/compiled), `false` if queue is temporarily full.
    pub fn enqueue_jit_compile(&self, pa_4k: u64, va_4k: u64, entry_off: u32, ram_base: u64) -> bool {
        let Some(qb) = self.jit_queued_bitmap.get() else {
            return false;
        };
        let Some(off) = pa_4k.checked_sub(ram_base) else {
            return false;
        };
        let p4k = (off >> JIT_CODE_PAGE_SHIFT) as usize;
        let word = p4k >> 6;
        let bit = 1u64 << (p4k & 63);
        if word >= qb.len() {
            return false;
        }
        if (qb[word].fetch_or(bit, Ordering::AcqRel) & bit) != 0 {
            return true;
        }
        let mut q = self
            .jit_compile_queue
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if q.len() < JIT_SMP_COMPILE_QUEUE_CAP {
            q.push_back((pa_4k, va_4k, entry_off & 0xFFC));
            self.jit_compile_yield_hint.store(1, Ordering::Release);
            drop(q);
            self.wake_vcpu(0);
            true
        } else {
            qb[word].fetch_and(!bit, Ordering::Release);
            false
        }
    }

    /// Invalidate a single 4 KiB physical page across ALL vCPUs (SMC write or `IC IVAU`).
    /// Returns `true` if the page actually held JIT code.
    pub fn invalidate_jit_pa(&self, pa: u64, ram_base: u64) -> bool {
        let Some(bm) = self.jit_code_bitmap.get() else {
            return false;
        };
        let Some(off) = pa.checked_sub(ram_base) else {
            return false;
        };
        let p4k = (off >> JIT_CODE_PAGE_SHIFT) as usize;
        let word = p4k >> 6;
        let bit = 1u64 << (p4k & 63);
        if word >= bm.len() {
            return false;
        }
        if (bm[word].fetch_and(!bit, Ordering::AcqRel) & bit) == 0 {
            return false;
        }
        let thrashing = if let Some(cnts) = self.jit_smc_counts.get() {
            if p4k < cnts.len() {
                let prev = cnts[p4k].fetch_add(1, Ordering::Relaxed);
                prev.saturating_add(1) > JIT_SMC_THRASH_LIMIT
            } else {
                false
            }
        } else {
            false
        };
        // If not thrashing, allow future re-enqueue; if thrashing (>8 SMC hits), keep `no_jit` permanently!
        if !thrashing {
            if let Some(qb) = self.jit_queued_bitmap.get() {
                if word < qb.len() {
                    qb[word].fetch_and(!bit, Ordering::Release);
                }
            }
        }
        let pa_4k = pa & !0xFFF;
        {
            let mut ev = self
                .jit_smc_events
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut inv = self
                .jit_host_invalidations
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let next = self.jit_smc_epoch.load(Ordering::Relaxed).saturating_add(1);
            if ev.len() >= JIT_SMC_LOG_CAP {
                ev.pop_front();
            }
            ev.push_back((next, pa_4k));
            inv.push_back((next, pa_4k));
            self.jit_smc_epoch.store(next, Ordering::Release);
        }
        self.jit_invalidations_total.fetch_add(1, Ordering::Relaxed);
        self.wake_vcpu(0);
        true
    }

    /// Flush all JIT code across ALL vCPUs (`IC IALLUIS`).
    pub fn invalidate_jit_all(&self) {
        let Some(bm) = self.jit_code_bitmap.get() else {
            return;
        };
        let mut had_any = false;
        for w in bm {
            if w.swap(0, Ordering::AcqRel) != 0 {
                had_any = true;
            }
        }
        if !had_any {
            return;
        }
        if let Some(qb) = self.jit_queued_bitmap.get() {
            let cnts = self.jit_smc_counts.get();
            for (wi, w) in qb.iter().enumerate() {
                // Keep thrashing `no_jit` bits set across flush-all.
                let mut keep = 0u64;
                if let Some(c) = cnts {
                    for b in 0..64 {
                        let p4k = (wi << 6) | b;
                        if p4k < c.len() && c[p4k].load(Ordering::Relaxed) > JIT_SMC_THRASH_LIMIT {
                            keep |= 1u64 << b;
                        }
                    }
                }
                w.store(keep, Ordering::Release);
            }
        }
        self.jit_compile_queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.jit_compile_yield_hint.store(0, Ordering::Release);
        {
            let mut ev = self
                .jit_smc_events
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut inv = self
                .jit_host_invalidations
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let next = self.jit_smc_epoch.load(Ordering::Relaxed).saturating_add(1);
            ev.clear();
            ev.push_back((next, u64::MAX));
            inv.clear();
            inv.push_back((next, u64::MAX));
            self.jit_smc_epoch.store(next, Ordering::Release);
        }
        self.jit_invalidations_total.fetch_add(1, Ordering::Relaxed);
        self.wake_vcpu(0);
    }

    /// Drain all cross-core JIT SMC invalidation events strictly after `from_epoch` into `out`.
    /// Returns `(latest_epoch, flush_all)`:
    /// - When `flush_all` is `true`, `out` is cleared and the caller must flush all local JIT code.
    /// - When `flush_all` is `false`, `out` contains every invalidated 4 KiB PA up to `latest_epoch`.
    pub fn drain_jit_smc_events(&self, from_epoch: u64, out: &mut Vec<u64>) -> (u64, bool) {
        out.clear();
        let observed = self.jit_smc_epoch.load(Ordering::Acquire);
        if observed <= from_epoch {
            return (observed, false);
        }
        let ev = self
            .jit_smc_events
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let latest = self.jit_smc_epoch.load(Ordering::Acquire);
        if latest <= from_epoch {
            return (latest, false);
        }
        let missed = latest - from_epoch;
        if ev.is_empty() || missed > (ev.len() as u64) {
            return (latest, true);
        }
        let start_idx = ev.len() - (missed as usize);
        let mut expected_ep = from_epoch.saturating_add(1);
        for &(ep, pa_4k) in ev.iter().skip(start_idx) {
            if ep != expected_ep || pa_4k == u64::MAX {
                out.clear();
                return (latest, true);
            }
            out.push(pa_4k);
            expected_ep = expected_ep.saturating_add(1);
        }
        (latest, false)
    }

    /// Return true if any JIT compile or host invalidation item awaits vCPU 0's `pollJitRuntime()`.
    pub fn has_pending_jit_work(&self, include_compile: bool) -> bool {
        if include_compile
            && !self
                .jit_compile_queue
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_empty()
        {
            return true;
        }
        !self
            .jit_host_invalidations
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty()
    }

    #[inline]
    pub fn stripe_index(pa: u64) -> usize {
        ((pa >> 6) as usize) & (STRIPED_LOCK_COUNT - 1)
    }

    /// Acquire the striped spinlock(s) covering `[pa, pa + len)` in deadlock-free index order.
    #[inline]
    pub fn lock_stripes(&self, pa: u64, len: u64) -> StripeGuard<'_> {
        let idx1 = Self::stripe_index(pa);
        let idx2 = Self::stripe_index(pa.wrapping_add(len.saturating_sub(1)));
        if idx1 == idx2 {
            let s = &self.stripes[idx1];
            s.acquire();
            StripeGuard {
                first: s,
                second: None,
            }
        } else {
            let (lo, hi) = if idx1 < idx2 { (idx1, idx2) } else { (idx2, idx1) };
            let s1 = &self.stripes[lo];
            let s2 = &self.stripes[hi];
            s1.acquire();
            s2.acquire();
            StripeGuard {
                first: s1,
                second: Some(s2),
            }
        }
    }

    #[inline]
    pub fn wake_vcpu(&self, vcpu_id: usize) {
        if vcpu_id < self.num_vcpus {
            self.vcpus[vcpu_id].wake();
        }
    }

    #[inline]
    pub fn wake_mask(&self, mut mask: u32) {
        while mask != 0 {
            let id = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            self.wake_vcpu(id);
        }
    }

    pub fn wake_all(&self) {
        for vcpu in self.vcpus.iter().take(self.num_vcpus) {
            vcpu.wake();
        }
    }

    /// Handle `PSCI_CPU_ON` (`0xC4000003` / `0x84000003`) from any vCPU.
    pub fn psci_cpu_on(&self, target_mpidr: u64, entry_pa: u64, context_id: u64) -> u64 {
        let aff = target_mpidr & 0x00FF_00FF_FFFF;
        if (aff >> 8) != 0 || (aff as usize) >= self.num_vcpus {
            return PSCI_RET_INVALID_PARAMETERS;
        }
        let target_id = aff as usize;
        let cb = &self.vcpus[target_id];
        // Claim OFF -> STARTING first so `boot_pc` and `boot_x0` are published
        // strictly before `VCPU_STATE_BOOTING` becomes visible to the secondary worker.
        match cb.state.compare_exchange(
            VCPU_STATE_OFF,
            VCPU_STATE_STARTING,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => {
                cb.boot_x0.store(context_id, Ordering::Relaxed);
                cb.boot_pc.store(entry_pa, Ordering::Relaxed);
                cb.state.store(VCPU_STATE_BOOTING, Ordering::Release);
                cb.wake();
                PSCI_RET_SUCCESS
            }
            Err(VCPU_STATE_STARTING | VCPU_STATE_BOOTING) => PSCI_RET_ON_PENDING,
            Err(_) => PSCI_RET_ALREADY_ON,
        }
    }

    /// Handle `PSCI_AFFINITY_INFO` (`0xC4000004` / `0x84000004`).
    pub fn psci_affinity_info(&self, target_mpidr: u64) -> u64 {
        let aff = target_mpidr & 0x00FF_00FF_FFFF;
        if (aff >> 8) != 0 || (aff as usize) >= self.num_vcpus {
            return PSCI_RET_INVALID_PARAMETERS;
        }
        let target_id = aff as usize;
        match self.vcpus[target_id].state.load(Ordering::Acquire) {
            VCPU_STATE_OFF | VCPU_STATE_HALTED => PSCI_AFFINITY_OFF,
            VCPU_STATE_STARTING | VCPU_STATE_BOOTING => PSCI_AFFINITY_ON_PENDING,
            _ => PSCI_AFFINITY_ON,
        }
    }

    /// Mark `vcpu_id` as actively executing guest instructions and return the current TLB epoch.
    #[inline]
    pub fn enter_running(&self, vcpu_id: usize) -> u64 {
        self.online_running_mask
            .fetch_or(1u32 << vcpu_id, Ordering::SeqCst);
        self.tlb_global_epoch.load(Ordering::SeqCst)
    }

    /// Mark `vcpu_id` as NOT actively executing guest instructions (WFI, pause, or outside batch).
    #[inline]
    pub fn leave_running(&self, vcpu_id: usize) {
        self.online_running_mask
            .fetch_and(!(1u32 << vcpu_id), Ordering::SeqCst);
    }

    /// Broadcast a granular cross-vCPU TLB / IC shootdown operation (`Va`, `Asid`, `IcSync`, `ProtectPa`, `All`).
    ///
    /// Writes the ring slot BEFORE publishing `tlb_global_epoch` so concurrent readers never observe
    /// an epoch whose slot is still unpopulated. Does NOT advance `tlb_ack_epoch`; callers that execute
    /// on a running vCPU must apply local ops first and then update `tlb_ack_epoch` (or use
    /// `broadcast_tlb_op_and_drain`).
    pub fn broadcast_tlb_op(&self, op: TlbShootdownOp) -> u64 {
        let mut ring = self.tlb_ring.lock().unwrap_or_else(|e| e.into_inner());
        let new_epoch = self.tlb_global_epoch.load(Ordering::Acquire) + 1;
        ring.entries[(new_epoch as usize) & (TLBI_RING_SIZE - 1)] = (new_epoch, op);
        self.tlb_global_epoch.store(new_epoch, Ordering::SeqCst);
        new_epoch
    }

    /// Atomically drain any peer shootdowns in `(from_epoch + 1)..=prev_global` AND publish `op`
    /// as `prev_global + 1` under the ring lock.
    ///
    /// Returns `(new_epoch, overflow)`:
    /// - If `overflow == false`, `out_intervening` contains every peer op strictly between
    ///   `from_epoch` and `new_epoch`; the caller must apply `out_intervening` followed by `op`
    ///   before updating `local_tlb_epoch` and `tlb_ack_epoch` to `new_epoch`.
    /// - If `overflow == true`, the caller must run `flush_tlb_all()` before updating epochs to `new_epoch`.
    pub fn broadcast_tlb_op_and_drain(
        &self,
        from_epoch: u64,
        op: TlbShootdownOp,
        out_intervening: &mut Vec<TlbShootdownOp>,
    ) -> (u64, bool) {
        out_intervening.clear();
        let mut ring = self.tlb_ring.lock().unwrap_or_else(|e| e.into_inner());
        let prev = self.tlb_global_epoch.load(Ordering::Acquire);
        let mut overflow = false;
        if prev != from_epoch {
            if prev < from_epoch || prev.saturating_sub(from_epoch) > (TLBI_RING_SIZE as u64) {
                overflow = true;
            } else {
                for ep in (from_epoch + 1)..=prev {
                    let (slot_ep, prev_op) = ring.entries[(ep as usize) & (TLBI_RING_SIZE - 1)];
                    if slot_ep != ep {
                        out_intervening.clear();
                        overflow = true;
                        break;
                    }
                    out_intervening.push(prev_op);
                }
            }
        }
        let new_epoch = prev + 1;
        ring.entries[(new_epoch as usize) & (TLBI_RING_SIZE - 1)] = (new_epoch, op);
        self.tlb_global_epoch.store(new_epoch, Ordering::SeqCst);
        (new_epoch, overflow)
    }

    /// Drain all granular shootdown operations in `(from_epoch + 1)..=cur_epoch` into `out`.
    /// Returns `Some(cur_epoch)` if all ops were replayed cleanly, or `None` on ring overflow
    /// (caller must fall back to `flush_tlb_all()` and advance `local_tlb_epoch` to the epoch
    /// read BEFORE `flush_tlb_all()`).
    pub fn drain_tlb_ops(
        &self,
        from_epoch: u64,
        out: &mut Vec<TlbShootdownOp>,
    ) -> Option<u64> {
        out.clear();
        let cur = self.tlb_global_epoch.load(Ordering::Acquire);
        if cur == from_epoch {
            return Some(cur);
        }
        if cur < from_epoch || cur.saturating_sub(from_epoch) > (TLBI_RING_SIZE as u64) {
            return None;
        }
        let ring = self.tlb_ring.lock().unwrap_or_else(|e| e.into_inner());
        let latest = self.tlb_global_epoch.load(Ordering::Acquire);
        if latest.saturating_sub(from_epoch) > (TLBI_RING_SIZE as u64) {
            return None;
        }
        for ep in (from_epoch + 1)..=latest {
            let (slot_ep, op) = ring.entries[(ep as usize) & (TLBI_RING_SIZE - 1)];
            if slot_ep != ep {
                out.clear();
                return None;
            }
            out.push(op);
        }
        Some(latest)
    }

    /// Complete a `DSB ISH` barrier after `TLBI *IS`, waiting until all other currently-running
    /// vCPUs have observed `need_epoch`. WFI/OFF/paused vCPUs are skipped (they flush on wake).
    /// Also services incoming shootdowns from peer vCPUs to guarantee deadlock freedom.
    ///
    /// `flush_local` returns `Some(applied_epoch)` after applying local shootdowns up through
    /// `applied_epoch`, or `None` when called on behalf of a non-running vCPU (such as host-side
    /// JIT page protection outside `step_batch`), in which case `tlb_ack_epoch` is NOT advanced.
    pub fn wait_tlb_shootdown<F: FnMut() -> Option<u64>>(
        &self,
        self_vcpu: usize,
        need_epoch: u64,
        mut flush_local: F,
    ) {
        let self_bit = 1u32 << self_vcpu;
        let mut can_flush_local = true;
        let mut spins = 0u32;
        loop {
            // Service any newer concurrent TLBI from peer vCPUs to prevent mutual deadlock!
            if can_flush_local {
                let cur_global = self.tlb_global_epoch.load(Ordering::SeqCst);
                let my_ack = self.vcpus[self_vcpu].tlb_ack_epoch.load(Ordering::Relaxed);
                if cur_global > my_ack {
                    if let Some(applied_ep) = flush_local() {
                        self.vcpus[self_vcpu]
                            .tlb_ack_epoch
                            .store(applied_ep, Ordering::Release);
                    } else {
                        can_flush_local = false;
                    }
                }
            }

            if self.halt_requested.load(Ordering::Acquire) != 0
                || self.pause_requested.load(Ordering::Acquire) != 0
            {
                return;
            }

            let running = self.online_running_mask.load(Ordering::SeqCst) & !self_bit;
            let mut all_done = true;
            let mut mask = running;
            while mask != 0 {
                let peer = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                if peer < self.num_vcpus
                    && self.vcpus[peer].tlb_ack_epoch.load(Ordering::Acquire) < need_epoch
                {
                    all_done = false;
                    break;
                }
            }
            if all_done {
                return;
            }

            spins = spins.wrapping_add(1);
            if spins < 256 {
                std::hint::spin_loop();
            } else {
                #[cfg(not(target_family = "wasm"))]
                std::thread::yield_now();
                #[cfg(target_family = "wasm")]
                std::hint::spin_loop();
            }
        }
    }

    /// If `fast_forward_all_wfi` is enabled and NO online vCPU is running or booting,
    /// advance the shared monotonic clock to the earliest armed timer deadline across all
    /// online WFI vCPUs and wake the corresponding vCPU(s).
    pub fn try_fast_forward_all_wfi(&self) -> bool {
        if self.fast_forward_all_wfi.load(Ordering::Acquire) == 0 {
            return false;
        }
        if self.online_running_mask.load(Ordering::SeqCst) != 0 {
            return false;
        }
        let mut earliest = u64::MAX;
        let mut any_booting = false;
        for vcpu in self.vcpus.iter().take(self.num_vcpus) {
            let st = vcpu.state.load(Ordering::Acquire);
            if st == VCPU_STATE_STARTING || st == VCPU_STATE_BOOTING || st == VCPU_STATE_RUNNING {
                any_booting = true;
                break;
            }
            if st == VCPU_STATE_WFI {
                let dl = vcpu.next_deadline_ticks.load(Ordering::Acquire);
                if dl < earliest {
                    earliest = dl;
                }
            }
        }
        if any_booting || earliest == u64::MAX {
            return false;
        }
        // Re-check running mask before advancing to prevent racing a waking CPU.
        if self.online_running_mask.load(Ordering::SeqCst) != 0 {
            return false;
        }
        let now = self.clock.now_ticks();
        let target = if earliest > now { earliest } else { now.saturating_add(1) };
        self.clock.advance_to(target);
        for i in 0..self.num_vcpus {
            if self.vcpus[i].state.load(Ordering::Acquire) == VCPU_STATE_WFI {
                let dl = self.vcpus[i].next_deadline_ticks.load(Ordering::Acquire);
                if dl <= target {
                    self.wake_vcpu(i);
                }
            }
        }
        true
    }

    /// Interactive (non-fast-forward) idle clock tick: when all online vCPUs are simultaneously
    /// in WFI, advance the shared clock at 1x real wall-clock speed and wake expired timers.
    pub fn try_tick_idle_wall(&self) -> bool {
        if self.fast_forward_all_wfi.load(Ordering::Acquire) != 0 {
            return false;
        }
        if self.online_running_mask.load(Ordering::SeqCst) != 0 {
            return false;
        }
        for vcpu in self.vcpus.iter().take(self.num_vcpus) {
            let st = vcpu.state.load(Ordering::Acquire);
            if st == VCPU_STATE_STARTING || st == VCPU_STATE_BOOTING || st == VCPU_STATE_RUNNING {
                return false;
            }
        }
        let now = self.clock.advance_idle_wall();
        for i in 0..self.num_vcpus {
            if self.vcpus[i].state.load(Ordering::Acquire) == VCPU_STATE_WFI {
                let dl = self.vcpus[i].next_deadline_ticks.load(Ordering::Acquire);
                if dl <= now {
                    self.wake_vcpu(i);
                }
            }
        }
        true
    }

    /// Signal an ARM `SEV` event to wake any vCPUs paused briefly inside `WFE`.
    #[inline]
    pub fn signal_sev(&self) {
        self.sev_epoch.fetch_add(1, Ordering::Release);
        #[cfg(all(target_family = "wasm", target_feature = "atomics"))]
        atomic_notify32(&self.sev_epoch);
    }

    /// Briefly yield host execution on `WFE` so contending spinlock waiters do not starve lock holders.
    #[inline]
    pub fn wait_sev_brief(&self) {
        self.wfe_waiters.fetch_add(1, Ordering::SeqCst);
        #[cfg(not(target_family = "wasm"))]
        {
            std::thread::yield_now();
        }
        #[cfg(all(target_family = "wasm", target_feature = "atomics"))]
        {
            let seen = self.sev_epoch.load(Ordering::Acquire);
            atomic_wait32(&self.sev_epoch, seen, SMP_WFE_WAIT_NS);
        }
        #[cfg(all(target_family = "wasm", not(target_feature = "atomics")))]
        {
            std::hint::spin_loop();
        }
        self.wfe_waiters.fetch_sub(1, Ordering::Release);
    }

    /// Check whether a monitored exclusive RAM word has changed from `expected`.
    ///
    /// # Safety
    /// `ptr` must point to naturally aligned valid guest RAM for `1 << size` bytes.
    #[inline]
    pub unsafe fn monitored_word_changed(ptr: *mut u8, size: u8, expected: u64) -> bool {
        atomic_load_aligned(ptr, size as u32, Ordering::Acquire) != expected
    }

    /// Return earliest enabled, unmasked timer deadline (in 24 MHz ticks) for `vcpu_id`, or `None`.
    pub fn sync_vcpu_timer(
        &self,
        vcpu_id: usize,
        timer: &crate::timer::GenericTimer,
    ) -> Option<u64> {
        let now = self.clock.now_ticks();
        let rd = &self.gic.redist[vcpu_id];
        let virt_enabled = timer.virt_enabled();
        let virt_masked = timer.virt_masked();
        let virt_cval = timer.virt_cval();
        let phys_enabled = timer.phys_enabled();
        let phys_masked = timer.phys_masked();
        let phys_cval = timer.phys_cval();

        let virt_irq = virt_enabled && !virt_masked && now >= virt_cval;
        let phys_irq = phys_enabled && !phys_masked && now >= phys_cval;
        rd.set_ppi_level(TIMER_PPI_VIRT, virt_irq);
        rd.set_ppi_level(TIMER_PPI_PHYS, phys_irq);

        let mut next: Option<u64> = None;
        if virt_enabled && !virt_masked && rd.is_enabled(TIMER_PPI_VIRT) {
            next = Some(virt_cval);
        }
        if phys_enabled && !phys_masked && rd.is_enabled(TIMER_PPI_PHYS) {
            next = Some(next.map_or(phys_cval, |d| d.min(phys_cval)));
        }
        self.vcpus[vcpu_id]
            .next_deadline_ticks
            .store(next.unwrap_or(u64::MAX), Ordering::Release);
        next
    }

    /// Return remaining nanoseconds until the next armed timer deadline relevant to vCPU 0's
    /// idle scheduler: when all online vCPUs are parked in WFI, returns the earliest deadline
    /// across all online WFI vCPUs so vCPU 0 wakes in time to advance the shared idle clock;
    /// while any peer vCPU is running, returns vCPU 0's own deadline (peers wake vCPU 0 via
    /// `wake_futex` on SGI/SPI/Metal/JIT events).
    pub fn next_wfi_deadline_ns(&self) -> Option<u64> {
        let mut any_active = self.online_running_mask.load(Ordering::Acquire) != 0;
        let mut earliest_all = u64::MAX;
        if !any_active {
            for vcpu in self.vcpus.iter().take(self.num_vcpus) {
                let st = vcpu.state.load(Ordering::Acquire);
                if matches!(
                    st,
                    VCPU_STATE_STARTING | VCPU_STATE_BOOTING | VCPU_STATE_RUNNING
                ) {
                    any_active = true;
                    break;
                }
                if st == VCPU_STATE_WFI {
                    let dl = vcpu.next_deadline_ticks.load(Ordering::Acquire);
                    if dl < earliest_all {
                        earliest_all = dl;
                    }
                }
            }
        }
        let target = if any_active {
            self.vcpus[0].next_deadline_ticks.load(Ordering::Acquire)
        } else {
            earliest_all
        };
        if target == u64::MAX {
            return None;
        }
        let now = self.clock.now_ticks();
        if target <= now {
            Some(0)
        } else {
            Some(SmpClock::ticks_to_ns(target - now))
        }
    }

    /// Return bitmask of vCPUs that are currently online (`STARTING`, `BOOTING`, `RUNNING`, or `WFI`).
    pub fn online_mask(&self) -> u32 {
        let mut mask = 0u32;
        for (i, vcpu) in self.vcpus.iter().enumerate().take(self.num_vcpus) {
            let st = vcpu.state.load(Ordering::Acquire);
            if matches!(
                st,
                VCPU_STATE_STARTING | VCPU_STATE_BOOTING | VCPU_STATE_RUNNING | VCPU_STATE_WFI
            ) {
                mask |= 1u32 << i;
            }
        }
        mask
    }

    /// Signal a system-wide halt (`SYSTEM_OFF`, `SYSTEM_RESET`, or fatal error) and wake all vCPUs.
    pub fn request_halt(&self, code: u32) {
        self.halt_code.store(code, Ordering::Release);
        self.halt_requested.store(1, Ordering::Release);
        self.wake_all();
    }

    /// Total instructions executed across all vCPUs (lock-free telemetry sum).
    pub fn total_insns(&self) -> u64 {
        let mut sum = 0u64;
        for vcpu in self.vcpus.iter().take(self.num_vcpus) {
            sum = sum.saturating_add(vcpu.insn_count_shared.load(Ordering::Relaxed));
        }
        sum
    }
}

// ---- SMP Hardware / Wasm Atomics & Striped 128-bit Pair Helpers ----

use std::sync::atomic::{fence, AtomicU16};

use crate::cpu::Cpu;
use crate::mmu::{self, AccessType};
use crate::SystemBus;

#[inline]
fn sign_extend_u64(val: u64, bits: u32) -> u64 {
    if bits >= 64 {
        val
    } else {
        let shift = 64 - bits;
        (((val << shift) as i64) >> shift) as u64
    }
}

#[inline]
unsafe fn atomic_load_aligned(ptr: *mut u8, size: u32, ord: Ordering) -> u64 {
    match size {
        0 => AtomicU8::from_ptr(ptr).load(ord) as u64,
        1 => AtomicU16::from_ptr(ptr as *mut u16).load(ord) as u64,
        2 => AtomicU32::from_ptr(ptr as *mut u32).load(ord) as u64,
        _ => AtomicU64::from_ptr(ptr as *mut u64).load(ord),
    }
}

#[inline]
unsafe fn atomic_store_aligned(ptr: *mut u8, size: u32, val: u64, ord: Ordering) {
    match size {
        0 => AtomicU8::from_ptr(ptr).store(val as u8, ord),
        1 => AtomicU16::from_ptr(ptr as *mut u16).store(val as u16, ord),
        2 => AtomicU32::from_ptr(ptr as *mut u32).store(val as u32, ord),
        _ => AtomicU64::from_ptr(ptr as *mut u64).store(val, ord),
    }
}

#[inline]
unsafe fn atomic_cas_aligned(ptr: *mut u8, size: u32, expected: u64, new_val: u64) -> Result<u64, u64> {
    match size {
        0 => AtomicU8::from_ptr(ptr)
            .compare_exchange(expected as u8, new_val as u8, Ordering::SeqCst, Ordering::SeqCst)
            .map(|v| v as u64)
            .map_err(|v| v as u64),
        1 => AtomicU16::from_ptr(ptr as *mut u16)
            .compare_exchange(
                expected as u16,
                new_val as u16,
                Ordering::SeqCst,
                Ordering::SeqCst,
            )
            .map(|v| v as u64)
            .map_err(|v| v as u64),
        2 => AtomicU32::from_ptr(ptr as *mut u32)
            .compare_exchange(
                expected as u32,
                new_val as u32,
                Ordering::SeqCst,
                Ordering::SeqCst,
            )
            .map(|v| v as u64)
            .map_err(|v| v as u64),
        _ => AtomicU64::from_ptr(ptr as *mut u64).compare_exchange(
            expected,
            new_val,
            Ordering::SeqCst,
            Ordering::SeqCst,
        ),
    }
}

#[inline]
fn lse_compute_op(o3: u32, opc: u32, size: u32, old: u64, operand: u64) -> u64 {
    if o3 == 1 && opc == 0 {
        return operand;
    }
    let bits = 8u32 << size;
    let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
    let a = old & mask;
    let b = operand & mask;
    match opc {
        0 => a.wrapping_add(b) & mask,
        1 => a & !b,
        2 => a ^ b,
        3 => a | b,
        4 => {
            let sa = sign_extend_u64(a, bits) as i64;
            let sb = sign_extend_u64(b, bits) as i64;
            (sa.max(sb) as u64) & mask
        }
        5 => {
            let sa = sign_extend_u64(a, bits) as i64;
            let sb = sign_extend_u64(b, bits) as i64;
            (sa.min(sb) as u64) & mask
        }
        6 => a.max(b),
        7 => a.min(b),
        _ => old,
    }
}

#[inline]
unsafe fn atomic_rmw_aligned(ptr: *mut u8, size: u32, o3: u32, opc: u32, operand: u64) -> u64 {
    if o3 == 1 && opc == 0 {
        return match size {
            0 => AtomicU8::from_ptr(ptr).swap(operand as u8, Ordering::SeqCst) as u64,
            1 => AtomicU16::from_ptr(ptr as *mut u16).swap(operand as u16, Ordering::SeqCst) as u64,
            2 => AtomicU32::from_ptr(ptr as *mut u32).swap(operand as u32, Ordering::SeqCst) as u64,
            _ => AtomicU64::from_ptr(ptr as *mut u64).swap(operand, Ordering::SeqCst),
        };
    }
    match (size, opc) {
        (0, 0) => AtomicU8::from_ptr(ptr).fetch_add(operand as u8, Ordering::SeqCst) as u64,
        (0, 1) => AtomicU8::from_ptr(ptr).fetch_and(!(operand as u8), Ordering::SeqCst) as u64,
        (0, 2) => AtomicU8::from_ptr(ptr).fetch_xor(operand as u8, Ordering::SeqCst) as u64,
        (0, 3) => AtomicU8::from_ptr(ptr).fetch_or(operand as u8, Ordering::SeqCst) as u64,
        (1, 0) => {
            AtomicU16::from_ptr(ptr as *mut u16).fetch_add(operand as u16, Ordering::SeqCst) as u64
        }
        (1, 1) => {
            AtomicU16::from_ptr(ptr as *mut u16).fetch_and(!(operand as u16), Ordering::SeqCst)
                as u64
        }
        (1, 2) => {
            AtomicU16::from_ptr(ptr as *mut u16).fetch_xor(operand as u16, Ordering::SeqCst) as u64
        }
        (1, 3) => {
            AtomicU16::from_ptr(ptr as *mut u16).fetch_or(operand as u16, Ordering::SeqCst) as u64
        }
        (2, 0) => {
            AtomicU32::from_ptr(ptr as *mut u32).fetch_add(operand as u32, Ordering::SeqCst) as u64
        }
        (2, 1) => {
            AtomicU32::from_ptr(ptr as *mut u32).fetch_and(!(operand as u32), Ordering::SeqCst)
                as u64
        }
        (2, 2) => {
            AtomicU32::from_ptr(ptr as *mut u32).fetch_xor(operand as u32, Ordering::SeqCst) as u64
        }
        (2, 3) => {
            AtomicU32::from_ptr(ptr as *mut u32).fetch_or(operand as u32, Ordering::SeqCst) as u64
        }
        (3, 0) => AtomicU64::from_ptr(ptr as *mut u64).fetch_add(operand, Ordering::SeqCst),
        (3, 1) => AtomicU64::from_ptr(ptr as *mut u64).fetch_and(!operand, Ordering::SeqCst),
        (3, 2) => AtomicU64::from_ptr(ptr as *mut u64).fetch_xor(operand, Ordering::SeqCst),
        (3, 3) => AtomicU64::from_ptr(ptr as *mut u64).fetch_or(operand, Ordering::SeqCst),
        _ => {
            // LDSMAX / LDSMIN / LDUMAX / LDUMIN via CAS loop
            loop {
                let cur = atomic_load_aligned(ptr, size, Ordering::Acquire);
                let next = lse_compute_op(o3, opc, size, cur, operand);
                if atomic_cas_aligned(ptr, size, cur, next).is_ok() {
                    return cur;
                }
            }
        }
    }
}

/// SMP LSE atomic RMW (`SWP`, `LDADD`, `LDCLR`, `LDEOR`, `LDSET`, `LDSMAX`, `LDSMIN`, `LDUMAX`, `LDUMIN`).
#[allow(clippy::too_many_arguments)]
pub fn exec_lse_atomic_smp<B: SystemBus>(
    cpu: &mut Cpu,
    bus: &mut B,
    size: u32,
    o3: u32,
    opc: u32,
    rs: u32,
    rt: u32,
    addr: u64,
) {
    let el = cpu.current_el();
    let width = 1usize << size;
    let align_mask = (width - 1) as u64;
    let operand = cpu.reg(rs);

    let (pa, ram_off) = match mmu::translate(cpu, bus, addr, el, AccessType::Write) {
        Ok(res) => res,
        Err(f) => {
            mmu::take_data_abort(cpu, addr, true, f.fsc);
            return;
        }
    };

    let page_mask = cpu.tlb_page_mask;
    let page_size = cpu.tlb_page_size;
    if ram_off != usize::MAX && (pa & align_mask) == 0 {
        let off = ram_off + (pa & page_mask) as usize;
        // SAFETY: `ram_raw_ptr` is page-aligned and `pa` is aligned to `width`, so `ptr` is aligned and in-bounds.
        let old = unsafe {
            let ptr = bus.ram_raw_ptr().add(off);
            atomic_rmw_aligned(ptr, size, o3, opc, operand)
        };
        if cpu.excl.valid && (pa & !0x3F) == cpu.excl.pa_granule {
            cpu.excl.valid = false;
        }
        cpu.set_reg(rt, old);
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    // Unaligned or MMIO fallback guarded by striped spinlock.
    if ((addr & page_mask) as usize) + width > page_size {
        if let Err(f) = mmu::translate(
            cpu,
            bus,
            addr.wrapping_add((width - 1) as u64),
            el,
            AccessType::Write,
        ) {
            mmu::take_data_abort(cpu, addr.wrapping_add((width - 1) as u64), true, f.fsc);
            return;
        }
    }
    let smp_ptr = bus.smp_shared().map(|s| s as *const SmpShared);
    // SAFETY: `smp_ptr` outlives this call (`bus` owns/holds `Arc<SmpShared>`).
    let _guard = smp_ptr.map(|p| unsafe { &*p }.lock_stripes(pa, width as u64));
    let old = match size {
        0 => match mmu::load_u8(cpu, bus, addr) {
            Some(v) => v as u64,
            None => return,
        },
        1 => match mmu::load_u16(cpu, bus, addr) {
            Some(v) => v as u64,
            None => return,
        },
        2 => match mmu::load_u32(cpu, bus, addr) {
            Some(v) => v as u64,
            None => return,
        },
        _ => match mmu::load_u64(cpu, bus, addr) {
            Some(v) => v,
            None => return,
        },
    };
    let new_val = lse_compute_op(o3, opc, size, old, operand);
    let ok = match size {
        0 => mmu::store_u8(cpu, bus, addr, new_val as u8),
        1 => mmu::store_u16(cpu, bus, addr, new_val as u16),
        2 => mmu::store_u32(cpu, bus, addr, new_val as u32),
        _ => mmu::store_u64(cpu, bus, addr, new_val),
    };
    if !ok {
        return;
    }
    fence(Ordering::SeqCst);
    cpu.set_reg(rt, old);
    cpu.pc = cpu.pc.wrapping_add(4);
}

/// SMP `CAS` / `CASA` / `CASL` / `CASAL`.
pub fn exec_cas_smp<B: SystemBus>(
    cpu: &mut Cpu,
    bus: &mut B,
    size: u32,
    rs: u32,
    rt: u32,
    addr: u64,
) {
    let el = cpu.current_el();
    let width = 1usize << size;
    let align_mask = (width - 1) as u64;
    let expected = cpu.reg(rs);
    let new_val = cpu.reg(rt);

    let page_mask = cpu.tlb_page_mask;
    let page_size = cpu.tlb_page_size;
    match mmu::translate(cpu, bus, addr, el, AccessType::Write) {
        Ok((pa, ram_off)) => {
            if ram_off != usize::MAX && (pa & align_mask) == 0 {
                let off = ram_off + (pa & page_mask) as usize;
                // SAFETY: naturally aligned RAM address inside guest RAM.
                let res = unsafe {
                    let ptr = bus.ram_raw_ptr().add(off);
                    atomic_cas_aligned(ptr, size, expected, new_val)
                };
                if res.is_ok() && cpu.excl.valid && (pa & !0x3F) == cpu.excl.pa_granule {
                    cpu.excl.valid = false;
                }
                let old = match res {
                    Ok(v) | Err(v) => v,
                };
                cpu.set_reg(rs, old);
                cpu.pc = cpu.pc.wrapping_add(4);
                return;
            }
            if ((addr & page_mask) as usize) + width > page_size {
                if let Err(f) = mmu::translate(
                    cpu,
                    bus,
                    addr.wrapping_add((width - 1) as u64),
                    el,
                    AccessType::Write,
                ) {
                    mmu::take_data_abort(cpu, addr.wrapping_add((width - 1) as u64), true, f.fsc);
                    return;
                }
            }
            let smp_ptr = bus.smp_shared().map(|s| s as *const SmpShared);
            let _guard = smp_ptr.map(|p| unsafe { &*p }.lock_stripes(pa, width as u64));
            let old = match size {
                0 => match mmu::load_u8(cpu, bus, addr) {
                    Some(v) => v as u64,
                    None => return,
                },
                1 => match mmu::load_u16(cpu, bus, addr) {
                    Some(v) => v as u64,
                    None => return,
                },
                2 => match mmu::load_u32(cpu, bus, addr) {
                    Some(v) => v as u64,
                    None => return,
                },
                _ => match mmu::load_u64(cpu, bus, addr) {
                    Some(v) => v,
                    None => return,
                },
            };
            let mask = match size {
                0 => 0xFF,
                1 => 0xFFFF,
                2 => 0xFFFF_FFFF,
                _ => u64::MAX,
            };
            if (old & mask) == (expected & mask) {
                let ok = match size {
                    0 => mmu::store_u8(cpu, bus, addr, new_val as u8),
                    1 => mmu::store_u16(cpu, bus, addr, new_val as u16),
                    2 => mmu::store_u32(cpu, bus, addr, new_val as u32),
                    _ => mmu::store_u64(cpu, bus, addr, new_val),
                };
                if !ok {
                    return;
                }
            }
            fence(Ordering::SeqCst);
            cpu.set_reg(rs, old);
            cpu.pc = cpu.pc.wrapping_add(4);
        }
        Err(write_fault) => {
            // Check if a failing CAS on a read-only page should return old without faulting.
            let old = match size {
                0 => mmu::load_u8(cpu, bus, addr).map(|v| v as u64),
                1 => mmu::load_u16(cpu, bus, addr).map(|v| v as u64),
                2 => mmu::load_u32(cpu, bus, addr).map(|v| v as u64),
                _ => mmu::load_u64(cpu, bus, addr),
            };
            let Some(old) = old else { return };
            let mask = match size {
                0 => 0xFF,
                1 => 0xFFFF,
                2 => 0xFFFF_FFFF,
                _ => u64::MAX,
            };
            if (old & mask) == (expected & mask) {
                mmu::take_data_abort(cpu, addr, true, write_fault.fsc);
                return;
            }
            cpu.set_reg(rs, old);
            cpu.pc = cpu.pc.wrapping_add(4);
        }
    }
}

/// SMP `LDAR` / `STLR` (real acquire load / release store on aligned RAM).
pub fn exec_ldar_stlr_smp<B: SystemBus>(
    cpu: &mut Cpu,
    bus: &mut B,
    size: u32,
    is_load: bool,
    rt: u32,
    addr: u64,
) {
    let el = cpu.current_el();
    let page_mask = cpu.tlb_page_mask;
    let width = 1usize << size;
    let align_mask = (width - 1) as u64;
    if is_load {
        match mmu::translate(cpu, bus, addr, el, AccessType::Read) {
            Ok((pa, ram_off)) if ram_off != usize::MAX && (pa & align_mask) == 0 => {
                let off = ram_off + (pa & page_mask) as usize;
                let val = unsafe { atomic_load_aligned(bus.ram_raw_ptr().add(off), size, Ordering::Acquire) };
                cpu.set_reg(rt, val);
                cpu.pc = cpu.pc.wrapping_add(4);
            }
            _ => {
                let val = match size {
                    0 => mmu::load_u8(cpu, bus, addr).map(|v| v as u64),
                    1 => mmu::load_u16(cpu, bus, addr).map(|v| v as u64),
                    2 => mmu::load_u32(cpu, bus, addr).map(|v| v as u64),
                    _ => mmu::load_u64(cpu, bus, addr),
                };
                let Some(v) = val else { return };
                fence(Ordering::Acquire);
                cpu.set_reg(rt, v);
                cpu.pc = cpu.pc.wrapping_add(4);
            }
        }
    } else {
        let val = cpu.reg(rt);
        match mmu::translate(cpu, bus, addr, el, AccessType::Write) {
            Ok((pa, ram_off)) if ram_off != usize::MAX && (pa & align_mask) == 0 => {
                if cpu.excl.valid && (pa & !0x3F) == cpu.excl.pa_granule {
                    cpu.excl.valid = false;
                }
                let off = ram_off + (pa & page_mask) as usize;
                unsafe { atomic_store_aligned(bus.ram_raw_ptr().add(off), size, val, Ordering::Release) };
                cpu.pc = cpu.pc.wrapping_add(4);
            }
            _ => {
                fence(Ordering::Release);
                let ok = match size {
                    0 => mmu::store_u8(cpu, bus, addr, val as u8),
                    1 => mmu::store_u16(cpu, bus, addr, val as u16),
                    2 => mmu::store_u32(cpu, bus, addr, val as u32),
                    _ => mmu::store_u64(cpu, bus, addr, val),
                };
                if !ok {
                    return;
                }
                cpu.pc = cpu.pc.wrapping_add(4);
            }
        }
    }
}

/// SMP single exclusive `LDXR`/`LDAXR`/`STXR`/`STLXR` lowered to recorded-value CAS.
pub fn exec_excl_single_smp<B: SystemBus>(
    cpu: &mut Cpu,
    bus: &mut B,
    size: u32,
    is_load: bool,
    rs: u32,
    rt: u32,
    addr: u64,
) {
    let el = cpu.current_el();
    let page_mask = cpu.tlb_page_mask;
    let width = 1usize << size;
    let align_mask = (width - 1) as u64;

    if is_load {
        let (pa, ram_off) = match mmu::translate(cpu, bus, addr, el, AccessType::Read) {
            Ok(res) => res,
            Err(f) => {
                mmu::take_data_abort(cpu, addr, false, f.fsc);
                return;
            }
        };
        let val = if ram_off != usize::MAX && (pa & align_mask) == 0 {
            let off = ram_off + (pa & page_mask) as usize;
            unsafe { atomic_load_aligned(bus.ram_raw_ptr().add(off), size, Ordering::Acquire) }
        } else {
            let v = match size {
                0 => mmu::load_u8(cpu, bus, addr).map(|v| v as u64),
                1 => mmu::load_u16(cpu, bus, addr).map(|v| v as u64),
                2 => mmu::load_u32(cpu, bus, addr).map(|v| v as u64),
                _ => mmu::load_u64(cpu, bus, addr),
            };
            let Some(v) = v else { return };
            v
        };
        cpu.excl.valid = true;
        cpu.excl.pa_granule = pa & !0x3F;
        cpu.excl_pa = pa;
        cpu.excl_size = size as u8;
        cpu.excl_is_pair = false;
        cpu.excl_expected_lo = val;
        cpu.set_reg(rt, val);
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    // STXR / STLXR
    let (pa, ram_off) = match mmu::translate(cpu, bus, addr, el, AccessType::Write) {
        Ok(res) => res,
        Err(f) => {
            mmu::take_data_abort(cpu, addr, true, f.fsc);
            return;
        }
    };
    let matches = cpu.excl.valid
        && !cpu.excl_is_pair
        && cpu.excl_pa == pa
        && cpu.excl_size == size as u8;
    let expected = cpu.excl_expected_lo;
    cpu.excl.valid = false;

    if !matches {
        cpu.set_reg(rs, 1);
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    let new_val = cpu.reg(rt);
    if ram_off != usize::MAX && (pa & align_mask) == 0 {
        let off = ram_off + (pa & page_mask) as usize;
        let res = unsafe { atomic_cas_aligned(bus.ram_raw_ptr().add(off), size, expected, new_val) };
        cpu.set_reg(rs, if res.is_ok() { 0 } else { 1 });
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    // Unaligned / MMIO fallback under stripe lock.
    let smp_ptr = bus.smp_shared().map(|s| s as *const SmpShared);
    let _guard = smp_ptr.map(|p| unsafe { &*p }.lock_stripes(pa, width as u64));
    let cur = match size {
        0 => match mmu::load_u8(cpu, bus, addr) {
            Some(v) => v as u64,
            None => return,
        },
        1 => match mmu::load_u16(cpu, bus, addr) {
            Some(v) => v as u64,
            None => return,
        },
        2 => match mmu::load_u32(cpu, bus, addr) {
            Some(v) => v as u64,
            None => return,
        },
        _ => match mmu::load_u64(cpu, bus, addr) {
            Some(v) => v,
            None => return,
        },
    };
    let mask = match size {
        0 => 0xFF,
        1 => 0xFFFF,
        2 => 0xFFFF_FFFF,
        _ => u64::MAX,
    };
    if (cur & mask) == (expected & mask) {
        let ok = match size {
            0 => mmu::store_u8(cpu, bus, addr, new_val as u8),
            1 => mmu::store_u16(cpu, bus, addr, new_val as u16),
            2 => mmu::store_u32(cpu, bus, addr, new_val as u32),
            _ => mmu::store_u64(cpu, bus, addr, new_val),
        };
        if !ok {
            return;
        }
        fence(Ordering::SeqCst);
        cpu.set_reg(rs, 0);
    } else {
        cpu.set_reg(rs, 1);
    }
    cpu.pc = cpu.pc.wrapping_add(4);
}

/// SMP 64-bit / 128-bit pair exclusive `LDXP`/`LDAXP`/`STXP`/`STLXP` via striped spinlock + gen.
#[allow(clippy::too_many_arguments)]
pub fn exec_excl_pair_smp<B: SystemBus>(
    cpu: &mut Cpu,
    bus: &mut B,
    is_64: bool,
    is_load: bool,
    rs: u32,
    rt: u32,
    rt2: u32,
    addr: u64,
) {
    let el = cpu.current_el();
    let page_mask = cpu.tlb_page_mask;
    let half: u64 = if is_64 { 8 } else { 4 };
    let half_size: u32 = if is_64 { 3 } else { 2 };
    let access = if is_load {
        AccessType::Read
    } else {
        AccessType::Write
    };

    let (pa0, ram0) = match mmu::translate(cpu, bus, addr, el, access) {
        Ok(res) => res,
        Err(f) => {
            mmu::take_data_abort(cpu, addr, !is_load, f.fsc);
            return;
        }
    };
    let (pa1, ram1) = match mmu::translate(cpu, bus, addr.wrapping_add(half), el, access) {
        Ok(res) => res,
        Err(f) => {
            mmu::take_data_abort(cpu, addr.wrapping_add(half), !is_load, f.fsc);
            return;
        }
    };

    let smp_ptr = bus.smp_shared().map(|s| s as *const SmpShared);
    let guard = smp_ptr.map(|p| unsafe { &*p }.lock_stripes(pa0, half * 2));
    let aligned_ram = ram0 != usize::MAX
        && ram1 != usize::MAX
        && (pa0 & (half - 1)) == 0
        && (pa1 & (half - 1)) == 0;

    if is_load {
        let (v1, v2) = if aligned_ram {
            let p0 = unsafe { bus.ram_raw_ptr().add(ram0 + (pa0 & page_mask) as usize) };
            let p1 = unsafe { bus.ram_raw_ptr().add(ram1 + (pa1 & page_mask) as usize) };
            unsafe {
                (
                    atomic_load_aligned(p0, half_size, Ordering::Acquire),
                    atomic_load_aligned(p1, half_size, Ordering::Acquire),
                )
            }
        } else if is_64 {
            let Some(v1) = mmu::load_u64(cpu, bus, addr) else { return };
            let Some(v2) = mmu::load_u64(cpu, bus, addr.wrapping_add(8)) else { return };
            (v1, v2)
        } else {
            let Some(v1) = mmu::load_u32(cpu, bus, addr) else { return };
            let Some(v2) = mmu::load_u32(cpu, bus, addr.wrapping_add(4)) else { return };
            (v1 as u64, v2 as u64)
        };
        let stripe_gen = guard.as_ref().map_or(0, |g| g.gen());
        drop(guard);

        cpu.excl.valid = true;
        cpu.excl.pa_granule = pa0 & !0x3F;
        cpu.excl_pa = pa0;
        cpu.excl_size = half as u8;
        cpu.excl_is_pair = true;
        cpu.excl_expected_lo = v1;
        cpu.excl_expected_hi = v2;
        cpu.excl_stripe_gen = stripe_gen;
        cpu.set_reg(rt, v1);
        cpu.set_reg(rt2, v2);
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    // STXP / STLXP
    let matches = cpu.excl.valid
        && cpu.excl_is_pair
        && cpu.excl_pa == pa0
        && cpu.excl_size == half as u8;
    let exp_lo = cpu.excl_expected_lo;
    let exp_hi = cpu.excl_expected_hi;
    let exp_gen = cpu.excl_stripe_gen;
    cpu.excl.valid = false;

    if !matches {
        drop(guard);
        cpu.set_reg(rs, 1);
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    let cur_gen = guard.as_ref().map_or(0, |g| g.gen());
    if cur_gen != exp_gen {
        drop(guard);
        cpu.set_reg(rs, 1);
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    let (cur1, cur2) = if aligned_ram {
        let p0 = unsafe { bus.ram_raw_ptr().add(ram0 + (pa0 & page_mask) as usize) };
        let p1 = unsafe { bus.ram_raw_ptr().add(ram1 + (pa1 & page_mask) as usize) };
        unsafe {
            (
                atomic_load_aligned(p0, half_size, Ordering::Acquire),
                atomic_load_aligned(p1, half_size, Ordering::Acquire),
            )
        }
    } else if is_64 {
        let Some(v1) = mmu::load_u64(cpu, bus, addr) else { return };
        let Some(v2) = mmu::load_u64(cpu, bus, addr.wrapping_add(8)) else { return };
        (v1, v2)
    } else {
        let Some(v1) = mmu::load_u32(cpu, bus, addr) else { return };
        let Some(v2) = mmu::load_u32(cpu, bus, addr.wrapping_add(4)) else { return };
        (v1 as u64, v2 as u64)
    };

    if cur1 == exp_lo && cur2 == exp_hi {
        let new1 = cpu.reg(rt);
        let new2 = cpu.reg(rt2);
        if aligned_ram {
            let p0 = unsafe { bus.ram_raw_ptr().add(ram0 + (pa0 & page_mask) as usize) };
            let p1 = unsafe { bus.ram_raw_ptr().add(ram1 + (pa1 & page_mask) as usize) };
            unsafe {
                atomic_store_aligned(p0, half_size, new1, Ordering::Release);
                atomic_store_aligned(p1, half_size, new2, Ordering::Release);
            }
        } else if is_64 {
            if !mmu::store_u64(cpu, bus, addr, new1)
                || !mmu::store_u64(cpu, bus, addr.wrapping_add(8), new2)
            {
                return;
            }
        } else if !mmu::store_u32(cpu, bus, addr, new1 as u32)
            || !mmu::store_u32(cpu, bus, addr.wrapping_add(4), new2 as u32)
        {
            return;
        }
        if let Some(ref g) = guard {
            g.bump_gen();
        }
        drop(guard);
        cpu.set_reg(rs, 0);
    } else {
        drop(guard);
        cpu.set_reg(rs, 1);
    }
    cpu.pc = cpu.pc.wrapping_add(4);
}

/// SMP 64-bit / 128-bit `CASP` via striped spinlock + gen table.
pub fn exec_casp_smp<B: SystemBus>(
    cpu: &mut Cpu,
    bus: &mut B,
    is_64: bool,
    rs: u32,
    rt: u32,
    addr: u64,
) {
    let el = cpu.current_el();
    let page_mask = cpu.tlb_page_mask;
    let half: u64 = if is_64 { 8 } else { 4 };
    let half_size: u32 = if is_64 { 3 } else { 2 };

    let (pa0, ram0) = match mmu::translate(cpu, bus, addr, el, AccessType::Write) {
        Ok(res) => res,
        Err(f) => {
            mmu::take_data_abort(cpu, addr, true, f.fsc);
            return;
        }
    };
    let (pa1, ram1) = match mmu::translate(cpu, bus, addr.wrapping_add(half), el, AccessType::Write) {
        Ok(res) => res,
        Err(f) => {
            mmu::take_data_abort(cpu, addr.wrapping_add(half), true, f.fsc);
            return;
        }
    };

    let smp_ptr = bus.smp_shared().map(|s| s as *const SmpShared);
    let guard = smp_ptr.map(|p| unsafe { &*p }.lock_stripes(pa0, half * 2));
    let aligned_ram = ram0 != usize::MAX
        && ram1 != usize::MAX
        && (pa0 & (half - 1)) == 0
        && (pa1 & (half - 1)) == 0;

    let (m0, m1) = if aligned_ram {
        let p0 = unsafe { bus.ram_raw_ptr().add(ram0 + (pa0 & page_mask) as usize) };
        let p1 = unsafe { bus.ram_raw_ptr().add(ram1 + (pa1 & page_mask) as usize) };
        unsafe {
            (
                atomic_load_aligned(p0, half_size, Ordering::Acquire),
                atomic_load_aligned(p1, half_size, Ordering::Acquire),
            )
        }
    } else if is_64 {
        let Some(v0) = mmu::load_u64(cpu, bus, addr) else { return };
        let Some(v1) = mmu::load_u64(cpu, bus, addr.wrapping_add(8)) else { return };
        (v0, v1)
    } else {
        let Some(v0) = mmu::load_u32(cpu, bus, addr) else { return };
        let Some(v1) = mmu::load_u32(cpu, bus, addr.wrapping_add(4)) else { return };
        (v0 as u64, v1 as u64)
    };

    let mask = if is_64 { u64::MAX } else { 0xFFFF_FFFF };
    let c0 = cpu.reg(rs) & mask;
    let c1 = cpu.reg(rs + 1) & mask;
    if m0 == c0 && m1 == c1 {
        let new0 = cpu.reg(rt);
        let new1 = cpu.reg(rt + 1);
        if aligned_ram {
            let p0 = unsafe { bus.ram_raw_ptr().add(ram0 + (pa0 & page_mask) as usize) };
            let p1 = unsafe { bus.ram_raw_ptr().add(ram1 + (pa1 & page_mask) as usize) };
            unsafe {
                atomic_store_aligned(p0, half_size, new0, Ordering::Release);
                atomic_store_aligned(p1, half_size, new1, Ordering::Release);
            }
        } else if is_64 {
            if !mmu::store_u64(cpu, bus, addr, new0)
                || !mmu::store_u64(cpu, bus, addr.wrapping_add(8), new1)
            {
                return;
            }
        } else if !mmu::store_u32(cpu, bus, addr, new0 as u32)
            || !mmu::store_u32(cpu, bus, addr.wrapping_add(4), new1 as u32)
        {
            return;
        }
        if let Some(ref g) = guard {
            g.bump_gen();
        }
        if cpu.excl.valid && (pa0 & !0x3F) == cpu.excl.pa_granule {
            cpu.excl.valid = false;
        }
    }
    drop(guard);

    cpu.set_reg(rs, m0);
    cpu.set_reg(rs + 1, m1);
    cpu.pc = cpu.pc.wrapping_add(4);
}
