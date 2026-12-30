use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::collections::VecDeque;
use std::fmt;
use std::ptr::{self, NonNull};
use std::slice;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, RwLock};

pub const RAM_BASE: u64 = 0x4000_0000;
pub const MAX_RAM_SIZE: usize = 2 * 1024 * 1024 * 1024;
/// Maximum contiguous guest RAM on 64-bit targets (`12 GiB`, leaving 4 GiB headroom inside the
/// 16 GiB browser `wasm64` `SharedArrayBuffer` limit for Metal SHM, snapshots, and worker stacks).
#[cfg(target_pointer_width = "64")]
pub const MAX_RAM_SIZE_64: usize = 12 * 1024 * 1024 * 1024;
/// Maximum contiguous guest RAM on wasm32 (`2046 MiB`, 2 MiB aligned, strictly `< isize::MAX`).
#[cfg(target_arch = "wasm32")]
pub const PLATFORM_MAX_RAM_SIZE: usize = 2046 * 1024 * 1024;
#[cfg(all(not(target_arch = "wasm32"), target_pointer_width = "64"))]
pub const PLATFORM_MAX_RAM_SIZE: usize = MAX_RAM_SIZE_64;
#[cfg(all(not(target_arch = "wasm32"), not(target_pointer_width = "64")))]
pub const PLATFORM_MAX_RAM_SIZE: usize = MAX_RAM_SIZE;

/// Content-addressed demand-paging chunk granularity (64 KiB).
pub const RAM_CHUNK_SHIFT: usize = 16;
pub const RAM_CHUNK_SIZE: usize = 1 << RAM_CHUNK_SHIFT;

const RAM_ALLOC_ALIGN: usize = 4096;

pub const CHUNK_STATE_MISSING: u8 = 0;
pub const CHUNK_STATE_LOADING: u8 = 1;
pub const CHUNK_STATE_PRESENT: u8 = 2;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemError {
    OutOfBounds { gpa: u64, len: usize },
    Misaligned { gpa: u64, align: usize },
    OutOfMemory { len: usize },
    FaultIo { chunk_idx: u32 },
}

impl fmt::Display for MemError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MemError::OutOfBounds { gpa, len } => {
                write!(f, "guest memory out of bounds: gpa={gpa:#x} len={len:#x}")
            }
            MemError::Misaligned { gpa, align } => {
                write!(f, "guest memory misaligned: gpa={gpa:#x} align={align}")
            }
            MemError::OutOfMemory { len } => {
                write!(f, "failed to allocate {len:#x} bytes for guest RAM")
            }
            MemError::FaultIo { chunk_idx } => {
                write!(f, "failed to fault demand-paged RAM chunk {chunk_idx}")
            }
        }
    }
}

impl std::error::Error for MemError {}

/// Synchronous callback used by `RamPager` to load a missing 64 KiB RAM chunk on demand.
pub trait RamChunkFetcher: Send + Sync {
    /// Populate `dst` (length == chunk byte length, up to `RAM_CHUNK_SIZE`) with raw guest RAM bytes.
    fn fetch_raw_chunk(&self, chunk_idx: u32, dst: &mut [u8]) -> Result<(), MemError>;
}

/// SMP-safe demand pager for 64 KiB guest RAM chunks.
pub struct RamPager {
    chunk_states: Box<[AtomicU8]>,
    unloaded_count: AtomicU32,
    fault_count: AtomicU64,
    reused_count: AtomicU32,
    fetcher: Arc<dyn RamChunkFetcher>,
}

impl RamPager {
    pub fn new(
        initial_states: Vec<u8>,
        reused_count: u32,
        fetcher: Arc<dyn RamChunkFetcher>,
    ) -> Self {
        let mut unloaded: u32 = 0;
        let states: Vec<AtomicU8> = initial_states
            .into_iter()
            .map(|s| {
                if s != CHUNK_STATE_PRESENT {
                    unloaded = unloaded.saturating_add(1);
                }
                AtomicU8::new(s)
            })
            .collect();
        Self {
            chunk_states: states.into_boxed_slice(),
            unloaded_count: AtomicU32::new(unloaded),
            fault_count: AtomicU64::new(0),
            reused_count: AtomicU32::new(reused_count),
            fetcher,
        }
    }

    #[inline(always)]
    pub fn total_chunks(&self) -> usize {
        self.chunk_states.len()
    }

    #[inline(always)]
    pub fn unloaded_chunks(&self) -> u32 {
        self.unloaded_count.load(Ordering::Acquire)
    }

    #[inline(always)]
    pub fn fault_count(&self) -> u64 {
        self.fault_count.load(Ordering::Relaxed)
    }

    #[inline(always)]
    pub fn reused_chunks(&self) -> u32 {
        self.reused_count.load(Ordering::Relaxed)
    }

    #[inline(always)]
    pub fn is_chunk_present(&self, chunk_idx: usize) -> bool {
        self.chunk_states
            .get(chunk_idx)
            .map(|s| s.load(Ordering::Acquire) == CHUNK_STATE_PRESENT)
            .unwrap_or(true)
    }

    #[cold]
    fn fault_chunk(&self, raw_ptr: *mut u8, ram_len: usize, chunk_idx: usize) {
        let Some(state) = self.chunk_states.get(chunk_idx) else {
            return;
        };
        loop {
            match state.load(Ordering::Acquire) {
                CHUNK_STATE_PRESENT => return,
                CHUNK_STATE_MISSING => {
                    if state
                        .compare_exchange(
                            CHUNK_STATE_MISSING,
                            CHUNK_STATE_LOADING,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        let byte_off = chunk_idx << RAM_CHUNK_SHIFT;
                        let chunk_len = ram_len.saturating_sub(byte_off).min(RAM_CHUNK_SIZE);
                        if chunk_len > 0 {
                            // SAFETY: Exclusively owned by this thread while state == LOADING;
                            // `byte_off + chunk_len <= ram_len`.
                            let dst =
                                unsafe { slice::from_raw_parts_mut(raw_ptr.add(byte_off), chunk_len) };
                            if self.fetcher.fetch_raw_chunk(chunk_idx as u32, dst).is_err() {
                                // Leave zeroed on fatal I/O failure so waiters never deadlock.
                                dst.fill(0);
                            }
                        }
                        self.fault_count.fetch_add(1, Ordering::Relaxed);
                        state.store(CHUNK_STATE_PRESENT, Ordering::Release);
                        self.unloaded_count.fetch_sub(1, Ordering::Release);
                        return;
                    }
                }
                _ => {
                    std::hint::spin_loop();
                }
            }
        }
    }

    #[inline(always)]
    pub(crate) fn ensure_range(&self, raw_ptr: *mut u8, ram_len: usize, off: usize, len: usize) {
        if len == 0 || self.unloaded_count.load(Ordering::Acquire) == 0 {
            return;
        }
        let first = off >> RAM_CHUNK_SHIFT;
        let last = off.saturating_add(len - 1) >> RAM_CHUNK_SHIFT;
        for c in first..=last {
            if let Some(st) = self.chunk_states.get(c) {
                if st.load(Ordering::Acquire) != CHUNK_STATE_PRESENT {
                    self.fault_chunk(raw_ptr, ram_len, c);
                }
            }
        }
    }

    /// Inject pre-fetched raw bytes for a cold chunk without racing with concurrent vCPU faults.
    /// Returns `true` if this call populated the chunk, `false` if already present/loading.
    pub(crate) fn inject_chunk_raw(
        &self,
        raw_ptr: *mut u8,
        ram_len: usize,
        chunk_idx: usize,
        raw: &[u8],
    ) -> bool {
        let Some(state) = self.chunk_states.get(chunk_idx) else {
            return false;
        };
        if state
            .compare_exchange(
                CHUNK_STATE_MISSING,
                CHUNK_STATE_LOADING,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            return false;
        }
        let byte_off = chunk_idx << RAM_CHUNK_SHIFT;
        let chunk_len = ram_len.saturating_sub(byte_off).min(RAM_CHUNK_SIZE);
        let copy_len = chunk_len.min(raw.len());
        if copy_len > 0 {
            // SAFETY: Exclusively owned while state == LOADING; bounds checked above.
            unsafe {
                ptr::copy_nonoverlapping(raw.as_ptr(), raw_ptr.add(byte_off), copy_len);
                if copy_len < chunk_len {
                    ptr::write_bytes(raw_ptr.add(byte_off + copy_len), 0, chunk_len - copy_len);
                }
            }
        }
        state.store(CHUNK_STATE_PRESENT, Ordering::Release);
        self.unloaded_count.fetch_sub(1, Ordering::Release);
        true
    }

    pub(crate) fn materialize_all(&self, raw_ptr: *mut u8, ram_len: usize) {
        if self.unloaded_count.load(Ordering::Acquire) == 0 {
            return;
        }
        for c in 0..self.chunk_states.len() {
            if self.chunk_states[c].load(Ordering::Acquire) != CHUNK_STATE_PRESENT {
                self.fault_chunk(raw_ptr, ram_len, c);
            }
        }
    }
}

/// Optional per-64 KiB access recorder used to trace exact hot working sets when packing snapshots.
pub struct RamAccessTracker {
    touched: Box<[AtomicU8]>,
}

impl RamAccessTracker {
    pub fn new(ram_len: usize) -> Self {
        let num_chunks = ram_len.div_ceil(RAM_CHUNK_SIZE);
        let touched: Vec<AtomicU8> = (0..num_chunks).map(|_| AtomicU8::new(0)).collect();
        Self {
            touched: touched.into_boxed_slice(),
        }
    }

    #[inline(always)]
    pub fn record_range(&self, off: usize, len: usize) {
        if len == 0 {
            return;
        }
        let first = off >> RAM_CHUNK_SHIFT;
        let last = off.saturating_add(len - 1) >> RAM_CHUNK_SHIFT;
        for c in first..=last {
            if let Some(slot) = self.touched.get(c) {
                if slot.load(Ordering::Relaxed) == 0 {
                    slot.store(1, Ordering::Relaxed);
                }
            }
        }
    }

    pub fn touched_chunks(&self) -> Vec<u32> {
        let mut out = Vec::new();
        for (idx, slot) in self.touched.iter().enumerate() {
            if slot.load(Ordering::Relaxed) != 0 {
                out.push(idx as u32);
            }
        }
        out
    }
}

/// Page-aligned shared guest RAM backing buffer safe for concurrent multi-vCPU access.
struct RamBacking {
    ptr: NonNull<u8>,
    len: usize,
    layout: Layout,
    dirty_chunks: Box<[AtomicU8]>,
    known_hashes: RwLock<Option<Vec<[u8; 16]>>>,
    dma_write_gen: AtomicU64,
    dma_dirty_4k_bitmap: Box<[AtomicU64]>,
    dma_dirty_4k_list: Mutex<Vec<usize>>,
    dma_dirty_log: Mutex<VecDeque<(u64, usize)>>,
}

// SAFETY: Concurrent guest accesses synchronize through ARM64 atomics / memory barriers,
// and Rust code accesses shared RAM through raw pointers or atomic intrinsics without
// constructing aliasing `&mut [u8]` references across threads.
unsafe impl Send for RamBacking {}
unsafe impl Sync for RamBacking {}

impl RamBacking {
    fn alloc_zeroed(size: usize) -> Result<Self, MemError> {
        let layout = Layout::from_size_align(size, RAM_ALLOC_ALIGN).map_err(|_| {
            MemError::OutOfBounds {
                gpa: RAM_BASE,
                len: size,
            }
        })?;
        // SAFETY: `size > 0` and `RAM_ALLOC_ALIGN` is a non-zero power of two.
        let raw = unsafe { alloc_zeroed(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            return Err(MemError::OutOfMemory { len: size });
        };
        let num_chunks = size.div_ceil(RAM_CHUNK_SIZE);
        let dirty_chunks: Vec<AtomicU8> = (0..num_chunks).map(|_| AtomicU8::new(0)).collect();
        let num_4k_words = size.div_ceil(4096).div_ceil(64);
        let dma_dirty_4k_bitmap: Vec<AtomicU64> =
            (0..num_4k_words).map(|_| AtomicU64::new(0)).collect();
        Ok(Self {
            ptr,
            len: size,
            layout,
            dirty_chunks: dirty_chunks.into_boxed_slice(),
            known_hashes: RwLock::new(Some(vec![[0u8; 16]; num_chunks])),
            dma_write_gen: AtomicU64::new(0),
            dma_dirty_4k_bitmap: dma_dirty_4k_bitmap.into_boxed_slice(),
            dma_dirty_4k_list: Mutex::new(Vec::new()),
            dma_dirty_log: Mutex::new(VecDeque::with_capacity(256)),
        })
    }
}

impl Drop for RamBacking {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated with `self.layout` in `RamBacking::alloc_zeroed`.
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

/// Platform-agnostic flat guest RAM backed by a page-aligned shared buffer, with optional
/// 64 KiB demand-paging and content-hash reuse metadata.
pub struct GuestRam {
    base: u64,
    backing: Arc<RamBacking>,
    pager: Option<Arc<RamPager>>,
    tracker: Option<Arc<RamAccessTracker>>,
}

impl GuestRam {
    pub fn allocate(base: u64, size: usize) -> Result<Self, MemError> {
        if (base & 0xfff) != 0 {
            return Err(MemError::Misaligned {
                gpa: base,
                align: 4096,
            });
        }
        if size == 0
            || (size & 0xfff) != 0
            || size > PLATFORM_MAX_RAM_SIZE
            || size > isize::MAX as usize
            || base.checked_add(size as u64).is_none()
        {
            return Err(MemError::OutOfBounds { gpa: base, len: size });
        }
        let backing = RamBacking::alloc_zeroed(size)?;
        Ok(Self {
            base,
            backing: Arc::new(backing),
            pager: None,
            tracker: None,
        })
    }

    pub fn from_vec(base: u64, data: Vec<u8>) -> Self {
        let aligned = data.len().max(4096).next_multiple_of(4096);
        let backing = RamBacking::alloc_zeroed(aligned).expect("valid GuestRam::from_vec size");
        if !data.is_empty() {
            // SAFETY: `data.len() <= aligned == backing.len`, non-overlapping allocations.
            unsafe {
                ptr::copy_nonoverlapping(data.as_ptr(), backing.ptr.as_ptr(), data.len());
            }
            if let Ok(mut guard) = backing.known_hashes.write() {
                *guard = None;
            }
        }
        Self {
            base,
            backing: Arc::new(backing),
            pager: None,
            tracker: None,
        }
    }

    /// Create a zero-copy shared handle pointing to the same guest RAM allocation (for SMP vCPUs).
    #[inline]
    pub fn clone_shared(&self) -> Self {
        Self {
            base: self.base,
            backing: Arc::clone(&self.backing),
            pager: self.pager.as_ref().map(Arc::clone),
            tracker: self.tracker.as_ref().map(Arc::clone),
        }
    }

    /// Return `true` iff this `GuestRam` handle is the sole owner of its backing allocation,
    /// establishing an `Acquire` synchronization edge with any prior `Arc::drop`.
    #[inline]
    pub fn is_unique(&self) -> bool {
        if Arc::strong_count(&self.backing) == 1 {
            std::sync::atomic::fence(Ordering::Acquire);
            true
        } else {
            false
        }
    }

    /// Rebind this exclusively-owned `GuestRam` to a new page-aligned guest base address
    /// without reallocating the backing buffer.
    pub fn rebind_base(&mut self, base: u64) -> Result<(), MemError> {
        if (base & 0xfff) != 0 {
            return Err(MemError::Misaligned {
                gpa: base,
                align: 4096,
            });
        }
        if base.checked_add(self.backing.len as u64).is_none() {
            return Err(MemError::OutOfBounds {
                gpa: base,
                len: self.backing.len,
            });
        }
        self.base = base;
        Ok(())
    }

    /// Attach or replace the demand pager on an exclusively owned `GuestRam`.
    pub fn set_pager(&mut self, pager: Option<Arc<RamPager>>) {
        self.pager = pager;
    }

    #[inline(always)]
    pub fn pager(&self) -> Option<&Arc<RamPager>> {
        self.pager.as_ref()
    }

    /// Attach an access tracker to record touched 64 KiB chunks.
    pub fn set_access_tracker(&mut self, tracker: Option<Arc<RamAccessTracker>>) {
        self.tracker = tracker;
    }

    /// Snapshot current chunk content hashes + clean/present state for in-place reuse before
    /// installing a new snapshot into this `GuestRam`.
    pub fn reusable_chunk_hashes(&self) -> Option<Vec<Option<[u8; 16]>>> {
        let guard = self.backing.known_hashes.read().ok()?;
        let hashes = guard.as_ref()?;
        let n = self.backing.dirty_chunks.len();
        if hashes.len() != n {
            return None;
        }
        let mut out = Vec::with_capacity(n);
        for (idx, hash) in hashes.iter().enumerate() {
            let clean = self.backing.dirty_chunks[idx].load(Ordering::Acquire) == 0;
            let present = self
                .pager
                .as_ref()
                .map(|p| p.is_chunk_present(idx))
                .unwrap_or(true);
            if clean && present {
                out.push(Some(*hash));
            } else {
                out.push(None);
            }
        }
        Some(out)
    }

    /// Update the known per-chunk hashes after loading a snapshot and clear all dirty flags.
    pub fn set_known_chunk_hashes(&mut self, hashes: Option<Vec<[u8; 16]>>) {
        if let Ok(mut guard) = self.backing.known_hashes.write() {
            *guard = hashes;
        }
        for slot in self.backing.dirty_chunks.iter() {
            slot.store(0, Ordering::Release);
        }
    }

    /// Mark every 64 KiB chunk dirty and clear known hashes (e.g. after full v1/v2 restore).
    pub fn invalidate_known_hashes(&mut self) {
        if let Ok(mut guard) = self.backing.known_hashes.write() {
            *guard = None;
        }
        for slot in self.backing.dirty_chunks.iter() {
            slot.store(1, Ordering::Release);
        }
    }

    /// Ensure demand-paged chunks covering `[off, off + len)` are present in memory.
    #[inline(always)]
    pub fn ensure_range_present(&self, off: usize, len: usize) {
        if let Some(tracker) = &self.tracker {
            tracker.record_range(off, len);
        }
        if let Some(pager) = &self.pager {
            pager.ensure_range(self.backing.ptr.as_ptr(), self.backing.len, off, len);
        }
    }

    /// Mark chunks covering `[off, off + len)` dirty so they are never assumed unchanged on reuse.
    #[inline(always)]
    pub fn mark_range_dirty(&self, off: usize, len: usize) {
        if len == 0 {
            return;
        }
        let first = off >> RAM_CHUNK_SHIFT;
        let last = off.saturating_add(len - 1) >> RAM_CHUNK_SHIFT;
        for c in first..=last {
            if let Some(slot) = self.backing.dirty_chunks.get(c) {
                if slot.load(Ordering::Relaxed) == 0 {
                    slot.store(1, Ordering::Relaxed);
                }
            }
        }
    }

    /// Inject a prefetched 64 KiB raw chunk into demand-paged RAM safely without racing vCPU faults.
    pub fn inject_chunk_raw(&self, chunk_idx: usize, raw: &[u8]) -> bool {
        let Some(pager) = &self.pager else {
            return false;
        };
        pager.inject_chunk_raw(self.backing.ptr.as_ptr(), self.backing.len, chunk_idx, raw)
    }

    /// Force all demand-paged chunks into memory (required before full snapshot serialization).
    pub fn materialize_all(&self) {
        if let Some(pager) = &self.pager {
            pager.materialize_all(self.backing.ptr.as_ptr(), self.backing.len);
        }
    }

    /// Page-aligned raw base pointer to guest RAM.
    #[inline(always)]
    pub fn dma_write_gen(&self) -> u64 {
        self.backing.dma_write_gen.load(Ordering::Acquire)
    }

    #[inline]
    pub fn mark_dma_dirty_4k(&self, off: usize, len: usize) {
        const DMA_DIRTY_LOG_CAP: usize = 4096;
        if len == 0 {
            return;
        }
        let first_p4k = off >> 12;
        let last_p4k = off.saturating_add(len - 1) >> 12;
        let mut newly_dirty: Vec<usize> = Vec::new();
        for p4k in first_p4k..=last_p4k {
            let word = p4k >> 6;
            if word < self.backing.dma_dirty_4k_bitmap.len() {
                let bit = 1u64 << (p4k & 63);
                if (self.backing.dma_dirty_4k_bitmap[word].fetch_or(bit, Ordering::AcqRel) & bit)
                    == 0
                {
                    newly_dirty.push(p4k);
                }
            }
        }
        if !newly_dirty.is_empty() {
            let mut list = self
                .backing
                .dma_dirty_4k_list
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            list.extend(newly_dirty);
        }
        // Record monotonically ordered `(gen, p4k)` entries for concurrent SMP `verify_ic_all` readers
        // BEFORE releasing `dma_write_gen` so no reader can observe `new_gen` without seeing its pages.
        let mut log = self
            .backing
            .dma_dirty_log
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let new_gen = self.backing.dma_write_gen.load(Ordering::Relaxed).wrapping_add(1);
        for p4k in first_p4k..=last_p4k {
            if log.len() >= DMA_DIRTY_LOG_CAP {
                log.pop_front();
            }
            log.push_back((new_gen, p4k));
        }
        self.backing.dma_write_gen.store(new_gen, Ordering::Release);
    }

    /// Commit a DMA write to `[gpa, gpa + len)` after the bytes have been written into guest RAM,
    /// ensuring `dma_write_gen` advances with Release ordering after the payload is visible.
    #[inline]
    pub fn commit_dma_write(&self, gpa: u64, len: usize) {
        if let Ok(off) = self.offset_of(gpa, len) {
            self.mark_dma_dirty_4k(off, len);
        }
    }

    /// Non-destructively collect 4 KiB page indices dirtied by DMA after `since_gen`.
    /// Returns `Some(latest_gen)` if all pages since `since_gen` are present in the ring,
    /// or `None` if `since_gen == 0` or the ring overflowed.
    #[inline]
    pub fn collect_dma_dirty_4k_since(&self, since_gen: u64, out: &mut Vec<usize>) -> Option<u64> {
        let cur = self.backing.dma_write_gen.load(Ordering::Acquire);
        if cur == since_gen {
            return Some(cur);
        }
        if since_gen == 0 || cur < since_gen {
            return None;
        }
        let log = self
            .backing
            .dma_dirty_log
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let latest = self.backing.dma_write_gen.load(Ordering::Acquire);
        let first_gen = log.front().map(|&(g, _)| g)?;
        if first_gen > since_gen.saturating_add(1) {
            return None;
        }
        for &(g, p4k) in log.iter() {
            if g > since_gen {
                out.push(p4k);
            }
        }
        Some(latest)
    }

    #[inline]
    pub fn drain_dma_dirty_4k(&self, out: &mut Vec<usize>) {
        let mut list = self
            .backing
            .dma_dirty_4k_list
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if list.is_empty() {
            return;
        }
        out.extend(list.drain(..));
        for &p4k in out.iter() {
            let word = p4k >> 6;
            if word < self.backing.dma_dirty_4k_bitmap.len() {
                let bit = 1u64 << (p4k & 63);
                self.backing.dma_dirty_4k_bitmap[word].fetch_and(!bit, Ordering::Release);
            }
        }
    }

    #[inline(always)]
    pub fn raw_ptr(&self) -> *mut u8 {
        self.backing.ptr.as_ptr()
    }

    #[inline(always)]
    pub fn base(&self) -> u64 {
        self.base
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.backing.len
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.backing.len == 0
    }

    #[inline(always)]
    pub fn end(&self) -> u64 {
        self.base + self.backing.len as u64
    }

    /// View guest RAM as a byte slice (use only when single-threaded or at an SMP pause barrier).
    #[inline(always)]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `backing.ptr` is valid for `backing.len` initialized bytes.
        unsafe { slice::from_raw_parts(self.backing.ptr.as_ptr(), self.backing.len) }
    }

    /// View guest RAM as a mutable byte slice (use only when single-threaded or at an SMP pause barrier).
    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: Caller guarantees exclusive access (single-vCPU or paused SMP barrier).
        unsafe { slice::from_raw_parts_mut(self.backing.ptr.as_ptr(), self.backing.len) }
    }

    #[inline]
    fn offset_of(&self, gpa: u64, len: usize) -> Result<usize, MemError> {
        let off_u64 = gpa
            .checked_sub(self.base)
            .ok_or(MemError::OutOfBounds { gpa, len })?;
        let off = usize::try_from(off_u64).map_err(|_| MemError::OutOfBounds { gpa, len })?;
        let end = off
            .checked_add(len)
            .ok_or(MemError::OutOfBounds { gpa, len })?;
        if end > self.backing.len {
            return Err(MemError::OutOfBounds { gpa, len });
        }
        Ok(off)
    }

    #[inline]
    pub fn validate_range(&self, gpa: u64, len: usize) -> Result<(), MemError> {
        self.offset_of(gpa, len).map(|_| ())
    }

    #[inline]
    pub fn slice(&self, gpa: u64, len: usize) -> Result<&[u8], MemError> {
        let off = self.offset_of(gpa, len)?;
        self.ensure_range_present(off, len);
        Ok(&self.as_slice()[off..off + len])
    }

    #[inline]
    pub fn slice_mut(&mut self, gpa: u64, len: usize) -> Result<&mut [u8], MemError> {
        let off = self.offset_of(gpa, len)?;
        self.ensure_range_present(off, len);
        self.mark_range_dirty(off, len);
        self.mark_dma_dirty_4k(off, len);
        Ok(&mut self.as_mut_slice()[off..off + len])
    }

    pub fn write_slice(&mut self, gpa: u64, src: &[u8]) -> Result<(), MemError> {
        let off = self.offset_of(gpa, src.len())?;
        if !src.is_empty() {
            self.ensure_range_present(off, src.len());
            self.mark_range_dirty(off, src.len());
            // SAFETY: `off + src.len() <= self.backing.len`, `src` does not overlap guest RAM.
            unsafe {
                ptr::copy_nonoverlapping(src.as_ptr(), self.backing.ptr.as_ptr().add(off), src.len());
            }
            self.mark_dma_dirty_4k(off, src.len());
        }
        Ok(())
    }

    pub fn read_slice(&self, gpa: u64, dst: &mut [u8]) -> Result<(), MemError> {
        let off = self.offset_of(gpa, dst.len())?;
        if !dst.is_empty() {
            self.ensure_range_present(off, dst.len());
            // SAFETY: `off + dst.len() <= self.backing.len`, `dst` does not overlap guest RAM.
            unsafe {
                ptr::copy_nonoverlapping(self.backing.ptr.as_ptr().add(off), dst.as_mut_ptr(), dst.len());
            }
        }
        Ok(())
    }

    pub fn zero_range(&mut self, gpa: u64, len: usize) -> Result<(), MemError> {
        let off = self.offset_of(gpa, len)?;
        if len > 0 {
            self.ensure_range_present(off, len);
            self.mark_range_dirty(off, len);
            // SAFETY: `off + len <= self.backing.len`.
            unsafe {
                ptr::write_bytes(self.backing.ptr.as_ptr().add(off), 0, len);
            }
            self.mark_dma_dirty_4k(off, len);
        }
        Ok(())
    }

    #[inline]
    pub fn read_u8(&self, gpa: u64) -> Result<u8, MemError> {
        let off = self.offset_of(gpa, 1)?;
        self.ensure_range_present(off, 1);
        // SAFETY: `off < self.backing.len`.
        Ok(unsafe { ptr::read(self.backing.ptr.as_ptr().add(off)) })
    }

    #[inline]
    pub fn write_u8(&mut self, gpa: u64, val: u8) -> Result<(), MemError> {
        let off = self.offset_of(gpa, 1)?;
        self.ensure_range_present(off, 1);
        self.mark_range_dirty(off, 1);
        // SAFETY: `off < self.backing.len`.
        unsafe { ptr::write(self.backing.ptr.as_ptr().add(off), val) };
        Ok(())
    }

    #[inline]
    pub fn load_u16_le(&self, gpa: u64) -> Result<u16, MemError> {
        if (gpa & 1) != 0 {
            return Err(MemError::Misaligned { gpa, align: 2 });
        }
        let off = self.offset_of(gpa, 2)?;
        self.ensure_range_present(off, 2);
        // SAFETY: `off + 2 <= self.backing.len`.
        let bytes = unsafe { ptr::read_unaligned(self.backing.ptr.as_ptr().add(off) as *const [u8; 2]) };
        Ok(u16::from_le_bytes(bytes))
    }

    #[inline]
    pub fn store_u16_le(&mut self, gpa: u64, val: u16) -> Result<(), MemError> {
        if (gpa & 1) != 0 {
            return Err(MemError::Misaligned { gpa, align: 2 });
        }
        let off = self.offset_of(gpa, 2)?;
        self.ensure_range_present(off, 2);
        self.mark_range_dirty(off, 2);
        // SAFETY: `off + 2 <= self.backing.len`.
        unsafe {
            ptr::write_unaligned(
                self.backing.ptr.as_ptr().add(off) as *mut [u8; 2],
                val.to_le_bytes(),
            );
        }
        Ok(())
    }

    #[inline]
    pub fn load_u32_le(&self, gpa: u64) -> Result<u32, MemError> {
        if (gpa & 3) != 0 {
            return Err(MemError::Misaligned { gpa, align: 4 });
        }
        let off = self.offset_of(gpa, 4)?;
        self.ensure_range_present(off, 4);
        // SAFETY: `off + 4 <= self.backing.len`.
        let bytes = unsafe { ptr::read_unaligned(self.backing.ptr.as_ptr().add(off) as *const [u8; 4]) };
        Ok(u32::from_le_bytes(bytes))
    }

    #[inline]
    pub fn store_u32_le(&mut self, gpa: u64, val: u32) -> Result<(), MemError> {
        if (gpa & 3) != 0 {
            return Err(MemError::Misaligned { gpa, align: 4 });
        }
        let off = self.offset_of(gpa, 4)?;
        self.ensure_range_present(off, 4);
        self.mark_range_dirty(off, 4);
        // SAFETY: `off + 4 <= self.backing.len`.
        unsafe {
            ptr::write_unaligned(
                self.backing.ptr.as_ptr().add(off) as *mut [u8; 4],
                val.to_le_bytes(),
            );
        }
        Ok(())
    }
}
