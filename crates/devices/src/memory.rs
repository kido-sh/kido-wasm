use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::fmt;
use std::ptr::{self, NonNull};
use std::slice;
use std::sync::Arc;

pub const RAM_BASE: u64 = 0x4000_0000;
pub const MIN_RAM_SIZE: usize = 64 * 1024 * 1024;
pub const MAX_RAM_SIZE: usize = 2 * 1024 * 1024 * 1024;
#[cfg(target_arch = "wasm32")]
pub const PLATFORM_MAX_RAM_SIZE: usize = 1024 * 1024 * 1024;
#[cfg(not(target_arch = "wasm32"))]
pub const PLATFORM_MAX_RAM_SIZE: usize = MAX_RAM_SIZE;

const RAM_ALLOC_ALIGN: usize = 4096;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemError {
    OutOfBounds { gpa: u64, len: usize },
    Misaligned { gpa: u64, align: usize },
    OutOfMemory { len: usize },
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
        }
    }
}

impl std::error::Error for MemError {}

/// Page-aligned shared guest RAM backing buffer safe for concurrent multi-vCPU access.
struct RamBacking {
    ptr: NonNull<u8>,
    len: usize,
    layout: Layout,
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
        Ok(Self {
            ptr,
            len: size,
            layout,
        })
    }
}

impl Drop for RamBacking {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated with `self.layout` in `RamBacking::alloc_zeroed`.
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

/// Platform-agnostic flat guest RAM backed by a page-aligned shared buffer.
pub struct GuestRam {
    base: u64,
    backing: Arc<RamBacking>,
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
        }
        Self {
            base,
            backing: Arc::new(backing),
        }
    }

    /// Create a zero-copy shared handle pointing to the same guest RAM allocation (for SMP vCPUs).
    #[inline]
    pub fn clone_shared(&self) -> Self {
        Self {
            base: self.base,
            backing: Arc::clone(&self.backing),
        }
    }

    /// Return `true` iff this `GuestRam` handle is the sole owner of its backing allocation,
    /// establishing an `Acquire` synchronization edge with any prior `Arc::drop`.
    #[inline]
    pub fn is_unique(&self) -> bool {
        if Arc::strong_count(&self.backing) == 1 {
            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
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

    /// Page-aligned raw base pointer to guest RAM.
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
        Ok(&self.as_slice()[off..off + len])
    }

    #[inline]
    pub fn slice_mut(&mut self, gpa: u64, len: usize) -> Result<&mut [u8], MemError> {
        let off = self.offset_of(gpa, len)?;
        Ok(&mut self.as_mut_slice()[off..off + len])
    }

    pub fn write_slice(&mut self, gpa: u64, src: &[u8]) -> Result<(), MemError> {
        let off = self.offset_of(gpa, src.len())?;
        if !src.is_empty() {
            // SAFETY: `off + src.len() <= self.backing.len`, `src` does not overlap guest RAM.
            unsafe {
                ptr::copy_nonoverlapping(src.as_ptr(), self.backing.ptr.as_ptr().add(off), src.len());
            }
        }
        Ok(())
    }

    pub fn read_slice(&self, gpa: u64, dst: &mut [u8]) -> Result<(), MemError> {
        let off = self.offset_of(gpa, dst.len())?;
        if !dst.is_empty() {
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
            // SAFETY: `off + len <= self.backing.len`.
            unsafe {
                ptr::write_bytes(self.backing.ptr.as_ptr().add(off), 0, len);
            }
        }
        Ok(())
    }

    #[inline]
    pub fn read_u8(&self, gpa: u64) -> Result<u8, MemError> {
        let off = self.offset_of(gpa, 1)?;
        // SAFETY: `off < self.backing.len`.
        Ok(unsafe { ptr::read(self.backing.ptr.as_ptr().add(off)) })
    }

    #[inline]
    pub fn write_u8(&mut self, gpa: u64, val: u8) -> Result<(), MemError> {
        let off = self.offset_of(gpa, 1)?;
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
