use std::fmt;

pub const RAM_BASE: u64 = 0x4000_0000;
pub const MIN_RAM_SIZE: usize = 64 * 1024 * 1024;
pub const MAX_RAM_SIZE: usize = 2 * 1024 * 1024 * 1024;
#[cfg(target_arch = "wasm32")]
pub const PLATFORM_MAX_RAM_SIZE: usize = 1024 * 1024 * 1024;
#[cfg(not(target_arch = "wasm32"))]
pub const PLATFORM_MAX_RAM_SIZE: usize = MAX_RAM_SIZE;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemError {
    OutOfBounds { gpa: u64, len: usize },
    Misaligned { gpa: u64, align: usize },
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
        }
    }
}

impl std::error::Error for MemError {}

/// Platform-agnostic flat guest RAM backed by a heap `Vec<u8>`.
pub struct GuestRam {
    base: u64,
    data: Vec<u8>,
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
        Ok(Self {
            base,
            data: vec![0u8; size],
        })
    }

    pub fn from_vec(base: u64, mut data: Vec<u8>) -> Self {
        let aligned = data.len().max(4096).next_multiple_of(4096);
        data.resize(aligned, 0);
        Self { base, data }
    }

    #[inline(always)]
    pub fn base(&self) -> u64 {
        self.base
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    #[inline(always)]
    pub fn end(&self) -> u64 {
        self.base + self.data.len() as u64
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[u8] {
        &self.data
    }

    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.data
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
        if end > self.data.len() {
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
        Ok(&self.data[off..off + len])
    }

    #[inline]
    pub fn slice_mut(&mut self, gpa: u64, len: usize) -> Result<&mut [u8], MemError> {
        let off = self.offset_of(gpa, len)?;
        Ok(&mut self.data[off..off + len])
    }

    pub fn write_slice(&mut self, gpa: u64, src: &[u8]) -> Result<(), MemError> {
        let off = self.offset_of(gpa, src.len())?;
        self.data[off..off + src.len()].copy_from_slice(src);
        Ok(())
    }

    pub fn read_slice(&self, gpa: u64, dst: &mut [u8]) -> Result<(), MemError> {
        let off = self.offset_of(gpa, dst.len())?;
        dst.copy_from_slice(&self.data[off..off + dst.len()]);
        Ok(())
    }

    pub fn zero_range(&mut self, gpa: u64, len: usize) -> Result<(), MemError> {
        let off = self.offset_of(gpa, len)?;
        self.data[off..off + len].fill(0);
        Ok(())
    }

    #[inline]
    pub fn read_u8(&self, gpa: u64) -> Result<u8, MemError> {
        let off = self.offset_of(gpa, 1)?;
        Ok(self.data[off])
    }

    #[inline]
    pub fn write_u8(&mut self, gpa: u64, val: u8) -> Result<(), MemError> {
        let off = self.offset_of(gpa, 1)?;
        self.data[off] = val;
        Ok(())
    }

    #[inline]
    pub fn load_u16_le(&self, gpa: u64) -> Result<u16, MemError> {
        if (gpa & 1) != 0 {
            return Err(MemError::Misaligned { gpa, align: 2 });
        }
        let off = self.offset_of(gpa, 2)?;
        Ok(u16::from_le_bytes([self.data[off], self.data[off + 1]]))
    }

    #[inline]
    pub fn store_u16_le(&mut self, gpa: u64, val: u16) -> Result<(), MemError> {
        if (gpa & 1) != 0 {
            return Err(MemError::Misaligned { gpa, align: 2 });
        }
        let off = self.offset_of(gpa, 2)?;
        self.data[off..off + 2].copy_from_slice(&val.to_le_bytes());
        Ok(())
    }

    #[inline]
    pub fn load_u32_le(&self, gpa: u64) -> Result<u32, MemError> {
        if (gpa & 3) != 0 {
            return Err(MemError::Misaligned { gpa, align: 4 });
        }
        let off = self.offset_of(gpa, 4)?;
        Ok(u32::from_le_bytes(self.data[off..off + 4].try_into().unwrap()))
    }

    #[inline]
    pub fn store_u32_le(&mut self, gpa: u64, val: u32) -> Result<(), MemError> {
        if (gpa & 3) != 0 {
            return Err(MemError::Misaligned { gpa, align: 4 });
        }
        let off = self.offset_of(gpa, 4)?;
        self.data[off..off + 4].copy_from_slice(&val.to_le_bytes());
        Ok(())
    }
}
