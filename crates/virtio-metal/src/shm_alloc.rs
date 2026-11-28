//! Coalescing free-list allocator for the VirtIO-Metal SHM BAR4 aperture.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FreeSpan {
    offset: u64,
    len: u64,
}

#[derive(Debug, Clone)]
pub struct ShmAllocator {
    total_size: u64,
    used_bytes: u64,
    free_list: Vec<FreeSpan>,
}

impl ShmAllocator {
    pub fn new(total_size: u64) -> Self {
        let free_list = if total_size > 0 {
            vec![FreeSpan {
                offset: 0,
                len: total_size,
            }]
        } else {
            Vec::new()
        };
        Self {
            total_size,
            used_bytes: 0,
            free_list,
        }
    }

    pub fn reset(&mut self) {
        self.used_bytes = 0;
        self.free_list.clear();
        if self.total_size > 0 {
            self.free_list.push(FreeSpan {
                offset: 0,
                len: self.total_size,
            });
        }
    }

    pub fn total_size(&self) -> u64 {
        self.total_size
    }

    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    /// Allocate `len` bytes from the aperture using first-fit, returning the offset.
    pub fn alloc(&mut self, len: u64) -> Option<u64> {
        if len == 0 || len > self.total_size.saturating_sub(self.used_bytes) {
            return None;
        }
        for i in 0..self.free_list.len() {
            let span = self.free_list[i];
            if span.len >= len {
                let off = span.offset;
                if span.len == len {
                    self.free_list.remove(i);
                } else {
                    self.free_list[i].offset = off.checked_add(len)?;
                    self.free_list[i].len = span.len - len;
                }
                self.used_bytes = self.used_bytes.checked_add(len)?;
                return Some(off);
            }
        }
        None
    }

    /// Free `[offset, offset + len)` and coalesce adjacent spans.
    /// Rejects out-of-range, double-free, or overlapping spans safely without corrupting state.
    pub fn free(&mut self, offset: u64, len: u64) -> bool {
        if len == 0 {
            return false;
        }
        let Some(end) = offset.checked_add(len) else {
            return false;
        };
        if end > self.total_size {
            return false;
        }
        let pos = match self.free_list.binary_search_by_key(&offset, |s| s.offset) {
            Ok(_) => return false, // exact duplicate / double-free
            Err(p) => p,
        };
        if pos > 0 {
            let prev = self.free_list[pos - 1];
            let Some(prev_end) = prev.offset.checked_add(prev.len) else {
                return false;
            };
            if prev_end > offset {
                return false; // overlaps previous free span
            }
        }
        if pos < self.free_list.len() && end > self.free_list[pos].offset {
            return false; // overlaps next free span
        }

        self.used_bytes = self.used_bytes.saturating_sub(len);
        self.free_list.insert(pos, FreeSpan { offset, len });

        // Merge with next span if contiguous
        if pos + 1 < self.free_list.len() {
            if let Some(cur_end) = self.free_list[pos].offset.checked_add(self.free_list[pos].len) {
                if cur_end == self.free_list[pos + 1].offset {
                    if let Some(merged) = self.free_list[pos].len.checked_add(self.free_list[pos + 1].len) {
                        self.free_list[pos].len = merged;
                        self.free_list.remove(pos + 1);
                    }
                }
            }
        }
        // Merge with previous span if contiguous
        if pos > 0 {
            if let Some(prev_end) = self.free_list[pos - 1]
                .offset
                .checked_add(self.free_list[pos - 1].len)
            {
                if prev_end == self.free_list[pos].offset {
                    if let Some(merged) = self.free_list[pos - 1].len.checked_add(self.free_list[pos].len) {
                        self.free_list[pos - 1].len = merged;
                        self.free_list.remove(pos);
                    }
                }
            }
        }
        true
    }
}
