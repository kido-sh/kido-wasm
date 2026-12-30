use std::collections::HashMap;
use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::Path;

use kido_devices::virtio::blk::{BlockBackend, BlockError, COW_BLOCK_SIZE};

const BLOCK_SIZE: u64 = COW_BLOCK_SIZE as u64;

/// Non-destructive Copy-on-Write block backend backed by a read-only file
/// plus an in-memory 4 KiB dirty-block overlay. Never mutates the base file.
pub struct CowFileDisk {
    base: File,
    len_bytes: u64,
    read_only: bool,
    dirty: HashMap<u64, [u8; BLOCK_SIZE as usize]>,
}

impl CowFileDisk {
    pub fn open_readonly(path: &Path) -> Result<Self, String> {
        Self::open_with_mode(path, false)
    }

    pub fn open_immutable(path: &Path) -> Result<Self, String> {
        Self::open_with_mode(path, true)
    }

    fn open_with_mode(path: &Path, read_only: bool) -> Result<Self, String> {
        let base = File::open(path)
            .map_err(|e| format!("open disk '{}': {e}", path.display()))?;
        let meta = base
            .metadata()
            .map_err(|e| format!("stat disk '{}': {e}", path.display()))?;
        let len_bytes = meta.len();
        if len_bytes < 512 {
            return Err(format!(
                "disk '{}' too small ({len_bytes} bytes)",
                path.display()
            ));
        }
        Ok(Self {
            base,
            len_bytes,
            read_only,
            dirty: HashMap::new(),
        })
    }

    fn read_base_exact(&self, mut offset: u64, dst: &mut [u8]) -> Result<(), BlockError> {
        let mut done = 0usize;
        while done < dst.len() {
            match self.base.read_at(&mut dst[done..], offset) {
                Ok(0) => return Err(BlockError::Io),
                Ok(n) => {
                    done += n;
                    offset += n as u64;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => return Err(BlockError::Io),
            }
        }
        Ok(())
    }
}

impl BlockBackend for CowFileDisk {
    fn len_bytes(&self) -> u64 {
        self.len_bytes
    }

    fn read_only(&self) -> bool {
        self.read_only
    }

    fn read_at(&mut self, mut offset: u64, mut dst: &mut [u8]) -> Result<(), BlockError> {
        if offset.checked_add(dst.len() as u64).is_none_or(|e| e > self.len_bytes) {
            return Err(BlockError::OutOfBounds);
        }
        while !dst.is_empty() {
            let blk = offset / BLOCK_SIZE;
            let in_blk = (offset % BLOCK_SIZE) as usize;
            let take = dst.len().min((BLOCK_SIZE as usize) - in_blk);
            if let Some(page) = self.dirty.get(&blk) {
                dst[..take].copy_from_slice(&page[in_blk..in_blk + take]);
            } else {
                self.read_base_exact(offset, &mut dst[..take])?;
            }
            offset += take as u64;
            dst = &mut dst[take..];
        }
        Ok(())
    }

    fn write_at(&mut self, mut offset: u64, mut src: &[u8]) -> Result<(), BlockError> {
        if self.read_only {
            return Err(BlockError::ReadOnly);
        }
        if offset.checked_add(src.len() as u64).is_none_or(|e| e > self.len_bytes) {
            return Err(BlockError::OutOfBounds);
        }
        while !src.is_empty() {
            let blk = offset / BLOCK_SIZE;
            let in_blk = (offset % BLOCK_SIZE) as usize;
            let take = src.len().min((BLOCK_SIZE as usize) - in_blk);
            if !self.dirty.contains_key(&blk) {
                let mut page = [0u8; BLOCK_SIZE as usize];
                let blk_off = blk * BLOCK_SIZE;
                let valid = (self.len_bytes - blk_off).min(BLOCK_SIZE) as usize;
                self.read_base_exact(blk_off, &mut page[..valid])?;
                self.dirty.insert(blk, page);
            }
            let page = self.dirty.get_mut(&blk).unwrap();
            page[in_blk..in_blk + take].copy_from_slice(&src[..take]);
            offset += take as u64;
            src = &src[take..];
        }
        Ok(())
    }

    fn snapshot_dirty_blocks(&self) -> Vec<(u64, [u8; COW_BLOCK_SIZE])> {
        let mut out: Vec<(u64, [u8; COW_BLOCK_SIZE])> =
            self.dirty.iter().map(|(&k, &v)| (k, v)).collect();
        out.sort_unstable_by_key(|&(k, _)| k);
        out
    }

    fn restore_dirty_blocks(
        &mut self,
        blocks: &[(u64, [u8; COW_BLOCK_SIZE])],
    ) -> Result<(), BlockError> {
        let max_blk = self.len_bytes.div_ceil(BLOCK_SIZE);
        for &(blk_idx, page) in blocks {
            if blk_idx >= max_blk {
                return Err(BlockError::OutOfBounds);
            }
            self.dirty.insert(blk_idx, page);
        }
        Ok(())
    }
}
