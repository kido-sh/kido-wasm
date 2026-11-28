const RTCDR: u64 = 0x000;
const RTCMR: u64 = 0x004;
const RTCLR: u64 = 0x008;
const RTCCR: u64 = 0x00c;
const RTCIMSC: u64 = 0x010;
const RTCRIS: u64 = 0x014;
const RTCMIS: u64 = 0x018;
const RTCICR: u64 = 0x01c;

const PRIMECELL_ID: [u8; 8] = [0x31, 0x10, 0x04, 0x00, 0x0d, 0xf0, 0x05, 0xb1];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pl031Snapshot {
    pub base_epoch_secs: i64,
    pub offset_secs: i64,
    pub mr: u32,
    pub lr: u32,
    pub cr: u32,
    pub imsc: u32,
    pub ris: u32,
}

/// Platform-agnostic ARM PL031 RTC driven by an injected UNIX epoch base + virtual elapsed seconds.
pub struct Pl031 {
    base_epoch_secs: i64,
    offset_secs: i64,
    mr: u32,
    lr: u32,
    cr: u32,
    imsc: u32,
    ris: u32,
}

impl Pl031 {
    pub fn new(base_epoch_secs: i64) -> Self {
        Self {
            base_epoch_secs,
            offset_secs: 0,
            mr: 0,
            lr: 0,
            cr: 1,
            imsc: 0,
            ris: 0,
        }
    }

    pub fn set_base_epoch(&mut self, epoch_secs: i64) {
        self.base_epoch_secs = epoch_secs;
    }

    pub fn read(&self, offset: u64, elapsed_secs: u64) -> u64 {
        if (0xfe0..=0xffc).contains(&offset) && (offset & 3) == 0 {
            let idx = ((offset - 0xfe0) >> 2) as usize;
            return PRIMECELL_ID[idx] as u64;
        }
        let val = match offset {
            RTCDR => self
                .base_epoch_secs
                .wrapping_add(elapsed_secs as i64)
                .wrapping_add(self.offset_secs) as u32,
            RTCMR => self.mr,
            RTCLR => self.lr,
            RTCCR => self.cr,
            RTCIMSC => self.imsc,
            RTCRIS => self.ris,
            RTCMIS => self.ris & self.imsc,
            _ => 0,
        };
        val as u64
    }

    pub fn write(&mut self, offset: u64, val: u64, elapsed_secs: u64) {
        let v = val as u32;
        match offset {
            RTCMR => self.mr = v,
            RTCLR => {
                self.lr = v;
                let cur = self.base_epoch_secs.wrapping_add(elapsed_secs as i64);
                self.offset_secs = (v as i64).wrapping_sub(cur);
            }
            RTCCR => self.cr = v & 1,
            RTCIMSC => self.imsc = v & 1,
            RTCICR => self.ris &= !(v & 1),
            _ => {}
        }
    }

    pub fn snapshot(&self) -> Pl031Snapshot {
        Pl031Snapshot {
            base_epoch_secs: self.base_epoch_secs,
            offset_secs: self.offset_secs,
            mr: self.mr,
            lr: self.lr,
            cr: self.cr,
            imsc: self.imsc,
            ris: self.ris,
        }
    }

    pub fn restore(&mut self, snap: Pl031Snapshot) {
        self.base_epoch_secs = snap.base_epoch_secs;
        self.offset_secs = snap.offset_secs;
        self.mr = snap.mr;
        self.lr = snap.lr;
        self.cr = snap.cr & 1;
        self.imsc = snap.imsc & 1;
        self.ris = snap.ris & 1;
    }
}
