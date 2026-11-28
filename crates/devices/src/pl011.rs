use std::collections::VecDeque;

const UARTDR: u64 = 0x000;
const UARTRSR: u64 = 0x004;
const UARTFR: u64 = 0x018;
const UARTILPR: u64 = 0x020;
const UARTIBRD: u64 = 0x024;
const UARTFBRD: u64 = 0x028;
const UARTLCR_H: u64 = 0x02c;
const UARTCR: u64 = 0x030;
const UARTIFLS: u64 = 0x034;
const UARTIMSC: u64 = 0x038;
const UARTRIS: u64 = 0x03c;
const UARTMIS: u64 = 0x040;
const UARTICR: u64 = 0x044;
const UARTDMACR: u64 = 0x048;

const FR_RXFE: u32 = 1 << 4;
const FR_RXFF: u32 = 1 << 6;
const FR_TXFE: u32 = 1 << 7;

const INT_RX: u32 = 1 << 4;
const INT_TX: u32 = 1 << 5;
const INT_RT: u32 = 1 << 6;

const RX_FIFO_CAP: usize = 512;
const TX_BUF_SNAP_CAP: usize = 65536;
const PRIMECELL_ID: [u8; 8] = [0x11, 0x10, 0x14, 0x00, 0x0d, 0xf0, 0x05, 0xb1];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pl011Snapshot {
    pub rx_fifo: Vec<u8>,
    pub tx_buf: Vec<u8>,
    pub rsr: u32,
    pub ilpr: u32,
    pub ibrd: u32,
    pub fbrd: u32,
    pub lcr_h: u32,
    pub cr: u32,
    pub ifls: u32,
    pub imsc: u32,
    pub ris: u32,
    pub dmacr: u32,
}

/// Platform-agnostic ARM PL011 UART (works natively and under wasm32).
pub struct Pl011 {
    rx_fifo: VecDeque<u8>,
    tx_buf: Vec<u8>,
    rsr: u32,
    ilpr: u32,
    ibrd: u32,
    fbrd: u32,
    lcr_h: u32,
    cr: u32,
    ifls: u32,
    imsc: u32,
    ris: u32,
    dmacr: u32,
}

impl Default for Pl011 {
    fn default() -> Self {
        Self::new()
    }
}

impl Pl011 {
    pub fn new() -> Self {
        Self {
            rx_fifo: VecDeque::with_capacity(RX_FIFO_CAP),
            tx_buf: Vec::with_capacity(1024),
            rsr: 0,
            ilpr: 0,
            ibrd: 0,
            fbrd: 0,
            lcr_h: 0,
            cr: 0x0300,
            ifls: 0x12,
            imsc: 0,
            ris: INT_TX,
            dmacr: 0,
        }
    }

    #[inline]
    pub fn irq_asserted(&self) -> bool {
        (self.ris & self.imsc) != 0
    }

    pub fn push_rx(&mut self, bytes: &[u8]) {
        for &b in bytes {
            if self.rx_fifo.len() < RX_FIFO_CAP {
                self.rx_fifo.push_back(b);
            }
        }
        if !self.rx_fifo.is_empty() {
            self.ris |= INT_RX | INT_RT;
        }
    }

    pub fn take_tx(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.tx_buf)
    }

    pub fn tx_pending_len(&self) -> usize {
        self.tx_buf.len()
    }

    pub fn rx_fifo_len(&self) -> usize {
        self.rx_fifo.len()
    }

    pub fn read(&mut self, offset: u64, size: usize) -> u64 {
        let val = self.read_reg(offset);
        let mask = match size {
            1 => 0xFF,
            2 => 0xFFFF,
            _ => 0xFFFF_FFFF,
        };
        (val & mask) as u64
    }

    pub fn write(&mut self, offset: u64, val: u64) {
        self.write_reg(offset, val as u32);
    }

    fn read_reg(&mut self, offset: u64) -> u32 {
        if (0xfe0..=0xffc).contains(&offset) && (offset & 3) == 0 {
            let idx = ((offset - 0xfe0) >> 2) as usize;
            return PRIMECELL_ID[idx] as u32;
        }
        match offset {
            UARTDR => {
                let b = self.rx_fifo.pop_front().unwrap_or(0) as u32;
                if self.rx_fifo.is_empty() {
                    self.ris &= !(INT_RX | INT_RT);
                }
                b
            }
            UARTRSR => self.rsr,
            UARTFR => {
                let mut fr = FR_TXFE;
                if self.rx_fifo.is_empty() {
                    fr |= FR_RXFE;
                } else if self.rx_fifo.len() >= RX_FIFO_CAP {
                    fr |= FR_RXFF;
                }
                fr
            }
            UARTILPR => self.ilpr,
            UARTIBRD => self.ibrd,
            UARTFBRD => self.fbrd,
            UARTLCR_H => self.lcr_h,
            UARTCR => self.cr,
            UARTIFLS => self.ifls,
            UARTIMSC => self.imsc,
            UARTRIS => self.ris,
            UARTMIS => self.ris & self.imsc,
            UARTDMACR => self.dmacr,
            _ => 0,
        }
    }

    fn write_reg(&mut self, offset: u64, val: u32) {
        match offset {
            UARTDR => {
                self.tx_buf.push((val & 0xff) as u8);
                self.ris |= INT_TX;
            }
            UARTRSR => self.rsr = 0,
            UARTILPR => self.ilpr = val & 0xff,
            UARTIBRD => self.ibrd = val & 0xffff,
            UARTFBRD => self.fbrd = val & 0x3f,
            UARTLCR_H => self.lcr_h = val & 0xff,
            UARTCR => self.cr = val & 0xffff,
            UARTIFLS => self.ifls = val & 0x3f,
            UARTIMSC => self.imsc = val & 0x7ff,
            UARTICR => {
                self.ris &= !(val & 0x7ff);
                if !self.rx_fifo.is_empty() {
                    self.ris |= INT_RX | INT_RT;
                }
            }
            UARTDMACR => self.dmacr = val & 0x7,
            _ => {}
        }
    }

    pub fn snapshot(&self) -> Pl011Snapshot {
        let tx_start = self.tx_buf.len().saturating_sub(TX_BUF_SNAP_CAP);
        Pl011Snapshot {
            rx_fifo: self.rx_fifo.iter().copied().take(RX_FIFO_CAP).collect(),
            tx_buf: self.tx_buf[tx_start..].to_vec(),
            rsr: self.rsr,
            ilpr: self.ilpr,
            ibrd: self.ibrd,
            fbrd: self.fbrd,
            lcr_h: self.lcr_h,
            cr: self.cr,
            ifls: self.ifls,
            imsc: self.imsc,
            ris: self.ris,
            dmacr: self.dmacr,
        }
    }

    pub fn restore(&mut self, snap: Pl011Snapshot) {
        self.rx_fifo.clear();
        for b in snap.rx_fifo.into_iter().take(RX_FIFO_CAP) {
            self.rx_fifo.push_back(b);
        }
        self.tx_buf = snap.tx_buf.into_iter().take(TX_BUF_SNAP_CAP).collect();
        self.rsr = snap.rsr;
        self.ilpr = snap.ilpr & 0xff;
        self.ibrd = snap.ibrd & 0xffff;
        self.fbrd = snap.fbrd & 0x3f;
        self.lcr_h = snap.lcr_h & 0xff;
        self.cr = snap.cr & 0xffff;
        self.ifls = snap.ifls & 0x3f;
        self.imsc = snap.imsc & 0x7ff;
        self.ris = snap.ris & 0x7ff;
        self.dmacr = snap.dmacr & 0x7;
    }
}
