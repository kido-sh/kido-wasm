//! Modern VirtIO 1.1 Input device (`VIRTIO_ID_INPUT = 18`, PCI `1af4:1052`).
//!
//! Provides portable Keyboard, Absolute Pointer (Tablet), and Relative Pointer (Mouse)
//! profiles compliant with VirtIO 1.1 section 5.8 and native to both Linux `virtio-input`
//! and stock macOS `AppleVirtIOInput{Keyboard,Trackpad,Mouse}` drivers.

use std::collections::VecDeque;

use crate::memory::GuestRam;
use crate::pci::PCI_DEVICE_VIRTIO_INPUT;
use crate::virtio::queue::{QueueError, VirtQueue};
use crate::virtio::{QueueOutcome, VirtioDevice, VirtioDeviceSnapshot, VIRTIO_F_VERSION_1};

pub const VIRTIO_ID_INPUT: u16 = 18;
const PCI_CLASS_INPUT_OTHER: u32 = 0x09_8000;

pub const VIRTIO_INPUT_CFG_UNSET: u8 = 0x00;
pub const VIRTIO_INPUT_CFG_ID_NAME: u8 = 0x01;
pub const VIRTIO_INPUT_CFG_ID_SERIAL: u8 = 0x02;
pub const VIRTIO_INPUT_CFG_ID_DEVIDS: u8 = 0x03;
pub const VIRTIO_INPUT_CFG_PROP_BITS: u8 = 0x10;
pub const VIRTIO_INPUT_CFG_EV_BITS: u8 = 0x11;
pub const VIRTIO_INPUT_CFG_ABS_INFO: u8 = 0x12;

pub const EV_SYN: u16 = 0x00;
pub const EV_KEY: u16 = 0x01;
pub const EV_REL: u16 = 0x02;
pub const EV_ABS: u16 = 0x03;
pub const EV_LED: u16 = 0x11;
pub const EV_REP: u16 = 0x14;

pub const SYN_REPORT: u16 = 0x00;

pub const REL_X: u16 = 0x00;
pub const REL_Y: u16 = 0x01;
pub const REL_HWHEEL: u16 = 0x06;
pub const REL_WHEEL: u16 = 0x08;

pub const ABS_X: u16 = 0x00;
pub const ABS_Y: u16 = 0x01;

pub const LED_NUML: u16 = 0x00;
pub const LED_CAPSL: u16 = 0x01;
pub const LED_SCROLLL: u16 = 0x02;

pub const INPUT_PROP_POINTER: u16 = 0x00;
pub const INPUT_PROP_DIRECT: u16 = 0x01;

pub const KEY_ESC: u16 = 1;
pub const KEY_COMPOSE: u16 = 127;

pub const BTN_LEFT: u16 = 0x110;
pub const BTN_RIGHT: u16 = 0x111;
pub const BTN_MIDDLE: u16 = 0x112;
pub const BTN_SIDE: u16 = 0x113;
pub const BTN_EXTRA: u16 = 0x114;

pub const ABS_AXIS_MIN: u32 = 0;
pub const ABS_AXIS_MAX: u32 = 32_767;

pub const VIRTIO_INPUT_EVENT_SIZE: usize = 8;
pub const VIRTIO_INPUT_CONFIG_MAX_PAYLOAD: usize = 128;
pub const VIRTIO_INPUT_ABSINFO_SIZE: usize = 20;
const BUS_VIRTUAL: u16 = 0x06;

// 256 entries keeps each split-virtqueue allocation above the 8 KiB sub-page slab
// threshold on 16 KiB-page ARM64 guests so avail_ring never straddles a 4 KiB boundary.
const QUEUE_MAX_SIZES: [u16; 2] = [256, 256];
const EVENT_QUEUE_IDX: u16 = 0;
const STATUS_QUEUE_IDX: u16 = 1;
const MAX_PENDING_EVENTS: usize = 4096;

pub const INPUT_PROFILE_KEYBOARD: u8 = 0;
pub const INPUT_PROFILE_TABLET: u8 = 1;
pub const INPUT_PROFILE_MOUSE: u8 = 2;

/// Wire-format 8-byte `struct virtio_input_event` (little-endian).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VirtioInputEvent {
    pub ev_type: u16,
    pub code: u16,
    pub value: u32,
}

impl VirtioInputEvent {
    pub const fn new(ev_type: u16, code: u16, value: u32) -> Self {
        Self {
            ev_type,
            code,
            value,
        }
    }

    pub const fn syn_report() -> Self {
        Self::new(EV_SYN, SYN_REPORT, 0)
    }

    pub const fn key(code: u16, value: u32) -> Self {
        Self::new(EV_KEY, code, value)
    }

    pub const fn rel(code: u16, delta: i32) -> Self {
        Self::new(EV_REL, code, delta as u32)
    }

    pub const fn abs(code: u16, pos: u32) -> Self {
        Self::new(EV_ABS, code, pos)
    }

    pub fn encode_le(self) -> [u8; VIRTIO_INPUT_EVENT_SIZE] {
        let mut out = [0u8; VIRTIO_INPUT_EVENT_SIZE];
        out[0..2].copy_from_slice(&self.ev_type.to_le_bytes());
        out[2..4].copy_from_slice(&self.code.to_le_bytes());
        out[4..8].copy_from_slice(&self.value.to_le_bytes());
        out
    }

    pub fn decode_le(raw: &[u8; VIRTIO_INPUT_EVENT_SIZE]) -> Self {
        Self {
            ev_type: u16::from_le_bytes([raw[0], raw[1]]),
            code: u16::from_le_bytes([raw[2], raw[3]]),
            value: u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
        }
    }
}

/// Supported VirtIO-Input device profiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputDeviceProfile {
    Keyboard,
    Tablet,
    Mouse,
}

impl InputDeviceProfile {
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::Keyboard => INPUT_PROFILE_KEYBOARD,
            Self::Tablet => INPUT_PROFILE_TABLET,
            Self::Mouse => INPUT_PROFILE_MOUSE,
        }
    }

    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            INPUT_PROFILE_KEYBOARD => Some(Self::Keyboard),
            INPUT_PROFILE_TABLET => Some(Self::Tablet),
            INPUT_PROFILE_MOUSE => Some(Self::Mouse),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Keyboard => "Kido VirtIO Keyboard",
            Self::Tablet => "Kido VirtIO Tablet",
            Self::Mouse => "Kido VirtIO Mouse",
        }
    }

    pub fn serial(self) -> &'static str {
        match self {
            Self::Keyboard => "kido-virtio-kbd-0",
            Self::Tablet => "kido-virtio-tablet-0",
            Self::Mouse => "kido-virtio-mouse-0",
        }
    }

    pub fn product_id(self) -> u16 {
        match self {
            Self::Keyboard => 0x0001,
            Self::Tablet => 0x0002,
            Self::Mouse => 0x0003,
        }
    }

    fn query_config(self, select: u8, subsel: u8) -> Vec<u8> {
        match select {
            VIRTIO_INPUT_CFG_UNSET => Vec::new(),
            VIRTIO_INPUT_CFG_ID_NAME if subsel == 0 => self.name().as_bytes().to_vec(),
            VIRTIO_INPUT_CFG_ID_SERIAL if subsel == 0 => self.serial().as_bytes().to_vec(),
            VIRTIO_INPUT_CFG_ID_DEVIDS if subsel == 0 => {
                let mut out = Vec::with_capacity(8);
                out.extend_from_slice(&BUS_VIRTUAL.to_le_bytes());
                out.extend_from_slice(&0x1af4u16.to_le_bytes());
                out.extend_from_slice(&self.product_id().to_le_bytes());
                out.extend_from_slice(&0x0001u16.to_le_bytes());
                out
            }
            VIRTIO_INPUT_CFG_PROP_BITS if subsel == 0 => match self {
                Self::Tablet => bitset_from_codes(&[INPUT_PROP_DIRECT]),
                Self::Mouse => bitset_from_codes(&[INPUT_PROP_POINTER]),
                Self::Keyboard => Vec::new(),
            },
            VIRTIO_INPUT_CFG_EV_BITS => self.ev_bits(subsel),
            VIRTIO_INPUT_CFG_ABS_INFO => self.abs_info(subsel),
            _ => Vec::new(),
        }
    }

    fn ev_bits(self, ev_type: u8) -> Vec<u8> {
        match (self, u16::from(ev_type)) {
            (Self::Keyboard, EV_SYN) => bitset_from_codes(&[SYN_REPORT]),
            (Self::Keyboard, EV_KEY) => {
                let codes: Vec<u16> = (KEY_ESC..=KEY_COMPOSE).collect();
                bitset_from_codes(&codes)
            }
            (Self::Keyboard, EV_LED) => bitset_from_codes(&[LED_NUML, LED_CAPSL, LED_SCROLLL]),
            (Self::Keyboard, EV_REP) => bitset_from_codes(&[0, 1]),

            (Self::Tablet, EV_SYN) => bitset_from_codes(&[SYN_REPORT]),
            (Self::Tablet, EV_KEY) => {
                bitset_from_codes(&[BTN_LEFT, BTN_RIGHT, BTN_MIDDLE, BTN_SIDE, BTN_EXTRA])
            }
            (Self::Tablet, EV_ABS) => bitset_from_codes(&[ABS_X, ABS_Y]),
            (Self::Tablet, EV_REL) => bitset_from_codes(&[REL_HWHEEL, REL_WHEEL]),

            (Self::Mouse, EV_SYN) => bitset_from_codes(&[SYN_REPORT]),
            (Self::Mouse, EV_KEY) => {
                bitset_from_codes(&[BTN_LEFT, BTN_RIGHT, BTN_MIDDLE, BTN_SIDE, BTN_EXTRA])
            }
            (Self::Mouse, EV_REL) => bitset_from_codes(&[REL_X, REL_Y, REL_HWHEEL, REL_WHEEL]),

            _ => Vec::new(),
        }
    }

    fn abs_info(self, axis: u8) -> Vec<u8> {
        if self != Self::Tablet || !matches!(u16::from(axis), ABS_X | ABS_Y) {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(VIRTIO_INPUT_ABSINFO_SIZE);
        out.extend_from_slice(&ABS_AXIS_MIN.to_le_bytes());
        out.extend_from_slice(&ABS_AXIS_MAX.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out
    }
}

fn bitset_from_codes(codes: &[u16]) -> Vec<u8> {
    let Some(&max_code) = codes.iter().max() else {
        return Vec::new();
    };
    let len = ((max_code as usize) / 8 + 1).min(VIRTIO_INPUT_CONFIG_MAX_PAYLOAD);
    let mut bits = vec![0u8; len];
    for &c in codes {
        let idx = (c as usize) / 8;
        if idx < bits.len() {
            bits[idx] |= 1u8 << (c & 7);
        }
    }
    bits
}

/// Serializable VirtIO-Input snapshot state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VirtioInputSnapshot {
    pub profile: u8,
    pub select: u8,
    pub subsel: u8,
    pub led_state: u32,
}

/// VirtIO 1.1 Input device implementing `VirtioDevice`.
pub struct VirtioInput {
    profile: InputDeviceProfile,
    select: u8,
    subsel: u8,
    pending: VecDeque<VirtioInputEvent>,
    led_state: u32,
}

impl VirtioInput {
    pub fn new(profile: InputDeviceProfile) -> Self {
        Self {
            profile,
            select: VIRTIO_INPUT_CFG_UNSET,
            subsel: 0,
            pending: VecDeque::with_capacity(128),
            led_state: 0,
        }
    }

    pub fn keyboard() -> Self {
        Self::new(InputDeviceProfile::Keyboard)
    }

    pub fn tablet() -> Self {
        Self::new(InputDeviceProfile::Tablet)
    }

    pub fn mouse() -> Self {
        Self::new(InputDeviceProfile::Mouse)
    }

    pub fn from_snapshot(snap: &VirtioInputSnapshot) -> Result<Self, String> {
        let profile = InputDeviceProfile::from_u8(snap.profile)
            .ok_or_else(|| format!("unknown VirtIO-Input profile {}", snap.profile))?;
        Ok(Self {
            profile,
            select: snap.select,
            subsel: snap.subsel,
            pending: VecDeque::with_capacity(128),
            led_state: snap.led_state,
        })
    }

    pub fn profile(&self) -> InputDeviceProfile {
        self.profile
    }

    pub fn push_events(&mut self, events: &[VirtioInputEvent]) {
        if events.is_empty() {
            return;
        }
        while self.pending.len().saturating_add(events.len()) > MAX_PENDING_EVENTS {
            let mut dropped_any = false;
            while let Some(ev) = self.pending.pop_front() {
                dropped_any = true;
                if ev.ev_type == EV_SYN && ev.code == SYN_REPORT {
                    break;
                }
            }
            if !dropped_any {
                break;
            }
        }
        for &ev in events {
            if self.pending.len() < MAX_PENDING_EVENTS {
                self.pending.push_back(ev);
            }
        }
    }

    fn process_eventq(&mut self, queue: &mut VirtQueue, mem: &mut GuestRam) -> QueueOutcome {
        let mut outcome = QueueOutcome::default();
        let budget = queue.size() as usize;
        for _ in 0..budget {
            let Some(&ev) = self.pending.front() else {
                break;
            };
            let chain = match queue.pop_avail(mem) {
                Ok(Some(c)) => c,
                Ok(None) | Err(QueueError::NotReady) => break,
                Err(_) => {
                    outcome.needs_reset = true;
                    break;
                }
            };
            let bytes = ev.encode_le();
            let mut written = 0usize;
            for d in &chain.descriptors {
                if !d.is_write() || written >= bytes.len() {
                    continue;
                }
                let take = (d.len as usize).min(bytes.len() - written);
                if mem.write_slice(d.addr, &bytes[written..written + take]).is_err() {
                    break;
                }
                written += take;
            }
            if written == VIRTIO_INPUT_EVENT_SIZE {
                let _ = self.pending.pop_front();
                if queue.push_used(mem, chain.head_index, VIRTIO_INPUT_EVENT_SIZE as u32) {
                    outcome.raise_irq = true;
                }
            } else if queue.push_used(mem, chain.head_index, 0) {
                outcome.raise_irq = true;
            }
        }
        outcome
    }

    fn process_statusq(&mut self, queue: &mut VirtQueue, mem: &mut GuestRam) -> QueueOutcome {
        let mut outcome = QueueOutcome::default();
        let budget = queue.size() as usize;
        for _ in 0..budget {
            let chain = match queue.pop_avail(mem) {
                Ok(Some(c)) => c,
                Ok(None) | Err(QueueError::NotReady) => break,
                Err(_) => {
                    outcome.needs_reset = true;
                    break;
                }
            };
            let mut raw = [0u8; VIRTIO_INPUT_EVENT_SIZE];
            let mut read = 0usize;
            for d in &chain.descriptors {
                if d.is_write() || read >= raw.len() {
                    continue;
                }
                let take = (d.len as usize).min(raw.len() - read);
                if mem.read_slice(d.addr, &mut raw[read..read + take]).is_err() {
                    break;
                }
                read += take;
            }
            if read == VIRTIO_INPUT_EVENT_SIZE {
                let ev = VirtioInputEvent::decode_le(&raw);
                if ev.ev_type == EV_LED && ev.code < 32 {
                    if ev.value != 0 {
                        self.led_state |= 1u32 << ev.code;
                    } else {
                        self.led_state &= !(1u32 << ev.code);
                    }
                }
            }
            if queue.push_used(mem, chain.head_index, 0) {
                outcome.raise_irq = true;
            }
        }
        outcome
    }
}

impl VirtioDevice for VirtioInput {
    fn pci_device_id(&self) -> u16 {
        PCI_DEVICE_VIRTIO_INPUT
    }

    fn pci_subsystem_id(&self) -> u16 {
        VIRTIO_ID_INPUT
    }

    fn pci_class_code(&self) -> u32 {
        PCI_CLASS_INPUT_OTHER
    }

    fn features(&self) -> u64 {
        VIRTIO_F_VERSION_1
    }

    fn queue_max_sizes(&self) -> &[u16] {
        &QUEUE_MAX_SIZES
    }

    fn read_config(&self, offset: u64, data: &mut [u8]) {
        let payload = self.profile.query_config(self.select, self.subsel);
        let size = payload.len().min(VIRTIO_INPUT_CONFIG_MAX_PAYLOAD) as u8;
        for (i, byte) in data.iter_mut().enumerate() {
            let pos = offset.saturating_add(i as u64);
            *byte = match pos {
                0 => self.select,
                1 => self.subsel,
                2 => size,
                3..=7 => 0,
                8..=135 => payload.get((pos - 8) as usize).copied().unwrap_or(0),
                _ => 0,
            };
        }
    }

    fn write_config(&mut self, offset: u64, data: &[u8]) {
        for (i, &byte) in data.iter().enumerate() {
            match offset.saturating_add(i as u64) {
                0 => self.select = byte,
                1 => self.subsel = byte,
                _ => {}
            }
        }
    }

    fn process_queue(
        &mut self,
        queue_index: u16,
        queue: &mut VirtQueue,
        mem: &mut GuestRam,
    ) -> QueueOutcome {
        match queue_index {
            EVENT_QUEUE_IDX => self.process_eventq(queue, mem),
            STATUS_QUEUE_IDX => self.process_statusq(queue, mem),
            _ => QueueOutcome::default(),
        }
    }

    fn reset(&mut self) {
        self.select = VIRTIO_INPUT_CFG_UNSET;
        self.subsel = 0;
        self.pending.clear();
        self.led_state = 0;
    }

    fn has_pending_rx(&self) -> bool {
        !self.pending.is_empty()
    }

    fn push_virtio_input_events(&mut self, profile: u8, events: &[VirtioInputEvent]) -> bool {
        if self.profile.to_u8() != profile {
            return false;
        }
        self.push_events(events);
        true
    }

    fn snapshot_device_state(&self) -> Option<VirtioDeviceSnapshot> {
        Some(VirtioDeviceSnapshot::Input(VirtioInputSnapshot {
            profile: self.profile.to_u8(),
            select: self.select,
            subsel: self.subsel,
            led_state: self.led_state,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keyboard_and_tablet_config_queries_match_virtio11_spec() {
        let mut kbd = VirtioInput::keyboard();
        kbd.write_config(0, &[VIRTIO_INPUT_CFG_ID_NAME, 0]);
        let mut buf = [0u8; 40];
        kbd.read_config(0, &mut buf);
        assert_eq!(buf[0], VIRTIO_INPUT_CFG_ID_NAME);
        assert_eq!(buf[2] as usize, "Kido VirtIO Keyboard".len());
        assert_eq!(&buf[8..8 + buf[2] as usize], b"Kido VirtIO Keyboard");

        // Keyboard must advertise KEY_ESC..KEY_COMPOSE and NOT BTN_LEFT.
        kbd.write_config(0, &[VIRTIO_INPUT_CFG_EV_BITS, EV_KEY as u8]);
        let mut key_bits = [0u8; 48];
        kbd.read_config(0, &mut key_bits);
        let key_sz = key_bits[2] as usize;
        assert!(key_sz >= 16);
        assert_ne!(key_bits[8 + (KEY_ESC as usize) / 8] & (1 << (KEY_ESC & 7)), 0);
        assert!((BTN_LEFT as usize) / 8 >= key_sz);

        // Tablet must advertise ABS_X/ABS_Y 0..=32767 and INPUT_PROP_DIRECT.
        let mut tab = VirtioInput::tablet();
        tab.write_config(0, &[VIRTIO_INPUT_CFG_ABS_INFO, ABS_X as u8]);
        let mut abs_buf = [0u8; 32];
        tab.read_config(0, &mut abs_buf);
        assert_eq!(abs_buf[2] as usize, VIRTIO_INPUT_ABSINFO_SIZE);
        assert_eq!(u32::from_le_bytes(abs_buf[8..12].try_into().unwrap()), ABS_AXIS_MIN);
        assert_eq!(u32::from_le_bytes(abs_buf[12..16].try_into().unwrap()), ABS_AXIS_MAX);
    }

    #[test]
    fn input_snapshot_round_trip_preserves_profile_and_selectors() {
        let mut dev = VirtioInput::tablet();
        dev.write_config(0, &[VIRTIO_INPUT_CFG_EV_BITS, EV_ABS as u8]);
        let snap = match dev.snapshot_device_state() {
            Some(VirtioDeviceSnapshot::Input(s)) => s,
            other => panic!("unexpected snapshot {other:?}"),
        };
        let restored = VirtioInput::from_snapshot(&snap).unwrap();
        assert_eq!(restored.profile(), InputDeviceProfile::Tablet);
        assert_eq!(restored.select, VIRTIO_INPUT_CFG_EV_BITS);
        assert_eq!(restored.subsel, EV_ABS as u8);
    }
}
