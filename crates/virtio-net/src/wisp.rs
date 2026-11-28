/// Wisp v1 binary protocol packet framing and transport abstraction.
///
/// Wire header (5 bytes, little-endian):
/// - byte 0: packet type (`0x01 CONNECT`, `0x02 DATA`, `0x03 CONTINUE`, `0x04 CLOSE`)
/// - bytes 1..5: `u32` stream_id (LE)
/// - bytes 5..: type-specific payload
pub const WISP_HEADER_LEN: usize = 5;

pub const WISP_PKT_CONNECT: u8 = 0x01;
pub const WISP_PKT_DATA: u8 = 0x02;
pub const WISP_PKT_CONTINUE: u8 = 0x03;
pub const WISP_PKT_CLOSE: u8 = 0x04;

pub const WISP_STREAM_TCP: u8 = 0x01;
pub const WISP_STREAM_UDP: u8 = 0x02;

pub const WISP_CLOSE_UNKNOWN: u8 = 0x01;
pub const WISP_CLOSE_VOLUNTARY: u8 = 0x02;
pub const WISP_CLOSE_NETWORK_ERROR: u8 = 0x03;
pub const WISP_CLOSE_INVALID_INFO: u8 = 0x41;
pub const WISP_CLOSE_UNREACHABLE: u8 = 0x42;
pub const WISP_CLOSE_TIMEOUT: u8 = 0x43;
pub const WISP_CLOSE_REFUSED: u8 = 0x44;
pub const WISP_CLOSE_BLOCKED: u8 = 0x48;
pub const WISP_CLOSE_THROTTLED: u8 = 0x49;
pub const WISP_CLOSE_CLIENT_ERROR: u8 = 0x81;

pub const MAX_WISP_FRAME_BYTES: usize = 65_536;
pub const MAX_WISP_HOST_BYTES: usize = 253;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WispPacket<'a> {
    Connect {
        stream_id: u32,
        stream_type: u8,
        port: u16,
        host: &'a str,
    },
    Data {
        stream_id: u32,
        payload: &'a [u8],
    },
    Continue {
        stream_id: u32,
        buffer_remaining: u32,
    },
    Close {
        stream_id: u32,
        reason: u8,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WispDecodeError {
    TooShort,
    TooLarge,
    UnknownType(u8),
    InvalidPayloadLength,
    InvalidUtf8Host,
    InvalidStreamId,
}

/// Platform-agnostic Wisp v1 binary frame transport bridge.
pub trait WispTransport {
    fn is_wisp_connected(&self) -> bool;
    fn set_wisp_connected(&mut self, connected: bool);
    fn drain_wisp_tx_frames(&mut self) -> Vec<Vec<u8>>;
    fn pop_wisp_tx_frame(&mut self) -> Option<Vec<u8>>;
    fn push_wisp_rx_frame(&mut self, frame: &[u8]);
}

pub fn encode_connect(stream_id: u32, stream_type: u8, port: u16, host: &str) -> Vec<u8> {
    let host_bytes = host.as_bytes();
    let mut out = Vec::with_capacity(WISP_HEADER_LEN + 3 + host_bytes.len());
    out.push(WISP_PKT_CONNECT);
    out.extend_from_slice(&stream_id.to_le_bytes());
    out.push(stream_type);
    out.extend_from_slice(&port.to_le_bytes());
    out.extend_from_slice(host_bytes);
    out
}

pub fn encode_data(stream_id: u32, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(WISP_HEADER_LEN + payload.len());
    out.push(WISP_PKT_DATA);
    out.extend_from_slice(&stream_id.to_le_bytes());
    out.extend_from_slice(payload);
    out
}

pub fn encode_continue(stream_id: u32, buffer_remaining: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(WISP_HEADER_LEN + 4);
    out.push(WISP_PKT_CONTINUE);
    out.extend_from_slice(&stream_id.to_le_bytes());
    out.extend_from_slice(&buffer_remaining.to_le_bytes());
    out
}

pub fn encode_close(stream_id: u32, reason: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(WISP_HEADER_LEN + 1);
    out.push(WISP_PKT_CLOSE);
    out.extend_from_slice(&stream_id.to_le_bytes());
    out.push(reason);
    out
}

pub fn decode_packet(frame: &[u8]) -> Result<WispPacket<'_>, WispDecodeError> {
    if frame.len() < WISP_HEADER_LEN {
        return Err(WispDecodeError::TooShort);
    }
    if frame.len() > MAX_WISP_FRAME_BYTES {
        return Err(WispDecodeError::TooLarge);
    }
    let pkt_type = frame[0];
    let stream_id = u32::from_le_bytes([frame[1], frame[2], frame[3], frame[4]]);
    let payload = &frame[WISP_HEADER_LEN..];

    match pkt_type {
        WISP_PKT_CONNECT => {
            if stream_id == 0 {
                return Err(WispDecodeError::InvalidStreamId);
            }
            if payload.len() < 4 || payload.len() - 3 > MAX_WISP_HOST_BYTES {
                return Err(WispDecodeError::InvalidPayloadLength);
            }
            let stream_type = payload[0];
            let port = u16::from_le_bytes([payload[1], payload[2]]);
            let host = std::str::from_utf8(&payload[3..])
                .map_err(|_| WispDecodeError::InvalidUtf8Host)?;
            Ok(WispPacket::Connect {
                stream_id,
                stream_type,
                port,
                host,
            })
        }
        WISP_PKT_DATA => {
            if stream_id == 0 {
                return Err(WispDecodeError::InvalidStreamId);
            }
            Ok(WispPacket::Data { stream_id, payload })
        }
        WISP_PKT_CONTINUE => {
            if payload.len() != 4 {
                return Err(WispDecodeError::InvalidPayloadLength);
            }
            let buffer_remaining =
                u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
            Ok(WispPacket::Continue {
                stream_id,
                buffer_remaining,
            })
        }
        WISP_PKT_CLOSE => {
            if stream_id == 0 {
                return Err(WispDecodeError::InvalidStreamId);
            }
            if payload.len() != 1 {
                return Err(WispDecodeError::InvalidPayloadLength);
            }
            Ok(WispPacket::Close {
                stream_id,
                reason: payload[0],
            })
        }
        other => Err(WispDecodeError::UnknownType(other)),
    }
}
