use std::collections::VecDeque;
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const MAX_WS_FRAME_BYTES: usize = 256 * 1024;
const MAX_WS_RX_BUF: usize = 512 * 1024;
const MAX_WS_TX_BUF: usize = 512 * 1024;
const MAX_CONTROL_FRAME_BYTES: usize = 125;
const WS_GUID: &[u8] = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

fn validate_header_token(val: &str, name: &str, allow_spaces: bool) -> Result<(), String> {
    if val.is_empty() || val.len() > 2048 {
        return Err(format!("invalid {name} length"));
    }
    for b in val.bytes() {
        if b < 0x20 || b == 0x7f || b == b'\r' || b == b'\n' {
            return Err(format!("invalid control character in {name}"));
        }
        if !allow_spaces && b.is_ascii_whitespace() {
            return Err(format!("invalid whitespace in {name}"));
        }
    }
    Ok(())
}

fn os_random_bytes(dst: &mut [u8]) {
    #[cfg(unix)]
    {
        if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
            if f.read_exact(dst).is_ok() {
                return;
            }
        }
    }
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x1234_5678_9abc_def0);
    let mut s = nanos ^ (dst.as_ptr() as usize as u64) ^ (std::process::id() as u64);
    for b in dst.iter_mut() {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *b = (s >> 56) as u8;
    }
}

fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Minimal FIPS 180-4 SHA-1 used strictly for RFC 6455 Sec-WebSocket-Accept validation.
fn sha1(data: &[u8]) -> [u8; 20] {
    let mut h0: u32 = 0x6745_2301;
    let mut h1: u32 = 0xEFCD_AB89;
    let mut h2: u32 = 0x98BA_DCFE;
    let mut h3: u32 = 0x1032_5476;
    let mut h4: u32 = 0xC3D2_E1F0;

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 80];
    for block in msg.as_chunks::<64>().0 {
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let (mut a, mut b, mut c, mut d, mut e) = (h0, h1, h2, h3, h4);
        for (i, &word) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999u32),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
                _ => (b ^ c ^ d, 0xCA62_C1D6),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(word);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        h0 = h0.wrapping_add(a);
        h1 = h1.wrapping_add(b);
        h2 = h2.wrapping_add(c);
        h3 = h3.wrapping_add(d);
        h4 = h4.wrapping_add(e);
    }

    let mut out = [0u8; 20];
    out[0..4].copy_from_slice(&h0.to_be_bytes());
    out[4..8].copy_from_slice(&h1.to_be_bytes());
    out[8..12].copy_from_slice(&h2.to_be_bytes());
    out[12..16].copy_from_slice(&h3.to_be_bytes());
    out[16..20].copy_from_slice(&h4.to_be_bytes());
    out
}

/// Zero-dependency RFC 6455 `ws://` client for native CLI Wisp v1 bridging.
pub struct WispWsClient {
    stream: TcpStream,
    rx_buf: Vec<u8>,
    tx_buf: VecDeque<u8>,
    frag_opcode: u8,
    frag_buf: Vec<u8>,
    mask_state: u64,
    closed: bool,
}

impl WispWsClient {
    pub fn connect(url: &str, origin: Option<&str>) -> Result<Self, String> {
        let rest = url
            .strip_prefix("ws://")
            .ok_or_else(|| format!("only ws:// URLs are supported by CLI client (got '{url}')"))?;
        let (host_port, path) = match rest.find('/') {
            Some(i) => (&rest[..i], &rest[i..]),
            None => (rest, "/"),
        };
        validate_header_token(host_port, "Wisp host", false)?;
        validate_header_token(path, "Wisp path", false)?;
        if !path.starts_with('/') {
            return Err("invalid Wisp path".to_string());
        }
        if let Some(o) = origin {
            validate_header_token(o, "Wisp Origin", false)?;
        }

        let addr = if host_port.contains(':') {
            host_port.to_string()
        } else {
            format!("{host_port}:80")
        };

        let mut stream = TcpStream::connect(&addr)
            .map_err(|e| format!("connect to Wisp relay '{addr}': {e}"))?;
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));

        let mut key_bytes = [0u8; 16];
        os_random_bytes(&mut key_bytes);
        let ws_key = base64_encode(&key_bytes);
        let mut accept_in = ws_key.as_bytes().to_vec();
        accept_in.extend_from_slice(WS_GUID);
        let expected_accept = base64_encode(&sha1(&accept_in));

        let origin_hdr = match origin {
            Some(o) if !o.is_empty() => format!("Origin: {o}\r\n"),
            _ => String::new(),
        };
        let req = format!(
            "GET {path} HTTP/1.1\r\n\
             Host: {host_port}\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             {origin_hdr}\
             Sec-WebSocket-Key: {ws_key}\r\n\
             Sec-WebSocket-Version: 13\r\n\r\n"
        );
        stream
            .write_all(req.as_bytes())
            .map_err(|e| format!("send WebSocket handshake: {e}"))?;

        let mut resp = Vec::with_capacity(512);
        let mut tmp = [0u8; 512];
        let header_end = loop {
            let n = stream
                .read(&mut tmp)
                .map_err(|e| format!("read WebSocket handshake response: {e}"))?;
            if n == 0 {
                return Err("Wisp relay closed connection during handshake".to_string());
            }
            resp.extend_from_slice(&tmp[..n]);
            if let Some(pos) = resp.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos + 4;
            }
            if resp.len() > 8192 {
                return Err("WebSocket handshake response too large".to_string());
            }
        };

        let head_str = std::str::from_utf8(&resp[..header_end])
            .map_err(|_| "non-UTF8 WebSocket handshake response".to_string())?;
        let mut lines = head_str.lines();
        let status_line = lines.next().unwrap_or("");
        if !status_line.starts_with("HTTP/1.1 101") {
            return Err(format!("Wisp WebSocket upgrade rejected: {status_line}"));
        }
        let mut has_upgrade = false;
        let mut has_connection = false;
        let mut accept_ok = false;
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                let key_l = k.trim().to_ascii_lowercase();
                let val_t = v.trim();
                match key_l.as_str() {
                    "upgrade" if val_t.eq_ignore_ascii_case("websocket") => has_upgrade = true,
                    "connection" if val_t.to_ascii_lowercase().contains("upgrade") => {
                        has_connection = true
                    }
                    "sec-websocket-accept" if val_t == expected_accept => accept_ok = true,
                    _ => {}
                }
            }
        }
        if !has_upgrade || !has_connection || !accept_ok {
            return Err("invalid WebSocket upgrade response headers".to_string());
        }

        let _ = stream.set_read_timeout(None);
        let _ = stream.set_write_timeout(None);
        stream
            .set_nonblocking(true)
            .map_err(|e| format!("set Wisp socket nonblocking: {e}"))?;

        let mut seed = [0u8; 8];
        os_random_bytes(&mut seed);
        let rx_buf = resp[header_end..].to_vec();
        Ok(Self {
            stream,
            rx_buf,
            tx_buf: VecDeque::new(),
            frag_opcode: 0,
            frag_buf: Vec::new(),
            mask_state: u64::from_le_bytes(seed) | 1,
            closed: false,
        })
    }

    pub fn is_closed(&self) -> bool {
        self.closed
    }

    fn next_mask(&mut self) -> [u8; 4] {
        self.mask_state = self
            .mask_state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.mask_state >> 32) as u32).to_le_bytes()
    }

    fn queue_frame(&mut self, opcode: u8, payload: &[u8]) {
        if self.closed {
            return;
        }
        let needed = 14 + payload.len();
        if self.tx_buf.len().saturating_add(needed) > MAX_WS_TX_BUF {
            self.closed = true;
            return;
        }
        let len = payload.len();
        self.tx_buf.push_back(0x80 | (opcode & 0x0f));
        if len < 126 {
            self.tx_buf.push_back(0x80 | (len as u8));
        } else if len < 65536 {
            self.tx_buf.push_back(0x80 | 126);
            for b in (len as u16).to_be_bytes() {
                self.tx_buf.push_back(b);
            }
        } else {
            self.tx_buf.push_back(0x80 | 127);
            for b in (len as u64).to_be_bytes() {
                self.tx_buf.push_back(b);
            }
        }
        let mask = self.next_mask();
        for b in mask {
            self.tx_buf.push_back(b);
        }
        for (i, &b) in payload.iter().enumerate() {
            self.tx_buf.push_back(b ^ mask[i & 3]);
        }
    }

    pub fn send_binary(&mut self, payload: &[u8]) {
        self.queue_frame(0x02, payload);
        self.flush();
    }

    pub fn flush(&mut self) {
        if self.closed {
            return;
        }
        while !self.tx_buf.is_empty() {
            let (head, _) = self.tx_buf.as_slices();
            match self.stream.write(head) {
                Ok(0) => {
                    self.closed = true;
                    break;
                }
                Ok(n) => {
                    self.tx_buf.drain(..n);
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                Err(_) => {
                    self.closed = true;
                    break;
                }
            }
        }
    }

    pub fn poll_rx(&mut self) -> Vec<Vec<u8>> {
        if self.closed {
            return Vec::new();
        }
        let mut tmp = [0u8; 16_384];
        loop {
            if self.rx_buf.len() >= MAX_WS_RX_BUF {
                break;
            }
            match self.stream.read(&mut tmp) {
                Ok(0) => {
                    self.closed = true;
                    break;
                }
                Ok(n) => self.rx_buf.extend_from_slice(&tmp[..n]),
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                Err(_) => {
                    self.closed = true;
                    break;
                }
            }
        }

        let mut frames = Vec::new();
        while !self.closed && self.rx_buf.len() >= 2 {
            let b0 = self.rx_buf[0];
            let b1 = self.rx_buf[1];
            if (b0 & 0x70) != 0 {
                self.closed = true;
                break;
            }
            let fin = (b0 & 0x80) != 0;
            let opcode = b0 & 0x0f;
            let masked = (b1 & 0x80) != 0;
            let mut len = (b1 & 0x7f) as usize;
            let mut off = 2usize;

            if opcode >= 0x08 && (!fin || len > MAX_CONTROL_FRAME_BYTES) {
                self.closed = true;
                break;
            }

            if len == 126 {
                if self.rx_buf.len() < off + 2 {
                    break;
                }
                len = u16::from_be_bytes([self.rx_buf[off], self.rx_buf[off + 1]]) as usize;
                off += 2;
            } else if len == 127 {
                if self.rx_buf.len() < off + 8 {
                    break;
                }
                let big = u64::from_be_bytes(self.rx_buf[off..off + 8].try_into().unwrap());
                if big > MAX_WS_FRAME_BYTES as u64 {
                    self.closed = true;
                    break;
                }
                len = big as usize;
                off += 8;
            }

            if len > MAX_WS_FRAME_BYTES {
                self.closed = true;
                break;
            }
            let mask_len = if masked { 4 } else { 0 };
            if self.rx_buf.len() < off + mask_len + len {
                break;
            }
            let mask = if masked {
                let m = [
                    self.rx_buf[off],
                    self.rx_buf[off + 1],
                    self.rx_buf[off + 2],
                    self.rx_buf[off + 3],
                ];
                off += 4;
                Some(m)
            } else {
                None
            };

            let mut payload = self.rx_buf[off..off + len].to_vec();
            if let Some(m) = mask {
                for (i, b) in payload.iter_mut().enumerate() {
                    *b ^= m[i & 3];
                }
            }
            self.rx_buf.drain(..off + len);

            match opcode {
                0x08 => {
                    self.closed = true;
                    break;
                }
                0x09 => {
                    self.queue_frame(0x0a, &payload);
                    self.flush();
                }
                0x0a => {}
                0x00 => {
                    if self.frag_opcode == 0
                        || self.frag_buf.len().saturating_add(payload.len()) > MAX_WS_FRAME_BYTES
                    {
                        self.closed = true;
                        break;
                    }
                    self.frag_buf.extend_from_slice(&payload);
                    if fin {
                        let full = std::mem::take(&mut self.frag_buf);
                        let op = self.frag_opcode;
                        self.frag_opcode = 0;
                        if op == 0x02 {
                            frames.push(full);
                        }
                    }
                }
                0x02 => {
                    if self.frag_opcode != 0 {
                        self.closed = true;
                        break;
                    }
                    if fin {
                        frames.push(payload);
                    } else {
                        self.frag_opcode = 0x02;
                        self.frag_buf = payload;
                    }
                }
                0x01 => {
                    if self.frag_opcode != 0 {
                        self.closed = true;
                        break;
                    }
                    if !fin {
                        self.frag_opcode = 0x01;
                        self.frag_buf = payload;
                    }
                }
                _ => {
                    self.closed = true;
                    break;
                }
            }
        }
        frames
    }
}
