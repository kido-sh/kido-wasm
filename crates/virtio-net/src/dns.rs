use std::collections::HashMap;
use std::net::Ipv4Addr;

/// Hard cap on synthetic DNS entries to strictly bound guest-driven memory usage.
pub const MAX_DNS_ENTRIES: usize = 256;

/// RFC 2544 benchmark block (`198.18.0.0/15`): usable host indices `1..=131_070`.
const SYNTH_BASE_U32: u32 = 0xC612_0000; // 198.18.0.0
const SYNTH_USABLE_SPAN: u32 = 131_070; // 198.18.0.1 ..= 198.19.255.254

const MAX_DNS_QUERY_BYTES: usize = 512;
const MAX_DNS_NAME_LEN: usize = 253;
const MAX_DNS_LABELS: usize = 128;

const DNS_TYPE_A: u16 = 1;
const DNS_CLASS_IN: u16 = 1;
const DNS_RCODE_NOERROR: u16 = 0;
const DNS_RCODE_FORMERR: u16 = 1;
const DNS_RCODE_NXDOMAIN: u16 = 3;
const DNS_RCODE_NOTIMP: u16 = 4;

/// Returns true if `ip` lies in the RFC 2544 `198.18.0.0/15` synthetic DNS range.
#[inline]
pub fn is_synthetic_dns_ip(ip: Ipv4Addr) -> bool {
    let o = ip.octets();
    o[0] == 198 && (o[1] == 18 || o[1] == 19)
}

#[derive(Debug, Clone)]
struct DnsEntry {
    host: String,
    last_used: u64,
}

/// Synthetic local DNS responder with a deterministic `198.18.x.y` bounded LRU mapping.
pub struct SyntheticDns {
    by_host: HashMap<String, Ipv4Addr>,
    by_ip: HashMap<Ipv4Addr, DnsEntry>,
    seq: u64,
}

impl Default for SyntheticDns {
    fn default() -> Self {
        Self::new()
    }
}

impl SyntheticDns {
    pub fn new() -> Self {
        Self {
            by_host: HashMap::new(),
            by_ip: HashMap::new(),
            seq: 0,
        }
    }

    pub fn clear(&mut self) {
        self.by_host.clear();
        self.by_ip.clear();
        self.seq = 0;
    }

    pub fn len(&self) -> usize {
        self.by_ip.len()
    }

    pub fn is_empty(&self) -> bool {
        self.by_ip.is_empty()
    }

    /// Look up the original hostname mapped to a synthetic `198.18.x.y` IP, refreshing its LRU stamp.
    pub fn lookup_ip(&mut self, ip: Ipv4Addr) -> Option<String> {
        self.seq = self.seq.wrapping_add(1);
        let stamp = self.seq;
        let entry = self.by_ip.get_mut(&ip)?;
        entry.last_used = stamp;
        Some(entry.host.clone())
    }

    /// Map a normalized lowercase hostname deterministically into `198.18.0.1..=198.19.255.254`.
    pub fn resolve_or_insert(&mut self, normalized_host: &str) -> Ipv4Addr {
        self.seq = self.seq.wrapping_add(1);
        let stamp = self.seq;

        if let Some(&ip) = self.by_host.get(normalized_host) {
            if let Some(entry) = self.by_ip.get_mut(&ip) {
                entry.last_used = stamp;
                return ip;
            }
        }

        if self.by_ip.len() >= MAX_DNS_ENTRIES {
            self.evict_lru();
        }

        let ip = self.alloc_deterministic_ip(normalized_host);
        let host_owned = normalized_host.to_string();
        self.by_host.insert(host_owned.clone(), ip);
        self.by_ip.insert(
            ip,
            DnsEntry {
                host: host_owned,
                last_used: stamp,
            },
        );
        ip
    }

    fn evict_lru(&mut self) {
        if let Some((&oldest_ip, _)) = self.by_ip.iter().min_by_key(|(_, e)| e.last_used) {
            if let Some(removed) = self.by_ip.remove(&oldest_ip) {
                self.by_host.remove(&removed.host);
            }
        }
    }

    fn alloc_deterministic_ip(&self, host: &str) -> Ipv4Addr {
        let mut h: u32 = 0x811c_9dc5;
        for &b in host.as_bytes() {
            h ^= b as u32;
            h = h.wrapping_mul(0x0100_0193);
        }
        let start = h % SYNTH_USABLE_SPAN;
        for step in 0..SYNTH_USABLE_SPAN {
            let offset = ((start + step) % SYNTH_USABLE_SPAN) + 1;
            let candidate = Ipv4Addr::from(SYNTH_BASE_U32 + offset);
            if !self.by_ip.contains_key(&candidate) {
                return candidate;
            }
        }
        // Unreachable while MAX_DNS_ENTRIES < SYNTH_USABLE_SPAN.
        Ipv4Addr::from(SYNTH_BASE_U32 + 1)
    }

    /// Process a raw UDP DNS query payload and return a serialized DNS response packet.
    pub fn handle_query(&mut self, query: &[u8]) -> Option<Vec<u8>> {
        if query.len() < 12 || query.len() > MAX_DNS_QUERY_BYTES {
            return None;
        }
        let txid = [query[0], query[1]];
        let req_flags = u16::from_be_bytes([query[2], query[3]]);
        let qr = (req_flags >> 15) & 1;
        if qr != 0 {
            return None;
        }
        let opcode = (req_flags >> 11) & 0x0f;
        let rd = req_flags & 0x0100;
        let qdcount = u16::from_be_bytes([query[4], query[5]]);

        if opcode != 0 {
            return Some(build_empty_reply(txid, rd, DNS_RCODE_NOTIMP, &[]));
        }
        if qdcount == 0 {
            return Some(build_empty_reply(txid, rd, DNS_RCODE_FORMERR, &[]));
        }

        let Some((name, qtype, qclass, question_end)) = parse_question(query) else {
            return Some(build_empty_reply(txid, rd, DNS_RCODE_FORMERR, &[]));
        };
        let question_wire = &query[12..question_end];

        if qclass != DNS_CLASS_IN {
            return Some(build_empty_reply(
                txid,
                rd,
                DNS_RCODE_NOERROR,
                question_wire,
            ));
        }

        let normalized = match normalize_hostname(&name) {
            Some(h) => h,
            None => {
                return Some(build_empty_reply(
                    txid,
                    rd,
                    DNS_RCODE_NXDOMAIN,
                    question_wire,
                ));
            }
        };

        if qtype != DNS_TYPE_A {
            // Return clean NOERROR/NODATA for AAAA (28), HTTPS (65), SRV, etc. so Darwin
            // does not stall waiting on IPv6/HTTPS retries.
            return Some(build_empty_reply(
                txid,
                rd,
                DNS_RCODE_NOERROR,
                question_wire,
            ));
        }

        if normalized == "localhost" || normalized == "localhost.localdomain" {
            return Some(build_a_reply(
                txid,
                rd,
                question_wire,
                Ipv4Addr::LOCALHOST,
            ));
        }

        if normalized.parse::<Ipv4Addr>().is_ok() {
            return Some(build_empty_reply(
                txid,
                rd,
                DNS_RCODE_NXDOMAIN,
                question_wire,
            ));
        }

        let synth_ip = self.resolve_or_insert(&normalized);
        Some(build_a_reply(txid, rd, question_wire, synth_ip))
    }
}

fn parse_question(query: &[u8]) -> Option<(String, u16, u16, usize)> {
    let mut pos = 12usize;
    let mut labels = 0usize;
    let mut name = String::new();

    loop {
        if pos >= query.len() || labels >= MAX_DNS_LABELS {
            return None;
        }
        let len = query[pos] as usize;
        pos += 1;
        if len == 0 {
            break;
        }
        // Reject compression pointers and oversized labels in query section.
        if (len & 0xc0) != 0 || len > 63 {
            return None;
        }
        if pos + len > query.len() {
            return None;
        }
        if !name.is_empty() {
            name.push('.');
        }
        if name.len() + len > MAX_DNS_NAME_LEN {
            return None;
        }
        let label_bytes = &query[pos..pos + len];
        let label_str = std::str::from_utf8(label_bytes).ok()?;
        name.push_str(label_str);
        pos += len;
        labels += 1;
    }

    if pos + 4 > query.len() {
        return None;
    }
    let qtype = u16::from_be_bytes([query[pos], query[pos + 1]]);
    let qclass = u16::from_be_bytes([query[pos + 2], query[pos + 3]]);
    Some((name, qtype, qclass, pos + 4))
}

fn normalize_hostname(raw: &str) -> Option<String> {
    let trimmed = raw.strip_suffix('.').unwrap_or(raw);
    if trimmed.is_empty() || trimmed.len() > MAX_DNS_NAME_LEN {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    for label in lower.split('.') {
        if label.is_empty() || label.len() > 63 {
            return None;
        }
        let bytes = label.as_bytes();
        if bytes[0] == b'-' || bytes[bytes.len() - 1] == b'-' {
            return None;
        }
        if !bytes
            .iter()
            .all(|&b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_')
        {
            return None;
        }
    }
    Some(lower)
}

fn build_empty_reply(txid: [u8; 2], rd: u16, rcode: u16, question_wire: &[u8]) -> Vec<u8> {
    let qdcount: u16 = if question_wire.is_empty() { 0 } else { 1 };
    let flags: u16 = 0x8400 | rd | 0x0080 | (rcode & 0x000f); // QR=1 AA=1 RA=1
    let mut out = Vec::with_capacity(12 + question_wire.len());
    out.extend_from_slice(&txid);
    out.extend_from_slice(&flags.to_be_bytes());
    out.extend_from_slice(&qdcount.to_be_bytes());
    out.extend_from_slice(&0u16.to_be_bytes()); // ANCOUNT
    out.extend_from_slice(&0u16.to_be_bytes()); // NSCOUNT
    out.extend_from_slice(&0u16.to_be_bytes()); // ARCOUNT
    out.extend_from_slice(question_wire);
    out
}

fn build_a_reply(txid: [u8; 2], rd: u16, question_wire: &[u8], ip: Ipv4Addr) -> Vec<u8> {
    let flags: u16 = 0x8400 | rd | 0x0080 | DNS_RCODE_NOERROR;
    let mut out = Vec::with_capacity(12 + question_wire.len() + 16);
    out.extend_from_slice(&txid);
    out.extend_from_slice(&flags.to_be_bytes());
    out.extend_from_slice(&1u16.to_be_bytes()); // QDCOUNT
    out.extend_from_slice(&1u16.to_be_bytes()); // ANCOUNT
    out.extend_from_slice(&0u16.to_be_bytes()); // NSCOUNT
    out.extend_from_slice(&0u16.to_be_bytes()); // ARCOUNT
    out.extend_from_slice(question_wire);
    // Answer RR: pointer to offset 12 (QNAME), TYPE A, CLASS IN, TTL 60s, RDLENGTH 4, IPv4
    out.extend_from_slice(&[0xc0, 0x0c]);
    out.extend_from_slice(&DNS_TYPE_A.to_be_bytes());
    out.extend_from_slice(&DNS_CLASS_IN.to_be_bytes());
    out.extend_from_slice(&60u32.to_be_bytes());
    out.extend_from_slice(&4u16.to_be_bytes());
    out.extend_from_slice(&ip.octets());
    out
}
