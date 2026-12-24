use std::collections::{HashMap, VecDeque};
use std::net::Ipv4Addr;

use smoltcp::iface::{Config as IfaceConfig, Interface, SocketHandle, SocketSet};
use smoltcp::phy::{ChecksumCapabilities, Device, DeviceCapabilities, Medium, RxToken, TxToken};
use smoltcp::socket::tcp::{Socket as TcpSocket, SocketBuffer as TcpSocketBuffer, State};
use smoltcp::time::Instant as SmolInstant;
use smoltcp::wire::{
    ArpOperation, ArpPacket, ArpRepr, EthernetAddress, EthernetFrame, EthernetProtocol,
    EthernetRepr, HardwareAddress, IpAddress, IpCidr, IpEndpoint, IpProtocol, Ipv4Address,
    Ipv4Packet, Ipv4Repr, TcpControl, TcpPacket, TcpRepr, UdpPacket, UdpRepr,
};

use crate::dhcp::build_dhcp_reply;
use crate::dns::{is_synthetic_dns_ip, SyntheticDns};
use crate::wisp::{
    decode_packet, encode_close, encode_connect, encode_data, WispPacket, WispTransport,
    WISP_CLOSE_CLIENT_ERROR, WISP_CLOSE_VOLUNTARY, WISP_STREAM_TCP,
};

pub const DEFAULT_GUEST_MAC: [u8; 6] = [0x02, 0xdc, 0x72, 0x00, 0x00, 0x01];
pub const ROUTER_MAC: [u8; 6] = [0x52, 0x55, 0x0a, 0x00, 0x02, 0x02];

pub const GUEST_IP: Ipv4Addr = Ipv4Addr::new(10, 0, 2, 15);
pub const GATEWAY_IP: Ipv4Addr = Ipv4Addr::new(10, 0, 2, 2);
pub const DNS_IP: Ipv4Addr = Ipv4Addr::new(10, 0, 2, 3);
pub const LOCAL_MIRROR_IP: Ipv4Addr = GATEWAY_IP;
pub const LOCAL_MIRROR_PORT: u16 = 8080;

pub const MAX_FRAME_LEN: usize = 1514;
pub const MAX_TCP_SESSIONS: usize = 16;
const TCP_SOCKET_BUF_SIZE: usize = 32 * 1024;
const MAX_STREAM_TX_QUEUE: usize = 64 * 1024;
const MAX_STREAM_RX_QUEUE: usize = 256 * 1024;
const WISP_DATA_CHUNK_SIZE: usize = 1400;
const MAX_WISP_TX_FRAMES: usize = 256;
const WISP_CONTROL_HEADROOM: usize = 32;
const MAX_PHY_INGRESS_FRAMES: usize = 256;
const MAX_PHY_EGRESS_FRAMES: usize = 256;
const MAX_WISP_CREDITS: u32 = 4096;

const TCP_LISTEN_TIMEOUT_MS: i64 = 10_000;
const TCP_TIME_WAIT_MS: i64 = 2_000;
const TCP_HANDSHAKE_WAIT_MS: i64 = 15_000;

fn smol_ipv4(ip: Ipv4Addr) -> Ipv4Address {
    let o = ip.octets();
    Ipv4Address::new(o[0], o[1], o[2], o[3])
}

fn std_ipv4(ip: Ipv4Address) -> Ipv4Addr {
    let o = ip.octets();
    Ipv4Addr::new(o[0], o[1], o[2], o[3])
}

/// Returns true if `(ip, port)` is the virtual host-local kl mirror endpoint (`10.0.2.2:8080`).
#[inline]
pub fn is_local_mirror_endpoint(ip: Ipv4Addr, port: u16) -> bool {
    ip == LOCAL_MIRROR_IP && port == LOCAL_MIRROR_PORT
}

/// Block locally-scoped/non-routable guest outbound IPs before reaching Wisp.
pub fn is_blocked_guest_outbound_ip(ip: Ipv4Addr) -> bool {
    let o = ip.octets();
    ip.is_loopback()
        || ip.is_unspecified()
        || o[0] == 0
        || o[0] >= 240
        || ip.is_link_local()
        || ip.is_multicast()
        || ip.is_broadcast()
        || (o[0] == 10 && o[1] == 0 && o[2] == 2)
}

struct VirtioPhy {
    ingress: VecDeque<Vec<u8>>,
    egress: VecDeque<Vec<u8>>,
}

impl VirtioPhy {
    fn new() -> Self {
        Self {
            ingress: VecDeque::with_capacity(64),
            egress: VecDeque::with_capacity(64),
        }
    }

    fn push_ingress(&mut self, frame: Vec<u8>) {
        if self.ingress.len() >= MAX_PHY_INGRESS_FRAMES {
            self.ingress.pop_front();
        }
        self.ingress.push_back(frame);
    }

    fn push_egress(&mut self, frame: Vec<u8>) {
        if self.egress.len() >= MAX_PHY_EGRESS_FRAMES {
            self.egress.pop_front();
        }
        self.egress.push_back(frame);
    }
}

struct PhyRxToken {
    frame: Vec<u8>,
}

impl RxToken for PhyRxToken {
    fn consume<R, F>(self, f: F) -> R
    where
        F: FnOnce(&[u8]) -> R,
    {
        f(&self.frame)
    }
}

struct PhyTxToken<'a> {
    egress: &'a mut VecDeque<Vec<u8>>,
}

impl<'a> TxToken for PhyTxToken<'a> {
    fn consume<R, F>(self, len: usize, f: F) -> R
    where
        F: FnOnce(&mut [u8]) -> R,
    {
        let mut buf = vec![0u8; len];
        let res = f(&mut buf);
        if self.egress.len() >= MAX_PHY_EGRESS_FRAMES {
            self.egress.pop_front();
        }
        self.egress.push_back(buf);
        res
    }
}

impl Device for VirtioPhy {
    type RxToken<'a> = PhyRxToken;
    type TxToken<'a> = PhyTxToken<'a>;

    fn receive(&mut self, _timestamp: SmolInstant) -> Option<(Self::RxToken<'_>, Self::TxToken<'_>)> {
        let frame = self.ingress.pop_front()?;
        Some((
            PhyRxToken { frame },
            PhyTxToken {
                egress: &mut self.egress,
            },
        ))
    }

    fn transmit(&mut self, _timestamp: SmolInstant) -> Option<Self::TxToken<'_>> {
        Some(PhyTxToken {
            egress: &mut self.egress,
        })
    }

    fn capabilities(&self) -> DeviceCapabilities {
        let mut caps = DeviceCapabilities::default();
        caps.medium = Medium::Ethernet;
        caps.max_transmission_unit = MAX_FRAME_LEN;
        caps.checksum = ChecksumCapabilities::default();
        caps
    }
}

struct TcpProxySession {
    stream_id: u32,
    handle: SocketHandle,
    tuple: (Ipv4Addr, u16, Ipv4Addr, u16),
    target_host: String,
    target_port: u16,
    connect_sent: bool,
    send_credits: u32,
    pending_to_wisp: VecDeque<u8>,
    pending_from_wisp: VecDeque<u8>,
    wisp_closed: bool,
    wisp_close_sent: bool,
    created_ms: i64,
    time_wait_since_ms: Option<i64>,
}

/// Pure-Rust `smoltcp` + DHCP + Synthetic DNS + Wisp v1 TCP proxy engine.
pub struct NetStack {
    guest_mac: [u8; 6],
    phy: VirtioPhy,
    iface: Interface,
    sockets: SocketSet<'static>,
    dns: SyntheticDns,
    tcp_sessions: HashMap<u32, TcpProxySession>,
    next_stream_id: u32,
    wisp_connected: bool,
    wisp_handshake_done: bool,
    initial_stream_credits: u32,
    wisp_tx: VecDeque<Vec<u8>>,
    now_ms: i64,
    ip_id: u16,
}

impl NetStack {
    pub fn new(guest_mac: [u8; 6]) -> Self {
        let mut phy = VirtioPhy::new();
        let mut cfg = IfaceConfig::new(HardwareAddress::Ethernet(EthernetAddress(ROUTER_MAC)));
        cfg.random_seed = derive_seed(guest_mac);
        let mut iface = Interface::new(cfg, &mut phy, SmolInstant::from_millis(0));
        iface.update_ip_addrs(|addrs| {
            let _ = addrs.push(IpCidr::new(IpAddress::Ipv4(smol_ipv4(GATEWAY_IP)), 24));
            let _ = addrs.push(IpCidr::new(IpAddress::Ipv4(smol_ipv4(DNS_IP)), 24));
        });
        let _ = iface
            .routes_mut()
            .add_default_ipv4_route(smol_ipv4(GATEWAY_IP));
        iface.set_any_ip(true);

        let mut stack = Self {
            guest_mac,
            phy,
            iface,
            sockets: SocketSet::new(vec![]),
            dns: SyntheticDns::new(),
            tcp_sessions: HashMap::new(),
            next_stream_id: 1,
            wisp_connected: false,
            wisp_handshake_done: false,
            initial_stream_credits: 0,
            wisp_tx: VecDeque::with_capacity(64),
            now_ms: 0,
            ip_id: 1,
        };
        stack.seed_guest_neighbor(GUEST_IP);
        stack
    }

    pub fn guest_mac(&self) -> [u8; 6] {
        self.guest_mac
    }

    pub fn active_tcp_count(&self) -> usize {
        self.tcp_sessions.len()
    }

    pub fn dns_cache_len(&self) -> usize {
        self.dns.len()
    }

    pub fn stream_rx_room(&self, stream_id: u32) -> Option<usize> {
        let sess = self.tcp_sessions.get(&stream_id)?;
        if sess.wisp_closed {
            return None;
        }
        Some(MAX_STREAM_RX_QUEUE.saturating_sub(sess.pending_from_wisp.len()))
    }

    pub fn reset(&mut self) {
        let mut closes = Vec::new();
        for (_, sess) in self.tcp_sessions.drain() {
            if sess.connect_sent && !sess.wisp_close_sent && self.wisp_connected {
                closes.push(encode_close(sess.stream_id, WISP_CLOSE_VOLUNTARY));
            }
            self.sockets.get_mut::<TcpSocket>(sess.handle).abort();
            self.sockets.remove(sess.handle);
        }
        for frame in closes {
            self.push_wisp_tx(frame);
        }
        self.phy.ingress.clear();
        self.phy.egress.clear();
        self.dns.clear();
        self.seed_guest_neighbor(GUEST_IP);
    }

    fn seed_guest_neighbor(&mut self, guest_ip: Ipv4Addr) {
        let arp_repr = ArpRepr::EthernetIpv4 {
            operation: ArpOperation::Reply,
            source_hardware_addr: EthernetAddress(self.guest_mac),
            source_protocol_addr: smol_ipv4(guest_ip),
            target_hardware_addr: EthernetAddress(ROUTER_MAC),
            target_protocol_addr: smol_ipv4(GATEWAY_IP),
        };
        let mut frame = vec![0u8; 14 + arp_repr.buffer_len()];
        let mut eth = EthernetFrame::new_unchecked(&mut frame);
        EthernetRepr {
            src_addr: EthernetAddress(self.guest_mac),
            dst_addr: EthernetAddress(ROUTER_MAC),
            ethertype: EthernetProtocol::Arp,
        }
        .emit(&mut eth);
        arp_repr.emit(&mut ArpPacket::new_unchecked(eth.payload_mut()));
        self.phy.push_ingress(frame);
        let now = SmolInstant::from_millis(self.now_ms);
        self.iface.poll(now, &mut self.phy, &mut self.sockets);
    }

    fn alloc_stream_id(&mut self) -> u32 {
        loop {
            let id = self.next_stream_id;
            self.next_stream_id = self.next_stream_id.wrapping_add(1);
            if self.next_stream_id == 0 {
                self.next_stream_id = 1;
            }
            if id != 0 && !self.tcp_sessions.contains_key(&id) {
                return id;
            }
        }
    }

    fn push_wisp_tx(&mut self, frame: Vec<u8>) {
        // Never silently drop queued CONNECT/DATA/CLOSE frames via pop_front().
        // Control headroom guarantees CONNECT/CLOSE fit while DATA backs off below the cap.
        if self.wisp_tx.len() < MAX_WISP_TX_FRAMES {
            self.wisp_tx.push_back(frame);
        }
    }

    pub fn poll(&mut self, now_ms: u64) {
        let clamped = i64::try_from(now_ms).unwrap_or(i64::MAX);
        if clamped > self.now_ms {
            self.now_ms = clamped;
        }
        let now = SmolInstant::from_millis(self.now_ms);
        self.iface.poll(now, &mut self.phy, &mut self.sockets);
        self.pump_tcp_sessions();
        self.iface.poll(now, &mut self.phy, &mut self.sockets);
    }

    pub fn pop_egress_frame(&mut self) -> Option<Vec<u8>> {
        self.phy.egress.pop_front()
    }

    pub fn has_egress_frame(&self) -> bool {
        !self.phy.egress.is_empty()
    }

    pub fn has_wisp_tx(&self) -> bool {
        !self.wisp_tx.is_empty()
    }

    /// Process an Ethernet frame transmitted by the guest OS.
    pub fn ingest_guest_frame(&mut self, frame: Vec<u8>) {
        let Ok(eth) = EthernetFrame::new_checked(&frame) else {
            return;
        };
        let src_mac = eth.src_addr().0;
        if src_mac != [0; 6] && (src_mac[0] & 1) == 0 && src_mac != ROUTER_MAC {
            self.guest_mac = src_mac;
        }

        match eth.ethertype() {
            EthernetProtocol::Arp => {
                if let Ok(arp_pkt) = ArpPacket::new_checked(eth.payload()) {
                    if let Ok(ArpRepr::EthernetIpv4 {
                        operation: ArpOperation::Request,
                        target_protocol_addr,
                        ..
                    }) = ArpRepr::parse(&arp_pkt)
                    {
                        let target = std_ipv4(target_protocol_addr);
                        if target != GATEWAY_IP && target != DNS_IP {
                            return;
                        }
                    }
                }
                self.phy.push_ingress(frame);
            }
            EthernetProtocol::Ipv4 => {
                let Ok(ip) = Ipv4Packet::new_checked(eth.payload()) else {
                    return;
                };
                if ip.more_frags() || ip.frag_offset() != 0 || !ip.verify_checksum() {
                    return;
                }
                let src_ip = std_ipv4(ip.src_addr());
                let dst_ip = std_ipv4(ip.dst_addr());

                match ip.next_header() {
                    IpProtocol::Udp => {
                        if let Ok(udp) = UdpPacket::new_checked(ip.payload()) {
                            let src_port = udp.src_port();
                            let dst_port = udp.dst_port();
                            let payload = udp.payload().to_vec();
                            self.handle_guest_udp(src_ip, src_port, dst_ip, dst_port, &payload);
                        }
                    }
                    IpProtocol::Icmp => {
                        if dst_ip == GATEWAY_IP || dst_ip == DNS_IP {
                            self.phy.push_ingress(frame);
                        }
                    }
                    IpProtocol::Tcp => {
                        let Ok(tcp) = TcpPacket::new_checked(ip.payload()) else {
                            return;
                        };
                        if !tcp.verify_checksum(
                            &IpAddress::Ipv4(ip.src_addr()),
                            &IpAddress::Ipv4(ip.dst_addr()),
                        ) {
                            return;
                        }
                        if tcp.syn() && !tcp.ack() {
                            self.handle_guest_tcp_syn(
                                src_ip,
                                tcp.src_port(),
                                dst_ip,
                                tcp.dst_port(),
                                tcp.seq_number().0,
                                frame,
                            );
                        } else {
                            self.phy.push_ingress(frame);
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }

        let now = SmolInstant::from_millis(self.now_ms);
        self.iface.poll(now, &mut self.phy, &mut self.sockets);
        self.pump_tcp_sessions();
        self.iface.poll(now, &mut self.phy, &mut self.sockets);
    }

    fn handle_guest_udp(
        &mut self,
        src_ip: Ipv4Addr,
        src_port: u16,
        dst_ip: Ipv4Addr,
        dst_port: u16,
        payload: &[u8],
    ) {
        if src_port == 68 && dst_port == 67 {
            if let Some((reply_dst_ip, reply_dst_mac, reply)) = build_dhcp_reply(payload) {
                self.emit_udp_frame_to(
                    GATEWAY_IP,
                    67,
                    reply_dst_ip,
                    68,
                    reply_dst_mac,
                    &reply,
                );
            }
            return;
        }

        if dst_ip == DNS_IP && dst_port == 53 && !src_ip.is_unspecified() {
            if let Some(reply) = self.dns.handle_query(payload) {
                self.emit_udp_frame_to(DNS_IP, 53, src_ip, src_port, self.guest_mac, &reply);
            }
        }
    }

    fn handle_guest_tcp_syn(
        &mut self,
        src_ip: Ipv4Addr,
        src_port: u16,
        dst_ip: Ipv4Addr,
        dst_port: u16,
        seq: i32,
        syn_frame: Vec<u8>,
    ) {
        let rst_ack = seq.wrapping_add(1);

        // Retransmitted SYN for an already-tracked flow: forward to smoltcp.
        if self
            .tcp_sessions
            .values()
            .any(|s| s.tuple == (src_ip, src_port, dst_ip, dst_port))
        {
            self.phy.push_ingress(syn_frame);
            return;
        }

        if !self.wisp_connected || dst_port == 0 || src_ip.is_unspecified() {
            self.emit_tcp_rst(dst_ip, dst_port, src_ip, src_port, rst_ack);
            return;
        }

        let target_host = if is_synthetic_dns_ip(dst_ip) {
            match self.dns.lookup_ip(dst_ip) {
                Some(h) => h,
                None => {
                    self.emit_tcp_rst(dst_ip, dst_port, src_ip, src_port, rst_ack);
                    return;
                }
            }
        } else if is_local_mirror_endpoint(dst_ip, dst_port) {
            dst_ip.to_string()
        } else if is_blocked_guest_outbound_ip(dst_ip) {
            self.emit_tcp_rst(dst_ip, dst_port, src_ip, src_port, rst_ack);
            return;
        } else {
            dst_ip.to_string()
        };

        if self.tcp_sessions.len() >= MAX_TCP_SESSIONS {
            self.emit_tcp_rst(dst_ip, dst_port, src_ip, src_port, rst_ack);
            return;
        }

        let mut sock = Self::new_smol_tcp_socket();
        let listen_ep = IpEndpoint::new(IpAddress::Ipv4(smol_ipv4(dst_ip)), dst_port);
        if sock.listen(listen_ep).is_err() {
            self.emit_tcp_rst(dst_ip, dst_port, src_ip, src_port, rst_ack);
            return;
        }

        let handle = self.sockets.add(sock);
        self.phy.push_ingress(syn_frame);
        let now = SmolInstant::from_millis(self.now_ms);
        self.iface.poll(now, &mut self.phy, &mut self.sockets);

        if self.sockets.get::<TcpSocket>(handle).state() == State::Listen {
            self.sockets.get_mut::<TcpSocket>(handle).abort();
            self.sockets.remove(handle);
            self.emit_tcp_rst(dst_ip, dst_port, src_ip, src_port, rst_ack);
            return;
        }

        let stream_id = self.alloc_stream_id();
        let (connect_sent, send_credits) = if self.wisp_handshake_done {
            self.push_wisp_tx(encode_connect(
                stream_id,
                WISP_STREAM_TCP,
                dst_port,
                &target_host,
            ));
            (true, self.initial_stream_credits)
        } else {
            (false, 0)
        };

        self.tcp_sessions.insert(
            stream_id,
            TcpProxySession {
                stream_id,
                handle,
                tuple: (src_ip, src_port, dst_ip, dst_port),
                target_host,
                target_port: dst_port,
                connect_sent,
                send_credits,
                pending_to_wisp: VecDeque::new(),
                pending_from_wisp: VecDeque::new(),
                wisp_closed: false,
                wisp_close_sent: false,
                created_ms: self.now_ms,
                time_wait_since_ms: None,
            },
        );
    }

    fn new_smol_tcp_socket() -> TcpSocket<'static> {
        let mut sock = TcpSocket::new(
            TcpSocketBuffer::new(vec![0u8; TCP_SOCKET_BUF_SIZE]),
            TcpSocketBuffer::new(vec![0u8; TCP_SOCKET_BUF_SIZE]),
        );
        sock.set_nagle_enabled(false);
        sock.set_ack_delay(None);
        sock.set_keep_alive(Some(smoltcp::time::Duration::from_secs(30)));
        sock.set_timeout(Some(smoltcp::time::Duration::from_secs(120)));
        sock
    }

    fn pump_tcp_sessions(&mut self) {
        let ids: Vec<u32> = self.tcp_sessions.keys().copied().collect();
        let mut dead = Vec::new();
        let mut out_wisp = Vec::new();
        let mut rx_buf = [0u8; 4096];

        for id in ids {
            let Some(sess) = self.tcp_sessions.get_mut(&id) else {
                continue;
            };
            let sock = self.sockets.get_mut::<TcpSocket>(sess.handle);
            let state = sock.state();

            if !sess.connect_sent && self.wisp_handshake_done && self.wisp_connected {
                out_wisp.push(encode_connect(
                    sess.stream_id,
                    WISP_STREAM_TCP,
                    sess.target_port,
                    &sess.target_host,
                ));
                sess.connect_sent = true;
                sess.send_credits = self.initial_stream_credits;
            }

            // Timeout sessions stuck waiting for initial Wisp CONTINUE(0) handshake.
            if !sess.connect_sent && self.now_ms.saturating_sub(sess.created_ms) >= TCP_HANDSHAKE_WAIT_MS {
                sock.abort();
                dead.push(id);
                continue;
            }

            if state == State::Listen {
                if self.now_ms.saturating_sub(sess.created_ms) >= TCP_LISTEN_TIMEOUT_MS {
                    sock.abort();
                    dead.push(id);
                }
                continue;
            }

            // Drain guest -> Wisp bytes into bounded TX ring.
            while !sess.wisp_closed
                && sess.pending_to_wisp.len() < MAX_STREAM_TX_QUEUE
                && sock.can_recv()
            {
                let room = MAX_STREAM_TX_QUEUE - sess.pending_to_wisp.len();
                let want = room.min(rx_buf.len());
                match sock.recv_slice(&mut rx_buf[..want]) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => sess.pending_to_wisp.extend(&rx_buf[..n]),
                }
            }

            // Emit Wisp DATA frames while stream has flow-control credits, preserving
            // queue headroom for CONNECT/CLOSE control frames.
            while sess.connect_sent
                && !sess.wisp_closed
                && sess.send_credits > 0
                && !sess.pending_to_wisp.is_empty()
                && self.wisp_tx.len() + out_wisp.len() < MAX_WISP_TX_FRAMES - WISP_CONTROL_HEADROOM
            {
                let n = sess.pending_to_wisp.len().min(WISP_DATA_CHUNK_SIZE);
                let chunk: Vec<u8> = sess.pending_to_wisp.drain(..n).collect();
                out_wisp.push(encode_data(sess.stream_id, &chunk));
                sess.send_credits -= 1;
            }

            // Drain Wisp -> guest bytes into smoltcp TX buffer.
            while !sess.pending_from_wisp.is_empty() && sock.can_send() {
                let (head, _) = sess.pending_from_wisp.as_slices();
                if head.is_empty() {
                    break;
                }
                match sock.send_slice(head) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        sess.pending_from_wisp.drain(..n);
                    }
                }
            }

            // If Wisp peer closed cleanly and all buffered downlink bytes have been sent to guest, send TCP FIN.
            if sess.wisp_closed
                && sess.pending_from_wisp.is_empty()
                && sock.send_queue() == 0
                && matches!(sock.state(), State::Established | State::CloseWait)
            {
                sock.close();
            }

            let state = sock.state();
            if state == State::Closed {
                if sess.connect_sent && !sess.wisp_closed && !sess.wisp_close_sent {
                    out_wisp.push(encode_close(sess.stream_id, WISP_CLOSE_VOLUNTARY));
                    sess.wisp_close_sent = true;
                }
                dead.push(id);
                continue;
            }

            if state == State::TimeWait {
                let since = *sess.time_wait_since_ms.get_or_insert(self.now_ms);
                if self.now_ms.saturating_sub(since) >= TCP_TIME_WAIT_MS {
                    if sess.connect_sent && !sess.wisp_closed && !sess.wisp_close_sent {
                        out_wisp.push(encode_close(sess.stream_id, WISP_CLOSE_VOLUNTARY));
                        sess.wisp_close_sent = true;
                    }
                    sock.abort();
                    dead.push(id);
                }
            }
        }

        for frame in out_wisp {
            self.push_wisp_tx(frame);
        }
        if !dead.is_empty() {
            let now = SmolInstant::from_millis(self.now_ms);
            self.iface.poll(now, &mut self.phy, &mut self.sockets);
            for id in dead {
                if let Some(sess) = self.tcp_sessions.remove(&id) {
                    self.sockets.remove(sess.handle);
                }
            }
        }
    }

    fn handle_wisp_rx(&mut self, frame: &[u8]) {
        let Ok(pkt) = decode_packet(frame) else {
            return;
        };

        match pkt {
            WispPacket::Continue {
                stream_id: 0,
                buffer_remaining,
            } => {
                self.wisp_connected = true;
                self.wisp_handshake_done = true;
                self.initial_stream_credits = buffer_remaining.clamp(1, MAX_WISP_CREDITS);
                self.pump_tcp_sessions();
            }
            WispPacket::Continue {
                stream_id,
                buffer_remaining,
            } => {
                if let Some(sess) = self.tcp_sessions.get_mut(&stream_id) {
                    sess.send_credits = buffer_remaining.min(MAX_WISP_CREDITS);
                }
                self.pump_tcp_sessions();
            }
            WispPacket::Data { stream_id, payload } => {
                if payload.is_empty() {
                    return;
                }
                let mut overflow = false;
                if let Some(sess) = self.tcp_sessions.get_mut(&stream_id) {
                    if sess.wisp_closed {
                        return;
                    }
                    if sess.pending_from_wisp.len().saturating_add(payload.len())
                        > MAX_STREAM_RX_QUEUE
                    {
                        overflow = true;
                    } else {
                        sess.pending_from_wisp.extend(payload);
                    }
                }
                if overflow {
                    if let Some(sess) = self.tcp_sessions.remove(&stream_id) {
                        self.sockets.get_mut::<TcpSocket>(sess.handle).abort();
                        let now = SmolInstant::from_millis(self.now_ms);
                        self.iface.poll(now, &mut self.phy, &mut self.sockets);
                        self.sockets.remove(sess.handle);
                        if !sess.wisp_close_sent {
                            self.push_wisp_tx(encode_close(stream_id, WISP_CLOSE_CLIENT_ERROR));
                        }
                    }
                }
                let now = SmolInstant::from_millis(self.now_ms);
                self.pump_tcp_sessions();
                self.iface.poll(now, &mut self.phy, &mut self.sockets);
            }
            WispPacket::Close { stream_id, reason } => {
                let mut abort_now = false;
                if let Some(sess) = self.tcp_sessions.get_mut(&stream_id) {
                    sess.wisp_closed = true;
                    sess.wisp_close_sent = true;
                    // On error close (refused/blocked/unreachable/timeout) with no buffered data,
                    // abort immediately so the guest gets an instant TCP RST.
                    if reason != WISP_CLOSE_VOLUNTARY && sess.pending_from_wisp.is_empty() {
                        abort_now = true;
                    }
                }
                let now = SmolInstant::from_millis(self.now_ms);
                if abort_now {
                    if let Some(sess) = self.tcp_sessions.remove(&stream_id) {
                        self.sockets.get_mut::<TcpSocket>(sess.handle).abort();
                        self.iface.poll(now, &mut self.phy, &mut self.sockets);
                        self.sockets.remove(sess.handle);
                    }
                }
                self.pump_tcp_sessions();
                self.iface.poll(now, &mut self.phy, &mut self.sockets);
            }
            WispPacket::Connect { .. } => {
                // Client ignores server-sent CONNECT frames.
            }
        }
    }

    fn next_ip_id(&mut self) -> u16 {
        let id = self.ip_id;
        self.ip_id = self.ip_id.wrapping_add(1);
        id
    }

    fn emit_udp_frame_to(
        &mut self,
        src_ip: Ipv4Addr,
        src_port: u16,
        dst_ip: Ipv4Addr,
        dst_port: u16,
        dst_mac: [u8; 6],
        payload: &[u8],
    ) {
        let udp_repr = UdpRepr { src_port, dst_port };
        let ip_repr = Ipv4Repr {
            src_addr: smol_ipv4(src_ip),
            dst_addr: smol_ipv4(dst_ip),
            next_header: IpProtocol::Udp,
            payload_len: udp_repr.header_len() + payload.len(),
            hop_limit: 64,
        };
        let eth_repr = EthernetRepr {
            src_addr: EthernetAddress(ROUTER_MAC),
            dst_addr: EthernetAddress(dst_mac),
            ethertype: EthernetProtocol::Ipv4,
        };
        let total =
            eth_repr.buffer_len() + ip_repr.buffer_len() + udp_repr.header_len() + payload.len();
        if total > MAX_FRAME_LEN {
            return;
        }
        let ip_id = self.next_ip_id();
        let mut buf = vec![0u8; total];
        let mut eth = EthernetFrame::new_unchecked(&mut buf);
        eth_repr.emit(&mut eth);
        let mut ip = Ipv4Packet::new_unchecked(eth.payload_mut());
        ip_repr.emit(&mut ip, &ChecksumCapabilities::default());
        ip.set_ident(ip_id);
        ip.fill_checksum();
        let mut udp = UdpPacket::new_unchecked(ip.payload_mut());
        udp_repr.emit(
            &mut udp,
            &IpAddress::Ipv4(ip_repr.src_addr),
            &IpAddress::Ipv4(ip_repr.dst_addr),
            payload.len(),
            |p| p.copy_from_slice(payload),
            &ChecksumCapabilities::default(),
        );
        self.phy.push_egress(buf);
    }

    fn emit_tcp_rst(
        &mut self,
        src_ip: Ipv4Addr,
        src_port: u16,
        dst_ip: Ipv4Addr,
        dst_port: u16,
        ack_num: i32,
    ) {
        let tcp_repr = TcpRepr {
            src_port,
            dst_port,
            control: TcpControl::Rst,
            seq_number: smoltcp::wire::TcpSeqNumber(0),
            ack_number: Some(smoltcp::wire::TcpSeqNumber(ack_num)),
            window_len: 0,
            window_scale: None,
            max_seg_size: None,
            sack_permitted: false,
            sack_ranges: [None, None, None],
            timestamp: None,
            payload: &[],
        };
        let ip_repr = Ipv4Repr {
            src_addr: smol_ipv4(src_ip),
            dst_addr: smol_ipv4(dst_ip),
            next_header: IpProtocol::Tcp,
            payload_len: tcp_repr.buffer_len(),
            hop_limit: 64,
        };
        let eth_repr = EthernetRepr {
            src_addr: EthernetAddress(ROUTER_MAC),
            dst_addr: EthernetAddress(self.guest_mac),
            ethertype: EthernetProtocol::Ipv4,
        };
        let total = eth_repr.buffer_len() + ip_repr.buffer_len() + tcp_repr.buffer_len();
        let ip_id = self.next_ip_id();
        let mut buf = vec![0u8; total];
        let mut eth = EthernetFrame::new_unchecked(&mut buf);
        eth_repr.emit(&mut eth);
        let mut ip = Ipv4Packet::new_unchecked(eth.payload_mut());
        ip_repr.emit(&mut ip, &ChecksumCapabilities::default());
        ip.set_ident(ip_id);
        ip.fill_checksum();
        let mut tcp = TcpPacket::new_unchecked(ip.payload_mut());
        tcp_repr.emit(
            &mut tcp,
            &IpAddress::Ipv4(ip_repr.src_addr),
            &IpAddress::Ipv4(ip_repr.dst_addr),
            &ChecksumCapabilities::default(),
        );
        self.phy.push_egress(buf);
    }
}

impl WispTransport for NetStack {
    fn is_wisp_connected(&self) -> bool {
        self.wisp_connected
    }

    fn set_wisp_connected(&mut self, connected: bool) {
        if connected {
            self.wisp_connected = true;
            // Wait for server's initial CONTINUE(stream_id = 0) before sending CONNECTs.
            self.wisp_handshake_done = false;
            self.initial_stream_credits = 0;
        } else {
            self.wisp_connected = false;
            self.wisp_handshake_done = false;
            self.initial_stream_credits = 0;
            self.wisp_tx.clear();
            let handles: Vec<SocketHandle> = self
                .tcp_sessions
                .drain()
                .map(|(_, sess)| {
                    self.sockets.get_mut::<TcpSocket>(sess.handle).abort();
                    sess.handle
                })
                .collect();
            let now = SmolInstant::from_millis(self.now_ms);
            self.iface.poll(now, &mut self.phy, &mut self.sockets);
            for handle in handles {
                self.sockets.remove(handle);
            }
        }
    }

    fn drain_wisp_tx_frames(&mut self) -> Vec<Vec<u8>> {
        self.wisp_tx.drain(..).collect()
    }

    fn pop_wisp_tx_frame(&mut self) -> Option<Vec<u8>> {
        self.wisp_tx.pop_front()
    }

    fn push_wisp_rx_frame(&mut self, frame: &[u8]) {
        self.handle_wisp_rx(frame);
    }
}

fn derive_seed(mac: [u8; 6]) -> u64 {
    let mut s: u64 = 0x9e37_79b9_7f4a_7c15;
    for &b in &mac {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(b as u64);
    }
    s
}
