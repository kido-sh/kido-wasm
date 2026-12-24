use std::net::Ipv4Addr;

use kido_devices::memory::{GuestRam, RAM_BASE};
use kido_devices::virtio::queue::{VirtQueue, VRING_DESC_F_WRITE};
use kido_devices::virtio::{VirtioDevice, VirtioNetSnapshot};
use smoltcp::phy::ChecksumCapabilities;
use smoltcp::wire::{
    ArpOperation, ArpPacket, ArpRepr, EthernetAddress, EthernetFrame, EthernetProtocol,
    EthernetRepr, Icmpv4Packet, Icmpv4Repr, IpAddress, IpProtocol, Ipv4Address, Ipv4Packet,
    Ipv4Repr, TcpControl, TcpPacket, TcpRepr, TcpSeqNumber, UdpPacket, UdpRepr,
};

use crate::dns::{is_synthetic_dns_ip, SyntheticDns, MAX_DNS_ENTRIES};
use crate::stack::{
    NetStack, DEFAULT_GUEST_MAC, DNS_IP, GATEWAY_IP, GUEST_IP, LOCAL_MIRROR_IP, LOCAL_MIRROR_PORT,
    MAX_TCP_SESSIONS, ROUTER_MAC,
};
use crate::wisp::{
    decode_packet, encode_close, encode_connect, encode_continue, encode_data, WispDecodeError,
    WispPacket, WispTransport, WISP_CLOSE_REFUSED, WISP_CLOSE_VOLUNTARY, WISP_STREAM_TCP,
};
use crate::{VirtioNet, VIRTIO_NET_HDR_LEN, VIRTIO_NET_MAX_FRAME};

fn smol_ip(ip: Ipv4Addr) -> Ipv4Address {
    let o = ip.octets();
    Ipv4Address::new(o[0], o[1], o[2], o[3])
}

fn build_udp_eth(
    src_mac: [u8; 6],
    dst_mac: [u8; 6],
    src_ip: Ipv4Addr,
    src_port: u16,
    dst_ip: Ipv4Addr,
    dst_port: u16,
    payload: &[u8],
) -> Vec<u8> {
    let udp_repr = UdpRepr { src_port, dst_port };
    let ip_repr = Ipv4Repr {
        src_addr: smol_ip(src_ip),
        dst_addr: smol_ip(dst_ip),
        next_header: IpProtocol::Udp,
        payload_len: udp_repr.header_len() + payload.len(),
        hop_limit: 64,
    };
    let eth_repr = EthernetRepr {
        src_addr: EthernetAddress(src_mac),
        dst_addr: EthernetAddress(dst_mac),
        ethertype: EthernetProtocol::Ipv4,
    };
    let total =
        eth_repr.buffer_len() + ip_repr.buffer_len() + udp_repr.header_len() + payload.len();
    let mut buf = vec![0u8; total];
    let mut eth = EthernetFrame::new_unchecked(&mut buf);
    eth_repr.emit(&mut eth);
    let mut ip = Ipv4Packet::new_unchecked(eth.payload_mut());
    ip_repr.emit(&mut ip, &ChecksumCapabilities::default());
    let mut udp = UdpPacket::new_unchecked(ip.payload_mut());
    udp_repr.emit(
        &mut udp,
        &IpAddress::Ipv4(ip_repr.src_addr),
        &IpAddress::Ipv4(ip_repr.dst_addr),
        payload.len(),
        |p| p.copy_from_slice(payload),
        &ChecksumCapabilities::default(),
    );
    buf
}

#[allow(clippy::too_many_arguments)]
fn build_tcp_eth(
    src_ip: Ipv4Addr,
    src_port: u16,
    dst_ip: Ipv4Addr,
    dst_port: u16,
    control: TcpControl,
    seq: i32,
    ack: Option<i32>,
    payload: &[u8],
) -> Vec<u8> {
    let tcp_repr = TcpRepr {
        src_port,
        dst_port,
        control,
        seq_number: TcpSeqNumber(seq),
        ack_number: ack.map(TcpSeqNumber),
        window_len: 32768,
        window_scale: None,
        max_seg_size: None,
        sack_permitted: false,
        sack_ranges: [None, None, None],
        timestamp: None,
        payload,
    };
    let ip_repr = Ipv4Repr {
        src_addr: smol_ip(src_ip),
        dst_addr: smol_ip(dst_ip),
        next_header: IpProtocol::Tcp,
        payload_len: tcp_repr.buffer_len(),
        hop_limit: 64,
    };
    let eth_repr = EthernetRepr {
        src_addr: EthernetAddress(DEFAULT_GUEST_MAC),
        dst_addr: EthernetAddress(ROUTER_MAC),
        ethertype: EthernetProtocol::Ipv4,
    };
    let total = eth_repr.buffer_len() + ip_repr.buffer_len() + tcp_repr.buffer_len();
    let mut buf = vec![0u8; total];
    let mut eth = EthernetFrame::new_unchecked(&mut buf);
    eth_repr.emit(&mut eth);
    let mut ip = Ipv4Packet::new_unchecked(eth.payload_mut());
    ip_repr.emit(&mut ip, &ChecksumCapabilities::default());
    let mut tcp = TcpPacket::new_unchecked(ip.payload_mut());
    tcp_repr.emit(
        &mut tcp,
        &IpAddress::Ipv4(ip_repr.src_addr),
        &IpAddress::Ipv4(ip_repr.dst_addr),
        &ChecksumCapabilities::default(),
    );
    buf
}

fn build_dns_query(txid: u16, host: &str, qtype: u16) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&txid.to_be_bytes());
    out.extend_from_slice(&0x0100u16.to_be_bytes()); // standard query, RD=1
    out.extend_from_slice(&1u16.to_be_bytes()); // QDCOUNT=1
    out.extend_from_slice(&[0u8; 6]);
    for label in host.split('.') {
        out.push(label.len() as u8);
        out.extend_from_slice(label.as_bytes());
    }
    out.push(0);
    out.extend_from_slice(&qtype.to_be_bytes());
    out.extend_from_slice(&1u16.to_be_bytes()); // IN
    out
}

fn drain_egress(stack: &mut NetStack) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    while let Some(f) = stack.pop_egress_frame() {
        out.push(f);
    }
    out
}

#[test]
fn wisp_frame_encode_decode_and_bounds() {
    let conn = encode_connect(7, WISP_STREAM_TCP, 443, "example.com");
    assert_eq!(
        decode_packet(&conn),
        Ok(WispPacket::Connect {
            stream_id: 7,
            stream_type: WISP_STREAM_TCP,
            port: 443,
            host: "example.com"
        })
    );

    let data = encode_data(7, b"GET / HTTP/1.0\r\n\r\n");
    assert_eq!(
        decode_packet(&data),
        Ok(WispPacket::Data {
            stream_id: 7,
            payload: b"GET / HTTP/1.0\r\n\r\n"
        })
    );

    let cont = encode_continue(0, 64);
    assert_eq!(
        decode_packet(&cont),
        Ok(WispPacket::Continue {
            stream_id: 0,
            buffer_remaining: 64
        })
    );

    let close = encode_close(7, WISP_CLOSE_VOLUNTARY);
    assert_eq!(
        decode_packet(&close),
        Ok(WispPacket::Close {
            stream_id: 7,
            reason: WISP_CLOSE_VOLUNTARY
        })
    );

    assert_eq!(decode_packet(&[1, 2, 3]), Err(WispDecodeError::TooShort));
    assert_eq!(
        decode_packet(&encode_connect(0, WISP_STREAM_TCP, 80, "a.com")),
        Err(WispDecodeError::InvalidStreamId)
    );
    assert_eq!(
        decode_packet(&encode_data(0, b"x")),
        Err(WispDecodeError::InvalidStreamId)
    );
    assert_eq!(
        decode_packet(&encode_close(0, 2)),
        Err(WispDecodeError::InvalidStreamId)
    );
    assert_eq!(
        decode_packet(&[0x99, 1, 0, 0, 0]),
        Err(WispDecodeError::UnknownType(0x99))
    );
}

#[test]
fn dhcp_arp_and_icmp_echo_reply() {
    let mut stack = NetStack::new(DEFAULT_GUEST_MAC);

    // 1. DHCP Discover -> Offer
    let mut req = vec![0u8; 260];
    req[0] = 1;
    req[1] = 1;
    req[2] = 6;
    req[4..8].copy_from_slice(&0x1234_5678u32.to_be_bytes());
    req[10..12].copy_from_slice(&0x8000u16.to_be_bytes());
    req[28..34].copy_from_slice(&DEFAULT_GUEST_MAC);
    req[236..240].copy_from_slice(&[0x63, 0x82, 0x53, 0x63]);
    req[240..244].copy_from_slice(&[53, 1, 1, 255]); // DISCOVER

    let frame = build_udp_eth(
        DEFAULT_GUEST_MAC,
        [0xff; 6],
        Ipv4Addr::UNSPECIFIED,
        68,
        Ipv4Addr::BROADCAST,
        67,
        &req,
    );
    stack.ingest_guest_frame(frame);
    let replies = drain_egress(&mut stack);
    assert_eq!(replies.len(), 1);
    let eth = EthernetFrame::new_checked(&replies[0]).unwrap();
    let ip = Ipv4Packet::new_checked(eth.payload()).unwrap();
    let udp = UdpPacket::new_checked(ip.payload()).unwrap();
    assert_eq!(udp.src_port(), 67);
    assert_eq!(udp.dst_port(), 68);
    assert_eq!(&udp.payload()[16..20], &GUEST_IP.octets());
    assert_eq!(udp.payload()[242], 2); // OFFER

    // 2. ARP Request for 10.0.2.2 -> ARP Reply
    let arp_req = ArpRepr::EthernetIpv4 {
        operation: ArpOperation::Request,
        source_hardware_addr: EthernetAddress(DEFAULT_GUEST_MAC),
        source_protocol_addr: smol_ip(GUEST_IP),
        target_hardware_addr: EthernetAddress([0; 6]),
        target_protocol_addr: smol_ip(GATEWAY_IP),
    };
    let mut arp_buf = vec![0u8; 14 + arp_req.buffer_len()];
    let mut eth_mut = EthernetFrame::new_unchecked(&mut arp_buf);
    EthernetRepr {
        src_addr: EthernetAddress(DEFAULT_GUEST_MAC),
        dst_addr: EthernetAddress([0xff; 6]),
        ethertype: EthernetProtocol::Arp,
    }
    .emit(&mut eth_mut);
    arp_req.emit(&mut ArpPacket::new_unchecked(eth_mut.payload_mut()));
    stack.ingest_guest_frame(arp_buf);
    let replies = drain_egress(&mut stack);
    assert_eq!(replies.len(), 1);
    let eth = EthernetFrame::new_checked(&replies[0]).unwrap();
    let arp = ArpRepr::parse(&ArpPacket::new_checked(eth.payload()).unwrap()).unwrap();
    match arp {
        ArpRepr::EthernetIpv4 {
            operation,
            source_hardware_addr,
            source_protocol_addr,
            ..
        } => {
            assert_eq!(operation, ArpOperation::Reply);
            assert_eq!(source_hardware_addr.0, ROUTER_MAC);
            assert_eq!(source_protocol_addr, smol_ip(GATEWAY_IP));
        }
        other => panic!("unexpected ARP repr: {other:?}"),
    }

    // 3. ICMP Echo Request to 10.0.2.2 -> Echo Reply
    let icmp_req = Icmpv4Repr::EchoRequest {
        ident: 0x1122,
        seq_no: 1,
        data: b"kido-ping",
    };
    let ip_repr = Ipv4Repr {
        src_addr: smol_ip(GUEST_IP),
        dst_addr: smol_ip(GATEWAY_IP),
        next_header: IpProtocol::Icmp,
        payload_len: icmp_req.buffer_len(),
        hop_limit: 64,
    };
    let mut ping_buf = vec![0u8; 14 + ip_repr.buffer_len() + icmp_req.buffer_len()];
    let mut eth_mut = EthernetFrame::new_unchecked(&mut ping_buf);
    EthernetRepr {
        src_addr: EthernetAddress(DEFAULT_GUEST_MAC),
        dst_addr: EthernetAddress(ROUTER_MAC),
        ethertype: EthernetProtocol::Ipv4,
    }
    .emit(&mut eth_mut);
    let mut ip_mut = Ipv4Packet::new_unchecked(eth_mut.payload_mut());
    ip_repr.emit(&mut ip_mut, &ChecksumCapabilities::default());
    icmp_req.emit(
        &mut Icmpv4Packet::new_unchecked(ip_mut.payload_mut()),
        &ChecksumCapabilities::default(),
    );
    stack.ingest_guest_frame(ping_buf);
    let replies = drain_egress(&mut stack);
    assert_eq!(replies.len(), 1);
    let eth = EthernetFrame::new_checked(&replies[0]).unwrap();
    let ip = Ipv4Packet::new_checked(eth.payload()).unwrap();
    let icmp = Icmpv4Repr::parse(
        &Icmpv4Packet::new_checked(ip.payload()).unwrap(),
        &ChecksumCapabilities::default(),
    )
    .unwrap();
    assert_eq!(
        icmp,
        Icmpv4Repr::EchoReply {
            ident: 0x1122,
            seq_no: 1,
            data: b"kido-ping",
        }
    );
}

#[test]
fn synthetic_dns_deterministic_and_bounded_lru() {
    let mut dns = SyntheticDns::new();
    let q = build_dns_query(0xabcd, "example.com", 1);
    let r1 = dns.handle_query(&q).unwrap();
    let r2 = dns.handle_query(&q).unwrap();
    assert_eq!(r1, r2);
    let ip_bytes: [u8; 4] = r1[r1.len() - 4..].try_into().unwrap();
    let ip = Ipv4Addr::from(ip_bytes);
    assert!(is_synthetic_dns_ip(ip));
    assert_eq!(dns.lookup_ip(ip).as_deref(), Some("example.com"));

    // AAAA returns NOERROR with ANCOUNT=0
    let q_aaaa = build_dns_query(0x1234, "example.com", 28);
    let r_aaaa = dns.handle_query(&q_aaaa).unwrap();
    assert_eq!(u16::from_be_bytes([r_aaaa[6], r_aaaa[7]]), 0); // ANCOUNT=0
    assert_eq!(r_aaaa[3] & 0x0f, 0); // NOERROR

    // LRU cap strictly enforced at MAX_DNS_ENTRIES
    for i in 0..(MAX_DNS_ENTRIES + 50) {
        let h = format!("host{i}.example.test");
        let _ = dns.resolve_or_insert(&h);
    }
    assert_eq!(dns.len(), MAX_DNS_ENTRIES);
}

#[test]
fn tcp_proxy_dns_hostname_and_wisp_flow_control_and_limits() {
    let mut stack = NetStack::new(DEFAULT_GUEST_MAC);
    stack.set_wisp_connected(true);
    // Server sends initial CONTINUE(0, credits=2)
    stack.push_wisp_rx_frame(&encode_continue(0, 2));

    // 1. Resolve "api.example.com" via synthetic DNS on 10.0.2.3:53
    let dns_q = build_dns_query(0x4242, "api.example.com", 1);
    stack.ingest_guest_frame(build_udp_eth(
        DEFAULT_GUEST_MAC,
        ROUTER_MAC,
        GUEST_IP,
        55000,
        DNS_IP,
        53,
        &dns_q,
    ));
    let dns_frames = drain_egress(&mut stack);
    assert_eq!(dns_frames.len(), 1);
    let eth = EthernetFrame::new_checked(&dns_frames[0]).unwrap();
    let ip = Ipv4Packet::new_checked(eth.payload()).unwrap();
    let udp = UdpPacket::new_checked(ip.payload()).unwrap();
    let payload = udp.payload();
    let synth_ip = Ipv4Addr::new(
        payload[payload.len() - 4],
        payload[payload.len() - 3],
        payload[payload.len() - 2],
        payload[payload.len() - 1],
    );
    assert!(is_synthetic_dns_ip(synth_ip));

    // 2. Guest opens TCP connection to synth_ip:80 -> emits Wisp CONNECT with hostname "api.example.com"
    let syn = build_tcp_eth(
        GUEST_IP,
        40001,
        synth_ip,
        80,
        TcpControl::Syn,
        1000,
        None,
        &[],
    );
    stack.ingest_guest_frame(syn);

    let wisp_frames = stack.drain_wisp_tx_frames();
    assert_eq!(wisp_frames.len(), 1);
    let stream_id = match decode_packet(&wisp_frames[0]).unwrap() {
        WispPacket::Connect {
            stream_id,
            stream_type,
            port,
            host,
        } => {
            assert_eq!(stream_type, WISP_STREAM_TCP);
            assert_eq!(port, 80);
            assert_eq!(host, "api.example.com");
            stream_id
        }
        other => panic!("expected CONNECT, got {other:?}"),
    };

    // Extract server SYN-ACK seq number
    let synack_frames = drain_egress(&mut stack);
    assert_eq!(synack_frames.len(), 1);
    let eth = EthernetFrame::new_checked(&synack_frames[0]).unwrap();
    let ip = Ipv4Packet::new_checked(eth.payload()).unwrap();
    let tcp = TcpPacket::new_checked(ip.payload()).unwrap();
    assert!(tcp.syn() && tcp.ack());
    let server_seq = tcp.seq_number().0;

    // 3. Guest sends ACK + HTTP GET
    let req_bytes = b"GET / HTTP/1.0\r\nHost: api.example.com\r\n\r\n";
    let ack_data = build_tcp_eth(
        GUEST_IP,
        40001,
        synth_ip,
        80,
        TcpControl::None,
        1001,
        Some(server_seq.wrapping_add(1)),
        req_bytes,
    );
    stack.ingest_guest_frame(ack_data);
    let _ = drain_egress(&mut stack);

    let wisp_data = stack.drain_wisp_tx_frames();
    assert_eq!(wisp_data.len(), 1);
    assert_eq!(
        decode_packet(&wisp_data[0]).unwrap(),
        WispPacket::Data {
            stream_id,
            payload: req_bytes
        }
    );

    // 4. Server sends HTTP response + graceful CLOSE(0x02)
    let resp_bytes = b"HTTP/1.0 200 OK\r\n\r\nhello-kido";
    stack.push_wisp_rx_frame(&encode_data(stream_id, resp_bytes));
    stack.push_wisp_rx_frame(&encode_close(stream_id, WISP_CLOSE_VOLUNTARY));
    let guest_rx = drain_egress(&mut stack);
    let mut received = Vec::new();
    for f in &guest_rx {
        let eth = EthernetFrame::new_checked(f).unwrap();
        let ip = Ipv4Packet::new_checked(eth.payload()).unwrap();
        let tcp = TcpPacket::new_checked(ip.payload()).unwrap();
        received.extend_from_slice(tcp.payload());
    }
    assert_eq!(received, resp_bytes);

    // 5. Raw public IPv4 connection passes dotted-quad directly; error CLOSE aborts socket.
    let raw_ip = Ipv4Addr::new(93, 184, 216, 34);
    stack.ingest_guest_frame(build_tcp_eth(
        GUEST_IP,
        40002,
        raw_ip,
        443,
        TcpControl::Syn,
        2000,
        None,
        &[],
    ));
    let raw_wisp = stack.drain_wisp_tx_frames();
    assert_eq!(raw_wisp.len(), 1);
    let raw_sid = match decode_packet(&raw_wisp[0]).unwrap() {
        WispPacket::Connect {
            stream_id,
            port,
            host,
            ..
        } => {
            assert_eq!(port, 443);
            assert_eq!(host, "93.184.216.34");
            stream_id
        }
        other => panic!("expected CONNECT, got {other:?}"),
    };
    let _ = drain_egress(&mut stack);
    stack.push_wisp_rx_frame(&encode_close(raw_sid, WISP_CLOSE_REFUSED));
    let rst_frames = drain_egress(&mut stack);
    assert!(rst_frames.iter().any(|f| {
        let eth = EthernetFrame::new_checked(f).unwrap();
        let ip = Ipv4Packet::new_checked(eth.payload()).unwrap();
        TcpPacket::new_checked(ip.payload()).unwrap().rst()
    }));

    // 6. Cap enforcement: at most MAX_TCP_SESSIONS concurrent TCP sessions.
    let mut fresh = NetStack::new(DEFAULT_GUEST_MAC);
    fresh.set_wisp_connected(true);
    fresh.push_wisp_rx_frame(&encode_continue(0, 16));
    for i in 0..(MAX_TCP_SESSIONS + 4) {
        fresh.ingest_guest_frame(build_tcp_eth(
            GUEST_IP,
            41000 + i as u16,
            Ipv4Addr::new(1, 1, 1, 1),
            80,
            TcpControl::Syn,
            3000 + i as i32,
            None,
            &[],
        ));
    }
    assert_eq!(fresh.active_tcp_count(), MAX_TCP_SESSIONS);
}

#[test]
fn virtio_net_rx_tx_and_snapshot_resets_ephemeral_state() {
    let mut mem = GuestRam::allocate(RAM_BASE, 256 * 1024).unwrap();
    let mut dev = VirtioNet::new(DEFAULT_GUEST_MAC);

    let mut cfg = [0u8; 12];
    dev.read_config(0, &mut cfg);
    assert_eq!(&cfg[0..6], &DEFAULT_GUEST_MAC);
    assert_eq!(u16::from_le_bytes(cfg[6..8].try_into().unwrap()), 1);
    assert_eq!(u16::from_le_bytes(cfg[10..12].try_into().unwrap()), 1500);

    let mut rxq = VirtQueue::new(256);
    rxq.set_size(16);
    rxq.set_desc_table(RAM_BASE + 0x1000);
    rxq.set_avail_ring(RAM_BASE + 0x2000);
    rxq.set_used_ring(RAM_BASE + 0x3000);
    assert!(rxq.enable(&mem));

    let mut txq = VirtQueue::new(256);
    txq.set_size(16);
    txq.set_desc_table(RAM_BASE + 0x5000);
    txq.set_avail_ring(RAM_BASE + 0x6000);
    txq.set_used_ring(RAM_BASE + 0x7000);
    assert!(txq.enable(&mem));

    // Post an RX buffer in rxq
    let rx_buf = RAM_BASE + 0x12000;
    let mut desc = [0u8; 16];
    desc[0..8].copy_from_slice(&rx_buf.to_le_bytes());
    desc[8..12].copy_from_slice(&((VIRTIO_NET_HDR_LEN + VIRTIO_NET_MAX_FRAME) as u32).to_le_bytes());
    desc[12..14].copy_from_slice(&VRING_DESC_F_WRITE.to_le_bytes());
    mem.write_slice(rxq.desc_table(), &desc).unwrap();
    mem.store_u16_le(rxq.avail_ring() + 4, 0).unwrap();
    mem.store_u16_le(rxq.avail_ring() + 2, 1).unwrap();

    // Send a DNS query via txq -> should immediately produce an RX reply!
    let dns_q = build_dns_query(0x9999, "kido.sh", 1);
    let eth_tx = build_udp_eth(
        DEFAULT_GUEST_MAC,
        ROUTER_MAC,
        GUEST_IP,
        54321,
        DNS_IP,
        53,
        &dns_q,
    );
    let tx_buf = RAM_BASE + 0x10000;
    let mut tx_pkt = vec![0u8; VIRTIO_NET_HDR_LEN];
    tx_pkt.extend_from_slice(&eth_tx);
    mem.write_slice(tx_buf, &tx_pkt).unwrap();

    let mut tdesc = [0u8; 16];
    tdesc[0..8].copy_from_slice(&tx_buf.to_le_bytes());
    tdesc[8..12].copy_from_slice(&(tx_pkt.len() as u32).to_le_bytes());
    mem.write_slice(txq.desc_table(), &tdesc).unwrap();
    mem.store_u16_le(txq.avail_ring() + 4, 0).unwrap();
    mem.store_u16_le(txq.avail_ring() + 2, 1).unwrap();

    let out_tx = dev.process_queue(1, &mut txq, &mut mem);
    assert!(out_tx.raise_irq);
    assert!(dev.has_pending_rx());

    let out_rx = dev.process_queue(0, &mut rxq, &mut mem);
    assert!(out_rx.raise_irq);
    let used_len = mem.load_u32_le(rxq.used_ring() + 8).unwrap() as usize;
    assert!(used_len > VIRTIO_NET_HDR_LEN + 42);

    // Snapshot restore starts with fresh DNS cache and zero active TCP sockets.
    let restored = VirtioNet::from_snapshot(&VirtioNetSnapshot {
        mac: DEFAULT_GUEST_MAC,
    })
    .unwrap();
    assert_eq!(restored.stack().dns_cache_len(), 0);
    assert_eq!(restored.stack().active_tcp_count(), 0);
}

#[test]
fn local_mirror_endpoint_allowed_and_other_private_blocked() {
    let mut stack = NetStack::new(DEFAULT_GUEST_MAC);
    stack.set_wisp_connected(true);
    stack.push_wisp_rx_frame(&encode_continue(0, 16));

    // Only 10.0.2.2:8080 is routed as the host-local kl mirror endpoint.
    stack.ingest_guest_frame(build_tcp_eth(
        GUEST_IP,
        42001,
        LOCAL_MIRROR_IP,
        LOCAL_MIRROR_PORT,
        TcpControl::Syn,
        5000,
        None,
        &[],
    ));
    let wisp_frames = stack.drain_wisp_tx_frames();
    assert_eq!(wisp_frames.len(), 1);
    let stream_id = match decode_packet(&wisp_frames[0]).unwrap() {
        WispPacket::Connect {
            stream_id,
            stream_type,
            port,
            host,
        } => {
            assert_eq!(stream_type, WISP_STREAM_TCP);
            assert_eq!(port, LOCAL_MIRROR_PORT);
            assert_eq!(host, "10.0.2.2");
            stream_id
        }
        other => panic!("expected CONNECT to 10.0.2.2:8080, got {other:?}"),
    };
    let room = stack.stream_rx_room(stream_id).expect("active mirror stream room");
    assert!(room >= 65_536);
    assert_eq!(stack.stream_rx_room(stream_id + 999), None);

    let synack = drain_egress(&mut stack);
    assert_eq!(synack.len(), 1);
    let eth = EthernetFrame::new_checked(&synack[0]).unwrap();
    let ip = Ipv4Packet::new_checked(eth.payload()).unwrap();
    let tcp = TcpPacket::new_checked(ip.payload()).unwrap();
    assert!(tcp.syn() && tcp.ack());

    // Push a downlink chunk and verify rx room stays valid and shrinks until drained.
    let body = b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\nhello";
    stack.push_wisp_rx_frame(&encode_data(stream_id, body));
    stack.push_wisp_rx_frame(&encode_close(stream_id, WISP_CLOSE_VOLUNTARY));
    assert_eq!(stack.stream_rx_room(stream_id), None);
    let _ = drain_egress(&mut stack);

    // Every other port on 10.0.2.2 and every other private/local IP MUST get an instant TCP RST.
    let blocked_targets = [
        (GATEWAY_IP, 80),
        (GATEWAY_IP, 22),
        (GATEWAY_IP, 8081),
        (DNS_IP, 8080),
        (Ipv4Addr::new(10, 0, 2, 4), 8080),
        (GUEST_IP, 8080),
        (Ipv4Addr::LOCALHOST, 8080),
        (Ipv4Addr::new(169, 254, 169, 254), 80),
        (Ipv4Addr::new(169, 254, 169, 254), 8080),
    ];
    for (idx, (dst_ip, dst_port)) in blocked_targets.into_iter().enumerate() {
        stack.ingest_guest_frame(build_tcp_eth(
            GUEST_IP,
            43000 + idx as u16,
            dst_ip,
            dst_port,
            TcpControl::Syn,
            6000 + idx as i32,
            None,
            &[],
        ));
        assert!(
            stack.drain_wisp_tx_frames().is_empty(),
            "blocked target {dst_ip}:{dst_port} must not emit Wisp CONNECT"
        );
        let egress = drain_egress(&mut stack);
        assert!(
            egress.iter().any(|f| {
                let eth = EthernetFrame::new_checked(f).unwrap();
                let ip = Ipv4Packet::new_checked(eth.payload()).unwrap();
                TcpPacket::new_checked(ip.payload()).unwrap().rst()
            }),
            "blocked target {dst_ip}:{dst_port} must receive TCP RST"
        );
    }
}

#[test]
fn tcp_connect_after_long_idle_with_fresh_poll_clock_succeeds() {
    let mut stack = NetStack::new(DEFAULT_GUEST_MAC);
    stack.poll(1_000);
    stack.set_wisp_connected(true);
    stack.push_wisp_rx_frame(&encode_continue(0, 16));
    assert!(!stack.has_wisp_tx());

    // Simulate >120s idle period followed by fresh clock poll before guest connects.
    stack.poll(181_000);
    let dns_q = build_dns_query(0x5151, "kl.kido.sh", 1);
    stack.ingest_guest_frame(build_udp_eth(
        DEFAULT_GUEST_MAC,
        ROUTER_MAC,
        GUEST_IP,
        55123,
        DNS_IP,
        53,
        &dns_q,
    ));
    let dns_frames = drain_egress(&mut stack);
    assert_eq!(dns_frames.len(), 1);
    let synth_ip = {
        let eth = EthernetFrame::new_checked(&dns_frames[0]).unwrap();
        let ip = Ipv4Packet::new_checked(eth.payload()).unwrap();
        let udp = UdpPacket::new_checked(ip.payload()).unwrap();
        let payload = udp.payload();
        Ipv4Addr::new(
            payload[payload.len() - 4],
            payload[payload.len() - 3],
            payload[payload.len() - 2],
            payload[payload.len() - 1],
        )
    };
    stack.ingest_guest_frame(build_tcp_eth(
        GUEST_IP,
        44123,
        synth_ip,
        443,
        TcpControl::Syn,
        9000,
        None,
        &[],
    ));
    assert!(stack.has_wisp_tx());
    let wisp_frames = stack.drain_wisp_tx_frames();
    assert!(!stack.has_wisp_tx());
    assert_eq!(wisp_frames.len(), 1);
    let stream_id = match decode_packet(&wisp_frames[0]).unwrap() {
        WispPacket::Connect { stream_id, port, host, .. } => {
            assert_eq!(port, 443);
            assert_eq!(host, "kl.kido.sh");
            stream_id
        }
        other => panic!("expected CONNECT, got {other:?}"),
    };
    let synack = drain_egress(&mut stack);
    assert_eq!(synack.len(), 1);

    // Complete handshake with guest ACK + TLS ClientHello, then receive CONTINUE + DATA.
    let synack_seq = {
        let eth = EthernetFrame::new_checked(&synack[0]).unwrap();
        let ip = Ipv4Packet::new_checked(eth.payload()).unwrap();
        TcpPacket::new_checked(ip.payload()).unwrap().seq_number().0
    };
    stack.ingest_guest_frame(build_tcp_eth(
        GUEST_IP,
        44123,
        synth_ip,
        443,
        TcpControl::None,
        9001,
        Some(synack_seq.wrapping_add(1)),
        b"CLIENTHELLO",
    ));
    let _ = stack.drain_wisp_tx_frames();

    stack.poll(181_150);
    stack.push_wisp_rx_frame(&encode_continue(stream_id, 15));
    stack.push_wisp_rx_frame(&encode_data(stream_id, b"SERVERHELLO"));
    stack.poll(181_200);

    let egress = drain_egress(&mut stack);
    assert!(
        egress.iter().any(|f| {
            let eth = EthernetFrame::new_checked(f).unwrap();
            let ip = Ipv4Packet::new_checked(eth.payload()).unwrap();
            TcpPacket::new_checked(ip.payload()).unwrap().payload() == b"SERVERHELLO"
        }),
        "guest must receive downlink TLS ServerHello after >120s idle period"
    );
}
