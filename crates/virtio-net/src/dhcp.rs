use std::net::Ipv4Addr;

use crate::stack::{DNS_IP, GATEWAY_IP, GUEST_IP};

const DHCP_MAGIC_COOKIE: [u8; 4] = [0x63, 0x82, 0x53, 0x63];
const DHCP_DISCOVER: u8 = 1;
const DHCP_OFFER: u8 = 2;
const DHCP_REQUEST: u8 = 3;
const DHCP_ACK: u8 = 5;
const DHCP_NAK: u8 = 6;
const DHCP_INFORM: u8 = 8;

/// Build a DHCP reply (`(dst_ip, dst_mac, udp_payload)`) for a guest BOOTP/DHCP client packet.
pub fn build_dhcp_reply(req: &[u8]) -> Option<(Ipv4Addr, [u8; 6], Vec<u8>)> {
    if req.len() < 240 || req[0] != 1 || req[1] != 1 || req[2] != 6 {
        return None;
    }
    if req[236..240] != DHCP_MAGIC_COOKIE {
        return None;
    }

    let ciaddr = Ipv4Addr::new(req[12], req[13], req[14], req[15]);
    let mut msg_type = 0u8;
    let mut requested_ip: Option<Ipv4Addr> = None;
    let mut i = 240;
    while i < req.len() {
        let opt = req[i];
        if opt == 255 {
            break;
        }
        if opt == 0 {
            i += 1;
            continue;
        }
        if i + 1 >= req.len() {
            return None;
        }
        let len = req[i + 1] as usize;
        if i + 2 + len > req.len() {
            return None;
        }
        if opt == 53 && len == 1 {
            msg_type = req[i + 2];
        } else if opt == 50 && len == 4 {
            requested_ip = Some(Ipv4Addr::new(
                req[i + 2],
                req[i + 3],
                req[i + 4],
                req[i + 5],
            ));
        }
        i += 2 + len;
    }

    let reply_type = match msg_type {
        DHCP_DISCOVER => DHCP_OFFER,
        DHCP_REQUEST => {
            if let Some(ip) = requested_ip {
                if ip != GUEST_IP {
                    DHCP_NAK
                } else {
                    DHCP_ACK
                }
            } else if !ciaddr.is_unspecified() && ciaddr != GUEST_IP {
                DHCP_NAK
            } else {
                DHCP_ACK
            }
        }
        DHCP_INFORM => DHCP_ACK,
        _ => return None,
    };

    let mut chaddr = [0u8; 6];
    chaddr.copy_from_slice(&req[28..34]);
    let flags = u16::from_be_bytes([req[10], req[11]]);
    let broadcast = (flags & 0x8000) != 0 || reply_type == DHCP_NAK;

    let mut out = vec![0u8; 300];
    out[0] = 2; // BOOTREPLY
    out[1] = 1; // Ethernet
    out[2] = 6; // HLEN
    out[4..8].copy_from_slice(&req[4..8]); // XID
    out[10..12].copy_from_slice(&req[10..12]); // FLAGS
    if reply_type != DHCP_NAK {
        if msg_type == DHCP_INFORM {
            out[12..16].copy_from_slice(&ciaddr.octets());
        } else {
            out[16..20].copy_from_slice(&GUEST_IP.octets());
        }
    }
    out[20..24].copy_from_slice(&GATEWAY_IP.octets()); // SIADDR
    out[28..34].copy_from_slice(&chaddr);
    out[236..240].copy_from_slice(&DHCP_MAGIC_COOKIE);

    let mut p = 240;
    // Option 53: DHCP Message Type
    out[p..p + 3].copy_from_slice(&[53, 1, reply_type]);
    p += 3;
    // Option 54: Server Identifier
    out[p..p + 2].copy_from_slice(&[54, 4]);
    out[p + 2..p + 6].copy_from_slice(&GATEWAY_IP.octets());
    p += 6;

    if reply_type != DHCP_NAK {
        if msg_type != DHCP_INFORM {
            // Option 51: Lease Time (24h)
            out[p..p + 2].copy_from_slice(&[51, 4]);
            out[p + 2..p + 6].copy_from_slice(&86400u32.to_be_bytes());
            p += 6;
        }
        // Option 1: Subnet Mask
        out[p..p + 2].copy_from_slice(&[1, 4]);
        out[p + 2..p + 6].copy_from_slice(&[255, 255, 255, 0]);
        p += 6;
        // Option 3: Router
        out[p..p + 2].copy_from_slice(&[3, 4]);
        out[p + 2..p + 6].copy_from_slice(&GATEWAY_IP.octets());
        p += 6;
        // Option 6: DNS Server
        out[p..p + 2].copy_from_slice(&[6, 4]);
        out[p + 2..p + 6].copy_from_slice(&DNS_IP.octets());
        p += 6;
    }
    out[p] = 255; // END

    let dst_ip = if broadcast {
        Ipv4Addr::BROADCAST
    } else if msg_type == DHCP_INFORM && !ciaddr.is_unspecified() {
        ciaddr
    } else {
        GUEST_IP
    };
    let dst_mac = if broadcast { [0xff; 6] } else { chaddr };
    Some((dst_ip, dst_mac, out))
}
