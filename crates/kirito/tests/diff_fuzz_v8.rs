//! Real Node.js V8 WebAssembly execution & bit-exact differential equivalence fuzz suite
//! comparing `kido-kirito` emitted `.wasm` binaries against `kido-arm64-core`.

use kido_arm64_core::cpu::{Cpu, PSTATE_EL1H_MASKED};
use kido_arm64_core::gic::GicV2;
use kido_arm64_core::SystemBus;
use kido_kirito::abi::*;
use kido_kirito::{compile_page, ChainMode, CompileOptions};
use std::io::Write;
use std::process::{Command, Stdio};

const GUEST_RAM_BASE: u64 = 0x4000_0000;
const GUEST_RAM_SIZE: usize = 0x4_0000; // 256 KiB

struct TestBus {
    ram: Vec<u8>,
    gic: GicV2,
}

impl TestBus {
    fn new() -> Self {
        Self {
            ram: vec![0u8; GUEST_RAM_SIZE],
            gic: GicV2::new(),
        }
    }
    fn write_insns(&mut self, va: u64, insns: &[u32]) {
        let off = (va - GUEST_RAM_BASE) as usize;
        for (i, &w) in insns.iter().enumerate() {
            self.ram[off + i * 4..off + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
    }
}

impl SystemBus for TestBus {
    fn ram_base(&self) -> u64 {
        GUEST_RAM_BASE
    }
    fn ram(&self) -> &[u8] {
        &self.ram
    }
    fn ram_mut(&mut self) -> &mut [u8] {
        &mut self.ram
    }
    fn mmio_read(&mut self, _addr: u64, _size: usize) -> u64 {
        0
    }
    fn mmio_write(&mut self, _addr: u64, _size: usize, _val: u64) {}
    fn gic(&self) -> &GicV2 {
        &self.gic
    }
    fn gic_mut(&mut self) -> &mut GicV2 {
        &mut self.gic
    }
}

#[derive(Clone, Debug)]
struct DiffState {
    x: [u64; 31],
    sp: u64,
    pc: u64,
    pstate: u64,
    fpsr: u32,
    v: [u128; 32],
    insn_count: u64,
    exit_reason: u32,
    exit_arg: u64,
    ram_slice: Vec<u8>,
    slow_loads: u32,
    slow_stores: u32,
    interp_calls: u32,
    dc_zva_calls: u32,
}

struct PageSpec {
    base_va: u64,
    wasm_bytes: Vec<u8>,
    entry_offsets: Vec<u32>,
    is_smc_protected: bool,
}

const V8_HARNESS_JS: &str = r#"
const fs = require('fs');
const input = JSON.parse(fs.readFileSync(0, 'utf8'));

const CPU_PTR = 0x0400;
const TLB_PTR = 0x1000;
const CHAIN_PTR = 0x10000;
const RAM_PTR = 0x100000;

const mem = new WebAssembly.Memory({ initial: 64 });
const buf = mem.buffer;
const dv = new DataView(buf);
const u8 = new Uint8Array(buf);
const jitTable = new WebAssembly.Table({ element: 'anyfunc', initial: 64 });

const guestRamBase = BigInt(input.ram_base);
const guestRamSize = input.ram_size;
const pageShift = input.page_shift;
const pageSize = 1 << pageShift;
const pageMask = BigInt(pageSize - 1);
const tlbMask = 2047;
const tlbGen = 1;
const tlbGenShifted = (tlbGen & 0x00FFFFFF) << 8;
const elPermRead = 1;
const elPermWrite = 2;
const smcPages = new Set(input.smc_pages.map(s => BigInt(s)));
const roPages = new Set((input.ro_pages || []).map(s => BigInt(s)));
const unmappedPages = new Set((input.unmapped_pages || []).map(s => BigInt(s)));

u8.set(input.init_ram, RAM_PTR);

for (let i = 0; i < 2048; i++) {
  const e = TLB_PTR + i * 16;
  dv.setBigUint64(e, 0xFFFFFFFFFFFFFFFFn, true);
  dv.setUint32(e + 8, 0, true);
  dv.setUint32(e + 12, 0, true);
}
for (let i = 0; i < 32768; i++) {
  const e = CHAIN_PTR + i * 16;
  dv.setBigUint64(e, 0xFFFFFFFFFFFFFFFFn, true);
  dv.setUint32(e + 8, 0, true);
  dv.setUint32(e + 12, 0, true);
}

function populateTlbPage(vaPage) {
  const pageBase = vaPage << BigInt(pageShift);
  if (unmappedPages.has(pageBase)) return false;
  if (pageBase < guestRamBase || pageBase >= guestRamBase + BigInt(guestRamSize)) return false;
  const off = Number(pageBase - guestRamBase);
  const idx = Number(vaPage & BigInt(tlbMask));
  const e = TLB_PTR + idx * 16;
  let perms = elPermRead | (roPages.has(pageBase) ? 0 : elPermWrite);
  if (smcPages.has(pageBase)) perms |= 0x80;
  dv.setBigUint64(e, vaPage, true);
  dv.setUint32(e + 8, RAM_PTR + off, true);
  dv.setUint32(e + 12, tlbGenShifted | perms, true);
  return true;
}

if (input.prepopulate_tlb) {
  const numPages = guestRamSize >>> pageShift;
  const basePage = guestRamBase >> BigInt(pageShift);
  for (let p = 0; p < numPages; p++) {
    populateTlbPage(basePage + BigInt(p));
  }
}

for (let r = 0; r < 31; r++) {
  dv.setBigUint64(CPU_PTR + r * 8, BigInt(input.x[r]), true);
}
dv.setBigUint64(CPU_PTR + 248, BigInt(input.sp), true);
dv.setBigUint64(CPU_PTR + 256, BigInt(input.sp), true);
dv.setBigUint64(CPU_PTR + 264, BigInt(input.sp), true);
dv.setBigUint64(CPU_PTR + 272, BigInt(input.pc), true);
dv.setBigUint64(CPU_PTR + 280, BigInt(input.pstate), true);
for (let r = 0; r < 32; r++) {
  dv.setBigUint64(CPU_PTR + 288 + r * 16, BigInt(input.v_lo[r]), true);
  dv.setBigUint64(CPU_PTR + 288 + r * 16 + 8, BigInt(input.v_hi[r]), true);
}
dv.setBigUint64(CPU_PTR + 800, 0n, true);
dv.setInt32(CPU_PTR + 808, input.budget, true);
dv.setUint32(CPU_PTR + 812, tlbGenShifted, true);
dv.setUint32(CPU_PTR + 816, TLB_PTR, true);
dv.setUint32(CPU_PTR + 820, tlbMask, true);
dv.setUint32(CPU_PTR + 824, pageShift, true);
dv.setUint32(CPU_PTR + 828, RAM_PTR, true);
dv.setUint32(CPU_PTR + 832, elPermRead, true);
dv.setUint32(CPU_PTR + 836, elPermWrite, true);
dv.setUint32(CPU_PTR + 840, 0, true);
dv.setBigUint64(CPU_PTR + 848, 0n, true);
dv.setUint32(CPU_PTR + 856, CHAIN_PTR, true);
dv.setUint32(CPU_PTR + 860, input.jit_epoch, true);
dv.setUint32(CPU_PTR + 984, input.jit_epoch, true);
dv.setUint32(CPU_PTR + 864, 0, true);
dv.setUint32(CPU_PTR + 868, 0, true);
dv.setUint32(CPU_PTR + 872, input.excl_valid || 0, true);
dv.setUint32(CPU_PTR + 876, 0xFFFFFFFF, true);
dv.setBigUint64(CPU_PTR + 896, 0n, true);
dv.setBigUint64(CPU_PTR + 904, 0n, true);
dv.setUint32(CPU_PTR + 912, 1, true);

let slowLoads = 0, slowStores = 0, interpCalls = 0, dcZvaCalls = 0;

function checkByteAccess(va, isWrite) {
  const vaPage = va >> BigInt(pageShift);
  const pageBase = vaPage << BigInt(pageShift);
  if (unmappedPages.has(pageBase)) return { ok: false, reason: 3 };
  if (va < guestRamBase || va >= guestRamBase + BigInt(guestRamSize)) return { ok: false, reason: 3 };
  if (isWrite && roPages.has(pageBase)) return { ok: false, reason: 3 };
  if (isWrite && smcPages.has(pageBase)) return { ok: false, reason: 4 };
  return { ok: true, host: RAM_PTR + Number(va - guestRamBase), vaPage };
}

const env = {
  memory: mem,
  jit_table: jitTable,
  jit_slow_load(cpuPtr, va, sizeFlags) {
    slowLoads++;
    const uVa = BigInt.asUintN(64, va);
    const sz = sizeFlags & 0x0F;
    let res = 0n;
    for (let i = 0; i < sz; i++) {
      const c = checkByteAccess(uVa + BigInt(i), false);
      if (!c.ok) {
        dv.setUint32(cpuPtr + 840, c.reason, true);
        dv.setBigUint64(cpuPtr + 848, uVa + BigInt(i), true);
        return 0n;
      }
      populateTlbPage(c.vaPage);
      res |= BigInt(u8[c.host]) << BigInt(i * 8);
    }
    return res;
  },
  jit_slow_store(cpuPtr, va, val, sizeFlags) {
    slowStores++;
    const uVa = BigInt.asUintN(64, va);
    const uVal = BigInt.asUintN(64, val);
    const sz = sizeFlags & 0x0F;
    const hosts = [];
    for (let i = 0; i < sz; i++) {
      const c = checkByteAccess(uVa + BigInt(i), true);
      if (!c.ok) {
        dv.setUint32(cpuPtr + 840, c.reason, true);
        dv.setBigUint64(cpuPtr + 848, uVa + BigInt(i), true);
        return 1;
      }
      hosts.push(c);
    }
    for (let i = 0; i < sz; i++) {
      populateTlbPage(hosts[i].vaPage);
      u8[hosts[i].host] = Number((uVal >> BigInt(i * 8)) & 0xFFn);
    }
    dv.setUint32(cpuPtr + 872, 0, true); // clear excl_valid on slow store
    return 0;
  },
  jit_slow_load_v128(cpuPtr, va, dstVreg) {
    slowLoads++;
    const uVa = BigInt.asUintN(64, va);
    const hosts = [];
    for (let i = 0; i < 16; i++) {
      const c = checkByteAccess(uVa + BigInt(i), false);
      if (!c.ok) {
        dv.setUint32(cpuPtr + 840, c.reason, true);
        dv.setBigUint64(cpuPtr + 848, uVa + BigInt(i), true);
        return 1;
      }
      hosts.push(c);
    }
    for (let i = 0; i < 16; i++) {
      populateTlbPage(hosts[i].vaPage);
      u8[cpuPtr + 288 + dstVreg * 16 + i] = u8[hosts[i].host];
    }
    return 0;
  },
  jit_slow_store_v128(cpuPtr, va, srcVreg) {
    slowStores++;
    const uVa = BigInt.asUintN(64, va);
    const hosts = [];
    for (let i = 0; i < 16; i++) {
      const c = checkByteAccess(uVa + BigInt(i), true);
      if (!c.ok) {
        dv.setUint32(cpuPtr + 840, c.reason, true);
        dv.setBigUint64(cpuPtr + 848, uVa + BigInt(i), true);
        return 1;
      }
      hosts.push(c);
    }
    for (let i = 0; i < 16; i++) {
      populateTlbPage(hosts[i].vaPage);
      u8[hosts[i].host] = u8[cpuPtr + 288 + srcVreg * 16 + i];
    }
    dv.setUint32(cpuPtr + 872, 0, true);
    return 0;
  },
  jit_interp_one(cpuPtr, pc) {
    interpCalls++;
    const uPc = BigInt.asUintN(64, pc);
    // Optional test hook: if continue_interp_mrs is set and insn is MRS X0, NZCV (0xD53B4200), emulate inline & return 0!
    if (input.continue_interp_mrs) {
      const off = Number(uPc - guestRamBase);
      const insn = dv.getUint32(RAM_PTR + off, true);
      if (insn === 0xD53B4200) {
        const nzcv = dv.getBigUint64(cpuPtr + 280, true) & 0xF0000000n;
        dv.setBigUint64(cpuPtr + 0, nzcv, true);
        dv.setBigUint64(cpuPtr + 272, uPc + 4n, true);
        dv.setBigUint64(cpuPtr + 800, dv.getBigUint64(cpuPtr + 800, true) + 1n, true);
        return 0;
      }
    }
    dv.setBigUint64(cpuPtr + 272, uPc, true);
    dv.setUint32(cpuPtr + 840, 1, true);
    dv.setBigUint64(cpuPtr + 848, uPc, true);
    return 1;
  },
  jit_dc_zva(cpuPtr, va) {
    dcZvaCalls++;
    const uVa = BigInt.asUintN(64, va) & ~63n;
    const c = checkByteAccess(uVa, true);
    if (!c.ok) {
      dv.setUint32(cpuPtr + 840, c.reason, true);
      dv.setBigUint64(cpuPtr + 848, uVa, true);
      return 1;
    }
    populateTlbPage(c.vaPage);
    u8.fill(0, c.host, c.host + 64);
    return 0;
  },
  jit_tlb_refill(cpuPtr, va, isWrite) {
    const uVa = BigInt.asUintN(64, va);
    const c = checkByteAccess(uVa, isWrite !== 0);
    if (!c.ok) return 0;
    if (isWrite !== 0 && smcPages.has(c.vaPage << BigInt(pageShift))) return 0;
    if (!populateTlbPage(c.vaPage)) return 0;
    const pageBase = c.vaPage << BigInt(pageShift);
    return RAM_PTR + Number(pageBase - guestRamBase);
  },
};

const pageModules = new Map();
for (let i = 0; i < input.pages.length; i++) {
  const p = input.pages[i];
  const bytes = new Uint8Array(p.wasm);
  const mod = new WebAssembly.Module(bytes);
  const inst = new WebAssembly.Instance(mod, { env });
  const slot = i + 1;
  jitTable.set(slot, inst.exports.run);
  const baseVa = BigInt(p.base_va);
  pageModules.set(baseVa, { slot, run: inst.exports.run });

  if (input.chain_mode === 'exact') {
    for (const off of p.entry_offsets) {
      const va = baseVa + BigInt(off);
      const idx = (Number((va >> 2n) & 0xFFFFFFFFn) + Math.imul(Number((va >> 14n) & 0xFFFFFFFFn), 40503)) & 32767;
      const ce = CHAIN_PTR + idx * 16;
      dv.setBigUint64(ce, va, true);
      dv.setUint32(ce + 8, slot, true);
      dv.setUint32(ce + 12, input.jit_epoch, true);
    }
  } else if (input.chain_mode === 'page') {
    const idx = Number((baseVa >> BigInt(pageShift)) & 32767n);
    const ce = CHAIN_PTR + idx * 16;
    dv.setBigUint64(ce, baseVa, true);
    dv.setUint32(ce + 8, slot, true);
    dv.setUint32(ce + 12, input.jit_epoch, true);
  }
}

const haltPc = BigInt(input.halt_pc);
let exitReason = 0;
let rounds = 0;
const maxRounds = input.max_rounds || 100;

while (rounds < maxRounds) {
  rounds++;
  const pc = dv.getBigUint64(CPU_PTR + 272, true);
  if (pc === haltPc) break;
  const pageBase = pc & ~pageMask;
  const entry = pageModules.get(pageBase);
  if (!entry) {
    exitReason = 2;
    break;
  }
  const pcOff = Number(pc - pageBase);
  exitReason = entry.run(CPU_PTR, pcOff);
  const newPc = dv.getBigUint64(CPU_PTR + 272, true);
  if (newPc === haltPc) break;
  if (exitReason === 0) {
    if (input.stop_on_budget) break;
    dv.setInt32(CPU_PTR + 808, input.budget, true);
    continue;
  }
  if (exitReason === 2 && pageModules.has(newPc & ~pageMask)) {
    continue;
  }
  break;
}

const outX = [];
for (let r = 0; r < 31; r++) outX.push(dv.getBigUint64(CPU_PTR + r * 8, true).toString());
const outVLo = [], outVHi = [];
for (let r = 0; r < 32; r++) {
  outVLo.push(dv.getBigUint64(CPU_PTR + 288 + r * 16, true).toString());
  outVHi.push(dv.getBigUint64(CPU_PTR + 288 + r * 16 + 8, true).toString());
}
const dumpStart = input.dump_ram_off || 0;
const dumpLen = input.dump_ram_len || 0;
const ramSlice = Array.from(u8.slice(RAM_PTR + dumpStart, RAM_PTR + dumpStart + dumpLen));

process.stdout.write(JSON.stringify({
  x: outX,
  sp: dv.getBigUint64(CPU_PTR + 264, true).toString(),
  pc: dv.getBigUint64(CPU_PTR + 272, true).toString(),
  pstate: dv.getBigUint64(CPU_PTR + 280, true).toString(),
  fpsr: dv.getUint32(CPU_PTR + 868, true),
  v_lo: outVLo,
  v_hi: outVHi,
  insn_count: dv.getBigUint64(CPU_PTR + 800, true).toString(),
  exit_reason: exitReason,
  exit_arg: dv.getBigUint64(CPU_PTR + 848, true).toString(),
  ram_slice: ramSlice,
  slow_loads: slowLoads,
  slow_stores: slowStores,
  interp_calls: interpCalls,
  dc_zva_calls: dcZvaCalls,
}));
"#;

#[derive(Default)]
struct HarnessExtra {
    excl_valid: u32,
    continue_interp_mrs: bool,
}

#[allow(clippy::too_many_arguments)]
fn run_in_v8_ext(
    pages: &[PageSpec],
    init_cpu: &Cpu,
    init_ram: &[u8],
    halt_pc: u64,
    page_shift: u32,
    budget: i32,
    stop_on_budget: bool,
    prepopulate_tlb: bool,
    chain_mode: ChainMode,
    ro_pages: &[u64],
    unmapped_pages: &[u64],
    dump_ram_off: usize,
    dump_ram_len: usize,
    extra: &HarnessExtra,
) -> DiffState {
    let mut j = String::with_capacity(init_ram.len() * 3 + 16384);
    j.push('{');
    j.push_str(&format!("\"ram_base\":\"{}\",", GUEST_RAM_BASE));
    j.push_str(&format!("\"ram_size\":{},", init_ram.len()));
    j.push_str(&format!("\"page_shift\":{},", page_shift));
    j.push_str(&format!("\"budget\":{},", budget));
    j.push_str(&format!("\"stop_on_budget\":{},", stop_on_budget));
    j.push_str(&format!("\"prepopulate_tlb\":{},", prepopulate_tlb));
    j.push_str(&format!("\"excl_valid\":{},", extra.excl_valid));
    j.push_str(&format!("\"continue_interp_mrs\":{},", extra.continue_interp_mrs));
    j.push_str("\"jit_epoch\":1,");
    j.push_str(&format!(
        "\"chain_mode\":\"{}\",",
        match chain_mode {
            ChainMode::ExactPc => "exact",
            ChainMode::PageBase => "page",
            ChainMode::Disabled => "none",
        }
    ));
    j.push_str(&format!("\"halt_pc\":\"{}\",", halt_pc));
    j.push_str(&format!("\"dump_ram_off\":{},\"dump_ram_len\":{},", dump_ram_off, dump_ram_len));

    j.push_str("\"smc_pages\":[");
    let mut first = true;
    for p in pages {
        if p.is_smc_protected {
            if !first { j.push(','); }
            first = false;
            j.push_str(&format!("\"{}\"", p.base_va));
        }
    }
    j.push_str("],\"ro_pages\":[");
    for (i, &va) in ro_pages.iter().enumerate() {
        if i > 0 { j.push(','); }
        j.push_str(&format!("\"{}\"", va));
    }
    j.push_str("],\"unmapped_pages\":[");
    for (i, &va) in unmapped_pages.iter().enumerate() {
        if i > 0 { j.push(','); }
        j.push_str(&format!("\"{}\"", va));
    }
    j.push_str("],\"x\":[");
    for (i, &x) in init_cpu.x.iter().enumerate().take(31) {
        if i > 0 { j.push(','); }
        j.push_str(&format!("\"{}\"", x));
    }
    j.push_str(&format!(
        "],\"sp\":\"{}\",\"pc\":\"{}\",\"pstate\":\"{}\",\"v_lo\":[",
        init_cpu.read_sp(),
        init_cpu.pc,
        init_cpu.pstate
    ));
    for (i, &v) in init_cpu.v.iter().enumerate().take(32) {
        if i > 0 { j.push(','); }
        j.push_str(&format!("\"{}\"", v as u64));
    }
    j.push_str("],\"v_hi\":[");
    for (i, &v) in init_cpu.v.iter().enumerate().take(32) {
        if i > 0 { j.push(','); }
        j.push_str(&format!("\"{}\"", (v >> 64) as u64));
    }
    j.push_str("],\"init_ram\":[");
    for (i, &b) in init_ram.iter().enumerate() {
        if i > 0 { j.push(','); }
        j.push_str(&b.to_string());
    }
    j.push_str("],\"pages\":[");
    for (pi, p) in pages.iter().enumerate() {
        if pi > 0 { j.push(','); }
        j.push_str(&format!("{{\"base_va\":\"{}\",\"entry_offsets\":[", p.base_va));
        for (ei, &o) in p.entry_offsets.iter().enumerate() {
            if ei > 0 { j.push(','); }
            j.push_str(&o.to_string());
        }
        j.push_str("],\"wasm\":[");
        for (bi, &b) in p.wasm_bytes.iter().enumerate() {
            if bi > 0 { j.push(','); }
            j.push_str(&b.to_string());
        }
        j.push_str("]}");
    }
    j.push_str("]}");

    let mut child = Command::new("node")
        .arg("-e")
        .arg(V8_HARNESS_JS)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn node");
    child.stdin.as_mut().unwrap().write_all(j.as_bytes()).unwrap();
    let out = child.wait_with_output().unwrap();
    if !out.status.success() {
        panic!(
            "Node V8 harness failed (status {:?}):\nSTDERR:\n{}\nSTDOUT:\n{}",
            out.status,
            String::from_utf8_lossy(&out.stderr),
            String::from_utf8_lossy(&out.stdout)
        );
    }
    parse_diff_state(&String::from_utf8(out.stdout).unwrap())
}

#[allow(clippy::too_many_arguments)]
fn run_in_v8(
    pages: &[PageSpec],
    init_cpu: &Cpu,
    init_ram: &[u8],
    halt_pc: u64,
    page_shift: u32,
    budget: i32,
    stop_on_budget: bool,
    prepopulate_tlb: bool,
    chain_mode: ChainMode,
    ro_pages: &[u64],
    unmapped_pages: &[u64],
    dump_ram_off: usize,
    dump_ram_len: usize,
) -> DiffState {
    run_in_v8_ext(
        pages,
        init_cpu,
        init_ram,
        halt_pc,
        page_shift,
        budget,
        stop_on_budget,
        prepopulate_tlb,
        chain_mode,
        ro_pages,
        unmapped_pages,
        dump_ram_off,
        dump_ram_len,
        &HarnessExtra::default(),
    )
}

fn extract_json_str<'a>(s: &'a str, key: &str) -> &'a str {
    let pat = format!("\"{}\":", key);
    let idx = s.find(&pat).unwrap_or_else(|| panic!("missing key {} in {}", key, s)) + pat.len();
    let rest = &s[idx..];
    if let Some(after_q) = rest.strip_prefix('"') {
        let end = after_q.find('"').unwrap();
        &after_q[..end]
    } else {
        let end = rest.find([',', '}']).unwrap();
        &rest[..end]
    }
}

fn extract_json_array<'a>(s: &'a str, key: &str) -> Vec<&'a str> {
    let pat = format!("\"{}\":[", key);
    let idx = s.find(&pat).unwrap_or_else(|| panic!("missing key {}", key)) + pat.len();
    let rest = &s[idx..];
    let end = rest.find(']').unwrap();
    let inner = &rest[..end];
    if inner.is_empty() {
        return Vec::new();
    }
    inner.split(',').map(|t| t.trim_matches('"')).collect()
}

fn parse_diff_state(s: &str) -> DiffState {
    let xs = extract_json_array(s, "x");
    let mut x = [0u64; 31];
    for i in 0..31 {
        x[i] = xs[i].parse().unwrap();
    }
    let v_lo = extract_json_array(s, "v_lo");
    let v_hi = extract_json_array(s, "v_hi");
    let mut v = [0u128; 32];
    for i in 0..32 {
        let lo: u64 = v_lo[i].parse().unwrap();
        let hi: u64 = v_hi[i].parse().unwrap();
        v[i] = (lo as u128) | ((hi as u128) << 64);
    }
    let ram_slice: Vec<u8> = extract_json_array(s, "ram_slice")
        .into_iter()
        .map(|t| t.parse().unwrap())
        .collect();
    DiffState {
        x,
        sp: extract_json_str(s, "sp").parse().unwrap(),
        pc: extract_json_str(s, "pc").parse().unwrap(),
        pstate: extract_json_str(s, "pstate").parse().unwrap(),
        fpsr: extract_json_str(s, "fpsr").parse().unwrap(),
        v,
        insn_count: extract_json_str(s, "insn_count").parse().unwrap(),
        exit_reason: extract_json_str(s, "exit_reason").parse().unwrap(),
        exit_arg: extract_json_str(s, "exit_arg").parse().unwrap(),
        ram_slice,
        slow_loads: extract_json_str(s, "slow_loads").parse().unwrap(),
        slow_stores: extract_json_str(s, "slow_stores").parse().unwrap(),
        interp_calls: extract_json_str(s, "interp_calls").parse().unwrap(),
        dc_zva_calls: extract_json_str(s, "dc_zva_calls").parse().unwrap(),
    }
}

fn assert_diff_exact(
    name: &str,
    insns: &[u32],
    init_fn: impl FnOnce(&mut Cpu, &mut TestBus),
    opts_fn: impl FnOnce(&mut CompileOptions),
    dump_ram_off: usize,
    dump_ram_len: usize,
    prepopulate_tlb: bool,
) -> DiffState {
    assert_diff_exact_ext(
        name,
        insns,
        init_fn,
        opts_fn,
        dump_ram_off,
        dump_ram_len,
        prepopulate_tlb,
        &HarnessExtra::default(),
    )
}

#[allow(clippy::too_many_arguments)]
fn assert_diff_exact_ext(
    name: &str,
    insns: &[u32],
    init_fn: impl FnOnce(&mut Cpu, &mut TestBus),
    opts_fn: impl FnOnce(&mut CompileOptions),
    dump_ram_off: usize,
    dump_ram_len: usize,
    prepopulate_tlb: bool,
    extra: &HarnessExtra,
) -> DiffState {
    let mut bus = TestBus::new();
    let mut cpu_ref = Cpu::new();
    let mut opts = CompileOptions {
        base_va: GUEST_RAM_BASE + 0x4000, // 16 KiB aligned!
        page_size: 4096,
        entry_offsets: vec![0],
        ..Default::default()
    };
    opts_fn(&mut opts);
    let code_va = opts.base_va;
    let halt_va = code_va + (insns.len() as u64) * 4;
    cpu_ref.pc = code_va;
    cpu_ref.pstate = PSTATE_EL1H_MASKED;
    cpu_ref.sys.cpacr_el1 = 3 << 20;
    cpu_ref.write_sp(GUEST_RAM_BASE + 0x2_0000);
    bus.write_insns(code_va, insns);
    bus.write_insns(halt_va, &[0xD400_0002]);

    init_fn(&mut cpu_ref, &mut bus);
    let init_snap_cpu = {
        let mut c = Cpu::new();
        c.restore(cpu_ref.snapshot());
        c
    };
    let init_ram = bus.ram.clone();

    let code_off = (code_va - GUEST_RAM_BASE) as usize;
    let compiled = compile_page(&init_ram[code_off..code_off + opts.page_size as usize], &opts)
        .unwrap_or_else(|e| panic!("[{}] compile_page failed: {:?}", name, e));

    let mut ref_steps = 0u64;
    while cpu_ref.pc != halt_va && ref_steps < 200_000 {
        cpu_ref.step_batch(&mut bus, 1);
        ref_steps += 1;
    }
    assert_eq!(cpu_ref.pc, halt_va, "[{}] reference interpreter did not reach halt_va", name);

    let page_spec = PageSpec {
        base_va: code_va,
        wasm_bytes: compiled.wasm_bytes,
        entry_offsets: compiled.block_entries.iter().map(|&(o, _)| o).collect(),
        is_smc_protected: false,
    };
    let jit = run_in_v8_ext(
        &[page_spec],
        &init_snap_cpu,
        &init_ram,
        halt_va,
        opts.page_size.trailing_zeros(),
        50_000,
        false,
        prepopulate_tlb,
        opts.chain_mode,
        &[],
        &[],
        dump_ram_off,
        dump_ram_len,
        extra,
    );

    for r in 0..31 {
        assert_eq!(
            jit.x[r], cpu_ref.x[r],
            "[{}] X{} mismatch: jit=0x{:016x} ref=0x{:016x}",
            name, r, jit.x[r], cpu_ref.x[r]
        );
    }
    assert_eq!(jit.sp, cpu_ref.read_sp(), "[{}] SP mismatch", name);
    assert_eq!(jit.pc, cpu_ref.pc, "[{}] PC mismatch", name);
    assert_eq!(
        jit.pstate, cpu_ref.pstate,
        "[{}] PSTATE mismatch: jit=0x{:016x} ref=0x{:016x}",
        name, jit.pstate, cpu_ref.pstate
    );
    assert_eq!(
        jit.fpsr, cpu_ref.fpsr,
        "[{}] FPSR mismatch: jit=0x{:08x} ref=0x{:08x}",
        name, jit.fpsr, cpu_ref.fpsr
    );
    for r in 0..32 {
        assert_eq!(
            jit.v[r], cpu_ref.v[r],
            "[{}] V{} mismatch: jit=0x{:032x} ref=0x{:032x}",
            name, r, jit.v[r], cpu_ref.v[r]
        );
    }
    assert_eq!(jit.insn_count, cpu_ref.insn_count, "[{}] insn_count mismatch", name);
    if dump_ram_len > 0 {
        let ref_slice = &bus.ram[dump_ram_off..dump_ram_off + dump_ram_len];
        assert_eq!(jit.ram_slice.as_slice(), ref_slice, "[{}] guest RAM mismatch!", name);
    }
    jit
}

// ============================================================================
// 1. Integer ALU, Shifts, Bitfields, MUL/MULH/DIV, RBIT/REV/CLZ/CLS
// ============================================================================
#[test]
fn diff_integer_alu_bitfields_mul_div() {
    let insns = [
        0x9100_A400, // add x0, x0, #41
        0xD140_0821, // sub x1, x1, #(2 << 12)
        0xB100_0C42, // adds x2, x2, #3
        0xF100_0463, // subs x3, x3, #1
        0x8B01_0C04, // add x4, x0, x1, lsl #3
        0xCB42_0865, // sub x5, x3, x2, lsr #2
        0x8B21_4C06, // add x6, x0, w1, uxtw #3
        0xCB22_CC67, // sub x7, x3, w2, sxtw #3
        0x9240_3C08, // and x8, x0, #0xffff
        0xB240_1C29, // orr x9, x1, #0xff
        0xD240_044A, // eor x10, x2, #3
        0xAA23_0C4B, // orn x11, x2, x3, lsl #3
        0x8A21_080C, // bic x12, x0, x1, lsl #2
        0xCA22_142D, // eon x13, x1, x2, lsl #5
        0xD28A_BCDE, // movz x30, #0x55e6
        0x92A0_002E, // movn x14, #1, lsl #16
        0xF2C1_234E, // movk x14, #0x091a, lsl #32
        0x1000_010F, // adr x15, +32
        0x9000_0030, // adrp x16, +4096
        0xD344_FC11, // lsr x17, x0, #4
        0x9343_FC32, // asr x18, x1, #3
        0xB344_1C53, // bfm x19, x2, #4, #7
        0x93C1_1C04, // extr x4, x0, x1, #7
        0x93C0_3005, // ror x5, x0, #12
        0x9AC3_2006, // lslv x6, x0, x3
        0x9AC3_2407, // lsrv x7, x0, x3
        0x9AC3_2828, // asrv x8, x1, x3
        0x9AC3_2C09, // rorv x9, x0, x3
        0x9B01_7C0A, // mul x10, x0, x1
        0x9B02_0C0B, // madd x11, x0, x2, x3
        0x9B02_8C0C, // msub x12, x0, x2, x3
        0x9B22_7C2D, // smull x13, w1, w2
        0x9BA2_7C2E, // umull x14, w1, w2
        0x9B42_7C2F, // smulh x15, x1, x2
        0x9BC2_7C30, // umulh x16, x1, x2
        0x9AC2_0811, // udiv x17, x0, x2
        0x9AC2_0C32, // sdiv x18, x1, x2
        0x9AD8_0813, // udiv x19, x0, x24 (div by 0 -> 0)
        0x9AD9_0F34, // sdiv x20, x25, x25
        0x9ADA_0F35, // sdiv x21, x25, x26 (MIN / -1 -> MIN)
        0xDAC0_1016, // clz x22, x0
        0xDAC0_1437, // cls x23, x1
        0xDAC0_0000, // rbit x0, x0
        0xDAC0_0C21, // rev x1, x1
        0xDAC0_0442, // rev16 x2, x2
        0xDAC0_0863, // rev32 x3, x3
        0xB100_049F, // cmn x4, #1
        0xBA05_0086, // adcs x6, x4, x5
        0xFA05_00C7, // sbcs x7, x6, x5
    ];

    assert_diff_exact(
        "integer_alu_bitfields_mul_div",
        &insns,
        |cpu, _| {
            cpu.x[0] = 0x1234_5678_9ABC_DEF0;
            cpu.x[1] = 0xFEDC_BA98_7654_3210;
            cpu.x[2] = 0x0000_0000_0012_3457;
            cpu.x[3] = 19;
            cpu.x[19] = 0xAAAA_BBBB_CCCC_DDDD;
            cpu.x[24] = 0;
            cpu.x[25] = i64::MIN as u64;
            cpu.x[26] = u64::MAX;
        },
        |_| {},
        0,
        0,
        true,
    );
}

// ============================================================================
// 2. Compare-Branch Fusion, CSEL/CSINC/CSINV/CSNEG, CCMP/CCMN, Mid-Loop Budget
// ============================================================================
#[test]
fn diff_compare_branch_csel_ccmp_and_midloop_budget() {
    let insns = [
        0xEB01_001F, // cmp x0, x1
        0x9A83_B044, // csel x4, x2, x3, lt
        0x9A83_A045, // csel x5, x2, x3, ge
        0x9A83_4046, // csel x6, x2, x3, mi
        0x9A83_5047, // csel x7, x2, x3, pl
        0x9A83_6048, // csel x8, x2, x3, vs
        0x9A83_2049, // csel x9, x2, x3, cs
        0x9A83_844A, // csinc x10, x2, x3, hi
        0xDA83_904B, // csinv x11, x2, x3, ls
        0xDA83_C44C, // csneg x12, x2, x3, gt
        0xF100_285F, // cmp x2, #10
        0x9100_0400, // add x0, x0, #1
        0x9A83_D04D, // csel x13, x2, x3, le
        0xFA41_0805, // ccmp x0, x1, #5, eq
        0x9A83_004E, // csel x14, x2, x3, eq
        0xD280_032F, // mov x15, #25
        0xF240_01FF, // tst x15, #1
        0x5400_0060, // b.eq +12
        0x9100_1DC0, // add x0, x14, #7
        0x1400_0002, // b +8
        0xD100_0DC0, // sub x0, x14, #3
        0x8B00_01CE, // add x14, x14, x0
        0xF100_05EF, // subs x15, x15, #1
        0x54FF_FF21, // b.ne -28
    ];

    assert_diff_exact(
        "compare_branch_csel_ccmp_diamond",
        &insns,
        |cpu, _| {
            cpu.x[0] = i64::MIN as u64;
            cpu.x[1] = 1;
            cpu.x[2] = 0x1111;
            cpu.x[3] = 0x2222;
        },
        |opts| {
            opts.page_size = 16384; // test 16 KiB XNU granule!
        },
        0,
        0,
        true,
    );

    // Mid-loop BudgetExpired exact NZCV verification
    let loop_insns = [
        0x8B01_0000, // add x0, x0, x1
        0xF100_0442, // subs x2, x2, #1
        0x54FF_FFC1, // b.ne -8
    ];
    let mut bus = TestBus::new();
    let mut cpu_ref = Cpu::new();
    let code_va = GUEST_RAM_BASE + 0x4000;
    let halt_va = code_va + 12;
    cpu_ref.pc = code_va;
    cpu_ref.pstate = PSTATE_EL1H_MASKED;
    cpu_ref.x[0] = 5;
    cpu_ref.x[1] = 7;
    cpu_ref.x[2] = 50;
    bus.write_insns(code_va, &loop_insns);
    bus.write_insns(halt_va, &[0xD400_0002]);
    let init_ram = bus.ram.clone();
    let mut init_cpu = Cpu::new();
    init_cpu.restore(cpu_ref.snapshot());

    let opts = CompileOptions {
        base_va: code_va,
        page_size: 4096,
        entry_offsets: vec![0],
        ..Default::default()
    };
    let compiled = compile_page(&init_ram[0x4000..0x5000], &opts).unwrap();
    let page = PageSpec {
        base_va: code_va,
        wasm_bytes: compiled.wasm_bytes,
        entry_offsets: vec![0],
        is_smc_protected: false,
    };
    let jit = run_in_v8(&[page], &init_cpu, &init_ram, halt_va, 12, 30, true, true, ChainMode::ExactPc, &[], &[], 0, 0);
    assert_eq!(jit.exit_reason, EXIT_BUDGET_EXPIRED);
    cpu_ref.step_batch(&mut bus, jit.insn_count);
    assert_eq!(jit.x[0], cpu_ref.x[0]);
    assert_eq!(jit.x[2], cpu_ref.x[2]);
    assert_eq!(jit.pc, cpu_ref.pc);
    assert_eq!(jit.pstate, cpu_ref.pstate);
}

// ============================================================================
// 3. Loads/Stores, SP/X29 Cache, Page-Cross, LSE, DC ZVA, Excl/CLREX, InterpOne Continue
// ============================================================================
#[test]
fn diff_memory_sp_fp_cache_page_cross_lse_dc_zva() {
    let insns = [
        0xA9BF_7BFD, // stp x29, x30, [sp, #-16]!
        0x9100_03FD, // mov x29, sp
        0xF900_07A0, // str x0, [x29, #8]
        0xF940_07A1, // ldr x1, [x29, #8]
        0x3900_0040, // strb w0, [x2]
        0x7900_0440, // strh w0, [x2, #2]
        0xB900_0440, // str w0, [x2, #4]
        0xF800_8440, // str x0, [x2], #8
        0xF81F_8443, // str x3, [x2, #-8]!
        0x3940_0044, // ldrb w4, [x2]
        0x3980_0045, // ldrsb x5, [x2]
        0x7980_0446, // ldrsh x6, [x2, #2]
        0xB980_0447, // ldrsw x7, [x2, #4]
        0xF868_6849, // ldr x9, [x2, x8]
        0xF840_004A, // ldur x10, [x2, #0]
        0xF900_0160, // str x0, [x11] (crosses 4K boundary!)
        0xF940_016C, // ldr x12, [x11]
        0xA900_0560, // stp x0, x1, [x11]
        0xA940_3D6D, // ldp x13, x15, [x11]
        0xC89F_FC40, // stlr x0, [x2]
        0xC8DF_FC50, // ldar x16, [x2]
        0xF823_0051, // ldadd x3, x17, [x2]
        0xF823_8052, // swp x3, x18, [x2]
        0xC8B2_7C53, // cas x18, x19, [x2]
        0xC8A3_7C53, // cas x3, x19, [x2]
        0xF940_0054, // ldr x20, [x2]
        0xD50B_7435, // dc zva, x21
        0xA8C1_7BFD, // ldp x29, x30, [sp], #16
    ];

    for &prepopulate in &[false, true] {
        let jit = assert_diff_exact(
            if prepopulate { "memory_warm_tlb" } else { "memory_cold_tlb" },
            &insns,
            |cpu, bus| {
                cpu.x[0] = 0x8192_A3B4_C5D6_E7F8;
                cpu.x[2] = GUEST_RAM_BASE + 0x1_0000;
                cpu.x[3] = 0x0011_2233_4455_6677;
                cpu.x[8] = 0;
                cpu.x[11] = GUEST_RAM_BASE + 0x1_0FFD;
                cpu.x[19] = 0xCAFE_BABE_DEAD_BEEF;
                cpu.x[21] = GUEST_RAM_BASE + 0x1_2013;
                cpu.x[29] = 0x1234;
                cpu.x[30] = 0x5678;
                bus.ram[0x1_2000..0x1_2040].fill(0xCC);
                bus.ram[0x1_2040] = 0xEE;
            },
            |_| {},
            0x1_0000,
            0x2080,
            prepopulate,
        );
        assert!(jit.slow_loads > 0 && jit.slow_stores > 0);
        if !prepopulate {
            assert!(jit.dc_zva_calls >= 1);
        }
    }

    // Verify `jit_interp_one` returning 0 (continue mid-block) flushes NZCV & GPRs and reloads cleanly!
    let mrs_insns = [
        0xF100_0821, // subs x1, x1, #2  (lazy flags!)
        0xD53B_4200, // mrs x0, nzcv     (falls back to jit_interp_one -> returns 0!)
        0x9100_0400, // add x0, x0, #1   (executes natively after reload!)
    ];
    let jit_mrs = assert_diff_exact_ext(
        "interp_one_continue_mrs",
        &mrs_insns,
        |cpu, _| {
            cpu.x[1] = 1; // 1 - 2 = -1 -> N=1, Z=0, C=0, V=0 -> 0x8000_0000!
        },
        |_| {},
        0,
        0,
        true,
        &HarnessExtra {
            excl_valid: 0,
            continue_interp_mrs: true,
        },
    );
    assert_eq!(jit_mrs.interp_calls, 2); // 1 for MRS (returned 0 & continued!) + 1 for HVC #0 halt sentinel
    assert_eq!(jit_mrs.x[0], 0x8000_0001);

    // Verify `excl_valid=1` with non-matching granule stays on inline fastpath (0 slow_store) and `CLREX` works!
    let excl_insns = [
        0xF900_0040, // str x0, [x2] -> excl_valid==1, unrelated granule -> stays inline!
        0xD503_3F5F, // clrex
        0xF900_0440, // str x0, [x2, #8] -> excl_valid==0 -> fastpath!
    ];
    let jit_excl = assert_diff_exact_ext(
        "excl_valid_and_clrex",
        &excl_insns,
        |cpu, _| {
            cpu.x[0] = 0x1122_3344_5566_7788;
            cpu.x[2] = GUEST_RAM_BASE + 0x1_0000;
        },
        |_| {},
        0x1_0000,
        16,
        true,
        &HarnessExtra {
            excl_valid: 1,
            continue_interp_mrs: false,
        },
    );
    assert_eq!(jit_excl.slow_stores, 0);
}

// ============================================================================
// 4. Scalar FP + Exact IEEE-754 FMA (Normal, Cancellation, Halfway-Ties, Subnormal)
// ============================================================================
#[test]
fn diff_scalar_fp_and_exact_fma() {
    let insns = [
        0x1E6E_1000, // fmov d0, #1.5
        0x1E60_3001, // fmov d1, #2.125
        0x1E61_2802, // fadd d2, d0, d1
        0x1E61_3803, // fsub d3, d0, d1
        0x1E61_0804, // fmul d4, d0, d1
        0x1E61_1805, // fdiv d5, d0, d1
        0x1E61_C0A6, // fsqrt d6, d5
        0x1E60_C067, // fabs d7, d3
        0x1E61_4008, // fneg d8, d0
        0x1E61_5809, // fmin d9, d0, d1
        0x1E61_480A, // fmax d10, d0, d1
        0x1E61_780B, // fminnm d11, d0, d1
        0x1E61_680C, // fmaxnm d12, d0, d1
        0x1F51_4A0D, // fmadd d13, d16, d17, d18
        0x1F51_CA0E, // fmsub d14, d16, d17, d18
        0x1F71_4A0F, // fnmadd d15, d16, d17, d18
        0x1F71_CA13, // fnmsub d19, d16, d17, d18
        0x1F15_5A94, // fmadd s20, s20, s21, s22
        0x1F35_5A97, // fnmadd s23, s20, s21, s22
        // f32 subnormal FMA (V28, V29, V30)!
        0x1F1D_7B9C, // fmadd s28, s28, s29, s30
        // f64 -0.0 * 1.0 + (-0.0) = -0.0 sign test (V31)
        0x1F5F_7FFF, // fmadd d31, d31, d31, d31
        0x1E61_2000, // fcmp d0, d1
        0x1E61_BC18, // fcsel d24, d0, d1, lt
        0x1E62_4000, // fcvt s0, d0
        0x1E22_C001, // fcvt d1, s0
        0x9E62_0025, // scvtf d5, x1
        0x9E63_0046, // ucvtf d6, x2
        0x9E78_00A0, // fcvtzs x0, d5
        0x9E79_00C1, // fcvtzu x1, d6
        0x9E66_01A2, // fmov x2, d13
        0x9E67_0063, // fmov d3, x3
        0xFD00_008D, // str d13, [x4]
        0xFD40_0099, // ldr d25, [x4]
        0x6D00_3C8E, // stp d14, d15, [x4]
        0x6D40_6C9A, // ldp d26, d27, [x4]
    ];

    for &enable_simd in &[true, false] {
        assert_diff_exact(
            if enable_simd { "scalar_fp_simd_on" } else { "scalar_fp_simd_off" },
            &insns,
            |cpu, _| {
                cpu.x[1] = (-123456789i64) as u64;
                cpu.x[2] = 987654321;
                cpu.x[3] = core::f64::consts::PI.to_bits();
                cpu.x[4] = GUEST_RAM_BASE + 0x1_4000;
                // f64 cancellation: (1 + 2^-27) * (1 - 2^-27) + (-1.0) = -2^-54
                let a = 1.0f64 + f64::from_bits(0x3E40_0000_0000_0000);
                let b = 1.0f64 - f64::from_bits(0x3E40_0000_0000_0000);
                cpu.v[16] = a.to_bits() as u128;
                cpu.v[17] = b.to_bits() as u128;
                cpu.v[18] = (-1.0f64).to_bits() as u128;
                // f32 cancellation
                cpu.v[20] = (1.0f32 + 2.0f32.powi(-12)).to_bits() as u128;
                cpu.v[21] = (1.0f32 - 2.0f32.powi(-12)).to_bits() as u128;
                cpu.v[22] = (-1.0f32).to_bits() as u128;
                // f32 subnormal + double-rounding tie trap!
                cpu.v[28] = f32::from_bits(0x0000_0003).to_bits() as u128;
                cpu.v[29] = 1.5f32.to_bits() as u128;
                cpu.v[30] = f32::from_bits(0x0000_0001).to_bits() as u128;
                // -0.0 test
                cpu.v[31] = (-0.0f64).to_bits() as u128;
            },
            |opts| {
                opts.enable_simd = enable_simd;
            },
            0x1_4000,
            64,
            true,
        );
    }
}

// ============================================================================
// 5. AdvSIMD `v128`: Full 128-bit Q AND 64-bit D (upper-half zeroing!) Suite
// ============================================================================
#[test]
fn diff_advsimd_v128_full_suite() {
    let insns = [
        0xAC40_0400, // ldp q0, q1, [x0]
        0x4C40_7022, // ld1 {v2.16b}, [x1]
        0x4E21_8403, // add v3.16b, v0.16b, v1.16b
        0x6E61_8404, // sub v4.8h, v0.8h, v1.8h
        0x4EA1_9C05, // mul v5.4s, v0.4s, v1.4s
        0x4E21_9C06, // mul v6.16b, v0.16b, v1.16b
        0x4EE1_8407, // add v7.2d, v0.2d, v1.2d
        0x4E21_1C08, // and v8.16b, v0.16b, v1.16b
        0x4EA1_1C09, // orr v9.16b, v0.16b, v1.16b
        0x6E21_1C0A, // eor v10.16b, v0.16b, v1.16b
        0x4E61_1C0B, // bic v11.16b, v0.16b, v1.16b
        0x6E20_580C, // not v12.16b, v0.16b
        0x6E61_1C0D, // bsl v13.16b, v0.16b, v1.16b
        0x6EA1_1C0E, // bit v14.16b, v0.16b, v1.16b
        0x6EE1_1C0F, // bif v15.16b, v0.16b, v1.16b
        0x4F0B_5410, // shl v16.16b, v0.16b, #3
        0x6F0D_0411, // ushr v17.16b, v0.16b, #3
        0x4F0D_0412, // sshr v18.16b, v0.16b, #3
        0x6F08_0413, // ushr v19.16b, v0.16b, #8 (shift == esize!)
        0x4F08_0414, // sshr v20.16b, v0.16b, #8 (shift == esize!)
        0x6EA1_8C15, // cmeq v21.4s, v0.4s, v1.4s
        0x4EA1_3416, // cmgt v22.4s, v0.4s, v1.4s
        0x6EE1_3417, // cmhi v23.2d, v0.2d, v1.2d
        0x6EE1_3C18, // cmhs v24.2d, v0.2d, v1.2d
        0x4E21_D419, // fadd v25.4s, v0.4s, v1.4s
        0x6E21_DC1A, // fmul v26.4s, v0.4s, v1.4s
        0x4E21_CC1B, // fmla v27.4s, v0.4s, v1.4s
        0x4E04_0C40, // dup v0.4s, w2
        0x4E0C_1C60, // ins v0.s[1], w3
        0x4E08_3C04, // umov x4, v0.d[0]
        0x4E02_2C05, // smov x5, v0.h[0]
        0x4F00_E55C, // movi v28.16b, #0x0a
        0x6E01_181D, // ext v29.16b, v0.16b, v1.16b, #3
        0x4E01_181E, // uzp1 v30.16b, v0.16b, v1.16b
        0x4E01_381F, // zip1 v31.16b, v0.16b, v1.16b
        0x4E20_5842, // cnt v2.16b, v2.16b
        // 64-bit Q=0 variants (MUST zero upper 64 bits of Vd!)
        0x0E21_8403, // add v3.8b, v0.8b, v1.8b
        0x2E01_1804, // ext v4.8b, v0.8b, v1.8b, #3
        0x0E20_5845, // cnt v5.8b, v2.8b
        0x0E01_2806, // trn1 v6.8b, v0.8b, v1.8b
        0xAC00_745C, // stp q28, q29, [x2]
        0x4C00_7062, // st1 {v2.16b}, [x3]
    ];

    assert_diff_exact(
        "advsimd_v128_full_suite",
        &insns,
        |cpu, bus| {
            let src = GUEST_RAM_BASE + 0x1_6000;
            let dst = GUEST_RAM_BASE + 0x1_7000;
            cpu.x[0] = src;
            cpu.x[1] = src + 32;
            cpu.x[2] = dst;
            cpu.x[3] = dst + 32;
            let f0: [f32; 4] = [1.5, -2.25, 3.75, -0.5];
            let f1: [f32; 4] = [0.5, 4.0, -1.25, 2.0];
            for i in 0..4 {
                bus.ram[0x1_6000 + i * 4..0x1_6000 + i * 4 + 4].copy_from_slice(&f0[i].to_bits().to_le_bytes());
                bus.ram[0x1_6010 + i * 4..0x1_6010 + i * 4 + 4].copy_from_slice(&f1[i].to_bits().to_le_bytes());
            }
            for i in 0..16 {
                bus.ram[0x1_6020 + i] = (i as u8).wrapping_mul(17).wrapping_add(0x83);
            }
            cpu.v[3] = 0xDEAD_BEEF_CAFE_BABE_1111_2222_3333_4444;
            cpu.v[4] = 0xDEAD_BEEF_CAFE_BABE_5555_6666_7777_8888;
            cpu.v[5] = 0xDEAD_BEEF_CAFE_BABE_9999_AAAA_BBBB_CCCC;
            cpu.v[6] = 0xDEAD_BEEF_CAFE_BABE_DDDD_EEEE_FFFF_0000;
            cpu.v[13] = 0xF0F0_0F0F_AAAA_5555_1234_5678_9ABC_DEF0;
            cpu.v[14] = 0x1122_3344_5566_7788_99AA_BBCC_DDEE_FF00;
            cpu.v[15] = 0x0102_0304_0506_0708_090A_0B0C_0D0E_0F10;
            cpu.v[27] = (10.0f32.to_bits() as u128) | ((20.0f32.to_bits() as u128) << 32);
        },
        |_| {},
        0x1_7000,
        64,
        true,
    );
}

// ============================================================================
// 6. Cross-Page `BL`/`RET`/`BLR`/`RETAA`/`BRAA` + Intra-Page `BL`/`RET`
// ============================================================================
#[test]
fn diff_cross_page_tail_call_pic_and_intra_page_bl_ret() {
    let page0_va = GUEST_RAM_BASE + 0x1000;
    let page1_va = GUEST_RAM_BASE + 0x2000;
    let page2_va = GUEST_RAM_BASE + 0x3000;

    // Page 0:
    //   0: bl +0x1000 (page1_va -> cross-page!)
    //   4: blr x5     (page2_va -> cross-page PIC!)
    //   8: bl +16     (offset 24 -> INTRA-page helper!)
    //  12: subs x2, x2, #1
    //  16: b.ne -16 (0)
    //  20: hvc #0 (halt)
    //  24: add x0, x0, #11; ret (INTRA-page RET back to offset 12!)
    let page0_insns = [
        0x9400_0400, // bl +4096 (page1_va)
        0xD63F_00A0, // blr x5   (page2_va)
        0x9400_0004, // bl +16   (offset 24, intra-page!)
        0xF100_0442, // subs x2, x2, #1
        0x54FF_FF81, // b.ne -16 (0)
        0xD400_0002, // hvc #0 (halt sentinel at off 20!)
        0x9100_2C00, // off 24: add x0, x0, #11
        0xD65F_03C0, // off 28: ret
    ];
    let halt_va = page0_va + 20;

    // Page 1: add x0, x0, #3; ret
    let page1_insns = [0x9100_0C00, 0xD65F_03C0];
    // Page 2: add x0, x0, #5; retaa
    let page2_insns = [0x9100_1400, 0xD65F_0BFF];

    let mut bus = TestBus::new();
    let mut cpu_ref = Cpu::new();
    cpu_ref.pc = page0_va;
    cpu_ref.pstate = PSTATE_EL1H_MASKED;
    cpu_ref.x[0] = 10;
    cpu_ref.x[2] = 100;
    cpu_ref.x[5] = page2_va;
    bus.write_insns(page0_va, &page0_insns);
    bus.write_insns(page1_va, &page1_insns);
    bus.write_insns(page2_va, &page2_insns);

    let init_ram = bus.ram.clone();
    let mut init_cpu = Cpu::new();
    init_cpu.restore(cpu_ref.snapshot());

    while cpu_ref.pc != halt_va {
        cpu_ref.step_batch(&mut bus, 1);
    }

    for &chain_mode in &[ChainMode::ExactPc, ChainMode::PageBase] {
        let mut specs = Vec::new();
        for &(va, off_in_ram, entries) in &[
            (page0_va, 0x1000usize, &[0u32][..]),
            (page1_va, 0x2000usize, &[0u32][..]),
            (page2_va, 0x3000usize, &[0u32][..]),
        ] {
            let opts = CompileOptions {
                base_va: va,
                page_size: 4096,
                entry_offsets: entries.to_vec(),
                chain_mode,
                ..Default::default()
            };
            let c = compile_page(&init_ram[off_in_ram..off_in_ram + 4096], &opts).unwrap();
            specs.push(PageSpec {
                base_va: va,
                wasm_bytes: c.wasm_bytes,
                entry_offsets: c.block_entries.iter().map(|&(o, _)| o).collect(),
                is_smc_protected: false,
            });
        }

        let jit = run_in_v8(&specs, &init_cpu, &init_ram, halt_va, 12, 10_000, false, true, chain_mode, &[], &[], 0, 0);
        assert_eq!(jit.x[0], 10 + 100 * (3 + 5 + 11));
        assert_eq!(jit.x[0], cpu_ref.x[0]);
        assert_eq!(jit.x[2], cpu_ref.x[2]);
        assert_eq!(jit.x[30], cpu_ref.x[30]);
        assert_eq!(jit.pc, cpu_ref.pc);
        assert_eq!(jit.pstate, cpu_ref.pstate);
        assert_eq!(jit.insn_count, cpu_ref.insn_count);
    }

    // ALSO verify `BRAA X16, X17` (0xD71F_0A11, bit24=1!) compiles natively with 0 fallbacks and jumps to X16!
    let braa_va = GUEST_RAM_BASE + 0x5000;
    let braa_target = braa_va + 16;
    let braa_insns = [
        0xD71F_0A11, // braa x16, x17 (bit24==1!)
        0x9100_0400, // skipped
        0x9100_0400, // skipped
        0x9100_0400, // skipped
        0x9100_2800, // target (+16): add x0, x0, #10
        0xD400_0002, // halt (+20)
    ];
    let mut b2 = TestBus::new();
    b2.write_insns(braa_va, &braa_insns);
    let mut c2 = Cpu::new();
    c2.pc = braa_va;
    c2.pstate = PSTATE_EL1H_MASKED;
    c2.x[0] = 32;
    c2.x[16] = braa_target;
    c2.x[17] = 0;
    let opts = CompileOptions {
        base_va: braa_va,
        page_size: 4096,
        entry_offsets: vec![0, 16],
        ..Default::default()
    };
    let comp = compile_page(&b2.ram[0x5000..0x6000], &opts).unwrap();
    assert_eq!(comp.stats.num_fallbacks, 1, "only HVC halt should be fallback; BRAA must compile natively!");
    let jit_braa = run_in_v8(
        &[PageSpec {
            base_va: braa_va,
            wasm_bytes: comp.wasm_bytes,
            entry_offsets: comp.block_entries.iter().map(|&(o, _)| o).collect(),
            is_smc_protected: false,
        }],
        &c2,
        &b2.ram,
        braa_va + 20,
        12,
        1000,
        false,
        true,
        ChainMode::ExactPc,
        &[],
        &[],
        0,
        0,
    );
    assert_eq!(jit_braa.x[0], 42);
    assert_eq!(jit_braa.pc, braa_va + 20);
}

// ============================================================================
// 7. SMC Write-to-Code-Page Trap + Data Abort Fault
// ============================================================================
#[test]
fn diff_smc_and_fault_traps() {
    let code_va = GUEST_RAM_BASE + 0x1000;
    let smc_insns = [
        0x9100_0400, // add x0, x0, #1
        0xF900_0020, // str x0, [x1]
        0x9100_0800, // add x0, x0, #2 (must NOT execute!)
    ];
    let mut bus = TestBus::new();
    bus.write_insns(code_va, &smc_insns);
    let mut cpu = Cpu::new();
    cpu.pc = code_va;
    cpu.pstate = PSTATE_EL1H_MASKED;
    cpu.x[0] = 41;
    cpu.x[1] = code_va + 0x100;

    let opts = CompileOptions {
        base_va: code_va,
        page_size: 4096,
        entry_offsets: vec![0],
        ..Default::default()
    };
    let c = compile_page(&bus.ram[0x1000..0x2000], &opts).unwrap();
    let spec = PageSpec {
        base_va: code_va,
        wasm_bytes: c.wasm_bytes,
        entry_offsets: vec![0],
        is_smc_protected: true,
    };

    let jit_smc = run_in_v8(&[spec], &cpu, &bus.ram, code_va + 12, 12, 1000, false, true, ChainMode::ExactPc, &[], &[], 0, 0);
    assert_eq!(jit_smc.exit_reason, EXIT_SMC_WRITE);
    assert_eq!(jit_smc.x[0], 42);
    assert_eq!(jit_smc.pc, code_va + 4);
    assert_eq!(jit_smc.exit_arg, code_va + 0x100);
    assert_eq!(jit_smc.slow_stores, 1);

    // Unmapped page Data Abort (`EXIT_FAULT_OR_TRAP`)
    let unmapped_va = GUEST_RAM_BASE + 0x3_0000;
    cpu.x[1] = unmapped_va;
    let c2 = compile_page(&bus.ram[0x1000..0x2000], &opts).unwrap();
    let spec2 = PageSpec {
        base_va: code_va,
        wasm_bytes: c2.wasm_bytes,
        entry_offsets: vec![0],
        is_smc_protected: false,
    };
    let jit_fault = run_in_v8(
        &[spec2],
        &cpu,
        &bus.ram,
        code_va + 12,
        12,
        1000,
        false,
        true,
        ChainMode::ExactPc,
        &[],
        &[unmapped_va],
        0,
        0,
    );
    assert_eq!(jit_fault.exit_reason, EXIT_FAULT_OR_TRAP);
    assert_eq!(jit_fault.pc, code_va + 4);
    assert_eq!(jit_fault.exit_arg, unmapped_va);
}

// ============================================================================
// 8. Multi-Seed Randomized Differential Instruction-Stream Fuzzer (1,200+ ops!)
// ============================================================================
#[test]
fn diff_randomized_instruction_fuzz() {
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
    }

    for seed_idx in 0..6u64 {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15u64.wrapping_mul(seed_idx + 1).wrapping_add(0x1337));
        let mut insns = Vec::with_capacity(220);

        for _ in 0..200 {
            let rd = (rng.next() % 12) as u32;
            let rn = (rng.next() % 12) as u32;
            let rm = (rng.next() % 12) as u32;
            let sf = (rng.next() & 1) as u32;
            let kind = rng.next() % 16;
            let insn = match kind {
                0 => {
                    let op = (rng.next() & 1) as u32;
                    let s = (rng.next() & 1) as u32;
                    let imm12 = (rng.next() & 0xFFF) as u32;
                    (sf << 31) | (op << 30) | (s << 29) | (0b100010 << 23) | (imm12 << 10) | (rn << 5) | rd
                }
                1 => {
                    let op = (rng.next() & 1) as u32;
                    let s = (rng.next() & 1) as u32;
                    let sh = (rng.next() % 3) as u32;
                    let amt = (rng.next() % (if sf != 0 { 64 } else { 32 })) as u32;
                    (sf << 31) | (op << 30) | (s << 29) | (0b01011 << 24) | (sh << 22) | (rm << 16) | (amt << 10) | (rn << 5) | rd
                }
                2 => {
                    let opc = (rng.next() & 3) as u32;
                    let sh = (rng.next() & 3) as u32;
                    let n = (rng.next() & 1) as u32;
                    let amt = (rng.next() % (if sf != 0 { 64 } else { 32 })) as u32;
                    (sf << 31) | (opc << 29) | (0b01010 << 24) | (sh << 22) | (n << 21) | (rm << 16) | (amt << 10) | (rn << 5) | rd
                }
                3 => {
                    let op = (rng.next() & 1) as u32;
                    let op2 = (rng.next() & 1) as u32;
                    let cond = (rng.next() & 0xF) as u32;
                    (sf << 31) | (op << 30) | (0b011010100 << 21) | (rm << 16) | (cond << 12) | (op2 << 10) | (rn << 5) | rd
                }
                4 => {
                    let sub = (rng.next() & 3) as u32;
                    (sf << 31) | (0b0011010110 << 21) | (rm << 16) | ((0b001000 | sub) << 10) | (rn << 5) | rd
                }
                5 => {
                    let o0 = (rng.next() & 1) as u32;
                    let ra = (rng.next() % 12) as u32;
                    (sf << 31) | (0b0011011000 << 21) | (rm << 16) | (o0 << 15) | (ra << 10) | (rn << 5) | rd
                }
                6 => {
                    let sub = (rng.next() & 1) as u32;
                    (sf << 31) | (0b0011010110 << 21) | (rm << 16) | ((0b000010 | sub) << 10) | (rn << 5) | rd
                }
                7 => {
                    let op = [0u32, 1, 2, 4, 5][(rng.next() % 5) as usize];
                    (sf << 31) | (0b1011010110 << 21) | (op << 10) | (rn << 5) | rd
                }
                8 => {
                    let op31 = if (rng.next() & 1) != 0 { 6 } else { 2 };
                    (1u32 << 31) | (0b0011011 << 24) | (op31 << 21) | (rm << 16) | (31 << 10) | (rn << 5) | rd
                }
                9 => {
                    let opc = (rng.next() % 3) as u32;
                    let width = if sf != 0 { 64 } else { 32 };
                    let immr = (rng.next() % width) as u32;
                    let imms = (rng.next() % width) as u32;
                    (sf << 31) | (opc << 29) | (0b100110 << 23) | (sf << 22) | (immr << 16) | (imms << 10) | (rn << 5) | rd
                }
                10 => {
                    let width = if sf != 0 { 64 } else { 32 };
                    let imms = (rng.next() % width) as u32;
                    (sf << 31) | (0b00100111 << 23) | (sf << 22) | (rm << 16) | (imms << 10) | (rn << 5) | rd
                }
                11 => {
                    let op = (rng.next() & 1) as u32;
                    let imm5 = (rng.next() & 31) as u32;
                    let cond = (rng.next() & 15) as u32;
                    let nzcv = (rng.next() & 15) as u32;
                    (sf << 31) | (op << 30) | (1 << 29) | (0b11010010 << 21) | (imm5 << 16) | (cond << 12) | (1 << 11) | (rn << 5) | nzcv
                }
                12 => {
                    // ADC / ADCS / SBC / SBCS
                    let op = (rng.next() & 1) as u32;
                    let s = (rng.next() & 1) as u32;
                    (sf << 31) | (op << 30) | (s << 29) | (0b11010000 << 21) | (rm << 16) | (rn << 5) | rd
                }
                13 => {
                    // Forward skip conditional branch (`B.cond +8`)!
                    let cond = (rng.next() & 15) as u32;
                    0x5400_0040 | cond
                }
                14 => {
                    let off = (rng.next() % 16) as u32;
                    0xF900_0280 | (off << 10) | rd
                }
                _ => {
                    let off = (rng.next() % 16) as u32;
                    0xF940_0280 | (off << 10) | rd
                }
            };
            insns.push(insn);
        }
        // Pad 1 NOP at end so a `B.cond +8` on the last generated insn lands cleanly on halt_va!
        insns.push(0xD503_201F);

        let name = format!("randomized_fuzz_seed_{}", seed_idx);
        assert_diff_exact(
            &name,
            &insns,
            |cpu, bus| {
                let mut s = Rng(0xDEAD_BEEF_CAFE_BABEu64 ^ seed_idx.wrapping_mul(0x517C_C1B7_2722_0A95));
                for slot in cpu.x.iter_mut().take(12) {
                    *slot = s.next();
                }
                cpu.x[20] = GUEST_RAM_BASE + 0x1_8000;
                for i in 0..128 {
                    bus.ram[0x1_8000 + i] = (s.next() & 0xFF) as u8;
                }
            },
            |opts| {
                opts.max_insns_per_block = 48;
            },
            0x1_8000,
            128,
            true,
        );
    }
}

/// Regression test for XNU `_vfs_get_statfs64` lazy-flag bug:
/// 1. `tst w8, w10` -> `stp q0, q0, [sp, #0x40]` -> `b.eq` (must preserve NZCV across SIMD STP fast-TLB hit!)
/// 2. `cmp x0, x1` -> `ldp x0, x2, [sp, #0x40]` -> `b.eq` (must detach lazy lhs on BOTH hot & cold TLB paths!)
#[test]
fn diff_lazy_flags_across_simd_stp_and_int_ldp() {
    // Part 1: exact XNU `_vfs_get_statfs64` pattern with initial Z=1 in PSTATE!
    //   0: movi v0.2d, #0            (0x6F00_E400)
    //   4: tst w8, w10               (0x6A0A_011F)  ; Z=0 (nonzero!)
    //   8: stp q0, q0, [sp, #0x40]   (0xAD02_03E0)  ; SIMD STP fast-TLB hit!
    //  12: b.eq +12 (off 24)         (0x5400_0060)  ; MUST NOT branch!
    //  16: mov x11, #1               (0xD280_002B)
    //  20: b +8 (off 28)             (0x1400_0002)
    //  24: mov x11, #0xBAD           (0xD281_75AB)
    //  28: nop                       (0xD503_201F)
    let simd_stp_insns = [
        0x6F00_E400,
        0x6A0A_011F,
        0xAD02_03E0,
        0x5400_0060,
        0xD280_002B,
        0x1400_0002,
        0xD281_75AB,
        0xD503_201F,
    ];
    let jit1 = assert_diff_exact(
        "lazy_flags_simd_stp_hot_tlb",
        &simd_stp_insns,
        |cpu, bus| {
            // Start with Z=1 in PSTATE so stale l_nzcv would falsely trigger `b.eq`!
            cpu.pstate = PSTATE_EL1H_MASKED | (1 << 30);
            cpu.sp_el1 = GUEST_RAM_BASE + 0x1_8000;
            cpu.x[8] = 0x100; // bit 8 set
            cpu.x[10] = 0x121; // (1<<0)|(1<<5)|(1<<8) -> w8 & w10 != 0 -> Z=0!
            cpu.v[0] = u128::MAX;
            bus.ram[0x1_8040..0x1_8060].fill(0xAA);
        },
        |_| {},
        0x1_8040,
        32,
        true,
    );
    assert_eq!(jit1.x[11], 1);

    // Part 2: `cmp x0, x1` -> `ldp x0, x2, [sp, #0x40]` -> `b.eq` on BOTH hot and cold TLB!
    let int_ldp_insns = [
        0xEB01_001F, // cmp x0, x1               (x0==x1 -> Z=1)
        0xA944_0BE0, // ldp x0, x2, [sp, #0x40]  (overwrites x0 = lazy lhs!)
        0x5400_0060, // b.eq +12                 (MUST branch!)
        0xD281_75AC, // mov x12, #0xBAD
        0x1400_0002, // b +8
        0xD280_004C, // mov x12, #2
        0xD503_201F, // nop
    ];
    for &prepopulate_tlb in &[true, false] {
        let jit2 = assert_diff_exact(
            if prepopulate_tlb { "lazy_flags_int_ldp_hot_tlb" } else { "lazy_flags_int_ldp_cold_tlb" },
            &int_ldp_insns,
            |cpu, bus| {
                cpu.pstate = PSTATE_EL1H_MASKED; // Z=0 initially
                cpu.sp_el1 = GUEST_RAM_BASE + 0x1_8000;
                cpu.x[0] = 0x1234_5678;
                cpu.x[1] = 0x1234_5678;
                bus.ram[0x1_8040..0x1_8050].fill(0x55);
            },
            |_| {},
            0x1_8040,
            16,
            prepopulate_tlb,
        );
        assert_eq!(jit2.x[12], 2);
    }
}

#[test]
fn diff_across_lanes_xtn_crc32_and_fused_ccmp() {
    // 1. AdvSIMD across-lanes (UADDLV/SADDLV/UMAXV/UMINV/SMAXV/SMINV/ADDV) + XTN/XTN2 + CRC32*
    let simd_crc_insns = [
        0x2E30_3801, // uaddlv h1, v0.8b
        0x6E30_3802, // uaddlv h2, v0.16b
        0x0E30_3803, // saddlv h3, v0.8b
        0x4E30_3804, // saddlv h4, v0.16b
        0x2E70_3805, // uaddlv s5, v0.4h
        0x6E70_3806, // uaddlv s6, v0.8h
        0x6EB0_3807, // uaddlv d7, v0.4s
        0x4EB0_3808, // saddlv d8, v0.4s
        0x2E70_A809, // umaxv  h9, v0.4h
        0x6E30_A80A, // umaxv  b10, v0.16b
        0x2E31_A80B, // uminv  b11, v0.8b
        0x0E70_A80C, // smaxv  h12, v0.4h
        0x4EB1_A80D, // sminv  s13, v0.4s
        0x4E71_B80E, // addv   h14, v0.8h
        0x0E61_280F, // xtn    v15.4h, v0.4s
        0x4E61_2810, // xtn2   v16.8h, v0.4s
        0x0E21_2811, // xtn    v17.8b, v0.8h
        0x1AC1_4002, // crc32b w2, w0, w1
        0x1AC1_4443, // crc32h w3, w2, w1
        0x1AC1_4864, // crc32w w4, w3, w1
        0x9AC1_4C85, // crc32x w5, w4, x1
        0x1AC1_50A6, // crc32cb w6, w5, w1
        0x1AC1_54C7, // crc32ch w7, w6, w1
        0x1AC1_58E8, // crc32cw w8, w7, w1
        0x9AC1_5D09, // crc32cx w9, w8, x1
        0xD503_201F, // nop
    ];
    let jit = assert_diff_exact(
        "across_lanes_xtn_crc32",
        &simd_crc_insns,
        |cpu, _| {
            cpu.v[0] = 0x817F_FF01_8002_00FE_7FFF_8000_0001_FFFFu128;
            cpu.v[16] = 0x1122_3344_5566_7788_99AA_BBCC_DDEE_FF00u128;
            cpu.x[0] = 0xFFFF_FFFF;
            cpu.x[1] = 0x0123_4567_89AB_CDEF;
        },
        |_| {},
        0x1_8000,
        16,
        true,
    );
    assert_eq!(
        jit.interp_calls, 1,
        "only the trailing HVC #0 halt sentinel may invoke jit_interp_one"
    );

    // 2. Fused CCMP + B.cond across both overflow and non-overflow SubImm & Add cases!
    let ccmp_insns = [
        0xF100_4020, // subs x0, x1, #16
        0x9240_0C28, // and  x8, x1, #0xf
        0xFA4F_7900, // ccmp x8, #15, #0, vc
        0x5400_0060, // b.eq +12 (off 24)
        0xD280_002A, // mov  x10, #1 (slow path)
        0x1400_0002, // b    +8 (off 28)
        0xD280_004A, // mov  x10, #2 (fast path)
        0xAB03_0044, // adds x4, x2, x3
        0xFA4F_7900, // ccmp x8, #15, #0, vc
        0x5400_0060, // b.eq +12 (off 48)
        0xD280_006B, // mov  x11, #3 (slow path)
        0x1400_0002, // b    +8 (off 52)
        0xD280_008B, // mov  x11, #4 (fast path)
        0xD503_201F, // nop
    ];
    for &(x1, x2, x3) in &[
        (0x0000_0000_0000_010Fu64, 100u64, 200u64),          // no overflow, tag==15
        (0x0000_0000_0000_010Eu64, 100u64, 200u64),          // no overflow, tag!=15
        (0x8000_0000_0000_000Fu64, i64::MAX as u64, 16u64),  // SubImm overflow + Add overflow!
        (0x8000_0000_0000_0010u64, i64::MIN as u64, (-16i64) as u64), // SubImm edge + Add neg overflow
    ] {
        assert_diff_exact(
            "fused_ccmp_bcond",
            &ccmp_insns,
            |cpu, _| {
                cpu.x[1] = x1;
                cpu.x[2] = x2;
                cpu.x[3] = x3;
            },
            |_| {},
            0x1_8000,
            16,
            true,
        );
    }
}

#[test]
fn diff_multipage_region_pic_exclusives_and_cntvct() {
    // 1. Single-core LDAXR/STXR (hit, mismatch, CLREX) + inline MRS CNTVCT_EL0 (synthetic mode).
    let excl_cnt_insns = [
        0xC85F_FC22, // ldaxr x2, [x1]
        0x9100_1442, // add   x2, x2, #5
        0xC803_FC22, // stlxr w3, x2, [x1]  (must succeed: w3 == 0)
        0xC804_FC22, // stlxr w4, x2, [x1]  (monitor cleared: must fail with w4 == 1)
        0xC85F_7C25, // ldxr  x5, [x1]
        0xD503_3F5F, // clrex
        0xC806_7C25, // stxr  w6, x5, [x1]  (clrex cleared: must fail with w6 == 1)
        0xD53B_E047, // mrs   x7, cntvct_el0
        0xD53B_E028, // mrs   x8, cntpct_el0
        0xD503_201F, // nop
    ];
    let data_va = GUEST_RAM_BASE + 0x2_0000;
    let jit = assert_diff_exact(
        "single_core_exclusives_and_cntvct",
        &excl_cnt_insns,
        |cpu, bus| {
            cpu.x[1] = data_va;
            bus.ram_write_u64(0x2_0000, 42);
        },
        |_| {},
        0x2_0000,
        16,
        true,
    );
    assert_eq!(
        jit.interp_calls, 1,
        "LDAXR/STLXR/CLREX and MRS CNTVCT_EL0/CNTPCT_EL0 must run inline with zero fallback"
    );

    // 2. Multi-page region (`compile_region`) spanning root page + callee at +0x2000 + helper at -0x1000!
    // Root page (`base_va = 0x4001_0000`):
    //   0x00: bl +0x2000        -> calls callee at 0x4001_2000
    //   0x04: add x0, x0, #100
    //   0x08: bl -0x1008        -> calls helper at 0x4000_F000
    //   0x0C: hvc #0            -> halt
    // Callee page (`0x4001_2000`):
    //   0x00: add x0, x0, #7
    //   0x04: ret
    // Helper page (`0x4000_F000`):
    //   0x00: add x0, x0, #33
    //   0x04: ret
    let root_va = GUEST_RAM_BASE + 0x1_0000;
    let callee_va = GUEST_RAM_BASE + 0x1_2000;
    let helper_va = GUEST_RAM_BASE + 0x0_F000;
    let root_insns: [u32; 4] = [
        0x9400_0800, // bl +0x2000
        0x9101_9000, // add x0, x0, #100
        0x97FF_FBFE, // bl -0x1008
        0xD400_0002, // hvc #0
    ];
    let callee_insns: [u32; 2] = [
        0x9100_1C00, // add x0, x0, #7
        0xD65F_03C0, // ret
    ];
    let helper_insns: [u32; 2] = [
        0x9100_8400, // add x0, x0, #33
        0xD65F_03C0, // ret
    ];

    let opts = CompileOptions {
        base_va: root_va,
        page_size: 4096,
        entry_offsets: vec![0],
        max_blocks: 32,
        side_exit_slow_mem: true,
        ..Default::default()
    };
    let compiled = kido_kirito::compile_region(&opts, |va| {
        if va >= root_va && va < root_va + 16 {
            Some(root_insns[((va - root_va) >> 2) as usize])
        } else if va >= callee_va && va < callee_va + 8 {
            Some(callee_insns[((va - callee_va) >> 2) as usize])
        } else if va >= helper_va && va < helper_va + 8 {
            Some(helper_insns[((va - helper_va) >> 2) as usize])
        } else {
            None
        }
    })
    .expect("compile_region must succeed across +0x2000 and -0x1000 pages");
    // Must have discovered blocks across all 3 pages while returning only root-page entries!
    assert!(compiled.stats.num_blocks >= 4);
    assert!(compiled.block_entries.iter().all(|&(off, _)| off < 4096));

    // Execute the SAME compiled Wasm module BOTH at `root_va` AND slid by `+0x0010_0000` (ASLR PIC)!
    for slide in [0u64, 0x0010_0000u64] {
        let run_va = root_va + slide;
        let halt_va = run_va + 12;
        let mut init_cpu = Cpu::new();
        init_cpu.reset_boot(run_va, 0);
        init_cpu.x[0] = 10;
        init_cpu.sp_el1 = GUEST_RAM_BASE + 0x3_0000;
        let pages = [PageSpec {
            base_va: run_va,
            wasm_bytes: compiled.wasm_bytes.clone(),
            entry_offsets: compiled.block_entries.iter().map(|&(o, _)| o).collect(),
            is_smc_protected: false,
        }];
        let out = run_in_v8(
            &pages,
            &init_cpu,
            &[0u8; 4096],
            halt_va,
            12,
            1000,
            false,
            false,
            ChainMode::ExactPc,
            &[],
            &[],
            0,
            0,
        );
        assert_eq!(
            out.x[0], 150,
            "slide=0x{:x}: 10 + 7 + 100 + 33 must equal 150",
            slide
        );
        assert_eq!(out.pc, halt_va, "slide=0x{:x}: must reach slid halt PC", slide);
        assert_eq!(out.interp_calls, 1, "cross-page BL/RET must stay 100% intra-region");
    }
}

#[test]
fn diff_advsimd_widening_pairwise_indexed_scalar_and_fixed_point() {
    let insns: [u32; 38] = [
        // Widening multiply & accumulate (Three Different)
        0x0E21_C004, // smull v4.8h, v0.8b, v1.8b
        0x4E21_C005, // smull2 v5.8h, v0.16b, v1.16b
        0x2E61_C006, // umull v6.4s, v0.4h, v1.4h
        0x6E61_C007, // umull2 v7.4s, v0.8h, v1.8h
        0x0EA1_C008, // smull v8.2d, v0.2s, v1.2s
        0x4EA1_C009, // smull2 v9.2d, v0.4s, v1.4s
        0x0E21_8004, // smlal v4.8h, v0.8b, v1.8b
        0x4E21_A005, // smlsl2 v5.8h, v0.16b, v1.16b
        0x2E61_8006, // umlal v6.4s, v0.4h, v1.4h
        0x6EA1_A007, // umlsl2 v7.2d, v0.4s, v1.4s
        // Pairwise widening add & accumulate (Two-Register Misc)
        0x4E20_280A, // saddlp v10.8h, v0.16b
        0x2E20_280B, // uaddlp v11.4h, v0.8b
        0x4E60_288C, // saddlp v12.4s, v4.8h
        0x4E60_68AC, // sadalp v12.4s, v5.8h
        0x6EA0_68CD, // uadalp v13.2d, v6.4s
        0x0EA0_28EE, // saddlp v14.1d, v7.2s
        // AdvSIMD Scalar Copy (DUP element -> scalar)
        0x5E1C_044F, // mov s15, v2.s[3]
        0x5E18_0450, // mov d16, v2.d[1]
        0x5E16_0411, // mov h17, v0.h[5]
        0x5E17_0412, // mov b18, v0.b[11]
        // AdvSIMD Scalar Two-Register Misc (SCVTF/UCVTF/FCVT{Z,M}{S,U})
        0x5E21_D993, // scvtf s19, s12
        0x7E61_D9B4, // ucvtf d20, d13
        0x5EA1_B855, // fcvtzs s21, s2
        0x7EE1_B876, // fcvtzu d22, d3
        0x5EA1_A857, // fcvtps s23, s2
        // AdvSIMD Vector x Indexed Element (FMUL/FMLA/FMLS)
        0x4F83_9858, // fmul v24.4s, v2.4s, v3.s[2]
        0x0FA3_9059, // fmul v25.2s, v2.2s, v3.s[1]
        0x4FA3_1858, // fmla v24.4s, v2.4s, v3.s[3]
        0x0F83_5059, // fmls v25.2s, v2.2s, v3.s[0]
        0x4FC2_987A, // fmul v26.2d, v3.2d, v2.d[1]
        0x4FC2_107A, // fmla v26.2d, v3.2d, v2.d[0]
        // AdvSIMD Scalar x Indexed Element (FMUL/FMLA/FMLS)
        0x5F83_985B, // fmul s27, s2, v3.s[2]
        0x5FA3_105B, // fmla s27, s2, v3.s[1]
        0x5FC2_587C, // fmls d28, d3, v2.d[1]
        // Scalar FP Fixed-Point conversions (UCVTF/SCVTF/FCVTZS/FCVTZU)
        0x1E03_A01D, // ucvtf s29, w0, #24
        0x9E42_C03E, // scvtf d30, x1, #16
        0x1E18_D3A2, // fcvtzs w2, s29, #12
        0x9E59_E3C3, // fcvtzu x3, d30, #8
    ];

    let pack_f32x4 = |a: f32, b: f32, c: f32, d: f32| -> u128 {
        (a.to_bits() as u128)
            | ((b.to_bits() as u128) << 32)
            | ((c.to_bits() as u128) << 64)
            | ((d.to_bits() as u128) << 96)
    };
    let pack_f64x2 = |a: f64, b: f64| -> u128 {
        (a.to_bits() as u128) | ((b.to_bits() as u128) << 64)
    };

    assert_diff_exact(
        "advsimd_widening_pairwise_indexed_scalar_fixed_point",
        &insns,
        |cpu, _| {
            cpu.x[0] = 0x00A5_1234;
            cpu.x[1] = (-123_456_789i64) as u64;
            cpu.v[0] = 0x807F_FF01_FE02_7E81_01FE_7F80_00FF_1234u128;
            cpu.v[1] = 0x03FD_807F_1122_3344_AABB_CCDD_EEFF_05FB_u128;
            cpu.v[2] = pack_f32x4(-12.75, 3.5, 0.125, -0.0625);
            cpu.v[3] = pack_f64x2(42.875, -17.25);
            cpu.v[13] = 0x0000_0001_0000_0002_0000_0003_0000_0004u128;
            cpu.v[28] = pack_f64x2(10.5, 0.0);
        },
        |_| {},
        0,
        0,
        true,
    );
}

#[test]
fn diff_relaxed_simd_fma_tbl_and_mulh_parity() {
    let pack_f32x4 = |a: f32, b: f32, c: f32, d: f32| -> u128 {
        (a.to_bits() as u128)
            | ((b.to_bits() as u128) << 32)
            | ((c.to_bits() as u128) << 64)
            | ((d.to_bits() as u128) << 96)
    };
    let pack_f64x2 = |a: f64, b: f64| -> u128 {
        (a.to_bits() as u128) | ((b.to_bits() as u128) << 64)
    };

    // 1. Relaxed SIMD FMA parity against kido-arm64-core across single-rounding edge values,
    // negative zero, inf, and vector/indexed/scalar forms + 1-reg TBL zeroing for idx >= 16.
    let fma_tbl_insns: [u32; 16] = [
        0x4E21_CC04, // fmla v4.4s, v0.4s, v1.4s
        0x4EA1_CC05, // fmls v5.4s, v0.4s, v1.4s
        0x0E21_CC06, // fmla v6.2s, v0.2s, v1.2s
        0x0EA1_CC07, // fmls v7.2s, v0.2s, v1.2s
        0x4E63_CC48, // fmla v8.2d, v2.2d, v3.2d
        0x4EE3_CC49, // fmls v9.2d, v2.2d, v3.2d
        0x4FA1_180A, // fmla v10.4s, v0.4s, v1.s[3]
        0x0F81_500B, // fmls v11.2s, v0.2s, v1.s[0]
        0x4FC3_184C, // fmla v12.2d, v2.2d, v3.d[1]
        0x4FC3_504D, // fmls v13.2d, v2.2d, v3.d[0]
        0x1F01_140E, // fmadd  s14, s0, s1, s5
        0x1F01_940F, // fmsub  s15, s0, s1, s5
        0x1F21_1410, // fnmadd s16, s0, s1, s5
        0x1F63_A451, // fnmsub d17, d2, d3, d9
        0x4E13_0254, // tbl v20.16b, {v18.16b}, v19.16b
        0x0E13_0255, // tbl v21.8b,  {v18.16b}, v19.8b
    ];
    let f32_sr = 1.0f32 + 2.0f32.powi(-12);
    let f32_sr_c = -(1.0f32 + 2.0f32.powi(-11));
    let f64_sr = 1.0f64 + 2.0f64.powi(-26);
    let f64_sr_c = -(1.0f64 + 2.0f64.powi(-25));

    for enable_relaxed in [true, false] {
        let jit = assert_diff_exact(
            if enable_relaxed { "relaxed_simd_fma_and_tbl" } else { "software_fma_and_tbl" },
            &fma_tbl_insns,
            |cpu, _| {
                cpu.v[0] = pack_f32x4(f32_sr, -0.0, 3.25, f32::INFINITY);
                cpu.v[1] = pack_f32x4(f32_sr, 0.0, -2.5, 2.0);
                cpu.v[2] = pack_f64x2(f64_sr, -7.125);
                cpu.v[3] = pack_f64x2(f64_sr, 3.5);
                cpu.v[4] = pack_f32x4(f32_sr_c, -0.0, 10.0, -1.0);
                cpu.v[5] = pack_f32x4(10.0, 0.0, -4.5, 1.0);
                cpu.v[6] = pack_f32x4(f32_sr_c, 1.0, 99.0, 88.0);
                cpu.v[7] = pack_f32x4(5.0, -2.0, 77.0, 66.0);
                cpu.v[8] = pack_f64x2(f64_sr_c, 12.25);
                cpu.v[9] = pack_f64x2(100.0, -50.0);
                cpu.v[10] = pack_f32x4(1.0, 2.0, 3.0, 4.0);
                cpu.v[11] = pack_f32x4(-1.0, 2.5, 11.0, 22.0);
                cpu.v[12] = pack_f64x2(0.5, -0.25);
                cpu.v[13] = pack_f64x2(4.0, -8.0);
                cpu.v[18] = u128::from_le_bytes([
                    0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7,
                    0xA8, 0xA9, 0xAA, 0xAB, 0xAC, 0xAD, 0xAE, 0xAF,
                ]);
                // Mix valid indices (0..15) and out-of-range indices (16, 17, 127, 128, 255).
                cpu.v[19] = u128::from_le_bytes([
                    15, 0, 16, 7, 255, 1, 128, 17,
                    127, 8, 31, 14, 200, 2, 16, 15,
                ]);
                cpu.v[21] = u128::MAX;
            },
            |opts| {
                opts.enable_simd = true;
                opts.enable_relaxed_simd = enable_relaxed;
                opts.enable_branch_hints = true;
            },
            0,
            0,
            true,
        );
        assert_eq!(
            jit.interp_calls, 1,
            "all FMA and 1-reg TBL instructions must execute inline without fallback"
        );
    }

    // 2. SMULH / UMULH exact edge cases in fallback mode (Node V8) against kido-arm64-core.
    let mulh_insns: [u32; 2] = [
        0x9B42_7C23, // smulh x3, x1, x2
        0x9BC2_7C24, // umulh x4, x1, x2
    ];
    for &(a, b) in &[
        (0u64, 0u64),
        (u64::MAX, u64::MAX),
        (i64::MIN as u64, i64::MIN as u64),
        (i64::MIN as u64, (-1i64) as u64),
        (i64::MIN as u64, i64::MAX as u64),
        (0xFFFF_FFFF_0000_0001u64, 0x8000_0000_FFFF_FFFFu64),
    ] {
        let jit = assert_diff_exact(
            "mulh_fallback_edges",
            &mulh_insns,
            |cpu, _| {
                cpu.x[1] = a;
                cpu.x[2] = b;
            },
            |opts| {
                opts.enable_wide_arithmetic = false;
                opts.enable_branch_hints = true;
            },
            0,
            0,
            true,
        );
        assert_eq!(jit.interp_calls, 1);
    }
}

#[test]
fn diff_side_exit_memarg_folding_and_page_boundary() {
    // Verify intra-block same-base constant-offset memarg folding in production side-exit mode:
    // 1. Consecutive scalar + SIMD LDR/STR/LDUR/STUR/LDP/STP within one page.
    // 2. Page-boundary straddling where access 1 hits page N (seeding anchor) and access 2 crosses
    //    onto page N+1 (guarded side-exit).
    // 3. Anchor invalidation on rt == rn pointer chasing, base arithmetic, and intervening LDAR.
    // Part A: In-page consecutive scalar/SIMD memarg folding + anchor invalidation on rt==rn and LDAR.
    let insns: [u32; 22] = [
        // Same-base consecutive stores + loads via x3
        0xF900_0061, // str x1, [x3, #0]
        0xF900_0462, // str x2, [x3, #8]
        0xF801_0064, // stur x4, [x3, #16]
        0xF940_0065, // ldr x5, [x3, #0]
        0xF940_0466, // ldr x6, [x3, #8]
        0xF841_0067, // ldur x7, [x3, #16]
        // Negative signed LDUR/STUR offsets with positive delta between them
        0xF81F_0101, // stur x1, [x8, #-16]
        0xF81F_8102, // stur x2, [x8, #-8]
        0xF85F_0109, // ldur x9, [x8, #-16]
        0xF85F_810A, // ldur x10, [x8, #-8]
        // Consecutive SP STP/LDP (scalar + v128)
        0xA900_07E1, // stp x1, x2, [sp, #0]
        0xA901_17E4, // stp x4, x5, [sp, #16]
        0xA940_2FE0, // ldp x0, x11, [sp, #0]
        0xA941_37EC, // ldp x12, x13, [sp, #16]
        0xAD00_07E0, // stp q0, q1, [sp, #0]
        0xAD40_0FE2, // ldp q2, q3, [sp, #0]
        // Pointer chase (rt == rn) must invalidate anchor before second load
        0xF940_01CE, // ldr x14, [x14, #0]
        0xF940_05CF, // ldr x15, [x14, #8]
        // Intervening LDAR from another base must invalidate anchor
        0xF940_0070, // ldr x16, [x3, #0]
        0xC8DF_FD11, // ldar x17, [x8]
        0xF940_0472, // ldr x18, [x3, #8]
        0x9100_0400, // add x0, x0, #1
    ];

    let ptr_a = GUEST_RAM_BASE + 0x1_8000;
    let ptr_b = GUEST_RAM_BASE + 0x1_9000;
    let jit = assert_diff_exact(
        "side_exit_memarg_folding_in_page",
        &insns,
        |cpu, bus| {
            cpu.x[1] = 0x1111_2222_3333_4444;
            cpu.x[2] = 0x5555_6666_7777_8888;
            cpu.x[3] = GUEST_RAM_BASE + 0x1_4000;
            cpu.x[4] = 0x9999_AAAA_BBBB_CCCC;
            cpu.x[8] = GUEST_RAM_BASE + 0x1_5000;
            cpu.x[14] = ptr_a;
            cpu.v[0] = 0x0011_2233_4455_6677_8899_AABB_CCDD_EEFFu128;
            cpu.v[1] = 0xFFE0_DCC0_BAA0_9880_7660_5440_3220_1000u128;

            // Pointer chase chain: *ptr_a = ptr_b, *(ptr_b + 8) = sentinel
            let off_a = (ptr_a - GUEST_RAM_BASE) as usize;
            let off_b = (ptr_b - GUEST_RAM_BASE) as usize;
            bus.ram[off_a..off_a + 8].copy_from_slice(&ptr_b.to_le_bytes());
            bus.ram[off_a + 8..off_a + 16].copy_from_slice(&0xBAD0_BAD0_BAD0_BAD0u64.to_le_bytes());
            bus.ram[off_b + 8..off_b + 16].copy_from_slice(&0xFACE_FEED_1234_5678u64.to_le_bytes());
        },
        |opts| {
            opts.enable_simd = true;
            opts.enable_base_cache = true;
            opts.side_exit_slow_mem = true;
            opts.enable_tlb_refill = false;
            opts.enable_branch_hints = true;
        },
        0,
        0,
        true,
    );
    assert_eq!(jit.interp_calls, 1, "in-page folded accesses should not side-exit");

    // Part B: Page-boundary straddle on anchored load MUST side-exit with EXIT_INTERP_ONE
    // at the exact straddling instruction (never reading out of page N into adjacent host RAM).
    let base_va = GUEST_RAM_BASE + 0x4000;
    let page_boundary = GUEST_RAM_BASE + 0x2_0000;
    let straddle_insns: [u32; 3] = [
        0xF940_0274, // ldr x20, [x19, #0]  (last 8B of page N -> seeds anchor!)
        0xF940_0675, // ldr x21, [x19, #8]  (first 8B of page N+1 -> anchored guard MUST side-exit!)
        0xD400_0002, // hvc #0
    ];
    let mut page = vec![0u8; 16384];
    for (i, &w) in straddle_insns.iter().enumerate() {
        page[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    let compiled = compile_page(
        &page,
        &CompileOptions {
            base_va,
            page_size: 16384,
            entry_offsets: vec![0],
            enable_simd: true,
            enable_base_cache: true,
            side_exit_slow_mem: true,
            enable_tlb_refill: false,
            enable_branch_hints: true,
            ..Default::default()
        },
    )
    .expect("compile straddle page");

    let mut bus = TestBus::new();
    bus.write_insns(base_va, &straddle_insns);
    let off_pb = (page_boundary - GUEST_RAM_BASE) as usize;
    bus.ram[off_pb - 8..off_pb].copy_from_slice(&0xAAAA_BBBB_CCCC_DDDDu64.to_le_bytes());
    bus.ram[off_pb..off_pb + 8].copy_from_slice(&0x1234_5678_9ABC_DEF0u64.to_le_bytes());
    let mut cpu = Cpu::new();
    cpu.pc = base_va;
    cpu.sp_el1 = GUEST_RAM_BASE + 0x3_0000;
    cpu.sp_el0 = GUEST_RAM_BASE + 0x3_0000;
    cpu.pstate = PSTATE_EL1H_MASKED;
    cpu.x[19] = page_boundary - 8;

    let st = run_in_v8(
        &[PageSpec {
            base_va,
            wasm_bytes: compiled.wasm_bytes,
            entry_offsets: compiled.block_entries.iter().map(|&(off, _)| off).collect(),
            is_smc_protected: false,
        }],
        &cpu,
        &bus.ram,
        base_va + 8,
        14,
        10_000,
        false,
        true,
        ChainMode::Disabled,
        &[],
        &[],
        0,
        0,
    );
    assert_eq!(st.exit_reason, EXIT_INTERP_ONE, "straddling anchored load must side-exit");
    assert_eq!(st.pc, base_va + 4, "side-exit PC must point to straddling instruction");
    assert_eq!(st.insn_count, 1, "first load must be accounted before side-exit");
    assert_eq!(st.x[20], 0xAAAA_BBBB_CCCC_DDDD, "first load must have completed");
    assert_eq!(st.x[21], 0, "straddling load must not have committed bogus data");
}

#[test]
fn diff_lazy_fcmp_all_conds_and_cset_32bit_alu() {
    // 1. Exhaustive lazy FCMP (f32/f64, reg-reg and #0.0) across all 16 ARM64 condition codes,
    //    intervening FP register clobber before consumer, and live-out NZCV materialization.
    let mut fcmp_f32_insns = Vec::new();
    // fcmp s0, s1
    fcmp_f32_insns.push(0x1E21_2000);
    // Overwrite s0 and s1 before evaluating conditions to verify lazy snapshot locals!
    fcmp_f32_insns.push(0x1E20_4040); // fmov s0, s2 (clobber s0)
    fcmp_f32_insns.push(0x1E20_4061); // fmov s1, s3 (clobber s1)
    // Accumulate a 16-bit mask of all 16 conds into x0 via CSEL x10, x11, xzr, cond
    for cond in 0u32..16 {
        let csel = 0x9A9F_016A | (cond << 12); // csel x10, x11, xzr, cond (x11 = 1)
        fcmp_f32_insns.push(csel);
        let lsl_orr = 0xAA0A_0000 | (cond << 10); // orr x0, x0, x10, lsl #cond
        fcmp_f32_insns.push(lsl_orr);
    }
    // Also exercise FCSEL directly on GT/LT/EQ/VS
    fcmp_f32_insns.push(0x1E23_CC44); // fcsel s4, s2, s3, gt
    fcmp_f32_insns.push(0x1E23_BC45); // fcsel s5, s2, s3, lt
    fcmp_f32_insns.push(0x1E23_6C46); // fcsel s6, s2, s3, vs
    // Live-out NZCV materialization happens at HVC exit!

    let f32_pairs: &[(f32, f32)] = &[
        (-2.5, 3.0),
        (3.0, -2.5),
        (-0.0, 0.0),
        (1.5, 1.5),
        (f32::NAN, 0.0),
        (0.0, f32::NAN),
        (f32::NAN, f32::NAN),
        (f32::NEG_INFINITY, f32::INFINITY),
    ];
    for &(a, b) in f32_pairs {
        assert_diff_exact(
            "lazy_fcmp_f32_all_16_conds",
            &fcmp_f32_insns,
            |cpu, _| {
                cpu.x[0] = 0;
                cpu.x[11] = 1;
                cpu.v[0] = a.to_bits() as u128;
                cpu.v[1] = b.to_bits() as u128;
                cpu.v[2] = 42.25f32.to_bits() as u128;
                cpu.v[3] = (-17.5f32).to_bits() as u128;
            },
            |opts| {
                opts.enable_simd = true;
                opts.enable_branch_hints = true;
            },
            0,
            0,
            true,
        );
    }

    // Same for f64 FCMP against #0.0 (`0x1E60_2008`)
    let mut fcmp_f64_zero_insns = Vec::new();
    fcmp_f64_zero_insns.push(0x1E60_2008); // fcmp d0, #0.0
    fcmp_f64_zero_insns.push(0x1E60_4040); // fmov d0, d2 (clobber d0)
    for cond in 0u32..16 {
        let csel = 0x9A9F_016A | (cond << 12);
        fcmp_f64_zero_insns.push(csel);
        let lsl_orr = 0xAA0A_0000 | (cond << 10);
        fcmp_f64_zero_insns.push(lsl_orr);
    }
    for &a in &[-3.25f64, -0.0f64, 0.0f64, 7.5f64, f64::NAN, f64::INFINITY] {
        assert_diff_exact(
            "lazy_fcmp_f64_zero_all_16_conds",
            &fcmp_f64_zero_insns,
            |cpu, _| {
                cpu.x[0] = 0;
                cpu.x[11] = 1;
                cpu.v[0] = a.to_bits() as u128;
                cpu.v[2] = 99.0f64.to_bits() as u128;
            },
            |opts| {
                opts.enable_simd = true;
                opts.enable_branch_hints = true;
            },
            0,
            0,
            true,
        );
    }

    // 2. CSET / CSETM / CSINC / CSINV / CSNEG (including cond=AL/NV and XZR) + 32-bit shifted ALU + TBNZ/CBNZ
    let alu_cset_insns: [u32; 19] = [
        0x0B02_0C20, // add w0, w1, w2, lsl #3
        0x4B42_0823, // sub w3, w1, w2, lsr #2
        0x0A82_0424, // and w4, w1, w2, asr #1
        0x4A22_0425, // eon w5, w1, w2, lsl #1
        0x6B02_001F, // cmp w0, w2
        0x9A9F_B7E6, // cset x6, lt (csinc x6, xzr, xzr, ge)
        0x9A9F_A7E7, // cset x7, ge (csinc x7, xzr, xzr, lt)
        0x9A9F_E7E8, // csinc x8, xzr, xzr, al (must yield 0!)
        0x9A9F_F7E9, // csinc x9, xzr, xzr, nv (must yield 0!)
        0xDA9F_B3EA, // csetm x10, lt (csinv x10, xzr, xzr, ge)
        0xDA9F_A3EB, // csneg x11, xzr, xzr, lt
        0x9A82_13EC, // csel x12, xzr, x2, ne
        0x9A9F_002D, // csel x13, x1, xzr, eq
        0x3500_0040, // cbnz w0, +8
        0x9100_05CE, // add x14, x14, #1 (skipped when w0 != 0)
        0x3718_0041, // tbnz w1, #3, +8
        0x9100_05EF, // add x15, x15, #1
        0xB718_0041, // tbnz x1, #35, +8 (high bit > 31)
        0x9100_0610, // add x16, x16, #1 (skipped when bit 35 set -> lands on HVC!)
    ];
    for &(x1, x2) in &[
        (0xFFFF_FFFF_0000_0008u64, 0x0000_0001_0000_0005u64),
        (0x0000_0008_0000_0000u64, 0x0000_0000_0000_0000u64),
        (0x8000_0000_8000_0001u64, 0x7FFF_FFFF_FFFF_FFFFu64),
    ] {
        assert_diff_exact(
            "cset_32bit_alu_and_cbnz_tbnz",
            &alu_cset_insns,
            |cpu, _| {
                cpu.x[1] = x1;
                cpu.x[2] = x2;
                cpu.x[14] = 10;
                cpu.x[15] = 20;
            },
            |opts| {
                opts.enable_branch_hints = true;
            },
            0,
            0,
            true,
        );
    }
}

#[test]
fn diff_armv83_pauth_ldraa_pacga_and_ecv_counters() {
    let insns = [
        0x9AC5_3083, // pacga x3, x4, x5
        0xF820_1481, // ldraa x1, [x4, #8]
        0xF87F_EC82, // ldraa x2, [x4, #-16]!
        0xF8A0_3C86, // ldrab x6, [x4, #24]!
        0xD53B_E0C7, // mrs x7, cntvctss_el0
        0xD53B_E0A8, // mrs x8, cntpctss_el0
        0x8B02_0029, // add x9, x1, x2
        0x8B06_0129, // add x9, x9, x6
    ];
    for &prepopulate_tlb in &[true, false] {
        let jit = assert_diff_exact(
            "armv83_pauth_ldraa_pacga_and_ecv_counters",
            &insns,
            |cpu, bus| {
                cpu.x[3] = 0xDEAD_BEEF;
                cpu.x[4] = GUEST_RAM_BASE + 0x1_8040;
                cpu.x[5] = 0x1234_5678;
                bus.ram[0x1_8030..0x1_8038].copy_from_slice(&0x1111_2222_3333_4444u64.to_le_bytes());
                bus.ram[0x1_8048..0x1_8050].copy_from_slice(&0x5555_6666_7777_8888u64.to_le_bytes());
            },
            |_| {},
            0x1_8030,
            32,
            prepopulate_tlb,
        );
        assert_eq!(jit.interp_calls, 1, "all ARMv8.3 PAuth/ECV ops must run natively in Kirito");
        assert_eq!(jit.x[3], 0);
        assert_eq!(jit.x[1], 0x5555_6666_7777_8888);
        assert_eq!(jit.x[2], 0x1111_2222_3333_4444);
        assert_eq!(jit.x[6], 0x5555_6666_7777_8888);
        assert_eq!(jit.x[4], GUEST_RAM_BASE + 0x1_8048);
    }
}

#[test]
fn diff_lazy_flags_overwrite_aliased_gpr_no_clobber() {
    // Regression: a flag-setting ALU op whose destination register `rd` is aliased by the
    // previous instruction's lazy flags (e.g. `CMP x10, x9` followed by `SUBS x10, x1, x9, lsl #1`)
    // must clear the prior lazy-flag state before `emit_write_gpr(rd)` so `detach_lazy_if_uses`
    // does not overwrite `l_fl_lhs`/`l_fl_rhs`/`l_fl_res` with the stale value of `rd`.
    let insns = [
        // 1. Shifted SUBS overwriting lhs_local (`x10`) of prior CmpReg
        0xD341_FC2A, // lsr  x10, x1, #1
        0xEB09_015F, // cmp  x10, x9
        0x9A89_3149, // csel x9, x10, x9, lo
        0xEB09_042A, // subs x10, x1, x9, lsl #1
        0x8B09_068B, // add  x11, x20, x9, lsl #1
        0x9A8B_33F5, // csel x21, xzr, x11, lo  (must select x11, never xzr!)
        0xEB08_015F, // cmp  x10, x8
        0x9A88_3148, // csel x8, x10, x8, lo
        0xEB09_043F, // cmp  x1, x9, lsl #1
        0x9A88_33F7, // csel x23, xzr, x8, lo
        // 2. Extended SUBS overwriting lhs_local (`x12`) of prior CmpReg
        0xEB0D_019F, // cmp  x12, x13
        0xEB2D_442C, // subs x12, x1, w13, uxtw #1
        0x9A8B_33F6, // csel x22, xzr, x11, lo
        // 3. Immediate SUBS overwriting res_local (`x14`) of prior SubImm
        0xF100_05CE, // subs x14, x14, #1
        0xF100_09CE, // subs x14, x14, #2
        0x9A9F_17E2, // cset x2, eq
        // 4. Shifted ANDS overwriting lhs_local (`x15`) of prior CmpImm
        0xF100_05FF, // cmp  x15, #1
        0xEA03_002F, // ands x15, x1, x3
        0x9A9F_17E4, // cset x4, eq
    ];
    for &(x1, x9, x8, x20) in &[
        (20u64, 8u64, 4u64, 0x1000_0000u64),
        (16u64, 7u64, 2u64, 0x2000_0000u64),
        (10u64, 5u64, 1u64, 0x3000_0000u64),
        (12u64, 4u64, 4u64, 0x4000_0000u64),
    ] {
        let jit = assert_diff_exact(
            "lazy_flags_overwrite_aliased_gpr",
            &insns,
            |cpu, _| {
                cpu.x[1] = x1;
                cpu.x[3] = 0;
                cpu.x[8] = x8;
                cpu.x[9] = x9;
                cpu.x[12] = 3;
                cpu.x[13] = 5;
                cpu.x[14] = 3;
                cpu.x[15] = 7;
                cpu.x[20] = x20;
            },
            |_| {},
            0,
            0,
            true,
        );
        assert_ne!(jit.x[21], 0, "csel x21 must select non-null x11 when x1 >= (x9 << 1)");
    }
}

#[test]
fn diff_excl_monitor_unrelated_and_same_granule_writes() {
    // Verify that an active exclusive monitor (`LDXR`) survives unrelated writes (STR/STP/CAS/STLR)
    // inline without `$SlowMemExit` traps, and is cleared when a write overlaps the same 64B granule
    // (including a 16-byte STP straddling the granule boundary).
    let insns = [
        // Case 1: LDXR [x1] (granule 0x00), write to unrelated granules (0x40, 0x80), then STXR [x1] -> MUST succeed (w5 == 0)
        0xC85F_7C22, // ldxr x2, [x1]
        0xF900_006A, // str  x10, [x3]          (unrelated granule +0x40)
        0xA900_2C6B, // stp  x11, x11, [x3, #0] (unrelated granule +0x40)
        0xC8E4_7C6B, // casa x4, x11, [x3]      (unrelated granule +0x40)
        0xC89F_FC6C, // stlr x12, [x3]          (unrelated granule +0x40)
        0xC805_7C2D, // stxr w5, x13, [x1]      -> w5 = 0, [x1] = x13
        // Case 2: LDXR [x1] (granule 0x00), write to same granule [x1, #8], then STXR [x1] -> MUST fail (w6 == 1)
        0xC85F_7C27, // ldxr x7, [x1]
        0xF900_042E, // str  x14, [x1, #8]      (same 64B granule!)
        0xC806_7C2F, // stxr w6, x15, [x1]      -> w6 = 1, [x1] unchanged
        // Case 3: LDXR [x3] (granule 0x40), unaligned STP at [x1, #56] straddling into 0x40 -> MUST clear excl (w8 == 1)
        0xC85F_7C69, // ldxr x9, [x3]
        0xA903_A82E, // stp  x14, x10, [x1, #56] (bytes 56..71 -> straddles into 0x40!)
        0xC808_7C6F, // stxr w8, x15, [x3]      -> w8 = 1
    ];
    let jit = assert_diff_exact(
        "excl_monitor_unrelated_and_same_granule_writes",
        &insns,
        |cpu, bus| {
            let base = GUEST_RAM_BASE + 0x1_8000;
            cpu.x[1] = base;
            cpu.x[3] = base + 0x40;
            cpu.x[4] = 0x2222;
            cpu.x[10] = 0x1111;
            cpu.x[11] = 0x2222;
            cpu.x[12] = 0x3333;
            cpu.x[13] = 0xAAAA_BBBB;
            cpu.x[14] = 0xCCCC_DDDD;
            cpu.x[15] = 0xEEEE_FFFF;
            bus.ram[0x1_8000..0x1_8008].copy_from_slice(&0x1234u64.to_le_bytes());
            bus.ram[0x1_8040..0x1_8048].copy_from_slice(&0x5678u64.to_le_bytes());
        },
        |opts| {
            opts.side_exit_slow_mem = true;
        },
        0x1_8000,
        128,
        true,
    );
    assert_eq!(jit.x[5], 0, "unrelated writes must not clear active exclusive monitor");
    assert_eq!(jit.x[6], 1, "same-granule write must clear active exclusive monitor");
    assert_eq!(jit.x[8], 1, "straddling STP into monitored granule must clear exclusive monitor");
    assert_eq!(jit.interp_calls, 1, "all writes must stay inline without slow-mem fallback");
}

#[test]
fn diff_sha256_crypto_fips180_4_and_message_schedule() {
    // Full NIST FIPS 180-4 SHA-256 single-block hash of "abc" using ARMv8 SHA256H, SHA256H2,
    // SHA256SU0, and SHA256SU1 inside a Kirito-compiled page (verifies zero interp fallbacks).
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let enc_add4s = |rd: u32, rn: u32, rm: u32| 0x4EA0_8400 | (rm << 16) | (rn << 5) | rd;
    let enc_mov16b = |rd: u32, rn: u32| 0x4EA0_1C00 | (rn << 16) | (rn << 5) | rd;
    let enc_sha256h = |rd: u32, rn: u32, rm: u32| 0x5E00_4000 | (rm << 16) | (rn << 5) | rd;
    let enc_sha256h2 = |rd: u32, rn: u32, rm: u32| 0x5E00_5000 | (rm << 16) | (rn << 5) | rd;
    let enc_sha256su0 = |rd: u32, rn: u32| 0x5E28_2800 | (rn << 5) | rd;
    let enc_sha256su1 = |rd: u32, rn: u32, rm: u32| 0x5E00_6000 | (rm << 16) | (rn << 5) | rd;
    let enc_ldrq_post16 = |rt: u32, rn: u32| 0x3CC1_0400 | (rn << 5) | rt; // ldr qt, [xn], #16

    // State in v0 (abcd), v1 (efgh); initial state saved in v10, v11; W[0..15] in v2,v3,v4,v5.
    // x1 points to K[0..64] in guest RAM.
    let mut insns: Vec<u32> = Vec::new();
    insns.push(enc_mov16b(10, 0));
    insns.push(enc_mov16b(11, 1));
    let wregs = [2u32, 3, 4, 5];
    for grp in 0..16usize {
        let w = wregs[grp & 3];
        insns.push(enc_ldrq_post16(6, 1)); // ldr q6, [x1], #16 (K[grp*4..+4])
        insns.push(enc_add4s(6, 6, w));    // add v6.4s, v6.4s, w.4s
        insns.push(enc_mov16b(7, 0));      // mov v7.16b, v0.16b (old abcd)
        insns.push(enc_sha256h(0, 1, 6));  // sha256h q0, q1, v6.4s
        insns.push(enc_sha256h2(1, 7, 6)); // sha256h2 q1, q7, v6.4s
        if grp < 12 {
            let w_next1 = wregs[(grp + 1) & 3];
            let w_next2 = wregs[(grp + 2) & 3];
            let w_next3 = wregs[(grp + 3) & 3];
            insns.push(enc_sha256su0(w, w_next1));
            insns.push(enc_sha256su1(w, w_next2, w_next3));
        }
    }
    insns.push(enc_add4s(0, 0, 10));
    insns.push(enc_add4s(1, 1, 11));

    let pack4 = |w: [u32; 4]| -> u128 {
        (w[0] as u128) | ((w[1] as u128) << 32) | ((w[2] as u128) << 64) | ((w[3] as u128) << 96)
    };
    let jit = assert_diff_exact(
        "sha256_fips180_4_abc",
        &insns,
        |cpu, bus| {
            let k_off = 0x1_8000usize;
            for (i, &kv) in K.iter().enumerate() {
                bus.ram[k_off + i * 4..k_off + i * 4 + 4].copy_from_slice(&kv.to_le_bytes());
            }
            cpu.x[1] = GUEST_RAM_BASE + k_off as u64;
            cpu.v[0] = pack4([0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a]);
            cpu.v[1] = pack4([0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]);
            // Padded "abc": 0x61626380, zeros..., length = 24 bits in W[15]
            cpu.v[2] = pack4([0x61626380, 0, 0, 0]);
            cpu.v[3] = 0;
            cpu.v[4] = 0;
            cpu.v[5] = pack4([0, 0, 0, 24]);
        },
        |_| {},
        0,
        0,
        true,
    );
    let expected_v0 = pack4([0xba7816bf, 0x8f01cfea, 0x414140de, 0x5dae2223]);
    let expected_v1 = pack4([0xb00361a3, 0x96177a9c, 0xb410ff61, 0xf20015ad]);
    assert_eq!(jit.v[0], expected_v0, "SHA-256 digest words 0..3 mismatch");
    assert_eq!(jit.v[1], expected_v1, "SHA-256 digest words 4..7 mismatch");
    assert_eq!(jit.interp_calls, 1, "all SHA256* instructions must execute natively in Kirito");
}

#[test]
fn diff_advsimd_sat_add_sub_fpsr_qc_tbl_tbx_ushl_sshl_ld1r() {
    // 1. Non-saturating UQADD/SQADD/UQSUB/SQSUB (including upper-64-bit decoy values on .8B/.4H
    //    that MUST NOT trigger FPSR.QC when Q=0!).
    let non_sat_insns = [
        0x2E21_0C02, // uqadd v2.8b, v0.8b, v1.8b
        0x0E21_0C03, // sqadd v3.8b, v0.8b, v1.8b
        0x2E21_2C04, // uqsub v4.8b, v0.8b, v1.8b
        0x0E21_2C05, // sqsub v5.8b, v0.8b, v1.8b
        0x2E61_0C06, // uqadd v6.4h, v0.4h, v1.4h
        0x0E61_0C07, // sqadd v7.4h, v0.4h, v1.4h
        0x2E61_2C08, // uqsub v8.4h, v0.4h, v1.4h
        0x0E61_2C09, // sqsub v9.4h, v0.4h, v1.4h
    ];
    let jit_ns = assert_diff_exact(
        "advsimd_sat_non_saturating_q0_decoy",
        &non_sat_insns,
        |cpu, _| {
            // Low 64 bits: small non-saturating positive values (v0 >= v1, sum <= 127).
            // High 64 bits: 0xFF / 0x80 decoys that WOULD saturate if Q=0 masking failed!
            let lo0 = u64::from_le_bytes([40, 50, 60, 30, 20, 10, 5, 100]);
            let lo1 = u64::from_le_bytes([10, 15, 20, 10, 5, 2, 1, 20]);
            cpu.v[0] = (lo0 as u128) | ((0xFFFF_8080_7F7F_00FFu128) << 64);
            cpu.v[1] = (lo1 as u128) | ((0xFFFF_8080_7F7F_00FFu128) << 64);
        },
        |_| {},
        0,
        0,
        true,
    );
    assert_eq!(jit_ns.fpsr & (1 << 27), 0, "Q=0 upper-half decoys must not set FPSR.QC");
    assert_eq!(jit_ns.interp_calls, 1);

    // 2. Saturating UQADD/SQADD/UQSUB/SQSUB (.8B/.16B/.4H/.8H), multi-reg TBL/TBX (1..4 regs,
    //    wrap-around {v30,v31,v0,v1}, rd aliasing), USHL/SSHL (all sizes + boundary shifts
    //    including -128, -64, -8, -1, 0, 1, 7, 8, 63, 64, 127), and LD1R (all sizes & post-index).
    let enc_tbl = |q: u32, len_m1: u32, tbx: u32, rm: u32, rn: u32, rd: u32| {
        0x0E00_0000 | (q << 30) | (rm << 16) | (len_m1 << 13) | (tbx << 12) | (rn << 5) | rd
    };
    let enc_shl = |q: u32, u: u32, size: u32, rm: u32, rn: u32, rd: u32| {
        0x0E20_4400 | (q << 30) | (u << 29) | (size << 22) | (rm << 16) | (rn << 5) | rd
    };
    let enc_ld1r = |q: u32, post: u32, rm: u32, size: u32, rn: u32, rt: u32| {
        0x0D40_C000 | (q << 30) | (post << 23) | (rm << 16) | (size << 10) | (rn << 5) | rt
    };

    let insns = [
        // Saturating add/sub (16B / 8H) -> triggers FPSR.QC
        0x6E21_0C02, // uqadd v2.16b, v0.16b, v1.16b
        0x4E21_0C03, // sqadd v3.16b, v0.16b, v1.16b
        0x6E21_2C04, // uqsub v4.16b, v0.16b, v1.16b
        0x4E21_2C05, // sqsub v5.16b, v0.16b, v1.16b
        0x6E61_0C06, // uqadd v6.8h, v0.8h, v1.8h
        0x4E61_0C07, // sqadd v7.8h, v0.8h, v1.8h
        0x6E61_2C08, // uqsub v8.8h, v0.8h, v1.8h
        0x4E61_2C09, // sqsub v9.8h, v0.8h, v1.8h
        // TBL / TBX 1..4 regs, including {v30,v31,v0,v1} wrap-around and rd==rm / rd==rn aliasing
        enc_tbl(1, 0, 1, 10, 30, 11), // tbx v11.16b, {v30.16b}, v10.16b
        enc_tbl(1, 1, 0, 10, 30, 12), // tbl v12.16b, {v30.16b, v31.16b}, v10.16b
        enc_tbl(0, 2, 0, 10, 30, 13), // tbl v13.8b,  {v30, v31, v0}, v10.8b
        enc_tbl(1, 3, 0, 10, 30, 14), // tbl v14.16b, {v30, v31, v0, v1}, v10.16b
        enc_tbl(1, 3, 1, 10, 30, 15), // tbx v15.16b, {v30, v31, v0, v1}, v10.16b
        enc_tbl(1, 1, 0, 16, 30, 16), // tbl v16.16b, {v30, v31}, v16.16b (rd == rm!)
        // USHL / SSHL across all sizes (8B, 16B, 4H, 8H, 2S, 4S, 2D)
        enc_shl(0, 1, 0, 18, 17, 19), // ushl v19.8b,  v17.8b,  v18.8b
        enc_shl(1, 1, 0, 18, 17, 20), // ushl v20.16b, v17.16b, v18.16b
        enc_shl(1, 0, 0, 18, 17, 21), // sshl v21.16b, v17.16b, v18.16b
        enc_shl(0, 1, 1, 18, 17, 22), // ushl v22.4h,  v17.4h,  v18.4h
        enc_shl(1, 0, 1, 18, 17, 23), // sshl v23.8h,  v17.8h,  v18.8h
        enc_shl(1, 1, 2, 18, 17, 24), // ushl v24.4s,  v17.4s,  v18.4s
        enc_shl(1, 0, 2, 18, 17, 25), // sshl v25.4s,  v17.4s,  v18.4s
        enc_shl(1, 1, 3, 28, 17, 26), // ushl v26.2d,  v17.2d,  v28.2d
        enc_shl(1, 0, 3, 28, 17, 27), // sshl v27.2d,  v17.2d,  v28.2d
        enc_shl(1, 0, 3, 29, 17, 29), // sshl v29.2d,  v17.2d,  v29.2d (-128 / +64 edge, rd==rm!)
        // LD1R (8B, 16B+post imm, 8H+post reg, 4S, 1D, 2D+post imm)
        enc_ld1r(0, 0, 0, 0, 1, 2),   // ld1r {v2.8b}, [x1]
        enc_ld1r(1, 1, 31, 0, 1, 3),  // ld1r {v3.16b}, [x1], #1
        enc_ld1r(1, 1, 2, 1, 1, 4),   // ld1r {v4.8h}, [x1], x2
        enc_ld1r(1, 0, 0, 2, 1, 5),   // ld1r {v5.4s}, [x1]
        enc_ld1r(0, 0, 0, 3, 1, 6),   // ld1r {v6.1d}, [x1]
        enc_ld1r(1, 1, 31, 3, 1, 7),  // ld1r {v7.2d}, [x1], #8
    ];

    let jit = assert_diff_exact(
        "advsimd_sat_tbl_tbx_ushl_sshl_ld1r",
        &insns,
        |cpu, bus| {
            cpu.v[0] = u128::from_le_bytes([
                0xFF, 0x80, 0x7F, 0x00, 0x01, 0xFE, 0x40, 0xC0,
                0x10, 0xF0, 0x7F, 0x80, 0x00, 0xFF, 0x55, 0xAA,
            ]);
            cpu.v[1] = u128::from_le_bytes([
                0x02, 0x80, 0x05, 0x01, 0xFF, 0x03, 0x40, 0xC0,
                0x20, 0x20, 0x01, 0x81, 0x01, 0x01, 0xAA, 0x55,
            ]);
            cpu.v[30] = u128::from_le_bytes([
                0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17,
                0x18, 0x19, 0x1A, 0x1B, 0x1C, 0x1D, 0x1E, 0x1F,
            ]);
            cpu.v[31] = u128::from_le_bytes([
                0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27,
                0x28, 0x29, 0x2A, 0x2B, 0x2C, 0x2D, 0x2E, 0x2F,
            ]);
            // TBL/TBX index vector hitting every boundary (0, 15, 16, 31, 32, 47, 48, 63, 64, 127, 128, 255)
            let tbl_idx = u128::from_le_bytes([
                0, 15, 16, 31, 32, 47, 48, 63, 64, 65, 127, 128, 200, 240, 254, 255,
            ]);
            cpu.v[10] = tbl_idx;
            cpu.v[11] = 0xDEAD_BEEF_CAFE_BABE_1122_3344_5566_7788u128;
            cpu.v[15] = 0x9988_7766_5544_3322_1100_FFEE_DDCC_BBAAu128;
            cpu.v[16] = tbl_idx;
            // USHL/SSHL source data (both negative and positive values across all lane widths)
            cpu.v[17] = u128::from_le_bytes([
                0x81, 0x7E, 0xF0, 0x0F, 0xAA, 0x55, 0x80, 0xFF,
                0x01, 0xFE, 0x93, 0x6C, 0xC5, 0x3A, 0x80, 0x7F,
            ]);
            // Signed byte shifts covering -128, -32, -16, -8, -7, -1, 0, 1, 7, 8, 15, 16, 31, 32, 63, 127
            cpu.v[18] = u128::from_le_bytes([
                (-128i8) as u8, (-32i8) as u8, (-16i8) as u8, (-8i8) as u8,
                (-7i8) as u8, (-1i8) as u8, 0u8, 1u8,
                7u8, 8u8, 15u8, 16u8,
                31u8, 32u8, 63u8, 127u8,
            ]);
            // 2D shifts: lane0 = -63 (0xC1), lane1 = +5; and v29: lane0 = -128 (0x80), lane1 = +64 (0x40)
            cpu.v[28] = (0xFFFF_FFFF_FFFF_FFC1u64 as u128) | ((0x0000_0000_0000_0005u64 as u128) << 64);
            cpu.v[29] = (0x0000_0000_0000_0080u64 as u128) | ((0x0000_0000_0000_0040u64 as u128) << 64);

            let data_off = 0x1_9000usize;
            for i in 0..32usize {
                bus.ram[data_off + i] = (0xA0 + i) as u8;
            }
            cpu.x[1] = GUEST_RAM_BASE + data_off as u64;
            cpu.x[2] = 5;
        },
        |_| {},
        0,
        0,
        true,
    );
    assert_ne!(jit.fpsr & (1 << 27), 0, "saturating ops must set FPSR.QC");
    assert_eq!(jit.interp_calls, 1, "all lowered AdvSIMD ops and LD1R must stay native");
}

#[test]
fn diff_advsimd_extended_three_same_diff_misc_shift_and_indexed() {
    let enc_3same = |q: u32, u: u32, size: u32, rm: u32, op: u32, rn: u32, rd: u32| -> u32 {
        0x0E20_0400 | (q << 30) | (u << 29) | (size << 22) | (rm << 16) | (op << 11) | (rn << 5) | rd
    };
    let enc_3diff = |q: u32, u: u32, size: u32, rm: u32, op: u32, rn: u32, rd: u32| -> u32 {
        0x0E20_0000 | (q << 30) | (u << 29) | (size << 22) | (rm << 16) | (op << 12) | (rn << 5) | rd
    };
    let enc_2misc = |q: u32, u: u32, size: u32, op: u32, rn: u32, rd: u32| -> u32 {
        0x0E20_0800 | (q << 30) | (u << 29) | (size << 22) | (op << 12) | (rn << 5) | rd
    };
    let enc_shimm = |q: u32, u: u32, immh: u32, immb: u32, op: u32, rn: u32, rd: u32| -> u32 {
        0x0F00_0400 | (q << 30) | (u << 29) | (immh << 19) | (immb << 16) | (op << 11) | (rn << 5) | rd
    };
    let enc_idx_h = |q: u32, u: u32, rm: u32, idx: u32, op: u32, rn: u32, rd: u32| -> u32 {
        let h = (idx >> 2) & 1;
        let l = (idx >> 1) & 1;
        let m = idx & 1;
        0x0F40_0000 | (q << 30) | (u << 29) | (l << 21) | (m << 20) | ((rm & 0xF) << 16) | (op << 12) | (h << 11) | (rn << 5) | rd
    };
    let enc_idx_s = |q: u32, u: u32, rm: u32, idx: u32, op: u32, rn: u32, rd: u32| -> u32 {
        let h = (idx >> 1) & 1;
        let l = idx & 1;
        0x0F80_0000 | (q << 30) | (u << 29) | (l << 21) | (rm << 16) | (op << 12) | (h << 11) | (rn << 5) | rd
    };

    // Part A: FP three-same, pairwise FP, FP two-reg misc (with NaN, -0.0, +/-Inf, +/-large, normal)
    let fp_insns = [
        enc_3same(1, 0, 0, 1, 0b11000, 0, 2),  // fmaxnm  v2.4s, v0.4s, v1.4s
        enc_3same(1, 0, 2, 1, 0b11000, 0, 3),  // fminnm  v3.4s, v0.4s, v1.4s
        enc_3same(1, 1, 2, 1, 0b11010, 0, 4),  // fabd    v4.4s, v0.4s, v1.4s
        enc_3same(1, 1, 0, 1, 0b11101, 0, 5),  // facge   v5.4s, v0.4s, v1.4s
        enc_3same(1, 1, 2, 1, 0b11101, 0, 6),  // facgt   v6.4s, v0.4s, v1.4s
        enc_3same(1, 0, 0, 1, 0b11111, 0, 7),  // frecps  v7.4s, v0.4s, v1.4s
        enc_3same(1, 0, 2, 1, 0b11111, 0, 8),  // frsqrts v8.4s, v0.4s, v1.4s
        enc_3same(1, 1, 0, 1, 0b11010, 0, 9),  // faddp   v9.4s, v0.4s, v1.4s
        enc_3same(0, 1, 0, 1, 0b11110, 0, 10), // fmaxp   v10.2s, v0.2s, v1.2s
        enc_3same(1, 1, 2, 1, 0b11110, 0, 11), // fminp   v11.4s, v0.4s, v1.4s
        enc_3same(1, 1, 0, 1, 0b11000, 0, 12), // fmaxnmp v12.4s, v0.4s, v1.4s
        enc_3same(1, 1, 3, 15, 0b11000, 14, 13), // fminnmp v13.2d, v14.2d, v15.2d
        enc_2misc(1, 0, 0, 0b11101, 16, 17),   // scvtf   v17.4s, v16.4s
        enc_2misc(1, 1, 0, 0b11101, 16, 18),   // ucvtf   v18.4s, v16.4s
        enc_2misc(1, 0, 1, 0b11101, 16, 19),   // scvtf   v19.2d, v16.2d
        enc_2misc(1, 1, 1, 0b11101, 16, 20),   // ucvtf   v20.2d, v16.2d
        enc_2misc(1, 0, 2, 0b11011, 0, 21),    // fcvtzs  v21.4s, v0.4s
        enc_2misc(1, 1, 2, 0b11011, 0, 22),    // fcvtzu  v22.4s, v0.4s
        enc_2misc(1, 0, 0, 0b11010, 0, 23),    // fcvtns  v23.4s, v0.4s
        enc_2misc(1, 1, 2, 0b11010, 0, 24),    // fcvtpu  v24.4s, v0.4s
        enc_2misc(1, 0, 1, 0b11011, 14, 25),   // fcvtms  v25.2d, v14.2d
        enc_2misc(1, 0, 2, 0b11000, 0, 26),    // frintp  v26.4s, v0.4s
        enc_2misc(1, 0, 0, 0b11001, 0, 27),    // frintm  v27.4s, v0.4s
        enc_2misc(1, 0, 2, 0b11001, 0, 28),    // frintz  v28.4s, v0.4s
        enc_2misc(1, 0, 2, 0b01100, 0, 29),    // fcmgt   v29.4s, v0.4s, #0.0
        enc_2misc(1, 1, 2, 0b01101, 0, 30),    // fcmle   v30.4s, v0.4s, #0.0
        enc_2misc(1, 0, 1, 0b10111, 0, 31),    // fcvtl2  v31.2d, v0.4s
        enc_2misc(1, 0, 1, 0b10110, 14, 31),   // fcvtn2  v31.4s, v14.2d
    ];
    let jit_fp = assert_diff_exact(
        "advsimd_extended_fp_ops",
        &fp_insns,
        |cpu, _| {
            let f0 = [0.0f32.to_bits(), (-0.0f32).to_bits(), (-3.5f32).to_bits(), 2.5f32.to_bits()];
            let f1 = [f32::INFINITY.to_bits(), 2.5f32.to_bits(), f32::INFINITY.to_bits(), 7.25f32.to_bits()];
            cpu.v[0] = (f0[0] as u128) | ((f0[1] as u128) << 32) | ((f0[2] as u128) << 64) | ((f0[3] as u128) << 96);
            cpu.v[1] = (f1[0] as u128) | ((f1[1] as u128) << 32) | ((f1[2] as u128) << 64) | ((f1[3] as u128) << 96);
            cpu.v[14] = ((-4.25f64).to_bits() as u128) | ((f64::NAN.to_bits() as u128) << 64);
            cpu.v[15] = ((9.75f64).to_bits() as u128) | (((-1.5f64).to_bits() as u128) << 64);
            cpu.v[16] = 0xFFFF_FFFF_8000_0000_7FFF_FFFF_0000_002Au128;
        },
        |_| {},
        0,
        0,
        true,
    );
    assert_eq!(jit_fp.v[25] as u64 as i64, -5, "FCVTMS(-4.25) must round toward -inf to -5");
    assert_eq!((jit_fp.v[24] >> 96) as u32, 3, "FCVTPU(2.5) must round toward +inf to 3");
    assert_eq!(f32::from_bits(jit_fp.v[7] as u32), 2.0f32, "FRECPS(0.0, +inf) must return 2.0");
    assert_eq!(f32::from_bits(jit_fp.v[8] as u32), 1.5f32, "FRSQRTS(0.0, +inf) must return 1.5");
    assert_eq!(jit_fp.interp_calls, 1, "all lowered FP AdvSIMD ops must stay native");

    // Part B: Integer three-same, three-diff, shift-imm, narrowing, indexed
    let int_insns = [
        enc_3same(1, 0, 0, 1, 0b00000, 0, 2),  // shadd   v2.16b, v0.16b, v1.16b
        enc_3same(1, 1, 0, 1, 0b00000, 0, 3),  // uhadd   v3.16b, v0.16b, v1.16b
        enc_3same(1, 0, 1, 1, 0b00010, 0, 4),  // srhadd  v4.8h,  v0.8h,  v1.8h
        enc_3same(1, 1, 0, 1, 0b00010, 0, 5),  // urhadd  v5.16b, v0.16b, v1.16b
        enc_3same(1, 0, 0, 1, 0b01110, 0, 6),  // sabd    v6.16b, v0.16b, v1.16b
        enc_3same(1, 1, 1, 1, 0b01111, 0, 7),  // uaba    v7.8h,  v0.8h,  v1.8h
        enc_3same(1, 0, 2, 1, 0b10111, 0, 8),  // addp    v8.4s,  v0.4s,  v1.4s
        enc_3same(0, 1, 1, 1, 0b10100, 0, 9),  // umaxp   v9.4h,  v0.4h,  v1.4h
        enc_3same(1, 0, 0, 1, 0b10101, 0, 10), // sminp   v10.16b, v0.16b, v1.16b
        enc_3same(1, 1, 1, 1, 0b10110, 0, 11), // sqrdmulh v11.8h, v0.8h, v1.8h (triggers FPSR.QC!)
        enc_3diff(0, 0, 0, 1, 0b0000, 0, 12),  // saddl   v12.8h, v0.8b, v1.8b
        enc_3diff(1, 1, 0, 1, 0b0001, 12, 13), // uaddw2  v13.8h, v12.8h, v1.16b
        enc_3diff(1, 0, 1, 1, 0b0111, 0, 14),  // sabdl2  v14.4s, v0.8h, v1.8h
        enc_3diff(0, 1, 1, 1, 0b0101, 0, 14),  // uabal   v14.4s, v0.4h, v1.4h
        enc_3diff(1, 1, 0, 1, 0b0100, 0, 15),  // raddhn2 v15.16b, v0.8h, v1.8h
        enc_3diff(0, 0, 1, 1, 0b0110, 0, 16),  // subhn   v16.4h, v0.4s, v1.4s
        enc_2misc(1, 1, 0, 0b10011, 0, 17),    // shll2   v17.8h, v0.16b, #8
        enc_2misc(0, 0, 0, 0b10100, 0, 18),    // sqxtn   v18.8b, v0.8h
        enc_2misc(1, 1, 0, 0b10100, 1, 18),    // uqxtn2  v18.16b, v1.8h
        enc_2misc(0, 1, 1, 0b10010, 0, 19),    // sqxtun  v19.4h, v0.4s
        enc_shimm(0, 1, 0b0001, 0, 0b10100, 0, 20), // uxtl  v20.8h, v0.8b (ushll #0)
        enc_shimm(1, 0, 0b0010, 3, 0b10100, 0, 21), // sshll2 v21.4s, v0.8h, #3
        enc_shimm(0, 0, 0b0001, 5, 0b10000, 0, 22), // shrn  v22.8b, v0.8h, #3
        enc_shimm(1, 0, 0b0001, 4, 0b10001, 1, 22), // rshrn2 v22.16b, v1.8h, #4
        enc_shimm(0, 1, 0b0001, 4, 0b10011, 0, 23), // uqrshrn v23.8b, v0.8h, #4
        enc_shimm(1, 0, 0b0010, 6, 0b10011, 0, 24), // sqrshrn2 v24.8h, v0.4s, #10
        enc_shimm(1, 1, 0b0001, 0, 0b00100, 0, 25), // urshr v25.16b, v0.16b, #8 (shift==esize!)
        enc_shimm(1, 0, 0b0001, 0, 0b00100, 0, 26), // srshr v26.16b, v0.16b, #8 (shift==esize!)
        enc_shimm(1, 0, 0b0010, 5, 0b00110, 0, 27), // srsra v27.8h, v0.8h, #11
        enc_shimm(1, 1, 0b0100, 3, 0b01010, 0, 28), // sli   v28.4s, v0.4s, #3
        enc_shimm(1, 1, 0b0100, 5, 0b01000, 1, 28), // sri   v28.4s, v1.4s, #27
        enc_shimm(1, 1, 0b1000, 0, 0b01000, 1, 28), // sri   v28.2d, v1.2d, #64 (shift==esize!)
        enc_idx_h(1, 0, 1, 5, 0b1000, 0, 29),       // mul   v29.8h, v0.8h, v1.h[5] (odd M=1!)
        enc_idx_h(1, 1, 1, 3, 0b0000, 0, 29),       // mla   v29.8h, v0.8h, v1.h[3]
        enc_idx_s(1, 0, 1, 2, 0b1010, 0, 30),       // smull2 v30.2d, v0.4s, v1.s[2]
        enc_idx_h(1, 0, 1, 1, 0b1101, 0, 31),       // sqrdmulh v31.8h, v0.8h, v1.h[1]
    ];
    let jit_int = assert_diff_exact(
        "advsimd_extended_int_ops",
        &int_insns,
        |cpu, _| {
            // Includes -32768 (0x8000) in lane 0 of both v0 and v1 to test SQRDMULH saturation!
            cpu.v[0] = u128::from_le_bytes([
                0x00, 0x80, 0xFF, 0x7F, 0x01, 0x80, 0xFE, 0xFF,
                0x80, 0x00, 0x7F, 0xFF, 0x55, 0xAA, 0xFF, 0xFF,
            ]);
            cpu.v[1] = u128::from_le_bytes([
                0x00, 0x80, 0x01, 0x80, 0xFF, 0x7F, 0x02, 0x00,
                0xFF, 0xFF, 0x80, 0x80, 0xAA, 0x55, 0x01, 0xFE,
            ]);
            cpu.v[7] = 0x1111_2222_3333_4444_5555_6666_7777_8888u128;
            cpu.v[15] = 0xDEAD_BEEF_CAFE_BABE_1234_5678_9ABC_DEF0u128;
            cpu.v[24] = 0x0123_4567_89AB_CDEF_FEDC_BA98_7654_3210u128;
            cpu.v[27] = 0x0001_FFFF_7FFF_8000_0002_FFFE_1234_5678u128;
            cpu.v[28] = 0xAAAA_BBBB_CCCC_DDDD_EEEE_FFFF_1111_2222u128;
        },
        |_| {},
        0,
        0,
        true,
    );
    assert_ne!(jit_int.fpsr & (1 << 27), 0, "saturating SQRDMULH/SQXTN/UQRSHRN must set FPSR.QC");
    assert_eq!(jit_int.interp_calls, 1, "all lowered integer AdvSIMD ops must stay native");
}

#[test]
fn diff_intra_region_ret_live_and_dead_nzcv_callers() {
    // Helper at +36 sets lazy NZCV via `subs x0, x0, x1; ret`.
    // Caller A (+0..+16) is an assembly caller reading N/Z/C/V directly after `ret`!
    // Caller B (+20..+32) immediately clobbers NZCV via `subs` (dead NZCV on return site!).
    // Caller A MUST still observe exact N/Z/C/V while Caller B takes the dead-NZCV fast path.
    let insns = [
        // Caller A (+0): bl +36 (helper), then inspect all 4 NZCV flags!
        0x9400_0009, // +0:  bl +36 -> helper
        0x9A9F_07EA, // +4:  cset x10, ne
        0x9A9F_37EB, // +8:  cset x11, hs (C==1)
        0x9A9F_57EC, // +12: cset x12, mi (N==1)
        0x9A9F_77ED, // +16: cset x13, vs (V==1)
        // Caller B (+20): bl +16 (helper), then immediately overwrite NZCV!
        0x9400_0004, // +20: bl +16 -> helper
        0xF100_0402, // +24: subs x2, x0, #1
        0x9A9F_17EE, // +28: cset x14, eq
        0x1400_0003, // +32: b +12 -> end (HVC sentinel)
        // helper (+36):
        0xEB01_0000, // +36: subs x0, x0, x1
        0xD65F_03C0, // +40: ret
    ];
    for &(x0, x1) in &[
        (10u64, 10u64),                // Z=1, C=1, N=0, V=0
        (3u64, 10u64),                 // Z=0, C=0, N=1, V=0
        (0x8000_0000_0000_0000u64, 1), // signed underflow -> V=1, C=1, N=0, Z=0
        (0x7FFF_FFFF_FFFF_FFFFu64, u64::MAX), // signed overflow -> V=1, C=0, N=1, Z=0
        (11u64, 5u64),                 // Z=0, C=1, N=0, V=0 -> second call x0=1 -> x2=0 -> eq
    ] {
        for &side_exit in &[false, true] {
            let jit = assert_diff_exact(
                "intra_region_ret_live_and_dead_nzcv_callers",
                &insns,
                |cpu, _| {
                    cpu.x[0] = x0;
                    cpu.x[1] = x1;
                },
                |opts| {
                    opts.side_exit_slow_mem = side_exit;
                },
                0,
                0,
                true,
            );
            assert_eq!(jit.interp_calls, 1, "intra-region BL/RET must stay native with zero fallbacks");
        }
    }
}

#[test]
fn diff_descending_and_preindexed_anchored_mem_and_page_bounds() {
    // Tests:
    // 1. Pre-indexed `stp x29, x30, [sp, #-64]!` anchoring subsequent `stp`s at +48, +32, +16
    // 2. Descending-offset `ldp`s (`[sp, #48]`, `[sp, #32]`, `[sp, #16]`, `[sp, #0]`)
    // 3. Overlapping negative-delta `ldp x10, x11, [x1, #8]` after `ldr x9, [x1, #16]`
    //    (neg = 8, access_bytes = 16 -> tests BOTH lower underflow and upper page-cross guards!)
    // 4. Anchored `ldraa` load following `ldr` on the same base!
    let insns = [
        0xA9BC_7BFD, // stp x29, x30, [sp, #-64]!
        0xA903_4FF4, // stp x20, x19, [sp, #48]
        0xA902_57F6, // stp x22, x21, [sp, #32]
        0xA901_5FF8, // stp x24, x23, [sp, #16]
        0xA943_13E3, // ldp x3, x4, [sp, #48]
        0xA942_1BE5, // ldp x5, x6, [sp, #32]
        0xA941_23E7, // ldp x7, x8, [sp, #16]
        0xA940_2FE9, // ldp x9, x11, [sp, #0]
        0xF940_082C, // ldr x12, [x1, #16]
        0xA940_B82D, // ldp x13, x14, [x1, #8]   (delta = -8, bytes = 16!)
        0xF820_042F, // ldraa x15, [x1, #0]      (delta = -8, anchored!)
        0x9101_03FF, // add sp, sp, #64
    ];
    // Part A: In-page execution (mid-page and exact upper-bound fit) must match bit-for-bit inline.
    for &(label, x1_off, sp_off) in &[
        ("mid_page", 0x1_8100usize, 0x1_8200usize),
        ("page_end_exact_fit", 0x1_BFE8usize, 0x1_8200usize), // on 16K page: +0x3FE8+16=+0x3FF8, +8..+24 fits [0x3FF0..0x4000)!
    ] {
        let jit = assert_diff_exact(
            label,
            &insns,
            |cpu, bus| {
                cpu.sp_el1 = GUEST_RAM_BASE + sp_off as u64;
                cpu.sp_el0 = GUEST_RAM_BASE + sp_off as u64;
                cpu.x[1] = GUEST_RAM_BASE + x1_off as u64;
                cpu.x[19] = 0x1919_1919_1919_1919;
                cpu.x[20] = 0x2020_2020_2020_2020;
                cpu.x[21] = 0x2121_2121_2121_2121;
                cpu.x[22] = 0x2222_2222_2222_2222;
                cpu.x[23] = 0x2323_2323_2323_2323;
                cpu.x[24] = 0x2424_2424_2424_2424;
                cpu.x[29] = 0x2929_2929_2929_2929;
                cpu.x[30] = 0x3030_3030_3030_3030;
                for i in 0..8usize {
                    let off = x1_off + i * 8;
                    bus.ram[off..off + 8]
                        .copy_from_slice(&(0xCAFE_0000_0000_0000u64 | i as u64).to_le_bytes());
                }
            },
            |opts| {
                opts.side_exit_slow_mem = true;
            },
            0x1_8000,
            0x4000,
            true,
        );
        assert_eq!(jit.interp_calls, 1, "{label}: all in-page anchored accesses must run inline");
    }

    // Part B: Negative-delta anchored side-exit guards (both lower page-start underflow AND
    // overlapping negative-delta upper page-end overflow) must exit cleanly with EXIT_INTERP_ONE
    // at the exact guarded instruction without reading across page boundaries.
    let base_va = GUEST_RAM_BASE + 0x4000;
    let page_boundary = GUEST_RAM_BASE + 0x2_0000; // 16 KiB boundary
    // 1. Lower page-start underflow: `ldr x12, [x1, #16]` hits page N+1 at +0; `ldp x13, x14, [x1, #8]`
    //    has delta=-8 (`page_off = 0 < 8`) -> MUST side-exit!
    // 2. Upper page-end overflow on overlapping negative delta: `ldr w12, [x1, #16]` hits page N at
    //    `page_size - 4`; `ldp x13, x14, [x1, #8]` has `neg=8, bytes=16` (`over=7`, `page_off > page_mask - 7`) -> MUST side-exit!
    for &(label, first_insn, x1_va, expect_x12) in &[
        ("neg_delta_lower_underflow", 0xF940_082Cu32, page_boundary - 16, 0xAAAA_BBBB_CCCC_DDDDu64),
        ("neg_delta_upper_overflow", 0xB940_102Cu32, page_boundary - 20, 0x5566_7788u64),
    ] {
        let pair_insns: [u32; 3] = [
            first_insn,  // ldr x12/w12, [x1, #16] (seeds anchor!)
            0xA940_B82D, // ldp x13, x14, [x1, #8] (negative delta -8, size 16!)
            0xD400_0002, // hvc #0
        ];
        let mut page = vec![0u8; 16384];
        for (i, &w) in pair_insns.iter().enumerate() {
            page[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        let compiled = compile_page(
            &page,
            &CompileOptions {
                base_va,
                page_size: 16384,
                entry_offsets: vec![0],
                enable_base_cache: true,
                side_exit_slow_mem: true,
                ..Default::default()
            },
        )
        .expect("compile neg-delta boundary page");
        let mut bus = TestBus::new();
        bus.write_insns(base_va, &pair_insns);
        let first_off = (x1_va + 16 - GUEST_RAM_BASE) as usize;
        bus.ram[first_off..first_off + 8].copy_from_slice(&expect_x12.to_le_bytes());
        let mut cpu = Cpu::new();
        cpu.pc = base_va;
        cpu.sp_el1 = GUEST_RAM_BASE + 0x3_0000;
        cpu.sp_el0 = GUEST_RAM_BASE + 0x3_0000;
        cpu.pstate = PSTATE_EL1H_MASKED;
        cpu.x[1] = x1_va;

        let st = run_in_v8(
            &[PageSpec {
                base_va,
                wasm_bytes: compiled.wasm_bytes,
                entry_offsets: compiled.block_entries.iter().map(|&(off, _)| off).collect(),
                is_smc_protected: false,
            }],
            &cpu,
            &bus.ram,
            base_va + 8,
            14,
            10_000,
            false,
            true,
            ChainMode::Disabled,
            &[],
            &[],
            0,
            0,
        );
        assert_eq!(st.exit_reason, EXIT_INTERP_ONE, "{label}: must side-exit with EXIT_INTERP_ONE");
        assert_eq!(st.pc, base_va + 4, "{label}: side-exit PC must point to LDP");
        assert_eq!(st.insn_count, 1, "{label}: only first load must be counted");
        assert_eq!(st.x[12], expect_x12, "{label}: first load must have completed");
        assert_eq!(st.x[13], 0, "{label}: guarded LDP must not commit data");
        assert_eq!(st.x[14], 0, "{label}: guarded LDP must not commit data");
    }
}

#[test]
fn diff_smp_atomics_and_ld1_preserve_lazy_flags_side_exit() {
    // Part A (single-core): Live `CmpImm` lazy flags directly referencing promoted GPR `x10`
    // MUST survive inline across LDAR, STLR, CAS, LDADD, LDAPR, LDAPUR, STLUR, LD1R, LD1, ST1,
    // including when `ldar x10, [x1]` clobbers `x10` (`detach_lazy_if_uses`)!
    let insns = [
        0xF100_1D5F, // cmp    x10, #7             (LazyFlags::CmpImm referencing promoted x10!)
        0xC8DF_FC22, // ldar   x2, [x1]
        0xC89F_FC23, // stlr   x3, [x1]
        0xC8E3_FC24, // cas    x3, x4, [x1]
        0xF8E5_0026, // ldadd  x5, x6, [x1]
        0xF8BF_C027, // ldapr  x7, [x1]
        0xD940_8028, // ldapur x8, [x1, #8]
        0xD900_8029, // stlur  x9, [x1, #8]
        0x4D40_CC20, // ld1r   {v0.2d}, [x1]
        0x4C40_7021, // ld1    {v1.16b}, [x1]
        0x4C00_7181, // st1    {v1.16b}, [x12]
        0xC8DF_FC2A, // ldar   x10, [x1]           (clobbers x10 referenced by LazyFlags::CmpImm!)
        0x9A9F_17ED, // cset   x13, eq
        0x9A9F_37EE, // cset   x14, hs
        0x9A9F_57EF, // cset   x15, mi
    ];
    for &(label, base_off, x10_init) in &[
        ("aligned_eq_7", 0x1_8040usize, 7u64),
        ("aligned_lt_7", 0x1_8040usize, 5u64),
    ] {
        for &side_exit in &[true, false] {
            let jit = assert_diff_exact(
                label,
                &insns,
                |cpu, bus| {
                    cpu.x[1] = GUEST_RAM_BASE + base_off as u64;
                    cpu.x[12] = GUEST_RAM_BASE + 0x1_8100;
                    cpu.x[3] = 0x1111_2222_3333_4444;
                    cpu.x[4] = 0x5555_6666_7777_8888;
                    cpu.x[5] = 0x10;
                    cpu.x[9] = 0x9999_AAAA_BBBB_CCCC;
                    cpu.x[10] = x10_init;
                    bus.ram[base_off..base_off + 8]
                        .copy_from_slice(&0x0102_0304_0506_0708u64.to_le_bytes());
                    bus.ram[base_off + 8..base_off + 16]
                        .copy_from_slice(&0x1112_1314_1516_1718u64.to_le_bytes());
                },
                |opts| {
                    opts.side_exit_slow_mem = side_exit;
                },
                0x1_8040,
                0x100,
                true,
            );
            assert_eq!(jit.interp_calls, 1, "{label} (side_exit={side_exit}) must run inline");
            assert_eq!(jit.x[13], u64::from(x10_init == 7));
        }
    }

    // Part B (real SMP + shared WebAssembly.Memory): exercise `emit_fast_tlb_aligned_side_exit`
    // across all SMP atomics (`LDAR`/`STLR`/`CAS`/`LDADD`/`LDAPR`/`LDAPUR`/`STLUR`) + `LD1`/`ST1`/`LD1R`
    // on both aligned fast-path (0 fallbacks, exact CSET after x10 clobber) and unaligned side-exit
    // (`EXIT_INTERP_ONE` at exact LDAR PC with exact materialized NZCV `Z=1, C=1`).
    let mut smp_insns = insns.to_vec();
    smp_insns.push(0xD400_0002); // hvc #0
    let base_va = GUEST_RAM_BASE + 0x4000;
    let mut page = vec![0u8; 4096];
    for (i, &w) in smp_insns.iter().enumerate() {
        page[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    let compiled = compile_page(
        &page,
        &CompileOptions {
            base_va,
            page_size: 4096,
            entry_offsets: vec![0],
            enable_simd: true,
            enable_base_cache: true,
            side_exit_slow_mem: true,
            smp: true,
            shared_memory_max_pages: Some(256),
            ..Default::default()
        },
    )
    .expect("compile SMP atomics page");
    assert_eq!(compiled.stats.num_fallbacks, 1, "only HVC sentinel should fall back in SMP");

    let hex: String = compiled.wasm_bytes.iter().map(|b| format!("{b:02x}")).collect();
    let script = format!(
        r#"
        const bytes = Uint8Array.from("{hex}".match(/../g).map(h => parseInt(h, 16)));
        const memory = new WebAssembly.Memory({{ initial: 64, maximum: 256, shared: true }});
        const jit_table = new WebAssembly.Table({{ initial: 16, element: "anyfunc" }});
        const dv = new DataView(memory.buffer);
        const CPU = 0x1000, TLB = 0x4000, RAM = 0x100000, WFE = 0x2000, SEV = 0x2004;
        const DATA_VA = 0x40018000n;
        const tlbGenShifted = 1 << 8;
        let interpCalls = 0;
        const inst = new WebAssembly.Instance(new WebAssembly.Module(bytes), {{
            env: {{
                memory, jit_table,
                jit_slow_load: () => 0n, jit_slow_store: () => 0,
                jit_slow_load_v128: () => 0, jit_slow_store_v128: () => 0,
                jit_interp_one: (c, pc) => {{
                    interpCalls++;
                    dv.setBigUint64(c + 272, BigInt.asUintN(64, pc), true);
                    dv.setUint32(c + 840, 1, true);
                    return 1;
                }},
                jit_dc_zva: () => 0, jit_tlb_refill: () => 0,
            }},
        }});

        function runCase(addrOff) {{
            new Uint8Array(memory.buffer, CPU, 992).fill(0);
            for (let i = 0; i < 2048; i++) dv.setBigUint64(TLB + i * 16, 0xFFFFFFFFFFFFFFFFn, true);
            const vp = DATA_VA >> 12n;
            const e = TLB + Number(vp & 2047n) * 16;
            dv.setBigUint64(e, vp, true);
            dv.setUint32(e + 8, RAM + 0x18000, true);
            dv.setUint32(e + 12, tlbGenShifted | 3, true);
            dv.setBigUint64(RAM + 0x18000 + addrOff, 0x0102030405060708n, true);
            dv.setBigUint64(RAM + 0x18000 + addrOff + 8, 0x1112131415161718n, true);
            dv.setBigUint64(CPU + 8, DATA_VA + BigInt(addrOff), true);      // x1
            dv.setBigUint64(CPU + 24, 0x1111222233334444n, true);           // x3
            dv.setBigUint64(CPU + 32, 0x5555666677778888n, true);           // x4
            dv.setBigUint64(CPU + 40, 0x10n, true);                         // x5
            dv.setBigUint64(CPU + 72, 0x9999AAAABBBBCCCCn, true);           // x9
            dv.setBigUint64(CPU + 80, 7n, true);                            // x10 == 7 -> cmp x10, #7 sets Z=1,C=1
            dv.setBigUint64(CPU + 96, DATA_VA + 0x100n, true);              // x12
            dv.setBigUint64(CPU + 272, {base_va}n, true);                   // pc
            dv.setBigUint64(CPU + 280, 0x800003C5n, true);                  // stale N=1 before cmp!
            dv.setInt32(CPU + 808, 10000, true);
            dv.setUint32(CPU + 812, tlbGenShifted, true);
            dv.setUint32(CPU + 816, TLB, true);
            dv.setUint32(CPU + 820, 2047, true);
            dv.setUint32(CPU + 824, 12, true);
            dv.setUint32(CPU + 828, RAM, true);
            dv.setUint32(CPU + 832, 1, true);
            dv.setUint32(CPU + 836, 2, true);
            dv.setUint32(CPU + 916, WFE, true);
            dv.setUint32(CPU + 920, SEV, true);
            interpCalls = 0;
            const reason = inst.exports.run(CPU, 0);
            return {{
                reason,
                pc: dv.getBigUint64(CPU + 272, true),
                pstate: dv.getBigUint64(CPU + 280, true),
                x10: dv.getBigUint64(CPU + 80, true),
                x13: dv.getBigUint64(CPU + 104, true),
                x14: dv.getBigUint64(CPU + 112, true),
                x15: dv.getBigUint64(CPU + 120, true),
                memVal: dv.getBigUint64(RAM + 0x18000 + addrOff, true),
                interpCalls,
            }};
        }}

        // 1. Aligned SMP fast-path: completes all 15 insns inline before HVC sentinel!
        const rAligned = runCase(0x40);
        if (rAligned.interpCalls !== 1 || rAligned.pc !== {hvc_va}n)
            throw new Error("aligned SMP expected HVC exit, got " + JSON.stringify(rAligned, (_, v) => typeof v === 'bigint' ? v.toString(16) : v));
        if (rAligned.memVal !== 0x5555666677778898n)
            throw new Error("aligned SMP CAS+LDADD mismatch: 0x" + rAligned.memVal.toString(16));
        if (rAligned.x10 !== 0x5555666677778898n || rAligned.x13 !== 1n || rAligned.x14 !== 1n || rAligned.x15 !== 0n)
            throw new Error("aligned SMP lazy CmpImm across x10 clobber corrupted: x13=" + rAligned.x13 + " x14=" + rAligned.x14 + " x15=" + rAligned.x15);

        // 2. Unaligned SMP atomic (+0x42): MUST side-exit with EXIT_INTERP_ONE at LDAR (+4) and materialized Z=1,C=1!
        const rUnaligned = runCase(0x42);
        if (rUnaligned.reason !== 1 || rUnaligned.pc !== {ldar_va}n)
            throw new Error("unaligned SMP expected EXIT_INTERP_ONE at LDAR, got reason=" + rUnaligned.reason + " pc=0x" + rUnaligned.pc.toString(16));
        if ((rUnaligned.pstate & 0xF0000000n) !== 0x60000000n)
            throw new Error("unaligned SMP side-exit lost lazy NZCV: got 0x" + (rUnaligned.pstate & 0xF0000000n).toString(16));
        console.log("SMP_ATOMICS_LAZY_OK");
        "#,
        hvc_va = base_va + 60,
        ldar_va = base_va + 4,
    );
    let out = std::process::Command::new("node")
        .arg("-e")
        .arg(&script)
        .output()
        .expect("node available for SMP atomics test");
    assert!(
        out.status.success(),
        "V8 SMP atomics lazy-flags test failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(String::from_utf8_lossy(&out.stdout).contains("SMP_ATOMICS_LAZY_OK"));
}

#[test]
fn diff_stxr_aliased_lazy_flags_succeed_and_fail() {
    // Regression: both failing and succeeding `STXR`/`STLXR` whose status register `rs` aliases
    // a promoted GPR referenced by live `LazyFlags` (`CmpImm`/`SubImm`) MUST preserve exact NZCV!
    let insns_fail = [
        0xD280_00E5, // movz  x5, #7
        0xF100_1CBF, // cmp   x5, #7             (LazyFlags::CmpImm referencing promoted x5: Z=1, C=1)
        0xC805_7C2B, // stxr  w5, x11, [x1]      (monitor invalid -> fails, x5 = 1)
        0x9A9F_17EC, // cset  x12, eq            (MUST be 1!)
        0x9A9F_37ED, // cset  x13, hs            (MUST be 1!)
        0xF100_1CC6, // subs  x6, x6, #7         (LazyFlags::SubImm referencing promoted x6)
        0xC806_FC2B, // stlxr w6, x11, [x1]      (monitor invalid -> fails, x6 = 1)
        0x9A9F_17EE, // cset  x14, eq
    ];
    let insns_succeed = [
        0xC85F_7C22, // ldxr  x2, [x1]           (arms exclusive monitor!)
        0xD280_00E5, // movz  x5, #7
        0xF100_1CBF, // cmp   x5, #7             (LazyFlags::CmpImm referencing promoted x5: Z=1, C=1)
        0xC805_7C2B, // stxr  w5, x11, [x1]      (succeeds -> x5 = 0)
        0x9A9F_17EC, // cset  x12, eq            (MUST be 1!)
        0x9A9F_37ED, // cset  x13, hs            (MUST be 1!)
        0xC85F_FC23, // ldaxr x3, [x1]
        0xF100_1CC6, // subs  x6, x6, #7
        0xC806_FC2B, // stlxr w6, x11, [x1]      (succeeds -> x6 = 0)
        0x9A9F_17EE, // cset  x14, eq
    ];
    for &(label, insns, expect_status) in &[
        ("stxr_fail_aliased_lazy", &insns_fail[..], 1u64),
        ("stxr_succeed_aliased_lazy", &insns_succeed[..], 0u64),
    ] {
        for &side_exit in &[true, false] {
            for &x6_init in &[7u64, 12u64] {
                let jit = assert_diff_exact(
                    label,
                    insns,
                    |cpu, bus| {
                        cpu.x[1] = GUEST_RAM_BASE + 0x1_8040;
                        cpu.x[6] = x6_init;
                        cpu.x[11] = 0xDEAD_BEEF_CAFE_BABE;
                        bus.ram[0x1_8040..0x1_8048].copy_from_slice(&0x1234u64.to_le_bytes());
                    },
                    |opts| {
                        opts.side_exit_slow_mem = side_exit;
                    },
                    0x1_8040,
                    16,
                    true,
                );
                assert_eq!(jit.x[5], expect_status, "{label} (side_exit={side_exit}) status mismatch");
                assert_eq!(jit.x[12], 1, "{label} (side_exit={side_exit}) CSET EQ after STXR corrupted");
                assert_eq!(jit.x[13], 1, "{label} (side_exit={side_exit}) CSET HS after STXR corrupted");
                assert_eq!(jit.x[14], u64::from(x6_init == 7));
                assert_eq!(jit.interp_calls, 1, "{label} must stay inline");
            }
        }
    }
}

#[test]
fn diff_intra_region_ret_preserves_nzcv_before_return_site_fault() {
    // Regression: intra-region `RET` returning to a caller block that has a load BEFORE its
    // NZCV kill (`ldr x2, [x3]; subs x4, x4, #1`) MUST materialize exact lazy NZCV from the
    // callee so a faulting load or `$SlowMemExit` preserves exact `SPSR_EL1.NZCV`!
    let base_va = GUEST_RAM_BASE + 0x4000;
    let unmapped_va = GUEST_RAM_BASE + 0x2_0000;
    let insns: [u32; 8] = [
        // Caller (+0):
        0x9400_0005, // +0:  bl +20 -> helper (+20)
        0xF940_0062, // +4:  ldr x2, [x3]      (faults/side-exits on unmapped page!)
        0xF100_0484, // +8:  subs x4, x4, #1   (kills NZCV AFTER load!)
        0x9A9F_17E5, // +12: cset x5, eq
        0xD400_0002, // +16: hvc #0
        // Helper (+20):
        0xF100_1400, // +20: subs x0, x0, #5   (lazy Z=1, C=1 when x0 == 5!)
        0xD65F_03C0, // +24: ret
        0xD503_201F, // +28: nop
    ];
    let mut page = vec![0u8; 16384];
    for (i, &w) in insns.iter().enumerate() {
        page[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    for &side_exit in &[true, false] {
        let compiled = compile_page(
            &page,
            &CompileOptions {
                base_va,
                page_size: 16384,
                entry_offsets: vec![0],
                enable_base_cache: true,
                side_exit_slow_mem: side_exit,
                ..Default::default()
            },
        )
        .expect("compile ret-fault page");
        let mut bus = TestBus::new();
        bus.write_insns(base_va, &insns);
        let mut cpu = Cpu::new();
        cpu.pc = base_va;
        cpu.sp_el1 = GUEST_RAM_BASE + 0x3_0000;
        cpu.sp_el0 = GUEST_RAM_BASE + 0x3_0000;
        cpu.pstate = PSTATE_EL1H_MASKED | 0x8000_0000; // stale N=1 before call!
        cpu.x[0] = 5; // helper `subs x0, x0, #5` sets Z=1, C=1 (0x6000_0000)!
        cpu.x[3] = unmapped_va;
        cpu.x[4] = 1;

        let st = run_in_v8(
            &[PageSpec {
                base_va,
                wasm_bytes: compiled.wasm_bytes,
                entry_offsets: compiled.block_entries.iter().map(|&(off, _)| off).collect(),
                is_smc_protected: false,
            }],
            &cpu,
            &bus.ram,
            base_va + 16,
            14,
            10_000,
            false,
            true,
            ChainMode::Disabled,
            &[],
            &[unmapped_va],
            0,
            0,
        );
        let expect_reason = if side_exit { EXIT_INTERP_ONE } else { EXIT_FAULT_OR_TRAP };
        assert_eq!(st.exit_reason, expect_reason, "side_exit={side_exit}: unexpected exit reason");
        assert_eq!(st.pc, base_va + 4, "side_exit={side_exit}: exit PC must be faulting ldr");
        assert_eq!(
            st.pstate & 0xF000_0000,
            0x6000_0000,
            "side_exit={side_exit}: faulting return-site load saw stale NZCV 0x{:08x} instead of helper Z=1,C=1",
            st.pstate & 0xF000_0000
        );
    }
}

#[test]
fn diff_excl_monitor_range_overlap_exact_boundaries() {
    // Monitored granule is [base + 0x80 ..= base + 0xBF].
    // Verify exact byte-level hit/miss boundaries for 8B, 1B, and 64B DC ZVA writes!
    let cases: &[(&str, u32, u64, u64)] = &[
        // (name, write_insn_with_rn=x2_rt=x10, write_offset_from_base, expected_stxr_status)
        ("8B_before_miss_0x78", 0xF900_004A, 0x78, 0), // [0x78..0x7F] -> miss
        ("8B_straddle_hit_0x79", 0xF900_004A, 0x79, 1), // [0x79..0x80] -> hit!
        ("8B_inside_hit_0xB8", 0xF900_004A, 0xB8, 1),  // [0xB8..0xBF] -> hit!
        ("8B_tail_straddle_0xBF", 0xF900_004A, 0xBF, 1), // [0xBF..0xC6] -> hit!
        ("8B_after_miss_0xC0", 0xF900_004A, 0xC0, 0),  // [0xC0..0xC7] -> miss
        ("1B_before_miss_0x7F", 0x3900_004A, 0x7F, 0), // [0x7F] -> miss
        ("1B_start_hit_0x80", 0x3900_004A, 0x80, 1),   // [0x80] -> hit!
        ("1B_end_hit_0xBF", 0x3900_004A, 0xBF, 1),     // [0xBF] -> hit!
        ("1B_after_miss_0xC0", 0x3900_004A, 0xC0, 0),  // [0xC0] -> miss
        ("dczva_before_miss_0x40", 0xD50B_7422, 0x40, 0), // [0x40..0x7F] -> miss
        ("dczva_same_hit_0x80", 0xD50B_7422, 0x80, 1),    // [0x80..0xBF] -> hit!
    ];
    for &(name, write_insn, w_off, expect_stxr) in cases {
        let insns = [
            0xC85F_7C23, // ldxr x3, [x1]
            write_insn,  // write to [x2]
            0xC805_7C2B, // stxr w5, x11, [x1]
        ];
        for &side_exit in &[true, false] {
            let jit = assert_diff_exact(
                name,
                &insns,
                |cpu, bus| {
                    let base = GUEST_RAM_BASE + 0x1_8000;
                    cpu.x[1] = base + 0x80;
                    cpu.x[2] = base + w_off;
                    cpu.x[10] = 0x1122_3344_5566_7788;
                    cpu.x[11] = 0xAABB_CCDD_EEFF_0011;
                    bus.ram[0x1_8080..0x1_8088].copy_from_slice(&0xDEAD_BEEFu64.to_le_bytes());
                },
                |opts| {
                    opts.side_exit_slow_mem = side_exit;
                },
                0x1_8000,
                0x100,
                true,
            );
            assert_eq!(jit.x[5], expect_stxr, "{name} (side_exit={side_exit}): wrong STXR status");
            assert_eq!(jit.interp_calls, 1, "{name} (side_exit={side_exit}): must stay inline");
        }
    }
}

#[test]
fn diff_dead_xzr_flag_ops_and_adcs_sbcs_dead_flags() {
    // Verifies dead XZR-dest flag setters (CMN/TST/CMP/ADCS/SBCS) and dead-flag ADCS/SBCS
    // (including rd aliasing a prior lazy-flag operand) match arm64-core bit-for-bit.
    let insns = [
        0xF100_042F, // subs x15, x1, #1         (live lazy flags for ADCS below!)
        0xBA02_0023, // adcs x3, x1, x2          (consumes C, writes x3, flags dead!)
        0xB100_0C3F, // cmn  x1, #3              (dead)
        0xF240_043F, // tst  x1, #3              (dead)
        0xEA02_003F, // tst  x1, x2              (dead)
        0xEB02_043F, // cmp  x1, x2, lsl #1      (dead)
        0xAB22_403F, // cmn  x1, w2, uxtw        (dead)
        0xFA02_003F, // sbcs xzr, x1, x2         (dead)
        0xEB02_003F, // cmp  x1, x2              (live lazy flags for SBCS below!)
        0xFA02_0021, // sbcs x1, x1, x2          (consumes C, aliases x1, flags dead!)
        0xF100_0824, // subs x4, x1, #2          (clobbers NZCV)
        0x9A9F_17E5, // cset x5, eq
    ];
    for &(x1, x2) in &[(0u64, 0u64), (1, 1), (5, 10), (u64::MAX, 1), (100, 33)] {
        let jit = assert_diff_exact(
            "dead_xzr_flag_ops_and_adcs_sbcs_dead_flags",
            &insns,
            |cpu, _| {
                cpu.x[1] = x1;
                cpu.x[2] = x2;
            },
            |opts| {
                opts.side_exit_slow_mem = true;
            },
            0,
            0,
            true,
        );
        assert_eq!(jit.interp_calls, 1, "all ALU/ADCS/SBCS ops must execute natively");
    }
}
