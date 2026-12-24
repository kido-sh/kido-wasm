//! Real executed MIPS & compile-latency benchmark suite for `kido-kirito`
//! running emitted `.wasm` modules inside Node.js (V8 TurboFan) and macOS WebKit `jsc` (FTL).

use kido_arm64_core::cpu::{Cpu, PSTATE_EL1H_MASKED};
use kido_arm64_core::gic::GicV2;
use kido_arm64_core::SystemBus;
use kido_kirito::{compile_page, CompileOptions};
use std::path::Path;
use std::process::Command;
use std::time::Instant;

const RAM_BASE: u64 = 0x4000_0000;
const RAM_SIZE: usize = 0x8_0000; // 512 KiB

struct BenchBus {
    ram: Vec<u8>,
    gic: GicV2,
}
impl BenchBus {
    fn new() -> Self {
        Self { ram: vec![0u8; RAM_SIZE], gic: GicV2::new() }
    }
    fn write_insns(&mut self, va: u64, insns: &[u32]) {
        let off = (va - RAM_BASE) as usize;
        for (i, &w) in insns.iter().enumerate() {
            self.ram[off + i * 4..off + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
    }
}
impl SystemBus for BenchBus {
    fn ram_base(&self) -> u64 { RAM_BASE }
    fn ram(&self) -> &[u8] { &self.ram }
    fn ram_mut(&mut self) -> &mut [u8] { &mut self.ram }
    fn mmio_read(&mut self, _: u64, _: usize) -> u64 { 0 }
    fn mmio_write(&mut self, _: u64, _: usize, _: u64) {}
    fn gic(&self) -> &GicV2 { &self.gic }
    fn gic_mut(&mut self) -> &mut GicV2 { &mut self.gic }
}

struct KernelBench {
    name: &'static str,
    pages: Vec<(u64, Vec<u8>, Vec<u32>)>,
    entry_pc: u64,
    halt_pc: u64,
    page_shift: u32,
    init_x: [u64; 31],
    init_sp: u64,
    init_v_lo: [u64; 32],
    expected_x0: u64,
    expected_insns: u64,
    bytes_copied: u64,
    compile_us: f64,
    wasm_bytes: usize,
    fallbacks: usize,
    budget: i32,
}

fn build_js_runner(b: &KernelBench, is_jsc: bool) -> String {
    let mut s = String::with_capacity(b.wasm_bytes * 4 + 4096);
    s.push_str(
        r#"
const CPU_PTR = 0x0400;
const TLB_PTR = 0x1000;
const CHAIN_PTR = 0x10000;
const RAM_PTR = 0x100000;
const mem = new WebAssembly.Memory({ initial: 64 });
const dv = new DataView(mem.buffer);
const u8 = new Uint8Array(mem.buffer);
const jitTable = new WebAssembly.Table({ element: 'anyfunc', initial: 64 });
"#,
    );
    s.push_str(&format!(
        "const guestRamBase = {}n; const pageShift = {}; const pageSize = 1 << pageShift; const pageMask = BigInt(pageSize - 1);\n",
        RAM_BASE, b.page_shift
    ));
    s.push_str(&format!(
        "const entryPc = {}n; const haltPc = {}n; const budget = {};\n",
        b.entry_pc, b.halt_pc, b.budget
    ));
    s.push_str(
        r#"
// Populate 16K/4K FastTLB for all 512 KiB RAM + initialize non-zero data pattern in data pages!
const tlbGenShifted = 1 << 8;
for (let i = 0; i < 2048; i++) {
  dv.setBigUint64(TLB_PTR + i * 16, 0xFFFFFFFFFFFFFFFFn, true);
}
for (let i = 0; i < 32768; i++) {
  dv.setBigUint64(CHAIN_PTR + i * 16, 0xFFFFFFFFFFFFFFFFn, true);
}
const numPages = 0x80000 >>> pageShift;
const basePage = guestRamBase >> BigInt(pageShift);
for (let p = 0; p < numPages; p++) {
  const vp = basePage + BigInt(p);
  const idx = Number(vp & 2047n);
  const e = TLB_PTR + idx * 16;
  dv.setBigUint64(e, vp, true);
  dv.setUint32(e + 8, RAM_PTR + (p << pageShift), true);
  dv.setUint32(e + 12, tlbGenShifted | 3, true);
}
for (let i = 0; i < 16384; i += 8) {
  dv.setBigUint64(RAM_PTR + 0x20000 + i, BigInt((i >>> 3) + 1), true);
}
const env = {
  memory: mem,
  jit_table: jitTable,
  jit_slow_load() { return 0n; },
  jit_slow_store() { return 0; },
  jit_slow_load_v128() { return 0; },
  jit_slow_store_v128() { return 0; },
  jit_interp_one(cpuPtr, pc) {
    dv.setBigUint64(cpuPtr + 272, BigInt.asUintN(64, pc), true);
    dv.setUint32(cpuPtr + 840, 1, true);
    return 1;
  },
  jit_dc_zva() { return 0; },
  jit_tlb_refill() { return 0; },
};
"#,
    );

    s.push_str("const pageMods = new Map();\n");
    for (idx, (base_va, wasm, entries)) in b.pages.iter().enumerate() {
        s.push_str("{ const bytes = new Uint8Array([");
        for (i, &byte) in wasm.iter().enumerate() {
            if i > 0 { s.push(','); }
            s.push_str(&byte.to_string());
        }
        s.push_str("]);\n");
        s.push_str(&format!(
            "const inst = new WebAssembly.Instance(new WebAssembly.Module(bytes), {{ env }});\nconst slot = {};\njitTable.set(slot, inst.exports.run);\npageMods.set({}n, inst.exports.run);\n",
            idx + 1,
            base_va
        ));
        for &off in entries {
            let va = base_va + off as u64;
            let cidx = kido_kirito::abi::jit_chain_index_pc(va);
            s.push_str(&format!(
                "dv.setBigUint64(CHAIN_PTR + {}, {}n, true); dv.setUint32(CHAIN_PTR + {}, slot, true); dv.setUint32(CHAIN_PTR + {}, 1, true);\n",
                cidx * 16, va, cidx * 16 + 8, cidx * 16 + 12
            ));
        }
        s.push_str("}\n");
    }

    s.push_str("function resetCpu() {\n");
    for (r, &x) in b.init_x.iter().enumerate().take(31) {
        s.push_str(&format!("  dv.setBigUint64(CPU_PTR + {}, {}n, true);\n", r * 8, x));
    }
    s.push_str(&format!("  dv.setBigUint64(CPU_PTR + 264, {}n, true);\n", b.init_sp));
    s.push_str("  dv.setBigUint64(CPU_PTR + 272, entryPc, true);\n");
    s.push_str(&format!("  dv.setBigUint64(CPU_PTR + 280, {}n, true);\n", PSTATE_EL1H_MASKED));
    for (r, &v_lo) in b.init_v_lo.iter().enumerate().take(32) {
        s.push_str(&format!(
            "  dv.setBigUint64(CPU_PTR + {}, {}n, true); dv.setBigUint64(CPU_PTR + {}, 0n, true);\n",
            288 + r * 16,
            v_lo,
            288 + r * 16 + 8
        ));
    }
    s.push_str(
        r#"  dv.setBigUint64(CPU_PTR + 800, 0n, true);
  dv.setInt32(CPU_PTR + 808, budget, true);
  dv.setUint32(CPU_PTR + 812, tlbGenShifted, true);
  dv.setUint32(CPU_PTR + 816, TLB_PTR, true);
  dv.setUint32(CPU_PTR + 820, 2047, true);
  dv.setUint32(CPU_PTR + 824, pageShift, true);
  dv.setUint32(CPU_PTR + 828, RAM_PTR, true);
  dv.setUint32(CPU_PTR + 832, 1, true);
  dv.setUint32(CPU_PTR + 836, 2, true);
  dv.setUint32(CPU_PTR + 840, 0, true);
  dv.setUint32(CPU_PTR + 856, CHAIN_PTR, true);
  dv.setUint32(CPU_PTR + 860, 1, true);
  dv.setUint32(CPU_PTR + 872, 0, true);
}
function runOnce() {
  resetCpu();
  const entryRun = pageMods.get(entryPc & ~pageMask);
  while (true) {
    const pc = dv.getBigUint64(CPU_PTR + 272, true);
    if (pc === haltPc) break;
    const pb = pc & ~pageMask;
    const fn = pageMods.get(pb);
    const reason = fn(CPU_PTR, Number(pc - pb));
    const npc = dv.getBigUint64(CPU_PTR + 272, true);
    if (npc === haltPc) break;
    if (reason === 0) { dv.setInt32(CPU_PTR + 808, budget, true); continue; }
    break;
  }
  return [dv.getBigUint64(CPU_PTR + 0, true), dv.getBigUint64(CPU_PTR + 800, true)];
}
// Warmup 3 runs so V8 TurboFan / JSC FTL reaches peak tier!
for (let w = 0; w < 3; w++) runOnce();
"#,
    );
    if is_jsc {
        s.push_str(
            r#"
const t0 = preciseTime();
let last;
const reps = 5;
for (let r = 0; r < reps; r++) last = runOnce();
const dt = (preciseTime() - t0) / reps;
print(last[0].toString() + "," + last[1].toString() + "," + (dt * 1000).toFixed(4));
"#,
        );
    } else {
        s.push_str(
            r#"
const t0 = performance.now();
let last;
const reps = 5;
for (let r = 0; r < reps; r++) last = runOnce();
const dt = (performance.now() - t0) / reps;
console.log(last[0].toString() + "," + last[1].toString() + "," + dt.toFixed(4));
"#,
        );
    }
    s
}

fn run_engine(cmd: &str, js: &str, is_jsc: bool) -> (u64, u64, f64) {
    let out = if is_jsc {
        Command::new(cmd).arg("-e").arg(js).output().expect("jsc failed")
    } else {
        Command::new(cmd).arg("-e").arg(js).output().expect("node failed")
    };
    if !out.status.success() {
        panic!(
            "{} failed:\n{}",
            cmd,
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let line = String::from_utf8(out.stdout).unwrap();
    let parts: Vec<&str> = line.trim().split(',').collect();
    (
        parts[0].parse().unwrap(),
        parts[1].parse().unwrap(),
        parts[2].parse().unwrap(),
    )
}

fn main() {
    let jsc_path = "/System/Library/Frameworks/JavaScriptCore.framework/Versions/A/Helpers/jsc";
    let has_jsc = Path::new(jsc_path).exists();
    let mut benches: Vec<KernelBench> = Vec::new();

    // 1. alu_loop: 6-insn ALU superblock loop, 10M iterations = 60M guest insns!
    {
        let base = RAM_BASE + 0x4000;
        let insns = [
            0x8B01_0000, // add x0, x0, x1
            0xCA00_0421, // eor x1, x1, x0, lsl #1
            0x8B41_0400, // add x0, x0, x1, lsr #1
            0x9100_0421, // add x1, x1, #1
            0xF100_0442, // subs x2, x2, #1
            0x54FF_FF61, // b.ne -20
            0xD400_0002, // hvc #0
        ];
        let mut bus = BenchBus::new();
        bus.write_insns(base, &insns);
        let opts = CompileOptions { base_va: base, page_size: 16384, entry_offsets: vec![0], ..Default::default() };
        let t0 = Instant::now();
        let c = compile_page(&bus.ram[0x4000..0x8000], &opts).unwrap();
        let compile_us = t0.elapsed().as_secs_f64() * 1e6;

        // Verify with 1000 iterations on arm64-core, compute exact 10M expected x0 in Rust!
        let mut x0 = 1u64;
        let mut x1 = 0x1234_5678u64;
        for _ in 0..10_000_000u64 {
            x0 = x0.wrapping_add(x1);
            x1 ^= x0 << 1;
            x0 = x0.wrapping_add(x1 >> 1);
            x1 = x1.wrapping_add(1);
        }
        let mut init_x = [0u64; 31];
        init_x[0] = 1;
        init_x[1] = 0x1234_5678;
        init_x[2] = 10_000_000;
        benches.push(KernelBench {
            name: "alu_loop (60M insns, 16K)",
            pages: vec![(base, c.wasm_bytes.clone(), vec![0])],
            entry_pc: base,
            halt_pc: base + 24,
            page_shift: 14,
            init_x,
            init_sp: RAM_BASE + 0x3_0000,
            init_v_lo: [0; 32],
            expected_x0: x0,
            expected_insns: 60_000_000,
            bytes_copied: 0,
            compile_us,
            wasm_bytes: c.wasm_bytes.len(),
            fallbacks: c.stats.num_fallbacks - 1, // exclude HVC sentinel
            budget: 1_000_000,
        });
    }

    // 2. mem_tlb_sum: sum 2048 u64s (16 KiB) x 4000 outer passes = 8.192M loads, 40.98M insns!
    for &(label, enable_base_cache) in &[
        ("mem_tlb_sum (no cache, 41M)", false),
        ("mem_tlb_sum (+base cache, 41M)", true),
    ] {
        let base = RAM_BASE + 0x4000;
        // outer: mov x3, x4; mov x2, #2048
        // inner: ldr x5, [x3], #8; add x0, x0, x5; subs x2, x2, #1; b.ne inner
        // subs x1, x1, #1; b.ne outer; hvc #0
        let insns = [
            0xAA04_03E3, // mov x3, x4
            0xD281_0002, // mov x2, #2048
            0xF840_8465, // ldr x5, [x3], #8
            0x8B05_0000, // add x0, x0, x5
            0xF100_0442, // subs x2, x2, #1
            0x54FF_FFA1, // b.ne -12 (inner)
            0xF100_0421, // subs x1, x1, #1
            0x54FF_FF21, // b.ne -28 (outer)
            0xD400_0002, // hvc #0
        ];
        let mut bus = BenchBus::new();
        bus.write_insns(base, &insns);
        let opts = CompileOptions {
            base_va: base,
            page_size: 16384,
            entry_offsets: vec![0],
            enable_base_cache,
            ..Default::default()
        };
        let t0 = Instant::now();
        let c = compile_page(&bus.ram[0x4000..0x8000], &opts).unwrap();
        let compile_us = t0.elapsed().as_secs_f64() * 1e6;

        let mut init_x = [0u64; 31];
        init_x[1] = 4000;
        init_x[4] = RAM_BASE + 0x2_0000;
        let expected_x0 = 4000u64 * (2048u64 * 2049 / 2);
        let expected_insns = 4000u64 * (2 + 2048 * 4 + 2);
        benches.push(KernelBench {
            name: label,
            pages: vec![(base, c.wasm_bytes.clone(), vec![0])],
            entry_pc: base,
            halt_pc: base + 32,
            page_shift: 14,
            init_x,
            init_sp: RAM_BASE + 0x3_0000,
            init_v_lo: [0; 32],
            expected_x0,
            expected_insns,
            bytes_copied: 0,
            compile_us,
            wasm_bytes: c.wasm_bytes.len(),
            fallbacks: c.stats.num_fallbacks - 1,
            budget: 1_000_000,
        });
    }

    // 3. simd_memcpy (v128 LDP Q0,Q1 + STP Q0,Q1 copying 16 KiB x 12,000 passes = 196.6 MB, 24.6M insns!)
    {
        let base = RAM_BASE + 0x4000;
        // outer: mov x3, x4; mov x5, x6; mov x2, #512 (512 * 32B = 16 KiB)
        // inner: ldp q0, q1, [x3], #32; stp q0, q1, [x5], #32; subs x2, x2, #1; b.ne inner
        // subs x1, x1, #1; b.ne outer; ldr x0, [x6]; hvc #0
        let insns = [
            0xAA04_03E3, // mov x3, x4 (src)
            0xAA06_03E5, // mov x5, x6 (dst)
            0xD280_4002, // mov x2, #512
            0xACC1_0460, // ldp q0, q1, [x3], #32
            0xAC81_04A0, // stp q0, q1, [x5], #32
            0xF100_0442, // subs x2, x2, #1
            0x54FF_FFA1, // b.ne -12
            0xF100_0421, // subs x1, x1, #1
            0x54FF_FF01, // b.ne -32
            0xF940_00C0, // ldr x0, [x6]
            0xD400_0002, // hvc #0
        ];
        let mut bus = BenchBus::new();
        bus.write_insns(base, &insns);
        let opts = CompileOptions { base_va: base, page_size: 16384, entry_offsets: vec![0], ..Default::default() };
        let t0 = Instant::now();
        let c = compile_page(&bus.ram[0x4000..0x8000], &opts).unwrap();
        let compile_us = t0.elapsed().as_secs_f64() * 1e6;

        let mut init_x = [0u64; 31];
        init_x[1] = 12_000;
        init_x[4] = RAM_BASE + 0x2_0000;
        init_x[6] = RAM_BASE + 0x2_4000;
        benches.push(KernelBench {
            name: "simd_memcpy v128 (197MB, 25M)",
            pages: vec![(base, c.wasm_bytes.clone(), vec![0])],
            entry_pc: base,
            halt_pc: base + 40,
            page_shift: 14,
            init_x,
            init_sp: RAM_BASE + 0x3_0000,
            init_v_lo: [0; 32],
            expected_x0: 1,
            expected_insns: 12_000 * (3 + 512 * 4 + 2) + 1,
            bytes_copied: 12_000 * 16_384,
            compile_us,
            wasm_bytes: c.wasm_bytes.len(),
            fallbacks: c.stats.num_fallbacks - 1,
            budget: 1_000_000,
        });
    }

    // 4. multi_block_cfg: 4-block diamond if/else loop (8M iterations = ~44M insns)
    for &(label, enable_structured_loops) in &[
        ("multi_block_cfg (br_table, 44M)", false),
        ("multi_block_cfg (struct, 44M)", true),
    ] {
        let base = RAM_BASE + 0x4000;
        let insns = [
            0xF240_003F, // tst x1, #1
            0x5400_0060, // b.eq +12 (else)
            0x9100_0C00, // add x0, x0, #3
            0x1400_0002, // b +8 (latch)
            0x9100_1400, // add x0, x0, #5
            0xF100_0421, // subs x1, x1, #1
            0x54FF_FF41, // b.ne -24 (header)
            0xD400_0002, // hvc #0
        ];
        let mut bus = BenchBus::new();
        bus.write_insns(base, &insns);
        let opts = CompileOptions {
            base_va: base,
            page_size: 16384,
            entry_offsets: vec![0],
            enable_structured_loops,
            ..Default::default()
        };
        let t0 = Instant::now();
        let c = compile_page(&bus.ram[0x4000..0x8000], &opts).unwrap();
        let compile_us = t0.elapsed().as_secs_f64() * 1e6;

        let mut init_x = [0u64; 31];
        init_x[1] = 8_000_000;
        // 4M odd iterations (+3, 6 insns) + 4M even iterations (+5, 5 insns) = 44M insns, x0 = 32M!
        benches.push(KernelBench {
            name: label,
            pages: vec![(base, c.wasm_bytes.clone(), vec![0])],
            entry_pc: base,
            halt_pc: base + 28,
            page_shift: 14,
            init_x,
            init_sp: RAM_BASE + 0x3_0000,
            init_v_lo: [0; 32],
            expected_x0: 4_000_000 * (3 + 5),
            expected_insns: 4_000_000 * (6 + 5),
            bytes_copied: 0,
            compile_us,
            wasm_bytes: c.wasm_bytes.len(),
            fallbacks: c.stats.num_fallbacks - 1,
            budget: 1_000_000,
        });
    }

    // 5. cross_page_bl_ret: 2M iterations calling Page 1 (BL/RET) + Page 2 (BLR/RETAA via 2-way PIC) = 16M insns!
    {
        let p0 = RAM_BASE + 0x4000;
        let p1 = RAM_BASE + 0x8000;
        let p2 = RAM_BASE + 0xC000;
        let p0_insns = [
            0x9400_1000, // bl +0x4000 (p1)
            0xD63F_00A0, // blr x5     (p2)
            0xF100_0442, // subs x2, x2, #1
            0x54FF_FFA1, // b.ne -12
            0xD400_0002, // hvc #0
        ];
        let p1_insns = [0x9100_0C00, 0xD65F_03C0]; // add x0, x0, #3; ret
        let p2_insns = [0x9100_1400, 0xD65F_0BFF]; // add x0, x0, #5; retaa
        let mut bus = BenchBus::new();
        bus.write_insns(p0, &p0_insns);
        bus.write_insns(p1, &p1_insns);
        bus.write_insns(p2, &p2_insns);

        let t0 = Instant::now();
        let c0 = compile_page(&bus.ram[0x4000..0x8000], &CompileOptions { base_va: p0, page_size: 16384, entry_offsets: vec![0], ..Default::default() }).unwrap();
        let c1 = compile_page(&bus.ram[0x8000..0xC000], &CompileOptions { base_va: p1, page_size: 16384, entry_offsets: vec![0], ..Default::default() }).unwrap();
        let c2 = compile_page(&bus.ram[0xC000..0x10000], &CompileOptions { base_va: p2, page_size: 16384, entry_offsets: vec![0], ..Default::default() }).unwrap();
        let compile_us = t0.elapsed().as_secs_f64() * 1e6;

        let mut init_x = [0u64; 31];
        init_x[2] = 2_000_000;
        init_x[5] = p2;
        benches.push(KernelBench {
            name: "cross_page_bl_ret (TCO+PIC, 16M)",
            pages: vec![
                (p0, c0.wasm_bytes.clone(), c0.block_entries.iter().map(|&(o, _)| o).collect()),
                (p1, c1.wasm_bytes.clone(), c1.block_entries.iter().map(|&(o, _)| o).collect()),
                (p2, c2.wasm_bytes.clone(), c2.block_entries.iter().map(|&(o, _)| o).collect()),
            ],
            entry_pc: p0,
            halt_pc: p0 + 16,
            page_shift: 14,
            init_x,
            init_sp: RAM_BASE + 0x3_0000,
            init_v_lo: [0; 32],
            expected_x0: 2_000_000 * 8,
            expected_insns: 2_000_000 * 8,
            bytes_copied: 0,
            compile_us,
            wasm_bytes: c0.wasm_bytes.len() + c1.wasm_bytes.len() + c2.wasm_bytes.len(),
            fallbacks: (c0.stats.num_fallbacks - 1) + c1.stats.num_fallbacks + c2.stats.num_fallbacks,
            budget: 1_000_000,
        });
    }

    // 6. fp_fma_dot: exact IEEE-754 f64 FMADD loop (5M iterations = 15M insns)
    {
        let base = RAM_BASE + 0x4000;
        let insns = [
            0x1F41_0042, // fmadd d2, d2, d1, d0 (d2 = d2 * 1.0 + 0.5)
            0xF100_0442, // subs x2, x2, #1
            0x54FF_FFC1, // b.ne -8
            0x9E66_0040, // fmov x0, d2
            0xD400_0002, // hvc #0
        ];
        let mut bus = BenchBus::new();
        bus.write_insns(base, &insns);
        let opts = CompileOptions { base_va: base, page_size: 16384, entry_offsets: vec![0], ..Default::default() };
        let t0 = Instant::now();
        let c = compile_page(&bus.ram[0x4000..0x8000], &opts).unwrap();
        let compile_us = t0.elapsed().as_secs_f64() * 1e6;

        let mut init_x = [0u64; 31];
        init_x[2] = 5_000_000;
        let mut init_v_lo = [0u64; 32];
        init_v_lo[0] = 0.5f64.to_bits();
        init_v_lo[1] = 1.0f64.to_bits();
        init_v_lo[2] = 0.0f64.to_bits();
        benches.push(KernelBench {
            name: "fp_fma_dot exact f64 (15M)",
            pages: vec![(base, c.wasm_bytes.clone(), vec![0])],
            entry_pc: base,
            halt_pc: base + 16,
            page_shift: 14,
            init_x,
            init_sp: RAM_BASE + 0x3_0000,
            init_v_lo,
            expected_x0: (5_000_000.0f64 * 0.5).to_bits(),
            expected_insns: 5_000_000 * 3 + 1,
            bytes_copied: 0,
            compile_us,
            wasm_bytes: c.wasm_bytes.len(),
            fallbacks: c.stats.num_fallbacks - 1,
            budget: 1_000_000,
        });
    }

    println!(
        "{:<34} | {:>7} | {:>7} | {:>10} | {:>10} | {:>8}",
        "Benchmark", "Compile", "Wasm B", "V8 MIPS", "JSC MIPS", "Extra"
    );
    println!("{}", "-".repeat(94));

    for b in &benches {
        let js_v8 = build_js_runner(b, false);
        let (x0_v8, insns_v8, ms_v8) = run_engine("node", &js_v8, false);
        assert_eq!(x0_v8, b.expected_x0, "[{} V8] wrong checksum!", b.name);
        assert_eq!(insns_v8, b.expected_insns, "[{} V8] wrong insn count!", b.name);
        let mips_v8 = (insns_v8 as f64) / (ms_v8 * 1e3);

        let (mips_jsc_str, jsc_gbs) = if has_jsc {
            let js_jsc = build_js_runner(b, true);
            let (x0_j, insns_j, ms_j) = run_engine(jsc_path, &js_jsc, true);
            assert_eq!(x0_j, b.expected_x0, "[{} JSC] wrong checksum!", b.name);
            assert_eq!(insns_j, b.expected_insns, "[{} JSC] wrong insn count!", b.name);
            let mips_j = (insns_j as f64) / (ms_j * 1e3);
            let gbs = if b.bytes_copied > 0 {
                format!("{:.1}GB/s", (b.bytes_copied as f64) / (ms_j * 1e6))
            } else {
                String::new()
            };
            (format!("{:>8.1}", mips_j), gbs)
        } else {
            ("N/A".into(), String::new())
        };

        let extra = if b.bytes_copied > 0 {
            let v8_gbs = (b.bytes_copied as f64) / (ms_v8 * 1e6);
            if !jsc_gbs.is_empty() {
                format!("{:.1}/{}", v8_gbs, jsc_gbs)
            } else {
                format!("{:.1}GB/s", v8_gbs)
            }
        } else {
            format!("fb={}", b.fallbacks)
        };

        println!(
            "{:<34} | {:>5.1}us | {:>7} | {:>10.1} | {:>10} | {}",
            b.name, b.compile_us, b.wasm_bytes, mips_v8, mips_jsc_str, extra
        );
    }

    // Silence unused Cpu import warning while sanity-checking Cpu::new
    let _ = Cpu::new();
}
