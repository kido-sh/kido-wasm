//! Pure-Rust unit tests and structural WebAssembly binary validation for `kido-kirito`.

use kido_kirito::abi::*;
use kido_kirito::{compile_page, ChainMode, CompileError, CompileOptions};

fn read_u32_leb(bytes: &[u8], pos: &mut usize) -> Result<u32, String> {
    let mut res = 0u32;
    let mut shift = 0u32;
    loop {
        if *pos >= bytes.len() {
            return Err("unexpected EOF in u32 LEB128".into());
        }
        let b = bytes[*pos];
        *pos += 1;
        res |= ((b & 0x7F) as u32) << shift;
        if (b & 0x80) == 0 {
            return Ok(res);
        }
        shift += 7;
        if shift >= 35 {
            return Err("LEB128 overflow".into());
        }
    }
}

/// Structural WebAssembly binary parser verifying header, ordered sections, counts, and bounds.
fn validate_wasm_structure(wasm: &[u8]) -> Result<Vec<(u8, usize)>, String> {
    if wasm.len() < 8 || &wasm[0..8] != b"\0asm\x01\x00\x00\x00" {
        return Err("invalid wasm magic/version".into());
    }
    let mut pos = 8usize;
    let mut sections = Vec::new();
    let mut last_id = 0u8;
    let mut num_funcs = 0u32;
    let mut num_bodies = 0u32;
    let mut has_run_export = false;

    while pos < wasm.len() {
        let id = wasm[pos];
        pos += 1;
        if id != 0 && id <= last_id {
            return Err(format!("section id {} out of order after {}", id, last_id));
        }
        if id != 0 {
            last_id = id;
        }
        let len = read_u32_leb(wasm, &mut pos)? as usize;
        if pos + len > wasm.len() {
            return Err(format!("section {} overflows binary ({} + {} > {})", id, pos, len, wasm.len()));
        }
        let payload = &wasm[pos..pos + len];
        let mut sp = 0usize;
        match id {
            3 => {
                num_funcs = read_u32_leb(payload, &mut sp)?;
            }
            7 => {
                let count = read_u32_leb(payload, &mut sp)?;
                for _ in 0..count {
                    let nlen = read_u32_leb(payload, &mut sp)? as usize;
                    let name = std::str::from_utf8(&payload[sp..sp + nlen]).map_err(|e| e.to_string())?;
                    sp += nlen;
                    let kind = payload[sp];
                    sp += 1;
                    let _idx = read_u32_leb(payload, &mut sp)?;
                    if name == "run" && kind == 0 {
                        has_run_export = true;
                    }
                }
            }
            10 => {
                num_bodies = read_u32_leb(payload, &mut sp)?;
                for _ in 0..num_bodies {
                    let blen = read_u32_leb(payload, &mut sp)? as usize;
                    if sp + blen > payload.len() {
                        return Err("code body overflows code section".into());
                    }
                    if payload[sp + blen - 1] != 0x0B {
                        return Err("function body missing trailing 0x0B end opcode".into());
                    }
                    sp += blen;
                }
                if sp != payload.len() {
                    return Err("trailing bytes in code section".into());
                }
            }
            _ => {}
        }
        sections.push((id, len));
        pos += len;
    }

    if num_funcs != num_bodies {
        return Err(format!("func count {} != body count {}", num_funcs, num_bodies));
    }
    if !has_run_export {
        return Err("missing exported `run` function".into());
    }
    Ok(sections)
}

fn pack_insns(insns: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(insns.len() * 4);
    for &w in insns {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

#[test]
fn test_abi_layout_constants() {
    assert_eq!(core::mem::size_of::<JitCpuState>(), 928);
    assert_eq!(core::mem::align_of::<JitCpuState>(), 16);
    assert_eq!(core::mem::size_of::<FastTlbEntry>(), 16);
    assert_eq!(core::mem::size_of::<JitChainEntry>(), 16);
    assert_eq!(off_x(0), 0);
    assert_eq!(off_x(30), 240);
    assert_eq!(OFF_SP_EL0, 248);
    assert_eq!(OFF_SP_EL1, 256);
    assert_eq!(OFF_SP_ACTIVE, 264);
    assert_eq!(OFF_PC, 272);
    assert_eq!(OFF_PSTATE, 280);
    assert_eq!(off_v(0), 288);
    assert_eq!(off_v(31), 784);
    assert_eq!(OFF_INSN_COUNT, 800);
    assert_eq!(OFF_INSN_BUDGET, 808);
    assert_eq!(OFF_TLB_GEN_SHIFTED, 812);
    assert_eq!(OFF_TLB_PTR, 816);
    assert_eq!(OFF_TLB_MASK, 820);
    assert_eq!(OFF_TLB_PAGE_SHIFT, 824);
    assert_eq!(OFF_RAM_BASE_PTR, 828);
    assert_eq!(OFF_EL_PERM_READ, 832);
    assert_eq!(OFF_EL_PERM_WRITE, 836);
    assert_eq!(OFF_EXIT_REASON, 840);
    assert_eq!(OFF_EXIT_ARG, 848);
    assert_eq!(OFF_JIT_CHAIN_PTR, 856);
    assert_eq!(OFF_JIT_EPOCH, 860);
    assert_eq!(OFF_FPCR, 864);
    assert_eq!(OFF_FPSR, 868);
    assert_eq!(OFF_EXCL_VALID, 872);
}

#[test]
fn test_compile_errors() {
    let mut opts = CompileOptions {
        page_size: 1024,
        ..Default::default()
    };
    assert_eq!(compile_page(&[0; 1024], &opts).unwrap_err(), CompileError::InvalidPageSize(1024));

    opts.page_size = 4096;
    assert_eq!(compile_page(&[0; 2], &opts).unwrap_err(), CompileError::EmptyCode);
}

#[test]
fn test_self_loop_and_fusion_stats() {
    // loop:
    //   add x0, x0, x1
    //   subs x2, x2, #1
    //   b.ne loop
    //   ret
    let code = pack_insns(&[
        0x8B01_0000, // add x0, x0, x1
        0xF100_0442, // subs x2, x2, #1
        0x54FF_FFC1, // b.ne -8
        0xD65F_03C0, // ret
    ]);
    let opts = CompileOptions {
        base_va: 0x4000_0000,
        page_size: 4096,
        entry_offsets: vec![0],
        ..Default::default()
    };
    let page = compile_page(&code, &opts).unwrap();
    validate_wasm_structure(&page.wasm_bytes).unwrap();
    assert_eq!(page.stats.num_blocks, 2);
    assert_eq!(page.stats.num_self_loops, 1);
    assert_eq!(page.stats.num_fallbacks, 0);
    assert!(page.stats.num_fused_conds >= 1);
    assert_eq!(page.stats.num_pic_sites, 1);
}

#[test]
fn test_diamond_natural_loop_detection() {
    // 0: cmp x2, #0
    // 4: b.eq +12 (16: else)
    // 8: add x0, x0, #3
    // 12: b +8 (20: latch)
    // 16: sub x0, x0, #1
    // 20: subs x1, x1, #1
    // 24: b.ne -24 (0: header)
    // 28: ret
    let code = pack_insns(&[
        0xF100_005F, // cmp x2, #0
        0x5400_0060, // b.eq +12
        0x9100_0C00, // add x0, x0, #3
        0x1400_0002, // b +8
        0xD100_0400, // sub x0, x0, #1
        0xF100_0421, // subs x1, x1, #1
        0x54FF_FF41, // b.ne -24
        0xD65F_03C0, // ret
    ]);
    let opts = CompileOptions {
        base_va: 0x4001_0000,
        page_size: 16384,
        entry_offsets: vec![0],
        ..Default::default()
    };
    let page = compile_page(&code, &opts).unwrap();
    validate_wasm_structure(&page.wasm_bytes).unwrap();
    assert_eq!(page.stats.num_natural_loops, 1);
    assert_eq!(page.stats.num_fallbacks, 0);
    assert!(page.stats.num_fused_conds >= 2);
}

#[test]
fn test_simd_disabled_and_chain_modes_validate() {
    // SIMD + FP + branch + memory page compiled with enable_simd=false and all ChainModes
    let code = pack_insns(&[
        0x3CC2_0420, // ldr q0, [x1], #32
        0x3C82_0400, // str q0, [x0], #32
        0x4EA1_1C00, // orr v0.16b, v0.16b, v1.16b
        0x1E61_2800, // fadd d0, d0, d1
        0x1F42_0C20, // fmadd d0, d1, d2, d3
        0xD65F_03C0, // ret
    ]);
    for &enable_simd in &[true, false] {
        for &chain_mode in &[ChainMode::ExactPc, ChainMode::PageBase, ChainMode::Disabled] {
            let opts = CompileOptions {
                base_va: 0x1_0000,
                page_size: 4096,
                entry_offsets: vec![0],
                enable_simd,
                chain_mode,
                ..Default::default()
            };
            let page = compile_page(&code, &opts).unwrap();
            validate_wasm_structure(&page.wasm_bytes).unwrap();
        }
    }
}

#[test]
fn test_smp_shared_memory_atomics_and_output_cap() {
    // LDAR, STLR, DMB ISH, DSB ISH, SEV, CAS, LDADD, RET
    let code = pack_insns(&[
        0xC8DF_FC20, // ldar x0, [x1]
        0xC89F_FC20, // stlr x0, [x1]
        0xD503_3BBF, // dmb ish
        0xD503_3B9F, // dsb ish (must delegate to jit_interp_one in SMP!)
        0xD503_209F, // sev (must delegate to jit_interp_one in SMP!)
        0xC8A2_7C23, // cas x2, x3, [x1] (must delegate to jit_interp_one in SMP!)
        0xF822_0023, // ldadd x2, x3, [x1] (must delegate to jit_interp_one in SMP!)
        0xD65F_03C0, // ret
    ]);

    let opts = CompileOptions {
        base_va: 0xFFFF_FFF0_0001_0000,
        page_size: 4096,
        entry_offsets: vec![0],
        smp: true,
        shared_memory_max_pages: Some(16384),
        max_wasm_bytes: 192 * 1024,
        ..Default::default()
    };
    let page = compile_page(&code, &opts).unwrap();
    validate_wasm_structure(&page.wasm_bytes).unwrap();
    // DSB + SEV + CAS + LDADD must have delegated to jit_interp_one (>= 4 fallbacks).
    assert!(
        page.stats.num_fallbacks >= 4,
        "expected >=4 SMP fallbacks, got {}",
        page.stats.num_fallbacks
    );
    // Verify emitted Wasm imports shared memory (0x02 0x03) and uses atomic.fence (0xFE 0x03 0x00).
    assert!(
        page.wasm_bytes.windows(3).any(|w| w == [0xFE, 0x03, 0x00]),
        "expected Wasm atomic.fence for DMB ISH in SMP mode"
    );

    // Verify real Node V8 WebAssembly.validate & instantiation with SharedArrayBuffer memory!
    let bytes_js: Vec<String> = page.wasm_bytes.iter().map(|b| b.to_string()).collect();
    let script = format!(
        r#"
        const bytes = new Uint8Array([{}]);
        if (!WebAssembly.validate(bytes)) throw new Error("V8 WebAssembly.validate failed on SMP Kirito module");
        const memory = new WebAssembly.Memory({{ initial: 16, maximum: 16384, shared: true }});
        const jit_table = new WebAssembly.Table({{ initial: 16, element: "anyfunc" }});
        const noop0 = () => 0;
        const noop64 = () => 0n;
        const mod = new WebAssembly.Module(bytes);
        const inst = new WebAssembly.Instance(mod, {{
            env: {{
                memory,
                jit_table,
                jit_slow_load: noop64,
                jit_slow_store: noop0,
                jit_slow_load_v128: noop0,
                jit_slow_store_v128: noop0,
                jit_interp_one: noop0,
                jit_dc_zva: noop0,
            }},
        }});
        if (typeof inst.exports.run !== "function") throw new Error("missing run export");
        "#,
        bytes_js.join(",")
    );
    let out = std::process::Command::new("node")
        .arg("-e")
        .arg(&script)
        .output()
        .expect("node available for SMP Wasm validation");
    assert!(
        out.status.success(),
        "V8 SMP Wasm validation failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    // Output size cap guardrail rejects oversized modules cleanly.
    let capped = CompileOptions {
        max_wasm_bytes: 32,
        ..opts
    };
    assert!(matches!(
        compile_page(&code, &capped),
        Err(CompileError::OutputTooLarge { .. })
    ));
}
