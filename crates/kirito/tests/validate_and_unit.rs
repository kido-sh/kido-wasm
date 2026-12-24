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
    // LDAR, STLR, DMB ISH, DSB ISH, SEV, CAS, LDADD, LDXR, RET
    let code = pack_insns(&[
        0xC8DF_FC20, // ldar x0, [x1]
        0xC89F_FC20, // stlr x0, [x1]
        0xD503_3BBF, // dmb ish
        0xD503_3B9F, // dsb ish (delegates to jit_interp_one in SMP)
        0xD503_209F, // sev (delegates to jit_interp_one in SMP)
        0xC8A2_7C23, // cas x2, x3, [x1] (inlined via i64.atomic.rmw.cmpxchg)
        0xF822_0023, // ldadd x2, x3, [x1] (inlined via i64.atomic.rmw.add)
        0xC85F_7C24, // ldxr x4, [x1] (delegates to jit_interp_one in SMP)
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
    // DSB + SEV + LDXR delegate to jit_interp_one, while CAS & LDADD are inlined as atomic RMW.
    assert!(
        page.stats.num_fallbacks >= 3,
        "expected >=3 SMP fallbacks (DSB/SEV/LDXR), got {}",
        page.stats.num_fallbacks
    );
    // Verify emitted Wasm uses atomic.fence (0xFE 0x03 0x00), i64.atomic.rmw.cmpxchg (0xFE 0x49),
    // and i64.atomic.rmw.add (0xFE 0x1F).
    assert!(
        page.wasm_bytes.windows(3).any(|w| w == [0xFE, 0x03, 0x00]),
        "expected Wasm atomic.fence for DMB ISH in SMP mode"
    );
    assert!(
        page.wasm_bytes.windows(2).any(|w| w == [0xFE, 0x49]),
        "expected Wasm i64.atomic.rmw.cmpxchg for CAS in SMP mode"
    );
    assert!(
        page.wasm_bytes.windows(2).any(|w| w == [0xFE, 0x1F]),
        "expected Wasm i64.atomic.rmw.add for LDADD in SMP mode"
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
                jit_tlb_refill: noop0,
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

#[test]
fn test_smp_inline_lse_cas_cntvct_and_fpcr_v8_execution() {
    // Exercise SMP inline Wasm atomic RMW ops (`CAS`, `SWP`, `LDADD`, `LDCLR`, `LDEOR`, `LDSET`),
    // `MRS CNTVCT_EL0` (`smp_cnt_ptr`), `MRS FPCR`, and `wfe_waiters` wakeup in real V8 SAB!
    let code = pack_insns(&[
        0xD53B_E04A, // mrs x10, cntvct_el0
        0xD53B_440B, // mrs x11, fpcr
        0x88A2_7C23, // cas w2, w3, [x1]       ; expect 0x10 -> swap to 0x20 (succeeds, wakes WFE)
        0x88A4_7C25, // cas w4, w5, [x1]       ; expect 0x99 != 0x20 -> returns old 0x20 in w4
        0xB826_0027, // ldadd w6, w7, [x1]     ; [x1] = 0x20 + 0x05 = 0x25, w7 = 0x20
        0xB828_3029, // ldset w8, w9, [x1]     ; [x1] = 0x25 | 0x80 = 0xA5, w9 = 0x25
        0xB82C_102D, // ldclr w12, w13, [x1]   ; [x1] = 0xA5 & !0x05 = 0xA0, w13 = 0xA5
        0xB82E_202F, // ldeor w14, w15, [x1]   ; [x1] = 0xA0 ^ 0x0F = 0xAF, w15 = 0xA0
        0xB830_8031, // swp w16, w17, [x1]     ; [x1] = 0x77, w17 = 0xAF
        0xD400_0002, // hvc #0 (stop)
    ]);

    let opts = CompileOptions {
        base_va: 0x0000_0001_0000_0000,
        page_size: 4096,
        entry_offsets: vec![0],
        smp: true,
        shared_memory_max_pages: Some(16),
        max_wasm_bytes: 192 * 1024,
        ..Default::default()
    };
    let page = compile_page(&code, &opts).unwrap();
    validate_wasm_structure(&page.wasm_bytes).unwrap();
    assert_eq!(
        page.stats.num_fallbacks, 1,
        "only HVC #0 should fall back; all SMP LSE/CAS/CNTVCT/FPCR ops must be inlined"
    );

    let bytes_js: Vec<String> = page.wasm_bytes.iter().map(|b| b.to_string()).collect();
    let script = format!(
        r#"
        const bytes = new Uint8Array([{}]);
        if (!WebAssembly.validate(bytes)) throw new Error("V8 validate failed");
        const memory = new WebAssembly.Memory({{ initial: 16, maximum: 16, shared: true }});
        const table = new WebAssembly.Table({{ initial: 4, element: "anyfunc" }});
        const dv = new DataView(memory.buffer);
        const cpuPtr = 0x1000;
        const tlbPtr = 0x2000;
        const dataPtr = 0x10000;
        const vaData = 0x0000000200000000n;
        const wfePtr = 0x1800;
        const sevPtr = 0x1804;
        const cntPtr = 0x1808;

        dv.setBigUint64(cpuPtr + 8 * 1, vaData + 0x10n, true);
        dv.setBigUint64(cpuPtr + 8 * 2, 0x10n, true);
        dv.setBigUint64(cpuPtr + 8 * 3, 0x20n, true);
        dv.setBigUint64(cpuPtr + 8 * 4, 0x99n, true);
        dv.setBigUint64(cpuPtr + 8 * 5, 0x33n, true);
        dv.setBigUint64(cpuPtr + 8 * 6, 0x05n, true);
        dv.setBigUint64(cpuPtr + 8 * 8, 0x80n, true);
        dv.setBigUint64(cpuPtr + 8 * 12, 0x05n, true);
        dv.setBigUint64(cpuPtr + 8 * 14, 0x0fn, true);
        dv.setBigUint64(cpuPtr + 8 * 16, 0x77n, true);
        dv.setInt32(cpuPtr + 808, 1000, true);
        dv.setUint32(cpuPtr + 812, 1 << 8, true);
        dv.setUint32(cpuPtr + 816, tlbPtr, true);
        dv.setUint32(cpuPtr + 820, 2047, true);
        dv.setUint32(cpuPtr + 824, 12, true);
        dv.setUint32(cpuPtr + 832, 1, true);
        dv.setUint32(cpuPtr + 836, 2, true);
        dv.setUint32(cpuPtr + 864, 0x03C00000, true);
        dv.setUint32(cpuPtr + 916, wfePtr, true);
        dv.setUint32(cpuPtr + 920, sevPtr, true);
        dv.setUint32(cpuPtr + 924, cntPtr, true);

        const vaPage = vaData >> 12n;
        const tlbIdx = Number(vaPage & 2047n);
        const eOff = tlbPtr + tlbIdx * 16;
        dv.setBigUint64(eOff, vaPage, true);
        dv.setUint32(eOff + 8, dataPtr, true);
        dv.setUint32(eOff + 12, (1 << 8) | 0x3f, true);

        dv.setUint32(dataPtr + 0x10, 0x10, true);
        dv.setUint32(wfePtr, 1, true);
        dv.setUint32(sevPtr, 10, true);
        dv.setBigUint64(cntPtr, 0x123456789ABCDEF0n, true);

        let interpCalls = 0;
        const mod = new WebAssembly.Module(bytes);
        const inst = new WebAssembly.Instance(mod, {{
          env: {{
            memory,
            jit_table: table,
            jit_slow_load: () => 0n,
            jit_slow_store: () => 0,
            jit_slow_load_v128: () => 0,
            jit_slow_store_v128: () => 0,
            jit_interp_one: () => {{ interpCalls++; return 1; }},
            jit_dc_zva: () => 0,
            jit_tlb_refill: () => 0,
          }}
        }});
        inst.exports.run(cpuPtr, 0);
        const eq = (name, got, want) => {{
          if (got !== want) throw new Error(`${{name}}: got ${{got.toString(16)}}, want ${{want.toString(16)}}`);
        }};
        eq("interpCalls", BigInt(interpCalls), 1n);
        eq("x10(cntvct)", dv.getBigUint64(cpuPtr + 8 * 10, true), 0x123456789ABCDEF0n);
        eq("x11(fpcr)", dv.getBigUint64(cpuPtr + 8 * 11, true), 0x03C00000n);
        eq("x2(cas1_old)", dv.getBigUint64(cpuPtr + 8 * 2, true), 0x10n);
        eq("x4(cas2_old)", dv.getBigUint64(cpuPtr + 8 * 4, true), 0x20n);
        eq("x7(ldadd_old)", dv.getBigUint64(cpuPtr + 8 * 7, true), 0x20n);
        eq("x9(ldset_old)", dv.getBigUint64(cpuPtr + 8 * 9, true), 0x25n);
        eq("x13(ldclr_old)", dv.getBigUint64(cpuPtr + 8 * 13, true), 0xA5n);
        eq("x15(ldeor_old)", dv.getBigUint64(cpuPtr + 8 * 15, true), 0xA0n);
        eq("x17(swp_old)", dv.getBigUint64(cpuPtr + 8 * 17, true), 0xAFn);
        eq("mem_final", BigInt(dv.getUint32(dataPtr + 0x10, true)), 0x77n);
        eq("sev_epoch", BigInt(dv.getUint32(sevPtr, true)), 16n);
        "#,
        bytes_js.join(",")
    );
    let out = std::process::Command::new("node")
        .args(["-e", &script])
        .output()
        .expect("node must be available");
    assert!(
        out.status.success(),
        "V8 SMP LSE/CAS/CNTVCT/FPCR execution failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}
