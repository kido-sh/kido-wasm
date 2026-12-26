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

fn find_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

fn extract_section_payloads(wasm: &[u8]) -> Result<Vec<(u8, Vec<u8>)>, String> {
    if wasm.len() < 8 || &wasm[0..8] != b"\0asm\x01\x00\x00\x00" {
        return Err("invalid wasm header".into());
    }
    let mut pos = 8usize;
    let mut out = Vec::new();
    while pos < wasm.len() {
        let id = wasm[pos];
        pos += 1;
        let len = read_u32_leb(wasm, &mut pos)? as usize;
        if pos + len > wasm.len() {
            return Err("section overflows binary".into());
        }
        out.push((id, wasm[pos..pos + len].to_vec()));
        pos += len;
    }
    Ok(out)
}

#[test]
fn branch_hint_custom_section_encoding_and_v8_validation() {
    // Include Fast-TLB load/store, a loop back-edge, and SMP STLR (wfe waiter wakeup guard).
    let insns: [u32; 7] = [
        0xF940_0022, // ldr x2, [x1]
        0x9100_0442, // add x2, x2, #1
        0xC89F_FC22, // stlr x2, [x1]
        0xF100_0400, // subs x0, x0, #1
        0x54FF_FF81, // b.ne -16 (loop)
        0xD503_201F, // nop
        0xD400_0002, // hvc #0
    ];
    let page = pack_insns(&insns);

    let opts = CompileOptions {
        base_va: 0x0000_0001_0000_0000,
        page_size: 4096,
        entry_offsets: vec![0],
        side_exit_slow_mem: true,
        enable_branch_hints: true,
        smp: true,
        shared_memory_max_pages: Some(256),
        ..Default::default()
    };
    let compiled = compile_page(&page, &opts).expect("compile_page with branch hints failed");
    validate_wasm_structure(&compiled.wasm_bytes).expect("structural validation failed");

    let sections = extract_section_payloads(&compiled.wasm_bytes).expect("section parse failed");
    let code_sec_pos = sections
        .iter()
        .position(|(id, _)| *id == 10)
        .expect("missing Code section");
    let mut hint_sec_pos = None;
    let mut hint_payload = None;
    for (idx, (id, payload)) in sections.iter().enumerate() {
        if *id == 0 {
            let mut p = 0usize;
            let nlen = read_u32_leb(payload, &mut p).unwrap() as usize;
            let name = std::str::from_utf8(&payload[p..p + nlen]).unwrap();
            if name == "metadata.code.branch_hint" {
                hint_sec_pos = Some(idx);
                hint_payload = Some(&payload[p + nlen..]);
            }
        }
    }
    let hint_pos = hint_sec_pos.expect("missing metadata.code.branch_hint custom section");
    assert!(
        hint_pos < code_sec_pos,
        "metadata.code.branch_hint custom section ({}) must precede Code section ({})",
        hint_pos,
        code_sec_pos
    );

    // Extract exported `run` function index and its body bytes from Code section.
    let mut imported_funcs = 0u32;
    let mut run_func_idx = None;
    let mut run_body = Vec::new();
    for (id, payload) in &sections {
        let mut p = 0usize;
        match *id {
            2 => {
                let count = read_u32_leb(payload, &mut p).unwrap();
                for _ in 0..count {
                    let mlen = read_u32_leb(payload, &mut p).unwrap() as usize;
                    p += mlen;
                    let nlen = read_u32_leb(payload, &mut p).unwrap() as usize;
                    p += nlen;
                    let kind = payload[p];
                    p += 1;
                    match kind {
                        0x00 => {
                            let _ = read_u32_leb(payload, &mut p).unwrap();
                            imported_funcs += 1;
                        }
                        0x01 => {
                            p += 1; // elem type
                            let flags = payload[p];
                            p += 1;
                            let _ = read_u32_leb(payload, &mut p).unwrap();
                            if (flags & 1) != 0 {
                                let _ = read_u32_leb(payload, &mut p).unwrap();
                            }
                        }
                        0x02 => {
                            let flags = payload[p];
                            p += 1;
                            let _ = read_u32_leb(payload, &mut p).unwrap();
                            if (flags & 1) != 0 {
                                let _ = read_u32_leb(payload, &mut p).unwrap();
                            }
                        }
                        other => panic!("unexpected import kind {}", other),
                    }
                }
            }
            7 => {
                let count = read_u32_leb(payload, &mut p).unwrap();
                for _ in 0..count {
                    let nlen = read_u32_leb(payload, &mut p).unwrap() as usize;
                    let name = std::str::from_utf8(&payload[p..p + nlen]).unwrap();
                    p += nlen;
                    let kind = payload[p];
                    p += 1;
                    let idx = read_u32_leb(payload, &mut p).unwrap();
                    if kind == 0 && name == "run" {
                        run_func_idx = Some(idx);
                    }
                }
            }
            10 => {
                let count = read_u32_leb(payload, &mut p).unwrap();
                let local_run_idx = run_func_idx.unwrap() - imported_funcs;
                for i in 0..count {
                    let blen = read_u32_leb(payload, &mut p).unwrap() as usize;
                    if i == local_run_idx {
                        run_body = payload[p..p + blen].to_vec();
                    }
                    p += blen;
                }
            }
            _ => {}
        }
    }
    let expected_run_idx = run_func_idx.expect("missing run export");
    assert!(!run_body.is_empty());

    // Parse every hint entry and verify strictly ascending offsets pointing to `if` (0x04) or `br_if` (0x0D).
    let hp = hint_payload.unwrap();
    let mut p = 0usize;
    let fn_count = read_u32_leb(hp, &mut p).unwrap();
    assert_eq!(fn_count, 1);
    let hinted_fn = read_u32_leb(hp, &mut p).unwrap();
    assert_eq!(hinted_fn, expected_run_idx);
    let num_hints = read_u32_leb(hp, &mut p).unwrap();
    assert!(num_hints >= 6, "expected multiple branch hints, got {}", num_hints);
    let mut prev_off = None;
    let mut saw_unlikely = false;
    let mut saw_likely = false;
    for _ in 0..num_hints {
        let off = read_u32_leb(hp, &mut p).unwrap();
        let size = read_u32_leb(hp, &mut p).unwrap();
        assert_eq!(size, 1, "branch hint payload length must be 1");
        let hint = hp[p];
        p += 1;
        assert!(hint == 0 || hint == 1, "invalid hint byte {}", hint);
        if let Some(prev) = prev_off {
            assert!(off > prev, "branch hint offsets must be strictly ascending");
        }
        prev_off = Some(off);
        let op = run_body[off as usize];
        assert!(
            op == 0x04 || op == 0x0D,
            "branch hint offset {} points to opcode 0x{:02x}, expected 0x04 (if) or 0x0D (br_if)",
            off,
            op
        );
        if hint == 0 {
            saw_unlikely = true;
        } else {
            saw_likely = true;
        }
    }
    assert_eq!(p, hp.len(), "trailing bytes in metadata.code.branch_hint payload");
    assert!(saw_unlikely && saw_likely, "expected both unlikely (0x00) and likely (0x01) hints");

    // Verify Node/V8 accepts the emitted module via WebAssembly.validate().
    let bytes_js: Vec<String> = compiled.wasm_bytes.iter().map(|b| b.to_string()).collect();
    let script = format!(
        "const b = new Uint8Array([{}]); if (!WebAssembly.validate(b)) process.exit(1);",
        bytes_js.join(",")
    );
    let out = std::process::Command::new("node")
        .args(["-e", &script])
        .output()
        .expect("node must be available");
    assert!(
        out.status.success(),
        "V8 rejected branch_hint module: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    // Disabling enable_branch_hints must omit the custom section completely.
    let mut no_hint_opts = opts;
    no_hint_opts.enable_branch_hints = false;
    let compiled_no_hints = compile_page(&page, &no_hint_opts).unwrap();
    let no_hint_sections = extract_section_payloads(&compiled_no_hints.wasm_bytes).unwrap();
    assert!(
        !no_hint_sections.iter().any(|(id, _)| *id == 0),
        "branch_hint custom section must be omitted when enable_branch_hints is false"
    );
}

#[test]
fn relaxed_simd_fma_and_standard_tbl_swizzle_opcodes() {
    // Exercise vector 3-same FMLA/FMLS (.4s, .2s, .2d), indexed FMLA/FMLS, scalar FMADD/FNMADD,
    // and 1-register TBL (.16b, .8b).
    let insns: [u32; 11] = [
        0x4E22_CC20, // fmla v0.4s, v1.4s, v2.4s
        0x4EA2_CC23, // fmls v3.4s, v1.4s, v2.4s
        0x0E22_CC24, // fmla v4.2s, v1.2s, v2.2s
        0x4E62_CC25, // fmla v5.2d, v1.2d, v2.2d
        0x4EE2_CC26, // fmls v6.2d, v1.2d, v2.2d
        0x4FA2_1827, // fmla v7.4s, v1.4s, v2.s[3]
        0x4FC2_5028, // fmls v8.2d, v1.2d, v2.d[0]
        0x1F02_0C29, // fmadd s9, s1, s2, s3
        0x1F62_0C2A, // fnmadd d10, d1, d2, d3
        0x4E02_002B, // tbl v11.16b, {v1.16b}, v2.16b
        0x0E02_002C, // tbl v12.8b, {v1.16b}, v2.8b
    ];
    let page = pack_insns(&insns);

    let relaxed_opts = CompileOptions {
        base_va: 0x0000_0001_0000_0000,
        page_size: 4096,
        entry_offsets: vec![0],
        enable_simd: true,
        enable_relaxed_simd: true,
        ..Default::default()
    };
    let compiled_relaxed = compile_page(&page, &relaxed_opts).expect("relaxed SIMD compile failed");
    validate_wasm_structure(&compiled_relaxed.wasm_bytes).expect("structural validation failed");
    assert_eq!(compiled_relaxed.stats.num_fallbacks, 0);

    // Verify exact Relaxed SIMD FMA opcodes (`0xFD` + ULEB128 `0x105..0x108`) and standard swizzle (`0xFD 0x0E`).
    assert!(find_subslice(&compiled_relaxed.wasm_bytes, &[0xFD, 0x85, 0x02]), "missing f32x4.relaxed_madd");
    assert!(find_subslice(&compiled_relaxed.wasm_bytes, &[0xFD, 0x86, 0x02]), "missing f32x4.relaxed_nmadd");
    assert!(find_subslice(&compiled_relaxed.wasm_bytes, &[0xFD, 0x87, 0x02]), "missing f64x2.relaxed_madd");
    assert!(find_subslice(&compiled_relaxed.wasm_bytes, &[0xFD, 0x88, 0x02]), "missing f64x2.relaxed_nmadd");
    assert!(find_subslice(&compiled_relaxed.wasm_bytes, &[0xFD, 0x0E]), "missing standard i8x16.swizzle for 1-reg TBL");
    assert!(
        !find_subslice(&compiled_relaxed.wasm_bytes, &[0xFD, 0x80, 0x02]),
        "1-reg TBL must never emit i8x16.relaxed_swizzle (0xFD 0x100)"
    );

    // Software FMA helpers must NOT be emitted when Relaxed SIMD is active (only 1 defined function: `run`).
    let relaxed_secs = extract_section_payloads(&compiled_relaxed.wasm_bytes).unwrap();
    let func_sec = relaxed_secs.iter().find(|(id, _)| *id == 3).unwrap();
    let mut sp = 0usize;
    assert_eq!(read_u32_leb(&func_sec.1, &mut sp).unwrap(), 1);

    // Baseline mode (enable_relaxed_simd = false) must omit 0x105..0x108 and include the 2 software FMA helpers.
    let baseline_opts = CompileOptions {
        enable_relaxed_simd: false,
        ..relaxed_opts
    };
    let compiled_base = compile_page(&page, &baseline_opts).expect("baseline FMA compile failed");
    assert!(!find_subslice(&compiled_base.wasm_bytes, &[0xFD, 0x85, 0x02]));
    assert!(!find_subslice(&compiled_base.wasm_bytes, &[0xFD, 0x87, 0x02]));
    assert!(find_subslice(&compiled_base.wasm_bytes, &[0xFD, 0x0E]));
    let base_secs = extract_section_payloads(&compiled_base.wasm_bytes).unwrap();
    let base_func_sec = base_secs.iter().find(|(id, _)| *id == 3).unwrap();
    let mut bsp = 0usize;
    assert_eq!(read_u32_leb(&base_func_sec.1, &mut bsp).unwrap(), 3);
    assert!(
        compiled_relaxed.wasm_bytes.len() < compiled_base.wasm_bytes.len(),
        "Relaxed SIMD FMA binary ({}) must be smaller than software FMA fallback ({})",
        compiled_relaxed.wasm_bytes.len(),
        compiled_base.wasm_bytes.len()
    );

    // Verify Node/V8 accepts the Relaxed SIMD binary.
    let bytes_js: Vec<String> = compiled_relaxed.wasm_bytes.iter().map(|b| b.to_string()).collect();
    let script = format!(
        "const b = new Uint8Array([{}]); if (!WebAssembly.validate(b)) process.exit(1);",
        bytes_js.join(",")
    );
    let out = std::process::Command::new("node")
        .args(["-e", &script])
        .output()
        .expect("node must be available");
    assert!(
        out.status.success(),
        "V8 rejected Relaxed SIMD FMA module: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn wide_arithmetic_mulh_opcodes_and_jsc_edge_cases() {
    let insns: [u32; 3] = [
        0x9B42_7C23, // smulh x3, x1, x2
        0x9BC2_7C24, // umulh x4, x1, x2
        0xD400_0002, // hvc #0
    ];
    let page = pack_insns(&insns);

    let wide_opts = CompileOptions {
        base_va: 0x0000_0001_0000_0000,
        page_size: 4096,
        entry_offsets: vec![0],
        enable_wide_arithmetic: true,
        ..Default::default()
    };
    let compiled_wide = compile_page(&page, &wide_opts).expect("wide-arithmetic compile failed");
    validate_wasm_structure(&compiled_wide.wasm_bytes).expect("structural validation failed");

    let fallback_opts = CompileOptions {
        enable_wide_arithmetic: false,
        ..wide_opts
    };
    let compiled_fallback = compile_page(&page, &fallback_opts).expect("fallback mulh compile failed");
    validate_wasm_structure(&compiled_fallback.wasm_bytes).expect("structural validation failed");

    assert!(find_subslice(&compiled_wide.wasm_bytes, &[0xFC, 0x15]), "missing i64.mul_wide_s");
    assert!(find_subslice(&compiled_wide.wasm_bytes, &[0xFC, 0x16]), "missing i64.mul_wide_u");
    assert!(!find_subslice(&compiled_fallback.wasm_bytes, &[0xFC, 0x15]));
    assert!(!find_subslice(&compiled_fallback.wasm_bytes, &[0xFC, 0x16]));
    assert!(
        compiled_wide.wasm_bytes.len() < compiled_fallback.wasm_bytes.len(),
        "wide-arithmetic module ({}) should be smaller than 55-insn fallback ({})",
        compiled_wide.wasm_bytes.len(),
        compiled_fallback.wasm_bytes.len()
    );

    // If macOS WebKit JSC is installed on the host, execute exact SMULH/UMULH edge cases under
    // `--useWasmWideArithmetic=true` and verify bit-exact parity against Rust i128/u128 math.
    let jsc_path = "/System/Library/Frameworks/JavaScriptCore.framework/Versions/A/Helpers/jsc";
    if std::path::Path::new(jsc_path).exists() {
        let cases: &[(u64, u64)] = &[
            (0, 0),
            (1, 1),
            (u64::MAX, u64::MAX),
            (u64::MAX, 2),
            (i64::MIN as u64, i64::MIN as u64),
            (i64::MIN as u64, (-1i64) as u64),
            (i64::MIN as u64, i64::MAX as u64),
            (i64::MAX as u64, i64::MAX as u64),
            (0x0000_0001_0000_0000, 0x0000_0001_0000_0000),
            (0xFFFF_FFFF_0000_0001, 0x8000_0000_FFFF_FFFF),
            (0x1234_5678_9ABC_DEF0, 0xFEDC_BA98_7654_3210),
        ];
        let mut js_cases = Vec::new();
        for &(a, b) in cases {
            let want_s = (((a as i64) as i128).wrapping_mul((b as i64) as i128) >> 64) as u64;
            let want_u = (((a as u128).wrapping_mul(b as u128)) >> 64) as u64;
            js_cases.push(format!("[{}n, {}n, {}n, {}n]", a, b, want_s, want_u));
        }
        let bytes_js: Vec<String> = compiled_wide.wasm_bytes.iter().map(|b| b.to_string()).collect();
        let script = format!(
            r#"
            const bytes = new Uint8Array([{}]);
            const memory = new WebAssembly.Memory({{ initial: 4 }});
            const table = new WebAssembly.Table({{ initial: 4, element: "anyfunc" }});
            const dv = new DataView(memory.buffer);
            const cpuPtr = 0x1000;
            const mod = new WebAssembly.Module(bytes);
            const inst = new WebAssembly.Instance(mod, {{
              env: {{
                memory,
                jit_table: table,
                jit_slow_load: () => 0n,
                jit_slow_store: () => 0,
                jit_slow_load_v128: () => 0,
                jit_slow_store_v128: () => 0,
                jit_interp_one: () => 1,
                jit_dc_zva: () => 0,
                jit_tlb_refill: () => 0,
              }}
            }});
            const cases = [{}];
            for (const [a, b, wantS, wantU] of cases) {{
              dv.setBigUint64(cpuPtr + 8 * 1, a, true);
              dv.setBigUint64(cpuPtr + 8 * 2, b, true);
              dv.setBigUint64(cpuPtr + 272, 0x0000000100000000n, true);
              dv.setInt32(cpuPtr + 808, 100, true);
              inst.exports.run(cpuPtr, 0);
              const gotS = dv.getBigUint64(cpuPtr + 8 * 3, true);
              const gotU = dv.getBigUint64(cpuPtr + 8 * 4, true);
              if (gotS !== wantS || gotU !== wantU) {{
                throw new Error(`mulh mismatch for (${{a}}, ${{b}}): gotS=${{gotS}} wantS=${{wantS}} gotU=${{gotU}} wantU=${{wantU}}`);
              }}
            }}
            "#,
            bytes_js.join(","),
            js_cases.join(",")
        );
        let out = std::process::Command::new(jsc_path)
            .args(["--useWasmWideArithmetic=true", "-e", &script])
            .output()
            .expect("failed to execute jsc");
        assert!(
            out.status.success(),
            "JSC wide-arithmetic SMULH/UMULH parity failed: stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

fn count_last_func_declared_locals(wasm: &[u8]) -> usize {
    let mut pos = 8usize;
    while pos < wasm.len() {
        let id = wasm[pos];
        pos += 1;
        let len = read_u32_leb(wasm, &mut pos).unwrap() as usize;
        let end = pos + len;
        if id == 10 {
            let count = read_u32_leb(wasm, &mut pos).unwrap();
            let mut last = 0usize;
            for _ in 0..count {
                let body_len = read_u32_leb(wasm, &mut pos).unwrap() as usize;
                let body_end = pos + body_len;
                let decl_groups = read_u32_leb(wasm, &mut pos).unwrap();
                let mut total = 0usize;
                for _ in 0..decl_groups {
                    total += read_u32_leb(wasm, &mut pos).unwrap() as usize;
                    pos += 1;
                }
                last = total;
                pos = body_end;
            }
            return last;
        }
        pos = end;
    }
    0
}

#[test]
fn test_local_compaction_and_direction_aware_memory_prologue() {
    let opts = CompileOptions {
        base_va: 0x0000_0001_0000_0000,
        page_size: 16384,
        entry_offsets: vec![0],
        enable_simd: true,
        enable_base_cache: true,
        enable_structured_loops: true,
        side_exit_slow_mem: true,
        enable_branch_hints: true,
        ..Default::default()
    };

    // Pure ALU loop: no memory or FP locals should be declared.
    let alu_page = pack_insns(&[
        0x8B01_0000, // add x0, x0, x1
        0xF100_0442, // subs x2, x2, #1
        0x54FF_FFC1, // b.ne -8
        0xD65F_03C0, // ret
    ]);
    let alu = compile_page(&alu_page, &opts).expect("alu compile failed");
    validate_wasm_structure(&alu.wasm_bytes).expect("alu wasm validation failed");
    assert_eq!(alu.stats.num_locals, count_last_func_declared_locals(&alu.wasm_bytes));

    // Read-only memory loop: omits write masks, l_excl_valid, and unused base-cache pairs.
    let ro_page = pack_insns(&[
        0xF840_8465, // ldr x5, [x3], #8
        0x8B05_0000, // add x0, x0, x5
        0xF100_0442, // subs x2, x2, #1
        0x54FF_FFA1, // b.ne -12
        0xD65F_03C0, // ret
    ]);
    let ro = compile_page(&ro_page, &opts).expect("ro compile failed");
    validate_wasm_structure(&ro.wasm_bytes).expect("ro wasm validation failed");
    assert_eq!(ro.stats.num_locals, count_last_func_declared_locals(&ro.wasm_bytes));

    // Read+write memory loop using SP + general base.
    let rw_page = pack_insns(&[
        0xF840_8465, // ldr x5, [x3], #8
        0xF900_03E5, // str x5, [sp]
        0xF100_0442, // subs x2, x2, #1
        0x54FF_FFA1, // b.ne -12
        0xD65F_03C0, // ret
    ]);
    let rw = compile_page(&rw_page, &opts).expect("rw compile failed");
    validate_wasm_structure(&rw.wasm_bytes).expect("rw wasm validation failed");
    assert_eq!(rw.stats.num_locals, count_last_func_declared_locals(&rw.wasm_bytes));

    assert!(
        alu.stats.num_locals < ro.stats.num_locals && ro.stats.num_locals < rw.stats.num_locals,
        "expected alu ({}) < ro ({}) < rw ({}) declared locals",
        alu.stats.num_locals,
        ro.stats.num_locals,
        rw.stats.num_locals
    );
    assert!(
        ro.stats.num_locals <= 35,
        "read-only memory loop should compact unused write/FP locals (got {})",
        ro.stats.num_locals
    );
}
