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
    assert_eq!(core::mem::size_of::<JitCpuState>(), 992);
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
    assert_eq!(OFF_JIT_KERNEL_EPOCH, 984);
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
        0xD503_3B9F, // dsb ish (inlined fence + pending_tlbi_ish trap in SMP)
        0xD503_209F, // sev (inlined fence + wfe_waiters notify in SMP)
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
    // LDXR delegates to jit_interp_one while DMB/DSB/SEV/CAS/LDADD are inlined with Wasm atomics.
    assert!(
        page.stats.num_fallbacks >= 1,
        "expected >=1 SMP fallback (LDXR), got {}",
        page.stats.num_fallbacks
    );
    // Verify emitted Wasm uses atomic.fence (0xFE 0x03 0x00), i64.atomic.rmw.cmpxchg (0xFE 0x49),
    // i64.atomic.rmw.add (0xFE 0x1F), and memory.atomic.notify (0xFE 0x00).
    let fence_count = page
        .wasm_bytes
        .windows(3)
        .filter(|w| *w == [0xFE, 0x03, 0x00])
        .count();
    assert!(
        fence_count >= 3,
        "expected >=3 Wasm atomic.fence ops (DMB/DSB/SEV) in SMP mode, got {}",
        fence_count
    );
    assert!(
        page.wasm_bytes.windows(2).any(|w| w == [0xFE, 0x49]),
        "expected Wasm i64.atomic.rmw.cmpxchg for CAS in SMP mode"
    );
    assert!(
        page.wasm_bytes.windows(2).any(|w| w == [0xFE, 0x1F]),
        "expected Wasm i64.atomic.rmw.add for LDADD in SMP mode"
    );
    assert!(
        page.wasm_bytes.windows(2).any(|w| w == [0xFE, 0x00]),
        "expected Wasm memory.atomic.notify for inline SEV in SMP mode"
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

#[test]
fn test_wasm64_smp_memory_atomics_chaining_and_above_4gib_v8_execution() {
    // Compile two ARM64 pages in `memory64: true` + `smp: true` + `shared_memory_max_pages: Some(131072)` (8 GiB SAB):
    // Page A:
    //   - LDP/STP scalar loads & stores (anchored memarg + Fast-TLB hit + base cache)
    //   - AdvSIMD Q load/store (`LDR Q0, [x1]`, `STR Q0, [x1, #16]`)
    //   - `DC ZVA x2` (64B `memory.fill` with i64 len)
    //   - `LDADDAL x3, x4, [x5]` (atomic RMW + WFE notify via 64-bit `wfe_waiters_ptr64`/`sev_epoch_ptr64`)
    //   - `CASAL x6, x7, [x5]` (64-bit atomic cmpxchg)
    //   - `MRS x8, CNTVCT_EL0` (64-bit atomic load via `smp_cnt_ptr64`)
    //   - `BL +0x1000` -> cross-page `return_call_indirect` over `table64` into Page B!
    // Page B:
    //   - `ADD x0, x0, #0x55`
    //   - `RET` (chains back via `table64` or exits cleanly)
    let page_a_insns = pack_insns(&[
        0xA940_2C29, // ldp x9, x11, [x1]
        0x8B0B_0120, // add x0, x9, x11
        0xA902_2C29, // stp x9, x11, [x1, #32]
        0x3DC0_0020, // ldr q0, [x1]
        0x3D80_0420, // str q0, [x1, #16]
        0xD50B_7422, // dc zva, x2
        0xF8E3_00A4, // ldaddal x3, x4, [x5]
        0xC8E6_FCA7, // casal x6, x7, [x5]
        0xD53B_E048, // mrs x8, cntvct_el0
        0x9400_0400, // bl +0x1000 (Page B @ +0x1000 from this insn -> off 0x24)
        0xD503_201F, // nop
        0xD65F_03C0, // ret
    ]);
    let page_b_insns = pack_insns(&[
        0x9101_5400, // add x0, x0, #0x55
        0xD65F_03C0, // ret
    ]);

    let opts_a = CompileOptions {
        base_va: 0x0000_0001_0000_0000,
        page_size: 4096,
        entry_offsets: vec![0, 40],
        enable_simd: true,
        enable_tail_call_chaining: true,
        chain_mode: ChainMode::ExactPc,
        enable_base_cache: true,
        enable_structured_loops: true,
        side_exit_slow_mem: false,
        enable_tlb_refill: true,
        enable_branch_hints: true,
        smp: true,
        shared_memory_max_pages: Some(131072), // 8 GiB max SAB
        memory64: true,
        ..Default::default()
    };
    let opts_b = CompileOptions {
        base_va: 0x0000_0001_0000_1000,
        entry_offsets: vec![0x24],
        ..opts_a.clone()
    };
    // Place Page B code at offset 0x24 so `BL +0x1000` from offset 0x24 lands on Page B offset 0x24.
    let mut page_b_buf = vec![0u8; 4096];
    page_b_buf[0x24..0x24 + page_b_insns.len()].copy_from_slice(&page_b_insns);

    let comp_a = compile_page(&page_a_insns, &opts_a).expect("wasm64 page A compile failed");
    let comp_b = compile_page(&page_b_buf, &opts_b).expect("wasm64 page B compile failed");
    validate_wasm_structure(&comp_a.wasm_bytes).expect("wasm64 page A validation failed");
    validate_wasm_structure(&comp_b.wasm_bytes).expect("wasm64 page B validation failed");

    // Verify real execution in Node.js V8 with ALL structures and guest RAM placed ABOVE 4 GiB!
    let node_ok = std::process::Command::new("node")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    if !node_ok {
        return;
    }

    let hex_a: String = comp_a.wasm_bytes.iter().map(|b| format!("{b:02x}")).collect();
    let hex_b: String = comp_b.wasm_bytes.iter().map(|b| format!("{b:02x}")).collect();
    let js = format!(
        r#"
const bytesA = Uint8Array.from("{hex_a}".match(/../g).map(h => parseInt(h, 16)));
const bytesB = Uint8Array.from("{hex_b}".match(/../g).map(h => parseInt(h, 16)));

// Allocate an 8 GiB-max shared Memory64 and grow past 5 GiB (82000 * 64 KiB = 5.005 GiB)!
const mem = new WebAssembly.Memory({{ initial: 82000n, maximum: 131072n, shared: true, address: "i64" }});
const tbl = new WebAssembly.Table({{ element: "anyfunc", initial: 16n, address: "i64" }});
const dv = new DataView(mem.buffer);
const u8 = new Uint8Array(mem.buffer);

// Place EVERYTHING strictly above the 4 GiB wasm32 wall!
const CPU_PTR   = 0x1_0001_0000; // 4 GiB + 64 KiB
const TLB_PTR   = 0x1_0002_0000; // 4 GiB + 128 KiB
const CHAIN_PTR = 0x1_0004_0000; // 4 GiB + 256 KiB
const SMP_PTR   = 0x1_0010_0000; // 4 GiB + 1 MiB (wfe_waiters, sev_epoch, cntvct)
const RAM_PAGE  = 0x1_4000_0000; // 5 GiB (4 KiB aligned; PFN = 0x140000)

const WFE_PTR = SMP_PTR + 0;
const SEV_PTR = SMP_PTR + 4;
const CNT_PTR = SMP_PTR + 8;

dv.setUint32(WFE_PTR, 1, true);           // 1 waiter parked in WFE -> triggers atomic_rmw_add + notify!
dv.setUint32(SEV_PTR, 10, true);
dv.setBigUint64(CNT_PTR, 0x1234_5678_9ABCn, true);

// Populate guest data page at 5 GiB:
//   +0x00: 0x1111_2222_3333_4444
//   +0x08: 0x0102_0304_0506_0708
//   +0x40..+0x80: 0xCC (will be zeroed by DC ZVA!)
//   +0x80: 100 (atomic target for LDADDAL +10 -> 110, then CASAL 110 -> 999)
dv.setBigUint64(RAM_PAGE + 0x00, 0x1111222233334444n, true);
dv.setBigUint64(RAM_PAGE + 0x08, 0x0102030405060708n, true);
u8.fill(0xCC, RAM_PAGE + 0x40, RAM_PAGE + 0x80);
dv.setBigUint64(RAM_PAGE + 0x80, 100n, true);

// Initialize empty Fast-TLB (2048 * 16B) and populate guest VA page 0x2_0000_0000 >> 14 -> 5 GiB PFN!
for (let i = 0; i < 2048; i++) {{
  dv.setBigUint64(TLB_PTR + i * 16, 0xFFFFFFFFFFFFFFFFn, true);
}}
const GUEST_VA = 0x0000_0002_0000_0000n;
const VA_PAGE = GUEST_VA >> 14n;
const tlbIdx = Number(VA_PAGE & 2047n);
// Leave TLB slot initially EMPTY to ALSO verify `env.jit_tlb_refill` returning 64-bit `RAM_PAGE` (>4 GiB)!
let refillCalls = 0;

// Initialize JitChain table (32768 * 16B) and register Page B @ 0x1_0000_1024 -> slot 2, Page A @ 0x1_0000_0028 -> slot 1!
for (let i = 0; i < 32768; i++) {{
  dv.setBigUint64(CHAIN_PTR + i * 16, 0xFFFFFFFFFFFFFFFFn, true);
}}
function chainIdx(va) {{
  const lo = Number((va >> 2n) & 0xFFFFFFFFn) >>> 0;
  const hi = Number((va >> 14n) & 0xFFFFFFFFn) >>> 0;
  return ((lo + Math.imul(hi, 40503)) >>> 0) & 32767;
}}
function putChain(va, slot, epoch) {{
  const off = CHAIN_PTR + chainIdx(va) * 16;
  dv.setBigUint64(off, va, true);
  dv.setUint32(off + 8, slot, true);
  dv.setUint32(off + 12, epoch, true);
}}
putChain(0x100001024n, 2, 7);
putChain(0x100000028n, 1, 7);

// Initialize JitCpuState at CPU_PTR (> 4 GiB!)
u8.fill(0, CPU_PTR, CPU_PTR + 992);
dv.setBigUint64(CPU_PTR + 1 * 8, GUEST_VA, true);        // x1 = data ptr
dv.setBigUint64(CPU_PTR + 2 * 8, GUEST_VA + 0x40n, true);// x2 = dc zva ptr
dv.setBigUint64(CPU_PTR + 3 * 8, 10n, true);             // x3 = ldaddal delta
dv.setBigUint64(CPU_PTR + 5 * 8, GUEST_VA + 0x80n, true);// x5 = atomic ptr
dv.setBigUint64(CPU_PTR + 6 * 8, 110n, true);            // x6 = casal expected
dv.setBigUint64(CPU_PTR + 7 * 8, 999n, true);            // x7 = casal desired
dv.setBigUint64(CPU_PTR + 30 * 8, 0x100000028n, true);   // x30 = LR
dv.setBigUint64(CPU_PTR + 272, 0x100000000n, true);      // pc
dv.setInt32(CPU_PTR + 808, 1000, true);                  // insn_budget
dv.setUint32(CPU_PTR + 812, 1 << 8, true);               // tlb_gen_shifted
dv.setUint32(CPU_PTR + 820, 2047, true);                 // tlb_mask
dv.setUint32(CPU_PTR + 824, 14, true);                   // tlb_page_shift (16 KiB)
dv.setUint32(CPU_PTR + 832, 1, true);                    // el_perm_read
dv.setUint32(CPU_PTR + 836, 2, true);                    // el_perm_write
dv.setUint32(CPU_PTR + 860, 7, true);                    // jit_epoch
dv.setUint32(CPU_PTR + 872, 1, true);                    // excl_valid = 1 (unrelated granule -> must stay inline!)
// 64-bit host pointers at offsets 928..988:
dv.setBigUint64(CPU_PTR + 928, BigInt(TLB_PTR), true);   // tlb_ptr64
dv.setBigUint64(CPU_PTR + 936, BigInt(RAM_PAGE), true);  // ram_base_ptr64
dv.setBigUint64(CPU_PTR + 944, BigInt(CHAIN_PTR), true); // jit_chain_ptr64
dv.setBigUint64(CPU_PTR + 952, BigInt(RAM_PAGE + 0x200), true);// excl_host_granule64 (unrelated 64B line)
dv.setBigUint64(CPU_PTR + 960, BigInt(WFE_PTR), true);   // wfe_waiters_ptr64
dv.setBigUint64(CPU_PTR + 968, BigInt(SEV_PTR), true);   // sev_epoch_ptr64
dv.setBigUint64(CPU_PTR + 976, BigInt(CNT_PTR), true);   // smp_cnt_ptr64
dv.setUint32(CPU_PTR + 984, 0x80000001, true);           // jit_kernel_epoch

const env = {{
  memory: mem,
  jit_table: tbl,
  jit_slow_load: () => {{ throw new Error("unexpected slow_load"); }},
  jit_slow_store: () => {{ throw new Error("unexpected slow_store"); }},
  jit_slow_load_v128: () => {{ throw new Error("unexpected slow_load_v128"); }},
  jit_slow_store_v128: () => {{ throw new Error("unexpected slow_store_v128"); }},
  jit_interp_one: () => {{ throw new Error("unexpected interp_one"); }},
  jit_dc_zva: () => {{ throw new Error("unexpected dc_zva"); }},
  jit_tlb_refill: (cpuPtr, va, isWrite) => {{
    refillCalls++;
    if (cpuPtr !== BigInt(CPU_PTR)) throw new Error("bad cpuPtr in refill: " + cpuPtr);
    const e = TLB_PTR + tlbIdx * 16;
    dv.setBigUint64(e, VA_PAGE, true);
    dv.setUint32(e + 8, RAM_PAGE / 4096, true); // 4 KiB PFN!
    dv.setUint32(e + 12, (1 << 8) | 3, true);   // gen=1 | R | W
    return BigInt(RAM_PAGE);
  }},
}};

const instA = new WebAssembly.Instance(new WebAssembly.Module(bytesA), {{ env }});
const instB = new WebAssembly.Instance(new WebAssembly.Module(bytesB), {{ env }});
tbl.set(1n, instA.exports.run);
tbl.set(2n, instB.exports.run);

const exit = instA.exports.run(BigInt(CPU_PTR), 0);
const x0 = dv.getBigUint64(CPU_PTR + 0, true);
const x4 = dv.getBigUint64(CPU_PTR + 4 * 8, true);
const x6 = dv.getBigUint64(CPU_PTR + 6 * 8, true);
const x8 = dv.getBigUint64(CPU_PTR + 8 * 8, true);
const stp0 = dv.getBigUint64(RAM_PAGE + 32, true);
const stp1 = dv.getBigUint64(RAM_PAGE + 40, true);
const q0lo = dv.getBigUint64(RAM_PAGE + 16, true);
const q0hi = dv.getBigUint64(RAM_PAGE + 24, true);
const zvaNonZero = u8.slice(RAM_PAGE + 0x40, RAM_PAGE + 0x80).some(b => b !== 0);
const atomFinal = dv.getBigUint64(RAM_PAGE + 0x80, true);
const sevAfter = dv.getUint32(SEV_PTR, true);

const expX0 = (0x1111222233334444n + 0x0102030405060708n + 0x55n) & 0xFFFFFFFFFFFFFFFFn;
if (x0 !== expX0) throw new Error(`x0 mismatch: ${{x0}} != ${{expX0}}`);
if (x4 !== 100n) throw new Error(`ldaddal old mismatch: ${{x4}}`);
if (x6 !== 110n) throw new Error(`casal old mismatch: ${{x6}}`);
if (x8 !== 0x1234_5678_9ABCn) throw new Error(`cntvct mismatch: ${{x8}}`);
if (stp0 !== 0x1111222233334444n || stp1 !== 0x0102030405060708n) throw new Error("stp mismatch");
if (q0lo !== 0x1111222233334444n || q0hi !== 0x0102030405060708n) throw new Error("v128 str q0 mismatch");
if (zvaNonZero) throw new Error("dc zva did not zero 64 bytes above 5 GiB");
if (atomFinal !== 999n) throw new Error(`atomic final mismatch: ${{atomFinal}}`);
if (sevAfter !== 12) throw new Error(`expected 2 WFE notifies (sev=12), got ${{sevAfter}}`);
if (refillCalls !== 1) throw new Error(`expected 1 tlb refill, got ${{refillCalls}}`);
if (dv.getUint32(CPU_PTR + 872, true) !== 1) throw new Error("unrelated write above 4 GiB unexpectedly cleared excl_valid");
console.log("WASM64_V8_OK", {{ exit, refillCalls, sevAfter }});
"#
    );

    let out = std::process::Command::new("node")
        .arg("-e")
        .arg(&js)
        .output()
        .expect("spawn node");
    assert!(
        out.status.success(),
        "node wasm64 test failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("WASM64_V8_OK"),
        "missing WASM64_V8_OK marker"
    );
}

#[test]
fn armv83_pauth_ldraa_pacga_ecv_and_flagm_compile_valid() {
    let insns: [u32; 9] = [
        0x9AC5_3083, // pacga x3, x4, x5
        0xF820_1481, // ldraa x1, [x4, #8]
        0xF87F_EC82, // ldraa x2, [x4, #-16]!
        0xF8A0_3C86, // ldrab x6, [x4, #24]!
        0xD53B_E0C7, // mrs x7, cntvctss_el0
        0xD53B_E0A8, // mrs x8, cntpctss_el0
        0x1E7E_0089, // fjcvtzs w9, d4 (falls back cleanly to interp_one)
        0xD500_401F, // cfinv (falls back cleanly to interp_one)
        0xD65F_0BFF, // retaa
    ];
    let page = pack_insns(&insns);
    for memory64 in [false, true] {
        let opts = CompileOptions {
            base_va: 0xFFFF_FE00_0700_0000,
            page_size: 4096,
            entry_offsets: vec![0],
            memory64,
            ..Default::default()
        };
        let compiled = compile_page(&page, &opts).expect("compile_page failed");
        validate_wasm_structure(&compiled.wasm_bytes).expect("structural validation failed");
        // PACGA, LDRAA, LDRAA!, LDRAB!, CNTVCTSS_EL0, CNTPCTSS_EL0, RETAA are native (7/9);
        // FJCVTZS and CFINV cleanly delegate to jit_interp_one (2/9).
        assert_eq!(compiled.stats.num_native_insns, 7);
        assert_eq!(compiled.stats.num_fallbacks, 2);
    }
}

#[test]
fn advsimd_fmov_f16_and_unaligned_64b_st1_compile_and_check_bounds() {
    // 1. AdvSIMD FP16 FMOV V0.8H, #1.0 (o2=1) and unallocated o2=1 cmode=0x0 fallback.
    let fmov_8h_1 = 0x4F00_FC00u32 | (0b011 << 16) | (0b10000 << 5);
    let unalloc_o2 = 0x4F00_0C00u32;
    let insns_fmov: [u32; 3] = [fmov_8h_1, unalloc_o2, 0xD65F_03C0];
    let page_fmov = pack_insns(&insns_fmov);
    let opts = CompileOptions {
        base_va: 0x0000_0001_0000_0000,
        page_size: 4096,
        entry_offsets: vec![0],
        ..Default::default()
    };
    let compiled_fmov = compile_page(&page_fmov, &opts).expect("fmov f16 compile failed");
    validate_wasm_structure(&compiled_fmov.wasm_bytes).expect("fmov f16 wasm invalid");
    // FMOV.8H and RET compile natively; unallocated o2=1 cleanly falls back to interpreter.
    assert_eq!(compiled_fmov.stats.num_native_insns, 2);
    assert_eq!(compiled_fmov.stats.num_fallbacks, 1);

    // 2. 4-register ST1 {V0.16B-V3.16B}, [X0] (64 bytes, unaligned) MUST emit page-cross
    //    and 2nd exclusive-granule checks (unlike 64B-aligned DC ZVA).
    // ST1 {V0.16B-V3.16B}, [X0]: 0 Q=1 0011000 L=0 000000 opcode=0010 size=00 Rn=0 Rt=0 = 0x4C00_2000
    let st1_64b: [u32; 2] = [0x4C00_2000, 0xD65F_03C0];
    let compiled_st1 = compile_page(&pack_insns(&st1_64b), &opts).expect("st1 64b compile failed");
    validate_wasm_structure(&compiled_st1.wasm_bytes).expect("st1 64b wasm invalid");
    assert_eq!(compiled_st1.stats.num_native_insns, 2);
    // Page-crossing guard subtracts (64 - 1) = 63 (`i32.const 63` = [0x41, 0x3F]) and checks i32.gt_u (0x4B).
    assert!(
        find_subslice(&compiled_st1.wasm_bytes, &[0x41, 0x3F, 0x6B, 0x4B]),
        "64-byte ST1 must emit page-crossing check (page_off > page_mask - 63)"
    );
}

#[test]
fn test_smp_inline_dsb_and_sev_v8_runtime_semantics() {
    // DSB ISH; SEV; RET
    let code = pack_insns(&[
        0xD503_3B9F, // dsb ish
        0xD503_209F, // sev
        0xD65F_03C0, // ret
    ]);
    let opts = CompileOptions {
        base_va: 0x0000_0001_0000_0000,
        page_size: 4096,
        entry_offsets: vec![0],
        smp: true,
        shared_memory_max_pages: Some(16384),
        side_exit_slow_mem: false,
        ..Default::default()
    };
    let page = compile_page(&code, &opts).expect("compile_page failed");
    validate_wasm_structure(&page.wasm_bytes).expect("wasm validation failed");
    assert_eq!(page.stats.num_fallbacks, 0);

    let bytes_js: Vec<String> = page.wasm_bytes.iter().map(|b| b.to_string()).collect();
    let script = format!(
        r#"
        const bytes = new Uint8Array([{}]);
        const memory = new WebAssembly.Memory({{ initial: 16, maximum: 16384, shared: true }});
        const jit_table = new WebAssembly.Table({{ initial: 16, element: "anyfunc" }});
        let interpCalls = 0;
        const cpu = 4096;
        const wfePtr = 8192;
        const sevPtr = 8196;
        const dv = new DataView(memory.buffer);
        const u32 = new Uint32Array(memory.buffer);
        const inst = new WebAssembly.Instance(new WebAssembly.Module(bytes), {{
            env: {{
                memory,
                jit_table,
                jit_slow_load: () => 0n,
                jit_slow_store: () => 0,
                jit_slow_load_v128: () => 0,
                jit_slow_store_v128: () => 0,
                jit_interp_one: (c, pc) => {{
                    interpCalls++;
                    dv.setUint32(c + 988, 0, true);
                    return 0;
                }},
                jit_dc_zva: () => 0,
                jit_tlb_refill: () => 0,
            }},
        }});

        function setup(pendingTlbi, waiters) {{
            new Uint8Array(memory.buffer, cpu, 992).fill(0);
            dv.setBigUint64(cpu + {off_pc}, 0x100000000n, true);
            dv.setBigUint64(cpu + {off_lr}, 0x200000000n, true);
            dv.setInt32(cpu + {off_budget}, 100, true);
            dv.setUint32(cpu + {off_wfe}, wfePtr, true);
            dv.setUint32(cpu + {off_sev}, sevPtr, true);
            dv.setUint32(cpu + {off_pending}, pendingTlbi, true);
            Atomics.store(u32, wfePtr >> 2, waiters);
            Atomics.store(u32, sevPtr >> 2, 10);
            interpCalls = 0;
        }}

        // Case 1: pending_tlbi_ish=0, wfe_waiters=0 -> 0 fallbacks, sev_epoch unchanged
        setup(0, 0);
        inst.exports.run(cpu, 0);
        if (interpCalls !== 0) throw new Error("Case 1 expected 0 interpCalls, got " + interpCalls);
        if (Atomics.load(u32, sevPtr >> 2) !== 10) throw new Error("Case 1 expected sev_epoch=10");

        // Case 2: pending_tlbi_ish=0, wfe_waiters=1 -> 0 fallbacks, sev_epoch bumped to 11
        setup(0, 1);
        inst.exports.run(cpu, 0);
        if (interpCalls !== 0) throw new Error("Case 2 expected 0 interpCalls, got " + interpCalls);
        if (Atomics.load(u32, sevPtr >> 2) !== 11) throw new Error("Case 2 expected sev_epoch=11");

        // Case 3: pending_tlbi_ish=1, wfe_waiters=1 -> 1 fallback for DSB, sev_epoch bumped to 11
        setup(1, 1);
        inst.exports.run(cpu, 0);
        if (interpCalls !== 1) throw new Error("Case 3 expected 1 interpCalls, got " + interpCalls);
        if (Atomics.load(u32, sevPtr >> 2) !== 11) throw new Error("Case 3 expected sev_epoch=11");
        console.log("SMP_DSB_SEV_OK");
        "#,
        bytes_js.join(","),
        off_pc = OFF_PC,
        off_lr = off_x(30),
        off_budget = OFF_INSN_BUDGET,
        off_wfe = OFF_WFE_WAITERS_PTR,
        off_sev = OFF_SEV_EPOCH_PTR,
        off_pending = OFF_PENDING_TLBI_ISH,
    );
    let out = std::process::Command::new("node")
        .arg("-e")
        .arg(&script)
        .output()
        .expect("node available for SMP DSB/SEV test");
    assert!(
        out.status.success(),
        "V8 SMP DSB/SEV test failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(String::from_utf8_lossy(&out.stdout).contains("SMP_DSB_SEV_OK"));
}

#[test]
fn test_pauth_hint_and_1src_folding_respects_pauth_enabled_gate() {
    // ARM64e sequence: PACIASP, PACIBSP, AUTIASP, AUTIBSP, XPACLRI, PACM, BTI c,
    // PACIA x16, x17; AUTIA x16, x17; XPACI x16; PACGA x18, x19, x20;
    // LDRAA x1, [x2, #8]; RETAA
    let insns: [u32; 13] = [
        0xD503_233F, // paciasp
        0xD503_237F, // pacibsp
        0xD503_23BF, // autiasp
        0xD503_23FF, // autibsp
        0xD503_20FF, // xpaclri
        0xD503_24FF, // pacm
        0xD503_245F, // bti c
        0xDAC1_0230, // pacia x16, x17
        0xDAC1_1230, // autia x16, x17
        0xDAC1_43F0, // xpaci x16
        0x9AD4_3272, // pacga x18, x19, x20
        0xF820_1441, // ldraa x1, [x2, #8]
        0xD65F_0BFF, // retaa
    ];
    let code = pack_insns(&insns);

    // 1. PAuth inactive (default): all PAC ops fold natively; 1-src PAC & PACGA inputs are not promoted.
    let cfg_off = kido_kirito::cfg::build_page_cfg_with_opts(
        &code,
        0x0000_0001_0000_0000,
        4096,
        &[0],
        kido_kirito::cfg::CfgOptions {
            max_blocks: 64,
            max_insns_per_block: 128,
            enable_simd: true,
            fp_trapped: false,
            enable_structured_loops: true,
            pauth_enabled: false,
        },
    );
    assert_eq!(cfg_off.used_gprs & (1 << 16), 0, "folded pacia/autia/xpaci must not mark x16 used");
    assert_eq!(cfg_off.used_gprs & (1 << 17), 0, "folded pacia/autia must not mark x17 used");
    assert_eq!(cfg_off.used_gprs & (1 << 19), 0, "folded pacga must not mark rn x19 used");
    assert_eq!(cfg_off.used_gprs & (1 << 20), 0, "folded pacga must not mark rm x20 used");
    assert_ne!(cfg_off.written_gprs & (1 << 18), 0, "folded pacga must mark rd x18 written");

    let opts_off = CompileOptions {
        base_va: 0x0000_0001_0000_0000,
        page_size: 4096,
        entry_offsets: vec![0],
        side_exit_slow_mem: true,
        pauth_enabled: false,
        ..Default::default()
    };
    let c_off = compile_page(&code, &opts_off).expect("compile pauth_enabled=false failed");
    validate_wasm_structure(&c_off.wasm_bytes).expect("wasm invalid for pauth_enabled=false");
    assert_eq!(c_off.stats.num_fallbacks, 0, "all PAC ops must fold with zero fallbacks when PAuth disabled");
    assert_eq!(c_off.stats.num_pauth_nops, 10, "expected 6 hints + 3 1-src PAC + 1 PACGA counted");

    // 2. PAuth active: every PAC instruction delegates to interpreter while BTI c remains native.
    let opts_on = CompileOptions {
        pauth_enabled: true,
        ..opts_off.clone()
    };
    let c_on = compile_page(&code, &opts_on).expect("compile pauth_enabled=true failed");
    validate_wasm_structure(&c_on.wasm_bytes).expect("wasm invalid for pauth_enabled=true");
    assert_eq!(c_on.stats.num_pauth_nops, 0, "must never fold PAC ops when pauth_enabled=true");
    assert_eq!(
        c_on.stats.num_fallbacks, 12,
        "all 12 PAC ops (6 hints + 3 1-src + PACGA + LDRAA + RETAA) must delegate when PAuth enabled"
    );
    assert_eq!(c_on.stats.num_native_insns, 1, "only BTI c should remain native");

    // 3. Strict PAuth predicate precision: unallocated Rn != 31 on PACIZA (opcode 0b001000) and
    //    invalid op4 != 31 on BRAAZ (opc 0) must NOT match PAuth predicates or fold.
    let unalloc_paciza = 0xDAC1_2000u32; // opcode=0b001000, rn=0 != 31
    assert!(
        !kido_kirito::cfg::is_pauth_1src_insn(unalloc_paciza),
        "PACIZA with Rn != 31 must not match is_pauth_1src_insn"
    );
    let invalid_braaz = 0xD61F_0800u32; // opc=0, op3=2, op4=0 != 31
    assert!(
        !kido_kirito::cfg::is_pauth_branch(invalid_braaz),
        "BRAAZ with op4 != 31 must not match is_pauth_branch"
    );
    let unalloc_compiled =
        compile_page(&pack_insns(&[unalloc_paciza, 0xD65F_03C0]), &opts_off).expect("compile unalloc paciza");
    assert_eq!(unalloc_compiled.stats.num_pauth_nops, 0);
    assert_eq!(unalloc_compiled.stats.num_fallbacks, 1);
}

#[test]
fn test_nzcv_liveness_read_only_and_dead_xzr_flag_elision() {
    // 1. Read-only NZCV unit (`B.NE` + `CSEL`): reads NZCV, never writes NZCV -> omits l_fl_* & pstate store!
    let ro_insns: [u32; 4] = [
        0x5400_0041, // b.ne +8
        0x9A81_0000, // csel x0, x0, x1, eq
        0x9100_0400, // add x0, x0, #1
        0xD65F_03C0, // ret
    ];
    let ro_code = pack_insns(&ro_insns);
    let ro_cfg = kido_kirito::cfg::build_page_cfg(&ro_code, 0x1_0000_0000, 4096, &[0], 64, 128, true, false, true);
    assert!(ro_cfg.uses_nzcv, "read-only B.NE/CSEL page must still read l_nzcv");
    assert!(!ro_cfg.writes_nzcv, "read-only B.NE/CSEL page must have writes_nzcv=false");

    // 2. Partial flag writer (`CFINV` = 0xD500_401F, `SETF8` = 0x3A00_080D) must NOT falsely kill live-in NZCV!
    let partial_insns: [u32; 3] = [
        0xD500_401F, // cfinv (flips C only, preserves N/Z/V)
        0x3A00_080D, // setf8 w0 (writes N/Z only, preserves C/V)
        0xD65F_03C0, // ret
    ];
    let partial_cfg = kido_kirito::cfg::build_page_cfg(
        &pack_insns(&partial_insns),
        0x1_0000_0000,
        4096,
        &[0],
        64,
        128,
        true,
        false,
        true,
    );
    assert!(partial_cfg.nzcv_live_in[0], "partial flag writers must keep NZCV live-in");

    // 3. Dead XZR-dest flag setters followed by unconditional clobber (`SUBS x0, x1, #1`) -> 0 Wasm ops!
    //    Placing dead `ADCS XZR` AFTER `CMP` also verifies dead `ADCS XZR` does not keep prior carry live.
    let dead_insns: [u32; 8] = [
        0xB100_043F, // cmn  x1, #1          (dead)
        0xF240_003F, // tst  x1, #1          (dead)
        0xEA02_003F, // tst  x1, x2          (dead)
        0xAB02_043F, // cmn  x1, x2, lsl #1  (dead)
        0xEB22_403F, // cmp  x1, w2, uxtw    (dead even before dead adcs xzr!)
        0xBA02_003F, // adcs xzr, x1, x2     (dead; must not keep carry live!)
        0xF100_0420, // subs x0, x1, #1      (clobbers NZCV)
        0xD65F_03C0, // ret
    ];
    let dead_code = pack_insns(&dead_insns);
    let opts = CompileOptions {
        base_va: 0x1_0000_0000,
        page_size: 4096,
        entry_offsets: vec![0],
        side_exit_slow_mem: true,
        ..Default::default()
    };
    let compiled = compile_page(&dead_code, &opts).expect("dead XZR flag compile failed");
    validate_wasm_structure(&compiled.wasm_bytes).expect("dead XZR flag wasm invalid");
    assert_eq!(compiled.stats.num_fallbacks, 0);
    assert_eq!(
        compiled.stats.num_dead_nzcv_elims, 6,
        "expected all 6 dead XZR flag elisions (including cmp before dead adcs xzr)"
    );

    // 4. EL0 `MRS TPIDR_EL1` traps via interpreter and must keep NZCV live-in, whereas EL1 inlines it.
    let mrs_tpidr = pack_insns(&[0xD538_D080, 0xF100_0400, 0xD65F_03C0]); // mrs x0, tpidr_el1; subs x0, x0, #1; ret
    let cfg_el0 = kido_kirito::cfg::build_page_cfg(&mrs_tpidr, 0x0000_0001_0000_0000, 4096, &[0], 64, 128, true, false, true);
    let cfg_el1 = kido_kirito::cfg::build_page_cfg(&mrs_tpidr, 0xFFFF_FE00_0000_0000, 4096, &[0], 64, 128, true, false, true);
    assert!(cfg_el0.nzcv_live_in[0], "EL0 MRS TPIDR_EL1 traps and must keep NZCV live-in");
    assert!(!cfg_el1.nzcv_live_in[0], "EL1 MRS TPIDR_EL1 inlines and does not observe NZCV");

    // 5. `nzcv_pure_kill_in_block` is true for pure ALU kill blocks and false when a memory op precedes the kill.
    let pure_kill_code = pack_insns(&[0x9100_0400, 0xF100_0400, 0xD65F_03C0]); // add; subs; ret
    let mem_kill_code = pack_insns(&[0xF940_0020, 0xF100_0400, 0xD65F_03C0]); // ldr; subs; ret
    let cfg_pure = kido_kirito::cfg::build_page_cfg(&pure_kill_code, 0x1_0000_0000, 4096, &[0], 64, 128, true, false, true);
    let cfg_mem = kido_kirito::cfg::build_page_cfg(&mem_kill_code, 0x1_0000_0000, 4096, &[0], 64, 128, true, false, true);
    assert!(cfg_pure.nzcv_pure_kill_in_block[0], "pure ALU prefix + live kill must set nzcv_pure_kill_in_block");
    assert!(!cfg_mem.nzcv_pure_kill_in_block[0], "load before kill can fault/side-exit and must clear nzcv_pure_kill_in_block");
}

#[test]
fn test_shared_multi_pic_tail_call_and_sentinel_guard_v8() {
    // Multi-PIC page with 3 independent functions ending in RET (triggers `use_shared_pic_tail_call`)
    // and single-PIC page (triggers direct 2-way inline PIC with Way-0 slot!=0 guard).
    let multi_insns: [u32; 9] = [
        0x9100_0400, 0xD65F_03C0, 0xD503_201F, // fn0 @ +0:  add x0, x0, #1; ret; nop
        0x9100_0800, 0xD65F_03C0, 0xD503_201F, // fn1 @ +12: add x0, x0, #2; ret; nop
        0x9100_0C00, 0xD65F_03C0, 0xD503_201F, // fn2 @ +24: add x0, x0, #3; ret; nop
    ];
    let single_insns: [u32; 2] = [0x9100_0400, 0xD65F_03C0];

    for &memory64 in &[false, true] {
        let m_opts = CompileOptions {
            base_va: 0x1_0000_0000,
            page_size: 4096,
            entry_offsets: vec![0, 12, 24],
            enable_tail_call_chaining: true,
            chain_mode: ChainMode::ExactPc,
            side_exit_slow_mem: true,
            memory64,
            ..Default::default()
        };
        let multi = compile_page(&pack_insns(&multi_insns), &m_opts).expect("multi-PIC compile failed");
        let single = compile_page(
            &pack_insns(&single_insns),
            &CompileOptions {
                entry_offsets: vec![0],
                ..m_opts
            },
        )
        .expect("single-PIC compile failed");
        assert_eq!(multi.stats.num_pic_sites, 3);
        assert_eq!(single.stats.num_pic_sites, 1);

        let multi_hex: String = multi.wasm_bytes.iter().map(|b| format!("{b:02x}")).collect();
        let single_hex: String = single.wasm_bytes.iter().map(|b| format!("{b:02x}")).collect();
        let mem_decl = if memory64 {
            "new WebAssembly.Memory({ initial: 64n, address: 'i64' })"
        } else {
            "new WebAssembly.Memory({ initial: 64 })"
        };
        let tbl_decl = if memory64 {
            "new WebAssembly.Table({ initial: 16n, element: 'anyfunc', address: 'i64' })"
        } else {
            "new WebAssembly.Table({ initial: 16, element: 'anyfunc' })"
        };
        let cpu_arg = if memory64 { "BigInt(CPU)" } else { "CPU" };
        let zero_ptr = if memory64 { "0n" } else { "0" };

        let script = format!(
            r#"
            const fromHex = (h) => Uint8Array.from(h.match(/../g).map(x => parseInt(x, 16)));
            const memory = {mem_decl};
            const jit_table = {tbl_decl};
            const dv = new DataView(memory.buffer);
            const CPU = 0x1000;
            const CHAIN = 0x10000;
            const env = {{
                memory, jit_table,
                jit_slow_load: () => 0n, jit_slow_store: () => 0,
                jit_slow_load_v128: () => 0, jit_slow_store_v128: () => 0,
                jit_interp_one: () => 0, jit_dc_zva: () => 0, jit_tlb_refill: () => {zero_ptr},
            }};
            const instMulti = new WebAssembly.Instance(new WebAssembly.Module(fromHex("{multi_hex}")), {{ env }});
            const instSingle = new WebAssembly.Instance(new WebAssembly.Module(fromHex("{single_hex}")), {{ env }});
            jit_table.set({slot1}, instMulti.exports.run);
            jit_table.set({slot2}, instSingle.exports.run);

            function initCpu(pc, lr, epoch) {{
                new Uint8Array(memory.buffer, CPU, 992).fill(0);
                dv.setBigUint64(CPU + {off_lr}, lr, true);
                dv.setBigUint64(CPU + {off_pc}, pc, true);
                dv.setInt32(CPU + {off_budget}, 100, true);
                dv.setUint32(CPU + {off_epoch}, epoch, true);
                dv.setUint32(CPU + {off_kepoch}, epoch, true);
                dv.setUint32(CPU + {off_chain32}, CHAIN, true);
                dv.setBigUint64(CPU + {off_chain64}, BigInt(CHAIN), true);
            }}

            // 1. Sentinel safety: RET to u64::MAX when epoch == 0 MUST exit with EXIT_BRANCH_MISS (2), never trap slot 0!
            for (const [label, inst] of [["single", instSingle], ["multi", instMulti]]) {{
                initCpu(0x100000000n, 0xFFFFFFFFFFFFFFFFn, 0);
                const r = inst.exports.run({cpu_arg}, 0);
                if (r !== 2) throw new Error(label + " sentinel expected EXIT_BRANCH_MISS(2), got " + r);
            }}

            // 2. Multi-PIC shared tail-call chaining: fn0 (add +1) -> chains via jit_chain to fn2 (add +3) -> exits!
            const targetVa = 0x100000018n; // fn2 (+24)
            const h = Number((((targetVa >> 2n) + (targetVa >> 14n) * 40503n) & BigInt({chain_mask})));
            const e = CHAIN + h * 16;
            dv.setBigUint64(e + 0, targetVa, true);
            dv.setUint32(e + 8, 1, true); // slot 1 -> instMulti.exports.run
            dv.setUint32(e + 12, 7, true); // epoch 7
            // First call populates PIC site 0 via jit_chain; second call hits PIC site 0 directly!
            for (let pass = 0; pass < 2; pass++) {{
                if (pass === 1) dv.setBigUint64(e + 0, 0n, true); // wipe chain table to PROVE PIC hit!
                initCpu(0x100000000n, targetVa, 7);
                const r = instMulti.exports.run({cpu_arg}, 0);
                // fn0 adds 1 and tail-calls fn2 via jit_chain (pass 0) or PIC site 0 (pass 1) until budget expires.
                if (r !== 0 && r !== 2) throw new Error("pass " + pass + " unexpected reason=" + r);
                const x0 = dv.getBigUint64(CPU + 0, true);
                if (x0 < 4n) throw new Error("pass " + pass + " expected tail-call chain x0>=4, got " + x0);
            }}
            console.log("PIC_OK");
            "#,
            slot1 = if memory64 { "1n" } else { "1" },
            slot2 = if memory64 { "2n" } else { "2" },
            off_lr = off_x(30),
            off_pc = OFF_PC,
            off_budget = OFF_INSN_BUDGET,
            off_epoch = OFF_JIT_EPOCH,
            off_kepoch = OFF_JIT_KERNEL_EPOCH,
            off_chain32 = OFF_JIT_CHAIN_PTR,
            off_chain64 = OFF_JIT_CHAIN_PTR64,
            chain_mask = JIT_CHAIN_MASK,
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node available for multi-PIC test");
        assert!(
            out.status.success(),
            "V8 multi-PIC test (memory64={memory64}) failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(String::from_utf8_lossy(&out.stdout).contains("PIC_OK"));
    }
}

#[test]
fn test_dead_epilogue_omission_validates_all_modes() {
    // Pure ALU halt page (zero TailCallExit, zero BudgetExit, zero SlowMemExit, zero FaultExit)
    // and memory load/store page validated across all mode combinations in V8.
    let alu_halt = pack_insns(&[0x9100_0400, 0xD400_0002]); // add x0, x0, #1; hvc #0
    let mem_halt = pack_insns(&[0xF940_0020, 0xF900_0420, 0xD400_0002]); // ldr/str; hvc #0
    let mut hexes = Vec::new();
    for code in [&alu_halt, &mem_halt] {
        for &side_exit in &[false, true] {
            for &memory64 in &[false, true] {
                for &refill in &[false, true] {
                    let opts = CompileOptions {
                        base_va: 0x1_0000_0000,
                        page_size: 4096,
                        entry_offsets: vec![0],
                        side_exit_slow_mem: side_exit,
                        memory64,
                        enable_tlb_refill: refill,
                        ..Default::default()
                    };
                    let c = compile_page(code, &opts).expect("epilogue mode compile failed");
                    hexes.push(c.wasm_bytes.iter().map(|b| format!("{b:02x}")).collect::<String>());
                }
            }
        }
    }
    let joined = hexes.iter().map(|h| format!("\"{h}\"")).collect::<Vec<_>>().join(",");
    let script = format!(
        "for (const h of [{joined}]) new WebAssembly.Module(Uint8Array.from(h.match(/../g).map(x => parseInt(x, 16)))); console.log('ALL_VALID');"
    );
    let out = std::process::Command::new("node").arg("-e").arg(&script).output().unwrap();
    assert!(
        out.status.success(),
        "V8 validation failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(String::from_utf8_lossy(&out.stdout).contains("ALL_VALID"));
}
