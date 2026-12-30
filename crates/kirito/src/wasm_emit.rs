//! Zero-dependency pure-Rust WebAssembly 2.0 + SIMD128 + tail-call + bulk-memory + sign-ext binary emitter.

/// WebAssembly value types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ValType {
    I32 = 0x7F,
    I64 = 0x7E,
    F32 = 0x7D,
    F64 = 0x7C,
    V128 = 0x7B,
    FuncRef = 0x70,
}

/// WebAssembly block result types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum BlockType {
    Void = 0x40,
    I32 = 0x7F,
    I64 = 0x7E,
    F32 = 0x7D,
    F64 = 0x7C,
    V128 = 0x7B,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FuncType {
    pub params: Vec<ValType>,
    pub results: Vec<ValType>,
}

pub enum ImportDesc {
    Func(u32),
    Memory {
        min: u64,
        max: Option<u64>,
        shared: bool,
        memory64: bool,
    },
    Table {
        elem: ValType,
        min: u64,
        max: Option<u64>,
        table64: bool,
    },
}

pub struct ImportEntry {
    pub module: &'static str,
    pub name: &'static str,
    pub desc: ImportDesc,
}

pub struct GlobalDef {
    pub val_type: ValType,
    pub mutable: bool,
    pub init_bytes: Vec<u8>,
}

#[derive(Clone, Copy)]
#[repr(u8)]
pub enum ExportKind {
    Func = 0x00,
    Table = 0x01,
    Memory = 0x02,
    Global = 0x03,
}

pub struct ExportEntry {
    pub name: &'static str,
    pub kind: ExportKind,
    pub index: u32,
}

/// Write an unsigned LEB128 u32.
#[inline]
pub fn write_u32_leb(out: &mut Vec<u8>, mut val: u32) {
    loop {
        let mut byte = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if val == 0 {
            break;
        }
    }
}

/// Write an unsigned LEB128 u64.
#[inline]
pub fn write_u64_leb(out: &mut Vec<u8>, mut val: u64) {
    loop {
        let mut byte = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if val == 0 {
            break;
        }
    }
}

/// Write a signed LEB128 i32.
#[inline]
pub fn write_i32_leb(out: &mut Vec<u8>, mut val: i32) {
    loop {
        let byte = (val & 0x7F) as u8;
        val >>= 7;
        let done = (val == 0 && (byte & 0x40) == 0) || (val == -1 && (byte & 0x40) != 0);
        out.push(if done { byte } else { byte | 0x80 });
        if done {
            break;
        }
    }
}

/// Write a signed LEB128 i64.
#[inline]
pub fn write_i64_leb(out: &mut Vec<u8>, mut val: i64) {
    loop {
        let byte = (val & 0x7F) as u8;
        val >>= 7;
        let done = (val == 0 && (byte & 0x40) == 0) || (val == -1 && (byte & 0x40) != 0);
        out.push(if done { byte } else { byte | 0x80 });
        if done {
            break;
        }
    }
}

fn write_name(out: &mut Vec<u8>, s: &str) {
    write_u32_leb(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}

fn write_limits(out: &mut Vec<u8>, min: u64, max: Option<u64>, is64: bool) {
    let flag_64 = if is64 { 0x04u8 } else { 0x00u8 };
    match max {
        Some(m) => {
            out.push(0x01 | flag_64);
            write_u64_leb(out, min);
            write_u64_leb(out, m);
        }
        None => {
            out.push(flag_64);
            write_u64_leb(out, min);
        }
    }
}

fn write_memory_limits(out: &mut Vec<u8>, min: u64, max: Option<u64>, shared: bool, memory64: bool) {
    let flag_64 = if memory64 { 0x04u8 } else { 0x00u8 };
    match (shared, max) {
        (true, Some(m)) => {
            out.push(0x03 | flag_64);
            write_u64_leb(out, min);
            write_u64_leb(out, m);
        }
        _ => write_limits(out, min, max, memory64),
    }
}

fn write_section(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
    if payload.is_empty() {
        return;
    }
    out.push(id);
    write_u32_leb(out, payload.len() as u32);
    out.extend_from_slice(payload);
}

/// WebAssembly `metadata.code.branch_hint` branch-taken probability byte: unlikely (`0x00`).
pub const BRANCH_HINT_UNLIKELY: u8 = 0x00;
/// WebAssembly `metadata.code.branch_hint` branch-taken probability byte: likely (`0x01`).
pub const BRANCH_HINT_LIKELY: u8 = 0x01;

/// Local variable allocator + bytecode buffer for a single Wasm function.
pub struct FuncBuilder {
    param_count: u32,
    locals: Vec<ValType>,
    pub code: Vec<u8>,
    branch_hints: Vec<(u32, u8)>,
    local_uses: Vec<(u32, u32)>,
}

impl FuncBuilder {
    pub fn new(param_count: u32) -> Self {
        Self {
            param_count,
            locals: Vec::with_capacity(64),
            code: Vec::with_capacity(4096),
            branch_hints: Vec::new(),
            local_uses: Vec::with_capacity(256),
        }
    }

    /// Allocate a new local variable and return its Wasm local index.
    #[inline]
    pub fn add_local(&mut self, ty: ValType) -> u32 {
        let idx = self.param_count + (self.locals.len() as u32);
        self.locals.push(ty);
        idx
    }

    /// Number of referenced non-parameter local variables that will be emitted in this function.
    pub fn local_count(&self) -> usize {
        if self.param_count as usize + self.locals.len() > 128 {
            return self.locals.len();
        }
        let mut used = vec![false; self.locals.len()];
        for &(_, idx) in &self.local_uses {
            let slot = (idx - self.param_count) as usize;
            used[slot] = true;
        }
        used.into_iter().filter(|&u| u).count()
    }

    /// Encode the function body (local declarations + code + terminating `end`) along with
    /// branch hints whose offsets are shifted to byte 0 of the encoded function body.
    ///
    /// Eliminates unreferenced locals and groups surviving locals by `ValType` when all local
    /// indices fit in 1-byte ULEB128 (`< 128`), keeping code offsets and branch hints invariant.
    pub fn finish_body_with_hints(&self) -> (Vec<u8>, Vec<(u32, u8)>) {
        let total_locals = self.param_count as usize + self.locals.len();
        if total_locals <= 128 && !self.locals.is_empty() {
            let mut used = vec![false; self.locals.len()];
            for &(_, idx) in &self.local_uses {
                let slot = (idx - self.param_count) as usize;
                used[slot] = true;
            }

            let mut remap = vec![0u8; self.locals.len()];
            let mut runs: Vec<(u32, ValType)> = Vec::with_capacity(6);
            let mut next_idx = self.param_count;
            for ty in [
                ValType::I32,
                ValType::I64,
                ValType::F32,
                ValType::F64,
                ValType::V128,
                ValType::FuncRef,
            ] {
                let mut count = 0u32;
                for (slot, &slot_ty) in self.locals.iter().enumerate() {
                    if used[slot] && slot_ty == ty {
                        remap[slot] = next_idx as u8;
                        next_idx += 1;
                        count += 1;
                    }
                }
                if count > 0 {
                    runs.push((count, ty));
                }
            }

            let mut body = Vec::with_capacity(self.code.len() + runs.len() * 4 + 8);
            write_u32_leb(&mut body, runs.len() as u32);
            for (count, ty) in runs {
                write_u32_leb(&mut body, count);
                body.push(ty as u8);
            }
            let locals_prefix_len = body.len() as u32;
            body.extend_from_slice(&self.code);
            for &(imm_off, idx) in &self.local_uses {
                let slot = (idx - self.param_count) as usize;
                body[(locals_prefix_len + imm_off) as usize] = remap[slot];
            }
            body.push(0x0B); // end function

            let hints = self
                .branch_hints
                .iter()
                .map(|&(code_off, hint)| (code_off + locals_prefix_len, hint))
                .collect();
            return (body, hints);
        }

        // Fallback when total local indices exceed 1-byte ULEB128 (`> 128`).
        let mut runs: Vec<(u32, ValType)> = Vec::new();
        for &ty in &self.locals {
            if let Some(last) = runs.last_mut() {
                if last.1 == ty {
                    last.0 += 1;
                    continue;
                }
            }
            runs.push((1, ty));
        }

        let mut body = Vec::with_capacity(self.code.len() + runs.len() * 4 + 8);
        write_u32_leb(&mut body, runs.len() as u32);
        for (count, ty) in runs {
            write_u32_leb(&mut body, count);
            body.push(ty as u8);
        }
        let locals_prefix_len = body.len() as u32;
        body.extend_from_slice(&self.code);
        body.push(0x0B); // end function

        let hints = self
            .branch_hints
            .iter()
            .map(|&(code_off, hint)| (code_off + locals_prefix_len, hint))
            .collect();
        (body, hints)
    }

    /// Encode the function body (local declarations + code + terminating `end`).
    pub fn finish_body(&self) -> Vec<u8> {
        self.finish_body_with_hints().0
    }

    // ---- Control flow ----
    #[inline]
    pub fn block(&mut self, bt: BlockType) {
        self.code.push(0x02);
        self.code.push(bt as u8);
    }
    #[inline]
    pub fn loop_(&mut self, bt: BlockType) {
        self.code.push(0x03);
        self.code.push(bt as u8);
    }
    #[inline]
    pub fn if_(&mut self, bt: BlockType) {
        self.code.push(0x04);
        self.code.push(bt as u8);
    }
    #[inline]
    pub fn if_hinted(&mut self, bt: BlockType, hint: u8) {
        let off = self.code.len() as u32;
        self.branch_hints.push((off, hint & 1));
        self.code.push(0x04);
        self.code.push(bt as u8);
    }
    #[inline]
    pub fn else_(&mut self) {
        self.code.push(0x05);
    }
    #[inline]
    pub fn end(&mut self) {
        self.code.push(0x0B);
    }
    #[inline]
    pub fn br(&mut self, depth: u32) {
        self.code.push(0x0C);
        write_u32_leb(&mut self.code, depth);
    }
    #[inline]
    pub fn br_if(&mut self, depth: u32) {
        self.code.push(0x0D);
        write_u32_leb(&mut self.code, depth);
    }
    #[inline]
    pub fn br_if_hinted(&mut self, depth: u32, hint: u8) {
        let off = self.code.len() as u32;
        self.branch_hints.push((off, hint & 1));
        self.code.push(0x0D);
        write_u32_leb(&mut self.code, depth);
    }
    #[inline]
    pub fn br_table(&mut self, targets: &[u32], default: u32) {
        self.code.push(0x0E);
        write_u32_leb(&mut self.code, targets.len() as u32);
        for &t in targets {
            write_u32_leb(&mut self.code, t);
        }
        write_u32_leb(&mut self.code, default);
    }
    #[inline]
    pub fn unreachable(&mut self) {
        self.code.push(0x00);
    }
    #[inline]
    pub fn return_(&mut self) {
        self.code.push(0x0F);
    }
    #[inline]
    pub fn call(&mut self, func_idx: u32) {
        self.code.push(0x10);
        write_u32_leb(&mut self.code, func_idx);
    }
    #[inline]
    pub fn call_indirect(&mut self, type_idx: u32, table_idx: u32) {
        self.code.push(0x11);
        write_u32_leb(&mut self.code, type_idx);
        write_u32_leb(&mut self.code, table_idx);
    }
    #[inline]
    pub fn return_call_indirect(&mut self, type_idx: u32, table_idx: u32) {
        self.code.push(0x13);
        write_u32_leb(&mut self.code, type_idx);
        write_u32_leb(&mut self.code, table_idx);
    }

    // ---- Parametric ----
    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn drop(&mut self) {
        self.code.push(0x1A);
    }
    #[inline]
    pub fn select(&mut self) {
        self.code.push(0x1B);
    }

    // ---- Variable access ----
    #[inline]
    fn emit_local_op(&mut self, op: u8, idx: u32) {
        self.code.push(op);
        if idx >= self.param_count {
            let imm_off = self.code.len() as u32;
            self.local_uses.push((imm_off, idx));
        }
        write_u32_leb(&mut self.code, idx);
    }
    #[inline]
    pub fn local_get(&mut self, idx: u32) {
        self.emit_local_op(0x20, idx);
    }
    #[inline]
    pub fn local_set(&mut self, idx: u32) {
        self.emit_local_op(0x21, idx);
    }
    #[inline]
    pub fn local_tee(&mut self, idx: u32) {
        self.emit_local_op(0x22, idx);
    }
    #[inline]
    pub fn global_get(&mut self, idx: u32) {
        self.code.push(0x23);
        write_u32_leb(&mut self.code, idx);
    }
    #[inline]
    pub fn global_set(&mut self, idx: u32) {
        self.code.push(0x24);
        write_u32_leb(&mut self.code, idx);
    }

    // ---- Memory ----
    #[inline]
    fn memop(&mut self, op: u8, align: u32, offset: u32) {
        self.code.push(op);
        write_u32_leb(&mut self.code, align);
        write_u32_leb(&mut self.code, offset);
    }
    #[inline]
    pub fn i32_load(&mut self, align: u32, offset: u32) {
        self.memop(0x28, align, offset);
    }
    #[inline]
    pub fn i64_load(&mut self, align: u32, offset: u32) {
        self.memop(0x29, align, offset);
    }
    #[inline]
    pub fn f32_load(&mut self, align: u32, offset: u32) {
        self.memop(0x2A, align, offset);
    }
    #[inline]
    pub fn f64_load(&mut self, align: u32, offset: u32) {
        self.memop(0x2B, align, offset);
    }
    #[inline]
    pub fn i32_load8_u(&mut self, offset: u32) {
        self.memop(0x2D, 0, offset);
    }
    #[inline]
    pub fn i32_load16_u(&mut self, align: u32, offset: u32) {
        self.memop(0x2F, align, offset);
    }
    #[inline]
    pub fn i64_load8_u(&mut self, offset: u32) {
        self.memop(0x31, 0, offset);
    }
    #[inline]
    pub fn i64_load16_u(&mut self, align: u32, offset: u32) {
        self.memop(0x33, align, offset);
    }
    #[inline]
    pub fn i64_load32_s(&mut self, align: u32, offset: u32) {
        self.memop(0x34, align, offset);
    }
    #[inline]
    pub fn i64_load32_u(&mut self, align: u32, offset: u32) {
        self.memop(0x35, align, offset);
    }
    #[inline]
    pub fn i32_store(&mut self, align: u32, offset: u32) {
        self.memop(0x36, align, offset);
    }
    #[inline]
    pub fn i64_store(&mut self, align: u32, offset: u32) {
        self.memop(0x37, align, offset);
    }
    #[inline]
    pub fn f32_store(&mut self, align: u32, offset: u32) {
        self.memop(0x38, align, offset);
    }
    #[inline]
    pub fn f64_store(&mut self, align: u32, offset: u32) {
        self.memop(0x39, align, offset);
    }
    #[inline]
    pub fn i64_store8(&mut self, offset: u32) {
        self.memop(0x3C, 0, offset);
    }
    #[inline]
    pub fn i64_store16(&mut self, align: u32, offset: u32) {
        self.memop(0x3D, align, offset);
    }
    #[inline]
    pub fn i64_store32(&mut self, align: u32, offset: u32) {
        self.memop(0x3E, align, offset);
    }

    // ---- Bulk memory (0xFC) ----
    #[inline]
    pub fn memory_fill(&mut self) {
        self.code.push(0xFC);
        write_u32_leb(&mut self.code, 11);
        self.code.push(0x00);
    }

    // ---- Constants ----
    #[inline]
    pub fn i32_const(&mut self, val: i32) {
        self.code.push(0x41);
        write_i32_leb(&mut self.code, val);
    }
    #[inline]
    pub fn i64_const(&mut self, val: i64) {
        self.code.push(0x42);
        write_i64_leb(&mut self.code, val);
    }
    #[inline]
    pub fn f32_const(&mut self, val: f32) {
        self.code.push(0x43);
        self.code.extend_from_slice(&val.to_bits().to_le_bytes());
    }
    #[inline]
    pub fn f32_const_bits(&mut self, bits: u32) {
        self.code.push(0x43);
        self.code.extend_from_slice(&bits.to_le_bytes());
    }
    #[inline]
    pub fn f64_const(&mut self, val: f64) {
        self.code.push(0x44);
        self.code.extend_from_slice(&val.to_bits().to_le_bytes());
    }
    #[inline]
    pub fn f64_const_bits(&mut self, bits: u64) {
        self.code.push(0x44);
        self.code.extend_from_slice(&bits.to_le_bytes());
    }

    // ---- i32 comparisons ----
    #[inline] pub fn i32_eqz(&mut self) { self.code.push(0x45); }
    #[inline] pub fn i32_eq(&mut self) { self.code.push(0x46); }
    #[inline] pub fn i32_ne(&mut self) { self.code.push(0x47); }
    #[inline] pub fn i32_lt_s(&mut self) { self.code.push(0x48); }
    #[inline] pub fn i32_lt_u(&mut self) { self.code.push(0x49); }
    #[inline] pub fn i32_gt_s(&mut self) { self.code.push(0x4A); }
    #[inline] pub fn i32_gt_u(&mut self) { self.code.push(0x4B); }
    #[inline] pub fn i32_le_s(&mut self) { self.code.push(0x4C); }
    #[inline] pub fn i32_le_u(&mut self) { self.code.push(0x4D); }
    #[inline] pub fn i32_ge_s(&mut self) { self.code.push(0x4E); }
    #[inline] pub fn i32_ge_u(&mut self) { self.code.push(0x4F); }

    // ---- i64 comparisons ----
    #[inline] pub fn i64_eqz(&mut self) { self.code.push(0x50); }
    #[inline] pub fn i64_eq(&mut self) { self.code.push(0x51); }
    #[inline] pub fn i64_ne(&mut self) { self.code.push(0x52); }
    #[inline] pub fn i64_lt_s(&mut self) { self.code.push(0x53); }
    #[inline] pub fn i64_lt_u(&mut self) { self.code.push(0x54); }
    #[inline] pub fn i64_gt_s(&mut self) { self.code.push(0x55); }
    #[inline] pub fn i64_gt_u(&mut self) { self.code.push(0x56); }
    #[inline] pub fn i64_le_s(&mut self) { self.code.push(0x57); }
    #[inline] pub fn i64_le_u(&mut self) { self.code.push(0x58); }
    #[inline] pub fn i64_ge_s(&mut self) { self.code.push(0x59); }
    #[inline] pub fn i64_ge_u(&mut self) { self.code.push(0x5A); }

    // ---- f32 comparisons ----
    #[inline] pub fn f32_eq(&mut self) { self.code.push(0x5B); }
    #[inline] pub fn f32_ne(&mut self) { self.code.push(0x5C); }
    #[inline] pub fn f32_lt(&mut self) { self.code.push(0x5D); }
    #[inline] pub fn f32_gt(&mut self) { self.code.push(0x5E); }
    #[inline] pub fn f32_le(&mut self) { self.code.push(0x5F); }
    #[inline] pub fn f32_ge(&mut self) { self.code.push(0x60); }

    // ---- f64 comparisons ----
    #[inline] pub fn f64_eq(&mut self) { self.code.push(0x61); }
    #[inline] pub fn f64_ne(&mut self) { self.code.push(0x62); }
    #[inline] pub fn f64_lt(&mut self) { self.code.push(0x63); }
    #[inline] pub fn f64_gt(&mut self) { self.code.push(0x64); }
    #[inline] pub fn f64_le(&mut self) { self.code.push(0x65); }
    #[inline] pub fn f64_ge(&mut self) { self.code.push(0x66); }

    // ---- i32 arithmetic & bitwise ----
    #[inline] pub fn i32_clz(&mut self) { self.code.push(0x67); }
    #[inline] pub fn i32_add(&mut self) { self.code.push(0x6A); }
    #[inline] pub fn i32_sub(&mut self) { self.code.push(0x6B); }
    #[inline] pub fn i32_mul(&mut self) { self.code.push(0x6C); }
    #[inline] pub fn i32_div_s(&mut self) { self.code.push(0x6D); }
    #[inline] pub fn i32_div_u(&mut self) { self.code.push(0x6E); }
    #[inline] pub fn i32_and(&mut self) { self.code.push(0x71); }
    #[inline] pub fn i32_or(&mut self) { self.code.push(0x72); }
    #[inline] pub fn i32_xor(&mut self) { self.code.push(0x73); }
    #[inline] pub fn i32_shl(&mut self) { self.code.push(0x74); }
    #[inline] pub fn i32_shr_s(&mut self) { self.code.push(0x75); }
    #[inline] pub fn i32_shr_u(&mut self) { self.code.push(0x76); }
    #[inline] pub fn i32_rotr(&mut self) { self.code.push(0x78); }

    // ---- i64 arithmetic & bitwise ----
    #[inline] pub fn i64_clz(&mut self) { self.code.push(0x79); }
    #[inline] pub fn i64_add(&mut self) { self.code.push(0x7C); }
    #[inline] pub fn i64_sub(&mut self) { self.code.push(0x7D); }
    #[inline] pub fn i64_mul(&mut self) { self.code.push(0x7E); }
    #[inline] pub fn i64_div_s(&mut self) { self.code.push(0x7F); }
    #[inline] pub fn i64_div_u(&mut self) { self.code.push(0x80); }
    #[inline] pub fn i64_and(&mut self) { self.code.push(0x83); }
    #[inline] pub fn i64_or(&mut self) { self.code.push(0x84); }
    #[inline] pub fn i64_xor(&mut self) { self.code.push(0x85); }
    #[inline] pub fn i64_shl(&mut self) { self.code.push(0x86); }
    #[inline] pub fn i64_shr_s(&mut self) { self.code.push(0x87); }
    #[inline] pub fn i64_shr_u(&mut self) { self.code.push(0x88); }
    #[inline] pub fn i64_rotr(&mut self) { self.code.push(0x8A); }

    // ---- f32 ops ----
    #[inline] pub fn f32_abs(&mut self) { self.code.push(0x8B); }
    #[inline] pub fn f32_neg(&mut self) { self.code.push(0x8C); }
    #[inline] pub fn f32_ceil(&mut self) { self.code.push(0x8D); }
    #[inline] pub fn f32_floor(&mut self) { self.code.push(0x8E); }
    #[inline] pub fn f32_trunc(&mut self) { self.code.push(0x8F); }
    #[inline] pub fn f32_nearest(&mut self) { self.code.push(0x90); }
    #[inline] pub fn f32_sqrt(&mut self) { self.code.push(0x91); }
    #[inline] pub fn f32_add(&mut self) { self.code.push(0x92); }
    #[inline] pub fn f32_sub(&mut self) { self.code.push(0x93); }
    #[inline] pub fn f32_mul(&mut self) { self.code.push(0x94); }
    #[inline] pub fn f32_div(&mut self) { self.code.push(0x95); }
    #[inline] pub fn f32_min(&mut self) { self.code.push(0x96); }
    #[inline] pub fn f32_max(&mut self) { self.code.push(0x97); }

    // ---- f64 ops ----
    #[inline] pub fn f64_abs(&mut self) { self.code.push(0x99); }
    #[inline] pub fn f64_neg(&mut self) { self.code.push(0x9A); }
    #[inline] pub fn f64_ceil(&mut self) { self.code.push(0x9B); }
    #[inline] pub fn f64_floor(&mut self) { self.code.push(0x9C); }
    #[inline] pub fn f64_trunc(&mut self) { self.code.push(0x9D); }
    #[inline] pub fn f64_nearest(&mut self) { self.code.push(0x9E); }
    #[inline] pub fn f64_sqrt(&mut self) { self.code.push(0x9F); }
    #[inline] pub fn f64_add(&mut self) { self.code.push(0xA0); }
    #[inline] pub fn f64_sub(&mut self) { self.code.push(0xA1); }
    #[inline] pub fn f64_mul(&mut self) { self.code.push(0xA2); }
    #[inline] pub fn f64_div(&mut self) { self.code.push(0xA3); }
    #[inline] pub fn f64_min(&mut self) { self.code.push(0xA4); }
    #[inline] pub fn f64_max(&mut self) { self.code.push(0xA5); }

    // ---- Conversions & reinterprets ----
    #[inline] pub fn i32_wrap_i64(&mut self) { self.code.push(0xA7); }
    #[inline] pub fn i64_extend_i32_s(&mut self) { self.code.push(0xAC); }
    #[inline] pub fn i64_extend_i32_u(&mut self) { self.code.push(0xAD); }
    #[inline] pub fn f32_convert_i32_s(&mut self) { self.code.push(0xB2); }
    #[inline] pub fn f32_convert_i32_u(&mut self) { self.code.push(0xB3); }
    #[inline] pub fn f32_convert_i64_s(&mut self) { self.code.push(0xB4); }
    #[inline] pub fn f32_convert_i64_u(&mut self) { self.code.push(0xB5); }
    #[inline] pub fn f32_demote_f64(&mut self) { self.code.push(0xB6); }
    #[inline] pub fn f64_convert_i32_s(&mut self) { self.code.push(0xB7); }
    #[inline] pub fn f64_convert_i32_u(&mut self) { self.code.push(0xB8); }
    #[inline] pub fn f64_convert_i64_s(&mut self) { self.code.push(0xB9); }
    #[inline] pub fn f64_convert_i64_u(&mut self) { self.code.push(0xBA); }
    #[inline] pub fn f64_promote_f32(&mut self) { self.code.push(0xBB); }
    #[inline] pub fn i64_reinterpret_f64(&mut self) { self.code.push(0xBD); }
    #[inline] pub fn f64_reinterpret_i64(&mut self) { self.code.push(0xBF); }

    // ---- Sign-extension ops (0xC0..0xC4) ----
    #[inline] pub fn i32_extend8_s(&mut self) { self.code.push(0xC0); }
    #[inline] pub fn i32_extend16_s(&mut self) { self.code.push(0xC1); }
    #[inline] pub fn i64_extend8_s(&mut self) { self.code.push(0xC2); }
    #[inline] pub fn i64_extend16_s(&mut self) { self.code.push(0xC3); }
    #[inline] pub fn i64_extend32_s(&mut self) { self.code.push(0xC4); }

    // ---- Saturating float-to-int truncations (0xFC 0..7) ----
    #[inline]
    fn fc_op(&mut self, op: u32) {
        self.code.push(0xFC);
        write_u32_leb(&mut self.code, op);
    }
    #[inline] pub fn i32_trunc_sat_f32_s(&mut self) { self.fc_op(0); }
    #[inline] pub fn i32_trunc_sat_f32_u(&mut self) { self.fc_op(1); }
    #[inline] pub fn i32_trunc_sat_f64_s(&mut self) { self.fc_op(2); }
    #[inline] pub fn i32_trunc_sat_f64_u(&mut self) { self.fc_op(3); }
    #[inline] pub fn i64_trunc_sat_f32_s(&mut self) { self.fc_op(4); }
    #[inline] pub fn i64_trunc_sat_f32_u(&mut self) { self.fc_op(5); }
    #[inline] pub fn i64_trunc_sat_f64_s(&mut self) { self.fc_op(6); }
    #[inline] pub fn i64_trunc_sat_f64_u(&mut self) { self.fc_op(7); }

    // ---- Wide arithmetic (0xFC 0x15..0x16) ----
    #[inline] pub fn i64_mul_wide_s(&mut self) { self.fc_op(0x15); }
    #[inline] pub fn i64_mul_wide_u(&mut self) { self.fc_op(0x16); }

    // ---- SIMD128 (0xFD + uleb128 opcode) ----
    #[inline]
    pub fn simd_op(&mut self, op: u32) {
        self.code.push(0xFD);
        write_u32_leb(&mut self.code, op);
    }
    #[inline]
    fn simd_memop(&mut self, op: u32, align: u32, offset: u32) {
        self.simd_op(op);
        write_u32_leb(&mut self.code, align);
        write_u32_leb(&mut self.code, offset);
    }
    #[inline]
    pub fn v128_load(&mut self, align: u32, offset: u32) {
        self.simd_memop(0x00, align, offset);
    }
    #[inline]
    pub fn v128_load32_zero(&mut self, align: u32, offset: u32) {
        self.simd_memop(0x5C, align, offset);
    }
    #[inline]
    pub fn v128_load64_zero(&mut self, align: u32, offset: u32) {
        self.simd_memop(0x5D, align, offset);
    }
    #[inline]
    pub fn v128_store(&mut self, align: u32, offset: u32) {
        self.simd_memop(0x0B, align, offset);
    }
    #[inline]
    pub fn v128_const(&mut self, val: u128) {
        self.simd_op(0x0C);
        self.code.extend_from_slice(&val.to_le_bytes());
    }
    #[inline]
    pub fn i8x16_shuffle(&mut self, lanes: [u8; 16]) {
        self.simd_op(0x0D);
        self.code.extend_from_slice(&lanes);
    }
    #[inline] pub fn i8x16_swizzle(&mut self) { self.simd_op(0x0E); }
    #[inline] pub fn i8x16_splat(&mut self) { self.simd_op(0x0F); }
    #[inline] pub fn i16x8_splat(&mut self) { self.simd_op(0x10); }
    #[inline] pub fn i32x4_splat(&mut self) { self.simd_op(0x11); }
    #[inline] pub fn i64x2_splat(&mut self) { self.simd_op(0x12); }
    #[inline] pub fn f32x4_splat(&mut self) { self.simd_op(0x13); }
    #[inline] pub fn f64x2_splat(&mut self) { self.simd_op(0x14); }

    #[inline] pub fn i8x16_extract_lane_s(&mut self, lane: u8) { self.simd_op(0x15); self.code.push(lane); }
    #[inline] pub fn i8x16_extract_lane_u(&mut self, lane: u8) { self.simd_op(0x16); self.code.push(lane); }
    #[inline] pub fn i8x16_replace_lane(&mut self, lane: u8) { self.simd_op(0x17); self.code.push(lane); }
    #[inline] pub fn i16x8_extract_lane_s(&mut self, lane: u8) { self.simd_op(0x18); self.code.push(lane); }
    #[inline] pub fn i16x8_extract_lane_u(&mut self, lane: u8) { self.simd_op(0x19); self.code.push(lane); }
    #[inline] pub fn i16x8_replace_lane(&mut self, lane: u8) { self.simd_op(0x1A); self.code.push(lane); }
    #[inline] pub fn i32x4_extract_lane(&mut self, lane: u8) { self.simd_op(0x1B); self.code.push(lane); }
    #[inline] pub fn i32x4_replace_lane(&mut self, lane: u8) { self.simd_op(0x1C); self.code.push(lane); }
    #[inline] pub fn i64x2_extract_lane(&mut self, lane: u8) { self.simd_op(0x1D); self.code.push(lane); }
    #[inline] pub fn i64x2_replace_lane(&mut self, lane: u8) { self.simd_op(0x1E); self.code.push(lane); }
    #[inline] pub fn f32x4_extract_lane(&mut self, lane: u8) { self.simd_op(0x1F); self.code.push(lane); }
    #[inline] pub fn f32x4_replace_lane(&mut self, lane: u8) { self.simd_op(0x20); self.code.push(lane); }
    #[inline] pub fn f64x2_extract_lane(&mut self, lane: u8) { self.simd_op(0x21); self.code.push(lane); }
    #[inline] pub fn f64x2_replace_lane(&mut self, lane: u8) { self.simd_op(0x22); self.code.push(lane); }

    // SIMD comparisons
    #[inline] pub fn i8x16_eq(&mut self) { self.simd_op(0x23); }
    #[inline] pub fn i8x16_ne(&mut self) { self.simd_op(0x24); }
    #[inline] pub fn i8x16_lt_s(&mut self) { self.simd_op(0x25); }
    #[inline] pub fn i8x16_lt_u(&mut self) { self.simd_op(0x26); }
    #[inline] pub fn i8x16_gt_s(&mut self) { self.simd_op(0x27); }
    #[inline] pub fn i8x16_gt_u(&mut self) { self.simd_op(0x28); }
    #[inline] pub fn i8x16_le_s(&mut self) { self.simd_op(0x29); }
    #[inline] pub fn i8x16_ge_s(&mut self) { self.simd_op(0x2B); }
    #[inline] pub fn i8x16_ge_u(&mut self) { self.simd_op(0x2C); }

    #[inline] pub fn i16x8_eq(&mut self) { self.simd_op(0x2D); }
    #[inline] pub fn i16x8_ne(&mut self) { self.simd_op(0x2E); }
    #[inline] pub fn i16x8_lt_s(&mut self) { self.simd_op(0x2F); }
    #[inline] pub fn i16x8_lt_u(&mut self) { self.simd_op(0x30); }
    #[inline] pub fn i16x8_gt_s(&mut self) { self.simd_op(0x31); }
    #[inline] pub fn i16x8_gt_u(&mut self) { self.simd_op(0x32); }
    #[inline] pub fn i16x8_le_s(&mut self) { self.simd_op(0x33); }
    #[inline] pub fn i16x8_ge_s(&mut self) { self.simd_op(0x35); }
    #[inline] pub fn i16x8_ge_u(&mut self) { self.simd_op(0x36); }

    #[inline] pub fn i32x4_eq(&mut self) { self.simd_op(0x37); }
    #[inline] pub fn i32x4_ne(&mut self) { self.simd_op(0x38); }
    #[inline] pub fn i32x4_lt_s(&mut self) { self.simd_op(0x39); }
    #[inline] pub fn i32x4_lt_u(&mut self) { self.simd_op(0x3A); }
    #[inline] pub fn i32x4_gt_s(&mut self) { self.simd_op(0x3B); }
    #[inline] pub fn i32x4_gt_u(&mut self) { self.simd_op(0x3C); }
    #[inline] pub fn i32x4_le_s(&mut self) { self.simd_op(0x3D); }
    #[inline] pub fn i32x4_ge_s(&mut self) { self.simd_op(0x3F); }
    #[inline] pub fn i32x4_ge_u(&mut self) { self.simd_op(0x40); }

    #[inline] pub fn i64x2_eq(&mut self) { self.simd_op(0xD6); }
    #[inline] pub fn i64x2_ne(&mut self) { self.simd_op(0xD7); }
    #[inline] pub fn i64x2_lt_s(&mut self) { self.simd_op(0xD8); }
    #[inline] pub fn i64x2_gt_s(&mut self) { self.simd_op(0xD9); }
    #[inline] pub fn i64x2_le_s(&mut self) { self.simd_op(0xDA); }
    #[inline] pub fn i64x2_ge_s(&mut self) { self.simd_op(0xDB); }

    #[inline] pub fn f32x4_eq(&mut self) { self.simd_op(0x41); }
    #[inline] pub fn f32x4_lt(&mut self) { self.simd_op(0x43); }
    #[inline] pub fn f32x4_gt(&mut self) { self.simd_op(0x44); }
    #[inline] pub fn f32x4_le(&mut self) { self.simd_op(0x45); }
    #[inline] pub fn f32x4_ge(&mut self) { self.simd_op(0x46); }

    #[inline] pub fn f64x2_eq(&mut self) { self.simd_op(0x47); }
    #[inline] pub fn f64x2_lt(&mut self) { self.simd_op(0x49); }
    #[inline] pub fn f64x2_gt(&mut self) { self.simd_op(0x4A); }
    #[inline] pub fn f64x2_le(&mut self) { self.simd_op(0x4B); }
    #[inline] pub fn f64x2_ge(&mut self) { self.simd_op(0x4C); }

    // SIMD bitwise
    #[inline] pub fn v128_not(&mut self) { self.simd_op(0x4D); }
    #[inline] pub fn v128_and(&mut self) { self.simd_op(0x4E); }
    #[inline] pub fn v128_andnot(&mut self) { self.simd_op(0x4F); }
    #[inline] pub fn v128_or(&mut self) { self.simd_op(0x50); }
    #[inline] pub fn v128_xor(&mut self) { self.simd_op(0x51); }
    #[inline] pub fn v128_bitselect(&mut self) { self.simd_op(0x52); }
    #[inline] pub fn v128_any_true(&mut self) { self.simd_op(0x53); }

    // SIMD integer lanes
    #[inline] pub fn i8x16_abs(&mut self) { self.simd_op(0x60); }
    #[inline] pub fn i8x16_neg(&mut self) { self.simd_op(0x61); }
    #[inline] pub fn i8x16_popcnt(&mut self) { self.simd_op(0x62); }
    #[inline] pub fn i8x16_narrow_i16x8_s(&mut self) { self.simd_op(0x65); }
    #[inline] pub fn i8x16_narrow_i16x8_u(&mut self) { self.simd_op(0x66); }
    #[inline] pub fn f32x4_ceil(&mut self) { self.simd_op(0x67); }
    #[inline] pub fn f32x4_floor(&mut self) { self.simd_op(0x68); }
    #[inline] pub fn f32x4_trunc(&mut self) { self.simd_op(0x69); }
    #[inline] pub fn f32x4_nearest(&mut self) { self.simd_op(0x6A); }
    #[inline] pub fn i8x16_shl(&mut self) { self.simd_op(0x6B); }
    #[inline] pub fn i8x16_shr_s(&mut self) { self.simd_op(0x6C); }
    #[inline] pub fn i8x16_shr_u(&mut self) { self.simd_op(0x6D); }
    #[inline] pub fn i8x16_add(&mut self) { self.simd_op(0x6E); }
    #[inline] pub fn i8x16_add_sat_s(&mut self) { self.simd_op(0x6F); }
    #[inline] pub fn i8x16_add_sat_u(&mut self) { self.simd_op(0x70); }
    #[inline] pub fn i8x16_sub(&mut self) { self.simd_op(0x71); }
    #[inline] pub fn i8x16_sub_sat_s(&mut self) { self.simd_op(0x72); }
    #[inline] pub fn i8x16_sub_sat_u(&mut self) { self.simd_op(0x73); }
    #[inline] pub fn f64x2_ceil(&mut self) { self.simd_op(0x74); }
    #[inline] pub fn f64x2_floor(&mut self) { self.simd_op(0x75); }
    #[inline] pub fn i8x16_min_s(&mut self) { self.simd_op(0x76); }
    #[inline] pub fn i8x16_min_u(&mut self) { self.simd_op(0x77); }
    #[inline] pub fn i8x16_max_s(&mut self) { self.simd_op(0x78); }
    #[inline] pub fn i8x16_max_u(&mut self) { self.simd_op(0x79); }
    #[inline] pub fn f64x2_trunc(&mut self) { self.simd_op(0x7A); }
    #[inline] pub fn i8x16_avgr_u(&mut self) { self.simd_op(0x7B); }

    #[inline] pub fn i16x8_extadd_pairwise_i8x16_s(&mut self) { self.simd_op(0x7C); }
    #[inline] pub fn i16x8_extadd_pairwise_i8x16_u(&mut self) { self.simd_op(0x7D); }
    #[inline] pub fn i32x4_extadd_pairwise_i16x8_s(&mut self) { self.simd_op(0x7E); }
    #[inline] pub fn i32x4_extadd_pairwise_i16x8_u(&mut self) { self.simd_op(0x7F); }

    #[inline] pub fn i16x8_abs(&mut self) { self.simd_op(0x80); }
    #[inline] pub fn i16x8_neg(&mut self) { self.simd_op(0x81); }
    #[inline] pub fn i16x8_q15mulr_sat_s(&mut self) { self.simd_op(0x82); }
    #[inline] pub fn i16x8_narrow_i32x4_s(&mut self) { self.simd_op(0x85); }
    #[inline] pub fn i16x8_narrow_i32x4_u(&mut self) { self.simd_op(0x86); }
    #[inline] pub fn i16x8_extend_low_i8x16_s(&mut self) { self.simd_op(0x87); }
    #[inline] pub fn i16x8_extend_high_i8x16_s(&mut self) { self.simd_op(0x88); }
    #[inline] pub fn i16x8_extend_low_i8x16_u(&mut self) { self.simd_op(0x89); }
    #[inline] pub fn i16x8_extend_high_i8x16_u(&mut self) { self.simd_op(0x8A); }
    #[inline] pub fn i16x8_shl(&mut self) { self.simd_op(0x8B); }
    #[inline] pub fn i16x8_shr_s(&mut self) { self.simd_op(0x8C); }
    #[inline] pub fn i16x8_shr_u(&mut self) { self.simd_op(0x8D); }
    #[inline] pub fn i16x8_add(&mut self) { self.simd_op(0x8E); }
    #[inline] pub fn i16x8_add_sat_s(&mut self) { self.simd_op(0x8F); }
    #[inline] pub fn i16x8_add_sat_u(&mut self) { self.simd_op(0x90); }
    #[inline] pub fn i16x8_sub(&mut self) { self.simd_op(0x91); }
    #[inline] pub fn i16x8_sub_sat_s(&mut self) { self.simd_op(0x92); }
    #[inline] pub fn i16x8_sub_sat_u(&mut self) { self.simd_op(0x93); }
    #[inline] pub fn f64x2_nearest(&mut self) { self.simd_op(0x94); }
    #[inline] pub fn i16x8_mul(&mut self) { self.simd_op(0x95); }
    #[inline] pub fn i16x8_min_s(&mut self) { self.simd_op(0x96); }
    #[inline] pub fn i16x8_min_u(&mut self) { self.simd_op(0x97); }
    #[inline] pub fn i16x8_max_s(&mut self) { self.simd_op(0x98); }
    #[inline] pub fn i16x8_max_u(&mut self) { self.simd_op(0x99); }
    #[inline] pub fn i16x8_avgr_u(&mut self) { self.simd_op(0x9B); }
    #[inline] pub fn i16x8_extmul_low_i8x16_s(&mut self) { self.simd_op(0x9C); }
    #[inline] pub fn i16x8_extmul_high_i8x16_s(&mut self) { self.simd_op(0x9D); }
    #[inline] pub fn i16x8_extmul_low_i8x16_u(&mut self) { self.simd_op(0x9E); }
    #[inline] pub fn i16x8_extmul_high_i8x16_u(&mut self) { self.simd_op(0x9F); }

    #[inline] pub fn i32x4_abs(&mut self) { self.simd_op(0xA0); }
    #[inline] pub fn i32x4_neg(&mut self) { self.simd_op(0xA1); }
    #[inline] pub fn i32x4_extend_low_i16x8_s(&mut self) { self.simd_op(0xA7); }
    #[inline] pub fn i32x4_extend_high_i16x8_s(&mut self) { self.simd_op(0xA8); }
    #[inline] pub fn i32x4_extend_low_i16x8_u(&mut self) { self.simd_op(0xA9); }
    #[inline] pub fn i32x4_extend_high_i16x8_u(&mut self) { self.simd_op(0xAA); }
    #[inline] pub fn i32x4_shl(&mut self) { self.simd_op(0xAB); }
    #[inline] pub fn i32x4_shr_s(&mut self) { self.simd_op(0xAC); }
    #[inline] pub fn i32x4_shr_u(&mut self) { self.simd_op(0xAD); }
    #[inline] pub fn i32x4_add(&mut self) { self.simd_op(0xAE); }
    #[inline] pub fn i32x4_sub(&mut self) { self.simd_op(0xB1); }
    #[inline] pub fn i32x4_mul(&mut self) { self.simd_op(0xB5); }
    #[inline] pub fn i32x4_min_s(&mut self) { self.simd_op(0xB6); }
    #[inline] pub fn i32x4_min_u(&mut self) { self.simd_op(0xB7); }
    #[inline] pub fn i32x4_max_s(&mut self) { self.simd_op(0xB8); }
    #[inline] pub fn i32x4_max_u(&mut self) { self.simd_op(0xB9); }
    #[inline] pub fn i32x4_extmul_low_i16x8_s(&mut self) { self.simd_op(0xBC); }
    #[inline] pub fn i32x4_extmul_high_i16x8_s(&mut self) { self.simd_op(0xBD); }
    #[inline] pub fn i32x4_extmul_low_i16x8_u(&mut self) { self.simd_op(0xBE); }
    #[inline] pub fn i32x4_extmul_high_i16x8_u(&mut self) { self.simd_op(0xBF); }

    #[inline] pub fn i64x2_extend_low_i32x4_s(&mut self) { self.simd_op(0xC7); }
    #[inline] pub fn i64x2_extend_high_i32x4_s(&mut self) { self.simd_op(0xC8); }
    #[inline] pub fn i64x2_extend_low_i32x4_u(&mut self) { self.simd_op(0xC9); }
    #[inline] pub fn i64x2_extend_high_i32x4_u(&mut self) { self.simd_op(0xCA); }

    #[inline] pub fn i64x2_abs(&mut self) { self.simd_op(0xC0); }
    #[inline] pub fn i64x2_neg(&mut self) { self.simd_op(0xC1); }
    #[inline] pub fn i64x2_shl(&mut self) { self.simd_op(0xCB); }
    #[inline] pub fn i64x2_shr_s(&mut self) { self.simd_op(0xCC); }
    #[inline] pub fn i64x2_shr_u(&mut self) { self.simd_op(0xCD); }
    #[inline] pub fn i64x2_add(&mut self) { self.simd_op(0xCE); }
    #[inline] pub fn i64x2_sub(&mut self) { self.simd_op(0xD1); }
    #[inline] pub fn i64x2_mul(&mut self) { self.simd_op(0xD5); }
    #[inline] pub fn i64x2_extmul_low_i32x4_s(&mut self) { self.simd_op(0xDC); }
    #[inline] pub fn i64x2_extmul_high_i32x4_s(&mut self) { self.simd_op(0xDD); }
    #[inline] pub fn i64x2_extmul_low_i32x4_u(&mut self) { self.simd_op(0xDE); }
    #[inline] pub fn i64x2_extmul_high_i32x4_u(&mut self) { self.simd_op(0xDF); }

    // SIMD float lanes
    #[inline] pub fn f32x4_abs(&mut self) { self.simd_op(0xE0); }
    #[inline] pub fn f32x4_neg(&mut self) { self.simd_op(0xE1); }
    #[inline] pub fn f32x4_sqrt(&mut self) { self.simd_op(0xE3); }
    #[inline] pub fn f32x4_add(&mut self) { self.simd_op(0xE4); }
    #[inline] pub fn f32x4_sub(&mut self) { self.simd_op(0xE5); }
    #[inline] pub fn f32x4_mul(&mut self) { self.simd_op(0xE6); }
    #[inline] pub fn f32x4_div(&mut self) { self.simd_op(0xE7); }
    #[inline] pub fn f32x4_min(&mut self) { self.simd_op(0xE8); }
    #[inline] pub fn f32x4_max(&mut self) { self.simd_op(0xE9); }

    #[inline] pub fn f64x2_abs(&mut self) { self.simd_op(0xEC); }
    #[inline] pub fn f64x2_neg(&mut self) { self.simd_op(0xED); }
    #[inline] pub fn f64x2_sqrt(&mut self) { self.simd_op(0xEF); }
    #[inline] pub fn f64x2_add(&mut self) { self.simd_op(0xF0); }
    #[inline] pub fn f64x2_sub(&mut self) { self.simd_op(0xF1); }
    #[inline] pub fn f64x2_mul(&mut self) { self.simd_op(0xF2); }
    #[inline] pub fn f64x2_div(&mut self) { self.simd_op(0xF3); }
    #[inline] pub fn f64x2_min(&mut self) { self.simd_op(0xF4); }
    #[inline] pub fn f64x2_max(&mut self) { self.simd_op(0xF5); }
    #[inline] pub fn i32x4_trunc_sat_f32x4_s(&mut self) { self.simd_op(0xF8); }
    #[inline] pub fn i32x4_trunc_sat_f32x4_u(&mut self) { self.simd_op(0xF9); }
    #[inline] pub fn f32x4_convert_i32x4_s(&mut self) { self.simd_op(0xFA); }
    #[inline] pub fn f32x4_convert_i32x4_u(&mut self) { self.simd_op(0xFB); }
    #[inline] pub fn f32x4_demote_f64x2_zero(&mut self) { self.simd_op(0x5E); }
    #[inline] pub fn f64x2_promote_low_f32x4(&mut self) { self.simd_op(0x5F); }

    // Relaxed SIMD FMA (`0xFD` + ULEB128 `0x105..0x108`)
    #[inline] pub fn f32x4_relaxed_madd(&mut self) { self.simd_op(0x105); }
    #[inline] pub fn f32x4_relaxed_nmadd(&mut self) { self.simd_op(0x106); }
    #[inline] pub fn f64x2_relaxed_madd(&mut self) { self.simd_op(0x107); }
    #[inline] pub fn f64x2_relaxed_nmadd(&mut self) { self.simd_op(0x108); }

    // ---- WebAssembly Threads / Atomics (`0xFE` prefix) ----
    #[inline]
    pub fn atomic_fence(&mut self) {
        self.code.push(0xFE);
        self.code.push(0x03);
        self.code.push(0x00);
    }
    #[inline]
    fn atomic_mem(&mut self, subop: u32, align: u32, offset: u32) {
        self.code.push(0xFE);
        write_u32_leb(&mut self.code, subop);
        write_u32_leb(&mut self.code, align);
        write_u32_leb(&mut self.code, offset);
    }
    #[inline] pub fn memory_atomic_notify(&mut self, offset: u32) { self.atomic_mem(0x00, 2, offset); }
    #[inline] pub fn i32_atomic_load(&mut self, offset: u32) { self.atomic_mem(0x10, 2, offset); }
    #[inline] pub fn i64_atomic_load(&mut self, offset: u32) { self.atomic_mem(0x11, 3, offset); }
    #[inline] pub fn i32_atomic_load8_u(&mut self, offset: u32) { self.atomic_mem(0x12, 0, offset); }
    #[inline] pub fn i32_atomic_load16_u(&mut self, offset: u32) { self.atomic_mem(0x13, 1, offset); }
    #[inline] pub fn i32_atomic_store(&mut self, offset: u32) { self.atomic_mem(0x17, 2, offset); }
    #[inline] pub fn i64_atomic_store(&mut self, offset: u32) { self.atomic_mem(0x18, 3, offset); }
    #[inline] pub fn i32_atomic_store8(&mut self, offset: u32) { self.atomic_mem(0x19, 0, offset); }
    #[inline] pub fn i32_atomic_store16(&mut self, offset: u32) { self.atomic_mem(0x1A, 1, offset); }
    #[inline] pub fn i32_atomic_rmw_add(&mut self, offset: u32) { self.atomic_mem(0x1E, 2, offset); }
    #[inline] pub fn i64_atomic_rmw_add(&mut self, offset: u32) { self.atomic_mem(0x1F, 3, offset); }
    #[inline] pub fn i32_atomic_rmw8_add_u(&mut self, offset: u32) { self.atomic_mem(0x20, 0, offset); }
    #[inline] pub fn i32_atomic_rmw16_add_u(&mut self, offset: u32) { self.atomic_mem(0x21, 1, offset); }
    #[inline] pub fn i32_atomic_rmw_and(&mut self, offset: u32) { self.atomic_mem(0x2C, 2, offset); }
    #[inline] pub fn i64_atomic_rmw_and(&mut self, offset: u32) { self.atomic_mem(0x2D, 3, offset); }
    #[inline] pub fn i32_atomic_rmw8_and_u(&mut self, offset: u32) { self.atomic_mem(0x2E, 0, offset); }
    #[inline] pub fn i32_atomic_rmw16_and_u(&mut self, offset: u32) { self.atomic_mem(0x2F, 1, offset); }
    #[inline] pub fn i32_atomic_rmw_or(&mut self, offset: u32) { self.atomic_mem(0x33, 2, offset); }
    #[inline] pub fn i64_atomic_rmw_or(&mut self, offset: u32) { self.atomic_mem(0x34, 3, offset); }
    #[inline] pub fn i32_atomic_rmw8_or_u(&mut self, offset: u32) { self.atomic_mem(0x35, 0, offset); }
    #[inline] pub fn i32_atomic_rmw16_or_u(&mut self, offset: u32) { self.atomic_mem(0x36, 1, offset); }
    #[inline] pub fn i32_atomic_rmw_xor(&mut self, offset: u32) { self.atomic_mem(0x3A, 2, offset); }
    #[inline] pub fn i64_atomic_rmw_xor(&mut self, offset: u32) { self.atomic_mem(0x3B, 3, offset); }
    #[inline] pub fn i32_atomic_rmw8_xor_u(&mut self, offset: u32) { self.atomic_mem(0x3C, 0, offset); }
    #[inline] pub fn i32_atomic_rmw16_xor_u(&mut self, offset: u32) { self.atomic_mem(0x3D, 1, offset); }
    #[inline] pub fn i32_atomic_rmw_xchg(&mut self, offset: u32) { self.atomic_mem(0x41, 2, offset); }
    #[inline] pub fn i64_atomic_rmw_xchg(&mut self, offset: u32) { self.atomic_mem(0x42, 3, offset); }
    #[inline] pub fn i32_atomic_rmw8_xchg_u(&mut self, offset: u32) { self.atomic_mem(0x43, 0, offset); }
    #[inline] pub fn i32_atomic_rmw16_xchg_u(&mut self, offset: u32) { self.atomic_mem(0x44, 1, offset); }
    #[inline] pub fn i32_atomic_rmw_cmpxchg(&mut self, offset: u32) { self.atomic_mem(0x48, 2, offset); }
    #[inline] pub fn i64_atomic_rmw_cmpxchg(&mut self, offset: u32) { self.atomic_mem(0x49, 3, offset); }
    #[inline] pub fn i32_atomic_rmw8_cmpxchg_u(&mut self, offset: u32) { self.atomic_mem(0x4A, 0, offset); }
    #[inline] pub fn i32_atomic_rmw16_cmpxchg_u(&mut self, offset: u32) { self.atomic_mem(0x4B, 1, offset); }
}

/// Complete WebAssembly binary module builder.
pub struct ModuleBuilder {
    types: Vec<FuncType>,
    imports: Vec<ImportEntry>,
    func_type_indices: Vec<u32>,
    globals: Vec<GlobalDef>,
    exports: Vec<ExportEntry>,
    bodies: Vec<Vec<u8>>,
    func_branch_hints: Vec<(u32, Vec<(u32, u8)>)>,
    imported_func_count: u32,
}

impl Default for ModuleBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl ModuleBuilder {
    pub fn new() -> Self {
        Self {
            types: Vec::new(),
            imports: Vec::new(),
            func_type_indices: Vec::new(),
            globals: Vec::new(),
            exports: Vec::new(),
            bodies: Vec::new(),
            func_branch_hints: Vec::new(),
            imported_func_count: 0,
        }
    }

    pub fn add_type(&mut self, params: &[ValType], results: &[ValType]) -> u32 {
        let ft = FuncType {
            params: params.to_vec(),
            results: results.to_vec(),
        };
        if let Some(pos) = self.types.iter().position(|t| *t == ft) {
            return pos as u32;
        }
        let idx = self.types.len() as u32;
        self.types.push(ft);
        idx
    }

    pub fn import_func(&mut self, module: &'static str, name: &'static str, type_idx: u32) -> u32 {
        let idx = self.imported_func_count;
        self.imported_func_count += 1;
        self.imports.push(ImportEntry {
            module,
            name,
            desc: ImportDesc::Func(type_idx),
        });
        idx
    }

    pub fn import_memory(&mut self, module: &'static str, name: &'static str, min: u32, max: Option<u32>) {
        self.imports.push(ImportEntry {
            module,
            name,
            desc: ImportDesc::Memory {
                min: u64::from(min),
                max: max.map(u64::from),
                shared: false,
                memory64: false,
            },
        });
    }

    pub fn import_memory_shared(&mut self, module: &'static str, name: &'static str, min: u32, max: u32) {
        self.imports.push(ImportEntry {
            module,
            name,
            desc: ImportDesc::Memory {
                min: u64::from(min),
                max: Some(u64::from(max)),
                shared: true,
                memory64: false,
            },
        });
    }

    pub fn import_memory64(
        &mut self,
        module: &'static str,
        name: &'static str,
        min: u64,
        max: Option<u64>,
    ) {
        self.imports.push(ImportEntry {
            module,
            name,
            desc: ImportDesc::Memory {
                min,
                max,
                shared: false,
                memory64: true,
            },
        });
    }

    pub fn import_memory64_shared(
        &mut self,
        module: &'static str,
        name: &'static str,
        min: u64,
        max: u64,
    ) {
        self.imports.push(ImportEntry {
            module,
            name,
            desc: ImportDesc::Memory {
                min,
                max: Some(max),
                shared: true,
                memory64: true,
            },
        });
    }

    pub fn import_table(
        &mut self,
        module: &'static str,
        name: &'static str,
        elem: ValType,
        min: u32,
        max: Option<u32>,
    ) {
        self.imports.push(ImportEntry {
            module,
            name,
            desc: ImportDesc::Table {
                elem,
                min: u64::from(min),
                max: max.map(u64::from),
                table64: false,
            },
        });
    }

    pub fn import_table64(
        &mut self,
        module: &'static str,
        name: &'static str,
        elem: ValType,
        min: u64,
        max: Option<u64>,
    ) {
        self.imports.push(ImportEntry {
            module,
            name,
            desc: ImportDesc::Table {
                elem,
                min,
                max,
                table64: true,
            },
        });
    }

    pub fn add_global_i32(&mut self, mutable: bool, init: i32) -> u32 {
        let idx = self.globals.len() as u32;
        let mut init_bytes = Vec::with_capacity(8);
        init_bytes.push(0x41);
        write_i32_leb(&mut init_bytes, init);
        init_bytes.push(0x0B);
        self.globals.push(GlobalDef {
            val_type: ValType::I32,
            mutable,
            init_bytes,
        });
        idx
    }

    pub fn add_global_i64(&mut self, mutable: bool, init: i64) -> u32 {
        let idx = self.globals.len() as u32;
        let mut init_bytes = Vec::with_capacity(12);
        init_bytes.push(0x42);
        write_i64_leb(&mut init_bytes, init);
        init_bytes.push(0x0B);
        self.globals.push(GlobalDef {
            val_type: ValType::I64,
            mutable,
            init_bytes,
        });
        idx
    }

    pub fn add_func(&mut self, type_idx: u32, body: Vec<u8>) -> u32 {
        let idx = self.imported_func_count + (self.func_type_indices.len() as u32);
        self.func_type_indices.push(type_idx);
        self.bodies.push(body);
        idx
    }

    pub fn add_func_with_hints(&mut self, type_idx: u32, body: Vec<u8>, hints: Vec<(u32, u8)>) -> u32 {
        let idx = self.add_func(type_idx, body);
        if !hints.is_empty() {
            self.func_branch_hints.push((idx, hints));
        }
        idx
    }

    pub fn export_func(&mut self, name: &'static str, func_idx: u32) {
        self.exports.push(ExportEntry {
            name,
            kind: ExportKind::Func,
            index: func_idx,
        });
    }

    pub fn finish(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(4096);
        // Magic + version 1
        out.extend_from_slice(&[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);

        // 1. Type section
        if !self.types.is_empty() {
            let mut sec = Vec::new();
            write_u32_leb(&mut sec, self.types.len() as u32);
            for t in &self.types {
                sec.push(0x60);
                write_u32_leb(&mut sec, t.params.len() as u32);
                for &p in &t.params {
                    sec.push(p as u8);
                }
                write_u32_leb(&mut sec, t.results.len() as u32);
                for &r in &t.results {
                    sec.push(r as u8);
                }
            }
            write_section(&mut out, 1, &sec);
        }

        // 2. Import section
        if !self.imports.is_empty() {
            let mut sec = Vec::new();
            write_u32_leb(&mut sec, self.imports.len() as u32);
            for imp in &self.imports {
                write_name(&mut sec, imp.module);
                write_name(&mut sec, imp.name);
                match imp.desc {
                    ImportDesc::Func(type_idx) => {
                        sec.push(0x00);
                        write_u32_leb(&mut sec, type_idx);
                    }
                    ImportDesc::Table {
                        elem,
                        min,
                        max,
                        table64,
                    } => {
                        sec.push(0x01);
                        sec.push(elem as u8);
                        write_limits(&mut sec, min, max, table64);
                    }
                    ImportDesc::Memory {
                        min,
                        max,
                        shared,
                        memory64,
                    } => {
                        sec.push(0x02);
                        write_memory_limits(&mut sec, min, max, shared, memory64);
                    }
                }
            }
            write_section(&mut out, 2, &sec);
        }

        // 3. Function section
        if !self.func_type_indices.is_empty() {
            let mut sec = Vec::new();
            write_u32_leb(&mut sec, self.func_type_indices.len() as u32);
            for &tidx in &self.func_type_indices {
                write_u32_leb(&mut sec, tidx);
            }
            write_section(&mut out, 3, &sec);
        }

        // 6. Global section
        if !self.globals.is_empty() {
            let mut sec = Vec::new();
            write_u32_leb(&mut sec, self.globals.len() as u32);
            for g in &self.globals {
                sec.push(g.val_type as u8);
                sec.push(if g.mutable { 0x01 } else { 0x00 });
                sec.extend_from_slice(&g.init_bytes);
            }
            write_section(&mut out, 6, &sec);
        }

        // 7. Export section
        if !self.exports.is_empty() {
            let mut sec = Vec::new();
            write_u32_leb(&mut sec, self.exports.len() as u32);
            for exp in &self.exports {
                write_name(&mut sec, exp.name);
                sec.push(exp.kind as u8);
                write_u32_leb(&mut sec, exp.index);
            }
            write_section(&mut out, 7, &sec);
        }

        // Custom section 0: "metadata.code.branch_hint" MUST appear immediately before Code section (10).
        if !self.func_branch_hints.is_empty() {
            let mut sec = Vec::new();
            write_name(&mut sec, "metadata.code.branch_hint");
            write_u32_leb(&mut sec, self.func_branch_hints.len() as u32);
            for (func_idx, hints) in &self.func_branch_hints {
                write_u32_leb(&mut sec, *func_idx);
                write_u32_leb(&mut sec, hints.len() as u32);
                for &(off, hint) in hints {
                    write_u32_leb(&mut sec, off);
                    write_u32_leb(&mut sec, 1);
                    sec.push(hint & 1);
                }
            }
            write_section(&mut out, 0, &sec);
        }

        // 10. Code section
        if !self.bodies.is_empty() {
            let mut sec = Vec::new();
            write_u32_leb(&mut sec, self.bodies.len() as u32);
            for body in &self.bodies {
                write_u32_leb(&mut sec, body.len() as u32);
                sec.extend_from_slice(body);
            }
            write_section(&mut out, 10, &sec);
        }

        out
    }
}
