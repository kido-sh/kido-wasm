use kido_arm64_core::ExitReason;
use kido_devices::virtio::blk::MemoryDisk;
use kido_devices::Machine;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct Vm {
    machine: Machine,
    halted: bool,
}

#[wasm_bindgen]
impl Vm {
    #[wasm_bindgen(constructor)]
    pub fn new(ram_mib: u32, epoch_secs: f64) -> Result<Vm, JsValue> {
        let ram_bytes = (ram_mib as usize)
            .checked_mul(1024 * 1024)
            .ok_or_else(|| JsValue::from_str("ram size overflow"))?;
        let machine = Machine::new(ram_bytes, epoch_secs as i64)
            .map_err(|e| JsValue::from_str(&e))?;
        Ok(Vm {
            machine,
            halted: false,
        })
    }

    pub fn load_images(
        &mut self,
        kernel: &[u8],
        initrd: &[u8],
        boot_args: &str,
        rng_seed: &[u8],
    ) -> Result<(), JsValue> {
        let mut seed = [0u8; 32];
        let copy_len = rng_seed.len().min(32);
        seed[..copy_len].copy_from_slice(&rng_seed[..copy_len]);
        self.machine
            .load_images(kernel, initrd, boot_args, seed)
            .map_err(|e| JsValue::from_str(&e))?;
        self.halted = false;
        Ok(())
    }

    pub fn attach_memory_disk(&mut self, data: Vec<u8>, read_only: bool) -> Result<u8, JsValue> {
        let disk = MemoryDisk::new(data, read_only);
        self.machine
            .attach_blk(Box::new(disk))
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn step_batch(&mut self, max_steps: u32) -> u32 {
        let out = self.machine.step_batch(max_steps as u64);
        if !matches!(out.reason, ExitReason::StepLimit | ExitReason::WfiIdle) {
            self.halted = true;
        }
        out.executed as u32
    }

    pub fn take_console_output(&mut self) -> Vec<u8> {
        self.machine.take_console_output()
    }

    pub fn push_console_input(&mut self, bytes: &[u8]) {
        self.machine.push_console_input(bytes);
    }

    pub fn pc(&self) -> u64 {
        self.machine.cpu.pc
    }

    pub fn insn_count(&self) -> u64 {
        self.machine.cpu.insn_count
    }

    pub fn is_halted(&self) -> bool {
        self.halted
    }
}
