//! RISC-V [`CPUProfiler`] backend using `mcycle` and `time` CSRs.

use super::CPUProfiler;

/// Target-specific implementation of [`CPUProfiler`] for RISC-V targets.
///
/// Tracks execution cycles using the `mcycle` CSR, measures elapsed nanoseconds
/// using the `time` CSR scaled by `timebase_hz`, and paints stack memory using
/// inline assembly.
pub struct RiscvProfiler {
    timebase_hz: u32,
}

impl RiscvProfiler {
    /// Creates a new `RiscvProfiler`.
    ///
    /// # Arguments
    /// * `timebase_hz` - Frequency of the RISC-V `time` CSR in Hz.
    ///
    /// # Returns
    /// * `Self` - RISC-V profiler instance.
    #[must_use]
    pub const fn new(timebase_hz: u32) -> Self {
        Self { timebase_hz }
    }
}

impl CPUProfiler for RiscvProfiler {
    type Cycles = u64;
    type Timestamp = u64;

    #[inline(always)]
    fn disable_interrupts<F, R>(&self, f: F) -> R
    where
        F: FnOnce() -> R,
    {
        riscv::interrupt::free(f)
    }

    #[inline(always)]
    fn disable_interrupts_permanently(&self) {
        // SAFETY: Disabling machine-mode interrupts on fatal crash prevents ISR preemption.
        unsafe {
            riscv::interrupt::disable();
        }
    }

    #[inline(always)]
    fn get_cycles(&self) -> u64 {
        #[cfg(target_arch = "riscv32")]
        {
            riscv::register::mcycle::read64()
        }
        #[cfg(target_arch = "riscv64")]
        {
            riscv::register::mcycle::read() as u64
        }
    }

    #[inline(always)]
    fn read_timestamp(&self) -> u64 {
        #[cfg(target_arch = "riscv32")]
        {
            riscv::register::time::read64()
        }
        #[cfg(target_arch = "riscv64")]
        {
            riscv::register::time::read() as u64
        }
    }

    #[inline]
    fn elapsed_nanos(&self, t0: u64, t1: u64) -> u64 {
        let ticks = t1.wrapping_sub(t0);
        let ft = u64::from(self.timebase_hz);
        let Some(sec) = ticks.checked_div(ft) else {
            return 0;
        };
        let rem = ticks.checked_rem(ft).unwrap_or(0);
        let sub_ns = rem
            .saturating_mul(1_000_000_000)
            .checked_div(ft)
            .unwrap_or(0);
        sec.saturating_mul(1_000_000_000).saturating_add(sub_ns)
    }

    #[inline(always)]
    fn get_sp(&self) -> usize {
        let sp: usize;
        // SAFETY: Reading `sp` into a register does not touch memory or processor flags.
        unsafe {
            core::arch::asm!("mv {}, sp", out(reg) sp, options(nomem, nostack, preserves_flags));
        }
        sp
    }

    #[inline(always)]
    fn get_stack_end(&self) -> usize {
        unsafe extern "C" {
            static _profiler_stack_start: u32;
        }
        core::ptr::addr_of!(_profiler_stack_start) as usize
    }

    #[inline(always)]
    unsafe fn paint_stack(&self, sp: usize) {
        let stack_end = self.get_stack_end().saturating_add(3) & !0x3;
        let aligned_sp = sp & !0x3;
        if aligned_sp <= stack_end {
            return;
        }
        // SAFETY: Zero-frame stack painting with `options(nostack)` writes 4-byte aligned sentinels strictly in `[stack_end, aligned_sp)`.
        unsafe {
            core::arch::asm!(
                "2:",
                "bgeu {ptr}, {sp}, 3f",
                "sw {sentinel}, 0({ptr})",
                "addi {ptr}, {ptr}, 4",
                "j 2b",
                "3:",
                ptr = inout(reg) stack_end => _,
                sp = in(reg) aligned_sp,
                sentinel = in(reg) 0xCDCD_CDCDu32,
                options(nostack),
            );
        }
    }
}
