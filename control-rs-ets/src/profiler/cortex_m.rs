//! ARM Cortex-M [`CPUProfiler`] backend using DWT and `SysTick`.

use super::{
    CPUProfiler, CortexMTimestamp, MAX_SYSTICK_RETRIES, systick_elapsed_nanos,
    systick_timestamp,
};

/// Target-specific implementation of [`CPUProfiler`] for ARM Cortex-M microcontrollers.
///
/// Tracks execution cycles using the ARM DWT cycle counter, measures elapsed
/// nanoseconds using the 24-bit `SysTick` timer reconciled with millisecond
/// interrupts, and paints stack memory using inline assembly.
pub struct CortexMProfiler {
    clock_frequency: u32,
    reload: u32,
    ticks: &'static core::sync::atomic::AtomicU32,
}

impl CortexMProfiler {
    /// Creates a new `CortexMProfiler`.
    ///
    /// # Arguments
    /// * `clock_frequency` - CPU core clock frequency in Hz.
    /// * `ticks` - Static reference to an atomic millisecond counter incremented by `SysTick`.
    ///
    /// # Returns
    /// * `Self` - The Cortex-M profiler instance.
    #[must_use]
    pub const fn new(
        clock_frequency: u32,
        ticks: &'static core::sync::atomic::AtomicU32,
    ) -> Self {
        Self {
            clock_frequency,
            reload: clock_frequency.saturating_div(1000).saturating_sub(1),
            ticks,
        }
    }
}

impl CPUProfiler for CortexMProfiler {
    type Cycles = u32;
    type Timestamp = CortexMTimestamp;

    #[inline(always)]
    fn has_clock(&self) -> bool {
        cfg!(target_has_atomic = "8")
    }

    #[inline(always)]
    fn disable_interrupts<F, R>(&self, f: F) -> R
    where
        F: FnOnce() -> R,
    {
        cortex_m::interrupt::free(|_| f())
    }

    #[inline(always)]
    fn disable_interrupts_permanently(&self) {
        cortex_m::interrupt::disable();
    }

    #[inline(always)]
    fn get_cycles(&self) -> u32 {
        #[cfg(target_has_atomic = "8")]
        {
            cortex_m::peripheral::DWT::cycle_count()
        }
        #[cfg(not(target_has_atomic = "8"))]
        {
            0
        }
    }

    #[inline]
    fn elapsed_nanos(&self, t0: CortexMTimestamp, t1: CortexMTimestamp) -> u64 {
        systick_elapsed_nanos(t0, t1, self.reload, self.clock_frequency)
    }

    #[inline(always)]
    fn read_timestamp(&self) -> CortexMTimestamp {
        let reload = self.reload;
        let masked = cortex_m::register::primask::read().is_inactive();
        for _ in 0..MAX_SYSTICK_RETRIES {
            let ms1 = self.ticks.load(core::sync::atomic::Ordering::Relaxed);
            // SAFETY: Reading `SCB->ICSR` at `0xE000_ED04` is a side-effect-free volatile status read on Cortex-M.
            let pending_before = unsafe {
                (core::ptr::read_volatile(0xE000_ED04 as *const u32)
                    & (1 << 26))
                    != 0
            };
            let current = cortex_m::peripheral::SYST::get_current();
            // SAFETY: Reading `SCB->ICSR` at `0xE000_ED04` is a side-effect-free volatile status read on Cortex-M.
            let pending_after = unsafe {
                (core::ptr::read_volatile(0xE000_ED04 as *const u32)
                    & (1 << 26))
                    != 0
            };
            cortex_m::asm::isb();
            let ms2 = self.ticks.load(core::sync::atomic::Ordering::Relaxed);
            if ms1 == ms2 {
                // Under masked interrupts, `SysTick()` cannot run to increment
                // `ticks`, so `PENDSTSET` already set before `SYST::get_current()`
                // unconditionally indicates one un-serviced 1 ms rollover even
                // after `current` counts below `reload / 2`.
                let (base_ms, pending) = if masked && pending_before {
                    (ms1.wrapping_add(1), false)
                } else {
                    (ms1, pending_after)
                };
                return systick_timestamp(base_ms, current, pending, reload);
            }
        }
        CortexMTimestamp {
            adjusted_ms: self.ticks.load(core::sync::atomic::Ordering::Relaxed),
            sub_cycles: 0,
        }
    }

    #[inline(always)]
    fn get_sp(&self) -> usize {
        let sp: usize;
        // SAFETY: Reading `sp` into a general-purpose register does not touch memory or flags.
        unsafe {
            core::arch::asm!("mov {}, sp", out(reg) sp, options(nomem, nostack, preserves_flags));
        }
        sp
    }

    #[inline(always)]
    fn get_stack_end(&self) -> usize {
        unsafe extern "C" {
            static _stack_end: u32;
        }
        core::ptr::addr_of!(_stack_end) as usize
    }

    fn reset(&self) -> ! {
        cortex_m::peripheral::SCB::sys_reset();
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
                "cmp {ptr}, {sp}",
                "bhs 3f",
                "str {sentinel}, [{ptr}]",
                "adds {ptr}, {ptr}, #4",
                "b 2b",
                "3:",
                ptr = inout(reg) stack_end => _,
                sp = in(reg) aligned_sp,
                sentinel = in(reg) 0xCDCD_CDCDu32,
                options(nostack),
            );
        }
    }
}
