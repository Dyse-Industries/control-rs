//! Hardware execution abstraction and CPU profiling for ETS tests.
//!
//! # Description
//!
//! This module provides the `CPUProfiler` trait and architecture-specific
//! implementations to measure hardware performance metrics (clock cycles,
//! elapsed duration in nanoseconds, and stack high-watermark usage) during ETS
//! test execution.
//!
//! # Core Concepts
//!
//! - **`CPUProfiler` Trait**: Target-agnostic interface for cycle counting,
//!   nanosecond timing, stack painting, interrupt masking, and reset/exit hooks.
//! - **Stack Tracking**: `paint_stack` and `read_stack_peak` paint unused stack
//!   memory with sentinel words (`0xCDCD_CDCD`) to measure peak stack usage with
//!   a zero-frame (`0 B`) guard.
//! - **Reference Backends**: `CortexMProfiler` (DWT + `SysTick`),
//!   `RiscvProfiler` (`mcycle` + `time` CSRs), and `MockProfiler`.

/// Maximum number of retries for reading `SysTick` before falling back to whole-millisecond ticks.
pub const MAX_SYSTICK_RETRIES: usize = 8;

/// Hardware cycle counter at its native width.
///
/// Computes elapsed cycles modulo the counter width so a single wrap-around
/// inside a measurement yields the true elapsed count rather than saturating
/// to zero.
///
/// # Safety
/// Implementations do not use `unsafe` code.
///
/// # Panics
/// Computing elapsed cycles does not panic.
///
/// # Example
/// ```
/// use control_rs_ets::profiler::CycleCount;
/// assert_eq!(5_u32.elapsed(u32::MAX - 9), 15);
/// assert_eq!(5_u64.elapsed(u64::MAX - 9), 15);
/// ```
pub trait CycleCount: Copy {
    /// Elapsed cycles from `start`, modulo the counter width.
    fn elapsed(self, start: Self) -> u64;
}

/// Performance metrics measured during a test execution.
///
/// # Safety
/// This struct does not use `unsafe` code.
///
/// # Panics
/// Instantiating or accessing this struct does not panic.
///
/// # Example
/// ```
/// use control_rs_ets::profiler::TestMetrics;
/// let m = TestMetrics { cycles: 10, stack_peak: 32, time_ns: 100 };
/// assert_eq!(m.cycles, 10);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TestMetrics {
    /// Number of elapsed CPU cycles.
    pub cycles: u64,
    /// Peak stack usage in bytes.
    pub stack_peak: u32,
    /// Elapsed execution duration in nanoseconds.
    pub time_ns: u64,
}

/// Target-specific utilities for CPU profiling, stack tracking, and interrupt
/// management during ETS tests.
///
/// # Safety
/// Implementors must ensure that architecture-specific profiling operations
/// (reading CSRs, memory-mapped registers, or painting stack memory) do not
/// violate memory safety.
///
/// # Panics
/// Implementations do not panic under normal usage.
///
/// # Example
/// ```
/// use control_rs_ets::profiler::CPUProfiler;
///
/// struct SampleProfiler;
/// impl CPUProfiler for SampleProfiler {
///     type Cycles = u64;
///     fn get_cycles(&self) -> u64 { 100 }
///     fn get_nanos(&self) -> u64 { 1000 }
///     fn get_sp(&self) -> usize { 0 }
///     fn get_stack_end(&self) -> usize { 0 }
/// }
///
/// let profiler = SampleProfiler;
/// assert_eq!(profiler.get_cycles(), 100);
/// assert_eq!(profiler.get_nanos(), 1000);
/// ```
pub trait CPUProfiler {
    /// Native cycle counter width (`u32` for ARM DWT `CYCCNT`, `u64` for RISC-V `mcycle`).
    type Cycles: CycleCount;

    /// Whether this profiler has a cycle-accurate hardware clock.
    ///
    /// Returns `false` on architectures lacking DWT or cycle counters (such as
    /// `ARMv6-M`).
    #[inline(always)]
    fn has_clock(&self) -> bool {
        true
    }

    /// Disables interrupts and runs the given closure, returning its result.
    ///
    /// # Generic Arguments
    /// * `F` - Closure executed inside the interrupt-masked critical section.
    /// * `R` - Return type of the closure.
    ///
    /// # Arguments
    /// * `f` - Closure to execute.
    ///
    /// # Returns
    /// * `R` - Value returned by `f`.
    #[inline(always)]
    fn disable_interrupts<F, R>(&self, f: F) -> R
    where
        F: FnOnce() -> R,
    {
        f()
    }

    /// Disables interrupts permanently on fatal failure.
    #[inline(always)]
    fn disable_interrupts_permanently(&self) {}

    /// Exits the application or emulator environment.
    ///
    /// # Returns
    /// * `!` - Never returns.
    #[allow(clippy::empty_loop)]
    fn exit(&self) -> ! {
        loop {}
    }

    /// Returns the current CPU cycle count at the counter's native width.
    ///
    /// # Returns
    /// * `Self::Cycles` - Current cycle counter reading.
    fn get_cycles(&self) -> Self::Cycles;

    /// Returns the current timestamp in nanoseconds.
    ///
    /// # Returns
    /// * `u64` - Current timestamp in nanoseconds.
    fn get_nanos(&self) -> u64;

    /// Returns the current active stack pointer address.
    ///
    /// # Returns
    /// * `usize` - Active stack pointer address.
    fn get_sp(&self) -> usize;

    /// Returns the lower boundary address of the stack region.
    ///
    /// # Returns
    /// * `usize` - Lower stack boundary address.
    fn get_stack_end(&self) -> usize;

    /// Paints the unused stack from `get_stack_end()` up to `sp` with
    /// `0xCDCD_CDCD` sentinel words.
    ///
    /// # Arguments
    /// * `sp` - Active stack pointer upper bound.
    ///
    /// # Safety
    /// * `sp` must represent the active stack pointer and `get_stack_end()` must
    ///   return the lower bound of the valid writable stack allocation.
    /// * Bare-metal target overrides must be `#[inline(always)]` and use
    ///   `options(nostack)` inline assembly so no stack frame is pushed below
    ///   `sp`.
    #[inline(always)]
    unsafe fn paint_stack(&self, sp: usize) {
        let stack_end_ptr = self.get_stack_end();
        if sp > stack_end_ptr {
            let mut ptr = stack_end_ptr as *mut u32;
            let limit_ptr = sp as *mut u32;
            while ptr < limit_ptr {
                // SAFETY: Caller guarantees `[stack_end_ptr, sp)` is valid unused stack memory.
                unsafe {
                    core::ptr::write_volatile(ptr, 0xCDCD_CDCD);
                    ptr = ptr.add(1);
                }
            }
        }
    }

    /// Reads peak stack usage in bytes since `paint_stack(sp)` by scanning
    /// upward from `get_stack_end()`.
    ///
    /// # Arguments
    /// * `sp` - Reference stack pointer used when painting the stack.
    ///
    /// # Returns
    /// * `u32` - Peak stack usage in bytes (`0` when `sp <= get_stack_end()` or
    ///   all sentinel words remain intact).
    ///
    /// # Safety
    /// * `[get_stack_end(), sp)` must be a valid readable stack region
    ///   previously painted with `paint_stack(sp)`.
    #[inline(always)]
    unsafe fn read_stack_peak(&self, sp: usize) -> u32 {
        let stack_end_ptr = self.get_stack_end();
        if sp <= stack_end_ptr {
            return 0;
        }
        let mut ptr = stack_end_ptr as *const u32;
        let limit_ptr = sp as *const u32;
        while ptr < limit_ptr {
            // SAFETY: Caller guarantees `[stack_end_ptr, limit_ptr)` is valid painted stack memory.
            let is_sentinel =
                unsafe { core::ptr::read_volatile(ptr) == 0xCDCD_CDCD };
            if !is_sentinel {
                break;
            }
            // SAFETY: `ptr < limit_ptr` ensures advancing by 1 word stays within bounds.
            unsafe {
                ptr = ptr.add(1);
            }
        }
        let lowest_address = ptr as usize;
        sp.checked_sub(lowest_address)
            .and_then(|diff| u32::try_from(diff).ok())
            .unwrap_or(0)
    }

    /// Resets the processor or target system.
    ///
    /// # Returns
    /// * `!` - Never returns.
    #[allow(clippy::empty_loop)]
    fn reset(&self) -> ! {
        loop {}
    }

    /// Runs a test function and returns elapsed `(cycles, nanoseconds)`, with
    /// cycle sampling placed innermost around `f()`.
    ///
    /// # Arguments
    /// * `f` - Test function pointer to execute.
    ///
    /// # Returns
    /// * `(u64, u64)` - Elapsed `(cycles, time_ns)`.
    #[inline(always)]
    fn run_clock(&self, f: fn()) -> (u64, u64) {
        let t0 = self.get_nanos();
        let c0 = self.get_cycles();
        f();
        let c1 = self.get_cycles();
        let t1 = self.get_nanos();
        (c1.elapsed(c0), t1.saturating_sub(t0))
    }

    /// Executes a closure inside a stack-painted bracket, returning the closure
    /// result and peak stack usage in bytes.
    ///
    /// # Generic Arguments
    /// * `F` - Closure executed inside the painted stack bracket.
    /// * `R` - Return type of the closure.
    ///
    /// # Arguments
    /// * `f` - Closure to execute.
    ///
    /// # Returns
    /// * `(R, u32)` - Closure result and peak stack usage in bytes.
    #[inline(never)]
    fn run_stack<F, R>(&self, f: F) -> (R, u32)
    where
        F: FnOnce() -> R,
    {
        let sp = self.get_sp();
        // SAFETY: `paint_stack` writes sentinels strictly below active `sp` with zero stack frame.
        unsafe {
            self.paint_stack(sp);
        }
        let res = f();
        // SAFETY: `read_stack_peak` queries relative to the same `sp` reference point.
        let peak = unsafe { self.read_stack_peak(sp) };
        (res, peak)
    }

    /// Runs a test function within an interrupt-isolated and stack-painted
    /// bracket, returning [`TestMetrics`].
    ///
    /// # Arguments
    /// * `f` - Test function pointer to execute.
    ///
    /// # Returns
    /// * `TestMetrics` - Measured cycles, duration in nanoseconds, and peak stack bytes.
    #[inline(always)]
    fn run_profiled(&self, f: fn()) -> TestMetrics {
        let ((cycles, time_ns), stack_peak) =
            self.disable_interrupts(|| self.run_stack(|| self.run_clock(f)));
        TestMetrics {
            cycles,
            stack_peak,
            time_ns,
        }
    }

    /// Runs a test function within a stack-painted bracket with interrupts
    /// unmasked, returning [`TestMetrics`].
    ///
    /// # Arguments
    /// * `f` - Test function pointer to execute.
    ///
    /// # Returns
    /// * `TestMetrics` - Measured cycles, duration in nanoseconds, and peak stack bytes.
    #[inline(always)]
    fn run_profiled_unmasked(&self, f: fn()) -> TestMetrics {
        let ((cycles, time_ns), stack_peak) =
            self.run_stack(|| self.run_clock(f));
        TestMetrics {
            cycles,
            stack_peak,
            time_ns,
        }
    }
}

/// Zeroed no-op mock profiler for unit-testing executive and utility logic.
///
/// # Safety
/// This struct does not use `unsafe` code.
///
/// # Panics
/// Methods on `MockProfiler` do not panic.
///
/// # Example
/// ```
/// use control_rs_ets::profiler::{CPUProfiler, MockProfiler};
/// let p = MockProfiler;
/// assert_eq!(p.get_cycles(), 0);
/// ```
#[derive(Debug, Clone, Copy, Default)]
pub struct MockProfiler;

/// Hardware reading snapshot from the ARM Cortex-M `SysTick` down-counter and status.
///
/// # Safety
/// This struct does not use `unsafe` code.
///
/// # Panics
/// Instantiating or accessing this struct does not panic.
///
/// # Example
/// ```
/// use control_rs_ets::profiler::SysTickReading;
/// let r = SysTickReading { current: 100, pending: false };
/// assert_eq!(r.current, 100);
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SysTickReading {
    /// Current 24-bit down-counter value (`SYST_CVR`).
    pub current: u32,
    /// Whether the `SysTick` exception is pending in `ICSR` (`PENDSTSET`).
    pub pending: bool,
}

impl CycleCount for u32 {
    #[inline(always)]
    fn elapsed(self, start: Self) -> u64 {
        u64::from(self.wrapping_sub(start))
    }
}

impl CycleCount for u64 {
    #[inline(always)]
    fn elapsed(self, start: Self) -> u64 {
        self.wrapping_sub(start)
    }
}

impl CPUProfiler for MockProfiler {
    type Cycles = u64;

    #[inline(always)]
    fn get_cycles(&self) -> u64 {
        0
    }

    #[inline(always)]
    fn get_nanos(&self) -> u64 {
        0
    }

    #[inline(always)]
    fn get_sp(&self) -> usize {
        0
    }

    #[inline(always)]
    fn get_stack_end(&self) -> usize {
        0
    }

    #[inline(always)]
    unsafe fn paint_stack(&self, _sp: usize) {}

    #[inline(always)]
    unsafe fn read_stack_peak(&self, _sp: usize) -> u32 {
        0
    }
}

/// Target-specific implementation of [`CPUProfiler`] for ARM Cortex-M microcontrollers.
///
/// Tracks execution cycles using the ARM DWT cycle counter, measures elapsed
/// nanoseconds using the 24-bit `SysTick` timer reconciled with millisecond
/// interrupts, and paints stack memory using inline assembly.
#[cfg(target_arch = "arm")]
pub struct CortexMProfiler {
    clock_frequency: u32,
    ticks: &'static core::sync::atomic::AtomicU32,
}

#[cfg(target_arch = "arm")]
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
            ticks,
        }
    }
}

#[cfg(target_arch = "arm")]
impl CPUProfiler for CortexMProfiler {
    type Cycles = u32;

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

    #[inline(always)]
    fn get_nanos(&self) -> u64 {
        let reload =
            self.clock_frequency.saturating_div(1000).saturating_sub(1);
        let masked = cortex_m::register::primask::read().is_inactive();
        for _ in 0..MAX_SYSTICK_RETRIES {
            let ms1 = u64::from(
                self.ticks.load(core::sync::atomic::Ordering::Relaxed),
            );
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
            let ms2 = u64::from(
                self.ticks.load(core::sync::atomic::Ordering::Relaxed),
            );
            if ms1 == ms2 {
                // Under masked interrupts, `SysTick()` cannot run to increment
                // `ticks`, so `PENDSTSET` already set before `SYST::get_current()`
                // unconditionally indicates one un-serviced 1 ms rollover even
                // after `current` counts below `reload / 2`.
                let base_ms = if masked && pending_before {
                    ms1.saturating_add(1)
                } else {
                    ms1
                };
                let reading = SysTickReading {
                    current,
                    pending: if masked && pending_before {
                        false
                    } else {
                        pending_after
                    },
                };
                return calculate_systick_nanos(
                    base_ms,
                    reading,
                    reload,
                    self.clock_frequency,
                );
            }
        }
        let ms =
            u64::from(self.ticks.load(core::sync::atomic::Ordering::Relaxed));
        ms.saturating_mul(1_000_000)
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
        let stack_end = self.get_stack_end();
        if sp <= stack_end {
            return;
        }
        // SAFETY: Zero-frame stack painting with `options(nostack)` writes sentinels strictly in `[stack_end, sp)`.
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
                sp = in(reg) sp,
                sentinel = in(reg) 0xCDCD_CDCDu32,
                options(nostack),
            );
        }
    }
}

/// Target-specific implementation of [`CPUProfiler`] for RISC-V targets.
///
/// Tracks execution cycles using the `mcycle` CSR, measures elapsed nanoseconds
/// using the `time` CSR scaled by `timebase_hz`, and paints stack memory using
/// inline assembly.
#[cfg(any(target_arch = "riscv32", target_arch = "riscv64"))]
pub struct RiscvProfiler {
    timebase_hz: u32,
}

#[cfg(any(target_arch = "riscv32", target_arch = "riscv64"))]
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

#[cfg(any(target_arch = "riscv32", target_arch = "riscv64"))]
impl CPUProfiler for RiscvProfiler {
    type Cycles = u64;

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
    fn get_nanos(&self) -> u64 {
        #[cfg(target_arch = "riscv32")]
        let ticks = riscv::register::time::read64();
        #[cfg(target_arch = "riscv64")]
        let ticks = riscv::register::time::read() as u64;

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
        let stack_end = self.get_stack_end();
        if sp <= stack_end {
            return;
        }
        // SAFETY: Zero-frame stack painting with `options(nostack)` writes sentinels strictly in `[stack_end, sp)`.
        unsafe {
            core::arch::asm!(
                "2:",
                "bgeu {ptr}, {sp}, 3f",
                "sw {sentinel}, 0({ptr})",
                "addi {ptr}, {ptr}, 4",
                "j 2b",
                "3:",
                ptr = inout(reg) stack_end => _,
                sp = in(reg) sp,
                sentinel = in(reg) 0xCDCD_CDCDu32,
                options(nostack),
            );
        }
    }
}

/// Converts a `SysTick` down-counter reading and millisecond counter into
/// elapsed nanoseconds, reconciling pending counter rollovers at full $1/f$
/// cycle resolution.
///
/// # Arguments
/// * `ms` - Elapsed millisecond tick count.
/// * `reading` - Sampled `SysTick` counter value and pending flag.
/// * `reload` - Configured 24-bit `SysTick` reload value (`f / 1000 - 1`).
/// * `clock_frequency_hz` - Core clock frequency in Hz.
///
/// # Returns
/// * `u64` - Elapsed duration in nanoseconds.
///
/// # Panics
/// This function does not panic (`clock_frequency_hz == 0` yields `0` sub-millisecond nanoseconds).
///
/// # Safety
/// This function does not use `unsafe` code.
///
/// # Example
/// ```
/// use control_rs_ets::profiler::{SysTickReading, calculate_systick_nanos};
/// let ns = calculate_systick_nanos(
///     1,
///     SysTickReading { current: 599_999, pending: false },
///     599_999,
///     600_000_000,
/// );
/// assert_eq!(ns, 1_000_000);
/// ```
#[must_use]
#[inline(always)]
pub fn calculate_systick_nanos(
    ms: u64,
    reading: SysTickReading,
    reload: u32,
    clock_frequency_hz: u32,
) -> u64 {
    let adjusted_ms = if reading.pending && reading.current > reload / 2 {
        ms.saturating_add(1)
    } else {
        ms
    };
    let cycles = reload.saturating_sub(reading.current);
    let sub_ms_ns = u64::from(cycles)
        .saturating_mul(1_000_000_000)
        .checked_div(u64::from(clock_frequency_hz))
        .unwrap_or(0);
    adjusted_ms
        .saturating_mul(1_000_000)
        .saturating_add(sub_ms_ns)
}

#[cfg(test)]
mod tests {
    use core::cell::Cell;

    use super::*;

    struct TestProfiler {
        irq_masked: Cell<bool>,
        saw_masked_body: Cell<bool>,
        stack: [u32; 64],
    }

    type StepOrder = [u8; 6];

    struct OrderTraceProfiler {
        cycles: [u64; 2],
        cycle_idx: Cell<usize>,
        irq_masked: Cell<bool>,
        masked_during_paint: Cell<bool>,
        masked_during_clock: Cell<bool>,
        masked_during_read_peak: Cell<bool>,
        nanos: [u64; 2],
        nano_idx: Cell<usize>,
        order: Cell<StepOrder>,
        order_len: Cell<usize>,
        stack: [u32; 32],
    }

    impl TestProfiler {
        const fn new() -> Self {
            Self {
                irq_masked: Cell::new(false),
                saw_masked_body: Cell::new(false),
                stack: [0; 64],
            }
        }

        fn write_stack(&mut self, index: usize, val: u32) {
            if let Some(slot) = self.stack.get_mut(index) {
                *slot = val;
            }
        }
    }

    impl CPUProfiler for TestProfiler {
        type Cycles = u64;

        fn disable_interrupts<F, R>(&self, f: F) -> R
        where
            F: FnOnce() -> R,
        {
            self.irq_masked.set(true);
            let out = f();
            self.irq_masked.set(false);
            out
        }

        fn get_cycles(&self) -> u64 {
            if self.irq_masked.get() {
                self.saw_masked_body.set(true);
            }
            0
        }

        fn get_nanos(&self) -> u64 {
            0
        }

        fn get_sp(&self) -> usize {
            core::ptr::addr_of!(self.stack[48]) as usize
        }

        fn get_stack_end(&self) -> usize {
            core::ptr::addr_of!(self.stack[0]) as usize
        }
    }

    impl OrderTraceProfiler {
        const fn new(cycles: [u64; 2], nanos: [u64; 2]) -> Self {
            Self {
                cycles,
                cycle_idx: Cell::new(0),
                irq_masked: Cell::new(false),
                masked_during_paint: Cell::new(false),
                masked_during_clock: Cell::new(false),
                masked_during_read_peak: Cell::new(false),
                nanos,
                nano_idx: Cell::new(0),
                order: Cell::new([0; 6]),
                order_len: Cell::new(0),
                stack: [0; 32],
            }
        }

        fn push_step(&self, tag: u8) {
            let mut arr = self.order.get();
            let idx = self.order_len.get();
            if let Some(slot) = arr.get_mut(idx) {
                *slot = tag;
            }
            self.order.set(arr);
            self.order_len.set(idx.saturating_add(1));
        }
    }

    impl CPUProfiler for OrderTraceProfiler {
        type Cycles = u64;

        fn disable_interrupts<F, R>(&self, f: F) -> R
        where
            F: FnOnce() -> R,
        {
            self.irq_masked.set(true);
            let res = f();
            self.irq_masked.set(false);
            res
        }

        fn get_cycles(&self) -> u64 {
            self.push_step(3);
            self.masked_during_clock.set(self.irq_masked.get());
            let idx = self.cycle_idx.get();
            self.cycle_idx.set(idx.saturating_add(1));
            self.cycles.get(idx & 1).copied().unwrap_or(0)
        }

        fn get_nanos(&self) -> u64 {
            self.push_step(2);
            let idx = self.nano_idx.get();
            self.nano_idx.set(idx.saturating_add(1));
            self.nanos.get(idx & 1).copied().unwrap_or(0)
        }

        fn get_sp(&self) -> usize {
            core::ptr::addr_of!(self.stack[16]) as usize
        }

        fn get_stack_end(&self) -> usize {
            core::ptr::addr_of!(self.stack[0]) as usize
        }

        unsafe fn paint_stack(&self, sp: usize) {
            self.push_step(1);
            self.masked_during_paint.set(self.irq_masked.get());
            let end = self.get_stack_end() as *mut u32;
            let limit = sp as *mut u32;
            let mut ptr = end;
            while ptr < limit {
                unsafe {
                    core::ptr::write_volatile(ptr, 0xCDCD_CDCD);
                    ptr = ptr.add(1);
                }
            }
        }

        unsafe fn read_stack_peak(&self, _sp: usize) -> u32 {
            self.push_step(4);
            self.masked_during_read_peak.set(self.irq_masked.get());
            12
        }
    }

    #[test]
    fn test_default_profiler_methods() {
        let mut profiler = TestProfiler::new();

        assert!(profiler.has_clock());
        let val = profiler.disable_interrupts(|| 42);
        assert_eq!(val, 42);
        profiler.disable_interrupts_permanently();

        let sp = profiler.get_sp();
        let stack_end = profiler.get_stack_end();
        assert!(sp > stack_end);
        // Set sentinel guard word at and above sp to verify paint_stack never writes >= sp
        profiler.write_stack(48, 0x1122_3344);
        profiler.write_stack(49, 0x5566_7788);

        unsafe {
            profiler.paint_stack(sp);
        }
        assert_eq!(profiler.stack[48], 0x1122_3344);
        assert_eq!(profiler.stack[49], 0x5566_7788);

        let peak = unsafe { profiler.read_stack_peak(sp) };
        assert_eq!(peak, 0);

        profiler.write_stack(47, 0);
        let peak_1word = unsafe { profiler.read_stack_peak(sp) };
        assert_eq!(peak_1word, 4);

        profiler.write_stack(46, 0);
        let peak_2words = unsafe { profiler.read_stack_peak(sp) };
        assert_eq!(peak_2words, 8);

        profiler.write_stack(20, 0);
        let peak2 = unsafe { profiler.read_stack_peak(sp) };
        assert_eq!(peak2, 112);

        // Verify run_profiled wraps execution inside disable_interrupts
        let _ = profiler.run_profiled(|| {});
        assert!(profiler.saw_masked_body.get());
        assert!(!profiler.irq_masked.get());
    }

    #[test]
    fn test_mock_profiler_defaults() {
        let profiler = MockProfiler;
        assert_eq!(profiler.get_cycles(), 0);
        assert_eq!(profiler.get_nanos(), 0);
        assert_eq!(profiler.get_sp(), 0);
        assert_eq!(profiler.get_stack_end(), 0);
        assert!(profiler.has_clock());
        unsafe {
            profiler.paint_stack(0);
            assert_eq!(profiler.read_stack_peak(0), 0);
        }
    }

    #[test]
    fn test_stack_paint_exhaustion_clamp() {
        let profiler = TestProfiler::new();
        let sp = profiler.get_stack_end();
        unsafe {
            profiler.paint_stack(sp);
            let peak = profiler.read_stack_peak(sp);
            assert_eq!(peak, 0);
        }
    }

    #[test]
    fn test_naive_systick_rollover_flaw_and_hardened_resolution() {
        let clock_freq = 600_000_000u32;
        let reload = clock_freq / 1000 - 1; // 599_999 cycles

        let ms_before = 10u64;
        let current_before = 5u32;

        let naive_before = {
            let cycles = reload - current_before;
            ms_before * 1_000_000
                + (u64::from(cycles) * 1_000_000_000) / u64::from(clock_freq)
        };
        assert_eq!(naive_before, 10_999_990);

        let ms_after = 10u64;
        let current_after = reload - 10;
        let icsr_pending = true;

        let naive_after = {
            let cycles = reload - current_after;
            ms_after * 1_000_000
                + (u64::from(cycles) * 1_000_000_000) / u64::from(clock_freq)
        };
        assert_eq!(naive_after, 10_000_016);
        assert!(naive_after < naive_before);

        let reading_before = SysTickReading {
            current: current_before,
            pending: false,
        };
        let reading_after = SysTickReading {
            current: current_after,
            pending: icsr_pending,
        };
        let hardened_before = calculate_systick_nanos(
            ms_before,
            reading_before,
            reload,
            clock_freq,
        );
        let hardened_after = calculate_systick_nanos(
            ms_after,
            reading_after,
            reload,
            clock_freq,
        );

        assert_eq!(hardened_before, 10_999_990);
        assert_eq!(hardened_after, 11_000_016);
        assert!(hardened_after > hardened_before);
    }

    #[test]
    fn test_systick_nanos_boundary_cases() {
        let clock_freq = 600_000_000u32;
        let reload = clock_freq / 1000 - 1;
        // (current, pending, reload, clock_hz, expected_ns)
        let cases = [
            (reload, false, reload, clock_freq, 5_000_000), // at start
            (50, false, reload, clock_freq, 5_999_915),     // near end
            (50, true, reload, clock_freq, 5_999_915),      // wrap after read
            (reload / 2, true, reload, clock_freq, 5_500_000), // mid point
            (50, false, 100, 500_000, 5_100_000),           // sub 1 MHz
            (50, false, 100, 0, 5_000_000),                 // zero Hz
        ];
        for (current, pending, case_reload, clock_hz, expected) in cases {
            let reading = SysTickReading { current, pending };
            assert_eq!(
                calculate_systick_nanos(5, reading, case_reload, clock_hz),
                expected,
                "current={current}, pending={pending}, reload={case_reload}, clock_hz={clock_hz}"
            );
        }
    }

    #[test]
    fn test_run_profiled_composition() {
        let p = OrderTraceProfiler::new([1000, 1500], [10_000, 15_000]);
        let metrics = p.run_profiled(|| {});
        assert_eq!(metrics.cycles, 500);
        assert_eq!(metrics.time_ns, 5_000);
        assert_eq!(metrics.stack_peak, 12);
        // Order: 1=paint_stack, 2=get_nanos(t0), 3=get_cycles(c0), 3=get_cycles(c1), 2=get_nanos(t1), 4=read_stack_peak
        assert_eq!(p.order.get(), [1, 2, 3, 3, 2, 4]);
        assert!(p.masked_during_paint.get());
        assert!(p.masked_during_clock.get());
        assert!(p.masked_during_read_peak.get());
    }

    #[test]
    fn test_run_profiled_unmasked_composition() {
        let p = OrderTraceProfiler::new([2000, 2800], [20_000, 28_000]);
        let metrics = p.run_profiled_unmasked(|| {});
        assert_eq!(metrics.cycles, 800);
        assert_eq!(metrics.time_ns, 8_000);
        assert_eq!(metrics.stack_peak, 12);
        assert_eq!(p.order.get(), [1, 2, 3, 3, 2, 4]);
        assert!(!p.masked_during_paint.get());
        assert!(!p.masked_during_clock.get());
        assert!(!p.masked_during_read_peak.get());
    }

    #[test]
    fn test_cycle_count_wrap_around() {
        struct WrappingU32Profiler {
            reads: Cell<usize>,
            samples: [u32; 2],
        }
        impl CPUProfiler for WrappingU32Profiler {
            type Cycles = u32;
            fn get_cycles(&self) -> u32 {
                let i = self.reads.get();
                self.reads.set(i.saturating_add(1));
                self.samples.get(i & 1).copied().unwrap_or(0)
            }
            fn get_nanos(&self) -> u64 {
                0
            }
            fn get_sp(&self) -> usize {
                0
            }
            fn get_stack_end(&self) -> usize {
                0
            }
        }

        assert_eq!(5_u32.elapsed(u32::MAX - 9), 15);
        assert_eq!(0_u32.elapsed(u32::MAX), 1);
        assert_eq!(100_u32.elapsed(100), 0);
        assert_eq!(5_u64.elapsed(u64::MAX - 9), 15);
        assert_eq!(0_u64.elapsed(u64::MAX), 1);

        let p = WrappingU32Profiler {
            reads: Cell::new(0),
            samples: [u32::MAX - 9, 5],
        };
        let (cycles, _ns) = p.run_clock(|| {});
        assert_eq!(cycles, 15);
    }
}
