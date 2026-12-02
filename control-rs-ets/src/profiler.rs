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

/// Raw `(c0, c1, t0, t1)` cycle and timer snapshots around a measured call.
type RawSample<P> = (
    <P as CPUProfiler>::Cycles,
    <P as CPUProfiler>::Cycles,
    <P as CPUProfiler>::Timestamp,
    <P as CPUProfiler>::Timestamp,
);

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
///     type Timestamp = u64;
///     fn elapsed_nanos(&self, t0: u64, t1: u64) -> u64 { t1.wrapping_sub(t0) }
///     fn get_cycles(&self) -> u64 { 100 }
///     fn get_sp(&self) -> usize { 0 }
///     fn get_stack_end(&self) -> usize { 0 }
///     fn read_timestamp(&self) -> u64 { 1000 }
/// }
///
/// let profiler = SampleProfiler;
/// assert_eq!(profiler.get_cycles(), 100);
/// assert_eq!(profiler.get_nanos(), 1000);
/// ```
pub trait CPUProfiler {
    /// Native cycle counter width (`u32` for ARM DWT `CYCCNT`, `u64` for RISC-V `mcycle`).
    type Cycles: CycleCount;
    /// Raw hardware timer snapshot (`Default` represents the zero epoch).
    type Timestamp: Copy + Default;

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

    /// Converts two raw timer snapshots into elapsed nanoseconds.
    ///
    /// All division and multi-word scaling for the time base lives here, so
    /// callers invoke it outside the stack-painted bracket.
    ///
    /// # Arguments
    /// * `t0` - Earlier raw timer snapshot.
    /// * `t1` - Later raw timer snapshot.
    ///
    /// # Returns
    /// * `u64` - Elapsed duration from `t0` to `t1` in nanoseconds.
    fn elapsed_nanos(&self, t0: Self::Timestamp, t1: Self::Timestamp) -> u64;

    /// Returns the current CPU cycle count at the counter's native width.
    ///
    /// # Returns
    /// * `Self::Cycles` - Current cycle counter reading.
    fn get_cycles(&self) -> Self::Cycles;

    /// Returns the current time in nanoseconds since the zero epoch.
    ///
    /// # Returns
    /// * `u64` - Current timestamp in nanoseconds.
    #[inline]
    fn get_nanos(&self) -> u64 {
        self.elapsed_nanos(Self::Timestamp::default(), self.read_timestamp())
    }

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

    /// Captures a raw hardware timer snapshot without conversion arithmetic.
    ///
    /// Bare-metal target implementations must be `#[inline(always)]` and must
    /// not call software division helpers, so no frame is pushed below `sp`
    /// inside the stack-painted bracket.
    ///
    /// # Returns
    /// * `Self::Timestamp` - Raw timer snapshot.
    fn read_timestamp(&self) -> Self::Timestamp;

    /// Resets the processor or target system.
    ///
    /// # Returns
    /// * `!` - Never returns.
    #[allow(clippy::empty_loop)]
    fn reset(&self) -> ! {
        loop {}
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
    /// Raw counter snapshots are converted after interrupts are restored and
    /// after the stack peak is read.
    ///
    /// # Arguments
    /// * `f` - Test function pointer to execute.
    ///
    /// # Returns
    /// * `TestMetrics` - Measured cycles, duration in nanoseconds, and peak stack bytes.
    #[inline(always)]
    fn run_profiled(&self, f: fn()) -> TestMetrics {
        let ((c0, c1, t0, t1), stack_peak) =
            self.disable_interrupts(|| self.run_stack(|| self.sample_raw(f)));
        TestMetrics {
            cycles: c1.elapsed(c0),
            stack_peak,
            time_ns: self.elapsed_nanos(t0, t1),
        }
    }

    /// Runs a test function within a stack-painted bracket with interrupts
    /// unmasked, returning [`TestMetrics`].
    ///
    /// Raw counter snapshots are converted after the stack peak is read.
    ///
    /// # Arguments
    /// * `f` - Test function pointer to execute.
    ///
    /// # Returns
    /// * `TestMetrics` - Measured cycles, duration in nanoseconds, and peak stack bytes.
    #[inline(always)]
    fn run_profiled_unmasked(&self, f: fn()) -> TestMetrics {
        let ((c0, c1, t0, t1), stack_peak) =
            self.run_stack(|| self.sample_raw(f));
        TestMetrics {
            cycles: c1.elapsed(c0),
            stack_peak,
            time_ns: self.elapsed_nanos(t0, t1),
        }
    }

    /// Samples raw timer and cycle counters around `f()` without conversion
    /// calls, with the timer read outermost and the cycle read innermost.
    ///
    /// # Arguments
    /// * `f` - Test function pointer to execute.
    ///
    /// # Returns
    /// * `(Self::Cycles, Self::Cycles, Self::Timestamp, Self::Timestamp)` -
    ///   Raw `(c0, c1, t0, t1)` snapshots.
    #[inline(always)]
    fn sample_raw(&self, f: fn()) -> RawSample<Self> {
        let t0 = self.read_timestamp();
        let c0 = self.get_cycles();
        f();
        let c1 = self.get_cycles();
        let t1 = self.read_timestamp();
        (c0, c1, t0, t1)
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

/// Raw ARM Cortex-M timer snapshot: the millisecond tick count reconciled with
/// any pending `SysTick` rollover, plus core cycles elapsed within the current
/// tick.
///
/// # Safety
/// This struct does not use `unsafe` code.
///
/// # Panics
/// Instantiating or accessing this struct does not panic.
///
/// # Example
/// ```
/// use control_rs_ets::profiler::CortexMTimestamp;
/// let t = CortexMTimestamp { adjusted_ms: 3, sub_cycles: 1_200 };
/// assert_eq!(t.adjusted_ms, 3);
/// assert_eq!(CortexMTimestamp::default().sub_cycles, 0);
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CortexMTimestamp {
    /// Millisecond tick count including a recovered pending rollover.
    pub adjusted_ms: u32,
    /// Core cycles elapsed since the last tick (`reload - SYST_CVR`).
    pub sub_cycles: u32,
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
    type Timestamp = u64;

    #[inline(always)]
    fn elapsed_nanos(&self, _t0: u64, _t1: u64) -> u64 {
        0
    }

    #[inline(always)]
    fn get_cycles(&self) -> u64 {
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

    #[inline(always)]
    fn read_timestamp(&self) -> u64 {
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
    reload: u32,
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
            reload: clock_frequency.saturating_div(1000).saturating_sub(1),
            ticks,
        }
    }
}

#[cfg(target_arch = "arm")]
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

/// Converts two Cortex-M timer snapshots into elapsed nanoseconds with one
/// `u64` division, borrowing one tick period when `t1.sub_cycles` is below
/// `t0.sub_cycles`. Returns `0` when `t1` precedes `t0` within one tick; a
/// zero `clock_frequency_hz` yields whole milliseconds only.
#[cfg(any(target_arch = "arm", test))]
#[inline]
fn systick_elapsed_nanos(
    t0: CortexMTimestamp,
    t1: CortexMTimestamp,
    reload: u32,
    clock_frequency_hz: u32,
) -> u64 {
    let dms = t1.adjusted_ms.wrapping_sub(t0.adjusted_ms);
    let (ms, dsub) =
        if let Some(dsub) = t1.sub_cycles.checked_sub(t0.sub_cycles) {
            (dms, dsub)
        } else {
            let Some(ms) = dms.checked_sub(1) else {
                return 0;
            };
            let deficit = t0.sub_cycles.saturating_sub(t1.sub_cycles);
            (ms, reload.saturating_add(1).saturating_sub(deficit))
        };
    let sub_ns = u64::from(dsub)
        .saturating_mul(1_000_000_000)
        .checked_div(u64::from(clock_frequency_hz))
        .unwrap_or(0);
    u64::from(ms)
        .saturating_mul(1_000_000)
        .saturating_add(sub_ns)
}

/// Builds a Cortex-M timer snapshot from a millisecond count, the `SysTick`
/// down-counter value `current` (`SYST_CVR`) and its pending flag
/// (`PENDSTSET`) using only 32-bit compares, subtraction and a wrapping
/// increment.
#[cfg(any(target_arch = "arm", test))]
#[inline(always)]
const fn systick_timestamp(
    ms: u32,
    current: u32,
    pending: bool,
    reload: u32,
) -> CortexMTimestamp {
    let adjusted_ms = if pending && current > reload / 2 {
        ms.wrapping_add(1)
    } else {
        ms
    };
    CortexMTimestamp {
        adjusted_ms,
        sub_cycles: reload.saturating_sub(current),
    }
}

#[cfg(test)]
mod tests {
    use core::cell::Cell;

    use super::*;

    struct TestProfiler {
        stack: [u32; 64],
    }

    type StepOrder = [u8; 7];

    struct OrderTraceProfiler {
        cycles: [u64; 2],
        cycle_idx: Cell<usize>,
        irq_masked: Cell<bool>,
        masked_during_clock: Cell<bool>,
        masked_during_convert: Cell<bool>,
        masked_during_paint: Cell<bool>,
        masked_during_read_peak: Cell<bool>,
        nanos: [u64; 2],
        nano_idx: Cell<usize>,
        order: Cell<StepOrder>,
        order_len: Cell<usize>,
    }

    impl TestProfiler {
        const fn new() -> Self {
            Self { stack: [0; 64] }
        }

        fn write_stack(&mut self, index: usize, val: u32) {
            if let Some(slot) = self.stack.get_mut(index) {
                *slot = val;
            }
        }
    }

    impl CPUProfiler for TestProfiler {
        type Cycles = u64;
        type Timestamp = u64;

        fn elapsed_nanos(&self, t0: u64, t1: u64) -> u64 {
            t1.wrapping_sub(t0)
        }

        fn get_cycles(&self) -> u64 {
            0
        }

        fn get_sp(&self) -> usize {
            core::ptr::addr_of!(self.stack[48]) as usize
        }

        fn get_stack_end(&self) -> usize {
            core::ptr::addr_of!(self.stack[0]) as usize
        }

        fn read_timestamp(&self) -> u64 {
            0
        }
    }

    impl OrderTraceProfiler {
        const fn new(cycles: [u64; 2], nanos: [u64; 2]) -> Self {
            Self {
                cycles,
                cycle_idx: Cell::new(0),
                irq_masked: Cell::new(false),
                masked_during_clock: Cell::new(false),
                masked_during_convert: Cell::new(true),
                masked_during_paint: Cell::new(false),
                masked_during_read_peak: Cell::new(false),
                nanos,
                nano_idx: Cell::new(0),
                order: Cell::new([0; 7]),
                order_len: Cell::new(0),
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
        type Timestamp = u64;

        fn disable_interrupts<F, R>(&self, f: F) -> R
        where
            F: FnOnce() -> R,
        {
            self.irq_masked.set(true);
            let res = f();
            self.irq_masked.set(false);
            res
        }

        fn elapsed_nanos(&self, t0: u64, t1: u64) -> u64 {
            self.push_step(5);
            self.masked_during_convert.set(self.irq_masked.get());
            t1.wrapping_sub(t0)
        }

        fn get_cycles(&self) -> u64 {
            self.push_step(3);
            self.masked_during_clock.set(self.irq_masked.get());
            let idx = self.cycle_idx.get();
            self.cycle_idx.set(idx.saturating_add(1));
            self.cycles.get(idx & 1).copied().unwrap_or(0)
        }

        fn get_sp(&self) -> usize {
            64
        }

        fn get_stack_end(&self) -> usize {
            0
        }

        unsafe fn paint_stack(&self, _sp: usize) {
            self.push_step(1);
            self.masked_during_paint.set(self.irq_masked.get());
        }

        unsafe fn read_stack_peak(&self, _sp: usize) -> u32 {
            self.push_step(4);
            self.masked_during_read_peak.set(self.irq_masked.get());
            12
        }

        fn read_timestamp(&self) -> u64 {
            self.push_step(2);
            let idx = self.nano_idx.get();
            self.nano_idx.set(idx.saturating_add(1));
            self.nanos.get(idx & 1).copied().unwrap_or(0)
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
    }

    #[test]
    fn test_mock_profiler_defaults() {
        let profiler = MockProfiler;
        assert_eq!(profiler.get_cycles(), 0);
        assert_eq!(profiler.read_timestamp(), 0);
        assert_eq!(profiler.elapsed_nanos(5, 9), 0);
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
        let clock = 600_000_000_u32;
        let reload = clock / 1000 - 1; // 599_999 cycles

        // Before the rollover the counter is 5 cycles from zero at 10 ms.
        // After it, the counter has reloaded (`reload - 10`) but the masked
        // `SysTick()` has not counted the tick yet (`PENDSTSET` set).
        let naive = |ms: u32, current: u32| {
            u64::from(ms) * 1_000_000
                + u64::from(reload - current) * 1_000_000_000 / u64::from(clock)
        };
        assert_eq!(naive(10, 5), 10_999_990);
        assert_eq!(naive(10, reload - 10), 10_000_016);

        let before = systick_timestamp(10, 5, false, reload);
        let after = systick_timestamp(10, reload - 10, true, reload);
        assert_eq!(
            after,
            CortexMTimestamp {
                adjusted_ms: 11,
                sub_cycles: 10,
            }
        );
        // 16 cycles elapse across the rollover: forward, not backward.
        assert_eq!(systick_elapsed_nanos(before, after, reload, clock), 26);

        // No pending rollover: sub-cycles count down from `reload`.
        assert_eq!(
            systick_timestamp(7, reload - 100, false, reload),
            CortexMTimestamp {
                adjusted_ms: 7,
                sub_cycles: 100,
            }
        );
        // Pending set after the counter read near zero: no extra tick.
        assert_eq!(
            systick_timestamp(7, 5, true, reload),
            CortexMTimestamp {
                adjusted_ms: 7,
                sub_cycles: reload - 5,
            }
        );
        // The millisecond count wraps at the 32-bit boundary.
        assert_eq!(
            systick_timestamp(u32::MAX, reload, true, reload).adjusted_ms,
            0
        );
    }

    #[test]
    fn test_systick_nanos_boundary_cases() {
        let clock = 600_000_000_u32;
        let reload = clock / 1000 - 1;
        let ts = |adjusted_ms, sub_cycles| CortexMTimestamp {
            adjusted_ms,
            sub_cycles,
        };
        let elapsed = |t0, t1| systick_elapsed_nanos(t0, t1, reload, clock);
        // Sub-microsecond: 1 cycle truncates to 1 ns, 600 cycles is 1 us.
        assert_eq!(elapsed(ts(3, 1_000), ts(3, 1_001)), 1);
        assert_eq!(elapsed(ts(3, 1_000), ts(3, 1_600)), 1_000);
        // Across one tick without borrow.
        assert_eq!(elapsed(ts(3, 1_000), ts(4, 1_600)), 1_001_000);
        // Across one tick with borrow: 599_000 + 600 cycles.
        assert_eq!(elapsed(ts(3, 1_000), ts(4, 600)), 999_333);
        // Backward within one tick clamps to zero without integer underflow.
        assert_eq!(elapsed(ts(3, 1_600), ts(3, 1_000)), 0);
        // Millisecond counter wrap.
        assert_eq!(elapsed(ts(u32::MAX, 0), ts(1, 600)), 2_001_000);
        // Zero epoch: whole ticks plus sub-tick cycles.
        assert_eq!(
            elapsed(CortexMTimestamp::default(), ts(12, 345_678)),
            12_576_130
        );
        // Sub-1 MHz clock, and a zero clock yielding whole milliseconds only.
        assert_eq!(
            systick_elapsed_nanos(ts(5, 0), ts(5, 50), 499, 500_000),
            100_000
        );
        assert_eq!(
            systick_elapsed_nanos(ts(1, 0), ts(3, 50), 100, 0),
            2_000_000
        );
    }

    #[test]
    fn test_run_profiled_composition() {
        let p = OrderTraceProfiler::new([1000, 1500], [10_000, 15_000]);
        let metrics = p.run_profiled(|| {});
        assert_eq!(metrics.cycles, 500);
        assert_eq!(metrics.time_ns, 5_000);
        assert_eq!(metrics.stack_peak, 12);
        // Order: 1=paint_stack, 2=read_timestamp(t0), 3=get_cycles(c0),
        // 3=get_cycles(c1), 2=read_timestamp(t1), 4=read_stack_peak,
        // 5=elapsed_nanos
        assert_eq!(p.order.get(), [1, 2, 3, 3, 2, 4, 5]);
        assert!(p.masked_during_paint.get());
        assert!(p.masked_during_clock.get());
        assert!(p.masked_during_read_peak.get());
        assert!(!p.masked_during_convert.get());
    }

    #[test]
    fn test_run_profiled_unmasked_composition() {
        let p = OrderTraceProfiler::new([2000, 2800], [20_000, 28_000]);
        let metrics = p.run_profiled_unmasked(|| {});
        assert_eq!(metrics.cycles, 800);
        assert_eq!(metrics.time_ns, 8_000);
        assert_eq!(metrics.stack_peak, 12);
        assert_eq!(p.order.get(), [1, 2, 3, 3, 2, 4, 5]);
        assert!(!p.masked_during_paint.get());
        assert!(!p.masked_during_clock.get());
        assert!(!p.masked_during_read_peak.get());
        assert!(!p.masked_during_convert.get());
    }

    #[test]
    fn test_cycle_count_wrap_around() {
        assert_eq!(5_u32.elapsed(u32::MAX - 9), 15);
        assert_eq!(0_u32.elapsed(u32::MAX), 1);
        assert_eq!(100_u32.elapsed(100), 0);
        assert_eq!(5_u64.elapsed(u64::MAX - 9), 15);
        assert_eq!(0_u64.elapsed(u64::MAX), 1);
    }

    #[test]
    fn test_sample_raw_returns_unconverted_snapshots() {
        let p = OrderTraceProfiler::new([40, 90], [700, 1_900]);
        assert_eq!(p.sample_raw(|| {}), (40, 90, 700, 1_900));
        assert_eq!(p.order.get(), [2, 3, 3, 2, 0, 0, 0]);
        assert_eq!(p.get_nanos(), 700);
    }
}
