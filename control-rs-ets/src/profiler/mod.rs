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
    fn exit(&self) -> ! {
        loop {
            core::hint::spin_loop();
        }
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
    ///   return the lower bound of the valid writable stack allocation;
    ///   unaligned bounds are clamped inward to 4-byte boundaries.
    /// * Bare-metal target overrides must be `#[inline(always)]` and use
    ///   `options(nostack)` inline assembly so no stack frame is pushed below
    ///   `sp`.
    #[inline(always)]
    unsafe fn paint_stack(&self, sp: usize) {
        let stack_end_ptr = self.get_stack_end().saturating_add(3) & !0x3;
        let aligned_sp = sp & !0x3;
        if aligned_sp > stack_end_ptr {
            let mut ptr = stack_end_ptr as *mut u32;
            let limit_ptr = aligned_sp as *mut u32;
            while ptr < limit_ptr {
                // SAFETY: Caller guarantees `[stack_end_ptr, sp)` is valid unused stack memory,
                // and bounds are clamped inward to 4-byte aligned addresses.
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
    ///   painted with `paint_stack(sp)` before this call.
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
    fn reset(&self) -> ! {
        loop {
            core::hint::spin_loop();
        }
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

#[cfg(target_arch = "arm")]
mod cortex_m;
#[cfg(any(target_arch = "riscv32", target_arch = "riscv64"))]
mod riscv;

#[cfg(target_arch = "arm")]
pub use cortex_m::CortexMProfiler;
#[cfg(any(target_arch = "riscv32", target_arch = "riscv64"))]
pub use riscv::RiscvProfiler;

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

    type StepOrder = [u8; 7];
    type TestStack = core::cell::UnsafeCell<[u32; 64]>;

    struct TestProfiler {
        stack: TestStack,
    }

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
            Self {
                stack: core::cell::UnsafeCell::new([0; 64]),
            }
        }

        fn write_stack(&mut self, index: usize, val: u32) {
            if let Some(slot) = self.stack.get_mut().get_mut(index) {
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
            self.stack.get().cast::<u32>().wrapping_add(48) as usize
        }

        fn get_stack_end(&self) -> usize {
            self.stack.get() as usize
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
        assert_eq!(profiler.stack.get_mut()[48], 0x1122_3344);
        assert_eq!(profiler.stack.get_mut()[49], 0x5566_7788);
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
        // Pending at exact half-reload boundary: strictly greater than reload/2 triggers adjustment.
        assert_eq!(
            systick_timestamp(7, reload / 2, true, reload),
            CortexMTimestamp {
                adjusted_ms: 7,
                sub_cycles: reload - reload / 2,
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

    #[test]
    fn test_paint_stack_unaligned_and_degenerate_bounds() {
        type GuardWords = core::cell::UnsafeCell<[u32; 8]>;

        struct GuardProfiler {
            buf: GuardWords,
            start_offset: Cell<usize>,
        }

        impl CPUProfiler for GuardProfiler {
            type Cycles = u32;
            type Timestamp = u64;

            fn disable_interrupts<F: FnOnce() -> R, R>(&self, f: F) -> R {
                f()
            }
            fn elapsed_nanos(&self, _: u64, _: u64) -> u64 {
                0
            }
            fn exit(&self) -> ! {
                panic!("exit")
            }
            fn get_cycles(&self) -> u32 {
                0
            }
            fn get_sp(&self) -> usize {
                0
            }
            fn get_stack_end(&self) -> usize {
                self.buf.get() as usize + self.start_offset.get()
            }
            fn read_timestamp(&self) -> u64 {
                0
            }
            fn reset(&self) -> ! {
                panic!("reset")
            }
        }

        let p = GuardProfiler {
            buf: core::cell::UnsafeCell::new([0xAAAA_AAAA; 8]),
            start_offset: Cell::new(1),
        };
        let base = p.buf.get() as usize;

        // Degenerate ranges (`sp < stack_end`, `sp == stack_end`, sub-word) are no-ops.
        for sp_off in [0_usize, 1, 3] {
            // SAFETY: `[base + 1, base + sp_off)` is within `p.buf`.
            unsafe { p.paint_stack(base + sp_off) };
            // SAFETY: No concurrent access to `p.buf`.
            let words = unsafe { *p.buf.get() };
            assert_eq!(words, [0xAAAA_AAAA; 8]);
        }

        // Unaligned bounds clamp inward: `[base + 1, base + 30)` -> `[base + 4, base + 28)`.
        // SAFETY: `[base + 1, base + 30)` lies inside the 32-byte `p.buf`.
        unsafe { p.paint_stack(base + 30) };
        // SAFETY: No concurrent access to `p.buf`.
        let words = unsafe { *p.buf.get() };
        assert_eq!(words[0], 0xAAAA_AAAA);
        assert_eq!(words[1..7], [0xCDCD_CDCD; 6]);
        assert_eq!(words[7], 0xAAAA_AAAA);
    }
}
