//! Hardware execution abstraction and CPU profiling for ETS tests.
//!
//! # Description
//!
//! This module provides the `CPUProfiler` trait and architecture-specific implementations
//! to measure hardware performance metrics (such as clock cycles, timing and stack consumption)
//! during ETS tests.
//!
//! # Core Concepts
//!
//! - **CPU Profiler Trait**: A target-agnostic interface to retrieve low-level system performance metrics.
//! - **Stack Tracking**: Functions (`paint_stack` and `read_stack_peak`) paint the unused stack area
//!   with sentinel bytes to compute high-water-mark stack usage safely.
//! - **Platform Implementations**: Cortex-M DWT-based and RISC-V CSR-based profiling structures.

/// Maximum number of retries for reading `SysTick` before falling back to whole-millisecond ticks.
pub const MAX_SYSTICK_RETRIES: usize = 8;

/// Performance metrics measured during a test execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TestMetrics {
    /// Number of elapsed CPU cycles.
    pub cycles: u64,
    /// Peak stack usage in bytes.
    pub stack_peak: u32,
    /// Elapsed wall-clock time in nanoseconds.
    pub time_ns: u64,
}

/// Target-specific utilities for CPU profiling, stack tracking and interrupt management during ETS tests.
///
/// This trait provides a target-agnostic interface to low-level hardware features, allowing the
/// ETS to execute test functions in a controlled environment, gather cycle counts and
/// safely measure stack usage. By encapsulating architecture-specific inline assembly and memory-mapped
/// I/O operations, this trait helps prevent safety issues in the Server's core logic.
///
/// # Safety
/// Implementors must ensure that architecture-specific profiling operations (like reading CSRs or memory mapped registers)
/// do not cause undefined behavior or violate memory safety.
///
/// # Panics
/// Implementations of this trait do not panic under normal usage, except when resetting or exiting the system.
///
/// # Example
/// ```
/// use control_rs_ets::profiler::CPUProfiler;
///
/// struct MockProfiler;
/// impl CPUProfiler for MockProfiler {
///     fn get_cycles(&self) -> u64 { 100 }
///     fn get_nanos(&self) -> u64 { 1000 }
///     fn get_sp(&self) -> usize { 0 }
///     fn get_stack_end(&self) -> usize { 0 }
/// }
///
/// let profiler = MockProfiler;
/// assert_eq!(profiler.get_cycles(), 100);
/// assert_eq!(profiler.get_nanos(), 1000);
/// ```
pub trait CPUProfiler {
    /// Whether this profiler has a cycle-accurate hardware clock.
    /// Returns false on architectures lacking DWT or cycle counters (for example, ARMv6-M).
    fn has_clock(&self) -> bool {
        true
    }

    /// Bit width $w$ of the hardware cycle counter (`32` for DWT/`mpccr`, `64` for RISC-V `mcycle`, `0` when absent).
    fn counter_width(&self) -> u8 {
        if self.has_clock() { 64 } else { 0 }
    }

    /// Board identifier reported in `Telemetry::TargetInfo`; `0` when the
    /// profiler does not know the board.
    fn board_id(&self) -> u16 {
        0
    }

    /// Core clock frequency in hertz reported in `Telemetry::TargetInfo`;
    /// `0` when unknown.
    fn core_clock_hz(&self) -> u32 {
        0
    }

    /// Disables interrupts and runs the given closure, returning its result.
    ///
    /// This ensures that the test function is executed without interruption, preventing context
    /// switches or interrupt service routines from corrupting the timing/cycle measurements.
    ///
    /// # Generic Arguments
    /// * `F` - A closure with no arguments.
    /// * `R` - Return type of the closure.
    ///
    /// # Arguments
    /// * `f` - The execution closure.
    ///
    /// # Returns
    /// * `R` - The value returned by the execution closure.
    fn disable_interrupts<F, R>(&self, f: F) -> R
    where
        F: FnOnce() -> R,
    {
        f()
    }

    /// Disables interrupts permanently.
    ///
    /// This is typically called during a panic or a critical failure condition to halt all regular
    /// target activity and prevent interrupts from interfering with failure telemetry transmission.
    fn disable_interrupts_permanently(&self) {}

    /// Exits the application/environment using target-specific mechanisms.
    ///
    /// Useful for virtualized targets (like QEMU) to signal termination back to the host machine.
    ///
    /// # Returns
    /// * `!` - This function never returns.
    #[allow(clippy::empty_loop)]
    fn exit(&self) -> ! {
        loop {}
    }

    /// FPU capability bits reported in `Telemetry::TargetInfo`: bit 0 single
    /// precision, bit 1 double precision. The default derives them from the
    /// compilation target.
    fn fpu_flags(&self) -> u8 {
        fpu_flags_from(
            cfg!(target_abi = "eabihf"),
            cfg!(target_feature = "f"),
            cfg!(target_feature = "d"),
        )
    }

    /// Get the current CPU cycle count.
    ///
    /// Used by the Server to calculate the clock cycles spent running a test.
    ///
    /// # Returns
    /// * `u64` - The current clock cycle count.
    fn get_cycles(&self) -> u64;

    /// Get the current time in nanoseconds.
    ///
    /// Used to compute elapsed wall-clock execution time of tests and timestamp telemetry logs.
    ///
    /// # Returns
    /// * `u64` - The current timestamp in nanoseconds.
    fn get_nanos(&self) -> u64;

    /// Get the current stack pointer.
    ///
    /// Used as a reference point for painting and reading stack usage.
    ///
    /// # Returns
    /// * `usize` - The memory address representing the stack pointer.
    fn get_sp(&self) -> usize;

    /// Get the end of the current stack.
    ///
    /// Returns the address of the bottom (end) of the stack area.
    ///
    /// # Returns
    /// * `usize` - The memory address representing the bottom of the stack area.
    fn get_stack_end(&self) -> usize;

    /// Paints the stack from `get_stack_end()` up to the given stack pointer `sp`.
    ///
    /// Writes a sentinel value (`0xCDCD_CDCD`) to unused stack space from the bottom (end) of the stack
    /// up to the active stack pointer `sp` (zero-floor watermarking).
    ///
    /// # Arguments
    /// * `sp` - The active stack pointer.
    ///
    /// # Critical Implementor Pattern & Safety Notice
    ///
    /// **WARNING TO TARGET IMPLEMENTORS:**
    /// Custom target implementations of `paint_stack` **MUST NOT** allocate a stack frame below `sp`
    /// while writing sentinels up to `sp`.
    ///
    /// If an implementation pushes registers (such as return address `LR` on ARM or `ra` on RISC-V, or
    /// callee-saved registers) to the stack below `sp` via standard function prologues (for example, `#[inline(never)]`),
    /// painting memory up to `sp` will overwrite its own return address with `0xCDCD_CDCD`. When the function
    /// attempts to return, the CPU will branch to `0xCDCD_CDCD` and trigger an immediate `HardFault` or trap!
    ///
    /// Bare-metal target implementations (such as `CortexMProfiler` and `RiscvProfiler`) MUST follow the
    /// zero-frame inline assembly pattern:
    /// - Mark the implementation `#[inline(always)]`.
    /// - Use inline assembly (`core::arch::asm!`) with `options(nostack)`.
    /// - Restrict assembly operations to scratch registers.
    /// - Or implement as a dedicated naked/assembly routine.
    ///
    /// # Safety
    ///
    /// This function writes directly to the stack memory range. The caller MUST ensure the following conditions are met:
    ///
    /// * The stack pointer `sp` is valid and represents the active stack pointer.
    /// * The stack bounds returned by `get_stack_end()` map to a valid memory region allocated for the stack.
    /// * The stack memory between `get_stack_end()` and `sp` is safe to overwrite with sentinel values (`0xCDCD_CDCD`).
    /// * The memory range is mutable and can be safely written to using volatile writes or store instructions without triggering memory faults.
    #[inline(always)]
    unsafe fn paint_stack(&self, sp: usize) {
        let stack_end_ptr = self.get_stack_end();
        let limit = sp;

        if limit > stack_end_ptr {
            let mut ptr = stack_end_ptr as *mut u32;
            let limit_ptr = limit as *mut u32;

            while ptr < limit_ptr {
                // SAFETY: The safety invariant of `paint_stack` guarantees that `ptr` to `limit_ptr`
                // falls within the bounds of the allocated stack and does not overlap with any active
                // stack frames above `sp`. Using `write_volatile` prevents the compiler from optimizing out these writes.
                unsafe {
                    core::ptr::write_volatile(ptr, 0xCDCD_CDCD);
                    ptr = ptr.add(1);
                }
            }
        }
    }

    /// Reads the peak stack usage (in bytes) since the stack was painted, relative to the given stack pointer.
    ///
    /// Scans the stack space from the bottom (end) upward, looking for the first memory address that no longer
    /// contains the sentinel value (`0xCDCD_CDCD`). The difference between `sp` and this address is returned.
    ///
    /// # Arguments
    /// * `sp` - The active stack pointer.
    ///
    /// # Returns
    /// * `u32` - The peak stack usage in bytes.
    ///
    /// # Safety
    ///
    /// This function reads directly from the stack memory range. The caller MUST ensure the following conditions are met:
    ///
    /// * The stack has been previously painted with the `paint_stack` function.
    /// * The stack pointer `sp` matches the original reference point when the stack was painted.
    /// * The stack bounds returned by `get_stack_end()` remain valid.
    /// * Stack contents are unchanged by reading.
    /// * The painted memory is not corrupted or overwritten by other unrelated operations in the meantime.
    #[inline(never)] // Crucial for predictable stack frame analysis
    unsafe fn read_stack_peak(&self, sp: usize) -> u32 {
        let stack_end_ptr = self.get_stack_end();
        if sp <= stack_end_ptr {
            return 0;
        }
        let mut ptr = stack_end_ptr as *const u32;
        let limit_ptr = sp as *const u32;

        while ptr < limit_ptr {
            // SAFETY: The caller guarantees that the memory range between `stack_end_ptr` and `limit_ptr`
            // has been painted and is safe to read. Using `read_volatile` prevents optimization/caching of the reads.
            let is_sentinel =
                unsafe { core::ptr::read_volatile(ptr) == 0xCDCD_CDCD };
            if !is_sentinel {
                break;
            }
            // SAFETY: The bounds check in the loop condition (`ptr < limit_ptr`) ensures that
            // incrementing the pointer by 1 stays within the valid stack memory bounds.
            unsafe {
                ptr = ptr.add(1);
            }
        }

        let lowest_address = ptr as usize;
        sp.checked_sub(lowest_address)
            .and_then(|diff| u32::try_from(diff).ok())
            .unwrap_or(0)
    }

    /// Resets the CPU/system.
    ///
    /// # Returns
    /// * `!` - This function never returns.
    #[allow(clippy::empty_loop)]
    fn reset(&self) -> ! {
        loop {}
    }

    /// Runs a test function and returns elapsed `(cycles, nanoseconds)`, with cycles masked to the counter width.
    #[inline(never)]
    fn run_clock(&self, f: fn()) -> (u64, u64) {
        let c0 = self.get_cycles();
        let t0 = self.get_nanos();
        f();
        let t1 = self.get_nanos();
        let c1 = self.get_cycles();
        let mask = match self.counter_width() {
            0 => 0,
            w if w >= 64 => u64::MAX,
            w => (1u64 << w).wrapping_sub(1),
        };
        ((c1.wrapping_sub(c0)) & mask, t1.saturating_sub(t0))
    }

    /// Executes a closure inside a stack-painted bracket, returning the closure result and peak stack usage in bytes.
    fn run_stack<F, R>(&self, f: F) -> (R, u32)
    where
        F: FnOnce() -> R,
    {
        let sp = self.get_sp();
        // SAFETY: paint_stack enforces safety margins to protect active stack frames.
        unsafe {
            self.paint_stack(sp);
        }
        let res = f();
        // SAFETY: read_stack_peak queries relative to the same sp reference point.
        let peak = unsafe { self.read_stack_peak(sp) };
        (res, peak)
    }

    /// Runs a test function within an interrupt-isolated and stack-painted bracket, returning `TestMetrics`.
    fn run_profiled(&self, f: fn()) -> TestMetrics {
        let ((cycles, time_ns), stack_peak) =
            self.disable_interrupts(|| self.run_stack(|| self.run_clock(f)));
        TestMetrics {
            cycles,
            stack_peak,
            time_ns,
        }
    }

    /// Runs a test function within a stack-painted bracket with interrupts unmasked, returning `TestMetrics`.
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

/// Mock CPU profiler for host-side testing and simulation.
#[derive(Debug, Clone, Copy, Default)]
pub struct HostCPUProfiler;

/// Hardware reading snapshot from ARM Cortex-M `SysTick` down-counter and status.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SysTickReading {
    /// The current 24-bit down-counter value (`SYST_CVR`).
    pub current: u32,
    /// Whether the `SysTick` exception is pending in ICSR (`PENDSTSET`).
    pub pending: bool,
}

impl CPUProfiler for HostCPUProfiler {
    fn get_cycles(&self) -> u64 {
        0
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

    unsafe fn paint_stack(&self, _sp: usize) {}

    unsafe fn read_stack_peak(&self, _sp: usize) -> u32 {
        0
    }
}

/// Target-specific implementation of `CPUProfiler` for ARM Cortex-M microcontrollers.
///
/// This structure tracks execution cycles using the ARM DWT (Data Watchpoint and Trace) cycle
/// counter, measures elapsed time using the SysTick timer and inspects the stack using linker symbols.
#[cfg(target_arch = "arm")]
pub struct CortexMProfiler {
    clock_frequency: u32,
    ticks: &'static core::sync::atomic::AtomicU32,
}

#[cfg(target_arch = "arm")]
impl CortexMProfiler {
    /// Creates a new `CortexMProfiler` instance.
    ///
    /// # Arguments
    /// * `clock_frequency` - CPU core clock frequency in Hz.
    /// * `ticks` - A static reference to an atomic millisecond counter updated by SysTick.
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
    fn has_clock(&self) -> bool {
        cfg!(target_has_atomic = "ptr")
    }

    fn counter_width(&self) -> u8 {
        if self.has_clock() { 32 } else { 0 }
    }

    fn core_clock_hz(&self) -> u32 {
        self.clock_frequency
    }

    fn disable_interrupts<F, R>(&self, f: F) -> R
    where
        F: FnOnce() -> R,
    {
        cortex_m::interrupt::free(|_| f())
    }

    fn disable_interrupts_permanently(&self) {
        cortex_m::interrupt::disable();
    }

    fn get_cycles(&self) -> u64 {
        #[cfg(target_has_atomic = "ptr")]
        {
            cortex_m::peripheral::DWT::cycle_count() as u64
        }
        #[cfg(not(target_has_atomic = "ptr"))]
        {
            0
        }
    }

    fn get_nanos(&self) -> u64 {
        let reload =
            self.clock_frequency.saturating_div(1000).saturating_sub(1);
        for _ in 0..MAX_SYSTICK_RETRIES {
            let ms1 = u64::from(
                self.ticks.load(core::sync::atomic::Ordering::Relaxed),
            );
            let current = cortex_m::peripheral::SYST::get_current();
            let icsr =
                unsafe { core::ptr::read_volatile(0xE000_ED04 as *const u32) };
            cortex_m::asm::isb();
            let ms2 = u64::from(
                self.ticks.load(core::sync::atomic::Ordering::Relaxed),
            );
            if ms1 == ms2 {
                let reading = SysTickReading {
                    current,
                    pending: (icsr & (1 << 26)) != 0,
                };
                return calculate_systick_nanos(
                    ms1,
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

    fn get_sp(&self) -> usize {
        let sp: usize;
        // SAFETY: Reading the active stack pointer `sp` using inline assembly does not write to
        // memory, affect any active stack frames or corrupt processor flags. The assembly options
        // `nomem` and `nostack` verify these constraints.
        unsafe {
            core::arch::asm!("mov {}, sp", out(reg) sp, options(nomem, nostack, preserves_flags));
        }
        sp
    }

    fn get_stack_end(&self) -> usize {
        // SAFETY: The external static variable `_stack_end` is provided by the linker script (generated by
        // `build.rs` as the limit of the FLASH/RAM boundaries). It is safe to take the address of this
        // symbol because it is treated strictly as a numeric boundary address, not as a dereferenced u32 value.
        unsafe extern "C" {
            static mut _stack_end: u32;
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
        let sentinel: u32 = 0xCDCD_CDCD;
        let ptr = stack_end;
        // Zero-frame stack painting:
        // CRITICAL: Uses `options(nostack)` and scratch registers so that no stack frame
        // is pushed below `sp`. Memory from `stack_end` up to `sp` is painted with sentinels.
        unsafe {
            core::arch::asm!(
                "2:",
                "cmp {ptr}, {sp}",
                "bhs 3f",
                "str {sentinel}, [{ptr}]",
                "adds {ptr}, {ptr}, #4",
                "b 2b",
                "3:",
                ptr = inout(reg) ptr => _,
                sp = in(reg) sp,
                sentinel = in(reg) sentinel,
                options(nostack),
            );
        }
    }
}

/// Target-specific implementation of `CPUProfiler` for RISC-V targets.
///
/// This structure tracks execution cycles using the RISC-V `mcycle` CSR register,
/// measures elapsed time using the `time` CSR register and calculates stack limits using linker-defined variables.
#[cfg(any(target_arch = "riscv32", target_arch = "riscv64"))]
pub struct RiscvProfiler {
    clock_frequency: u32,
}

#[cfg(any(target_arch = "riscv32", target_arch = "riscv64"))]
impl RiscvProfiler {
    /// Creates a new `RiscvProfiler` instance.
    ///
    /// # Arguments
    /// * `clock_frequency` - Timer/CSR ticking frequency in Hz.
    ///
    /// # Returns
    /// * `Self` - RISC-V profiler instance.
    #[must_use]
    pub const fn new(clock_frequency: u32) -> Self {
        Self { clock_frequency }
    }
}

#[cfg(any(target_arch = "riscv32", target_arch = "riscv64"))]
impl CPUProfiler for RiscvProfiler {
    fn counter_width(&self) -> u8 {
        64
    }

    fn core_clock_hz(&self) -> u32 {
        self.clock_frequency
    }

    fn disable_interrupts<F, R>(&self, f: F) -> R
    where
        F: FnOnce() -> R,
    {
        // SAFETY: Disabling and enabling global interrupts via the RISC-V status register (mstatus) is
        // safe because it does not violate memory safety or cause undefined behavior. The state
        // of the global interrupts is restored once the critical section code (the closure `f`) completes.
        unsafe {
            riscv::interrupt::disable();
        }
        let res = f();
        // SAFETY: Re-enabling interrupts is safe to restore normal execution flow.
        unsafe {
            riscv::interrupt::enable();
        }
        res
    }

    fn disable_interrupts_permanently(&self) {
        // SAFETY: Disabling global interrupts permanently is safe and ensures that no ISR executes
        // during panic/failure recovery.
        unsafe {
            riscv::interrupt::disable();
        }
    }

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

    fn get_nanos(&self) -> u64 {
        #[cfg(target_arch = "riscv32")]
        let ticks = riscv::register::time::read64();
        #[cfg(target_arch = "riscv64")]
        let ticks = riscv::register::time::read() as u64;

        (ticks as u64).saturating_mul(1_000_000_000)
            / (self.clock_frequency as u64)
    }

    fn get_sp(&self) -> usize {
        let sp: usize;
        // SAFETY: Reading the active stack pointer `sp` using inline assembly does not write to
        // memory, affect any active stack frames or corrupt processor flags. The assembly options
        // `nomem` and `nostack` verify these constraints.
        unsafe {
            core::arch::asm!("mv {}, sp", out(reg) sp, options(nomem, nostack, preserves_flags));
        }
        sp
    }

    fn get_stack_end(&self) -> usize {
        // SAFETY: The external symbol `_profiler_stack_start` is provided by the RISC-V linker
        // configuration. It is safe to take the address of this static symbol to perform pointer arithmetic
        // because it is treated strictly as a numeric boundary, not as a dereferenced value.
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
        let sentinel: u32 = 0xCDCD_CDCD;
        let ptr = stack_end;
        // Zero-frame stack painting:
        // CRITICAL: Uses `options(nostack)` and scratch registers so that no stack frame
        // is pushed below `sp`. Memory from `stack_end` up to `sp` is painted with sentinels.
        unsafe {
            core::arch::asm!(
                "2:",
                "bgeu {ptr}, {sp}, 3f",
                "sw {sentinel}, 0({ptr})",
                "addi {ptr}, {ptr}, 4",
                "j 2b",
                "3:",
                ptr = inout(reg) ptr => _,
                sp = in(reg) sp,
                sentinel = in(reg) sentinel,
                options(nostack),
            );
        }
    }
}

/// FPU capability bits for the given target properties: bit 0 is set for a
/// hard-float ABI or the single-precision feature, bit 1 for double precision.
#[must_use]
const fn fpu_flags_from(
    hard_float_abi: bool,
    single: bool,
    double: bool,
) -> u8 {
    match (hard_float_abi || single, double) {
        (false, false) => 0b00,
        (true, false) => 0b01,
        (false, true) => 0b10,
        (true, true) => 0b11,
    }
}

/// Calculates wall-clock nanoseconds from a `SysTick` reading and millisecond ticks,
/// reconciling pending counter rollovers.
#[must_use]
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
    let cycles_per_us = u64::from(clock_frequency_hz) / 1_000_000;
    let fractional_us =
        u64::from(cycles).checked_div(cycles_per_us).unwrap_or(0);
    let us = adjusted_ms
        .saturating_mul(1000)
        .saturating_add(fractional_us);
    us.saturating_mul(1000)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestProfiler {
        stack: [u32; 64],
    }

    struct ModuloTestProfiler {
        readings: [u64; 2],
        nanos: [u64; 2],
        read_idx: core::cell::Cell<usize>,
        nanos_idx: core::cell::Cell<usize>,
        width: u8,
    }

    impl TestProfiler {
        fn new() -> Self {
            Self { stack: [0; 64] }
        }
        fn write_stack(&mut self, index: usize, val: u32) {
            if let Some(slot) = self.stack.get_mut(index) {
                *slot = val;
            }
        }
    }

    impl CPUProfiler for TestProfiler {
        fn get_cycles(&self) -> u64 {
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

    impl ModuloTestProfiler {
        fn new(readings: [u64; 2], nanos: [u64; 2], width: u8) -> Self {
            Self {
                readings,
                nanos,
                read_idx: core::cell::Cell::new(0),
                nanos_idx: core::cell::Cell::new(0),
                width,
            }
        }
    }

    impl CPUProfiler for ModuloTestProfiler {
        fn counter_width(&self) -> u8 {
            self.width
        }
        fn get_cycles(&self) -> u64 {
            let idx = self.read_idx.get();
            self.read_idx.set(idx.wrapping_add(1));
            self.readings.get(idx & 1).copied().unwrap_or(0)
        }
        fn get_nanos(&self) -> u64 {
            let idx = self.nanos_idx.get();
            self.nanos_idx.set(idx.wrapping_add(1));
            self.nanos.get(idx & 1).copied().unwrap_or(0)
        }
        fn get_sp(&self) -> usize {
            0
        }
        fn get_stack_end(&self) -> usize {
            0
        }
    }

    #[test]
    fn test_default_profiler_methods() {
        let mut profiler = TestProfiler::new();

        assert!(profiler.has_clock());
        assert_eq!(profiler.board_id(), 0);
        assert_eq!(profiler.core_clock_hz(), 0);

        let val = profiler.disable_interrupts(|| 42);
        assert_eq!(val, 42);

        profiler.disable_interrupts_permanently();

        let sp = profiler.get_sp();
        unsafe {
            profiler.paint_stack(sp);
        }

        let peak = unsafe { profiler.read_stack_peak(sp) };
        assert_eq!(peak, 0);

        // Incremental stack clobbers test 4-byte resolution and zero floor:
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
    fn test_host_cpu_profiler_defaults() {
        let profiler = HostCPUProfiler;
        assert_eq!(profiler.get_cycles(), 0);
        assert_eq!(profiler.get_nanos(), 0);
        assert_eq!(profiler.get_sp(), 0);
        assert_eq!(profiler.get_stack_end(), 0);
        assert!(profiler.has_clock());
        assert_eq!(profiler.board_id(), 0);
        assert_eq!(profiler.core_clock_hz(), 0);
        unsafe {
            profiler.paint_stack(0);
            assert_eq!(profiler.read_stack_peak(0), 0);
        }
    }

    #[test]
    fn fpu_flags_combine_abi_single_and_double_precision() {
        let cases = [
            (false, false, false, 0b00),
            (true, false, false, 0b01),
            (false, true, false, 0b01),
            (true, true, false, 0b01),
            (false, false, true, 0b10),
            (true, false, true, 0b11),
            (false, true, true, 0b11),
            (true, true, true, 0b11),
        ];
        for (abi, single, double, want) in cases {
            assert_eq!(
                fpu_flags_from(abi, single, double),
                want,
                "{abi} {single} {double}"
            );
        }
    }

    #[test]
    fn the_default_fpu_flags_describe_the_compilation_target() {
        let expected = fpu_flags_from(
            cfg!(target_abi = "eabihf"),
            cfg!(target_feature = "f"),
            cfg!(target_feature = "d"),
        );
        assert_eq!(TestProfiler::new().fpu_flags(), expected);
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
            let microsecond = ms_before * 1000
                + u64::from(cycles) / u64::from(clock_freq / 1_000_000);
            microsecond * 1000
        };
        assert_eq!(naive_before, 10_999_000);

        let ms_after = 10u64;
        let current_after = reload - 10;
        let icsr_pending = true;

        let naive_after = {
            let cycles = reload - current_after;
            let microsecond = ms_after * 1000
                + u64::from(cycles) / u64::from(clock_freq / 1_000_000);
            microsecond * 1000
        };
        assert_eq!(naive_after, 10_000_000);

        assert!(
            naive_after < naive_before,
            "Flaw confirmed: naive SysTick calculation stepped backwards in time ({naive_after} < {naive_before})"
        );
        let time_regression_ns = naive_before - naive_after;
        assert_eq!(
            time_regression_ns, 999_000,
            "Naive implementation suffered a 999 microsecond backward retrograde glitch"
        );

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

        assert_eq!(hardened_before, 10_999_000);
        assert_eq!(hardened_after, 11_000_000);
        assert!(
            hardened_after > hardened_before,
            "Hardened implementation must advance monotonically across rollover ({hardened_after} > {hardened_before})"
        );
    }

    #[test]
    fn test_systick_nanos_boundary_cases() {
        let clock_freq = 600_000_000u32;
        let reload = clock_freq / 1000 - 1;

        let at_start = calculate_systick_nanos(
            5,
            SysTickReading {
                current: reload,
                pending: false,
            },
            reload,
            clock_freq,
        );
        assert_eq!(at_start, 5_000_000);

        let near_end = calculate_systick_nanos(
            5,
            SysTickReading {
                current: 50,
                pending: false,
            },
            reload,
            clock_freq,
        );
        assert_eq!(near_end, 5_999_000);

        let wrap_after_read = calculate_systick_nanos(
            5,
            SysTickReading {
                current: 50,
                pending: true,
            },
            reload,
            clock_freq,
        );
        assert_eq!(wrap_after_read, 5_999_000);

        let at_mid_point = calculate_systick_nanos(
            5,
            SysTickReading {
                current: reload / 2,
                pending: true,
            },
            reload,
            clock_freq,
        );
        assert_eq!(at_mid_point, 5_500_000);

        let sub_1mhz = calculate_systick_nanos(
            5,
            SysTickReading {
                current: 50,
                pending: false,
            },
            100,
            500_000,
        );
        assert_eq!(sub_1mhz, 5_000_000);
    }

    #[test]
    fn test_run_clock_counter_width_modulo_wrap() {
        // 32-bit counter wrapping across 0xFFFF_FFF0 to 0x0000_0010 (delta = 32 cycles)
        let p32 = ModuloTestProfiler::new(
            [0xFFFF_FFF0, 0x0000_0010],
            [1_000, 1_500],
            32,
        );
        let (elapsed32, nanos32) = p32.run_clock(|| {});
        assert_eq!(elapsed32, 32);
        assert_eq!(nanos32, 500);

        // 64-bit counter wrapping across u64::MAX - 9 to 10 (delta = 20 cycles)
        let p64 = ModuloTestProfiler::new(
            [u64::MAX.wrapping_sub(9), 10],
            [2_000, 2_800],
            64,
        );
        let (elapsed64, nanos64) = p64.run_clock(|| {});
        assert_eq!(elapsed64, 20);
        assert_eq!(nanos64, 800);

        // 0-width (no hardware clock) returns 0 cycles, still reports elapsed nanoseconds
        let p0 = ModuloTestProfiler::new([100, 200], [5_000, 6_200], 0);
        let (elapsed0, nanos0) = p0.run_clock(|| {});
        assert_eq!(elapsed0, 0);
        assert_eq!(nanos0, 1_200);
    }

    #[test]
    fn test_run_profiled_composition() {
        let p = ModuloTestProfiler::new([1000, 1500], [10_000, 15_000], 32);
        let metrics = p.run_profiled(|| {});
        assert_eq!(metrics.cycles, 500);
        assert_eq!(metrics.time_ns, 5_000);
        assert_eq!(metrics.stack_peak, 0);
    }

    #[test]
    fn test_run_profiled_unmasked_composition() {
        let p = ModuloTestProfiler::new([2000, 2800], [20_000, 28_000], 32);
        let metrics = p.run_profiled_unmasked(|| {});
        assert_eq!(metrics.cycles, 800);
        assert_eq!(metrics.time_ns, 8_000);
        assert_eq!(metrics.stack_peak, 0);
    }
}
