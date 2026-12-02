//! CPU Profiling and Stack Measurement
//!
//! Demonstrates the `control-rs-ets` hardware profiling hooks:
//!
//! 1. `CPUProfiler` trait: abstract interface for target performance metrics
//!    (clock cycles, elapsed wall-clock duration, stack pointer and boundaries,
//!    and masked/unmasked profiling composition).
//! 2. Stack painting and high-watermark inspection: sentinel word painting
//!    (`0xCDCD_CDCD`) and linear scan for peak stack depth without external probes.

use control_rs_ets::profiler::{CPUProfiler, MockProfiler};

/// Target stack buffer for simulating stack painting and inspection.
struct SimulatedStack {
    memory: [u32; 128],
}

/// A profiler that wraps a simulated stack buffer.
struct SimulatedProfiler<'a> {
    stack: &'a mut SimulatedStack,
}

impl SimulatedStack {
    const fn new() -> Self {
        Self { memory: [0; 128] }
    }
}

impl CPUProfiler for SimulatedProfiler<'_> {
    type Cycles = u64;
    type Timestamp = u64;

    fn elapsed_nanos(&self, t0: u64, t1: u64) -> u64 {
        t1.wrapping_sub(t0)
    }

    fn get_cycles(&self) -> u64 {
        0
    }

    fn get_sp(&self) -> usize {
        core::ptr::addr_of!(self.stack.memory[96]) as usize
    }

    fn get_stack_end(&self) -> usize {
        core::ptr::addr_of!(self.stack.memory[0]) as usize
    }

    fn read_timestamp(&self) -> u64 {
        0
    }
}

fn main() {
    println!("=== control-rs: CPU Profiler Example ===");

    demonstrate_mock_profiler();
    demonstrate_stack_painting();
}

/// Demonstrates default `MockProfiler` capabilities.
fn demonstrate_mock_profiler() {
    println!("\n--- 1. MockProfiler Default Hooks ---");
    let profiler = MockProfiler;
    println!("  has_clock()    : {}", profiler.has_clock());
    println!("  get_cycles()   : {}", profiler.get_cycles());
    println!("  get_nanos()    : {} ns", profiler.get_nanos());
}

/// Demonstrates stack sentinel painting and high-watermark stack measurement.
fn demonstrate_stack_painting() {
    println!("\n--- 2. Stack Painting & High-Watermark Measurement ---");
    let mut stack_storage = SimulatedStack::new();
    let profiler = SimulatedProfiler {
        stack: &mut stack_storage,
    };

    let sp = profiler.get_sp();
    let stack_end = profiler.get_stack_end();
    println!("  Stack Boundary End: {stack_end:#010x}");
    println!("  Active Stack Top  : {sp:#010x}");

    // SAFETY: `sp` and `stack_end` bound `stack_storage.memory` on the local stack.
    unsafe {
        profiler.paint_stack(sp);
    }
    println!(
        "  Unused stack memory painted with sentinel bytes (0xCDCD_CDCD)."
    );

    // SAFETY: `sp` and `stack_end` bound `stack_storage.memory` on the local stack.
    let initial_peak = unsafe { profiler.read_stack_peak(sp) };
    println!("  Initial Baseline Stack Peak: {initial_peak} bytes");

    profiler.stack.memory[50] = 0x1234_5678;
    // SAFETY: `sp` and `stack_end` bound `stack_storage.memory` on the local stack.
    let measured_peak = unsafe { profiler.read_stack_peak(sp) };
    println!("  Simulated Call Frame Displacement Peak: {measured_peak} bytes");
}
