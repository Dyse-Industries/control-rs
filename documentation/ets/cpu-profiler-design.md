# CPUProfiler (cpu-profiler)

![Date Badge](https://img.shields.io/badge/Date-August_29,_2026-blue)
![Author Badge](https://img.shields.io/badge/Author-@MitchellDScott-blueviolet)
![Design Status Badge](https://img.shields.io/badge/Design%20Status-Shipped-blue)

### 1. Introduction

Measuring code on a microcontroller needs target-specific hooks for clock
cycles, elapsed time, stack usage, interrupt isolation, and target reset/exit.
The `CPUProfiler` trait in `control-rs-ets::profiler` defines
those hooks. Implementations are supplied by the end user or silicon vendor,
with built-in reference backends for ARM Cortex-M, RISC-V, and host targets.

---

### 2. Requirements

#### 2.1 Functional Requirements

- **FR-1 - Hardware Cycle Counter**: The profiler must read the target cycle
  counter (`0` when absent).
- **FR-2 - Timer Ticks to Nanoseconds**: The profiler must convert hardware
  timer ticks and pending reload events into elapsed nanoseconds at the
  configured clock frequency.
- **FR-3 - Stack Boundary Inspection**: The profiler must query the active stack
  pointer and the linker-defined stack limits without perturbing the active
  stack.
- **FR-4 - Stack High-Watermark Measurement**: The profiler must fill unused
  stack memory with a sentinel pattern before execution and scan the displaced
  watermark afterward to report peak byte consumption.
- **FR-5 - Scoped Interrupt Masking**: The profiler must support masking
  interrupts across a measured execution region and restoring the prior
  interrupt state on exit, as well as permanent masking on fatal failure.
- **FR-6 - Processor Reset and Exit Hooks**: The profiler must provide low-level
  target hooks to trigger a processor reset or an emulator exit with a status
  code.
- **FR-7 - Nested Measurement Bracket**: Composed profiling must nest interrupt
  masking outermost (when enabled), stack painting and scanning next, raw timer
  sampling inside stack measurement and cycle sampling innermost around the
  target function, converting raw cycle and timer samples to elapsed counts and
  nanoseconds outside the stack-painted bracket.

#### 2.2 Non-Functional Requirements

- **NFR-1 - Bounded Hook Overhead**: Raw cycle and timer snapshot reads inside
  the measurement bracket must execute inline without dynamic allocation,
  unbounded loops, software division helpers, or stack frame allocation below
  the active stack pointer.
- **NFR-2 - Zero-Frame Stack Painting and Scanning**: Stack boundary queries,
  painting, and high-watermark scanning must touch only memory between the lower
  stack limit and the active stack pointer and must not allocate stack frames
  below the sampled stack pointer (`0 B` guard). Unaligned `get_stack_end()`
  and `sp` bounds are clamped inward to 4-byte boundaries so sentinel writes
  never touch memory outside `[get_stack_end(), sp)` and degenerate ranges are
  no-ops.

#### 2.3 Constraints

- **C-1 - Bare-Metal `#![no_std]` and Zero Heap**: The profiler must compile
  under `#![no_std]` with zero dynamic heap allocation.
- **C-2 - Target Architectures**: The profiler must support ARM Cortex-M
  (`ARMv6-M`, `ARMv7-M`, `ARMv8-M`), RISC-V (`RV32`, `RV64`), and virtual test
  environments.

---

### 3. Technical Overview

The profiler packages hardware hooks and timing primitives into composed test
runners.
A caller invokes `run_profiled` for interrupt-isolated profiling,
`run_profiled_unmasked`
for profiling with interrupts active, or directly uses `sample_raw` and
`run_stack` primitives.
All composed profiling runs return `TestMetrics`.

```mermaid
flowchart TD
    RUN["Caller / Runner"]

    subgraph Profiler ["control-rs-ets::profiler"]
        TR["CPUProfiler trait"]
        TM["TestMetrics"]
        RC["sample_raw / run_stack"]
        RP["run_profiled / run_profiled_unmasked"]
        TR --> RC
        RC --> RP
        RP --> TM
    end

    subgraph Backends ["Implementations"]
        ARM["CortexMProfiler (DWT and SysTick)"]
        RV["RiscvProfiler (mcycle and time CSR)"]
        MOCK["MockProfiler (zeroed mock)"]
    end

    RUN -->|" run_profiled / run_profiled_unmasked "| TR
    TR -.-> ARM
    TR -.-> RV
    TR -.-> MOCK
```

---

### 4. Architecture

#### 4.1. The CPUProfiler Trait and TestMetrics

Serves: FR-1, FR-2, FR-3, FR-4, FR-5, FR-6, FR-7, NFR-1, NFR-2, C-1

Performance metrics measured during test execution are recorded in
`TestMetrics`, defined
in `control-rs-ets::profiler`:

```rust
/// Performance metrics measured during a test execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TestMetrics {
    /// Number of elapsed CPU cycles.
    pub cycles: u64,
    /// Peak stack usage in bytes.
    pub stack_peak: u32,
    /// Elapsed execution duration in nanoseconds.
    pub time_ns: u64,
}
```

The core of the hardware execution abstraction is the `CPUProfiler` trait,
defined in
`control-rs-ets::profiler`:

```rust
pub trait CycleCount: Copy {
    /// Elapsed cycles from `start`, modulo the counter width.
    fn elapsed(self, start: Self) -> u64;
}

pub trait CPUProfiler {
    /// Native cycle counter width (`u32` for ARM DWT `CYCCNT`, `u64` for RISC-V `mcycle`).
    type Cycles: CycleCount;
    /// Raw hardware timer snapshot (`Default` represents the zero epoch).
    type Timestamp: Copy + Default;

    /// Whether this profiler has a cycle-accurate hardware clock.
    /// Returns false on architectures lacking DWT or cycle counters (for example, ARMv6-M).
    fn has_clock(&self) -> bool {
        true
    }

    /// Disables interrupts and runs the given closure, returning its result.
    fn disable_interrupts<F, R>(&self, f: F) -> R
    where
        F: FnOnce() -> R,
    {
        f()
    }

    /// Disables interrupts permanently.
    fn disable_interrupts_permanently(&self) {}

    /// Exits the application/environment using target-specific mechanisms.
    fn exit(&self) -> ! {
        loop {}
    }

    /// Get the current CPU cycle count at native counter width.
    fn get_cycles(&self) -> Self::Cycles;

    /// Capture a raw hardware timer snapshot without conversion arithmetic.
    fn read_timestamp(&self) -> Self::Timestamp;

    /// Convert two raw timer snapshots into elapsed nanoseconds.
    fn elapsed_nanos(&self, t0: Self::Timestamp, t1: Self::Timestamp) -> u64;

    /// Get the current time in nanoseconds since the zero epoch.
    #[inline]
    fn get_nanos(&self) -> u64 {
        self.elapsed_nanos(Self::Timestamp::default(), self.read_timestamp())
    }

    /// Get the current stack pointer.
    fn get_sp(&self) -> usize;

    /// Get the end of the current stack.
    fn get_stack_end(&self) -> usize;

    /// Paints the stack below the given stack pointer.
    unsafe fn paint_stack(&self, sp: usize);

    /// Reads the peak stack usage (in bytes) since the stack was painted, relative to the given stack pointer.
    unsafe fn read_stack_peak(&self, sp: usize) -> u32;

    /// Resets the CPU/system.
    fn reset(&self) -> ! {
        loop {}
    }

    /// Samples raw timer and cycle counters around `f()` without conversion calls.
    #[inline(always)]
    fn sample_raw(
        &self,
        f: fn(),
    ) -> (Self::Cycles, Self::Cycles, Self::Timestamp, Self::Timestamp) {
        let t0 = self.read_timestamp();
        let c0 = self.get_cycles();
        f();
        let c1 = self.get_cycles();
        let t1 = self.read_timestamp();
        (c0, c1, t0, t1)
    }

    /// Executes a closure inside a stack-painted bracket, returning the closure result and peak stack usage in bytes.
    #[inline(never)]
    fn run_stack<F, R>(&self, f: F) -> (R, u32)
    where
        F: FnOnce() -> R,
    {
        let sp = self.get_sp();
        // SAFETY: paint_stack writes sentinels strictly below active sp with zero stack frame.
        unsafe {
            self.paint_stack(sp);
        }
        let res = f();
        // SAFETY: read_stack_peak queries relative to the same sp reference point without pushing a frame.
        let peak = unsafe { self.read_stack_peak(sp) };
        (res, peak)
    }

    /// Runs a test function within an interrupt-isolated and stack-painted bracket, returning `TestMetrics`.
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

    /// Runs a test function within a stack-painted bracket with interrupts unmasked, returning `TestMetrics`.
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
}
```

The Cortex-M cycle source is the DWT cycle counter, exposed by the `cortex-m`
peripheral access crate as a `cyccnt` register that is absent on Armv6-M
[1]. That absence is why FR-1 is a trait method rather than a
direct register read: a target without DWT supplies its own implementation.

Interrupt control (FR-5) is expressed through the portable critical-section
abstraction, which exists because there is otherwise no universal API across
targets [2].

Stack measurement (FR-4) uses painting, "a runtime technique for estimating the
maximum stack depth a task has reached" [3]. The approach is "very
common in embedded systems and is used by both FreeRTOS and Zephyr RTOS"
[4], and Zephyr exposes the same idea through
`k_thread_stack_space_get`, which reports unused stack when its init-stacks
options are enabled [5]. Stack painting operates within `[stack_end, sp]`.
To eliminate artificial measurement dead-zones and report true zero-floor stack
usage (`0 B` guard) for leaf operations, `run_stack` establishes a single fixed
caller frame (`#[inline(never)]`) while every hook invoked inside the painted
bracket (`get_sp`, `get_stack_end`, `paint_stack`, `sample_raw`,
`read_timestamp`, `get_cycles`, and `read_stack_peak`) is marked
`#[inline(always)]`, target `paint_stack` implementations (`CortexMProfiler`,
`RiscvProfiler`) use inline assembly with `options(nostack)` and scratch
registers, and counter-to-nanosecond conversion (`elapsed`, `elapsed_nanos`)
runs outside `run_stack` after `read_stack_peak(sp)` returns. Because neither
raw snapshot hooks nor 64-bit software division helpers (`__aeabi_uldivmod`,
`__udivdi3`) push a child call frame below `sp` between `paint_stack(sp)` and
`read_stack_peak(sp)`, sentinels safely fill unused memory up to `sp` and only
frames pushed by `f()` (such as the 8 B `{r7, lr}` frame-pointer prologue
emitted by default on ARM Cortex-M targets, and shared-stack interrupts when
unmasked) displace the
watermark.

**Critical Implementor Pattern**: Implementors of custom bare-metal profilers
must mark `get_sp`, `get_stack_end`, `paint_stack`, `read_stack_peak`,
`get_cycles`, and `read_timestamp` `#[inline(always)]`, keep all division and
multi-word scaling inside `elapsed_nanos`, and implement `paint_stack`
with `options(nostack)` inline assembly (or a dedicated naked assembly routine).
If `paint_stack` allocates a stack frame (saving `LR` or callee-saved registers
below `sp`) and paints up to `sp`, it will overwrite its own return address with
sentinels and trigger an immediate `HardFault` or trap upon return; if
`get_cycles`, `read_timestamp`, or `read_stack_peak` pushes a call frame or
invokes a software-division helper below `sp`, that frame will overwrite the
top of the painted stack and add artificial baseline bytes to `stack_peak`.

#### 4.2. Default Architecture Profilers and Dependency Gating

Serves: FR-1, FR-2, FR-5, FR-6, C-2

To provide out-of-the-box convenience without forcing architecture dependencies
on custom platforms, `control-rs-ets` supplies optional default reference
implementations:

* `CortexMProfiler`: Uses standard 32-bit ARM DWT cycle counting
  (`has_clock() -> false` on ARMv6-M), 24-bit `SysTick` down-counter timing
  reconciled with millisecond ticks via `elapsed_nanos`,
  `cortex_m::interrupt::free` critical sections (`disable_interrupts`,
  `disable_interrupts_permanently`), and `SCB::sys_reset` (`reset`). Target
  setup
  unlocks CoreSight DWT (`DWT_LAR` at `0xE000_1FB0 = 0xC5AC_CE55` on Cortex-M7)
  before enabling `DEMCR.TRCENA` and `DWT_CTRL.CYCCNTENA`.
* `RiscvProfiler`: Uses standard 64-bit RISC-V `mcycle` (`mcycle::read64()` on
  RV32) and `time` CSR registers (`time::read64()` on
  RV32) scaled by the platform `timebase_hz` via quotient-remainder arithmetic
  (`(ticks / f_t) * 1_000_000_000 + ((ticks % f_t) * 1_000_000_000) / f_t`) to
  prevent 64-bit multiplication saturation, and `riscv::interrupt::free` nested
  interrupt masking (`disable_interrupts`, `disable_interrupts_permanently`).
* `MockProfiler`: Provides a zeroed no-op mock implementation for unit-testing
  executive and utility logic without target hardware.

To prevent architecture-specific crates from being compiled on incompatible
platforms or
bloating targets that do not use them, architectural dependencies are gated
strictly by
target architecture `cfg` attributes (without combining arch and feature flags):

* `cortex-m` dependency and `CortexMProfiler` are gated behind
  `[target.'cfg(target_arch = "arm")'.dependencies]` and
  `#[cfg(target_arch = "arm")]`.
* `riscv` dependency and `RiscvProfiler` are gated behind
  `[target.'cfg(any(target_arch = "riscv32", target_arch = "riscv64"))'.dependencies]`
  and `#[cfg(any(target_arch = "riscv32", target_arch = "riscv64"))]`.
* Host builds (`x86_64`, `aarch64`) compile `control-rs-ets` with zero
  architecture dependencies.

```rust
pub const MAX_SYSTICK_RETRIES: usize = 8;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CortexMTimestamp {
    pub adjusted_ms: u32,
    pub sub_cycles: u32,
}

#[cfg(target_arch = "arm")]
pub struct CortexMProfiler {
    clock_frequency: u32,
    reload: u32,
    ticks: &'static core::sync::atomic::AtomicU32,
}

#[cfg(target_arch = "arm")]
impl CortexMProfiler {
    pub const fn new(
        clock_frequency: u32,
        ticks: &'static core::sync::atomic::AtomicU32,
    ) -> Self;
}

#[cfg(any(target_arch = "riscv32", target_arch = "riscv64"))]
pub struct RiscvProfiler {
    timebase_hz: u32,
}

#[cfg(any(target_arch = "riscv32", target_arch = "riscv64"))]
impl RiscvProfiler {
    pub const fn new(timebase_hz: u32) -> Self;
}

pub struct MockProfiler;

impl CPUProfiler for MockProfiler {
    type Cycles = u64;
    type Timestamp = u64;
    fn get_cycles(&self) -> u64 { 0 }
    fn read_timestamp(&self) -> u64 { 0 }
    fn elapsed_nanos(&self, _t0: u64, _t1: u64) -> u64 { 0 }
    fn get_sp(&self) -> usize { 0 }
    fn get_stack_end(&self) -> usize { 0 }
    unsafe fn paint_stack(&self, _sp: usize) {}
    unsafe fn read_stack_peak(&self, _sp: usize) -> u32 { 0 }
}
```

- `CortexMProfiler::new` computes
  `reload = clock_frequency.saturating_div(1000).saturating_sub(1)`;
  `read_timestamp` performs only 32-bit register/atomic loads and subtraction
  (`sub_cycles = reload.saturating_sub(current)`), while `elapsed_nanos`
  reconciles `t1.adjusted_ms.wrapping_sub(t0.adjusted_ms)` and `sub_cycles` with
  a single `u64` division outside `run_stack` and outside `disable_interrupts`.
- `RiscvProfiler` samples raw 64-bit `time` CSR ticks in `read_timestamp` and
  scales `t1.wrapping_sub(t0)` via quotient-remainder arithmetic in
  `elapsed_nanos`.
- `CortexMProfiler::elapsed_nanos` computes sub-millisecond elapsed nanoseconds
  directly
  from the 24-bit down-counter delta `sub_cycles`
  as `(u64::from(sub_cycles) * 1_000_000_000) / u64::from(clock_frequency_hz)`,
  preserving full $1/f$ cycle resolution without microsecond truncation or `u64`
  overflow
  ($\text{cycles} < 2^{24} \implies \text{cycles} \times 10^9 < 1.68 \times 10^{16} \ll 2^{64}-1$).

---

#### 4.3. Board-Level and Custom Target Implementations

Serves: FR-1, FR-2, FR-3, FR-4, FR-5, FR-6, C-2

The fundamental motivation for the `CPUProfiler` trait is supporting diverse
processors and board-level hardware environments without burdening callers
with vendor peripheral drivers. Board-specific identity metadata (`board_id`,
`core_clock_hz`, `fpu_flags`) lives in `BoardInfo`
([ets-executive-design.md](ets-executive-design.md) §4.6) so profiler backends
remain reusable across boards. Where an implementation lives depends on the
target:

* **Standard Cores**: May use the built-in `CortexMProfiler` or `RiscvProfiler`.
* **Non-Standard & Diverse Silicon (for example, ARMv6-M or ESP32-C6)**: Silicon
  lacking DWT (such as Cortex-M0/M0+, RP2040, or STM32F0), RISC-V cores with
  custom
  performance counters (such as ESP32-C6 HP core, which uses 32-bit CSR `mpccr`
  at
  `0x7E2` and the memory-mapped 16 MHz `SYSTIMER` instead of `mcycle`/`time`),
  or
  targets running under an RTOS provide their own `CPUProfiler` implementation
  in
  their application or board-support crate.

For example, on an ARMv6-M RP2040 target (which has no hardware cycle counter),
the board crate reports `has_clock() -> false` and reads the RP2040 64-bit
1 MHz hardware timer via lock-free raw register reads (`TIMERAWH` at
`0x4005_4024` and `TIMERAWL` at `0x4005_4028`):

```rust
pub struct Rp2040Profiler;

impl CPUProfiler for Rp2040Profiler {
    type Cycles = u64;
    type Timestamp = u64;

    #[inline(always)]
    fn has_clock(&self) -> bool {
        false
    }

    #[inline(always)]
    fn get_cycles(&self) -> u64 {
        0
    }

    #[inline(always)]
    fn read_timestamp(&self) -> u64 {
        // Lock-free high-low-high read of RP2040 raw 1 MHz timer (TIMERAWH / TIMERAWL)
        let timerawh = 0x4005_4024 as *const u32;
        let timerawl = 0x4005_4028 as *const u32;
        unsafe {
            loop {
                let hi1 = core::ptr::read_volatile(timerawh) as u64;
                let lo = core::ptr::read_volatile(timerawl) as u64;
                let hi2 = core::ptr::read_volatile(timerawh) as u64;
                if hi1 == hi2 {
                    return (hi1 << 32) | lo;
                }
            }
        }
    }

    #[inline]
    fn elapsed_nanos(&self, t0: u64, t1: u64) -> u64 {
        t1.wrapping_sub(t0).saturating_mul(1000)
    }

    #[inline(always)]
    fn get_sp(&self) -> usize {
        let sp: usize;
        unsafe {
            core::arch::asm!("mov {}, sp", out(reg) sp, options(nomem, nostack, preserves_flags));
        }
        sp
    }

    #[inline(always)]
    fn get_stack_end(&self) -> usize {
        unsafe extern "C" { static _stack_end: u32; }
        core::ptr::addr_of!(_stack_end) as usize
    }

    #[inline(always)]
    unsafe fn paint_stack(&self, sp: usize) {
        let stack_end = self.get_stack_end();
        if sp <= stack_end {
            return;
        }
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

    #[inline(always)]
    unsafe fn read_stack_peak(&self, sp: usize) -> u32 {
        let stack_end = self.get_stack_end();
        if sp <= stack_end {
            return 0;
        }
        let mut ptr = stack_end as *const u32;
        let limit = sp as *const u32;
        while ptr < limit {
            if unsafe { core::ptr::read_volatile(ptr) } != 0xCDCD_CDCD {
                break;
            }
            ptr = unsafe { ptr.add(1) };
        }
        sp.saturating_sub(ptr as usize) as u32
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

    fn reset(&self) -> ! {
        cortex_m::peripheral::SCB::sys_reset();
    }
}
```

`reset()` performs a host-commanded warm reboot. ETS's panic path calls it
after the host sends `Command::TryReset`; on Cortex-M it is
`SCB::sys_reset`, which can leave peripherals and active DMA running
([embedded-test-server-design.md](embedded-test-server-design.md) §4.6).

#### 4.4. Error Handling

- Profiler trait methods are infallible so measurement brackets never allocate
  or branch on `Result` inside critical sections.
- Targets without a cycle counter report `has_clock() -> false` and
  `get_cycles() -> 0`.
- `CortexMProfiler::elapsed_nanos` guards against `clock_frequency_hz == 0` via
  checked
  division (`unwrap_or(0)`), and `paint_stack` / `read_stack_peak` clamp to a
  `0 B` no-op when `sp <= stack_end`.

#### 4.5. Dependencies

| Crate      | Features                                                                  | `no_std` | Justification                                                                           |
|:-----------|:--------------------------------------------------------------------------|:---------|:----------------------------------------------------------------------------------------|
| `cortex-m` | default (`#[cfg(target_arch = "arm")]`)                                   | Yes      | DWT `CYCCNT`, `SysTick`, `SCB::sys_reset`, and `interrupt::free` critical sections [1]. |
| `riscv`    | default (`#[cfg(any(target_arch = "riscv32", target_arch = "riscv64"))]`) | Yes      | `mcycle` and `time` CSR reads and `interrupt::free` critical sections.                  |

---

### 5. Alternatives

* **Adopt an existing profiling crate**: Rejected. Crates such as
  `cortex-m-funnel`
  and `embedded-profiling` address runtime profiling in `no_std` environments
  [6] via traits requiring a clock read and an output sink [7]. However,
  `embedded-profiling` has not released since version 0.3.0 in December
  2021 [8],
  and its trait covers only elapsed time snapshots without cycle counting, stack
  introspection, or interrupt control. Implementing `CPUProfiler` in-house
  minimizes dependencies.
* **Static stack analysis instead of painting**: Rejected as the primary
  measure, retained as a complement. `cargo-call-stack` is a whole-program stack
  analyzer but relies on experimental `-Z stack-sizes` [9], and inline assembly
  breaks LLVM's stack usage analysis [9]. Compiler-emitted per-function usage
  from `-fstack-usage` does not readily analyze nested call trees [4]. Runtime
  stack painting therefore provides the empirical high-water mark, with
  link-time tools (`flip-link`) as complementary overflow protection. No
  static stack analysis gate exists (the static-analyzer design and its
  `analyze` gate were withdrawn on 2026-09-14).
* **Tick-based timekeeping**: Rejected. A tickless monotonic avoids periodic
  interrupts to count ticks [10], whereas SysTick-based periodic tick generation
  incurs high interrupt rates [11] that perturb execution duration and jitter
  measurements.
* **Host-side trace tooling**: Rejected as a requirement. External tools such as
  SEGGER SystemView analyze and verify embedded systems from the host [12], but
  impose vendor-specific hardware or debug probes, violating open emulator and
  target independence constraints.
* **Separated clock and test executor traits**: Rejected. Splitting profiling
  into distinct clock and test executor interfaces requires target
  implementations
  to manage multiple lifetimes and structures.
* **Host mock verification for hardware drivers**: Rejected as the sole
  verification
  method. Testing `CPUProfiler` purely through host mocks verifies only that
  mock stubs
  return predetermined values, leaving real hardware interactions (DWT cycle
  counting,
  SysTick interrupt roll-overs, CSR reads, and inline assembly stack inspection)
  unverified. On-target checks run under QEMU through the `virtual-ets` gate
  and on physical hardware via board examples; the harness that hosts them is
  specified
  in `embedded-test-server-design.md` §4.3.

---

### 6. Verification & Validation

#### 6.1 Verification

| Condition | Requirement        | Method    | Target                                                                                      | Criterion                                                                                                                                                                                                                                                        |
|:----------|:-------------------|:----------|:--------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| VC-1.1    | FR-1               | `gate`    | `virtual-ets`                                                                               | ARMv6-M (`thumbv6m-none-eabi`) compiles cleanly without DWT dependencies with `has_clock` returning false; FR-1 holds iff all conditions hold                                                                                                                    |
| VC-1.2    | FR-1               | `gate`    | `virtual-ets`                                                                               | On target, cycles advance monotonically across a known delay                                                                                                                                                                                                     |
| VC-2.1    | FR-2               | `gate`    | `virtual-ets`                                                                               | On target, elapsed nanoseconds advance monotonically; FR-2 holds iff all conditions hold                                                                                                                                                                         |
| VC-2.2    | FR-2               | `libtest` | `control_rs_ets::profiler::tests::test_systick_nanos_boundary_cases`                        | Sub-microsecond and rollover boundary timer samples convert cleanly without arithmetic underflow or timestamp jitter                                                                                                                                             |
| VC-2.3    | FR-2               | `libtest` | `control_rs_ets::profiler::tests::test_naive_systick_rollover_flaw_and_hardened_resolution` | SysTick hardware counter reload and pending IRQ rollovers do not cause backward time jumps or non-monotonic values                                                                                                                                               |
| VC-3.1    | FR-3               | `gate`    | `virtual-ets`                                                                               | On target, `get_sp` lies within the linker stack limits; FR-3 holds iff this condition holds                                                                                                                                                                     |
| VC-4.1    | FR-4               | `libtest` | `control_rs_ets::profiler::tests::test_default_profiler_methods`                            | Stack sentinel painting and peak scanning on synthetic buffer detects watermark displacement without corruption; FR-4 holds iff all conditions hold                                                                                                              |
| VC-4.2    | FR-4               | `gate`    | `virtual-ets`                                                                               | On target, the measured peak covers real call frames                                                                                                                                                                                                             |
| VC-4.3    | FR-4, NFR-2        | `libtest` | `control_rs_ets::profiler::tests::test_stack_paint_exhaustion_clamp`                        | When `sp` is at or below `stack_end`, `paint_stack` writes no memory and `read_stack_peak` returns 0; NFR-2 holds iff all conditions hold                                                                                                                        |
| VC-4.4    | FR-4, NFR-2        | `libtest` | `control_rs_ets::profiler::tests::test_default_profiler_methods`                            | Untouched sentinel words remain intact during high-watermark scanning, reporting zero usage (0 B) when no frames are displaced                                                                                                                                   |
| VC-4.5    | FR-4, NFR-1, NFR-2 | `gate`    | `virtual-ets`                                                                               | On target across 32-bit and 64-bit QEMU builds, diagnostic `tare` reports `stack_peak == 8` B on ARM Cortex-M (`{r7, lr}` leaf frame-pointer prologue) and `0` B on RISC-V, confirming raw cycle and timer snapshots allocate no stack frames inside `run_stack` |
| VC-5.1    | FR-5               | `libtest` | `control_rs_ets::profiler::tests::test_default_profiler_methods`                            | `disable_interrupts` executes the supplied closure and returns its value, and `disable_interrupts_permanently` completes without panic; FR-5 holds iff both conditions hold                                                                                      |
| VC-5.2    | FR-5               | `gate`    | `virtual-ets`                                                                               | On target, `disable_interrupts` masks hardware interrupts during test execution and restores interrupt state upon return                                                                                                                                         |
| VC-6.1    | FR-6               | `libtest` | `control_rs_ets::util::tests::test_handle_failure_comms_disabled`                           | Target reset and exit hooks are invoked on catastrophic failure and virtual runner teardown; FR-6 holds iff both conditions hold                                                                                                                                 |
| VC-6.2    | FR-6               | `gate`    | `virtual-ets`                                                                               | On target under QEMU, `exit` and `reset` hooks cleanly terminate or restart the virtual target                                                                                                                                                                   |
| VC-7.1    | FR-7               | `libtest` | `control_rs_ets::profiler::tests::test_run_profiled_composition`                            | `run_profiled` verifies call order, asserts interrupts are disabled across `paint_stack`, `sample_raw`, and `read_stack_peak`, invokes `elapsed_nanos` after `read_stack_peak`, and returns accurate `TestMetrics`; FR-7 holds iff both conditions hold          |
| VC-7.2    | FR-7               | `libtest` | `control_rs_ets::profiler::tests::test_run_profiled_unmasked_composition`                   | `run_profiled_unmasked` verifies call order, asserts interrupts remain unmasked across `sample_raw`, invokes `elapsed_nanos` after `read_stack_peak`, and returns accurate `TestMetrics` (`cycles`, `time_ns`, `stack_peak`)                                     |
| VC-8.1    | NFR-1              | `gate`    | `virtual-ets`                                                                               | Raw cycle and timer snapshot hooks execute deterministically without dynamic allocation, software division helpers, or unbounded loops across target architectures; NFR-1 holds iff all conditions hold                                                          |
| VC-9.1    | NFR-2              | `libtest` | `control_rs_ets::profiler::tests::test_default_profiler_methods`                            | Sentinel writes operate strictly within `[stack_end, sp]`, never writing above `sp`                                                                                                                                                                              |
| VC-9.2    | NFR-2              | `libtest` | `control_rs_ets::profiler::tests::test_paint_stack_unaligned_and_degenerate_bounds`         | Unaligned `stack_end`/`sp` bounds clamp inward to 4-byte boundaries with zero out-of-bounds guard-byte writes, and sub-word or inverted ranges are no-ops                                                                                                         |
| VC-10.1   | C-1                | `gate`    | `clippy`                                                                                    | The `clippy` quality gate outcome reports `Pass`, verifying `#![no_std]` without heap allocation; C-1 holds iff this condition holds                                                                                                                             |
| VC-11.1   | C-2                | `gate`    | `build`, `virtual-ets`                                                                      | `control-rs-ets` compiles for the host and links into the QEMU firmware for `thumbv7em-none-eabihf`, `thumbv7em-none-eabi`, `riscv32imac-unknown-none-elf` and `riscv64gc-unknown-none-elf`; C-2 holds iff this condition holds                                  |

#### 6.2 Acceptance

| Claim             | Oracle                                              | Measure                             | Bound                                                                                           |
|:------------------|:----------------------------------------------------|:------------------------------------|:------------------------------------------------------------------------------------------------|
| Cycle linearity   | Calibrated delay loops on target                    | Measured cycle delta                | Linearly proportional to loop iteration count                                                   |
| Stack bounds      | Linker symbols `_stack_start`, `_stack_end` queried | Addresses touched by paint and scan | All within `[_stack_end, _stack_start]`, paint stops at `sp`                                    |
| Peak monotonicity | Calibrated call chains of increasing known depth    | Reported peak                       | Non-decreasing with depth, matching frame bounds with 4 B resolution and 0 B untouched baseline |

#### 6.3 Limits

- Absolute accuracy of cycle counts under emulation. QEMU states no cycle or
  timing model, so emulated figures are indicative per
  `documentation/ci/ci-design.md` C-6; only hardware runs measure.
- Stack usage of interrupt handlers and inline assembly. Painting measures
  displacement strictly on the active thread stack (`sp`): handlers executing on
  a separate interrupt stack (Cortex-M thread mode on `PSP` with exceptions on
  `MSP`, or RISC-V trap handlers swapping `sp` via `mscratch`) do not displace
  the painted region, and Cortex-M7 lazy FP preservation (`FPCCR.LSPEN = 1`)
  reserves 72 B without overwriting sentinels unless the handler executes an FP
  instruction or pushes words below the reserved space. Static analysis of these
  paths is explicitly unavailable, since inline assembly "breaks LLVM's stack
  usage analysis" [9].
- Behaviour under preemption. Measurements assume the measured region is not
  preempted; nothing detects or corrects for a context switch mid-measurement.
- Cross-architecture comparability. Cycle counts from Cortex-M and RISC-V are
  not claimed to be comparable to each other.
- Long-interval measurement. Nothing bounds error accumulation across intervals
  longer than one counter period.
- ARMv8-M builds. No gate builds an ARMv8-M target, so C-2 is shown for
  ARMv7-M, RV32, RV64 and the host only.
- Host execution profiling (`HostProfiler`). `MockProfiler` returns zeroed
  metrics for unit tests; a real host profiler measuring host timers, cycle
  counters, and stack bounds is deferred alongside host-side suite discovery and
  executive support.

### 7. Performance and Resource Considerations

| Limit                         | Formula or value                                                                   | Class            |
|:------------------------------|:-----------------------------------------------------------------------------------|:-----------------|
| Counter width $w$             | DWT: 32; RISC-V `mcycle`: 64; ESP32-C6 `mpccr`: 32; ARMv6-M: none                  | Hardware         |
| Cycle resolution              | $1/f$                                                                              | Hardware         |
| Cycle range (32-bit DWT)      | $(2^{32} - 1)/f$ ($7.16\ \text{s}$ at $600\ \text{MHz}$)                           | Hardware         |
| Cycle range (64-bit `mcycle`) | $(2^{64} - 1)/f$ ($> 900\ \text{years}$)                                           | Hardware         |
| Duration resolution $r$       | $r = \max(1\ \text{ns}, 1/f_t)$                                                    | Fixed / Hardware |
| Maximum masked duration       | One time-base period $T_{\text{tick}}$ without interrupts ($1\ \text{ms}$ nominal) | Hardware         |
| Stack resolution; guard       | 4 B (`u32` sentinel); 0 B guard (zero-frame paint to `sp`)                         | Fixed            |
| FPU exception frame           | Extended frame of 26 words ($104/108\ \text{B}$)                                   | Hardware         |

- **Maximum masked duration**: The hardware down-counter covers one tick
  interval $T_{\text{tick}}$ ($1\ \text{ms}$ nominal); `read_timestamp()`
  recovers at most one pending rollover flag without interrupts. Masked cases
  longer than $T_{\text{tick}}$ report valid cycle counts up to $(2^w - 1)/f$,
  but timer duration under-reports unless unmasked.
- **Zero-frame stack guard**: Using `options(nostack)` with scratch registers
  ensures `run_stack` and its raw snapshot hooks allocate 0 B below `sp`;
  diagnostic `tare` reports 0 B on RISC-V and 8 B (`{r7, lr}` leaf frame-pointer
  prologue) on ARM Cortex-M.
- **FPU exception frame**: Cores with an active FPU push an extended frame of 26
  words ($104/108\ \text{B}$) [13] (§B1.5.7) during hardware exception entry.

---

### 8. Risks and Open Questions

* **Register Overflows**: `CortexMProfiler::get_cycles()` casts the 32-bit DWT
  counter to `u64`. At typical core clock frequencies (hundreds of MHz), the
  32-bit counter rolls over within tens of seconds. Test cases measured by ETS
  run for bounded millisecond durations well below the rollover period.
* **ARMv6-M Support**: `cortex-m` gates `DWT::cycle_count()` behind
  `#[cfg(not(armv6m))]`. Cortex-M0/M0+ have no DWT cycle counter.
  `CPUProfiler::has_clock()`
  informs the caller that cycle clock profiling is unavailable on ARMv6-M.
* **Stack Bounds Calculation**: Determining the absolute bottom of the stack
  requires linker script symbols or target-specific runtime boundaries.
  Board-level implementations must standardize linker symbol exports to prevent
  boundary miscalculation.
* **Host Profiler (`HostProfiler`) vs. `MockProfiler`**: `MockProfiler` provides
  a zeroed no-op implementation for unit-testing executive state transitions on
  the host, not actual host execution profiling. Providing a true `HostProfiler`
  (measuring host timers, cycle counters, and thread stack limits) requires
  coordinating with `ets-executive` and `test-suite` changes for host
  linker-section discovery and host target execution, and is deferred.

---

### 9. Development Plan

| Phase                                                | Delivers                                                      | Requirements                                          | Effort | Status   |
|:-----------------------------------------------------|:--------------------------------------------------------------|:------------------------------------------------------|:-------|:---------|
| 1. Core Trait & Hardware Target Impls                | `CPUProfiler` trait and `MockProfiler` mock                   | FR-1, FR-2, FR-3, FR-4, FR-5, FR-6, NFR-1, NFR-2, C-1 | 3 days | Complete |
| 2. Architecture Compatibility & Fallback             | ARMv6-M (`has_clock` false), RISC-V, ARMv7-M, ARMv8-M support | FR-1, C-2                                             | 2 days | Complete |
| 3. Hardware SysTick Resolution                       | `elapsed_nanos` and pending IRQ rollover detection            | FR-1, FR-2, NFR-1                                     | 2 days | Complete |
| 4. Stack High-Watermark Painting & Bounds Inspection | `paint_stack`, `read_stack_peak`, safety margin bounds        | FR-3, FR-4, NFR-2                                     | 2 days | Complete |
| 5. Composed Execution Runners                        | `run_profiled`, `run_profiled_unmasked`, and `TestMetrics`    | FR-7                                                  | 1 day  | Complete |

---

### 10. Revision History

| Revision | Date              | Author                                                | Description                                                                                                                                                                                                                                    |
|:---------|:------------------|:------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1.0      | August 29, 2026   | @MitchellDScott                                       | `CPUProfiler` trait with DWT and `mcycle` cycle counters.                                                                                                                                                                                      |
| 2.0      | November 8, 2026  | @MitchellDScott, Claude Opus 5.5, Antigravity         | Bound strictly to hardware CPUProfiler hooks (cycles, nanoseconds, stack painting/bounds, interrupt isolation, target reset/exit). Pruned CycleClock, JitterStats, and ProfileStats to ETS-3. Affects FR-1, FR-5, FR-6, FR-7, FR-8.            |
| 3.0      | November 21, 2026 | @MitchellDScott, Antigravity, Gemini 4 Argon (Medium) | Wrap stack painting and peak scanning inside disable_interrupts in run_profiled and prune arbitrary §7 tare caps. Affects C-1, C-2, FR-1, FR-2, FR-3, FR-4, FR-7, FR-8, FR-9, NFR-1, NFR-2.                                                    |
| 4.0      | November 26, 2026 | @MitchellDScott, Gemini 4 Argon                       | Refine requirements to hardware mechanisms, place cycle sampling innermost in run_clock, rename HostCPUProfiler to MockProfiler, and defer HostProfiler. Affects C-1, C-2, FR-1, FR-2, FR-3, FR-4, FR-5, FR-6, FR-7, FR-8, FR-9, NFR-1, NFR-2. |
| 4.1      | November 27, 2026 | @MitchellDScott, Gemini 4 Argon (High)                | Renumber requirements and verification conditions contiguously.                                                                                                                                                                                |
| 4.2      | December 2, 2026  | @MitchellDScott, Gemini 4 Carbon (Medium)             | Separate raw timer snapshots from elapsed_nanos conversion outside run_stack and document split-stack ISR limits. Affects NFR-1.                                                                                                               |
| 4.3      | December 2, 2026  | @MitchellDScott, Gemini 4 Carbon (Medium)             | Align ARM Cortex-M `tare` stack bound with the 8 B leaf frame-pointer prologue and mark Phase 5 complete. Affects NFR-1.                                                                                                                       |

---

## References

[1] rust-embedded, "cortex-m," *rust-embedded/cortex-m*. [Online].
Available: https://docs.rs/cortex-m/latest/src/cortex_m/peripheral/dwt.rs.html.
Accessed: Aug. 7, 2026.

[2] rust-embedded, "critical-section,"
*rust-embedded/critical-section*. [Online].
Available: https://github.com/rust-embedded/critical-section. Accessed: Aug. 7,

2026.

[3] Antoine Colin, "How to measure stack usage through stack painting with
RapiTest," *Rapita Systems Blog*. [Online].
Available: https://www.rapitasystems.com/blog/how-measure-stack-usage-through-stack-painting-rapitest.
Accessed: Aug. 7, 2026.

[4] Noah Pendleton, "Measuring Stack Usage the Hard Way," *Interrupt (Memfault
blog)*. [Online].
Available: https://interrupt.memfault.com/blog/measuring-stack-usage. Accessed:
Aug. 7, 2026.

[5] Zephyr Project, "Threads," *Zephyr Project Documentation*. [Online].
Available: https://docs.zephyrproject.org/latest/kernel/services/threads/index.html.
Accessed: Aug. 7, 2026.

[6] TDHolmes, "embedded-profiling," *TDHolmes/embedded-profiling*. [Online].
Available: https://github.com/TDHolmes/embedded-profiling. Accessed: Aug. 7,

2026.

[7] TDHolmes, *embedded-profiling* (Version 0.3.0). [Online].
Available: https://docs.rs/embedded-profiling/latest/embedded_profiling/trait.EmbeddedProfiler.html.
Accessed: Aug. 7, 2026.

[8] TDHolmes, *embedded-profiling* (Version 0.3.0). [Online].
Available: https://crates.io/api/v1/crates/embedded-profiling. Accessed: Aug. 7,

2026.

[9] japaric, "cargo-call-stack," *japaric/cargo-call-stack*. [Online].
Available: https://github.com/japaric/cargo-call-stack. Accessed: Aug. 7, 2026.

[10] rtic-rs, "dwt-systick-monotonic,"
*rtic-rs/dwt-systick-monotonic*. [Online].
Available: https://github.com/rtic-rs/dwt-systick-monotonic/blob/master/src/lib.rs.
Accessed: Aug. 7, 2026.

[11] rtic-rs, *rtic-monotonics* (Version 2.2.1). [Online].
Available: https://docs.rs/rtic-monotonics/latest/rtic_monotonics/systick/.
Accessed: Aug. 7, 2026.

[12] SEGGER Microcontroller GmbH, "What is SystemView?," *SEGGER product
documentation*. [Online].
Available: https://www.segger.com/products/development-tools/systemview/technology/what-is-systemview/.
Accessed: Aug. 7, 2026.

[13] Arm Limited, "Armv7-M Architecture Reference Manual," ARM DDI 0403E.e,

2021.

[Online]. Available: https://developer.arm.com/documentation/ddi0403/latest.
Accessed: Oct. 13, 2026.
