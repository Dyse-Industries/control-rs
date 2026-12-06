# Embedded Test Server (embedded-test-server)

![Date Badge](https://img.shields.io/badge/Date-August_29,_2026-blue)
![Author Badge](https://img.shields.io/badge/Author-@MitchellDScott-blueviolet)
![Design Status Badge](https://img.shields.io/badge/Design%20Status-Shipped-blue)

---

### 1. Introduction

Ensuring predictable runtime behavior and operational safety requires testing
all parts of a system together and in isolation. Open-source tools exist for
on target testing and offline evaluation. However, there is no simple solution
to producing artifacts and asserting that requirements are met on a live target.

Modern test harnesses [1] support distributed testing and HIL integration
pipelines [3], [4]. However, they either: do not provide CPU profiling [2]
or rely on an RTOS kernel for scheduling and process management.

This document is the lead architectural design document for the Embedded Test
Server (ETS) subsystem (`control-rs-ets`). The target outcome is to enable the
usage and scenarios described in [ConOps](ConOps.md).

---

### 2. Requirements

#### 2.1 Functional Requirements

- **FR-1 - Self-contained target discovery**: The target must report all
  compiled suites, test cases, compile-time constants, adjustable parameters
  and their source documentation over the communication link on request. The
  host must not require access to source files, debug symbols or the compiled
  ELF binary to discover or interpret tests and parameters.
- **FR-2 - On-demand selective execution**: The target must remain idle between
  commands and execute only the specific test or benchmark case requested by the
  host. Unrequested cases must never be executed automatically.
- **FR-3 - Verdict and fault attribution**: Every executed case must produce a
  pass or fail verdict attributed to that case over the host link. If a running
  case panics or triggers a hardware fault, the target must capture and transmit
  the fault location and diagnostic message attributed to that case before
  resetting or halting.
- **FR-4 - No central test suite registration**: Firmware binaries must
  automatically include all suites declared in the firmware image without
  maintaining a central registration list in the application entrypoint.
- **FR-5 - Emulated target execution**: Target test firmware must execute under
  instruction-set emulation with the same protocol and discovery behavior as
  physical silicon.
- **FR-6 - Remote lifecycle control**: The target must service host requests to
  perform a warm system reset on hardware with an exit code in virtualized
  environments.
- **FR-7 - Execution cycle measurement**: When profiling is requested, the
  target must measure and report an elapsed cycle count for the executed case.
  The measurement is valid only on targets with a hardware cycle counter.
- **FR-8 - Execution duration measurement**: When profiling is requested, the
  target must measure and report elapsed duration in nanoseconds for the
  executed case. The measurement is valid only on targets with a hardware
  timer.
- **FR-9 - Peak stack consumption measurement**: When profiling is requested,
  the target must measure and report the maximum stack memory consumed during
  case execution without corrupting active stack frames.
- **FR-10 - Interrupt-isolated measurement**: Under default profiling, case
  execution must mask preempting interrupts across the measured region; under
  unmasked profiling, execution leaves interrupts unmasked to permit
  interrupt-driven execution and capture real-world ISR latency; when profiling
  is disabled, measurement is omitted.
- **FR-11 - Target identity reporting**: The target must report its
  board identity, core clock frequency and hardware capability flags over the
  link so the host can interpret timing measurements and platform capabilities
  without out-of-band assumptions.
- **FR-12 - Resilient telemetry**: The target must stream timestamped, labeled
  records in a framed byte packet with a sync-and-length header and a payload
  checksum.
- **FR-13 - Test Logging**: User tests must allow their preferred logger, and
  the server's host link should allow the logger to share the same wire.
- **FR-14 - Live type-checked parameter tuning**: The target must apply
  host-supplied parameter updates at runtime without halting execution, blocking
  the active reader or reflashing firmware.
- **FR-15 - Target build isolation from host dependencies**: The host-side
  tooling requires the `std` library, it must not 'leak' into the target builds.
- **FR-16 - Built-in diagnostic suite**: Target firmware binaries built with
  diagnostic features enabled shall expose a built-in self-diagnostic suite at
  reserved index `suite_id = 0`. When diagnostic features are disabled, the
  diagnostic suite shall be omitted with zero static memory overhead.
- **FR-17 - Hardware test result CI gate**: ETS must provide a CI gate that
  validates recorded on-target hardware test results against the current build,
  failing the gate if the hardware results artifact is missing, if either the
  host runner or target firmware SHA-256 digest diverges or if any recorded
  benchmark metric violates its §7 Table A bound.
- **FR-18 - On-target benchmark regression detection**: When a prior hardware
  results baseline is present alongside the current artifact, the `teensy41-ets`
  gate must compare the current diagnostic sweep against that baseline and fail
  if masked tare overhead, stack high-watermarks or per-iteration spin
  execution rates exceed the §7 regression bounds. When no baseline is present,
  the comparison must be skipped without failing.

#### 2.2 Non-Functional Requirements

- **NFR-1 - Zero static RAM for immutable suite metadata**: Compiled suite,
  case and constant metadata must reside in read-only non-volatile memory
  (`Flash`), consuming zero bytes of static RAM at idle.

#### 2.3 Constraints

- **C-1 - Bare-metal `#![no_std]` and no heap allocation**: Target firmware
  crates must compile for ARM Cortex-M (`ARMv6-M`, `ARMv7-M`, `ARMv8-M`) and
  RISC-V (`RV32`, `RV64`) targets.
- **C-2 - On-Chip Memory Ceiling**: Target microcontrollers provide fixed
  on-chip memory budgets, bounding the target runtime (excluding user test
  payloads) within the core Flash and static RAM ceilings specified in §7.

---

### 3. Technical Overview

```mermaid
flowchart LR
    HOST["Host Client"]

    subgraph COMPILE ["Compile & Link (Flash)"]
        MAC["macros<br/>#[ets_suite] / #[ets_setup]"]
        SEC["test-suite<br/>.ets_test_suites (SuiteDescriptor[])"]
        MAC -->|emits| SEC
    end

    subgraph TARGET ["Target Runtime (control-rs-ets)"]
        COMMS["host-comm<br/>HostComms"]
        SRV["ets-executive<br/>Server & Context"]
        PROF["cpu-profiler<br/>CPUProfiler"]
        TB["test-suite<br/>TripleBuffer settings (RAM)"]
    end

    HOST <-->|" Command / Telemetry frames "| COMMS
    COMMS <--> SRV
    SEC -->|" get_suites() "| SRV
    SRV -->|" cycles, nanos, stack, IRQ "| PROF
    SRV -->|" get / set "| TB
```

**Figure 3.1**: Compile-time suite registration into read-only memory and
runtime command, measurement, and parameter flow on the target.

```mermaid
classDiagram
    class Server~C, P~ {
+context: Context~C, P~
+suites: &[&SuiteDescriptor]
+run()
}

class Context~C, P~ {
+comms: FramedComms~C~
+cpu_utils: P
+board_info: BoardInfo
}

class FramedComms~C~ {
+poll_command()
+send_telemetry()
+flush()
}

class HostComms {
<<trait>>
+read()
+write()
+flush()
}

class CPUProfiler {
<<trait>>
+run_profiled()
+run_profiled_unmasked()
+sample_raw()
+run_stack()
+disable_interrupts()
+paint_stack()
+get_cycles()
+read_timestamp()
+elapsed_nanos()
+get_nanos()
+read_stack_peak()
}

class SuiteDescriptor {
+name: &str
+description: &str
+executables: &[ExecDescriptor]
+constants: &[ConstantDescriptor]
+settings: &[Setting]
}

Server *-- Context
Server o-- SuiteDescriptor
Context *-- FramedComms
FramedComms *-- HostComms
Context *-- CPUProfiler
```

**Figure 3.2**: Ownership and interface boundaries between the server runtime,
hardware abstractions and registered test suites.

---

### 4. Architecture

#### 4.1. Workspace Structure & Cross-Compilation

Serves: FR-5, FR-15, C-1, C-2

To prevent compilation friction and maintain clean dependency hygiene,
`control-rs` implements a dual-targeted Cargo workspace structure:

```
control-rs (Root Workspace)
├── control-rs-ets/       # Target-side server runtime, comms, and profiling (no_std)
├── control-rs-ets-host/  # Host transport, framing, and headless runner library (ETS-2)
├── control-rs-macros/    # Procedural macros for test suite setup and registry generation
├── examples/             # Target firmware (qemu/teensy4) and host diagnostic examples
└── src/                  # Standard host-side library algorithms and modules
```

#### 4.2. Subsystem Component Architecture & Interconnection

Serves: FR-1, FR-2, FR-3, FR-4, FR-6, FR-7, FR-8, FR-9, FR-10, FR-11, FR-12,
FR-14, FR-16, NFR-1, C-1

The ETS subsystem coordinates five focused components, each governed by its own
dedicated component design document:

1. **`ets-executive`** ([ets-executive-design.md](ets-executive-design.md)):
   Owns `Server`, `Context`, `CURRENT_SUITE`, `CURRENT_TEST`, the main command
   polling loop, suite index resolution, test dispatch bounds, lifecycle state
   transitions, forensic panic formatting and dynamic setting mutation.
2. **`host-comm`** ([host-comm-design.md](host-comm-design.md)):
   Owns `HostComms`, wire packet framing (`0xAA 0x55` sync bytes + length
   prefix + CRC-16-IBM-SDLC trailer), non-blocking frame decoding and telemetry
   serialization.
3. **`cpu-profiler`** ([cpu-profiler-design.md](cpu-profiler-design.md)):
   Owns `CPUProfiler`, physical CPU cycle counters (ARM DWT / RISC-V `mcycle`),
   SysTick and hardware timer drivers, stack sentinel watermarking
   (`0xCDCD_CDCD`) and scoped critical section interrupt masking
   (`disable_interrupts`).
4. **`test-suite`** ([test-suite-design.md](test-suite-design.md)):
   Owns `SuiteDescriptor`, `ExecDescriptor`, `ConstantDescriptor`,
   `.ets_test_suites` linker boundary slice reconstruction, and lock-free
   triple-buffer parameter wrappers.
5. **`macros`** ([macros-design.md](macros-design.md)):
   Owns `#[ets_suite]` and `#[ets_setup]`, generating static descriptors,
   linker placement attributes, and target entrypoint and fault handlers
   without manual registration tables.

#### 4.3. ConOps Operational Mode Allocation

Serves: FR-1, FR-2, FR-3, FR-5, FR-6, FR-7, FR-8, FR-9, FR-10, FR-12, FR-13,
FR-14

The subsystem maps the six operational use cases from [ConOps.md](ConOps.md)
across its constituent components:

| ConOps Mode                   | Target Stack                                       | Host Stack       | Operational Flow                                                                                                    |
|:------------------------------|:---------------------------------------------------|:-----------------|:--------------------------------------------------------------------------------------------------------------------|
| **§3.1 Unit Test**            | `ets-executive` + `test-suite`                     | `control-rs-ci`  | Host selects test index; server dispatches case and returns `Pass`/`Fail` verdict.                                  |
| **§3.2 Virtual Chip**         | `ets-executive` (QEMU target)                      | `control-rs-ci`  | Headless automated runner boots QEMU, runs suites, and exits cleanly via exit trap.                                 |
| **§3.3 Silicon Benchmarking** | `ets-executive` + `cpu-profiler`                   | `control-rs-tui` | Server measures elapsed CPU clock cycles, nanosecond duration, and peak stack RAM under IRQ masking.                |
| **§3.4 Closed-Loop HIL**      | *Deferred*                                         | *Deferred*       | Deferred to Layer 1/2+ HIL harness (`roadmap.md`); external rig harness and plant streaming outside ETS core scope. |
| **§3.5 Data Acquisition**     | `ets-executive` + `host-comm` + peripheral drivers | `Session` + USB  | MCU samples physical sensors and streams high-rate telemetry records to host without frame loss.                    |
| **§3.6 Hand-Tuning**          | `ets-executive` + `test-suite`                     | `control-rs-tui` | Operator adjusts parameter in TUI; server validates limits and applies mutation live without pausing loop.          |

#### 4.4. Component Interface Contracts

Serves: FR-1, FR-2, FR-3, FR-7, FR-8, FR-9, FR-10, FR-12, FR-13, FR-14, C-1

To preserve modularity, the components interface strictly through public traits
and static descriptors:

```rust
// Server generic over Comms and Profiler traits
pub struct Server<'a, C: HostComms, P: CPUProfiler> {
    pub context: Context<C, P>,
    pub suites: &'a [&'static SuiteDescriptor],
}
```

* `HostComms` decouples the server from UART, RTT or simulated socket hardware.
* `CPUProfiler` decouples the server from Cortex-M, RISC-V, or mock host timer
  registers.
* `SuiteDescriptor` decouples the server from the actual tests.

#### 4.5. Target Example & Verification Gate Architecture

Serves: FR-1, FR-2, FR-3, FR-6, FR-7, FR-8, FR-9, FR-10, FR-11, FR-12, FR-14,
FR-17, FR-18

To validate on-target runtime behavior, real-time telemetry throughput and
timing bounds on physical silicon without requiring attached debug hardware in
continuous integration, the subsystem pairs target firmware examples with
host-side verification gates.

**Physical Target Example (`examples/teensy4`)**: Implements an on-device
test firmware binary executing on NXP i.MXRT1062 hardware (Teensy 4.1).
Exposes USB FS CDC serial communications (`/dev/ttyACM*`), enables
ARM Cortex-M7 DWT cycle counters and registers both built-in diagnostic and
user test suites.

**Host Diagnostic Runner Example (`examples/diagnostic_session`)**:

- Exercises and demonstrates the bidirectional `Command` $\leftrightarrow$
  `Telemetry` link.
- Custom Diagnostic & Interrupt Profiling Session:
    1. Dispatches `tare` to measure the masked harness
       baseline $\Delta c_{\text{tare}}$ and $\Delta t_{\text{ns,tare}}$,
       refuses to record an artifact unless `tare` reports `stack_peak <= 8` B
       (`0 B` `run_stack` guard plus the 8 B `{r7, lr}` leaf frame-pointer
       prologue on ARM Cortex-M; `0 B` on RISC-V), records `tare_cycles` and
       `tare_time_ns` in `HardwareGateArtifact`and reports masked `spin`
       metrics both raw and net of tare (§4.6.1). `HardwareGateArtifact` omits
       `tare_stack_peak`, so the `teensy41-ets` gate does not re-check the tare
       stack bound offline.
    2. Derives iteration counts from a short `spin` probe and the reported
       `core_clock_hz`, then sweeps masked `spin` at 5, 25, 50, 75 and 90 % of
       $T_{\text{tick}}$ (3 runs per point to report spread) and `recurse` at
       depths 4, 8 and 16 to verify cycle linearity ($R^2 \ge 0.999$),
       sub-$T_{\text{tick}}$ timer bounds, and fit the masked cycle baseline
       $\hat{c}_{\text{masked}} (N) = \alpha N + \beta$ and masked stack peak
       $s_{\text{peak,masked}}$.
    3. Sweeps `spin_unmasked` at 10, 50 and 200 ms on boards with active
       periodic interrupts so tick interrupts preempt each run. Asserts
       $c_{\text{unmasked}} (N) > \hat{c}_{\text{masked}} (N)$ at every point
       with the excess
       $e (N) = c_{\text{unmasked}} (N) - \hat{c}_{\text{masked}} (N)$
       increasing with duration, asserts
       $s_{\text{peak,unmasked}} > s_{\text{peak,masked}}$ on shared-stack
       targets (such as bare-metal Cortex-M on `MSP`) and
       $s_{\text{peak,unmasked}} \ge s_{\text{peak,masked}}$ on split-stack
       targets, and reports the excess cycles per elapsed tick and the stack
       delta as ISR cost estimates without a bound.

The diagnostic sweep spends ≤ 1 s of on-target execution time.

The CI runner does not have access to the supported hardware, so tests must
be run locally. User must manually write logs, verdicts and metrics into a
structured results file (`examples/teensy4/results/teensy41-ets.json`). To
prevent stale execution records across host operating systems, the results file
embeds canonical LF-normalized SHA-256 digests of the target firmware sources
(`control-rs-ets`, `control-rs-macros`, `examples/teensy4`), the host runner
sources (`examples/diagnostic_session`), and the target lockfile
(`examples/teensy4/Cargo.lock`).

In automated CI workflows, the `teensy41-ets` gate builds the firmware ELF from
source with `--locked`, recomputes the target firmware source, host runner
source and lockfile SHA-256 digests and verifies equality against the recorded
artifact. The gate fails if the artifact is missing, if any digest diverges or
if any recorded benchmark metric violates its requirement bounds in §7 Table A.

- **Local baseline rotation and stale-digest failure (`--auto`)**:
    - When a physical board is connected and recomputed `Digests` diverge from
      the existing artifact on disk, copy the prior artifact to `<artifact>.old`
      (`examples/teensy4/results/teensy41-ets.json.old`) before executing the
      live sweep. Then write the refreshed artifact, validate §7 Table A/C
      bounds and exit non-zero (`bad sha`).
    - When `Digests` already match the existing artifact on disk, leave
      `<artifact>.old` untouched so a confirmation re-run preserves the prior
      baseline for the hardware regression check.
    - Whenever `<artifact>.old` exists on disk, `teensy41-ets` evaluates the §7
      Table A regression bounds against `<artifact>.old` after digest and Table
      A/C validation; when `<artifact>.old` is absent, the delta check is
      skipped.

#### 4.6. Built-in Self-Diagnostic Suite Architecture

Serves: FR-3, FR-6, FR-7, FR-8, FR-9, FR-10, FR-14, FR-16

The target runtime exposes a target-agnostic built-in self-diagnostic suite
reserved at `suite_id = 0`. The suite is partitioned behind two optional Cargo
features in `control-rs-ets`:

* `diagnostics`: Enables 4 non-resetting calibration cases (`tare`, `spin`,
  `spin_unmasked`, `recurse`).
* `diagnostics-fault`: Opt-in; enables 2 destructive fault-injection cases
  (`panic`, `exception`) ending in a target reset.

When both features are disabled, `DIAGNOSTIC_SUITE` is omitted from `.rodata`,
contributing zero Flash and zero RAM overhead, with user-registered
suites indexed directly starting from `0`.

The target executive resolves incoming `suite_id` values through
`resolve_suite`:

```rust
pub static DIAGNOSTIC_SUITE: SuiteDescriptor = SuiteDescriptor {
    constants: &[],
    name: "__ets_diagnostics",
    description: "Built-in target self-diagnostic and calibration suite",
    executables: &DIAGNOSTIC_EXECS,
    settings: &DIAGNOSTIC_SETTINGS,
};

impl<'a, C, P> Server<'a, C, P> {
    #[inline]
    fn resolve_suite(&self, suite_id: u16) -> Option<&'static SuiteDescriptor> {
        #[cfg(feature = "diagnostics")]
        suite_id
            .checked_sub(1)
            .map_or(
                Some(&DIAGNOSTIC_SUITE),
                |i| self.suites.get(usize::from(i)).copied(),
            )

        #[cfg(not(feature = "diagnostics"))]
        self.suites.get(usize::from(suite_id)).copied()
    }
}
```

##### 4.6.1. Tare Calibration Baseline

Executing `Command::RunExecutable { suite_id: 0, test_id: 0 }` (with
diagnostics feature enabled) runs `tare_noop`($\delta_{\text{fn}} \approx 0$)
through the standard dispatch and profiling bracket to measure baseline harness
latency in CPU clock cycles ($\Delta_{c,\cdot}$) and nanoseconds
($\delta_{t,\cdot}$). The two measurements are independent; neither is derived
from the other, and reporting both lets users compare core cycle counts against
timer nanoseconds to diagnose clock tree or timer scaling discrepancies in
custom target implementations. The cycle read sits innermost, so the cycle
measurement carries only its own read cost. The raw timer snapshot read
encloses it (with tick-to-nanosecond scaling deferred outside `run_stack`), so
the nanosecond measurement carries only raw timer register reads plus two cycle
reads:

$$\Delta c_{\text{tare}} = \Delta_{c,\text{cyc}} + \Delta_{c,\text{dispatch}}$$

$$\Delta t_{\text{ns,tare}} = \delta_{t,\text{ns}} + 2\,\delta_{t,\text{cyc}} + \delta_{t,\text{dispatch}}$$

where $\delta_{t,\text{cyc}} = \Delta_{c,\text{cyc}} / f_{\text{core}}$. On a
target without a cycle counter, the $2\,\delta_{t,\text{cyc}}$ term is absent.

Because `tare_noop` shares identical calling conventions, stack-painting,
interrupt-masking and framing paths with user test cases, the host subtracts
this baseline from measured metrics to isolate true net payload performance:
$c_{\text{net}} = \Delta c_{\text{measured}} - \Delta c_{\text{tare}}$ and
$t_{\text{net}} = \Delta t_{\text{measured}} - \Delta t_{\text{ns,tare}}$.

##### 4.6.2. Diagnostic Suite Manifest

| Case            | Feature             | Profile    | Operational Verification                                                                                                            | Serves            |
|:----------------|:--------------------|:-----------|:------------------------------------------------------------------------------------------------------------------------------------|:------------------|
| `tare`          | `diagnostics`       | `Full`     | Runs `tare_noop` ($\delta_{\text{fn}} = 0$); emits `Running`, `Passed`, and baseline `MetricReport`                                 | FR-16             |
| `spin`          | `diagnostics`       | `Full`     | Loops `spin_iters` times with interrupts masked; confirms cycle scaling linearity and counter rollover                              | FR-7, FR-8, FR-10 |
| `spin_unmasked` | `diagnostics`       | `Unmasked` | Loops `spin_iters` times with interrupts unmasked; paired with `spin` by the host session to measure ISR cycle and stack preemption | FR-7, FR-8, FR-10 |
| `recurse`       | `diagnostics`       | `Full`     | Recurses `recurse_depth` frames; confirms stack painting reports peak usage matching frame depth                                    | FR-9              |
| `panic`         | `diagnostics-fault` | `Full`     | Controlled panic; verifies forensic location formatting in `FailureBufWriter`, test attribution, and soft reset                     | FR-3, FR-6        |
| `exception`     | `diagnostics-fault` | `Full`     | Intentional fault trigger; verifies hardware fault trap handling and crash reporting                                                | FR-3              |

##### 4.6.3. Diagnostic Settings

The diagnostic suite exposes two runtime-tunable `TripleBuffer<u32>` settings
([test-suite-design.md](test-suite-design.md) §4.2) used by the host diagnostic
session to sweep loop durations and call-frame depths:

* `spin_iters`: `u32` (default: 10,000) — iteration count for `spin` and
  `spin_unmasked`.
* `recurse_depth`: `u32` (default: 16) — recursion depth for `recurse`.

#### 4.7. Error Handling

Component-level error contracts are specified in the respective component
design documents:

- Transport and framing errors (`HostComms::Error`, `postcard::Error`):
  [host-comm-design.md](host-comm-design.md) §4.7.
- Executive dispatch bounds, setting mismatches and panic buffer truncation
  (`ServerResult<C::Error>`, `core::fmt::Error`):
  [ets-executive-design.md](ets-executive-design.md) §4.8.
- Setting mutation type errors (`SetResult`):
  [test-suite-design.md](test-suite-design.md) §4.6.
- Compile-time procedural macro diagnostics (`syn::Error`):
  [macros-design.md](macros-design.md) §4.4.

#### 4.8. Dependencies

| Crate      | Features                                                                  | Justification                                                                                                             |
|:-----------|:--------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------|
| `serde`    | `derive` (`default-features = false`)                                     | Zero-allocation wire schema serialization ([host-comm-design.md](host-comm-design.md) §4.8).                              |
| `postcard` | `default-features = false`                                                | Varint packet payload encoding ([host-comm-design.md](host-comm-design.md) §4.8).                                         |
| `crc`      | `default-features = false`                                                | `CRC_16_IBM_SDLC` frame checksums ([host-comm-design.md](host-comm-design.md) §4.8).                                      |
| `cortex-m` | default (`#[cfg(target_arch = "arm")]`)                                   | ARM Cortex-M DWT, `SysTick`, system reset, and interrupt masking ([cpu-profiler-design.md](cpu-profiler-design.md) §4.5). |
| `riscv`    | default (`#[cfg(any(target_arch = "riscv32", target_arch = "riscv64"))]`) | RISC-V CSR reads and interrupt masking ([cpu-profiler-design.md](cpu-profiler-design.md) §4.5).                           |

---

### 5. Alternatives Considered

#### 5.1. Debug-Probe-Driven Execution (`probe-rs` + `embedded-test`)

* Instead of UART/RTT communication, host uses debug probes and ARM semihosting.
* *Rejected*: Semihosting halts the CPU pipeline during I/O operations,
  introducing millisecond-level timing overhead and destroying real-time
  determinism.

#### 5.2. Soft Reset (`SCB::sys_reset`) vs. Watchdog Starvation

* Using the CPU System Control Block to reboot.
* *Status*: Shipped as the MVP reset in `cpu-profiler` and `ets-executive`.
  Watchdog starvation provides cleaner external peripheral re-initialization and
  is deferred for future hardware integration.

#### 5.3. Third-Party Distributed Slice (`linkme`)

* Using `linkme::DistributedSlice` instead of hand-rolled `.ets_test_suites`.
* *Rejected*: The hand-rolled linker slice is already implemented and verified;
  `linkme` adds external dependencies without removing linker script placement
  requirements.

#### 5.4. COBS Byte-Stuffed Framing

* Delimiting frames with Consistent Overhead Byte Stuffing.
* *Rejected*: `host-comm` selected a sync-byte (`0xAA 0x55`) + length prefix +
  CRC-16 trailer to minimize target-side framing overhead.

---

### 6. Verification & Validation

#### 6.1 Verification

| Condition | Requirement | Method    | Target                                                                                                                           | Criterion                                                                                                                                                                                                                                                                                                                                         |
|:----------|:------------|:----------|:---------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| VC-1.1    | FR-1        | `link`    | `test-suite#FR-1`, `test-suite#FR-2`, `test-suite#FR-3`, `macros#FR-1`, `macros#FR-2`, `ets-executive#FR-2`, `host-comm#FR-2`    | Component suite, case, constant, macro, executive discovery, and framing requirements hold; FR-1 holds iff all conditions hold                                                                                                                                                                                                                    |
| VC-1.2    | FR-1        | `libtest` | `control_rs_ets::server::tests::test_server_discovery`                                                                           | Reported records equal declared records; every record with name and description within §7 bounds encodes into one frame (payload ≤ P, Table A)                                                                                                                                                                                                    |
| VC-1.3    | FR-1        | `gate`    | `teensy41-ets`                                                                                                                   | Discovery of 256 maximum-size records completes within the link budget (Table C) with 0 records missing                                                                                                                                                                                                                                           |
| VC-1.4    | FR-1        | `libtest` | `control_rs_ets::server::tests::test_suite_limits`                                                                               | Active indices resolve up to the suite and record capacities specified in §7 Table A; indices beyond the registered count return an out-of-range report without panicking                                                                                                                                                                         |
| VC-2.1    | FR-2        | `link`    | `test-suite#FR-2`, `ets-executive#FR-1`, `ets-executive#FR-2`, `host-comm#FR-2`                                                  | Component case descriptor, command loop, dispatch, and framing requirements hold; FR-2 holds iff all conditions hold                                                                                                                                                                                                                              |
| VC-2.2    | FR-2        | `libtest` | `control_rs_ets::server::tests::test_server_run_test`                                                                            | 0 cases execute without a command; each command executes exactly 1 case, the one requested                                                                                                                                                                                                                                                        |
| VC-3.1    | FR-3        | `link`    | `ets-executive#FR-3`, `ets-executive#FR-6`, `host-comm#FR-5`                                                                     | Component lifecycle tracking, failure handler, and panic wire schema requirements hold; FR-3 holds iff all conditions hold                                                                                                                                                                                                                        |
| VC-3.2    | FR-3        | `libtest` | `control_rs_ets::util::tests::test_handle_failure_comms_active`                                                                  | Each run yields exactly 1 verdict attributed to its suite and case; a fault record partitioned per §7 Table A encodes into one frame                                                                                                                                                                                                              |
| VC-3.3    | FR-3        | `gate`    | `teensy41-ets`                                                                                                                   | Diagnostic `panic` and `exception`: target transmits `TestState::Failed` and `TargetPanic` with fault location before servicing cooperative reset                                                                                                                                                                                                 |
| VC-4.1    | FR-4        | `link`    | `test-suite#FR-5`, `macros#FR-1`                                                                                                 | Component decentralized inclusion and suite macro requirements hold; FR-4 holds iff all conditions hold                                                                                                                                                                                                                                           |
| VC-4.2    | FR-4        | `libtest` | `control_rs_ets::util::tests::test_get_suites_fn`                                                                                | Suites enabled by the build configuration appear in the reconstructed suite slice without a central registration table                                                                                                                                                                                                                            |
| VC-5.1    | FR-5        | `link`    | `ets-executive#FR-1`, `host-comm#FR-1`                                                                                           | Component event loop and transport abstraction requirements hold; FR-5 holds iff all conditions hold                                                                                                                                                                                                                                              |
| VC-5.2    | FR-5        | `gate`    | `virtual-ets`                                                                                                                    | Suite 0 (`DIAGNOSTIC_SUITE`) discovery stream on QEMU matches the golden `SuiteInfo`, `TestInfo`, and `SettingInfo` byte vectors (0 B difference outside `TargetInfo`)                                                                                                                                                                            |
| VC-5.3    | FR-5        | `gate`    | `teensy41-ets`                                                                                                                   | Suite 0 (`DIAGNOSTIC_SUITE`) discovery stream on physical silicon matches the golden `SuiteInfo`, `TestInfo`, and `SettingInfo` byte vectors (0 B difference outside `TargetInfo`)                                                                                                                                                                |
| VC-5.4    | FR-5        | `libtest` | `control_rs_ets::server::tests::test_golden_diagnostic_suite_discovery_stream`                                                   | `Server` discovery of `DIAGNOSTIC_SUITE` (`suite_id = 0`) produces the exact golden `SuiteInfo`, `TestInfo`, and `SettingInfo` frame sequence                                                                                                                                                                                                     |
| VC-6.1    | FR-6        | `link`    | `ets-executive#FR-7`, `cpu-profiler#FR-6`                                                                                        | Component target lifecycle and profiler reset/exit hook requirements hold; FR-6 holds iff all conditions hold                                                                                                                                                                                                                                     |
| VC-6.2    | FR-6        | `libtest` | `control_rs_ets::server::tests::test_server_exit`, `control_rs_ets::server::tests::test_server_ok_to_reset`                      | Reset and exit commands flush telemetry before the hook; emulator exit code is 0 iff every executed case passed                                                                                                                                                                                                                                   |
| VC-7.1    | FR-7        | `link`    | `cpu-profiler#FR-1`, `cpu-profiler#FR-7`, `ets-executive#FR-4`                                                                   | Component cycle counter and profiling bracket requirements hold; FR-7 holds iff all conditions hold                                                                                                                                                                                                                                               |
| VC-7.2    | FR-7        | `libtest` | `control_rs_ets::server::tests::test_host_cpu_profile_utils`                                                                     | Reported cycle count equals elapsed counter delta `c1 - c0`                                                                                                                                                                                                                                                                                       |
| VC-7.3    | FR-7        | `gate`    | `teensy41-ets`                                                                                                                   | Diagnostic `spin` at ≥ 3 iteration counts within the counter range (2^w − 1) cycles (Table A): cycles linear in iterations (R^2 ≥ 0.999)                                                                                                                                                                                                          |
| VC-8.1    | FR-8        | `link`    | `cpu-profiler#FR-2`, `cpu-profiler#FR-7`, `ets-executive#FR-4`                                                                   | Component hardware timer and profiling bracket requirements hold; FR-8 holds iff all conditions hold                                                                                                                                                                                                                                              |
| VC-8.2    | FR-8        | `libtest` | `control_rs_ets::server::tests::test_host_cpu_profile_utils`                                                                     | Duration resolution r in nanoseconds (Table A)                                                                                                                                                                                                                                                                                                    |
| VC-8.3    | FR-8        | `gate`    | `teensy41-ets`                                                                                                                   | Diagnostic `spin` up to maximum masked duration: duration resolution r in nanoseconds (Table A)                                                                                                                                                                                                                                                   |
| VC-9.1    | FR-9        | `link`    | `cpu-profiler#FR-3`, `cpu-profiler#FR-4`, `cpu-profiler#FR-7`, `ets-executive#FR-4`                                              | Component stack boundary, watermark painting, and profiling bracket requirements hold; FR-9 holds iff all conditions hold                                                                                                                                                                                                                         |
| VC-9.2    | FR-9        | `libtest` | `control_rs_ets::profiler::tests::test_stack_paint_exhaustion_clamp`                                                             | Paint and scan touch only `[stack_end, sp]`; untouched baseline reports 0 B guard; peak resolution 4 B (Table A)                                                                                                                                                                                                                                  |
| VC-9.3    | FR-9        | `gate`    | `teensy41-ets`                                                                                                                   | Session records the artifact when diagnostic `tare` reports `stack_peak` ≤ 8 B (`0 B` `run_stack` guard plus the 8 B ARM `{r7, lr}` leaf frame-pointer prologue); diagnostic `recurse` at ≥ 3 depths matches the fitted per-frame line with 4 B resolution (Table A)                                                                              |
| VC-10.1   | FR-10       | `link`    | `cpu-profiler#FR-5`, `cpu-profiler#FR-7`, `ets-executive#FR-4`                                                                   | Component interrupt isolation and profiling bracket requirements hold; FR-10 holds iff all conditions hold                                                                                                                                                                                                                                        |
| VC-10.2   | FR-10       | `libtest` | `control_rs_ets::profiler::tests::test_run_profiled_composition`                                                                 | Profiled execution wraps the measured test body inside the scoped interrupt-masking bracket                                                                                                                                                                                                                                                       |
| VC-10.3   | FR-10       | `gate`    | `teensy41-ets`                                                                                                                   | Host diagnostic session: masked `spin` at 5 points stays within `T_tick` and is linear (R^2 ≥ 0.999); every `spin_unmasked` point above `T_tick` exceeds the fitted masked cycle line with excess increasing in duration; `s_peak,unmasked > s_peak,masked` on the shared `MSP` stack                                                             |
| VC-11.1   | FR-11       | `link`    | `ets-executive#FR-7`, `host-comm#FR-4`                                                                                           | Component hardware identification and environment telemetry requirements hold; FR-11 holds iff all conditions hold                                                                                                                                                                                                                                |
| VC-11.2   | FR-11       | `libtest` | `control_rs_ets::comms::tests::test_golden_wire_vector_target_info`                                                              | `TargetInfo` round-trips `protocol_version`, `board_id`, `core_clock_hz`, and `fpu_flags`                                                                                                                                                                                                                                                         |
| VC-11.3   | FR-11       | `gate`    | `teensy41-ets`                                                                                                                   | Reported core clock equals configured clock (0 Hz error) and reported `fpu_flags` match target compilation ABI                                                                                                                                                                                                                                    |
| VC-12.1   | FR-12       | `link`    | `host-comm#FR-2`, `host-comm#NFR-3`                                                                                              | Component framed packet exchange and stream resynchronization requirements hold; FR-12 holds iff all conditions hold                                                                                                                                                                                                                              |
| VC-12.2   | FR-12       | `libtest` | `control_rs_ets::comms::tests::test_frame_telemetry_round_trip_and_corruption`                                                   | CRC-16 detects errors up to HD ≥ 4 and bursts ≤ 16 bits over payload ≤ P; header corruption rejected by parser validation; ≤ 1 frame lost per corruption event (Table A)                                                                                                                                                                          |
| VC-12.3   | FR-12       | `gate`    | `teensy41-ets`                                                                                                                   | Stream fixture at link rate (Table C) of 16 `f32` over USB FS CDC: 0 sequence gaps in 10^6 records; with the host stalled, drops are counted and every received frame passes CRC                                                                                                                                                                  |
| VC-13.1   | FR-13       | `link`    | `host-comm#FR-6`                                                                                                                 | Component multiplexed firmware log stream requirement holds; FR-13 holds iff this condition holds                                                                                                                                                                                                                                                 |
| VC-13.2   | FR-13       | `libtest` | `control_rs_ets::comms::tests::test_frame_reader_interleaved_log_stream_and_telemetry`                                           | A byte stream mixing log text and frames comes out as exactly that text plus exactly those frames                                                                                                                                                                                                                                                 |
| VC-14.1   | FR-14       | `link`    | `test-suite#FR-4`, `macros#FR-4`, `ets-executive#FR-5`                                                                           | Component runtime-tunable parameter, macro promotion, and executive setting mutation requirements hold; FR-14 holds iff all conditions hold                                                                                                                                                                                                       |
| VC-14.2   | FR-14       | `libtest` | `control_rs_ets::server::tests::test_server_set_setting`, `control_rs_ets::server::tests::test_server_set_setting_type_mismatch` | A valid update is visible to the next read; a type mismatch is rejected with the stored value unchanged; 0 torn reads                                                                                                                                                                                                                             |
| VC-14.3   | FR-14       | `gate`    | `teensy41-ets`                                                                                                                   | Host diagnostic session mutates `spin_iters` and `recurse_depth`: update is confirmed by `SettingInfo` echo and subsequent `spin`/`recurse` metrics; type mismatch is rejected with stored value unchanged                                                                                                                                        |
| VC-15.1   | FR-15       | `gate`    | `build`                                                                                                                          | Host crates and procedural macros build cleanly with `std` without leaking host dependencies into target builds; FR-15 holds iff this condition holds                                                                                                                                                                                             |
| VC-16.1   | FR-16       | `link`    | `ets-executive#FR-2`, `test-suite#FR-2`, `host-comm#FR-2`                                                                        | Component diagnostic suite discovery, descriptor, and framed protocol requirements hold; FR-16 holds iff all conditions hold                                                                                                                                                                                                                      |
| VC-16.2   | FR-16       | `libtest` | `control_rs_ets::server::tests::test_server_diagnostic_suite_enabled_indexing`                                                   | With `diagnostics` enabled, `suite_id = 0` resolves to `DIAGNOSTIC_SUITE`, user suites resolve at `1..=N`, and discovery chains `TargetInfo`, `DIAGNOSTIC_SUITE` at `0`, and user suites at `1..=N`                                                                                                                                               |
| VC-16.3   | FR-16       | `libtest` | `control_rs_ets::server::tests::test_server_diagnostic_suite_disabled_indexing`                                                  | With `diagnostics` disabled, user suites resolve and stream discovery directly at indices `0..N` with `DIAGNOSTIC_SUITE` absent                                                                                                                                                                                                                   |
| VC-16.4   | FR-16       | `gate`    | `virtual-ets`                                                                                                                    | With `diagnostics` disabled, `DIAGNOSTIC_SUITE` is omitted from `.rodata` with 0 B Flash and 0 B static RAM overhead compared to a build without suite 0 code                                                                                                                                                                                     |
| VC-16.5   | FR-16       | `libtest` | `control_rs_ets::server::tests::test_server_diagnostic_suite_out_of_bounds`                                                      | Out-of-bounds `suite_id`, `test_id`, or `setting_id` requests transmit a `Telemetry::Log` error diagnostic frame without panicking or terminating the server command loop                                                                                                                                                                         |
| VC-17.1   | FR-17       | `gate`    | `teensy41-ets`                                                                                                                   | Hardware CI gate fails when the target artifact file (`examples/teensy4/results/teensy41-ets.json`) is missing or unreadable; FR-17 holds iff all conditions hold                                                                                                                                                                                 |
| VC-17.2   | FR-17       | `gate`    | `teensy41-ets`                                                                                                                   | Hardware CI gate fails when `firmware_sha256`, `host_runner_sha256`, or `lockfile_sha256` diverges from the recomputed source and lockfile SHA-256 digests                                                                                                                                                                                        |
| VC-17.3   | FR-17       | `gate`    | `teensy41-ets`                                                                                                                   | Hardware CI gate fails when any recorded benchmark metric in `HardwareGateArtifact` violates its requirement bound in §7 Table A                                                                                                                                                                                                                  |
| VC-18.1   | NFR-1       | `link`    | `test-suite#NFR-1`, `macros#NFR-1`                                                                                               | Component Flash placement requirements for suite, case, and constant descriptors hold; NFR-1 holds iff all conditions hold                                                                                                                                                                                                                        |
| VC-18.2   | NFR-1       | `gate`    | `virtual-ets`                                                                                                                    | Suite, case and constant metadata add 0 B to `.data` and `.bss` in the post-link section map                                                                                                                                                                                                                                                      |
| VC-19.1   | C-1         | `gate`    | `build`                                                                                                                          | Target crate `control-rs-ets` compiles for ARM Cortex-M and RISC-V targets under `#![no_std]` with zero heap allocation; C-1 holds iff this condition holds                                                                                                                                                                                       |
| VC-20.1   | C-2         | `gate`    | `virtual-ets`                                                                                                                    | Zero-suite firmware: Flash ≤ 32 KB and static RAM ≤ 2 KB (Table A)                                                                                                                                                                                                                                                                                |
| VC-21.1   | FR-18       | `libtest` | `diagnostic_session::session::tests::test_regression_passes_within_bounds`                                                       | Verifies `teensy41-ets` artifact-comparison logic against fixture JSON pairs: passes when metrics are within §7 regression tolerances ($\delta_{\text{tare}}, \delta_{\text{stack}}, \varepsilon_{\text{spin}}, \varepsilon_{\text{unmasked}}$); FR-18 holds iff all conditions hold                                                              |
| VC-21.2   | FR-18       | `libtest` | `diagnostic_session::session::tests::test_regression_fails_each_metric_breach`                                                   | Verifies `teensy41-ets` artifact-comparison logic against synthetic regressed fixture pairs: exceeding any of $\delta_{\text{tare}}$, $\delta_{\text{stack}}$, $\varepsilon_{\text{spin}}$, or $\varepsilon_{\text{unmasked}}$ returns an error naming the breached metric (end-to-end hardware negative verification requires a live target run) |

##### 6.1.1. Verification Gate Harness Architecture

The verification matrix partitions validation across unit tests (`libtest`),
target compilation checks (`build`), virtual target analysis (`virtual-ets`)
and physical hardware benchmarking (`teensy41-ets`):

* **Host-Driven Hardware Gate (`teensy41-ets`)**:
  Discharges timing, real-time throughput, and physical target conditions
  (VC-1.3, VC-3.3, VC-5.3, VC-7.3, VC-8.3, VC-9.3, VC-10.3, VC-11.3, VC-12.3,
  and VC-14.3). The target example implementation, binary digest
  fingerprinting and artifact verification contracts are specified in §4.5.

* **Virtual Target Simulation (`virtual-ets`)**:
  Discharges emulation and binary footprint conditions (VC-5.2, VC-16.4,
  VC-18.2 and VC-20.1) across `examples/qemu` targets (`mps2-an500` Cortex-M7
  and RISC-V `virt` `rv32`/`rv64`). Builds and inspects three firmware
  configurations—default (`diagnostics` enabled with suites), `diagnostics`
  disabled (VC-16.4), and zero-suite firmware (VC-20.1)—combining QEMU
  execution with post-link section analysis (`llvm-size`, `llvm-objdump`) to
  verify `.data` and `.bss` metadata overhead (VC-18.2), Flash and static RAM
  ceilings, golden suite 0 discovery (VC-5.2) and emulator exit codes.

#### 6.2 Acceptance

| Claim                        | Oracle                   | Measure                               | Bound                                                       |
|:-----------------------------|:-------------------------|:--------------------------------------|:------------------------------------------------------------|
| Discovery completeness       | Source annotations       | Suites and cases reported to host     | Exact set equality                                          |
| Persistent execution         | Suite of *n* cases       | Target restarts during suite          | 0, absent injected fault                                    |
| Cycle telemetry attribution  | Case boundaries          | Reports attributed to running case    | 1:1, no orphans                                             |
| Panic capture                | Injected panic           | Forensic record received before reset | Received, with location                                     |
| Cooperative reset            | Command listener         | Reset request serviced                | Acknowledged, clean reboot                                  |
| Frame resynchronization      | Injected corrupted bytes | Frames lost before recovery           | At most one (Table A)                                       |
| Allocation freedom           | Disassembly              | Dynamic allocator symbols             | 0                                                           |
| `spin` scaling linearity     | Calibration runs         | Cycle correlation $R^2$ vs iterations | $R^2 \ge 0.999$ up to $(2^w - 1)$ cycles (Table A)          |
| `recurse` frame displacement | Host fit                 | Residual of peak stack vs depth fit   | Frame bounds with 4 B resolution and 0 B guard (Table A)    |
| Settings mutation & echo     | `SetSetting` readback    | `SettingInfo` echo and `spin` effect  | Mutated value echoed and visible to next read; 0 torn reads |
| Tare calibration baseline    | Executable dispatch      | Masked `tare` vs unmasked `spin`      | Deterministic masked baseline $\Delta c_{\text{tare}}$      |
| Diagnostic suite zero cost   | Binary footprint         | Flash and RAM delta with features off | 0 bytes Flash, 0 bytes RAM                                  |
| Diagnostic fault capture     | Injected panic/exception | Forensic record received before reset | Received, with location                                     |

#### 6.3 Limits

- **Single-threaded cooperative executive (`L-1`)**: Cases execute inside
  critical sections; a case that enters an infinite loop with interrupts masked
  cannot be preempted by `Command::TryReset`. Recovery requires external
  hardware watchdog timers.
- **Post-crash soft reset (`L-2`)**: Warm CPU reset does not reset external
  peripherals or active DMA channels.
- **Memory footprint check (`L-3`)**: Static memory bounds are evaluated against
  the Flash and static RAM ceilings specified in §7 Table A via post-link
  section analysis (`llvm-size`), while runtime stack painting measures test
  payload stack displacement below the executive dispatch frame.

---

### 7. Server Limits

**Table A: Core Limits** (Owner: that component's §7)

| Group           | Limit                                | Formula or value                                                                                                                                           | Class           | Owner          |
|:----------------|:-------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------|:---------------|
| Capacity        | Suites per firmware                  | 65,536 ids; 65,535 user suites with `diagnostics` (id 0)                                                                                                   | Fixed           | executive      |
|                 | Cases, settings, constants per suite | 65,535 (`u16` count; `0..65,535` ids)                                                                                                                      | Fixed           | `test-suite`   |
|                 | Name; description                    | ≤ 64 B; ≤ 384 B                                                                                                                                            | Derived         | `host-comm`    |
|                 | Setting types                        | 8 primitives                                                                                                                                               | Fixed           | `test-suite`   |
| Footprint       | Core Flash                           | ≤ 32 KB                                                                                                                                                    | Chosen          | executive      |
|                 | Core static RAM, zero suites         | ≤ 2 KB                                                                                                                                                     | Chosen          | executive      |
|                 | Suite Flash                          | $\sum^N_{i=0} \left(S_{\text{suite, i}} + \sum^J_{j=0} S_{\text{case, j}} + \sum^K_{k=0} S_{\text{set, k}} + \sum^L_{l=0} S_{\text{const,l}}\right)$       | Derived         | `test-suite`   |
|                 | Setting RAM                          | $\lceil (3s + 1)/a \rceil a$; $s$ without CAS                                                                                                              | Derived         | `test-suite`   |
|                 | Metadata static RAM                  | 0 B                                                                                                                                                        | Fixed           | `test-suite`   |
|                 | `diagnostics` feature                | 192 B descriptor Flash, 32 B RAM ($W = 4$)                                                                                                                 | Derived         | lead           |
| Measurement     | Cycle resolution                     | $1/f$                                                                                                                                                      | Hardware        | `cpu-profiler` |
|                 | Cycle range                          | $(2^w - 1)/f$                                                                                                                                              | Hardware        | `cpu-profiler` |
|                 | Duration resolution                  | $r = \max(1\ \text{ns}, 1/f_t)$                                                                                                                            | Fixed; Hardware | `cpu-profiler` |
|                 | Maximum masked duration              | One time-base period $T_{\text{tick}}$ without interrupts ($1\ \text{ms}$ nominal)                                                                         | Hardware        | `cpu-profiler` |
|                 | Stack resolution; guard              | 4 B (`u32` sentinel); 0 B (zero-frame paint to `sp`)                                                                                                       | Fixed           | `cpu-profiler` |
| Link and timing | Payload; frame                       | $P \le 512$ B; $F = P + H \le 518$ B ($H = 6$ B header + CRC)                                                                                              | Chosen; Fixed   | `host-comm`    |
|                 | Frame time                           | $(P + H)/R$                                                                                                                                                | Derived         | `host-comm`    |
|                 | Discovery, $N$ records               | $\le F_{\max} N / R$ ($F_{\max} = 518$ B)                                                                                                                  | Derived         | `host-comm`    |
|                 | Record rate                          | $\le R / (P + H)$                                                                                                                                          | Derived         | `host-comm`    |
|                 | Frames lost per corruption event     | ≤ 1                                                                                                                                                        | Derived         | `host-comm`    |
| Regression      | Masked tare cycle delta              | $\Delta c_{\text{tare}} - \Delta c_{\text{tare},0} \le \delta_{\text{tare}} = 2\ \text{cycles}$                                                            | Chosen          | lead           |
|                 | Stack high-watermark delta           | $s_{\text{peak}} - s_{\text{peak},0} \le \delta_{\text{stack}} = 0\ \text{B}$ (`recurse` depths $d$, $s_{\text{peak,masked}}$, $s_{\text{peak,unmasked}}$) | Chosen          | lead           |
|                 | Masked `spin` slope delta            | $(\alpha - \alpha_0) / \alpha_0 \le \varepsilon_{\text{spin}} = 0.01$ ($+1.0\%$, $\alpha_0 > 0$)                                                           | Chosen          | lead           |
|                 | Unmasked `spin_unmasked` rate delta  | $(r_k - r_{k,0}) / r_{k,0} \le \varepsilon_{\text{unmasked}} = 0.05$ ($+5.0\%$, $r_{k,0} > 0$, $K = K_0 > 0$)                                              | Chosen          | lead           |

- **Suite Flash terms** ([test-suite-design.md](test-suite-design.md) §7, word
  size $W \in \{4, 8\}$ B):
    - $S_{\text{suite, } i} = 11W + |\text{name}_i| + |\text{desc}_i|$
      (`SuiteDescriptor` $+ $ section pointer $+ $ `.rodata` string bytes).
    - $S_{\text{case, } j} = 6W + |\text{name}_j| + |\text{desc}_j|$
      (`ExecDescriptor` $+ $ `.rodata` string bytes).
    - $S_{\text{set, } k} = 7W + |\text{name}_k| + |\text{desc}_k|$
      (`Setting` $+ $ `.rodata` string bytes).
    - $S_{\text{const, } l} = 4W + 16 + |\text{name}_l| + |\text{desc}_l|$
      (`ConstantDescriptor` $+ $ `.rodata` string bytes).
- **Setting RAM terms** ([test-suite-design.md](test-suite-design.md) §7):
  $s = \text{size\_of}::\langle T \rangle ()$, $a = \text{align\_of}::\langle T \rangle ()$;
  `TripleBuffer<T>` allocates 3 value slots ($3s$) plus a 1 B `AtomicU8` state
  index rounded up to alignment $a$.
- **Framing overhead** ([host-comm-design.md](host-comm-design.md) §7):
  $H = 6$ B (`FRAME_OVERHEAD` $= 2$ B sync header `0xAA 0x55` $+ 2$ B big-endian
  payload length $+ 2$ B `CRC_16_IBM_SDLC` trailer), giving maximum frame size
  $F_{\max} = P_{\max} + H = 512 + 6 = 518$ B (`MAX_FRAME_SIZE`).
- **Regression terms** (baseline `<artifact>.old` denoted by subscript $0$,
  current `<artifact>` bare):
    - $\alpha = \left (M \sum_{i=1}^{M} N_i c_i - \left (\sum_{i=1}^{M} N_i\right)\left (\sum_{i=1}^{M} c_i\right)\right) / \left (M \sum_{i=1}^{M} N_i^2 - \left (\sum_{i=1}^{M} N_i\right)^2\right)$
      over the $M$ masked `spin_samples` $(N_i, c_i)$.
    - $r_k = c_{\text{unmasked},k} / N_k$ at each unmasked duration point
      $k \in \{0, \dots, K - 1\}$ (`spin_unmasked_samples`).
    - All baseline `recurse` depths $d$ must remain present in the current
      artifact.

**Table B: Machines**

|                  Row                  | Formula                       |         Teensy 4.x [6] | UNO R4 Minima [8] | XIAO nRF52840 [9] | ESP32-C6 (HP core) [10] |
|:-------------------------------------:|:------------------------------|-----------------------:|------------------:|------------------:|------------------------:|
|                 Core                  |                               |              Cortex-M7 |         Cortex-M4 |         Cortex-M4 |                RV32IMAC |
|                  $f$                  |                               |                600 MHz |            48 MHz |            64 MHz |                 160 MHz |
|                  FPU                  |                               |                 SP, DP |                SP |                SP |                    None |
|             Counter, $w$              |                               |       `CYCCNT`, 32 [5] |  `CYCCNT`, 32 [5] |  `CYCCNT`, 32 [5] |        `mpccr`, 32 [11] |
|           Cycle resolution            | $1/f$                         |                1.67 ns |           20.8 ns |           15.6 ns |                 6.25 ns |
|              Cycle range              | $(2^w - 1)/f$                 |                 7.16 s |            89.5 s |            67.1 s |                  26.8 s |
| Duration resolution, `SysTick` at $f$ | $r = \max(1\ \text{ns}, 1/f)$ |                1.67 ns |           20.8 ns |           15.6 ns |           Per time base |
|        On-chip RAM; 2 KB share        |                               |             1 MB; 0.2% |       32 kB; 6.3% |      256 kB; 0.8% |            512 KB; 0.4% |
|      On-chip Flash; 32 KB share       |                               |               External |     256 kB; 12.5% |        1 MB; 3.1% |                External |
|                  USB                  |                               | HS capable; example FS |                FS |                FS |        FS (Serial/JTAG) |

ARMv6-M: no `CYCCNT`, so cycles are reported absent, and `TripleBuffer<T>`
falls back to one slot. QEMU: footprint and capacity rows apply; timing rows
do not. ESP32-S3 (Xtensa) is outside C-1.

**Table C: Links**

| Link                       |  $R$ (B/s) | 518-B frame | 256-record discovery | 82-B records/s | Basis                  |
|:---------------------------|-----------:|------------:|---------------------:|---------------:|:-----------------------|
| UART 115,200 8N1           |     11,520 |     45.0 ms |               11.5 s |            140 | 10 bits per byte [11]  |
| USB FS bulk, 64-B packets  |  1,216,000 |     0.43 ms |              0.109 s |         14,829 | USB 2.0 Table 5-9 [7]  |
| USB HS bulk, 512-B packets | 53,248,000 |      9.7 µs |               2.5 ms |        649,365 | USB 2.0 Table 5-10 [7] |

Bus ceilings; host stacks lower them. Measured rates replace them later. The
82-B frame carries 16 `f32`.

*All target telemetry paths operate with zero dynamic heap allocations.*

---

### 8. Risks & Open Questions

* **RTT Buffer Overflow**: High-frequency logging over SEGGER RTT can overflow
  target buffers if the host probe does not service the channel quickly enough.
* **Watchdog Integration**: Hardware watchdog driver support and hung-case
  recovery are deferred to the ETS-2 executive and `Session` work.
* **Artifact Digest Determinism**: `teensy41-ets` hashes sorted POSIX relative
  paths and LF-normalized file contents across target sources, host runner
  sources, and `examples/teensy4/Cargo.lock` so macOS and Linux checkouts
  produce identical SHA-256 digests independent of host paths or host compiler
  triples, while still compiling the target firmware with `--locked`.

---

### 9. Development Plan

| Phase                                 | Delivers                                                                           | Requirements                                                  | Effort | Status   |
|:--------------------------------------|:-----------------------------------------------------------------------------------|:--------------------------------------------------------------|:-------|:---------|
| 1. Test Discovery & Suite Model       | Test suite data model (`test-suite`) and procedural macros (`macros`) in `ETS-1`   | FR-4, FR-15, NFR-1, C-1                                       | 5 days | Complete |
| 2. CPU Profiling & Measurement        | Hardware performance profiling and stack watermarking (`cpu-profiler`) in `ETS-1`  | FR-7, FR-8, FR-9, FR-10, C-1                                  | 3 days | Complete |
| 3. Host Communications & Framing      | Packet-framed transport and Postcard serialization (`host-comm`) in `ETS-1`        | FR-11, FR-12, FR-13, C-1                                      | 3 days | Complete |
| 4. ETS Executive & Execution Platform | Persistent command loop, dispatch, lifecycle tracking (`ets-executive`) in `ETS-1` | FR-1, FR-2, FR-3, FR-5, FR-6, FR-13, FR-14, FR-16, FR-17, C-2 | 4 days | Complete |

---

### 10. Revision History

| Revision | Date              | Author                                                     | Description                                                                                                                                                                                                                                           |
|:---------|:------------------|:-----------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1.0      | August 29, 2026   | @MitchellDScott                                            | Embedded Test Server: linker-section discovery, CRC-16 `postcard` framing and the `control-rs-ets` crate.                                                                                                                                             |
| 2.0      | November 8, 2026  | @MitchellDScott, Antigravity                               | Lead architecture coordinating ETS-1, ETS-2, and ETS-3; aligned high-level link conditions, phased development plan, and pure Platform data struct. Affects FR-7.                                                                                     |
| 2.1      | November 15, 2026 | @MitchellDScott, Antigravity                               | Derive product requirements from ConOps scenarios and verify each through component links and integration tests. Affects C-1, C-2, C-3, FR-1, FR-2, FR-3, FR-4, FR-5, FR-6, FR-7, FR-8, FR-9, FR-10, FR-11, FR-12, FR-13, FR-14, FR-15, NFR-1, NFR-2. |
| 3.0      | November 21, 2026 | @MitchellDScott, Antigravity                               | Align cycle profiling, tare baseline, target-agnostic diagnostic suite, and host diagnostic session. Affects FR-7, FR-8, FR-9, FR-10, FR-11, FR-12, FR-15, FR-16, NFR-1.                                                                              |
| 3.1      | November 25, 2026 | @MitchellDScott, Gemini 4 Argon, Claude Sonnet 5.5         | Restore duration measurement, align Suite Flash summation, wrap HostComms in FramedComms, split FR-7, and sync profiler link conditions.                                                                                                              |
| 3.2      | November 27, 2026 | @MitchellDScott, Gemini 4 Argon                            | Specify host diagnostic session, HardwareGateArtifact, golden suite 0 checks, and contiguous IDs. Affects NFR-1, NFR-2.                                                                                                                               |
| 3.3      | December 2, 2026  | @MitchellDScott, Gemini 4 Carbon, Claude Opus 5.5          | Align tare stack guard enforced at session record time, two-regime spin sweep within a 1 s budget and shared-stack ISR bounds.                                                                                                                        |
| 3.4      | December 2, 2026  | @MitchellDScott, Gemini 4 Carbon, Gemini 4 Carbon (Medium) | Align 8 B ARM `tare` bound, deterministic source and lockfile digests, `CPUProfiler` diagram, and `VC-10.2`.                                                                                                                                          |
| 3.5 | December 4, 2026 | @MitchellDScott, Gemini 4 Neon | Add on-target hardware regression bounds, formulas, baseline rotation, and libtest conditions to teensy41-ets. Affects FR-18. |

---

## References

[1] embedded-test, "embedded_test," *docs.rs*. [Online].
Available: https://docs.rs/embedded-test/latest/embedded_test/. Accessed: Aug.
7, 2026.

[2] Noah Pendleton, "Measuring Stack Usage the Hard Way," *Interrupt (Memfault
blog)*. [Online].
Available: https://interrupt.memfault.com/blog/measuring-stack-usage. Accessed:
Aug. 7, 2026.

[3] Nick Miller, "How Golioth uses Hardware-in-the-Loop (HIL) Testing: Part 2,"
*The Golioth Developer Blog*, 2022. [Online].
Available: https://blog.golioth.io/golioth-hil-testing-part2/. Accessed: Aug. 7,

2026.

[4] National Instruments (Emerson), "Hardware-in-the-Loop (HIL) Testing," *NI
solutions pages*, 2026. [Online].
Available: https://www.ni.com/en/solutions/hardware-in-the-loop-testing.html.
Accessed: Aug. 7, 2026.

[5] Arm Limited, "Armv7-M Architecture Reference Manual," ARM DDI 0403E.e, 2021.
[Online]. Available: https://developer.arm.com/documentation/ddi0403/latest.
Accessed: Oct. 13, 2026.

[6] NXP Semiconductors, "i.MX RT1060 Processor Reference Manual," Rev. 3, Jul.

2021. [Online].
      Available: https://www.nxp.com/docs/en/reference-manual/IMXRT1060RM.pdf.
      Accessed: Oct. 13, 2026.

[7] Compaq, Hewlett-Packard, Intel, Lucent, Microsoft, NEC and Philips,
"Universal Serial Bus Specification," USB Implementers Forum, Revision 2.0,
Apr. 2000. [Online].
Available: https://www.usb.org/document-library/usb-20-specification. Accessed:
Oct. 12, 2026.

[8] Arduino, "Arduino UNO R4 Minima User Manual," Arduino, SKU: ABX00080, 2026.
[Online].
Available: https://docs.arduino.cc/resources/datasheets/ABX00080-datasheet.pdf.
Accessed: Oct. 13, 2026.

[9] Nordic Semiconductor, "nRF52840 Product Specification," Nordic
Semiconductor, v1.5, 2021. [Online].
Available: https://infocenter.nordicsemi.com/pdf/nRF52840_PS_v1.5.pdf.
Accessed: Nov. 18, 2026.

[10] Espressif Systems, "ESP32-C6 Series Datasheet," Espressif Systems, v1.6,

2026. [Online].
      Available:
      https://www.espressif.com/sites/default/files/documentation/esp32-c6_datasheet_en.pdf.
      Accessed: Nov. 18, 2026.

[11] Espressif Systems, "ESP32-C6 Technical Reference Manual," Espressif
Systems, Version 1.2, 2026. [Online].
Available:
https://www.espressif.com/sites/default/files/documentation/esp32-c6_technical_reference_manual_en.pdf.
Accessed: Nov. 18, 2026.
