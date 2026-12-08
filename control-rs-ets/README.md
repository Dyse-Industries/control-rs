# `control-rs-ets`

Target-side `no_std` Embedded Test Server (ETS): transport and profiler
traits, framed command and telemetry protocol, and the server event loop.
[Design](../documentation/ets/embedded-test-server-design.md) · [Overview](../documentation/ets/ets-overview.md) · [Workspace](../README.md)

| Module | Contents | Design |
|:--|:--|:--|
| `comms` | `HostComms`, frame reader, telemetry framing (CRC-16) | [host-comm-design](../documentation/ets/host-comm-design.md) |
| `profiler` | `CPUProfiler` cycle and stack measurement | [cpu-profiler-design](../documentation/ets/cpu-profiler-design.md) |
| `settings` | Host-adjustable atomic test settings | [test-suite-design](../documentation/ets/test-suite-design.md) |
| `server` | `Context` and the event loop | [embedded-test-server-design](../documentation/ets/embedded-test-server-design.md) |

## End-User Example

Implement `HostComms` for the target transport and `CPUProfiler` for its
timer, then pass both to `Context`:

```rust
#![no_std]
#![no_main]

use control_rs_ets::comms::HostComms;
use control_rs_ets::server::{BoardInfo, Context};
use control_rs_ets::CPUProfiler;
use control_rs_macros::{ets_setup, ets_suite};

// 1. Define target-side communication channel (e.g., UART or Semihosting)
struct UartComms;

impl HostComms for UartComms {
    type Error = ();

    fn read(&mut self, buf: &mut [u8]) -> Result<usize, Self::Error> {
        let mut count = 0;
        while count < buf.len() {
            let Some(byte) = read_uart_byte() else {
                break;
            };
            buf[count] = byte;
            count += 1;
        }
        Ok(count)
    }

    fn write(&mut self, bytes: &[u8]) -> Result<(), Self::Error> {
        for &byte in bytes {
            write_uart_byte(byte);
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }
}

// 2. Define target-side CPU profiling utilities
struct SystemCPUUtils;

impl CPUProfiler for SystemCPUUtils {
    type Cycles = u64;
    type Timestamp = u64;

    fn elapsed_nanos(&self, t0: u64, t1: u64) -> u64 {
        t1.saturating_sub(t0)
    }

    fn get_cycles(&self) -> u64 {
        get_cycles()
    }

    fn get_sp(&self) -> usize {
        get_sp()
    }

    fn get_stack_end(&self) -> usize {
        0
    }

    fn read_timestamp(&self) -> u64 {
        get_nanoseconds()
    }
}

// Helper stub functions
fn read_uart_byte() -> Option<u8> { None }
fn write_uart_byte(_b: u8) {}
fn get_cycles() -> u64 { 0 }
fn get_nanoseconds() -> u64 { 0 }
fn get_sp() -> usize { 0 }

// 3. Declare a test suite
#[ets_suite]
pub mod pid_control_suite {
    pub static TARGET_HEADING: u32 = 180;

    fn test_step_response() {
        // Test logic using target settings
        assert!(TARGET_HEADING.get() == 180);
    }
}

// 4. Initialize ETS
#[ets_setup]
fn setup() -> Context<UartComms, SystemCPUUtils> {
    Context::new(
        UartComms,
        SystemCPUUtils,
        BoardInfo::from_target(1, 100_000_000),
    )
}
```

## Examples

Host-executable demonstration examples live under `examples/`:

- `cargo run -p control-rs-ets --example cpu_profiler`: Demonstrates `CPUProfiler` trait hooks and stack watermarking.
- `cargo run -p control-rs-ets --example ets_suite`: Demonstrates `#[ets_suite]` module macro transformation, inferred test cases, typed parameters, and zero-allocation execution.

## QA / Testing

To ensure that the target-side abstractions, serialization and compilation
build, execute the following commands:

### Target Compilation Check

Verify that the crate compiles for the thumbv7em target
architecture (configured in `Cargo.toml` / QEMU profile):

```bash
cargo check --package control-rs-ets --target thumbv7em-none-eabihf
```

### Workspace Unit Tests

Ensure ETS serialization/deserialization logic behaves as expected under host-side
unit testing:

```bash
cargo test --package control-rs-ets
```