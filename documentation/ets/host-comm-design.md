# HostComms Trait and Wire Protocol (host-comm)

![Date Badge](https://img.shields.io/badge/Date-August_29,_2026-blue)
![Author Badge](https://img.shields.io/badge/Author-@MitchellDScott-blueviolet)
![Design Status Badge](https://img.shields.io/badge/Design%20Status-Shipped-blue)

---

### 1. Introduction

The `control-rs-ets::comms` module serves two distinct roles across a single
shared wire protocol:

1. A `#![no_std]`, zero-allocation byte-stream trait (`HostComms`: `read`,
   `write`, `flush`) that target firmware implements for its physical
   peripheral (UART, USB CDC, TCP or debug probe), paired with the
   `FramedComms<C>` adapter that `Context` uses internally to decode `Command`
   frames and encode `Telemetry` frames for `Server`
   ([ets-executive-design.md](ets-executive-design.md)). Target users never
   touch `FrameReader`, `FrameEncoder` or `postcard`.
2. The symmetric wire schemas (`Command`, `Telemetry`, `PROTOCOL_VERSION`)
   and framing primitives (`FrameEncoder`, `FrameReader`) that host runners and
   verification gates link to implement host sessions.

---

### 2. Requirements

#### 2.1 Functional Requirements

- **FR-1 - Target Transport Abstraction**: The target firmware must expose a
  hardware-agnostic byte-stream trait (`HostComms`) to read incoming bytes,
  write outgoing bytes, and flush data without coupling test execution or wire
  framing to physical peripheral hardware.
- **FR-2 - Bidirectional Framed Packet Exchange**: The system must support
  host-to-target command packets and target-to-host telemetry packets over a
  shared byte stream using compact binary framing (`0xAA 0x55` sync header,
  2-byte big-endian length, `postcard` payload and 2-byte CRC-16 checksum).
- **FR-3 - Explicit Wire-Contract Revision**: The protocol carries an explicit
  `PROTOCOL_VERSION` revision identifier in target telemetry that a host checks
  before acting on any payload, preventing misinterpretation of schema changes.
- **FR-4 - Target Hardware and Environment Telemetry**: The target must transmit
  hardware identity and environment metadata - including board identifier, core
  clock frequency and FPU capability flags - enabling the host to interpret
  timing and platform capabilities without local out-of-band assumptions.
- **FR-5 - Catastrophic Failure and Panic Capture**: The target wire schema must
  represent panics and hardware exceptions (`PanicReport` with source file, line
  number, and diagnostic message) for transmission as prioritized telemetry
  before halting or rebooting.
- **FR-6 - Multiplexed Firmware Log Stream**: A `HostComms` implementation may
  carry the firmware's own log output on the same physical communication link,
  and the host separates that text from telemetry frames. ETS defines no log
  API.
- **FR-7 - Wire Contract Golden Vectors**: The wire protocol defines stable,
  append-only `postcard` schemas for `Command` and `Telemetry`, verified against
  checked-in golden byte vectors.

#### 2.2 Non-Functional Requirements

- **NFR-1 - Low Latency & Determinism**: Telemetry serialization and framing
  execute deterministically in bounded single-pass operations without unbounded
  loops.
- **NFR-2 - Bounded Stack & Predictable Footprint**: Serialization and framing
  paths operate within bounded, pre-allocated stack envelopes without recursion
  or dynamic heap allocation.
- **NFR-3 - Stream Resynchronization & Framing Integrity**: Corrupted or
  truncated bytes before or between sync headers are discarded cleanly, and
  `FrameReader` resynchronizes automatically on the next valid sync header.

#### 2.3 Constraints

- **C-1 - Strict `#![no_std]` and Zero Heap Allocation**: The target firmware
  library must compile under `#![no_std]` with strictly zero dynamic heap
  allocation.
- **C-2 - Frame Size Envelope**: Maximum payload length is bounded at
  `MAX_PAYLOAD_SIZE = 512` bytes (`MAX_FRAME_SIZE = 518` bytes) to prevent
  buffer
  overruns on memory-constrained microcontrollers.
- **C-3 - Physical Interface Scope**: Target transport implementations are
  restricted to standard embedded peripherals (UART, USB CDC, Ethernet MAC/PHY)
  or hardware debug probes (SWD/JTAG).

---

### 3. Technical Overview

The `host-comm` architecture is partitioned into three layers separating the
target byte-stream contract, the shared wire format and the host session API:

1. **Target-Side Server Contract (`HostComms` & `FramedComms<C>`)**: Target
   peripheral drivers (UART DMA, USB CDC, TCP) implement raw non-blocking byte
   I/O via `HostComms` (`read`, `write`, `flush`). `Context` wraps the user's
   `C: HostComms` in `FramedComms<C>`, which drives `FrameReader` and
   `FrameEncoder` internally so the target user never interacts with framing or
   `postcard` serialization.
2. **Shared Wire Schema & Packet Framing**: Compact binary framing (`0xAA 0x55`
   sync header, 2-byte big-endian length, `postcard` payload and 2-byte
   `CRC_16_IBM_SDLC` trailer) wrapping the shared `Command` and `Telemetry`
   schemas and `PROTOCOL_VERSION` handshake [1], [3], [4].
3. **Host-Side Session Primitives**: Host session building blocks
   (`FrameEncoder::frame_command`, stateful `FrameReader` decoding with
   interleaved log-stream demultiplexing, and `TargetInfo` handshake validation)
   that allow host test runners and verification gates to drive target sessions
   over any byte stream (USB CDC, UART, TCP or QEMU serial stdio). Only host
   session implementations directly invoke `FrameEncoder` and `FrameReader`.

```mermaid
graph TD
    subgraph "1. Target-Side Server Contract (no_std MCU)"
        SRV["ETS Server Event Loop"]
        FC["FramedComms<C>\n(poll_command / send_telemetry / flush)"]
        HC_TRAIT["C: HostComms Trait\n(read / write / flush)"]
        DRV["Target Peripheral Driver\n(UART / USB CDC / TCP / Semihosting)"]
        SRV <-->|" Command / Telemetry "| FC
        FC <-->|" Raw framed bytes "| HC_TRAIT
        HC_TRAIT <-.-> DRV
    end

    DRV <==>|" 2. Shared Wire Protocol\n0xAA 0x55 + Len + Postcard + CRC-16\n(+ Multiplexed Raw Firmware Logs) "| H_IO

    subgraph "3. Host-Side Session Primitives (std Host)"
        H_IO["Host Byte-Stream Transport\n(Serial / USB CDC / TCP / QEMU Stdio)"]
        H_API["Host Session API (control-rs-ets::comms)\nFrameEncoder::frame_command\nFrameReader (Telemetry Rx + Log Demux)"]
        SESS["Host Session / Runner / CI Gate"]
        H_IO <--> H_API
        H_API <-->|" Commands / Telemetry + Raw Logs "| SESS
    end
```

---

### 4. Architecture

#### 4.1. Target-Side Server Contract: `HostComms` Trait and `FramedComms<C>`

Serves: FR-1, FR-2, NFR-1, NFR-2, NFR-3

On the target microcontroller, board authors implement `HostComms` as a pure
non-blocking byte-stream interface (`read`, `write`, `flush`). `Context::new`
([ets-executive-design.md](ets-executive-design.md) §4.1) wraps the user's
`C: HostComms` inside `FramedComms<C>`, which sits between `Server` and `C` to
perform all `FrameReader` command reassembly and `FrameEncoder` telemetry
framing automatically:

```rust
pub type DecodedFrame<'a> = &'a [u8];
pub type PollResult<E> = Result<Option<Command>, E>;
pub type SendResult<E> = Result<(), E>;

pub trait HostComms {
    /// The error type associated with transport failures.
    type Error;

    /// Closes the communication interface (for example, signaling semihosting exit).
    fn close(&mut self) {}

    /// Closes the communication interface with a failure or error status.
    fn close_on_failure(&mut self) {}

    /// Flush any pending buffered data out to the physical interface.
    fn flush(&mut self) -> SendResult<Self::Error>;

    /// Read available incoming bytes into `buf` without blocking.
    ///
    /// Returns `Ok(0)` when no bytes are currently ready.
    fn read(&mut self, buf: &mut [u8]) -> Result<usize, Self::Error>;

    /// Write raw bytes to the physical transport.
    fn write(&mut self, bytes: &[u8]) -> SendResult<Self::Error>;
}

pub struct FramedComms<C> {
    comms: C,
    reader: FrameReader,
    rx_buf: [u8; 64],
    rx_pos: usize,
    rx_len: usize,
}

impl<C: HostComms> FramedComms<C> {
    pub const fn new(comms: C) -> Self;
    pub const fn inner(&self) -> &C;
    pub fn inner_mut(&mut self) -> &mut C;
    pub fn close(&mut self);
    pub fn close_on_failure(&mut self);
    pub fn flush(&mut self) -> SendResult<C::Error>;
    pub fn poll_command(&mut self) -> PollResult<C::Error>;
    pub fn send_telemetry(&mut self, telemetry: &Telemetry<'_>) -> SendResult<C::Error>;
}
```

- **Separation of Concerns**: Target board code implements `HostComms` and moves
  raw bytes to and from the hardware peripheral without importing `FrameReader`,
  `FrameEncoder`, `Command`, `Telemetry` or `postcard`.
- **Buffered Multi-Command Polling**: `FramedComms::poll_command` drains any
  unconsumed bytes in `rx_buf[rx_pos..rx_len]` through `self.reader.handle_byte`
  before calling `self.comms.read(&mut self.rx_buf)`, ensuring back-to-back
  commands arriving in a single USB CDC packet or DMA burst are decoded in
  sequence without dropping trailing bytes.
- **Zero-Allocation Telemetry Send**: `FramedComms::send_telemetry` encodes the
  `Telemetry` variant into a stack buffer `[0u8; MAX_FRAME_SIZE]` via
  `FrameEncoder::frame_telemetry` and passes `&buf[..len]` to
  `self.comms.write(...)`.

#### 4.2. Shared Wire Schema & Binary Serialization (`Command` & `Telemetry`)

Serves: FR-2, FR-3, FR-4, FR-5, FR-7, C-1, C-2

Suite discovery payload records (`SuiteInfo<'a>`, `TestInfo<'a>`,
`ConstantInfo<'a>`, `SettingInfo<'a>`), `Profile`, and `SettingValue` are owned
by [test-suite-design.md](test-suite-design.md) §4.1 and §4.2. Commands and
telemetry frames wrap those records in a shared wire schema:

```rust
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Command {
    ListSuites,
    RunExecutable {
        suite_id: u16,
        test_id: u16,
    },
    SetSetting {
        setting_id: u16,
        suite_id: u16,
        value: SettingValue,
    },
    TryReset,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Telemetry<'a> {
    DiscoveryComplete,
    Log(LogMessage<'a>),
    MetricReport(MetricReport),
    SettingInfo(SettingInfo<'a>),
    SuiteInfo(SuiteInfo<'a>),
    TargetPanic(PanicReport<'a>),
    TestInfo(TestInfo<'a>),
    TestStateChange(TestStateChange),
    TargetInfo {
        protocol_version: u8,
        board_id: u16,
        core_clock_hz: u32,
        fpu_flags: u8,
    },
    ConstantInfo(ConstantInfo<'a>),
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LogMessage<'a> {
    pub payload: &'a str,
    pub suite_id: u16,
    pub test_id: u16,
    pub timestamp_ns: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MetricReport {
    pub cycles: u64,
    pub stack_peak: u32,
    pub suite_id: u16,
    pub test_id: u16,
    pub time_ns: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PanicReport<'a> {
    pub file: &'a str,
    pub line: u32,
    pub message: &'a str,
}

#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    serde::Serialize,
    serde::Deserialize
)]
pub enum TestState {
    Failed,
    Passed,
    Pending,
    Running,
}

#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    serde::Serialize,
    serde::Deserialize
)]
pub struct TestStateChange {
    pub state: TestState,
    pub suite_id: u16,
    pub test_id: u16,
}
```

`TestInfo` ([test-suite-design.md](test-suite-design.md) §4.1) carries the
`Profile` arm (`Full = 0`, `Unmasked = 1`, `Off = 2`) so the host
knows during discovery whether to expect a subsequent `MetricReport` and whether
the numbers
include interrupt handlers. `MetricReport` retains its full schema: metrics are
all present (emitted for `Full` and `Unmasked`) or all absent (omitted for
`Off`, which emits only
`TestStateChange(TestState::Passed)`).

To minimize parsing overhead and memory usage in a `#![no_std]` environment, the
architecture uses the `postcard` crate [1].

Postcard achieves a minimal wire footprint through:

* **Varints**: Variable-length integer encoding that compresses smaller
  numbers into fewer bytes [1].
* **Endianness**: Explicit Little-Endian byte ordering matching native
  microcontroller architectures (ARM Cortex-M, RISC-V).
* **Zero Allocation**: Serialization directly into pre-allocated static
  buffers [1].

##### 4.2.1. Discriminant Stability and `PROTOCOL_VERSION`

`postcard` encodes a tagged union as a `varint(u32)` discriminant followed by
the variant value [1], [2]. Variant order and field order are therefore part of
the wire contract: inserting a variant ahead of an existing one renumbers every
later discriminant.

FR-3 and FR-4 are discharged by `PROTOCOL_VERSION` and `Telemetry::TargetInfo`,
both in `control-rs-ets::comms`. `PROTOCOL_VERSION` is a `u8` constant in
`control-rs-ets::comms` incremented whenever `Command` or `Telemetry` gains,
loses, or reorders a variant, or whenever a variant's payload changes shape.
The target transmits `Telemetry::TargetInfo` carrying `protocol_version`,
`board_id`, `core_clock_hz`, and `fpu_flags` (from `BoardInfo`,
[ets-executive-design.md](ets-executive-design.md) §4.6) as the first frame of
discovery. A host consumer that receives a `protocol_version` value other than
its own compiled `PROTOCOL_VERSION` constant terminates the session immediately
and reports the mismatch without attempting to decode further frames.

- Variants are appended, never inserted or reordered.
- Existing variant payload fields and their order are immutable.

#### 4.3. Shared Packet Framing & Stream Resynchronization

Serves: FR-2, NFR-1, NFR-2, NFR-3, C-2

Serial channels like UART and USB CDC operate as continuous byte streams without
inherent packet boundaries. Both the target `HostComms` driver and the host
session use `FrameEncoder` and `FrameReader` to frame and recover packets with
`0xAA 0x55` sync headers and `CRC_16_IBM_SDLC` integrity checks:

```rust
pub const FRAME_OVERHEAD: usize = 6;
pub const MAX_PAYLOAD_SIZE: usize = 512;
pub const MAX_FRAME_SIZE: usize = 518;
pub const PROTOCOL_VERSION: u8 = 2;

pub struct FrameReader {
    /* internal state and 512-B payload buffer */
}

impl FrameReader {
    pub const fn new() -> Self;
    pub const fn is_idle(&self) -> bool;
    pub fn handle_byte(&mut self, byte: u8) -> Option<DecodedFrame<'_>>;
}

pub struct FrameEncoder;

impl FrameEncoder {
    pub fn frame_payload(payload: &[u8], dest: &mut [u8]) -> Result<usize, postcard::Error>;
    pub fn frame_command(cmd: &Command, dest: &mut [u8]) -> Result<usize, postcard::Error>;
    pub fn frame_telemetry(telemetry: &Telemetry<'_>, dest: &mut [u8]) -> Result<usize, postcard::Error>;
}

pub fn frame_telemetry(telemetry: &Telemetry<'_>, dest: &mut [u8]) -> Result<usize, postcard::Error>;
```

* **Sync Header**: 2 bytes (`0xAA 0x55`) identifying the start of a frame.
* **Payload Length**: 2 bytes (big-endian `u16`) specifying the serialized
  `postcard` payload length in `1..=MAX_PAYLOAD_SIZE`.
* **Postcard Payload**: Up to 512 bytes of `postcard`-serialized `Command`
  (host-to-target) or `Telemetry` (target-to-host) data.
* **Integrity Check**: 2-byte big-endian `CRC_16_IBM_SDLC` checksum [3], [7]
  appended after the payload and computed strictly over `payload[..len]`.
* **Resynchronization on Corruption**: On a CRC-16 mismatch or an invalid length
  prefix (`0` or `> 512` B), `FrameReader` abandons the candidate header and
  rescans buffered bytes starting from `sync + 1` (`0x55`). This bounds packet
  loss to at most the single corrupted frame without requiring a separate header
  CRC.

#### 4.4. Target-Side Zero On-Target String Formatting

Serves: FR-1, FR-2, NFR-2

Standard string formatting on a microcontroller is computationally and
space-expensive, bloating target Flash memory with static templates and
consuming CPU cycles to interpolate values. On the target side, log messages
and telemetry are captured as structured byte or string slices within
`postcard`-serialized enums with no on-target string formatting (see
[embedded-test-server-design.md](embedded-test-server-design.md) §7).

#### 4.5. Target-Side Peripheral Driver Integration

Serves: FR-1, FR-6, C-3

Target board crates implement `HostComms` (§4.1) by wrapping platform-specific
peripheral drivers (such as UART DMA, USB CDC, TCP or semihosting byte streams)
and passing the driver instance to `Context::new`:

- **Non-Blocking Byte Read (`read`)**: Copies available bytes from the
  peripheral receive FIFO or USB CDC endpoint into `buf` and returns the byte
  count (`Ok(0)` when idle). `FramedComms::poll_command` feeds those bytes
  through its
  internal `FrameReader` and decodes verified `Command` payloads while
  discarding unframed noise bytes.
- **Raw Byte Write (`write`)**: Writes the slice provided by
  `FramedComms::send_telemetry` (already framed with `0xAA 0x55`, length,
  `postcard` payload and CRC-16) into the peripheral transmit buffer or
  endpoint.
- **Transport & Logger Flushing (`flush`)**: Drains pending transmit buffers to
  the physical bus before the target enters a critical section or idle wait. A
  target firmware may share the same physical link for its own logger output
  (FR-6); ETS defines no target logging API, and draining any shared logger
  buffer occurs inside `flush()`, which `Server::run` calls via `FramedComms`
  on every poll iteration and after test execution.

#### 4.6. Host-Side Session Primitives & Log Demultiplexing

Serves: FR-2, FR-3, FR-4, FR-6, NFR-3, C-3

To make host-side sessions easy to implement without duplicating wire logic,
`control-rs-ets::comms` compiles unchanged on `std` host targets. Host sessions,
diagnostic runners and CI gates
([embedded-test-server-design.md](embedded-test-server-design.md) §4.5) use the
host-side counterparts of the framing API over any bidirectional byte stream
(serial port, USB CDC device, TCP socket or spawned QEMU subprocess stdio):

- **Outbound Command Encoding (`FrameEncoder::frame_command`)**: A host session
  encodes `Command` requests (`ListSuites`, `RunExecutable`, `SetSetting`,
  `TryReset`) into a `[u8; MAX_FRAME_SIZE]` buffer with a single call to
  `FrameEncoder::frame_command(&cmd, &mut buf)` and writes the resulting slice
  to the host transport.
- **Inbound Telemetry Decoding & Firmware Log Separation (`FrameReader`)**: The
  target-to-host stream carries both binary `Telemetry` frames and raw,
  unframed firmware log text (FR-6). The host session feeds incoming stream
  bytes through `FrameReader`:
    1. Stream bytes arriving while `FrameReader` is idle outside a frame
       (`WaitStart1`) are forwarded directly to the host log text sink.
    2. When a `0xAA 0x55` sync sequence is encountered, candidate frame bytes
       are buffered until length and `CRC_16_IBM_SDLC` validation complete.
    3. If length validation (`1..=512` B) or CRC-16 verification fails (for
       example, when raw firmware log text happens to contain `0xAA 0x55`), the
       leading `0xAA` byte is emitted to the host log text sink and the reader
       re-feeds the buffered bytes starting from `sync + 1` (`0x55`), preserving
       every log character while recovering frame alignment.
    4. When a valid frame is returned (`Some(payload)`), the host session
       decodes it with `postcard::from_bytes::<Telemetry<'_>>(payload)`.
- **Session Handshake & Target Metadata (`Telemetry::TargetInfo`)**: A host
  session initiates discovery by sending `Command::ListSuites` and inspecting
  the leading `Telemetry::TargetInfo` frame. It verifies
  `protocol_version == PROTOCOL_VERSION` (aborting the session immediately on
  mismatch, FR-3) and records `board_id`, `core_clock_hz`, and `fpu_flags`
  (FR-4) to interpret target cycle counts and hardware capabilities.

#### 4.7. Error Handling

- `FrameEncoder` and `frame_telemetry` return `Result<usize, postcard::Error>`,
  yielding `Err(postcard::Error::SerializeBufferFull)` when
  `dest.len() < FRAME_OVERHEAD`,
  when a payload exceeds `MAX_PAYLOAD_SIZE` (512 B), or when the destination
  slice cannot hold `payload_len + FRAME_OVERHEAD`.
- `FrameReader::handle_byte` drops frames with payload lengths outside
  `1..=MAX_PAYLOAD_SIZE` or failing `CRC_16_IBM_SDLC` verification and
  resynchronizes by rescanning from `sync + 1` without panicking.

#### 4.8. Dependencies

| Crate      | Features                              | `no_std` | Justification                                                        |
|:-----------|:--------------------------------------|:---------|:---------------------------------------------------------------------|
| `serde`    | `derive` (`default-features = false`) | Yes      | Zero-allocation serialization derives for `Command` and `Telemetry`. |
| `postcard` | `default-features = false`            | Yes      | Compact varint wire serialization into fixed stack buffers [1].      |
| `crc`      | `default-features = false`            | Yes      | Table-driven `CRC_16_IBM_SDLC` frame integrity verification [3].     |

---

### 5. Alternatives

* **Text-Based Serialization (JSON, XML)**: Considered for human readability
  over a serial monitor, but rejected due to bandwidth, parsing and formatting
  overhead on constrained microcontrollers.
* **Protobuf & FlatBuffers**: Protobuf requires a memory-allocation-heavy
  deserialization step, which is unacceptable under strict `#![no_std]`.
  Postcard was selected for its native Rust type mapping, zero-allocation design
  and variable-length integer compression [1].
* **Standard Printing (`printf`)**: Rejected for primary telemetry because it
  stores
  large static format string templates in Flash and consumes excessive CPU
  cycles.

---

### 6. Verification & Validation

#### 6.1 Verification

| Condition | Requirement | Method    | Target                                                                                                                                                                                                                     | Criterion                                                                                                                                                                                                    |
|:----------|:------------|:----------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| VC-1.1    | FR-1        | `libtest` | `control_rs_ets::comms::tests::test_host_comms_defaults`                                                                                                                                                                   | `HostComms` byte-stream methods (`read`, `write`, `flush`, `close`, `close_on_failure`) and `FramedComms` (`poll_command`, `send_telemetry`) execute cleanly on drivers; FR-1 holds iff this condition holds |
| VC-2.1    | FR-2        | `libtest` | `control_rs_ets::comms::tests::test_frame_encoder_payload_and_command`, `control_rs_ets::comms::tests::test_frame_telemetry_round_trip_and_corruption`, `control_rs_ets::comms::tests::test_frame_reader_invalid_checksum` | All variants round-trip through `FrameEncoder` and `FrameReader` and corrupted frames are rejected; FR-2 holds iff all conditions hold                                                                       |
| VC-2.2    | FR-2        | `libtest` | `control_rs_ets::comms::tests::test_frame_telemetry_byte_layout`                                                                                                                                                           | State transition telemetry packets serialize with exact byte layout and CRC-16 checksum verification                                                                                                         |
| VC-2.3    | FR-2        | `libtest` | `control_rs_ets::comms::tests::test_frame_telemetry_length_accounting_across_variants`                                                                                                                                     | Telemetry payload variants serialize within wire format length bounds without truncation                                                                                                                     |
| VC-2.4    | FR-2        | `libtest` | `control_rs_ets::comms::tests::the_length_field_is_big_endian_across_both_bytes`                                                                                                                                           | Frame header length fields serialize in big-endian byte order with CRC-16 integrity verification                                                                                                             |
| VC-3.1    | FR-3        | `libtest` | `control_rs_ets::comms::tests::test_golden_wire_vector_target_info`                                                                                                                                                        | `Telemetry::TargetInfo` carries `PROTOCOL_VERSION` at a fixed discriminant so version mismatches are detectable; FR-3 holds iff this condition holds                                                         |
| VC-4.1    | FR-4        | `libtest` | `control_rs_ets::comms::tests::test_golden_wire_vector_target_info`                                                                                                                                                        | `Telemetry::TargetInfo` serializes `protocol_version`, `board_id`, `core_clock_hz`, and `fpu_flags`; FR-4 holds iff this condition holds                                                                     |
| VC-5.1    | FR-5        | `libtest` | `control_rs_ets::comms::tests::test_golden_wire_vectors_telemetry`                                                                                                                                                         | `Telemetry::TargetPanic` captures source file, line number, and message and matches its golden wire encoding; FR-5 holds iff both conditions hold                                                            |
| VC-5.2    | FR-5        | `libtest` | `control_rs_ets::comms::tests::test_frame_telemetry_round_trip_and_corruption`                                                                                                                                             | Panic telemetry frame serialization round-trips through postcard encoding with CRC-16 checksum integrity                                                                                                     |
| VC-6.1    | FR-6        | `libtest` | `control_rs_ets::comms::tests::test_frame_reader_interleaved_log_stream_and_telemetry`                                                                                                                                     | Byte stream mixing raw firmware log text and valid telemetry frames separates into the exact expected text and telemetry payloads; FR-6 holds iff this condition holds                                       |
| VC-7.1    | FR-7        | `libtest` | `control_rs_ets::comms::tests::test_golden_wire_vectors_telemetry`, `control_rs_ets::comms::tests::test_golden_wire_vector_list_suites`                                                                                    | Serialized byte representations of `Telemetry` and `Command::ListSuites` match checked-in golden vectors; FR-7 holds iff all conditions hold                                                                 |
| VC-7.2    | FR-7        | `libtest` | `control_rs_ets::comms::tests::test_golden_wire_vector_run_executable`                                                                                                                                                     | `Command::RunExecutable` wire representation matches its golden byte vector                                                                                                                                  |
| VC-7.3    | FR-7        | `libtest` | `control_rs_ets::comms::tests::test_golden_wire_vector_try_reset`                                                                                                                                                          | `Command::TryReset` wire representation matches its golden byte vector                                                                                                                                       |
| VC-8.1    | NFR-1       | `libtest` | `control_rs_ets::comms::tests::test_frame_telemetry_byte_layout`                                                                                                                                                           | Single-pass framing and CRC-16 calculation execute in bounded linear time over the payload slice; NFR-1 holds iff this condition holds                                                                       |
| VC-9.1    | NFR-2       | `gate`    | `clippy`                                                                                                                                                                                                                   | Serialization and frame decoding allocate zero heap memory and operate within bounded stack space; NFR-2 holds iff this condition holds                                                                      |
| VC-10.1   | NFR-3       | `libtest` | `control_rs_ets::comms::tests::test_frame_reader_resync_after_orphan_start_byte`, `control_rs_ets::comms::tests::test_frame_reader_invalid_start_bytes`                                                                    | `FrameReader` resynchronizes on valid sync bytes after encountering arbitrary garbage or orphan start bytes; NFR-3 holds iff this condition holds                                                            |
| VC-11.1   | C-1         | `gate`    | `clippy`                                                                                                                                                                                                                   | Code compiles under `#![no_std]` without external allocator; C-1 holds iff this condition holds                                                                                                              |
| VC-12.1   | C-2         | `libtest` | `control_rs_ets::comms::tests::a_maximum_size_payload_frames_and_decodes`, `control_rs_ets::comms::tests::framing_needs_room_for_the_whole_frame`                                                                          | Enforces `MAX_PAYLOAD_SIZE = 512` and `MAX_FRAME_SIZE = 518` bounds; C-2 holds iff both conditions hold                                                                                                      |
| VC-12.2   | C-2         | `libtest` | `control_rs_ets::comms::tests::an_oversized_payload_is_refused`, `control_rs_ets::comms::tests::test_frame_telemetry_rejects_short_buffers`                                                                                | Payloads exceeding `MAX_PAYLOAD_SIZE` or buffers shorter than the frame length are refused before framing                                                                                                    |
| VC-13.1   | C-3         | `gate`    | `virtual-ets`                                                                                                                                                                                                              | Target firmware streams framed `HostComms` telemetry over serial links across QEMU targets; C-3 holds iff this condition holds                                                                               |

Target: 90% line coverage of the `comms` module, measured with
`cargo coverage`.

#### 6.2 Acceptance

| Claim                     | Oracle                                             | Measure                             | Bound         |
|:--------------------------|:---------------------------------------------------|:------------------------------------|:--------------|
| Round-trip fidelity       | Serializer output re-read by deserializer          | Field equality across every variant | Exact         |
| Golden vector stability   | Checked-in bytes per variant                       | Byte equality                       | Exact         |
| Corrupted frame rejection | Frame with flipped payload byte                    | Frames delivered upward             | 0             |
| Version mismatch refused  | Discovery response with foreign `PROTOCOL_VERSION` | Session outcome                     | Refused       |
| Serialization stack cost  | Stack measurement across encode path               | Peak bytes                          | Within budget |
| Allocation freedom        | Source inspection                                  | Allocator symbols on transport path | 0             |

#### 6.3 Limits

- Compatibility across protocol revisions. Cross-revision compatibility is not
  supported; differing `PROTOCOL_VERSION` values result in session termination.
- Hardware watchdog integration. Target reset operates cooperatively via
  `Command::TryReset`.

### 7. Performance & Resource Considerations

| Limit                  | Formula or value                                                          | Class    |
|:-----------------------|:--------------------------------------------------------------------------|:---------|
| Payload ceiling $P$    | $\le 512$ B                                                               | Chosen   |
| Framing overhead $H$   | 6 B ($2\text{ B sync} + 2\text{ B len} + 2\text{ B CRC}$)                 | Fixed    |
| Frame capacity $F$     | $P + H \le 518$ B                                                         | Derived  |
| Record capacity        | 65,536 (`u16` id)                                                         | Fixed    |
| Discovery partition    | Name $\le 64$ B; Description $\le 384$ B; IDs 16 B; Headroom 48 B         | Derived  |
| Fault record partition | Location $\le 128$ B; Message $\le 256$ B; Metadata 16 B; Headroom 112 B  | Derived  |
| CRC-16 error detection | $HD \ge 4$ for payload $\le 512$ B (4,096 bits); all bursts $\le 16$ bits | Derived  |
| Frame loss per event   | $\le 1$ frame (via sync rescan mechanism)                                 | Derived  |
| UART 115,200 rate      | $R = 11,520$ B/s ($45.0\text{ ms}$ per 518-B frame)                       | Protocol |
| USB FS bulk rate       | $R = 1,216,000$ B/s ($0.43\text{ ms}$ per 518-B frame)                    | Hardware |
| USB HS bulk rate       | $R = 53,248,000$ B/s ($9.7\ \mu\text{s}$ per 518-B frame)                 | Hardware |

- **Single-frame discovery and fault
  records**: $64 + 384 + 16 = 464\text{ B} \le 512\text{ B}$; $128 + 256 + 16 = 400\text{ B} \le 512\text{ B}$.
- **Framing loss isolation**: Emitting `0xAA` on CRC failure and rescanning from
  `sync + 1` ensures at most the single corrupted frame is lost while keeping
  interleaved log text exact.
- **Error detection**: Polynomial `0x1021` guarantees $HD \ge 4$ up to 4,096
  bits [5] and catches all burst errors $\le 16$ bits [6].

*All telemetry framing operates strictly on pre-allocated static buffers with
zero dynamic heap allocation.*

---

### 8. Risks & Open Questions

* **Line Noise**: Asynchronous serial links may experience noise bursts. The
  combination
  of sync headers and CRC-16 ensures corrupted packets are dropped rather than
  executed.
* **Interleaved Log Stream Separation**: A `HostComms` implementation may carry
  firmware log text and telemetry packets across a single shared stream. When
  raw
  log text contains `0xAA 0x55`, CRC-16 failure causes `0xAA` to be forwarded as
  log text while the reader rescans from `0x55`, guaranteeing that no log
  characters are dropped and telemetry decoding recovers immediately.

---

### 9. Development Plan

| Phase                             | Delivers                                                                                  | Requirements                                         | Effort | Status   |
|:----------------------------------|:------------------------------------------------------------------------------------------|:-----------------------------------------------------|:-------|:---------|
| 1. Core Serialization & Framing   | Postcard schemas, sync-header framing, and CRC-16 verification in `control-rs-ets::comms` | FR-1, FR-2, FR-6, NFR-1, NFR-2, NFR-3, C-1, C-2, C-3 | 2 days | Complete |
| 2. Wire Contract & Golden Vectors | `PROTOCOL_VERSION`, `TargetInfo`, `TargetPanic`, and golden byte vectors                  | FR-3, FR-4, FR-5, FR-7                               | 2 days | Complete |

---

### 10. Revision History

| Revision | Date              | Author                                                                       | Description                                                                                                                                                        |
|:---------|:------------------|:-----------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1.0      | August 29, 2026   | @MitchellDScott                                                              | `HostComms` transport trait, telemetry framing and the `serial2` host transport.                                                                                   |
| 1.1      | November 8, 2026  | @MitchellDScott                                                              | Requirement traceability matrix, PROTOCOL_VERSION and TargetInfo wire contract, and golden wire vectors. Affects C-2, FR-2, FR-3, FR-6, FR-9, NFR-1, NFR-2, NFR-3. |
| 1.2      | November 27, 2026 | @MitchellDScott, Antigravity, Gemini 4 Argon (Medium), Gemini 4 Argon (High) | Link discovery schemas to test-suite, add ConstantInfo, pair HostComms with FramedComms<C>, and partition target and host primitives. Affects FR-7, NFR-1.         |
| 1.3      | November 27, 2026 | @MitchellDScott, Gemini 4 Argon (High)                                       | Renumber requirements and verification conditions contiguously. Affects FR-3, FR-4, FR-5, FR-6, FR-7, FR-9.                                                        |

---

## References

[1] J. Munns, "Wire format," *The postcard wire specification*, 2026. [Online].
Available: https://postcard.jamesmunns.com/wire-format. Accessed: Sep. 9, 2026.

[2] Serde contributors, "Enum representations," *Serde documentation*, 2026.
[Online]. Available: https://serde.rs/enum-representations.html. Accessed:
Sep. 9, 2026.

[3] crc-rs contributors, "*crc*: Rust implementation of CRC with support of
various standards," 2026. [Online]. Available: https://docs.rs/crc. Accessed:
Sep. 9, 2026.

[4] L. L. Peterson and B. S. Davie, *Computer Networks: A Systems Approach*, 6th
ed., 2024. [Online].
Available: https://book.systemsapproach.org/. Accessed: Jun. 27, 2026.

[5] P. Koopman, "CRC Polynomial Zoo: 16-bit CRCs," Carnegie Mellon University,

2026.

[Online]. Available: https://users.ece.cmu.edu/~koopman/crc/crc16.html.
Accessed:
Nov. 18, 2026.

[6] W. W. Peterson and D. T. Brown, "Cyclic codes for error detection," *Proc.
IRE*,
vol. 49, no. 1, pp. 228-235, Jan. 1961, doi: 10.1109/JRPROC.1961.287814.

[7] G. Cook, "Catalogue of parametrised CRC algorithms: Legend," SourceForge,

2026.

[Online]. Available: https://reveng.sourceforge.io/crc-catalogue/legend.htm.
Accessed: Nov. 18, 2026.
