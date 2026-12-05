//! Target-to-Host communication protocol, framing, and transport traits.
//!
//! # Description
//!
//! This module defines the raw byte-stream `HostComms` trait, the `FramedComms`
//! framing adapter, `FrameReader` and `FrameEncoder`, and the shared
//! `Command` and `Telemetry` wire schemas protected by `CRC_16_IBM_SDLC`.
//!
//! # Core Concepts
//!
//! - **`HostComms` Trait**: Hardware-agnostic non-blocking byte-stream trait
//!   (`read`, `write`, `flush`) implemented by target peripheral drivers.
//! - **`FramedComms<C>`**: Target-side framing adapter that wraps `C: HostComms`
//!   to decode `Command` packets and encode `Telemetry` packets without dynamic
//!   allocation.
//! - **`FrameReader` & `FrameEncoder`**: Stateful byte-stream packet recovery
//!   with `sync + 1` rescanning and zero-allocation packet framing.
//!
//! # Usage
//!
//! ```
//! use control_rs_ets::comms::{FrameReader, Telemetry, frame_telemetry};
//!
//! let mut reader = FrameReader::new();
//! assert!(reader.is_idle());
//!
//! let mut buf = [0u8; 128];
//! let size = frame_telemetry(&Telemetry::DiscoveryComplete, &mut buf)?;
//!
//! let mut decoded = false;
//! for &b in &buf[..size] {
//!     if reader.handle_byte(b).is_some() {
//!         decoded = true;
//!         break;
//!     }
//! }
//! assert!(decoded);
//! # Ok::<(), postcard::Error>(())
//! ```
//!
//! # Features
//!
//! - **Checksum Verification & Resynchronization**: Verifies payloads with
//!   `CRC_16_IBM_SDLC` and rescans buffered bytes from `sync + 1` on corruption.
//!
//! # Limitations
//!
//! - **Max Payload Size**: Individual serialized payloads are bounded to
//!   `MAX_PAYLOAD_SIZE` (512 bytes).

use crate::settings::SettingValue;
use crate::{ConstantInfo, SettingInfo, SuiteInfo, TestInfo};

/// Sync (2) + length (2) + CRC-16 (2).
pub const FRAME_OVERHEAD: usize = 6;
/// Maximum encoded frame size (`MAX_PAYLOAD_SIZE` + `FRAME_OVERHEAD`).
pub const MAX_FRAME_SIZE: usize = 518;
/// Maximum postcard payload bytes in one frame.
pub const MAX_PAYLOAD_SIZE: usize = 512;
/// Wire-contract revision carried in [`Telemetry::TargetInfo`].
pub const PROTOCOL_VERSION: u8 = 2;
const START_BYTE_1: u8 = 0xAA;
const START_BYTE_2: u8 = 0x55;

/// The payload returned by `handle_byte` when a full frame is decoded.
pub type DecodedFrame<'a> = &'a [u8];

/// Result of polling a command from the host.
pub type PollResult<E> = Result<Option<Command>, E>;

/// Result of sending telemetry or flushing.
pub type SendResult<E> = Result<(), E>;

/// Commands sent from the host client to the target MCU.
///
/// # Safety
/// This enum does not use `unsafe` code.
///
/// # Panics
/// Using or serializing this enum does not panic.
///
/// # Example
/// ```
/// use control_rs_ets::comms::Command;
/// let cmd = Command::ListSuites;
/// assert_eq!(cmd, Command::ListSuites);
/// ```
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Command {
    /// Request the target to stream the list of all suites, tests, constants, and settings.
    ListSuites,
    /// Request execution of a specific test case.
    RunExecutable {
        /// The ID of the test suite to execute.
        suite_id: u16,
        /// The ID of the test within the suite.
        test_id: u16,
    },
    /// Update a runtime-tunable setting's value.
    SetSetting {
        /// The ID of the setting to update.
        setting_id: u16,
        /// The ID of the suite containing the setting.
        suite_id: u16,
        /// The new value of the setting.
        value: SettingValue,
    },
    /// Request the target to perform a cooperative reset.
    TryReset,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReaderState {
    ReadingPayload { len: usize, read: usize },
    WaitChecksum1 { len: usize },
    WaitChecksum2 { len: usize, crc1: u8 },
    WaitLen1,
    WaitLen2,
    WaitStart1,
    WaitStart2,
}

/// A log message produced by the target server.
///
/// # Safety
/// This struct does not use `unsafe` code.
///
/// # Panics
/// Instantiating or serializing this struct does not panic.
///
/// # Example
/// ```
/// use control_rs_ets::comms::LogMessage;
/// let log = LogMessage { payload: "ok", suite_id: 0, test_id: 0, timestamp_ns: 100 };
/// assert_eq!(log.timestamp_ns, 100);
/// ```
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LogMessage<'a> {
    /// The log text payload.
    pub payload: &'a str,
    /// The ID of the test suite.
    pub suite_id: u16,
    /// The ID of the test executable.
    pub test_id: u16,
    /// Nanoseconds elapsed since boot / epoch.
    pub timestamp_ns: u64,
}

/// Performance metrics reported for a completed test case.
///
/// # Safety
/// This struct does not use `unsafe` code.
///
/// # Panics
/// Instantiating or serializing this struct does not panic.
///
/// # Example
/// ```
/// use control_rs_ets::comms::MetricReport;
/// let m = MetricReport { cycles: 50, stack_peak: 16, suite_id: 0, test_id: 1, time_ns: 500 };
/// assert_eq!(m.cycles, 50);
/// ```
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MetricReport {
    /// CPU cycles consumed during the test run.
    pub cycles: u64,
    /// Peak stack memory usage in bytes during the test run.
    pub stack_peak: u32,
    /// The ID of the suite containing the test.
    pub suite_id: u16,
    /// The ID of the test.
    pub test_id: u16,
    /// Elapsed time of the test run in nanoseconds.
    pub time_ns: u64,
}

/// Forensic report for an unhandled target panic or hardware exception.
///
/// # Safety
/// This struct does not use `unsafe` code.
///
/// # Panics
/// Instantiating or serializing this struct does not panic.
///
/// # Example
/// ```
/// use control_rs_ets::comms::PanicReport;
/// let p = PanicReport { file: "src/main.rs", line: 10, message: "boom" };
/// assert_eq!(p.line, 10);
/// ```
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PanicReport<'a> {
    /// Source filename where the panic or exception occurred.
    pub file: &'a str,
    /// Source line number where the panic occurred (`0` for hardware exceptions).
    pub line: u32,
    /// Formatted diagnostic message.
    pub message: &'a str,
}

/// Execution lifecycle state of a test case.
///
/// # Safety
/// This enum does not use `unsafe` code.
///
/// # Panics
/// Using or serializing this enum does not panic.
///
/// # Example
/// ```
/// use control_rs_ets::comms::TestState;
/// assert_ne!(TestState::Passed, TestState::Failed);
/// ```
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize,
)]
pub enum TestState {
    /// Test execution failed (panic or hardware exception).
    Failed,
    /// Test completed normally.
    Passed,
    /// Test is registered but has not yet executed.
    Pending,
    /// Test is currently executing.
    Running,
}

/// Notification of a test case lifecycle state transition.
///
/// # Safety
/// This struct does not use `unsafe` code.
///
/// # Panics
/// Instantiating or serializing this struct does not panic.
///
/// # Example
/// ```
/// use control_rs_ets::comms::{TestState, TestStateChange};
/// let s = TestStateChange { state: TestState::Running, suite_id: 0, test_id: 1 };
/// assert_eq!(s.state, TestState::Running);
/// ```
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize,
)]
pub struct TestStateChange {
    /// The new state of the test.
    pub state: TestState,
    /// The ID of the suite containing the test.
    pub suite_id: u16,
    /// The ID of the test.
    pub test_id: u16,
}

/// Telemetry and diagnostic records sent from the target MCU to the host.
///
/// Variants are append-only to preserve `postcard` discriminant stability.
///
/// # Safety
/// This enum does not use `unsafe` code.
///
/// # Panics
/// Using or serializing this enum does not panic.
///
/// # Example
/// ```
/// use control_rs_ets::comms::Telemetry;
/// let t = Telemetry::DiscoveryComplete;
/// assert_eq!(t, Telemetry::DiscoveryComplete);
/// ```
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Telemetry<'a> {
    /// Notification that the target has finished streaming discovery records.
    DiscoveryComplete,
    /// A diagnostic log message.
    #[serde(borrow)]
    Log(LogMessage<'a>),
    /// Performance metrics for a completed test run.
    MetricReport(MetricReport),
    /// Metadata about a runtime-tunable setting within a suite.
    #[serde(borrow)]
    SettingInfo(SettingInfo<'a>),
    /// Metadata about a discovered test suite.
    #[serde(borrow)]
    SuiteInfo(SuiteInfo<'a>),
    /// Notification of a target crash, panic, or hardware exception.
    #[serde(borrow)]
    TargetPanic(PanicReport<'a>),
    /// Metadata about a test executable within a suite.
    #[serde(borrow)]
    TestInfo(TestInfo<'a>),
    /// Notification of a test lifecycle state transition.
    TestStateChange(TestStateChange),
    /// Wire-contract revision and target hardware identity metadata.
    TargetInfo {
        /// The target's [`PROTOCOL_VERSION`].
        protocol_version: u8,
        /// Target board identifier (`0` when unknown).
        board_id: u16,
        /// Core clock frequency in hertz (`0` when unknown).
        core_clock_hz: u32,
        /// FPU capability bits: bit 0 single precision, bit 1 double precision.
        fpu_flags: u8,
    },
    /// Metadata about a compile-time constant within a suite.
    #[serde(borrow)]
    ConstantInfo(ConstantInfo<'a>),
}

/// Hardware-agnostic non-blocking byte-stream trait for target peripheral drivers.
///
/// Target board code implements `HostComms` to move raw bytes to and from
/// physical peripherals (UART, USB CDC, TCP, or semihosting) without interacting
/// with packet framing or `postcard` serialization.
///
/// # Safety
/// Implementations must ensure safe peripheral access during byte I/O.
///
/// # Panics
/// Trait operations do not panic.
///
/// # Example
/// ```
/// use control_rs_ets::comms::{HostComms, SendResult};
///
/// struct DummyComms;
/// impl HostComms for DummyComms {
///     type Error = ();
///     fn flush(&mut self) -> SendResult<Self::Error> { Ok(()) }
///     fn read(&mut self, buf: &mut [u8]) -> Result<usize, Self::Error> { let _ = buf; Ok(0) }
///     fn write(&mut self, bytes: &[u8]) -> SendResult<Self::Error> { let _ = bytes; Ok(()) }
/// }
///
/// let mut c = DummyComms;
/// assert!(c.flush().is_ok());
/// ```
#[allow(clippy::type_complexity)]
pub trait HostComms {
    /// The error type associated with physical transport failures.
    type Error;

    /// Closes the communication interface cleanly (for example, signaling emulator exit).
    fn close(&mut self) {}

    /// Closes the communication interface with a failure status.
    fn close_on_failure(&mut self) {}

    /// Flushes any pending buffered data out to the physical interface.
    ///
    /// # Errors
    /// Returns `Self::Error` if flushing the transport fails.
    fn flush(&mut self) -> SendResult<Self::Error>;

    /// Reads available incoming bytes into `buf` without blocking.
    ///
    /// Returns `Ok(0)` when no incoming bytes are ready.
    ///
    /// # Errors
    /// Returns `Self::Error` if reading from the transport fails.
    fn read(&mut self, buf: &mut [u8]) -> Result<usize, Self::Error>;

    /// Writes raw bytes to the physical transport.
    ///
    /// # Errors
    /// Returns `Self::Error` if writing to the transport fails.
    fn write(&mut self, bytes: &[u8]) -> SendResult<Self::Error>;
}

/// Target-side framing adapter that wraps a raw [`HostComms`] byte-stream driver.
///
/// Buffers incoming bytes from `C::read`, decodes verified [`Command`] frames
/// via [`FrameReader`], and frames outgoing [`Telemetry`] packets via
/// [`FrameEncoder`].
///
/// # Safety
/// This struct does not use `unsafe` code.
///
/// # Panics
/// Operations on `FramedComms` do not panic.
///
/// # Example
/// ```
/// use control_rs_ets::comms::{FramedComms, HostComms, SendResult};
///
/// struct Dummy;
/// impl HostComms for Dummy {
///     type Error = ();
///     fn flush(&mut self) -> SendResult<()> { Ok(()) }
///     fn read(&mut self, buf: &mut [u8]) -> Result<usize, ()> { let _ = buf; Ok(0) }
///     fn write(&mut self, bytes: &[u8]) -> SendResult<()> { let _ = bytes; Ok(()) }
/// }
///
/// let mut fc = FramedComms::new(Dummy);
/// assert!(fc.poll_command().unwrap().is_none());
/// ```
pub struct FramedComms<C> {
    comms: C,
    reader: FrameReader,
    rx_buf: [u8; 64],
    rx_len: usize,
    rx_pos: usize,
}

/// State machine to de-frame a byte stream into CRC-16 verified packets while
/// rescanning from `sync + 1` on header or checksum corruption.
///
/// # Safety
/// This struct does not use `unsafe` code.
///
/// # Panics
/// Byte handling operations do not panic.
///
/// # Example
/// ```
/// use control_rs_ets::comms::FrameReader;
/// let reader = FrameReader::new();
/// assert!(reader.is_idle());
/// ```
pub struct FrameReader {
    payload_buffer: [u8; MAX_PAYLOAD_SIZE],
    raw_window: [u8; MAX_FRAME_SIZE],
    raw_len: usize,
    rescan_buf: [u8; MAX_FRAME_SIZE],
    rescan_len: usize,
    rescan_pos: usize,
    state: ReaderState,
    temp_len: u16,
}

/// Zero-allocation helper to serialize and frame payloads, commands, and
/// telemetry messages into packet wire format.
///
/// # Safety
/// This struct does not use `unsafe` code.
///
/// # Panics
/// Framing operations do not panic.
pub struct FrameEncoder;

impl<C: HostComms> FramedComms<C> {
    /// Wraps a raw [`HostComms`] driver in a `FramedComms` adapter.
    ///
    /// # Arguments
    /// * `comms` - Concrete byte-stream transport driver.
    ///
    /// # Returns
    /// * `Self` - Initialized `FramedComms`.
    #[must_use]
    pub const fn new(comms: C) -> Self {
        Self {
            comms,
            reader: FrameReader::new(),
            rx_buf: [0u8; 64],
            rx_len: 0,
            rx_pos: 0,
        }
    }

    /// Returns a shared reference to the underlying [`HostComms`] driver.
    #[must_use]
    pub const fn inner(&self) -> &C {
        &self.comms
    }

    /// Returns a mutable reference to the underlying [`HostComms`] driver.
    pub const fn inner_mut(&mut self) -> &mut C {
        &mut self.comms
    }

    /// Closes the underlying transport cleanly.
    pub fn close(&mut self) {
        self.comms.close();
    }

    /// Closes the underlying transport with a failure status.
    pub fn close_on_failure(&mut self) {
        self.comms.close_on_failure();
    }

    /// Flushes the underlying transport.
    ///
    /// # Errors
    /// Propagates any transport error from `C::flush`.
    pub fn flush<E>(&mut self) -> SendResult<E>
    where
        C: HostComms<Error = E>,
    {
        self.comms.flush()
    }

    /// Polls for the next decoded [`Command`] without blocking.
    ///
    /// Drains any unconsumed bytes in `rx_buf` before invoking `C::read` so
    /// back-to-back commands arriving in a single read burst are decoded in
    /// order.
    ///
    /// # Errors
    /// Propagates any transport error from `C::read`.
    pub fn poll_command<E>(&mut self) -> PollResult<E>
    where
        C: HostComms<Error = E>,
    {
        loop {
            while self.rx_pos < self.rx_len {
                let b = self.rx_buf.get(self.rx_pos).copied().unwrap_or(0);
                self.rx_pos = self.rx_pos.saturating_add(1);
                if let Some(payload) = self.reader.handle_byte(b)
                    && let Ok(cmd) = postcard::from_bytes::<Command>(payload)
                {
                    return Ok(Some(cmd));
                }
            }

            let count = self.comms.read(&mut self.rx_buf)?;
            if count == 0 {
                return Ok(None);
            }
            self.rx_pos = 0;
            self.rx_len = count.min(self.rx_buf.len());
        }
    }

    /// Serializes and frames a [`Telemetry`] record and writes it to the
    /// underlying transport.
    ///
    /// # Errors
    /// Propagates any transport error from `C::write`.
    pub fn send_telemetry<E>(
        &mut self,
        telemetry: &Telemetry<'_>,
    ) -> SendResult<E>
    where
        C: HostComms<Error = E>,
    {
        let mut buf = [0u8; MAX_FRAME_SIZE];
        if let Ok(len) = FrameEncoder::frame_telemetry(telemetry, &mut buf)
            && let Some(slice) = buf.get(..len)
        {
            self.comms.write(slice)?;
        }
        Ok(())
    }
}

impl Default for FrameReader {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameReader {
    /// Creates a new `FrameReader`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            payload_buffer: [0u8; MAX_PAYLOAD_SIZE],
            raw_window: [0u8; MAX_FRAME_SIZE],
            raw_len: 0,
            rescan_buf: [0u8; MAX_FRAME_SIZE],
            rescan_len: 0,
            rescan_pos: 0,
            state: ReaderState::WaitStart1,
            temp_len: 0,
        }
    }

    /// Returns `true` if the reader is idle waiting for the first sync byte (`0xAA`).
    #[must_use]
    pub const fn is_idle(&self) -> bool {
        matches!(self.state, ReaderState::WaitStart1)
            && self.rescan_pos >= self.rescan_len
    }

    fn record_raw(&mut self, byte: u8) {
        if let Some(slot) = self.raw_window.get_mut(self.raw_len) {
            *slot = byte;
            self.raw_len = self.raw_len.saturating_add(1);
        }
    }

    fn start_rescan(&mut self) {
        // Copy raw_window[1..raw_len] (everything after the leading 0xAA) into rescan_buf
        let tail_len = self.raw_len.saturating_sub(1);
        if let (Some(src), Some(dst)) = (
            self.raw_window.get(1..self.raw_len),
            self.rescan_buf.get_mut(..tail_len),
        ) {
            dst.copy_from_slice(src);
            self.rescan_len = tail_len;
            self.rescan_pos = 0;
        }
        self.raw_len = 0;
        self.state = ReaderState::WaitStart1;
    }

    fn step_byte(&mut self, byte: u8) -> Option<usize> {
        match self.state {
            ReaderState::WaitStart1 => {
                if byte == START_BYTE_1 {
                    self.raw_len = 0;
                    self.record_raw(byte);
                    self.state = ReaderState::WaitStart2;
                }
            }
            ReaderState::WaitStart2 => {
                if byte == START_BYTE_2 {
                    self.record_raw(byte);
                    self.state = ReaderState::WaitLen1;
                } else if byte == START_BYTE_1 {
                    self.raw_len = 0;
                    self.record_raw(byte);
                } else {
                    self.raw_len = 0;
                    self.state = ReaderState::WaitStart1;
                }
            }
            ReaderState::WaitLen1 => {
                self.record_raw(byte);
                self.temp_len = u16::from(byte) << 8;
                self.state = ReaderState::WaitLen2;
            }
            ReaderState::WaitLen2 => {
                self.record_raw(byte);
                self.temp_len |= u16::from(byte);
                let len = self.temp_len as usize;
                if len == 0 || len > MAX_PAYLOAD_SIZE {
                    self.start_rescan();
                } else {
                    self.state = ReaderState::ReadingPayload { len, read: 0 };
                }
            }
            ReaderState::ReadingPayload { len, mut read } => {
                self.record_raw(byte);
                if let Some(slot) = self.payload_buffer.get_mut(read) {
                    *slot = byte;
                }
                read = read.saturating_add(1);
                if read == len {
                    self.state = ReaderState::WaitChecksum1 { len };
                } else {
                    self.state = ReaderState::ReadingPayload { len, read };
                }
            }
            ReaderState::WaitChecksum1 { len } => {
                self.record_raw(byte);
                self.state = ReaderState::WaitChecksum2 { len, crc1: byte };
            }
            ReaderState::WaitChecksum2 { len, crc1 } => {
                self.record_raw(byte);
                return self.verify_checksum(len, crc1, byte);
            }
        }
        None
    }

    fn verify_checksum(
        &mut self,
        len: usize,
        crc1: u8,
        crc2: u8,
    ) -> Option<usize> {
        let crc_value = (u16::from(crc1) << 8).wrapping_add(u16::from(crc2));
        let crc = crc::Crc::<u16>::new(&crc::CRC_16_IBM_SDLC);
        let calculated =
            crc.checksum(self.payload_buffer.get(..len).unwrap_or(&[]));
        if calculated == crc_value {
            self.raw_len = 0;
            self.state = ReaderState::WaitStart1;
            Some(len)
        } else {
            self.start_rescan();
            None
        }
    }

    /// Processes a single incoming byte, rescanning buffered bytes from
    /// `sync + 1` on invalid length or CRC mismatch.
    ///
    /// # Arguments
    /// * `byte` - Incoming stream byte.
    ///
    /// # Returns
    /// * `Option<DecodedFrame<'_>>` - Verified payload slice when a frame completes.
    pub fn handle_byte(&mut self, byte: u8) -> Option<DecodedFrame<'_>> {
        if let Some(len) = self.step_byte(byte) {
            return self.payload_buffer.get(..len);
        }
        while let Some(&b) = self
            .rescan_buf
            .get(..self.rescan_len)
            .and_then(|s| s.get(self.rescan_pos))
        {
            self.rescan_pos = self.rescan_pos.saturating_add(1);
            if self.rescan_pos == self.rescan_len {
                self.rescan_len = 0;
                self.rescan_pos = 0;
            }
            if let Some(len) = self.step_byte(b) {
                return self.payload_buffer.get(..len);
            }
        }
        None
    }

    /// Demultiplexes a slice of stream bytes into raw unframed firmware log
    /// bytes and CRC-verified telemetry payload slices.
    ///
    /// When a candidate `0xAA 0x55` sync header fails length (`1..=512`) or
    /// CRC-16 validation, the leading `0xAA` byte is emitted to `on_log` and
    /// the remaining bytes are re-scanned from `sync + 1` (`0x55`), preserving
    /// every log character while recovering frame alignment.
    ///
    /// # Generic Arguments
    /// * `L` - Callback receiving each raw log byte.
    /// * `F` - Callback receiving each verified frame payload slice.
    ///
    /// # Arguments
    /// * `bytes` - Incoming stream chunk.
    /// * `on_log` - Log byte sink.
    /// * `on_frame` - Verified payload sink.
    pub fn demux_stream<L, F>(
        &mut self,
        bytes: &[u8],
        mut on_log: L,
        mut on_frame: F,
    ) where
        L: FnMut(u8),
        F: FnMut(&[u8]),
    {
        for &b in bytes {
            self.demux_one(b, &mut on_log, &mut on_frame);
            while let Some(&rb) = self
                .rescan_buf
                .get(..self.rescan_len)
                .and_then(|s| s.get(self.rescan_pos))
            {
                self.rescan_pos = self.rescan_pos.saturating_add(1);
                if self.rescan_pos == self.rescan_len {
                    self.rescan_len = 0;
                    self.rescan_pos = 0;
                }
                self.demux_one(rb, &mut on_log, &mut on_frame);
            }
        }
    }

    fn demux_one<L, F>(&mut self, byte: u8, on_log: &mut L, on_frame: &mut F)
    where
        L: FnMut(u8),
        F: FnMut(&[u8]),
    {
        match self.state {
            ReaderState::WaitStart1 => {
                if byte == START_BYTE_1 {
                    self.raw_len = 0;
                    self.record_raw(byte);
                    self.state = ReaderState::WaitStart2;
                } else {
                    on_log(byte);
                }
            }
            ReaderState::WaitStart2 => {
                if byte == START_BYTE_2 {
                    self.record_raw(byte);
                    self.state = ReaderState::WaitLen1;
                } else if byte == START_BYTE_1 {
                    on_log(START_BYTE_1);
                    self.raw_len = 0;
                    self.record_raw(byte);
                } else {
                    on_log(START_BYTE_1);
                    on_log(byte);
                    self.raw_len = 0;
                    self.state = ReaderState::WaitStart1;
                }
            }
            _ => {
                if let Some(len) = self.step_byte(byte) {
                    if let Some(payload) = self.payload_buffer.get(..len) {
                        on_frame(payload);
                    }
                } else if matches!(self.state, ReaderState::WaitStart1) {
                    // Candidate frame was abandoned; emit the leading 0xAA to the log stream.
                    on_log(START_BYTE_1);
                }
            }
        }
    }
}

impl FrameEncoder {
    /// Writes sync, length, and CRC for a payload already sitting at `dest[4..]`.
    fn finish_frame(
        dest: &mut [u8],
        payload_len: usize,
    ) -> Result<usize, postcard::Error> {
        if payload_len > MAX_PAYLOAD_SIZE {
            return Err(postcard::Error::SerializeBufferFull);
        }
        let total_len = payload_len
            .checked_add(FRAME_OVERHEAD)
            .ok_or(postcard::Error::SerializeBufferFull)?;
        if dest.len() < total_len {
            return Err(postcard::Error::SerializeBufferFull);
        }

        if let Some(slot) = dest.get_mut(0) {
            *slot = START_BYTE_1;
        }
        if let Some(slot) = dest.get_mut(1) {
            *slot = START_BYTE_2;
        }

        let len_u16 = u16::try_from(payload_len)
            .map_err(|_| postcard::Error::SerializeBufferFull)?;
        if let Some(slot) = dest.get_mut(2) {
            *slot = (len_u16 >> 8) as u8;
        }
        if let Some(slot) = dest.get_mut(3) {
            *slot = (len_u16 & 0xFF) as u8;
        }

        let crc_value = {
            let payload = dest
                .get(4..payload_len.saturating_add(4))
                .ok_or(postcard::Error::SerializeBufferFull)?;
            crc::Crc::<u16>::new(&crc::CRC_16_IBM_SDLC).checksum(payload)
        };
        if let Some(slot) = dest.get_mut(payload_len.saturating_add(4)) {
            *slot = (crc_value >> 8) as u8;
        }
        if let Some(slot) =
            dest.get_mut(payload_len.saturating_add(4).saturating_add(1))
        {
            *slot = (crc_value & 0xFF) as u8;
        }
        Ok(total_len)
    }

    /// Serializes `value` into `dest[4..]` then writes the frame header and CRC.
    fn serialize_then_frame<T: serde::Serialize>(
        value: &T,
        dest: &mut [u8],
    ) -> Result<usize, postcard::Error> {
        let max_payload = dest
            .len()
            .saturating_sub(FRAME_OVERHEAD)
            .min(MAX_PAYLOAD_SIZE);
        let payload_len = {
            let end = 4usize
                .checked_add(max_payload)
                .ok_or(postcard::Error::SerializeBufferFull)?;
            let slice = dest
                .get_mut(4..end)
                .ok_or(postcard::Error::SerializeBufferFull)?;
            postcard::to_slice(value, slice)?.len()
        };
        Self::finish_frame(dest, payload_len)
    }

    /// Frames a raw payload byte slice into the destination buffer.
    ///
    /// # Errors
    /// Returns `postcard::Error::SerializeBufferFull` if `dest` is too small or
    /// `payload` exceeds `MAX_PAYLOAD_SIZE`.
    pub fn frame_payload(
        payload: &[u8],
        dest: &mut [u8],
    ) -> Result<usize, postcard::Error> {
        let payload_len = payload.len();
        if payload_len > MAX_PAYLOAD_SIZE {
            return Err(postcard::Error::SerializeBufferFull);
        }
        let total_len = payload_len
            .checked_add(FRAME_OVERHEAD)
            .ok_or(postcard::Error::SerializeBufferFull)?;
        if dest.len() < total_len {
            return Err(postcard::Error::SerializeBufferFull);
        }
        let end = 4usize
            .checked_add(payload_len)
            .ok_or(postcard::Error::SerializeBufferFull)?;
        if let Some(slice) = dest.get_mut(4..end) {
            slice.copy_from_slice(payload);
        }
        Self::finish_frame(dest, payload_len)
    }

    /// Serializes and frames a [`Command`] message into the destination buffer.
    ///
    /// # Errors
    /// Returns `postcard::Error` if serialization fails or `dest` is too small.
    pub fn frame_command(
        cmd: &Command,
        dest: &mut [u8],
    ) -> Result<usize, postcard::Error> {
        Self::serialize_then_frame(cmd, dest)
    }

    /// Serializes and frames a [`Telemetry`] message into the destination buffer.
    ///
    /// # Errors
    /// Returns `postcard::Error` if serialization fails or `dest` is too small.
    pub fn frame_telemetry(
        telemetry: &Telemetry<'_>,
        dest: &mut [u8],
    ) -> Result<usize, postcard::Error> {
        Self::serialize_then_frame(telemetry, dest)
    }
}

/// Serializes and frames a [`Telemetry`] message into a destination buffer.
///
/// Forwards to [`FrameEncoder::frame_telemetry`].
///
/// # Errors
/// Returns `postcard::Error` if serialization fails or destination buffer is too small.
#[inline]
pub fn frame_telemetry(
    telemetry: &Telemetry<'_>,
    dest: &mut [u8],
) -> Result<usize, postcard::Error> {
    FrameEncoder::frame_telemetry(telemetry, dest)
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use super::*;
    use crate::Profile;
    use crate::test_support::MockComms;

    const GOLDEN_TELEMETRY_VARIANTS: [Telemetry<'static>; 10] = [
        Telemetry::DiscoveryComplete,
        Telemetry::Log(LogMessage {
            payload: "test log",
            suite_id: 1,
            test_id: 2,
            timestamp_ns: 1_000_000,
        }),
        Telemetry::MetricReport(MetricReport {
            cycles: 5000,
            stack_peak: 256,
            suite_id: 1,
            test_id: 2,
            time_ns: 420_000,
        }),
        Telemetry::SettingInfo(SettingInfo {
            description: "Setting desc",
            name: "baud_rate",
            setting_id: 1,
            suite_id: 2,
            value: SettingValue::U32(115_200),
        }),
        Telemetry::SuiteInfo(SuiteInfo {
            constant_count: 1,
            description: "Suite desc",
            name: "TestSuite1",
            setting_count: 1,
            suite_id: 0,
            test_count: 4,
        }),
        Telemetry::TargetPanic(PanicReport {
            file: "src/main.rs",
            line: 50,
            message: "Target panic test",
        }),
        Telemetry::TestInfo(TestInfo {
            description: "Test desc",
            name: "test_addition",
            profile: Profile::Full,
            suite_id: 0,
            test_id: 1,
        }),
        Telemetry::TestStateChange(TestStateChange {
            state: TestState::Passed,
            suite_id: 0,
            test_id: 1,
        }),
        Telemetry::TargetInfo {
            protocol_version: PROTOCOL_VERSION,
            board_id: 0x0401,
            core_clock_hz: 600_000_000,
            fpu_flags: 1,
        },
        Telemetry::ConstantInfo(ConstantInfo {
            constant_id: 0,
            description: "Const desc",
            name: "MAX_V",
            suite_id: 0,
            value: SettingValue::U32(24),
        }),
    ];

    type DecodedPayload<const N: usize> = ([u8; N], usize);
    type FrameBuf = [u8; MAX_FRAME_SIZE + 8];
    type Framed = Result<(FrameBuf, usize), postcard::Error>;

    fn span(buf: &[u8], range: core::ops::Range<usize>) -> &[u8] {
        buf.get(range)
            .expect("range must lie inside the frame buffer")
    }

    fn byte_at(buf: &[u8], index: usize) -> u8 {
        buf.get(index)
            .copied()
            .expect("index must lie inside the frame buffer")
    }

    fn header_payload_len(buf: &[u8]) -> usize {
        usize::from(
            u16::from(byte_at(buf, 2)) << 8 | u16::from(byte_at(buf, 3)),
        )
    }

    fn frame_decodes(frame: &[u8]) -> bool {
        let mut reader = FrameReader::new();
        frame.iter().any(|&b| reader.handle_byte(b).is_some())
    }

    fn first_payload<const N: usize>(
        frame: &[u8],
    ) -> Option<DecodedPayload<N>> {
        let mut reader = FrameReader::new();
        for &b in frame {
            if let Some(payload) = reader.handle_byte(b) {
                let mut out = [0u8; N];
                out.get_mut(..payload.len())?.copy_from_slice(payload);
                return Some((out, payload.len()));
            }
        }
        None
    }

    fn command_round_trip(cmd: &Command) -> Command {
        let mut buf = [0u8; 32];
        let len = FrameEncoder::frame_command(cmd, &mut buf)
            .expect("command framing");
        let (payload, payload_len) = first_payload::<32>(span(&buf, 0..len))
            .expect("a framed command must decode");
        postcard::from_bytes(span(&payload, 0..payload_len))
            .expect("postcard decode command")
    }

    #[test]
    fn test_frame_reader_idle() {
        let reader = FrameReader::new();
        assert!(reader.is_idle());
    }

    #[test]
    fn test_frame_reader_default() {
        let reader = FrameReader::default();
        assert!(reader.is_idle());
    }

    #[test]
    fn test_frame_reader_invalid_start_bytes() {
        let mut reader = FrameReader::new();
        assert!(reader.handle_byte(0x00).is_none());
        assert!(reader.is_idle());

        assert!(reader.handle_byte(START_BYTE_1).is_none());
        assert!(!reader.is_idle());
        assert!(reader.handle_byte(0x00).is_none());
        assert!(reader.is_idle());
    }

    #[test]
    fn test_frame_reader_resync_after_orphan_start_byte() {
        let mut buf = [0u8; 128];
        let framed_len =
            frame_telemetry(&Telemetry::DiscoveryComplete, &mut buf)
                .expect("framing");

        let mut reader = FrameReader::new();
        assert!(reader.handle_byte(START_BYTE_1).is_none());
        let decoded = span(&buf, 0..framed_len)
            .iter()
            .any(|&b| reader.handle_byte(b).is_some());
        assert!(
            decoded,
            "valid frame after an orphan 0xAA must still decode"
        );
    }

    #[test]
    fn test_frame_reader_invalid_lengths() {
        let mut reader = FrameReader::new();
        assert!(reader.handle_byte(START_BYTE_1).is_none());
        assert!(reader.handle_byte(START_BYTE_2).is_none());
        assert!(reader.handle_byte(0x00).is_none());
        assert!(reader.handle_byte(0x00).is_none());
        assert!(reader.is_idle());

        assert!(reader.handle_byte(START_BYTE_1).is_none());
        assert!(reader.handle_byte(START_BYTE_2).is_none());
        assert!(reader.handle_byte(0x02).is_none());
        assert!(reader.handle_byte(0x01).is_none());
        assert!(reader.is_idle());
    }

    #[test]
    fn test_frame_reader_valid_frame() {
        let mut reader = FrameReader::new();
        let telemetry = Telemetry::DiscoveryComplete;
        let mut buf = [0u8; 128];
        let framed_len = frame_telemetry(&telemetry, &mut buf).unwrap();

        for &item in buf.iter().take(framed_len - 1) {
            assert!(reader.handle_byte(item).is_none());
        }
        let payload = reader
            .handle_byte(buf.get(framed_len - 1).copied().unwrap())
            .unwrap();

        let decoded: Telemetry<'_> = postcard::from_bytes(payload).unwrap();
        assert!(matches!(decoded, Telemetry::DiscoveryComplete));
        assert!(reader.is_idle());
    }

    #[test]
    fn test_frame_reader_invalid_checksum() {
        let mut reader = FrameReader::new();
        let telemetry = Telemetry::DiscoveryComplete;
        let mut buf = [0u8; 128];
        let framed_len = frame_telemetry(&telemetry, &mut buf).unwrap();

        for &item in buf.iter().take(framed_len - 2) {
            assert!(reader.handle_byte(item).is_none());
        }
        let bad_checksum = buf.get(framed_len - 2).copied().unwrap() ^ 0xFF;
        assert!(reader.handle_byte(bad_checksum).is_none());
        assert!(
            reader
                .handle_byte(buf.get(framed_len - 1).copied().unwrap())
                .is_none()
        );
        assert!(reader.is_idle());
    }

    #[test]
    fn test_frame_telemetry_too_small_buffer() {
        let telemetry = Telemetry::DiscoveryComplete;
        {
            let mut buf = [0u8; 5];
            let res = frame_telemetry(&telemetry, &mut buf);
            assert!(matches!(res, Err(postcard::Error::SerializeBufferFull)));
        }
        {
            let mut buf = [0u8; 6];
            let res = frame_telemetry(&telemetry, &mut buf);
            assert!(res.is_err());
        }
    }

    #[test]
    fn test_host_comms_defaults() {
        let mut fc = FramedComms::new(MockComms {
            exit_when_empty: false,
            ..MockComms::with_commands(&[
                Command::ListSuites,
                Command::TryReset,
            ])
        });
        assert_eq!(fc.inner().flush_count, 0);
        fc.inner_mut().flush_count = 0;
        assert_eq!(fc.poll_command().unwrap(), Some(Command::ListSuites));
        assert_eq!(fc.poll_command().unwrap(), Some(Command::TryReset));
        assert_eq!(fc.poll_command().unwrap(), None);

        fc.send_telemetry(&Telemetry::DiscoveryComplete).unwrap();
        fc.flush().unwrap();
        assert!(fc.inner().flush_count > 0);
        assert!(frame_decodes(&fc.inner().tx));
        fc.close();
        assert_eq!(fc.inner().close_count, 1);
        fc.close_on_failure();
        assert_eq!(fc.inner().close_on_failure_count, 1);
    }

    #[test]
    fn test_frame_telemetry_byte_layout() {
        let mut buf = [0u8; 128];
        let n = frame_telemetry(&Telemetry::DiscoveryComplete, &mut buf)
            .expect("framing must succeed into a 128 byte buffer");

        assert_eq!(buf[0], 0xAA);
        assert_eq!(buf[1], 0x55);

        let payload_len = header_payload_len(&buf);
        assert_eq!(n, payload_len + 6);

        let mut direct = [0u8; 64];
        let encoded =
            postcard::to_slice(&Telemetry::DiscoveryComplete, &mut direct)
                .expect("payload must serialize");
        assert_eq!(payload_len, encoded.len());
        assert_eq!(span(&buf, 4..4 + payload_len), encoded);

        let crc = crc::Crc::<u16>::new(&crc::CRC_16_IBM_SDLC);
        let want = crc.checksum(encoded);
        let got = u16::from(byte_at(&buf, 4 + payload_len)) << 8
            | u16::from(byte_at(&buf, 5 + payload_len));
        assert_eq!(got, want);

        assert!(span(&buf, n..buf.len()).iter().all(|&b| b == 0));
    }

    #[test]
    fn test_frame_telemetry_rejects_short_buffers() {
        for len in 0..6usize {
            let mut small = [0u8; 8];
            let target = small
                .get_mut(..len)
                .expect("len must lie inside the scratch buffer");
            let res = frame_telemetry(&Telemetry::DiscoveryComplete, target);
            assert!(res.is_err(), "len {len} must be rejected");
            assert!(
                small.iter().all(|&b| b == 0),
                "len {len} must not write into the buffer"
            );
        }

        let mut tight = [0u8; 6];
        assert!(
            frame_telemetry(&Telemetry::DiscoveryComplete, &mut tight).is_err()
        );
    }

    #[test]
    fn test_frame_telemetry_round_trip_and_corruption() {
        let panic_telem = Telemetry::TargetPanic(PanicReport {
            file: "src/server.rs",
            line: 99,
            message: "assertion failed: x > 0",
        });
        let mut buf = [0u8; 128];
        let n = frame_telemetry(&panic_telem, &mut buf)
            .expect("framing must succeed");

        assert!(frame_decodes(span(&buf, 0..n)), "a clean frame must decode");

        // Flipping any single byte or 16-bit burst after the header must fail the CRC check.
        for corrupt_at in 4..n {
            let mut bad = buf;
            let target = bad
                .get_mut(corrupt_at)
                .expect("corrupt_at must lie inside the frame");
            *target ^= 0xFF;
            assert!(
                !frame_decodes(span(&bad, 0..n)),
                "corrupting byte {corrupt_at} must fail the CRC check"
            );
        }

        // Verify <= 1 frame lost per corruption event: a corrupted header or payload followed
        // immediately by a valid frame still yields the valid second frame via sync+1 rescan.
        let mut valid2 = [0u8; 64];
        let n2 = frame_telemetry(&Telemetry::DiscoveryComplete, &mut valid2)
            .expect("frame 2");
        let mut stream = Vec::new();
        // Corrupted/truncated frame 1 (header claims length 4, followed after 2 bytes by valid2)
        stream.extend_from_slice(&[0xAA, 0x55, 0x00, 0x04, 0x01, 0x02]);
        stream.extend_from_slice(valid2.get(..n2).unwrap_or(&[]));

        let mut reader = FrameReader::new();
        let mut decoded_count = 0;
        for &b in &stream {
            if let Some(payload) = reader.handle_byte(b) {
                let t: Telemetry<'_> = postcard::from_bytes(payload).unwrap();
                assert_eq!(t, Telemetry::DiscoveryComplete);
                decoded_count += 1;
            }
        }
        assert_eq!(decoded_count, 1, "at most 1 frame lost on corruption");
    }

    #[test]
    fn test_frame_telemetry_length_accounting_across_variants() {
        let variants = [
            Telemetry::DiscoveryComplete,
            Telemetry::MetricReport(MetricReport {
                cycles: 123_456,
                stack_peak: 2048,
                suite_id: 7,
                test_id: 9,
                time_ns: 654_321,
            }),
        ];
        for v in &variants {
            let mut buf = [0u8; 128];
            let n = frame_telemetry(v, &mut buf).expect("framing");
            assert_eq!(n, header_payload_len(&buf) + 6);
            assert_eq!(buf[0], 0xAA);
            assert_eq!(buf[1], 0x55);
            assert!(n >= 6);
        }
    }

    #[test]
    fn test_frame_encoder_payload_and_command() {
        let payload = [0x12, 0x34, 0x56, 0x78];
        let mut buf = [0u8; 32];
        let len = FrameEncoder::frame_payload(&payload, &mut buf)
            .expect("payload framing");
        assert_eq!(len, 10);
        assert_eq!(buf[0], 0xAA);
        assert_eq!(buf[1], 0x55);
        assert_eq!(buf[2], 0x00);
        assert_eq!(buf[3], 0x04);
        assert_eq!(&buf[4..8], &payload);

        let (decoded, decoded_len) = first_payload::<32>(span(&buf, 0..len))
            .expect("a framed payload must decode");
        assert_eq!(span(&decoded, 0..decoded_len), &payload);

        let decoded_cmd = command_round_trip(&Command::RunExecutable {
            suite_id: 1,
            test_id: 2,
        });
        assert_eq!(
            decoded_cmd,
            Command::RunExecutable {
                suite_id: 1,
                test_id: 2
            }
        );
    }

    #[test]
    fn test_golden_wire_vector_list_suites() {
        let mut buf = [0u8; 32];
        let len = FrameEncoder::frame_command(&Command::ListSuites, &mut buf)
            .expect("framing ListSuites");
        let crc = crc::Crc::<u16>::new(&crc::CRC_16_IBM_SDLC);
        let exp_crc = crc.checksum(&[0x00]);
        let crc_hi = u8::try_from(exp_crc >> 8).expect("high byte fits in u8");
        let crc_lo = u8::try_from(exp_crc & 0xFF).expect("low byte fits in u8");
        let expected = [0xAA, 0x55, 0x00, 0x01, 0x00, crc_hi, crc_lo];
        assert_eq!(span(&buf, 0..len), &expected);
    }

    #[test]
    fn test_golden_wire_vector_run_executable() {
        let decoded = command_round_trip(&Command::RunExecutable {
            suite_id: 1,
            test_id: 2,
        });
        assert_eq!(
            decoded,
            Command::RunExecutable {
                suite_id: 1,
                test_id: 2
            }
        );
    }

    #[test]
    fn test_golden_wire_vector_try_reset() {
        let decoded = command_round_trip(&Command::TryReset);
        assert_eq!(decoded, Command::TryReset);
    }

    #[test]
    fn test_golden_wire_vector_target_info() {
        let info = Telemetry::TargetInfo {
            protocol_version: PROTOCOL_VERSION,
            board_id: 0x0401,
            core_clock_hz: 600_000_000,
            fpu_flags: 1,
        };
        let mut buf = [0u8; 32];
        let bytes = postcard::to_slice(&info, &mut buf).expect("encode");
        assert_eq!(
            bytes,
            &[0x08, 0x02, 0x81, 0x08, 0x80, 0x8C, 0x8D, 0x9E, 0x02, 0x01]
        );
        let decoded: Telemetry<'_> =
            postcard::from_bytes(bytes).expect("decode TargetInfo");
        assert_eq!(decoded, info);
    }

    #[test]
    fn test_golden_wire_vectors_telemetry() {
        for t in &GOLDEN_TELEMETRY_VARIANTS {
            let mut buf = [0u8; 256];
            let len = FrameEncoder::frame_telemetry(t, &mut buf)
                .expect("telemetry framing");
            assert_eq!(buf[0], 0xAA);
            assert_eq!(buf[1], 0x55);
            assert_eq!(len, header_payload_len(&buf) + 6);

            let (decoded, decoded_len) =
                first_payload::<256>(span(&buf, 0..len))
                    .expect("a framed telemetry packet must decode");
            let dec_t: Telemetry<'_> =
                postcard::from_bytes(span(&decoded, 0..decoded_len))
                    .expect("postcard decode telemetry");
            assert_eq!(&dec_t, t);
        }
    }

    #[test]
    fn test_frame_reader_interleaved_log_stream_and_telemetry() {
        let mut f1 = [0u8; 64];
        let n1 = frame_telemetry(
            &Telemetry::TestStateChange(TestStateChange {
                state: TestState::Running,
                suite_id: 1,
                test_id: 0,
            }),
            &mut f1,
        )
        .unwrap();

        let mut f2 = [0u8; 64];
        let n2 =
            frame_telemetry(&Telemetry::DiscoveryComplete, &mut f2).unwrap();

        // Build a stream mixing raw log lines (including a false 0xAA 0x55 sequence!) and valid frames
        let log_part1 = b"[INFO] boot ok\n";
        let log_part2_with_sync =
            &[b'x', 0xAA, 0x55, 0x00, 0x01, b'y', b'z', b'\n'][..];
        let log_part3 = b"[INFO] done\n";

        let mut stream = Vec::new();
        stream.extend_from_slice(log_part1);
        stream.extend_from_slice(f1.get(..n1).unwrap_or(&[]));
        stream.extend_from_slice(log_part2_with_sync);
        stream.extend_from_slice(f2.get(..n2).unwrap_or(&[]));
        stream.extend_from_slice(log_part3);

        let mut reader = FrameReader::new();
        let mut recovered_logs = Vec::new();
        let mut recovered_frames = Vec::new();

        reader.demux_stream(
            &stream,
            |b| recovered_logs.push(b),
            |payload| {
                let t: Telemetry<'_> = postcard::from_bytes(payload).unwrap();
                let owned = match t {
                    Telemetry::DiscoveryComplete => 2u8,
                    Telemetry::TestStateChange(_) => 1u8,
                    _ => 0u8,
                };
                recovered_frames.push(owned);
            },
        );

        let mut expected_logs = Vec::new();
        expected_logs.extend_from_slice(log_part1);
        expected_logs.extend_from_slice(log_part2_with_sync);
        expected_logs.extend_from_slice(log_part3);

        assert_eq!(recovered_logs, expected_logs);
        assert_eq!(recovered_frames, std::vec![1u8, 2u8]);
    }

    fn frame_into(payload: &[u8], dest_len: usize) -> Framed {
        let mut dest = [0u8; MAX_FRAME_SIZE + 8];
        let target = dest
            .get_mut(..dest_len)
            .expect("dest_len must lie inside the scratch buffer");
        let len = FrameEncoder::frame_payload(payload, target)?;
        Ok((dest, len))
    }

    #[test]
    fn a_maximum_size_payload_frames_and_decodes() {
        let payload = [0x5A_u8; MAX_PAYLOAD_SIZE];
        let (frame, len) =
            frame_into(&payload, MAX_FRAME_SIZE).expect("a full payload fits");
        assert_eq!(len, MAX_FRAME_SIZE);
        assert_eq!(header_payload_len(&frame), MAX_PAYLOAD_SIZE);
        let mut reader = FrameReader::new();
        let decoded = span(&frame, 0..len)
            .iter()
            .find_map(|&b| reader.handle_byte(b).map(<[u8]>::len));
        assert_eq!(decoded, Some(MAX_PAYLOAD_SIZE));
    }

    #[test]
    fn an_oversized_payload_is_refused() {
        let payload = [0u8; MAX_PAYLOAD_SIZE + 1];
        assert!(frame_into(&payload, MAX_FRAME_SIZE + 8).is_err());
    }

    #[test]
    fn framing_needs_room_for_the_whole_frame() {
        let payload = [7u8; 10];
        let total = payload.len() + FRAME_OVERHEAD;
        let (frame, len) = frame_into(&payload, total).expect("an exact fit");
        assert_eq!(len, total);
        assert!(frame_decodes(span(&frame, 0..len)));
        assert!(matches!(
            frame_into(&payload, total - 1),
            Err(postcard::Error::SerializeBufferFull)
        ));
    }

    #[test]
    fn the_length_field_is_big_endian_across_both_bytes() {
        let payload = [1u8; 300];
        let (frame, len) =
            frame_into(&payload, MAX_FRAME_SIZE).expect("framing");
        assert_eq!(byte_at(&frame, 2), 1, "high byte of 300");
        assert_eq!(byte_at(&frame, 3), 44, "low byte of 300");
        assert!(frame_decodes(span(&frame, 0..len)));
    }

    #[test]
    fn test_poll_command_chunked_read_boundary() {
        type ChunkPair = [Vec<u8>; 2];
        struct ChunkedComms {
            chunks: ChunkPair,
            idx: usize,
        }
        impl HostComms for ChunkedComms {
            type Error = ();
            fn flush(&mut self) -> Result<(), Self::Error> {
                Ok(())
            }
            fn read(&mut self, buf: &mut [u8]) -> Result<usize, Self::Error> {
                let Some(chunk) = self.chunks.get(self.idx) else {
                    return Ok(0);
                };
                self.idx = self.idx.saturating_add(1);
                let n = chunk.len().min(buf.len());
                if let (Some(dst), Some(src)) =
                    (buf.get_mut(..n), chunk.get(..n))
                {
                    dst.copy_from_slice(src);
                }
                Ok(n)
            }
            fn write(&mut self, _bytes: &[u8]) -> Result<(), Self::Error> {
                Ok(())
            }
        }

        let mut wire_buf = [0u8; 32];
        let n =
            FrameEncoder::frame_command(&Command::ListSuites, &mut wire_buf)
                .unwrap();
        let comms = ChunkedComms {
            chunks: [
                wire_buf.get(..1).unwrap().to_vec(),
                wire_buf.get(1..n).unwrap().to_vec(),
            ],
            idx: 0,
        };
        let mut fc = FramedComms::new(comms);
        assert_eq!(fc.poll_command().unwrap(), Some(Command::ListSuites));
        assert_eq!(fc.poll_command().unwrap(), None);
    }

    #[test]
    fn test_demux_stream_partial_sync_bytes() {
        let mut frame = [0u8; 32];
        let n = FrameEncoder::frame_payload(&[0x42], &mut frame).unwrap();

        let mut stream = b"a\xAAb\xAA".to_vec();
        stream.extend_from_slice(span(&frame, 0..n));

        let mut reader = FrameReader::new();
        let mut logs = Vec::new();
        let mut frames = Vec::new();
        reader.demux_stream(
            &stream,
            |b| logs.push(b),
            |p| frames.push(p.to_vec()),
        );

        assert_eq!(logs, b"a\xAAb\xAA");
        assert_eq!(frames, std::vec![std::vec![0x42]]);
    }
}
