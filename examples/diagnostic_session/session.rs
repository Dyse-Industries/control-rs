//! Host-side diagnostic session and hardware gate artifact verification.
//!
//! # Description
//!
//! This module provides the host-side building blocks for communicating with a
//! target [`Server`](control_rs_ets::server::Server) over any bidirectional byte stream,
//! verifying the golden `DIAGNOSTIC_SUITE` discovery stream, computing
//! cryptographic SHA-256 binary digests, and validating committed
//! [`HardwareGateArtifact`] records against §7 Table A bounds.

use core::fmt::Write as _;
use std::fs;
use std::io::{Read, Write};
use std::path::Path;
use std::string::{String, ToString};
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::{Duration, Instant};
use std::vec::Vec;

use control_rs_ets::comms::{
    Command, FrameEncoder, FrameReader, MAX_FRAME_SIZE, MetricReport,
    PROTOCOL_VERSION, Telemetry, TestState,
};
use control_rs_ets::server::BoardInfo;
use control_rs_ets::settings::SettingValue;
use control_rs_ets::{Profile, SettingInfo, SuiteInfo, TestInfo};

/// Initial FIPS 180-4 SHA-256 hash state words.
const SHA256_H0: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

/// FIPS 180-4 SHA-256 round constants.
const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

/// USB FS discovery link budget for 256 maximum-size records in nanoseconds
/// (`0.109 s` = `109_000_000 ns`, Table C).
pub const TABLE_C_USB_FS_256_DISCOVERY_MAX_NS: u64 = 109_000_000;

/// Two-dimensional `(x, y)` regression point alias.
pub type Point2D = (f64, f64);

/// Raw `postcard` telemetry payloads in arrival order.
pub type PayloadList = Vec<Vec<u8>>;

/// Result alias for host session and gate verification routines.
pub type SessionResult<T> = Result<T, String>;

type ByteBuf = Vec<u8>;
type RecurseList = Vec<RecurseSample>;
type SpinList = Vec<SpinSample>;

struct SweepSamples {
    recurse_samples: RecurseList,
    setting_echo_ok: bool,
    spin_samples: SpinList,
    spin_unmasked_samples: SpinList,
}

/// Owned snapshot of a decoded telemetry frame from an ETS target.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OwnedFrame {
    /// Compile-time constant metadata record.
    Constant {
        /// Constant identifier.
        name: String,
        /// Owning suite ID.
        suite_id: u16,
        /// Constant value.
        value: SettingValue,
    },
    /// End-of-discovery marker.
    DiscoveryComplete,
    /// Diagnostic log line.
    Log(String),
    /// Profiled test execution metrics.
    Metric(MetricReport),
    /// Target panic or hardware exception message.
    Panic(String),
    /// Runtime setting metadata or mutation echo.
    Setting {
        /// Setting identifier.
        name: String,
        /// Setting index within its suite.
        setting_id: u16,
        /// Owning suite ID.
        suite_id: u16,
        /// Current setting value.
        value: SettingValue,
    },
    /// Suite metadata record.
    Suite {
        /// Number of constants in the suite.
        constant_count: u16,
        /// Suite identifier.
        name: String,
        /// Number of mutable settings in the suite.
        setting_count: u16,
        /// Suite index.
        suite_id: u16,
        /// Number of test executables in the suite.
        test_count: u16,
    },
    /// Target wire protocol and hardware identity record.
    TargetInfo {
        /// Target board identifier.
        board_id: u16,
        /// Core clock frequency in Hz.
        core_clock_hz: u32,
        /// FPU capability bits.
        fpu_flags: u8,
        /// Wire protocol version.
        protocol_version: u8,
    },
    /// Test executable metadata record.
    Test {
        /// Test identifier.
        name: String,
        /// Owning suite ID.
        suite_id: u16,
        /// Test index within its suite.
        test_id: u16,
    },
    /// Test lifecycle state transition.
    TestState {
        /// Reported execution state.
        state: TestState,
        /// Owning suite ID.
        suite_id: u16,
        /// Test index within its suite.
        test_id: u16,
    },
}

/// Transport-agnostic host diagnostic session driving any ETS server over a
/// bidirectional byte stream (`Read + Write`).
pub struct DiagnosticSession<W> {
    /// Decoded frames captured in arrival order.
    pub frames: Vec<OwnedFrame>,
    /// Raw `postcard` payloads kept for borrowed golden-vector verification.
    pub raw_payloads: PayloadList,
    reader: FrameReader,
    rx: Receiver<u8>,
    timeout: Duration,
    writer: W,
}

/// Metadata extracted from a target discovery stream.
struct DiscoveryMeta {
    board: BoardInfo,
    initial_spin_iters: SettingValue,
    suite0_test_count: u16,
}

/// Measurements gathered by [`DiagnosticSession::run_diagnostic_sweep`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiagnosticSweep {
    /// Target board identity reported in `TargetInfo`.
    pub board: BoardInfo,
    /// Elapsed discovery duration in nanoseconds.
    pub discovery_elapsed_ns: u64,
    /// Number of discovery records received.
    pub discovery_record_count: usize,
    /// Measured `recurse` stack peak samples.
    pub recurse_samples: RecurseList,
    /// Whether `SetSetting` echoed the mutated values accurately.
    pub setting_echo_ok: bool,
    /// Measured masked `spin` samples.
    pub spin_samples: SpinList,
    /// Measured unmasked `spin_unmasked` samples.
    pub spin_unmasked_samples: SpinList,
    /// Whether suite 0 matched the golden `DIAGNOSTIC_SUITE` discovery vector.
    pub suite0_golden_match: bool,
    /// Number of executable cases exposed by suite 0 (`6` when `diagnostics-fault` is enabled).
    pub suite0_test_count: u16,
    /// Measured masked `tare` baseline in cycles.
    pub tare_cycles: u64,
    /// Measured masked `tare` baseline in nanoseconds.
    pub tare_time_ns: u64,
    /// Whether a mismatched `SettingValue` type was rejected cleanly.
    pub type_mismatch_rejected: bool,
}

/// Expected cryptographic SHA-256 digests for [`validate_hardware_gate_artifact`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpectedDigests<'a> {
    /// Expected lowercase hex SHA-256 digest of the compiled target firmware ELF.
    pub firmware: &'a str,
    /// Expected lowercase hex SHA-256 digest of the workspace `Cargo.lock`.
    pub lockfile: &'a str,
    /// Expected lowercase hex SHA-256 digest of `rustc --version --verbose`.
    pub toolchain: &'a str,
}

/// Fault injection verdicts recorded during the hardware diagnostic session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FaultVerdicts {
    /// Whether the `exception` diagnostic fault case transmitted `Failed` and `TargetPanic`.
    pub exception_captured: bool,
    /// Whether the `panic` diagnostic fault case transmitted `Failed` and `TargetPanic`.
    pub panic_captured: bool,
}

/// Recorded metric sample from a `spin` or `spin_unmasked` diagnostic calibration run.
///
/// # Safety
/// This struct does not use `unsafe` code.
///
/// # Panics
/// Instantiating or serializing this struct does not panic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpinSample {
    /// Measured CPU cycle count.
    pub cycles: u64,
    /// Configured `spin_iters` loop count.
    pub iters: u32,
    /// Measured peak stack consumption in bytes.
    pub stack_peak: u32,
    /// Measured duration in nanoseconds.
    pub time_ns: u64,
}

/// Recorded stack high-watermark sample from a `recurse` diagnostic calibration run.
///
/// # Safety
/// This struct does not use `unsafe` code.
///
/// # Panics
/// Instantiating or serializing this struct does not panic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecurseSample {
    /// Configured `recurse_depth` frame count.
    pub depth: u32,
    /// Measured peak stack consumption in bytes.
    pub stack_peak: u32,
}

/// Structured hardware verification artifact persisted to
/// `examples/teensy4/results/teensy41-ets.json` and validated by the
/// `teensy41-ets` CI gate.
///
/// # Safety
/// This struct does not use `unsafe` code.
///
/// # Panics
/// Instantiating or serializing this struct does not panic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardwareGateArtifact {
    /// Target board identifier reported in `TargetInfo`.
    pub board_id: u16,
    /// Core clock frequency in Hz reported in `TargetInfo`.
    pub core_clock_hz: u32,
    /// Elapsed discovery duration for 256 maximum-size records in nanoseconds.
    pub discovery_elapsed_ns: u64,
    /// Number of discovery records received in the 256-record load check.
    pub discovery_record_count: usize,
    /// Fault injection capture verdicts (`panic` and `exception`).
    pub fault_verdicts: FaultVerdicts,
    /// Lowercase hex SHA-256 digest of the compiled target firmware ELF.
    pub firmware_bin_sha256: String,
    /// FPU capability flags reported in `TargetInfo`.
    pub fpu_flags: u8,
    /// Lowercase hex SHA-256 digest of the workspace `Cargo.lock`.
    pub lockfile_sha256: String,
    /// Recorded `recurse` samples across $\ge 3$ recursion depths.
    pub recurse_samples: RecurseList,
    /// Whether `SetSetting` echoed the mutated `SettingInfo` values accurately.
    pub setting_echo_ok: bool,
    /// Recorded `spin` (masked) samples across $\ge 3$ iteration counts.
    pub spin_samples: SpinList,
    /// Recorded `spin_unmasked` samples paired with `spin_samples`.
    pub spin_unmasked_samples: SpinList,
    /// Total streamed 16-`f32` records received in the throughput check.
    pub stream_records: u64,
    /// Sequence gaps detected across the un-stalled streaming check.
    pub stream_sequence_gaps: u64,
    /// Whether suite 0 (`DIAGNOSTIC_SUITE`) matched the golden discovery stream.
    pub suite0_golden_match: bool,
    /// Measured masked `tare` baseline in CPU clock cycles.
    pub tare_cycles: u64,
    /// Measured masked `tare` baseline in nanoseconds.
    pub tare_time_ns: u64,
    /// Lowercase hex SHA-256 digest of `rustc --version --verbose`.
    pub toolchain_sha256: String,
    /// Whether an intentionally mismatched `SettingValue` was rejected without mutating state.
    pub type_mismatch_rejected: bool,
}

impl<W: Write> DiagnosticSession<W> {
    /// Creates a new transport-agnostic session from an incoming byte channel
    /// and an outgoing `Write` sink.
    #[must_use]
    pub const fn new(rx: Receiver<u8>, writer: W, timeout: Duration) -> Self {
        Self {
            frames: Vec::new(),
            raw_payloads: Vec::new(),
            reader: FrameReader::new(),
            rx,
            timeout,
            writer,
        }
    }

    fn collect_spin_and_recurse(&mut self) -> SessionResult<SweepSamples> {
        let mut setting_echo_ok = true;
        let mut spin_samples = Vec::new();
        for iters in [1_000_u32, 10_000_u32, 50_000_u32] {
            setting_echo_ok &= self.set_u32_setting(0, 0, iters)?;
            let masked = self.run_profiled_case(0, 1)?;
            spin_samples.push(SpinSample {
                iters,
                cycles: masked.cycles,
                time_ns: masked.time_ns,
                stack_peak: masked.stack_peak,
            });
        }

        // Run unmasked spin above one 1 ms SysTick period so periodic
        // interrupts deterministically preempt execution.
        let mut spin_unmasked_samples = Vec::new();
        for iters in [400_000_u32, 500_000_u32, 600_000_u32] {
            setting_echo_ok &= self.set_u32_setting(0, 0, iters)?;
            let unmasked = self.run_profiled_case(0, 2)?;
            spin_unmasked_samples.push(SpinSample {
                iters,
                cycles: unmasked.cycles,
                time_ns: unmasked.time_ns,
                stack_peak: unmasked.stack_peak,
            });
        }

        let mut recurse_samples = Vec::new();
        for depth in [4_u32, 8_u32, 16_u32] {
            setting_echo_ok &= self.set_u32_setting(0, 1, depth)?;
            let rec = self.run_profiled_case(0, 3)?;
            recurse_samples.push(RecurseSample {
                depth,
                stack_peak: rec.stack_peak,
            });
        }
        Ok(SweepSamples {
            recurse_samples,
            setting_echo_ok,
            spin_samples,
            spin_unmasked_samples,
        })
    }

    /// Consumes the session and returns the underlying writer.
    #[must_use]
    pub fn into_writer(self) -> W {
        self.writer
    }

    /// Reads incoming frames until `done` returns `true`, failing on timeout or
    /// unexpected target panic.
    ///
    /// # Errors
    /// Returns an error on timeout, EOF, decode failure, or target panic.
    pub fn read_until<F>(&mut self, done: F) -> SessionResult<OwnedFrame>
    where
        F: Fn(&OwnedFrame) -> bool,
    {
        let start = Instant::now();
        loop {
            let remaining = self.timeout.saturating_sub(start.elapsed());
            if remaining.is_zero() {
                return Err("timed out waiting for expected frame from target"
                    .to_string());
            }
            let byte = self.rx.recv_timeout(remaining).map_err(|_| {
                "unexpected EOF or timeout from target before expected frame"
                    .to_string()
            })?;
            if let Some(payload) = self.reader.handle_byte(byte) {
                let owned_bytes = payload.to_vec();
                let frame = decode_owned_frame(&owned_bytes)?;
                if let OwnedFrame::Panic(msg) = &frame {
                    return Err(std::format!("target panicked: {msg}"));
                }
                let matched = done(&frame);
                self.raw_payloads.push(owned_bytes);
                self.frames.push(frame.clone());
                if matched {
                    return Ok(frame);
                }
            }
        }
    }

    fn verify_type_mismatch(
        &mut self,
        expected_value: SettingValue,
    ) -> SessionResult<bool> {
        self.send_command(&Command::SetSetting {
            suite_id: 0,
            setting_id: 0,
            value: SettingValue::Bool(true),
        })?;
        let mismatch_frame =
            self.read_until(|f| matches!(f, OwnedFrame::Log(_)))?;
        let echo_frame =
            self.read_until(|f| matches!(f, OwnedFrame::Setting { .. }))?;
        Ok(matches!(mismatch_frame, OwnedFrame::Log(_))
            && matches!(
                echo_frame,
                OwnedFrame::Setting {
                    suite_id: 0,
                    setting_id: 0,
                    value,
                    ..
                } if value == expected_value
            ))
    }

    fn extract_discovery_meta(&self) -> SessionResult<DiscoveryMeta> {
        let board = self
            .frames
            .iter()
            .find_map(|f| match *f {
                OwnedFrame::TargetInfo {
                    board_id,
                    core_clock_hz,
                    fpu_flags,
                    ..
                } => Some(BoardInfo {
                    board_id,
                    core_clock_hz,
                    fpu_flags,
                }),
                _ => None,
            })
            .ok_or("missing TargetInfo in discovery stream")?;
        let suite0_test_count = self
            .frames
            .iter()
            .find_map(|f| match *f {
                OwnedFrame::Suite {
                    suite_id: 0,
                    test_count,
                    ..
                } => Some(test_count),
                _ => None,
            })
            .unwrap_or(0);
        let initial_spin_iters = self
            .frames
            .iter()
            .find_map(|f| match *f {
                OwnedFrame::Setting {
                    suite_id: 0,
                    setting_id: 0,
                    value,
                    ..
                } => Some(value),
                _ => None,
            })
            .unwrap_or(SettingValue::U32(10_000));
        Ok(DiscoveryMeta {
            board,
            initial_spin_iters,
            suite0_test_count,
        })
    }

    /// Executes the full built-in `DIAGNOSTIC_SUITE` (`suite_id = 0`) sweep
    /// against any connected ETS target.
    ///
    /// # Errors
    /// Returns an error if discovery, golden suite-0 verification, or any
    /// diagnostic command fails.
    pub fn run_diagnostic_sweep(&mut self) -> SessionResult<DiagnosticSweep> {
        let disc_start = Instant::now();
        self.send_command(&Command::ListSuites)?;
        let _ =
            self.read_until(|f| matches!(f, OwnedFrame::DiscoveryComplete))?;
        let discovery_elapsed_ns =
            u64::try_from(disc_start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let discovery_record_count = self.frames.len();

        let meta = self.extract_discovery_meta()?;

        let mut borrowed = Vec::with_capacity(self.raw_payloads.len());
        for p in &self.raw_payloads {
            let t: Telemetry<'_> = postcard::from_bytes(p)
                .map_err(|e| std::format!("re-decode error: {e}"))?;
            borrowed.push(t);
        }
        verify_golden_suite0_discovery(&borrowed)?;

        let tare = self.run_profiled_case(0, 0)?;
        let type_mismatch_rejected =
            self.verify_type_mismatch(meta.initial_spin_iters)?;
        let samples = self.collect_spin_and_recurse()?;

        Ok(DiagnosticSweep {
            board: meta.board,
            discovery_elapsed_ns,
            discovery_record_count,
            recurse_samples: samples.recurse_samples,
            setting_echo_ok: samples.setting_echo_ok,
            spin_samples: samples.spin_samples,
            spin_unmasked_samples: samples.spin_unmasked_samples,
            suite0_golden_match: true,
            suite0_test_count: meta.suite0_test_count,
            tare_cycles: tare.cycles,
            tare_time_ns: tare.time_ns,
            type_mismatch_rejected,
        })
    }

    /// Runs a destructive diagnostic fault case (`panic` or `exception`),
    /// verifies `TestState::Failed` and `TargetPanic` attribution, and sends
    /// `Command::TryReset` so the target resets cooperatively.
    ///
    /// # Errors
    /// Returns an error if sending a command fails or reading times out.
    pub fn run_fault_case(
        &mut self,
        suite_id: u16,
        test_id: u16,
    ) -> SessionResult<bool> {
        self.send_command(&Command::RunExecutable { suite_id, test_id })?;
        let start = Instant::now();
        let mut failed_seen = false;
        loop {
            let remaining = self.timeout.saturating_sub(start.elapsed());
            if remaining.is_zero() {
                return Err(
                    "timed out waiting for TargetPanic from fault case"
                        .to_string(),
                );
            }
            let byte = self.rx.recv_timeout(remaining).map_err(|_| {
                "target disconnected before emitting TargetPanic".to_string()
            })?;
            if let Some(payload) = self.reader.handle_byte(byte) {
                let owned_bytes = payload.to_vec();
                let frame = decode_owned_frame(&owned_bytes)?;
                if matches!(
                    frame,
                    OwnedFrame::TestState {
                        state: TestState::Failed,
                        suite_id: s,
                        test_id: t,
                    } if s == suite_id && t == test_id
                ) {
                    failed_seen = true;
                }
                let is_panic = matches!(frame, OwnedFrame::Panic(_));
                self.raw_payloads.push(owned_bytes);
                self.frames.push(frame);
                if is_panic {
                    let _ = self.send_command(&Command::TryReset);
                    return Ok(failed_seen);
                }
            }
        }
    }

    fn run_profiled_case(
        &mut self,
        suite_id: u16,
        test_id: u16,
    ) -> SessionResult<MetricReport> {
        self.send_command(&Command::RunExecutable { suite_id, test_id })?;
        let frame = self.read_until(|f| matches!(f, OwnedFrame::Metric(_)))?;
        match frame {
            OwnedFrame::Metric(m) => Ok(m),
            _ => Err("expected MetricReport frame".to_string()),
        }
    }

    /// Encodes and transmits one [`Command`] frame to the target.
    ///
    /// # Errors
    /// Returns an error if encoding or writing to the transport fails.
    pub fn send_command(&mut self, cmd: &Command) -> SessionResult<()> {
        let framed = encode_command_frame(cmd)?;
        self.writer
            .write_all(&framed)
            .and_then(|()| self.writer.flush())
            .map_err(|e| std::format!("failed to write command to target: {e}"))
    }

    fn set_u32_setting(
        &mut self,
        suite_id: u16,
        setting_id: u16,
        value: u32,
    ) -> SessionResult<bool> {
        self.send_command(&Command::SetSetting {
            suite_id,
            setting_id,
            value: SettingValue::U32(value),
        })?;
        let frame =
            self.read_until(|f| matches!(f, OwnedFrame::Setting { .. }))?;
        Ok(matches!(
            frame,
            OwnedFrame::Setting {
                suite_id: s,
                setting_id: id,
                value: SettingValue::U32(v),
                ..
            } if s == suite_id && id == setting_id && v == value
        ))
    }

    /// Waits for a single readiness byte (for example `b'\n'` from QEMU UART).
    ///
    /// # Errors
    /// Returns an error if the byte stream closes or times out first.
    pub fn wait_for_byte(&self, target_byte: u8) -> SessionResult<()> {
        let start = Instant::now();
        loop {
            let remaining = self.timeout.saturating_sub(start.elapsed());
            if remaining.is_zero() {
                return Err(
                    "timed out waiting for target readiness byte".to_string()
                );
            }
            let b = self.rx.recv_timeout(remaining).map_err(|_| {
                "target exited or timed out before emitting readiness byte"
                    .to_string()
            })?;
            if b == target_byte {
                return Ok(());
            }
        }
    }
}

fn sha256_compress_block(state: &mut [u32; 8], chunk: &[u8; 64]) {
    let mut sched = [0u32; 64];
    for (i, wb) in chunk.as_chunks::<4>().0.iter().enumerate() {
        let word = (u32::from(wb[0]) << 24)
            | (u32::from(wb[1]) << 16)
            | (u32::from(wb[2]) << 8)
            | u32::from(wb[3]);
        if let Some(slot) = sched.get_mut(i) {
            *slot = word;
        }
    }
    for i in 16_usize..64_usize {
        let w15 = sched.get(i.saturating_sub(15)).copied().unwrap_or(0);
        let w2 = sched.get(i.saturating_sub(2)).copied().unwrap_or(0);
        let w16 = sched.get(i.saturating_sub(16)).copied().unwrap_or(0);
        let w7 = sched.get(i.saturating_sub(7)).copied().unwrap_or(0);
        let s0 = w15.rotate_right(7) ^ w15.rotate_right(18) ^ (w15 >> 3);
        let s1 = w2.rotate_right(17) ^ w2.rotate_right(19) ^ (w2 >> 10);
        if let Some(slot) = sched.get_mut(i) {
            *slot = w16.wrapping_add(s0).wrapping_add(w7).wrapping_add(s1);
        }
    }

    let mut work = *state;
    for i in 0_usize..64_usize {
        let wi = sched.get(i).copied().unwrap_or(0);
        let ki = SHA256_K.get(i).copied().unwrap_or(0);
        let s1 = work[4].rotate_right(6)
            ^ work[4].rotate_right(11)
            ^ work[4].rotate_right(25);
        let ch = (work[4] & work[5]) ^ ((!work[4]) & work[6]);
        let temp1 = work[7]
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(ki)
            .wrapping_add(wi);
        let s0 = work[0].rotate_right(2)
            ^ work[0].rotate_right(13)
            ^ work[0].rotate_right(22);
        let maj =
            (work[0] & work[1]) ^ (work[0] & work[2]) ^ (work[1] & work[2]);
        let temp2 = s0.wrapping_add(maj);

        work[7] = work[6];
        work[6] = work[5];
        work[5] = work[4];
        work[4] = work[3].wrapping_add(temp1);
        work[3] = work[2];
        work[2] = work[1];
        work[1] = work[0];
        work[0] = temp1.wrapping_add(temp2);
    }

    for (st, wk) in state.iter_mut().zip(work.iter()) {
        *st = st.wrapping_add(*wk);
    }
}

/// Computes the lowercase hexadecimal SHA-256 digest of `data` (FIPS 180-4).
///
/// # Arguments
/// * `data` - Input byte slice.
///
/// # Returns
/// * `String` - 64-character lowercase hexadecimal SHA-256 digest.
#[must_use]
pub fn sha256_hex(data: &[u8]) -> String {
    let mut state = SHA256_H0;
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len().saturating_add(72));
    padded.extend_from_slice(data);
    padded.push(0x80);
    while padded.len().wrapping_rem(64) != 56 {
        padded.push(0);
    }
    for shift in [56_u32, 48, 40, 32, 24, 16, 8, 0] {
        padded.push(u8::try_from((bit_len >> shift) & 0xFF).unwrap_or(0));
    }

    for chunk in padded.as_chunks::<64>().0 {
        sha256_compress_block(&mut state, chunk);
    }

    let mut out = String::with_capacity(64);
    for word in state {
        let _ = write!(&mut out, "{word:08x}");
    }
    out
}

/// Computes the lowercase hexadecimal SHA-256 digest of a file on disk.
///
/// # Errors
/// Returns an error string if the file cannot be read.
pub fn sha256_file_hex(path: &Path) -> SessionResult<String> {
    let bytes = fs::read(path).map_err(|e| {
        std::format!("failed to read '{}': {e}", path.display())
    })?;
    Ok(sha256_hex(&bytes))
}

/// Encodes a [`Command`] into a framed wire byte vector.
///
/// # Errors
/// Returns an error string if serialization fails.
pub fn encode_command_frame(cmd: &Command) -> SessionResult<ByteBuf> {
    let mut buf = [0u8; MAX_FRAME_SIZE];
    let len = FrameEncoder::frame_command(cmd, &mut buf)
        .map_err(|e| std::format!("failed to encode command: {e}"))?;
    Ok(buf.get(..len).unwrap_or(&[]).to_vec())
}

fn verify_suite0_cases_and_settings(
    frames: &[Telemetry<'_>],
    test_count: u16,
) -> SessionResult<()> {
    let expected_cases = [
        (
            0u16,
            "tare",
            "Measures masked harness dispatch and profiling baseline",
            Profile::Full,
        ),
        (
            1u16,
            "spin",
            "Loops spin_iters times with interrupts masked",
            Profile::Full,
        ),
        (
            2u16,
            "spin_unmasked",
            "Loops spin_iters times with interrupts unmasked",
            Profile::Unmasked,
        ),
        (
            3u16,
            "recurse",
            "Recurses recurse_depth frames to calibrate stack watermark",
            Profile::Full,
        ),
    ];

    for (idx, (tid, name, desc, profile)) in expected_cases.iter().enumerate() {
        let expected = Telemetry::TestInfo(TestInfo {
            description: desc,
            name,
            profile: *profile,
            suite_id: 0,
            test_id: *tid,
        });
        if frames.get(idx.saturating_add(2)) != Some(&expected) {
            return Err(std::format!(
                "suite 0 TestInfo[{tid}] ('{name}') does not match golden record"
            ));
        }
    }

    let settings_offset = 2usize.saturating_add(usize::from(test_count));
    verify_suite0_settings(frames, settings_offset)
}

fn verify_suite0_settings(
    frames: &[Telemetry<'_>],
    settings_offset: usize,
) -> SessionResult<()> {
    let Some(Telemetry::SettingInfo(SettingInfo {
        description: "Iteration count for spin and spin_unmasked",
        name: "spin_iters",
        setting_id: 0,
        suite_id: 0,
        value: SettingValue::U32(_),
    })) = frames.get(settings_offset)
    else {
        return Err("suite 0 SettingInfo[0] ('spin_iters') does not match golden record".to_string());
    };

    let Some(Telemetry::SettingInfo(SettingInfo {
        description: "Recursion depth for recurse",
        name: "recurse_depth",
        setting_id: 1,
        suite_id: 0,
        value: SettingValue::U32(_),
    })) = frames.get(settings_offset.saturating_add(1))
    else {
        return Err("suite 0 SettingInfo[1] ('recurse_depth') does not match golden record".to_string());
    };

    Ok(())
}

/// Verifies that a decoded sequence of [`Telemetry`] frames from discovery
/// begins with a valid `TargetInfo` at [`PROTOCOL_VERSION`] followed by the
/// golden `DIAGNOSTIC_SUITE` (`suite_id = 0`) records.
///
/// # Errors
/// Returns an error string if `protocol_version` mismatches or suite 0 records
/// diverge from the golden `DIAGNOSTIC_SUITE` manifest.
pub fn verify_golden_suite0_discovery(
    frames: &[Telemetry<'_>],
) -> SessionResult<()> {
    let Some(Telemetry::TargetInfo {
        protocol_version, ..
    }) = frames.first()
    else {
        return Err("missing leading TargetInfo frame".to_string());
    };
    if *protocol_version != PROTOCOL_VERSION {
        return Err(std::format!(
            "protocol version mismatch: expected {PROTOCOL_VERSION}, got {protocol_version}"
        ));
    }

    let Some(Telemetry::SuiteInfo(SuiteInfo {
        constant_count: 0,
        description: "Built-in target self-diagnostic and calibration suite",
        name: "__ets_diagnostics",
        setting_count: 2,
        suite_id: 0,
        test_count,
    })) = frames.get(1)
    else {
        return Err("suite 0 SuiteInfo does not match golden DIAGNOSTIC_SUITE"
            .to_string());
    };

    if *test_count != 4 && *test_count != 6 {
        return Err(std::format!("unexpected suite 0 test_count {test_count}"));
    }

    verify_suite0_cases_and_settings(frames, *test_count)
}

/// Computes ordinary least-squares `(slope, intercept)` for `(x, y)` pairs.
fn linear_fit(points: &[Point2D]) -> Option<Point2D> {
    let len_u32 = u32::try_from(points.len()).ok()?;
    if len_u32 < 2 {
        return None;
    }
    let n = f64::from(len_u32);
    let mean_x = points.iter().map(|(x, _)| *x).sum::<f64>() / n;
    let mean_y = points.iter().map(|(_, y)| *y).sum::<f64>() / n;
    let mut cov = 0.0_f64;
    let mut var_x = 0.0_f64;
    for &(x, y) in points {
        let dx = x - mean_x;
        let dy = y - mean_y;
        cov = dx.mul_add(dy, cov);
        var_x = dx.mul_add(dx, var_x);
    }
    if var_x <= 0.0 {
        return None;
    }
    let slope = cov / var_x;
    let intercept = slope.mul_add(-mean_x, mean_y);
    Some((slope, intercept))
}

/// Computes the coefficient of determination $R^2$ for `(x, y)` pairs.
#[must_use]
pub fn linear_r_squared(points: &[Point2D]) -> f64 {
    let Ok(len_u32) = u32::try_from(points.len()) else {
        return 0.0;
    };
    if len_u32 < 2 {
        return 0.0;
    }
    let n = f64::from(len_u32);
    let mean_x = points.iter().map(|(x, _)| *x).sum::<f64>() / n;
    let mean_y = points.iter().map(|(_, y)| *y).sum::<f64>() / n;
    let mut cov = 0.0_f64;
    let mut var_x = 0.0_f64;
    let mut var_y = 0.0_f64;
    for &(x, y) in points {
        let dx = x - mean_x;
        let dy = y - mean_y;
        cov = dx.mul_add(dy, cov);
        var_x = dx.mul_add(dx, var_x);
        var_y = dy.mul_add(dy, var_y);
    }
    let denom = var_x * var_y;
    if denom <= 0.0 {
        return 0.0;
    }
    (cov * cov) / denom
}

/// Validates a [`HardwareGateArtifact`] JSON file against recomputed binary
/// SHA-256 digests and all §7 Table A & Table C bounds (`FR-17`).
///
/// # Arguments
/// * `artifact_path` - Path to `examples/teensy4/results/teensy41-ets.json`.
/// * `expected_host_sha256` - Recomputed SHA-256 hex digest of the host runner binary.
/// * `expected_firmware_sha256` - Recomputed SHA-256 hex digest of the target firmware binary.
/// * `expected_board` - Expected target `BoardInfo` (`600_000_000` Hz, `fpu_flags = 0b11`).
///
/// # Returns
/// * `SessionResult<HardwareGateArtifact>` - Parsed and verified artifact, or failure reason.
///
/// # Errors
/// Returns `Err` if the artifact is missing/unreadable, if either SHA-256
/// digest mismatches, or if any recorded benchmark metric violates its §7
/// Table A / Table C requirement bound.
pub fn validate_hardware_gate_artifact(
    artifact_path: &Path,
    expected_digests: ExpectedDigests<'_>,
    expected_board: BoardInfo,
) -> SessionResult<HardwareGateArtifact> {
    let raw = fs::read_to_string(artifact_path).map_err(|e| {
        std::format!(
            "missing or unreadable hardware artifact '{}': {e}",
            artifact_path.display()
        )
    })?;

    let artifact = parse_hardware_artifact_json(&raw)?;
    validate_artifact_digests(&artifact, expected_digests, expected_board)?;
    validate_artifact_table_a_bounds(&artifact)?;

    Ok(artifact)
}

fn validate_artifact_digests(
    artifact: &HardwareGateArtifact,
    expected: ExpectedDigests<'_>,
    expected_board: BoardInfo,
) -> SessionResult<()> {
    if artifact.firmware_bin_sha256 != expected.firmware {
        return Err(std::format!(
            "firmware_bin_sha256 mismatch: artifact={}, recomputed={}",
            artifact.firmware_bin_sha256,
            expected.firmware
        ));
    }
    if artifact.toolchain_sha256 != expected.toolchain {
        return Err(std::format!(
            "toolchain_sha256 mismatch: artifact={}, recomputed={}",
            artifact.toolchain_sha256,
            expected.toolchain
        ));
    }
    if artifact.lockfile_sha256 != expected.lockfile {
        return Err(std::format!(
            "lockfile_sha256 mismatch: artifact={}, recomputed={}",
            artifact.lockfile_sha256,
            expected.lockfile
        ));
    }
    if !artifact.suite0_golden_match {
        return Err(
            "suite 0 discovery stream did not match golden vector".to_string()
        );
    }
    if artifact.core_clock_hz != expected_board.core_clock_hz {
        return Err(std::format!(
            "core_clock_hz mismatch: expected {}, got {}",
            expected_board.core_clock_hz,
            artifact.core_clock_hz
        ));
    }
    if artifact.fpu_flags != expected_board.fpu_flags {
        return Err(std::format!(
            "fpu_flags mismatch: expected {}, got {}",
            expected_board.fpu_flags,
            artifact.fpu_flags
        ));
    }
    let record_count =
        u64::try_from(artifact.discovery_record_count).unwrap_or(u64::MAX);
    let scaled_256_ns = artifact
        .discovery_elapsed_ns
        .saturating_mul(256)
        .checked_div(record_count)
        .unwrap_or(u64::MAX);
    if record_count == 0
        || artifact.discovery_elapsed_ns > TABLE_C_USB_FS_256_DISCOVERY_MAX_NS
        || scaled_256_ns > TABLE_C_USB_FS_256_DISCOVERY_MAX_NS
    {
        return Err(std::format!(
            "discovery violated Table C link budget: count={}, elapsed_ns={}, scaled_256_ns={}",
            artifact.discovery_record_count,
            artifact.discovery_elapsed_ns,
            scaled_256_ns
        ));
    }
    Ok(())
}

fn validate_spin_and_recurse_bounds(
    artifact: &HardwareGateArtifact,
) -> SessionResult<()> {
    if artifact.spin_samples.len() < 3 {
        return Err("fewer than 3 spin calibration samples".to_string());
    }
    let mut spin_pts: Vec<Point2D> =
        Vec::with_capacity(artifact.spin_samples.len());
    for s in &artifact.spin_samples {
        let cyc_u32 = u32::try_from(s.cycles).map_err(|_| {
            "spin sample cycles exceed 32-bit counter range".to_string()
        })?;
        if s.time_ns == 0 || s.time_ns > 1_000_000 {
            return Err(std::format!(
                "spin sample time_ns={} outside (0, 1_000_000] ns masked Table A bound",
                s.time_ns
            ));
        }
        spin_pts.push((f64::from(s.iters), f64::from(cyc_u32)));
    }
    let r2 = linear_r_squared(&spin_pts);
    if r2 < 0.999 {
        return Err(std::format!("spin cycle linearity R^2 = {r2:.6} < 0.999"));
    }

    if artifact.recurse_samples.len() < 3 {
        return Err("fewer than 3 recurse calibration samples".to_string());
    }
    for w in artifact.recurse_samples.windows(2) {
        if let (Some(a), Some(b)) = (w.first(), w.get(1))
            && (b.depth <= a.depth
                || b.stack_peak <= a.stack_peak
                || !b.stack_peak.is_multiple_of(4))
        {
            return Err(
                "recurse samples violate 4 B resolution or monotonicity"
                    .to_string(),
            );
        }
    }
    let rec_pts: Vec<Point2D> = artifact
        .recurse_samples
        .iter()
        .map(|r| (f64::from(r.depth), f64::from(r.stack_peak)))
        .collect();
    if linear_r_squared(&rec_pts) < 0.999 {
        return Err("recurse peak stack fit R^2 < 0.999".to_string());
    }
    Ok(())
}

fn validate_artifact_table_a_bounds(
    artifact: &HardwareGateArtifact,
) -> SessionResult<()> {
    validate_spin_and_recurse_bounds(artifact)?;

    if artifact.spin_unmasked_samples.len() != artifact.spin_samples.len() {
        return Err("spin_unmasked sample count mismatch".to_string());
    }
    let spin_pts: Vec<Point2D> = artifact
        .spin_samples
        .iter()
        .filter_map(|s| {
            u32::try_from(s.cycles)
                .ok()
                .map(|c| (f64::from(s.iters), f64::from(c)))
        })
        .collect();
    let (slope, intercept) = linear_fit(&spin_pts)
        .ok_or_else(|| "cannot fit masked spin cycle baseline".to_string())?;
    for (masked, unmasked) in artifact
        .spin_samples
        .iter()
        .zip(artifact.spin_unmasked_samples.iter())
    {
        let cycles_exceeded = if unmasked.iters == masked.iters {
            unmasked.cycles > masked.cycles
        } else {
            let unmasked_cyc =
                u32::try_from(unmasked.cycles).map_err(|_| {
                    "unmasked spin cycles exceed 32-bit counter range"
                        .to_string()
                })?;
            f64::from(unmasked_cyc)
                > slope.mul_add(f64::from(unmasked.iters), intercept)
        };
        if !cycles_exceeded || unmasked.stack_peak <= masked.stack_peak {
            return Err(
                "unmasked spin did not exceed masked spin cycles/stack"
                    .to_string(),
            );
        }
    }

    if !artifact.setting_echo_ok || !artifact.type_mismatch_rejected {
        return Err(
            "setting mutation echo or type-mismatch check failed".to_string()
        );
    }
    if !artifact.fault_verdicts.panic_captured
        || !artifact.fault_verdicts.exception_captured
    {
        return Err("diagnostic panic or exception capture failed".to_string());
    }
    if artifact.stream_sequence_gaps != 0
        || (artifact.stream_records > 0 && artifact.stream_records < 1_000_000)
    {
        return Err(std::format!(
            "stream check failed: records={}, gaps={}",
            artifact.stream_records,
            artifact.stream_sequence_gaps
        ));
    }

    Ok(())
}

fn write_spin_array(s: &mut String, key: &str, samples: &[SpinSample]) {
    let _ = write!(s, "  \"{key}\": [");
    for (i, sp) in samples.iter().enumerate() {
        if i > 0 {
            let _ = write!(s, ", ");
        }
        let _ = write!(
            s,
            "{{\"iters\": {}, \"cycles\": {}, \"time_ns\": {}, \"stack_peak\": {}}}",
            sp.iters, sp.cycles, sp.time_ns, sp.stack_peak
        );
    }
    let _ = writeln!(s, "],");
}

/// Serializes a [`HardwareGateArtifact`] to pretty-printed JSON.
#[must_use]
pub fn format_hardware_artifact_json(a: &HardwareGateArtifact) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "{{");
    let _ = writeln!(
        s,
        "  \"firmware_bin_sha256\": \"{}\",",
        a.firmware_bin_sha256
    );
    let _ = writeln!(s, "  \"toolchain_sha256\": \"{}\",", a.toolchain_sha256);
    let _ = writeln!(s, "  \"lockfile_sha256\": \"{}\",", a.lockfile_sha256);
    let _ = writeln!(s, "  \"board_id\": {},", a.board_id);
    let _ = writeln!(s, "  \"core_clock_hz\": {},", a.core_clock_hz);
    let _ = writeln!(s, "  \"fpu_flags\": {},", a.fpu_flags);
    let _ =
        writeln!(s, "  \"suite0_golden_match\": {},", a.suite0_golden_match);
    let _ = writeln!(
        s,
        "  \"discovery_record_count\": {},",
        a.discovery_record_count
    );
    let _ =
        writeln!(s, "  \"discovery_elapsed_ns\": {},", a.discovery_elapsed_ns);
    let _ = writeln!(s, "  \"tare_cycles\": {},", a.tare_cycles);
    let _ = writeln!(s, "  \"tare_time_ns\": {},", a.tare_time_ns);
    write_spin_array(&mut s, "spin_samples", &a.spin_samples);
    write_spin_array(&mut s, "spin_unmasked_samples", &a.spin_unmasked_samples);

    let _ = write!(s, "  \"recurse_samples\": [");
    for (i, rc) in a.recurse_samples.iter().enumerate() {
        if i > 0 {
            let _ = write!(s, ", ");
        }
        let _ = write!(
            s,
            "{{\"depth\": {}, \"stack_peak\": {}}}",
            rc.depth, rc.stack_peak
        );
    }
    let _ = writeln!(s, "],");
    let _ = writeln!(s, "  \"setting_echo_ok\": {},", a.setting_echo_ok);
    let _ = writeln!(
        s,
        "  \"type_mismatch_rejected\": {},",
        a.type_mismatch_rejected
    );
    let _ = writeln!(
        s,
        "  \"panic_captured\": {},",
        a.fault_verdicts.panic_captured
    );
    let _ = writeln!(
        s,
        "  \"exception_captured\": {},",
        a.fault_verdicts.exception_captured
    );
    let _ = writeln!(s, "  \"stream_records\": {},", a.stream_records);
    let _ =
        writeln!(s, "  \"stream_sequence_gaps\": {}", a.stream_sequence_gaps);
    let _ = write!(s, "}}");
    s
}

fn extract_json_str<'a>(raw: &'a str, key: &str) -> SessionResult<&'a str> {
    let pat = std::format!("\"{key}\"");
    let pos = raw
        .find(&pat)
        .ok_or_else(|| std::format!("missing key {pat}"))?;
    let after_key = raw.get(pos.saturating_add(pat.len())..).unwrap_or("");
    let colon = after_key
        .find(':')
        .ok_or_else(|| std::format!("missing ':' after {pat}"))?;
    let rest = after_key
        .get(colon.saturating_add(1)..)
        .unwrap_or("")
        .trim_start();
    let rest = rest
        .strip_prefix('"')
        .ok_or_else(|| std::format!("expected string for {pat}"))?;
    let end = rest
        .find('"')
        .ok_or_else(|| std::format!("unterminated string for {pat}"))?;
    Ok(rest.get(..end).unwrap_or(""))
}

fn extract_json_token<'a>(raw: &'a str, key: &str) -> SessionResult<&'a str> {
    let pat = std::format!("\"{key}\"");
    let pos = raw
        .find(&pat)
        .ok_or_else(|| std::format!("missing key {pat}"))?;
    let after_key = raw.get(pos.saturating_add(pat.len())..).unwrap_or("");
    let colon = after_key
        .find(':')
        .ok_or_else(|| std::format!("missing ':' after {pat}"))?;
    let rest = after_key
        .get(colon.saturating_add(1)..)
        .unwrap_or("")
        .trim_start();
    let end = rest.find([',', '}', ']', '\n', '\r']).unwrap_or(rest.len());
    Ok(rest.get(..end).unwrap_or("").trim())
}

/// Parses the scalar JSON value stored under `key`.
fn parse_json_field<T>(raw: &str, key: &str) -> SessionResult<T>
where
    T: core::str::FromStr,
    T::Err: core::fmt::Display,
{
    extract_json_token(raw, key)?
        .parse()
        .map_err(|e: T::Err| e.to_string())
}

fn extract_json_array<'a>(raw: &'a str, key: &str) -> SessionResult<&'a str> {
    let pat = std::format!("\"{key}\"");
    let pos = raw
        .find(&pat)
        .ok_or_else(|| std::format!("missing key {pat}"))?;
    let after_key = raw.get(pos.saturating_add(pat.len())..).unwrap_or("");
    let open = after_key
        .find('[')
        .ok_or_else(|| std::format!("missing '[' for {pat}"))?;
    let inside = after_key.get(open.saturating_add(1)..).unwrap_or("");
    let close = inside
        .find(']')
        .ok_or_else(|| std::format!("missing ']' for {pat}"))?;
    Ok(inside.get(..close).unwrap_or(""))
}

fn parse_spin_samples(raw: &str, key: &str) -> SessionResult<SpinList> {
    let arr = extract_json_array(raw, key)?;
    let mut out = Vec::new();
    for item in arr.split('}') {
        let trimmed = item.trim().trim_start_matches(',').trim();
        if trimmed.is_empty() {
            continue;
        }
        let iters = extract_json_token(trimmed, "iters")?
            .parse::<u32>()
            .map_err(|e| e.to_string())?;
        let cycles = extract_json_token(trimmed, "cycles")?
            .parse::<u64>()
            .map_err(|e| e.to_string())?;
        let time_ns = extract_json_token(trimmed, "time_ns")?
            .parse::<u64>()
            .map_err(|e| e.to_string())?;
        let stack_peak = extract_json_token(trimmed, "stack_peak")?
            .parse::<u32>()
            .map_err(|e| e.to_string())?;
        out.push(SpinSample {
            cycles,
            iters,
            stack_peak,
            time_ns,
        });
    }
    Ok(out)
}

fn parse_recurse_samples(raw: &str, key: &str) -> SessionResult<RecurseList> {
    let arr = extract_json_array(raw, key)?;
    let mut out = Vec::new();
    for item in arr.split('}') {
        let trimmed = item.trim().trim_start_matches(',').trim();
        if trimmed.is_empty() {
            continue;
        }
        let depth = extract_json_token(trimmed, "depth")?
            .parse::<u32>()
            .map_err(|e| e.to_string())?;
        let stack_peak = extract_json_token(trimmed, "stack_peak")?
            .parse::<u32>()
            .map_err(|e| e.to_string())?;
        out.push(RecurseSample { depth, stack_peak });
    }
    Ok(out)
}

/// Parses a [`HardwareGateArtifact`] from JSON text.
///
/// # Errors
/// Returns an error string if the JSON is malformed or missing required fields.
pub fn parse_hardware_artifact_json(
    raw: &str,
) -> SessionResult<HardwareGateArtifact> {
    let panic_captured = parse_json_field(raw, "panic_captured")?;
    let exception_captured = parse_json_field(raw, "exception_captured")?;

    Ok(HardwareGateArtifact {
        firmware_bin_sha256: extract_json_str(raw, "firmware_bin_sha256")?
            .to_string(),
        toolchain_sha256: extract_json_str(raw, "toolchain_sha256")?
            .to_string(),
        lockfile_sha256: extract_json_str(raw, "lockfile_sha256")?.to_string(),
        board_id: parse_json_field(raw, "board_id")?,
        core_clock_hz: parse_json_field(raw, "core_clock_hz")?,
        fpu_flags: parse_json_field(raw, "fpu_flags")?,
        suite0_golden_match: parse_json_field(raw, "suite0_golden_match")?,
        discovery_record_count: parse_json_field(
            raw,
            "discovery_record_count",
        )?,
        discovery_elapsed_ns: parse_json_field(raw, "discovery_elapsed_ns")?,
        tare_cycles: parse_json_field(raw, "tare_cycles")?,
        tare_time_ns: parse_json_field(raw, "tare_time_ns")?,
        spin_samples: parse_spin_samples(raw, "spin_samples")?,
        spin_unmasked_samples: parse_spin_samples(
            raw,
            "spin_unmasked_samples",
        )?,
        recurse_samples: parse_recurse_samples(raw, "recurse_samples")?,
        setting_echo_ok: parse_json_field(raw, "setting_echo_ok")?,
        type_mismatch_rejected: parse_json_field(
            raw,
            "type_mismatch_rejected",
        )?,
        fault_verdicts: FaultVerdicts {
            exception_captured,
            panic_captured,
        },
        stream_records: parse_json_field(raw, "stream_records")?,
        stream_sequence_gaps: parse_json_field(raw, "stream_sequence_gaps")?,
    })
}

/// Decodes one framed `postcard` telemetry payload into an [`OwnedFrame`].
///
/// # Errors
/// Returns an error string if `postcard` deserialization fails.
pub fn decode_owned_frame(payload: &[u8]) -> SessionResult<OwnedFrame> {
    let t: Telemetry<'_> = postcard::from_bytes(payload)
        .map_err(|e| std::format!("postcard telemetry decode error: {e}"))?;
    Ok(match t {
        Telemetry::ConstantInfo(c) => OwnedFrame::Constant {
            name: c.name.to_string(),
            suite_id: c.suite_id,
            value: c.value,
        },
        Telemetry::DiscoveryComplete => OwnedFrame::DiscoveryComplete,
        Telemetry::Log(l) => OwnedFrame::Log(l.payload.to_string()),
        Telemetry::MetricReport(m) => OwnedFrame::Metric(m),
        Telemetry::SettingInfo(s) => OwnedFrame::Setting {
            name: s.name.to_string(),
            setting_id: s.setting_id,
            suite_id: s.suite_id,
            value: s.value,
        },
        Telemetry::SuiteInfo(s) => OwnedFrame::Suite {
            constant_count: s.constant_count,
            name: s.name.to_string(),
            setting_count: s.setting_count,
            suite_id: s.suite_id,
            test_count: s.test_count,
        },
        Telemetry::TargetInfo {
            board_id,
            core_clock_hz,
            fpu_flags,
            protocol_version,
        } => OwnedFrame::TargetInfo {
            board_id,
            core_clock_hz,
            fpu_flags,
            protocol_version,
        },
        Telemetry::TargetPanic(p) => OwnedFrame::Panic(p.message.to_string()),
        Telemetry::TestInfo(ti) => OwnedFrame::Test {
            name: ti.name.to_string(),
            suite_id: ti.suite_id,
            test_id: ti.test_id,
        },
        Telemetry::TestStateChange(sc) => OwnedFrame::TestState {
            state: sc.state,
            suite_id: sc.suite_id,
            test_id: sc.test_id,
        },
    })
}

/// Spawns a background reader thread forwarding bytes from `stream` into an
/// `mpsc::Receiver<u8>` so host reads can enforce wall-clock timeouts.
#[must_use]
pub fn spawn_byte_reader(
    mut stream: impl Read + Send + 'static,
) -> Receiver<u8> {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let mut buf = [0u8; 64];
        while let Ok(n) = stream.read(&mut buf) {
            if n == 0 {
                break;
            }
            for &b in buf.get(..n).unwrap_or(&[]) {
                if tx.send(b).is_err() {
                    return;
                }
            }
        }
    });
    rx
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    const TEENSY41_BOARD: BoardInfo = BoardInfo {
        board_id: 0x0401,
        core_clock_hz: 600_000_000,
        fpu_flags: 0b11,
    };

    const SAMPLE_DIGESTS: ExpectedDigests<'static> = ExpectedDigests {
        firmware: "aaaa1111",
        lockfile: "cccc3333",
        toolchain: "bbbb2222",
    };

    fn valid_sample_artifact() -> HardwareGateArtifact {
        HardwareGateArtifact {
            board_id: 0x0401,
            core_clock_hz: 600_000_000,
            discovery_elapsed_ns: 45_000_000,
            discovery_record_count: 256,
            fault_verdicts: FaultVerdicts {
                exception_captured: true,
                panic_captured: true,
            },
            firmware_bin_sha256: "aaaa1111".to_string(),
            fpu_flags: 0b11,
            lockfile_sha256: "cccc3333".to_string(),
            recurse_samples: std::vec![
                RecurseSample {
                    depth: 4,
                    stack_peak: 128
                },
                RecurseSample {
                    depth: 8,
                    stack_peak: 256
                },
                RecurseSample {
                    depth: 16,
                    stack_peak: 512
                },
            ],
            setting_echo_ok: true,
            spin_samples: std::vec![
                SpinSample {
                    iters: 1_000,
                    cycles: 4_012,
                    time_ns: 6_686,
                    stack_peak: 16
                },
                SpinSample {
                    iters: 10_000,
                    cycles: 40_012,
                    time_ns: 66_686,
                    stack_peak: 16
                },
                SpinSample {
                    iters: 50_000,
                    cycles: 200_012,
                    time_ns: 333_353,
                    stack_peak: 16
                },
            ],
            spin_unmasked_samples: std::vec![
                SpinSample {
                    iters: 1_000,
                    cycles: 4_250,
                    time_ns: 7_083,
                    stack_peak: 80
                },
                SpinSample {
                    iters: 10_000,
                    cycles: 41_200,
                    time_ns: 68_666,
                    stack_peak: 80
                },
                SpinSample {
                    iters: 50_000,
                    cycles: 204_500,
                    time_ns: 340_833,
                    stack_peak: 80
                },
            ],
            stream_records: 1_000_000,
            stream_sequence_gaps: 0,
            suite0_golden_match: true,
            tare_cycles: 12,
            tare_time_ns: 20,
            toolchain_sha256: "bbbb2222".to_string(),
            type_mismatch_rejected: true,
        }
    }

    fn temp_artifact_path(tag: &str) -> PathBuf {
        std::env::temp_dir().join(std::format!(
            "ets_teensy4_{tag}_{}.json",
            std::process::id()
        ))
    }

    #[test]
    fn test_sha256_known_answers() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            ),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn test_gate_fails_on_missing_artifact() {
        let missing = PathBuf::from(
            "/nonexistent/examples/teensy4/results/teensy41-ets.json",
        );
        let res = validate_hardware_gate_artifact(
            &missing,
            SAMPLE_DIGESTS,
            TEENSY41_BOARD,
        );
        assert!(res.is_err());
        assert!(res.unwrap_err().contains("missing or unreadable"));
    }

    #[test]
    fn test_gate_fails_on_binary_digest_mismatch() {
        let path = temp_artifact_path("digest");
        let artifact = valid_sample_artifact();
        fs::write(&path, format_hardware_artifact_json(&artifact)).unwrap();

        assert!(
            validate_hardware_gate_artifact(
                &path,
                SAMPLE_DIGESTS,
                TEENSY41_BOARD,
            )
            .is_ok()
        );

        let fw_err = validate_hardware_gate_artifact(
            &path,
            ExpectedDigests {
                firmware: "wrong_fw_sha",
                ..SAMPLE_DIGESTS
            },
            TEENSY41_BOARD,
        )
        .unwrap_err();
        assert!(fw_err.contains("firmware_bin_sha256 mismatch"));

        let tc_err = validate_hardware_gate_artifact(
            &path,
            ExpectedDigests {
                toolchain: "wrong_tc_sha",
                ..SAMPLE_DIGESTS
            },
            TEENSY41_BOARD,
        )
        .unwrap_err();
        assert!(tc_err.contains("toolchain_sha256 mismatch"));

        let lf_err = validate_hardware_gate_artifact(
            &path,
            ExpectedDigests {
                lockfile: "wrong_lf_sha",
                ..SAMPLE_DIGESTS
            },
            TEENSY41_BOARD,
        )
        .unwrap_err();
        assert!(lf_err.contains("lockfile_sha256 mismatch"));

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn test_gate_fails_on_table_a_bound_violation() {
        let path = temp_artifact_path("bounds");

        // 1. Non-linear spin cycles (R^2 < 0.999)
        let mut bad_spin = valid_sample_artifact();
        if let Some(sample) = bad_spin.spin_samples.get_mut(1) {
            sample.cycles = 500;
        }
        fs::write(&path, format_hardware_artifact_json(&bad_spin)).unwrap();
        assert!(
            validate_hardware_gate_artifact(
                &path,
                SAMPLE_DIGESTS,
                TEENSY41_BOARD,
            )
            .is_err()
        );

        // 2. Non-4B stack resolution in recurse
        let mut bad_stack = valid_sample_artifact();
        if let Some(sample) = bad_stack.recurse_samples.get_mut(1) {
            sample.stack_peak = 255;
        }
        fs::write(&path, format_hardware_artifact_json(&bad_stack)).unwrap();
        assert!(
            validate_hardware_gate_artifact(
                &path,
                SAMPLE_DIGESTS,
                TEENSY41_BOARD,
            )
            .is_err()
        );

        // 3. Discovery exceeding Table C link budget
        let mut bad_disc = valid_sample_artifact();
        bad_disc.discovery_elapsed_ns = TABLE_C_USB_FS_256_DISCOVERY_MAX_NS + 1;
        fs::write(&path, format_hardware_artifact_json(&bad_disc)).unwrap();
        assert!(
            validate_hardware_gate_artifact(
                &path,
                SAMPLE_DIGESTS,
                TEENSY41_BOARD,
            )
            .is_err()
        );

        let _ = fs::remove_file(&path);
    }
}
