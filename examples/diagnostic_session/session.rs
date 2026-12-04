//! Host-side diagnostic session and hardware gate artifact verification.
//!
//! # Description
//!
//! This module provides the host-side building blocks for communicating with a
//! target [`Server`](control_rs_ets::server::Server) over any bidirectional byte stream,
//! verifying the `DIAGNOSTIC_SUITE` discovery stream, and validating committed
//! [`HardwareGateArtifact`] records against §7 Table A bounds.

use core::fmt::Write as _;
use std::fs;
use std::io::{Read, Write};
use std::path::Path;
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::{Duration, Instant};

use control_rs_ets::TestInfo;
use control_rs_ets::comms::{
    Command, FrameEncoder, FrameReader, MAX_FRAME_SIZE, MetricReport,
    PROTOCOL_VERSION, Telemetry, TestState,
};
use control_rs_ets::server::{BoardInfo, DIAGNOSTIC_SUITE};
use control_rs_ets::settings::SettingValue;
use serde::{Deserialize, Serialize};

/// Masked `spin` runs per sweep point, used to report spread.
const MASKED_RUNS_PER_POINT: usize = 3;

/// Masked `spin` durations in microseconds: 5, 25, 50, 75 and 90 % of the
/// 1 ms time-base period.
const MASKED_SPIN_US: [u64; 5] = [50, 250, 500, 750, 900];

/// Maximum allowed masked `spin` slope increase (`1.0%`, §7 Table A).
const MAX_SPIN_REGRESSION_PCT: f64 = 1.0;

/// Maximum allowed `spin_unmasked` rate increase (`5.0%`, §7 Table A).
const MAX_SPIN_UNMASKED_REGRESSION_PCT: f64 = 5.0;

/// Maximum allowed stack watermark growth in bytes (§7 Table A).
const MAX_STACK_GROWTH_BYTES: u32 = 0;

/// Maximum allowed masked `tare` cycle increase (§7 Table A).
const MAX_TARE_CYCLE_DELTA: u64 = 2;

/// `recurse` depths swept for the per-frame stack fit.
const RECURSE_DEPTHS: [u32; 3] = [4, 8, 16];

/// `spin` iteration count of the probe that derives cycles per iteration.
const SPIN_PROBE_ITERS: u32 = 1_000;

/// USB FS discovery link budget for 256 maximum-size records in nanoseconds
/// (`0.109 s` = `109_000_000 ns`, Table C).
pub const TABLE_C_USB_FS_256_DISCOVERY_MAX_NS: u64 = 109_000_000;

/// Nominal time-base period `T_tick` in nanoseconds (1 ms, Table A).
const T_TICK_NS: u64 = 1_000_000;

/// Unmasked `spin_unmasked` durations in microseconds (10, 50 and 200 ms).
const UNMASKED_SPIN_US: [u64; 3] = [10_000, 50_000, 200_000];

/// Owned `postcard` payload bytes.
pub type ByteBuf = Vec<u8>;

/// Setting echo verdict paired with the measured `spin` sample.
type EchoedSpin = (bool, SpinSample);

/// Decoded telemetry frames in arrival order.
pub type FrameList<'a> = Vec<Telemetry<'a>>;

/// Ordinary least-squares `(slope, intercept, r_squared)`.
type LineFit = (f64, f64, f64);

/// Raw `postcard` telemetry payloads in arrival order.
pub type PayloadList = Vec<ByteBuf>;

/// Two-dimensional `(x, y)` regression point.
type Point2D = (f64, f64);

/// Result alias for host session and gate verification routines.
pub type SessionResult<T> = Result<T, String>;

/// Reported target board and suite-0 case count.
pub type Suite0Discovery = (BoardInfo, u16);

/// Transport-agnostic host diagnostic session driving any ETS server over a
/// bidirectional byte stream (`Read + Write`).
pub struct DiagnosticSession<W> {
    /// Raw `postcard` telemetry payloads in arrival order.
    payloads: PayloadList,
    reader: FrameReader,
    rx: Receiver<u8>,
    timeout: Duration,
    writer: W,
}

/// Measurements gathered by [`DiagnosticSession::run_diagnostic_sweep`].
///
/// Fields marked `serde(skip)` stay in the host report and are not recorded
/// in the artifact.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagnosticSweep {
    /// Target board identifier reported in `TargetInfo`.
    pub board_id: u16,
    /// Core clock frequency in Hz reported in `TargetInfo`.
    pub core_clock_hz: u32,
    /// Elapsed discovery duration in nanoseconds.
    pub discovery_elapsed_ns: u64,
    /// Number of discovery records received.
    pub discovery_record_count: usize,
    /// FPU capability flags reported in `TargetInfo`.
    pub fpu_flags: u8,
    /// Measured `recurse` stack peak samples.
    pub recurse_samples: Vec<RecurseSample>,
    /// Whether `SetSetting` echoed the mutated values accurately.
    pub setting_echo_ok: bool,
    /// Masked `spin` probe that derives the sweep iteration counts.
    #[serde(skip)]
    pub spin_probe: SpinSample,
    /// Measured masked `spin` samples (5 tick fractions, 3 runs each).
    pub spin_samples: Vec<SpinSample>,
    /// Measured unmasked `spin_unmasked` samples (10, 50 and 200 ms).
    pub spin_unmasked_samples: Vec<SpinSample>,
    /// Number of executable cases exposed by suite 0 (`6` when `diagnostics-fault` is enabled).
    #[serde(skip)]
    pub suite0_test_count: u16,
    /// Measured masked `tare` baseline in cycles.
    pub tare_cycles: u64,
    /// Measured masked `tare` peak stack in bytes.
    #[serde(skip)]
    pub tare_stack_peak: u32,
    /// Measured masked `tare` baseline in nanoseconds.
    pub tare_time_ns: u64,
    /// Whether a mismatched `SettingValue` type was rejected cleanly.
    pub type_mismatch_rejected: bool,
}

/// Lowercase hex SHA-256 digests that pin an artifact to target firmware
/// sources, host runner sources, and the target lockfile.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Digests {
    /// Digest of the target firmware crates and `examples/teensy4` sources.
    #[serde(rename = "firmware_sha256")]
    pub firmware: String,
    /// Digest of the `examples/diagnostic_session` host runner sources.
    #[serde(rename = "host_runner_sha256")]
    pub host_runner: String,
    /// Digest of `examples/teensy4/Cargo.lock`.
    #[serde(rename = "lockfile_sha256")]
    pub lockfile: String,
}

/// Fault injection verdicts recorded during the hardware diagnostic session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FaultVerdicts {
    /// Whether the `exception` diagnostic fault case transmitted `Failed` and `TargetPanic`.
    pub exception_captured: bool,
    /// Whether the `panic` diagnostic fault case transmitted `Failed` and `TargetPanic`.
    pub panic_captured: bool,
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
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareGateArtifact {
    /// Build digests.
    #[serde(flatten)]
    pub digests: Digests,
    /// Fault injection capture verdicts.
    #[serde(flatten)]
    pub fault_verdicts: FaultVerdicts,
    /// Recorded diagnostic sweep.
    #[serde(flatten)]
    pub sweep: DiagnosticSweep,
}

/// Recorded stack high-watermark sample from a `recurse` diagnostic calibration run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecurseSample {
    /// Configured `recurse_depth` frame count.
    pub depth: u32,
    /// Measured peak stack consumption in bytes.
    pub stack_peak: u32,
}

/// Recorded metric sample from a `spin` or `spin_unmasked` diagnostic calibration run.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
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

/// Masked `spin` cycle baseline $\hat{c}(N) = \alpha N + \beta$ and masked peak
/// stack, fitted from raw sweep samples.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpinSweepFit {
    /// Fitted cycles per iteration.
    pub alpha: f64,
    /// Fitted fixed cycle overhead.
    pub beta: f64,
    /// Largest masked `spin` peak stack in bytes.
    pub masked_stack_peak: u32,
    /// Coefficient of determination of the masked fit.
    pub r_squared: f64,
}

impl<W: Write> DiagnosticSession<W> {
    /// Creates a new transport-agnostic session from an incoming byte channel
    /// and an outgoing `Write` sink.
    #[must_use]
    pub const fn new(rx: Receiver<u8>, writer: W, timeout: Duration) -> Self {
        Self {
            payloads: Vec::new(),
            reader: FrameReader::new(),
            rx,
            timeout,
            writer,
        }
    }

    fn collect_spin_and_recurse(
        &mut self,
        sweep: &mut DiagnosticSweep,
    ) -> SessionResult<()> {
        let (mut echo_ok, probe) = self.run_spin(1, SPIN_PROBE_ITERS)?;
        let core_clock_hz = sweep.core_clock_hz;

        // Masked points stay inside one time-base period, so no tick
        // interrupt is pending long enough to be lost.
        for duration_us in MASKED_SPIN_US {
            let iters =
                spin_iters_for(duration_us, core_clock_hz, probe.cycles)?;
            for _ in 0..MASKED_RUNS_PER_POINT {
                let (ok, sample) = self.run_spin(1, iters)?;
                echo_ok &= ok;
                sweep.spin_samples.push(sample);
            }
        }

        // Unmasked points span at least 10 time-base periods so periodic
        // interrupts preempt every run.
        for duration_us in UNMASKED_SPIN_US {
            let iters =
                spin_iters_for(duration_us, core_clock_hz, probe.cycles)?;
            let (ok, sample) = self.run_spin(2, iters)?;
            echo_ok &= ok;
            sweep.spin_unmasked_samples.push(sample);
        }

        for depth in RECURSE_DEPTHS {
            echo_ok &= self.set_u32_setting(0, 1, depth)?;
            let rec = self.run_profiled_case(0, 3)?;
            sweep.recurse_samples.push(RecurseSample {
                depth,
                stack_peak: rec.stack_peak,
            });
        }
        sweep.setting_echo_ok = echo_ok;
        sweep.spin_probe = probe;
        Ok(())
    }

    /// Consumes the session and returns the captured telemetry payloads.
    #[must_use]
    pub fn into_payloads(self) -> PayloadList {
        self.payloads
    }

    /// Receives bytes until one complete frame arrives, stores its payload and
    /// returns its index.
    fn next_payload(&mut self, start: Instant) -> SessionResult<usize> {
        loop {
            let byte = self
                .rx
                .recv_timeout(self.timeout.saturating_sub(start.elapsed()))
                .map_err(|_| {
                    "timed out or disconnected before the expected frame"
                        .to_string()
                })?;
            if let Some(payload) = self.reader.handle_byte(byte) {
                self.payloads.push(payload.to_vec());
                return Ok(self.payloads.len().saturating_sub(1));
            }
        }
    }

    /// Reads incoming frames until `pick` returns `Some`, failing on timeout or
    /// unexpected target panic.
    ///
    /// # Errors
    /// Returns an error on timeout, EOF, decode failure, or target panic.
    pub fn read_until<T, F>(&mut self, pick: F) -> SessionResult<T>
    where
        F: Fn(&Telemetry<'_>) -> Option<T>,
    {
        let start = Instant::now();
        loop {
            let idx = self.next_payload(start)?;
            let frame =
                decode(self.payloads.get(idx).map_or(&[], Vec::as_slice))?;
            if let Telemetry::TargetPanic(p) = &frame {
                return Err(format!("target panicked: {}", p.message));
            }
            if let Some(value) = pick(&frame) {
                return Ok(value);
            }
        }
    }

    /// Executes the full built-in `DIAGNOSTIC_SUITE` (`suite_id = 0`) sweep
    /// against any connected ETS target.
    ///
    /// # Errors
    /// Returns an error if discovery, suite-0 verification, or any
    /// diagnostic command fails.
    pub fn run_diagnostic_sweep(&mut self) -> SessionResult<DiagnosticSweep> {
        let disc_start = Instant::now();
        self.send_command(&Command::ListSuites)?;
        self.read_until(|t| {
            matches!(t, Telemetry::DiscoveryComplete).then_some(())
        })?;
        let discovery_elapsed_ns =
            u64::try_from(disc_start.elapsed().as_nanos()).unwrap_or(u64::MAX);

        let frames = decode_all(&self.payloads)?;
        let (board, suite0_test_count) =
            verify_golden_suite0_discovery(&frames)?;
        let initial_spin_iters = frames
            .iter()
            .find_map(|t| match t {
                Telemetry::SettingInfo(s)
                    if s.suite_id == 0 && s.setting_id == 0 =>
                {
                    Some(s.value)
                }
                _ => None,
            })
            .unwrap_or(SettingValue::U32(10_000));
        let mut sweep = DiagnosticSweep {
            board_id: board.board_id,
            core_clock_hz: board.core_clock_hz,
            discovery_elapsed_ns,
            discovery_record_count: frames.len(),
            fpu_flags: board.fpu_flags,
            suite0_test_count,
            ..DiagnosticSweep::default()
        };

        let tare = self.run_profiled_case(0, 0)?;
        sweep.tare_cycles = tare.cycles;
        sweep.tare_stack_peak = tare.stack_peak;
        sweep.tare_time_ns = tare.time_ns;
        sweep.type_mismatch_rejected =
            self.verify_type_mismatch(initial_spin_iters)?;
        self.collect_spin_and_recurse(&mut sweep)?;
        Ok(sweep)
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
            let idx = self.next_payload(start)?;
            match decode(self.payloads.get(idx).map_or(&[], Vec::as_slice))? {
                Telemetry::TestStateChange(sc)
                    if matches!(sc.state, TestState::Failed)
                        && sc.suite_id == suite_id
                        && sc.test_id == test_id =>
                {
                    failed_seen = true;
                }
                Telemetry::TargetPanic(_) => break,
                _ => {}
            }
        }
        let _ = self.send_command(&Command::TryReset);
        Ok(failed_seen)
    }

    fn run_profiled_case(
        &mut self,
        suite_id: u16,
        test_id: u16,
    ) -> SessionResult<MetricReport> {
        self.send_command(&Command::RunExecutable { suite_id, test_id })?;
        self.read_until(|t| match t {
            Telemetry::MetricReport(m) => Some(m.clone()),
            _ => None,
        })
    }

    /// Sets `spin_iters` and runs one `spin` (`test_id = 1`) or
    /// `spin_unmasked` (`test_id = 2`) case, returning whether the setting
    /// echo matched and the measured sample.
    fn run_spin(
        &mut self,
        test_id: u16,
        iters: u32,
    ) -> SessionResult<EchoedSpin> {
        let echo_ok = self.set_u32_setting(0, 0, iters)?;
        let m = self.run_profiled_case(0, test_id)?;
        let sample = SpinSample {
            cycles: m.cycles,
            iters,
            stack_peak: m.stack_peak,
            time_ns: m.time_ns,
        };
        Ok((echo_ok, sample))
    }

    /// Encodes and transmits one [`Command`] frame to the target.
    ///
    /// # Errors
    /// Returns an error if encoding or writing to the transport fails.
    pub fn send_command(&mut self, cmd: &Command) -> SessionResult<()> {
        let mut buf = [0u8; MAX_FRAME_SIZE];
        let len = FrameEncoder::frame_command(cmd, &mut buf)
            .map_err(|e| format!("failed to encode command: {e}"))?;
        self.writer
            .write_all(buf.get(..len).unwrap_or(&[]))
            .and_then(|()| self.writer.flush())
            .map_err(|e| format!("failed to write command to target: {e}"))
    }

    fn set_u32_setting(
        &mut self,
        suite_id: u16,
        setting_id: u16,
        value: u32,
    ) -> SessionResult<bool> {
        let value = SettingValue::U32(value);
        self.send_command(&Command::SetSetting {
            suite_id,
            setting_id,
            value,
        })?;
        self.read_until(|t| match t {
            Telemetry::SettingInfo(s) => Some(
                s.suite_id == suite_id
                    && s.setting_id == setting_id
                    && s.value == value,
            ),
            _ => None,
        })
    }

    /// Sends a mismatched `Bool` to `spin_iters` and reports whether the
    /// target logged a rejection and echoed the unchanged value.
    fn verify_type_mismatch(
        &mut self,
        expected: SettingValue,
    ) -> SessionResult<bool> {
        self.send_command(&Command::SetSetting {
            suite_id: 0,
            setting_id: 0,
            value: SettingValue::Bool(true),
        })?;
        self.read_until(|t| matches!(t, Telemetry::Log(_)).then_some(()))?;
        self.read_until(|t| match t {
            Telemetry::SettingInfo(s) => Some(
                s.suite_id == 0 && s.setting_id == 0 && s.value == expected,
            ),
            _ => None,
        })
    }

    /// Waits for a single readiness byte (for example `b'\n'` from QEMU UART).
    ///
    /// # Errors
    /// Returns an error if the byte stream closes or times out first.
    pub fn wait_for_byte(&self, target_byte: u8) -> SessionResult<()> {
        let start = Instant::now();
        loop {
            let b = self
                .rx
                .recv_timeout(self.timeout.saturating_sub(start.elapsed()))
                .map_err(|_| {
                    "target exited or timed out before emitting readiness byte"
                        .to_string()
                })?;
            if b == target_byte {
                return Ok(());
            }
        }
    }
}

impl SpinSweepFit {
    /// Cycles measured at `iters` above the fitted masked baseline.
    #[must_use]
    pub fn excess(&self, iters: u32, cycles: u32) -> f64 {
        f64::from(cycles) - self.alpha.mul_add(f64::from(iters), self.beta)
    }
}

/// Decodes one framed `postcard` telemetry payload.
fn decode(payload: &[u8]) -> SessionResult<Telemetry<'_>> {
    postcard::from_bytes(payload)
        .map_err(|e| format!("postcard telemetry decode error: {e}"))
}

/// Decodes every captured telemetry payload in arrival order.
///
/// # Errors
/// Returns an error string if any payload fails to decode.
pub fn decode_all(payloads: &[ByteBuf]) -> SessionResult<FrameList<'_>> {
    payloads.iter().map(|p| decode(p)).collect()
}

/// Verifies that a decoded discovery stream begins with a `TargetInfo` at
/// [`PROTOCOL_VERSION`] followed by the `DIAGNOSTIC_SUITE` (`suite_id = 0`)
/// records, and returns the reported board and suite-0 case count.
///
/// # Errors
/// Returns an error string if `protocol_version` mismatches or suite 0 records
/// diverge from [`DIAGNOSTIC_SUITE`].
pub fn verify_golden_suite0_discovery(
    frames: &[Telemetry<'_>],
) -> SessionResult<Suite0Discovery> {
    let Some(&Telemetry::TargetInfo {
        board_id,
        core_clock_hz,
        fpu_flags,
        protocol_version,
    }) = frames.first()
    else {
        return Err("missing leading TargetInfo frame".to_string());
    };
    if protocol_version != PROTOCOL_VERSION {
        return Err(format!(
            "protocol version mismatch: expected {PROTOCOL_VERSION}, got {protocol_version}"
        ));
    }

    let suite = &DIAGNOSTIC_SUITE;
    let Some(Telemetry::SuiteInfo(info)) = frames.get(1) else {
        return Err("missing suite 0 SuiteInfo".to_string());
    };
    if info.suite_id != 0
        || info.name != suite.name
        || info.description != suite.description
        || usize::from(info.constant_count) != suite.constants.len()
        || usize::from(info.setting_count) != suite.settings.len()
        || usize::from(info.test_count) < suite.executables.len()
    {
        return Err(
            "suite 0 SuiteInfo does not match DIAGNOSTIC_SUITE".to_string()
        );
    }

    for ((test_id, exec), frame) in
        (0_u16..).zip(suite.executables).zip(frames.iter().skip(2))
    {
        let expected = Telemetry::TestInfo(TestInfo {
            description: exec.description,
            name: exec.name,
            profile: exec.profile,
            suite_id: 0,
            test_id,
        });
        if *frame != expected {
            return Err(format!(
                "suite 0 TestInfo[{test_id}] ('{}') does not match DIAGNOSTIC_SUITE",
                exec.name
            ));
        }
    }

    verify_suite0_settings(frames, info.test_count)?;

    let board = BoardInfo {
        board_id,
        core_clock_hz,
        fpu_flags,
    };
    Ok((board, info.test_count))
}

fn verify_suite0_settings(
    frames: &[Telemetry<'_>],
    test_count: u16,
) -> SessionResult<()> {
    let settings = frames
        .iter()
        .skip(usize::from(test_count).saturating_add(2));
    for ((setting_id, setting), frame) in
        (0_u16..).zip(DIAGNOSTIC_SUITE.settings).zip(settings)
    {
        let matches_setting = matches!(
            frame,
            Telemetry::SettingInfo(s) if s.suite_id == 0
                && s.setting_id == setting_id
                && s.name == setting.name
                && s.description == setting.description
        );
        if !matches_setting {
            return Err(format!(
                "suite 0 SettingInfo[{setting_id}] ('{}') does not match DIAGNOSTIC_SUITE",
                setting.name
            ));
        }
    }

    Ok(())
}

/// Computes ordinary least-squares `(slope, intercept, r_squared)` for
/// `(x, y)` pairs; `r_squared` is `0` when `y` is constant.
fn linear_fit(points: &[Point2D]) -> Option<LineFit> {
    let len_u32 = u32::try_from(points.len()).ok()?;
    if len_u32 < 2 {
        return None;
    }
    let n = f64::from(len_u32);
    let mean_x = points.iter().map(|(x, _)| *x).sum::<f64>() / n;
    let mean_y = points.iter().map(|(_, y)| *y).sum::<f64>() / n;
    let (mut cov, mut var_x, mut var_y) = (0.0_f64, 0.0_f64, 0.0_f64);
    for &(x, y) in points {
        let dx = x - mean_x;
        let dy = y - mean_y;
        cov = dx.mul_add(dy, cov);
        var_x = dx.mul_add(dx, var_x);
        var_y = dy.mul_add(dy, var_y);
    }
    if var_x <= 0.0 {
        return None;
    }
    let slope = cov / var_x;
    let r_squared = if var_y > 0.0 {
        cov.powi(2) / (var_x * var_y)
    } else {
        0.0
    };
    Some((slope, slope.mul_add(-mean_x, mean_y), r_squared))
}

/// Validates a [`HardwareGateArtifact`] JSON file against recomputed
/// SHA-256 digests and all §7 Table A & Table C bounds (`FR-17`).
///
/// # Arguments
/// * `artifact_path` - Path to `examples/teensy4/results/teensy41-ets.json`.
/// * `expected` - Recomputed target firmware, host runner, and lockfile digests.
/// * `expected_board` - Expected target `BoardInfo` (`600_000_000` Hz, `fpu_flags = 0b11`).
///
/// # Returns
/// * `SessionResult<HardwareGateArtifact>` - Parsed and verified artifact, or failure reason.
///
/// # Errors
/// Returns `Err` if the artifact is missing, unreadable or malformed, if a
/// digest mismatches, or if any recorded metric violates its §7 Table A /
/// Table C bound.
pub fn validate_hardware_gate_artifact(
    artifact_path: &Path,
    expected: &Digests,
    expected_board: BoardInfo,
) -> SessionResult<HardwareGateArtifact> {
    let raw = fs::read_to_string(artifact_path).map_err(|e| {
        format!(
            "missing or unreadable hardware artifact '{}': {e}",
            artifact_path.display()
        )
    })?;
    let artifact: HardwareGateArtifact = serde_json::from_str(&raw)
        .map_err(|e| format!("malformed hardware artifact: {e}"))?;
    validate_artifact_digests(&artifact, expected, expected_board)?;
    validate_artifact_bounds(&artifact)?;
    Ok(artifact)
}

fn validate_artifact_bounds(
    artifact: &HardwareGateArtifact,
) -> SessionResult<()> {
    let sweep = &artifact.sweep;
    let fit =
        validate_spin_sweep(&sweep.spin_samples, &sweep.spin_unmasked_samples)?;
    for u in &sweep.spin_unmasked_samples {
        if u.stack_peak <= fit.masked_stack_peak {
            return Err(format!(
                "spin_unmasked stack_peak={} B did not exceed masked stack_peak={} B on shared MSP stack",
                u.stack_peak, fit.masked_stack_peak
            ));
        }
    }

    if sweep.recurse_samples.len() < 3 {
        return Err("fewer than 3 recurse calibration samples".to_string());
    }
    for w in sweep.recurse_samples.windows(2) {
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
    let rec_pts: Vec<Point2D> = sweep
        .recurse_samples
        .iter()
        .map(|r| (f64::from(r.depth), f64::from(r.stack_peak)))
        .collect();
    if linear_fit(&rec_pts).map_or(0.0, |(_, _, r2)| r2) < 0.999 {
        return Err("recurse peak stack fit R^2 < 0.999".to_string());
    }

    if !sweep.setting_echo_ok || !sweep.type_mismatch_rejected {
        return Err(
            "setting mutation echo or type-mismatch check failed".to_string()
        );
    }
    if !artifact.fault_verdicts.panic_captured
        || !artifact.fault_verdicts.exception_captured
    {
        return Err("diagnostic panic or exception capture failed".to_string());
    }
    Ok(())
}

fn validate_artifact_digests(
    artifact: &HardwareGateArtifact,
    expected: &Digests,
    expected_board: BoardInfo,
) -> SessionResult<()> {
    let recorded = &artifact.digests;
    for (key, got, want) in [
        ("firmware_sha256", &recorded.firmware, &expected.firmware),
        (
            "host_runner_sha256",
            &recorded.host_runner,
            &expected.host_runner,
        ),
        ("lockfile_sha256", &recorded.lockfile, &expected.lockfile),
    ] {
        if got != want {
            return Err(format!(
                "{key} mismatch: artifact={got}, recomputed={want}"
            ));
        }
    }

    let sweep = &artifact.sweep;
    if sweep.core_clock_hz != expected_board.core_clock_hz {
        return Err(format!(
            "core_clock_hz mismatch: expected {}, got {}",
            expected_board.core_clock_hz, sweep.core_clock_hz
        ));
    }
    if sweep.fpu_flags != expected_board.fpu_flags {
        return Err(format!(
            "fpu_flags mismatch: expected {}, got {}",
            expected_board.fpu_flags, sweep.fpu_flags
        ));
    }
    let record_count =
        u64::try_from(sweep.discovery_record_count).unwrap_or(u64::MAX);
    let scaled_256_ns = sweep
        .discovery_elapsed_ns
        .saturating_mul(256)
        .checked_div(record_count)
        .unwrap_or(u64::MAX);
    if record_count == 0
        || sweep.discovery_elapsed_ns > TABLE_C_USB_FS_256_DISCOVERY_MAX_NS
        || scaled_256_ns > TABLE_C_USB_FS_256_DISCOVERY_MAX_NS
    {
        return Err(format!(
            "discovery violated Table C link budget: count={}, elapsed_ns={}, scaled_256_ns={scaled_256_ns}",
            sweep.discovery_record_count, sweep.discovery_elapsed_ns
        ));
    }
    Ok(())
}

/// Returns the `spin` iteration count that runs for `duration_us` given a
/// `SPIN_PROBE_ITERS`-iteration probe measured at `probe_cycles` on a
/// `core_clock_hz` core.
///
/// # Errors
/// Returns an error when the probe reported zero cycles or the product
/// overflows.
pub fn spin_iters_for(
    duration_us: u64,
    core_clock_hz: u32,
    probe_cycles: u64,
) -> SessionResult<u32> {
    let iters = duration_us
        .checked_mul(u64::from(core_clock_hz))
        .and_then(|v| v.checked_mul(u64::from(SPIN_PROBE_ITERS)))
        .and_then(|v| v.checked_div(probe_cycles.checked_mul(1_000_000)?))
        .ok_or_else(|| {
            format!(
                "cannot derive spin iterations from probe_cycles={probe_cycles} at {core_clock_hz} Hz"
            )
        })?;
    Ok(u32::try_from(iters).unwrap_or(u32::MAX).max(1))
}

/// Validates the masked and unmasked `spin` sweep on raw metrics and returns
/// the fitted masked cycle baseline.
///
/// Masked samples must cover the 5 tick fractions, stay within `T_tick`, fit
/// a line with $R^2 \ge 0.999$, and fit in the 32-bit counter range. Every
/// unmasked sample must run longer than `T_tick`, exceed the fitted masked
/// line with excess increasing in duration, and report a peak stack no lower
/// than the masked peak.
///
/// # Errors
/// Returns an error describing the first violated bound.
pub fn validate_spin_sweep(
    spin: &[SpinSample],
    unmasked: &[SpinSample],
) -> SessionResult<SpinSweepFit> {
    let mut points: Vec<u32> = spin.iter().map(|s| s.iters).collect();
    points.sort_unstable();
    points.dedup();
    if points.len() < MASKED_SPIN_US.len() {
        return Err(format!(
            "masked spin covers {} iteration points; expected {}",
            points.len(),
            MASKED_SPIN_US.len()
        ));
    }
    for s in spin {
        if u32::try_from(s.cycles).is_err() {
            return Err(
                "spin sample cycles exceed 32-bit counter range".to_string()
            );
        }
        if s.time_ns == 0 || s.time_ns > T_TICK_NS {
            return Err(format!(
                "spin sample time_ns={} outside (0, {T_TICK_NS}] ns masked Table A bound",
                s.time_ns
            ));
        }
    }
    let fit = masked_fit(spin)
        .ok_or_else(|| "cannot fit masked spin cycle baseline".to_string())?;
    if fit.r_squared < 0.999 {
        return Err(format!(
            "spin cycle linearity R^2 = {:.6} < 0.999",
            fit.r_squared
        ));
    }
    validate_unmasked_excess(unmasked, &fit)?;
    Ok(fit)
}

/// Fits the masked cycle baseline over samples within the 32-bit counter
/// range.
fn masked_fit(spin: &[SpinSample]) -> Option<SpinSweepFit> {
    let spin_pts: Vec<Point2D> = spin
        .iter()
        .filter_map(|m| {
            u32::try_from(m.cycles)
                .ok()
                .map(|c| (f64::from(m.iters), f64::from(c)))
        })
        .collect();
    let (alpha, beta, r_squared) = linear_fit(&spin_pts)?;
    Some(SpinSweepFit {
        alpha,
        beta,
        masked_stack_peak: spin.iter().map(|m| m.stack_peak).max().unwrap_or(0),
        r_squared,
    })
}

fn validate_unmasked_excess(
    unmasked: &[SpinSample],
    fit: &SpinSweepFit,
) -> SessionResult<()> {
    if unmasked.len() < UNMASKED_SPIN_US.len() {
        return Err(format!(
            "{} spin_unmasked samples; expected {}",
            unmasked.len(),
            UNMASKED_SPIN_US.len()
        ));
    }
    let mut ordered: Vec<&SpinSample> = unmasked.iter().collect();
    ordered.sort_by_key(|s| s.time_ns);
    let mut prev_excess = f64::NEG_INFINITY;
    for s in ordered {
        let cyc_u32 = u32::try_from(s.cycles).map_err(|_| {
            "unmasked spin cycles exceed 32-bit counter range".to_string()
        })?;
        let excess = fit.excess(s.iters, cyc_u32);
        if s.time_ns <= T_TICK_NS || excess <= 0.0 {
            return Err(format!(
                "spin_unmasked iters={} time_ns={} did not exceed the fitted masked cycle line above T_tick (excess {excess:.1})",
                s.iters, s.time_ns
            ));
        }
        if excess <= prev_excess {
            return Err(format!(
                "spin_unmasked excess {excess:.1} at iters={} does not increase with duration",
                s.iters
            ));
        }
        if s.stack_peak < fit.masked_stack_peak {
            return Err(format!(
                "spin_unmasked stack_peak={} B below masked stack_peak={} B",
                s.stack_peak, fit.masked_stack_peak
            ));
        }
        prev_excess = excess;
    }
    Ok(())
}

/// Formats the host-side sweep report: tare, probe, masked spread per point
/// (raw and net of tare), and unmasked ISR cost estimates.
#[must_use]
pub fn format_sweep_report(sweep: &DiagnosticSweep) -> String {
    let mut s = String::new();
    let _ = writeln!(
        s,
        "tare: {} cyc, {} ns, {} B; probe: {} iters -> {} cyc",
        sweep.tare_cycles,
        sweep.tare_time_ns,
        sweep.tare_stack_peak,
        sweep.spin_probe.iters,
        sweep.spin_probe.cycles
    );
    for runs in sweep.spin_samples.chunk_by(|a, b| a.iters == b.iters) {
        let cyc = runs.iter().map(|r| r.cycles);
        let ns = runs.iter().map(|r| r.time_ns);
        let (c_min, c_max) = (cyc.clone().min(), cyc.max());
        let (t_min, t_max) = (ns.clone().min(), ns.max());
        if let (Some(c_lo), Some(c_hi), Some(t_lo), Some(t_hi), Some(first)) =
            (c_min, c_max, t_min, t_max, runs.first())
        {
            let _ = writeln!(
                s,
                "spin {:>10} iters: {c_lo}..{c_hi} cyc ({}..{} net), {t_lo}..{t_hi} ns ({}..{} net), {} B",
                first.iters,
                c_lo.saturating_sub(sweep.tare_cycles),
                c_hi.saturating_sub(sweep.tare_cycles),
                t_lo.saturating_sub(sweep.tare_time_ns),
                t_hi.saturating_sub(sweep.tare_time_ns),
                first.stack_peak
            );
        }
    }
    write_unmasked_report(&mut s, sweep);
    s
}

fn write_unmasked_report(s: &mut String, sweep: &DiagnosticSweep) {
    let Some(fit) = masked_fit(&sweep.spin_samples) else {
        let _ = writeln!(s, "spin_unmasked: no masked baseline fit");
        return;
    };
    let _ = writeln!(
        s,
        "masked fit: c(N) = {:.4} N + {:.1}, R^2 = {:.6}, stack {} B",
        fit.alpha, fit.beta, fit.r_squared, fit.masked_stack_peak
    );
    for u in &sweep.spin_unmasked_samples {
        let excess = u32::try_from(u.cycles)
            .map_or(f64::NAN, |c| fit.excess(u.iters, c));
        let ticks = u.time_ns.checked_div(T_TICK_NS).unwrap_or(0).max(1);
        let _ = writeln!(
            s,
            "spin_unmasked {:>10} iters: {} cyc, {} ns, excess {excess:.0} cyc ({:.1} cyc/tick), stack {} B (delta {} B)",
            u.iters,
            u.cycles,
            u.time_ns,
            excess / f64::from(u32::try_from(ticks).unwrap_or(u32::MAX)),
            u.stack_peak,
            i64::from(u.stack_peak)
                .saturating_sub(i64::from(fit.masked_stack_peak))
        );
    }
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

/// Validates that `current` has not regressed beyond the §7 Table A limits
/// relative to `baseline` (`<artifact>.old`).
///
/// # Errors
/// Returns an error naming every breached regression metric.
pub fn validate_regression_against_baseline(
    baseline: &HardwareGateArtifact,
    current: &HardwareGateArtifact,
) -> SessionResult<()> {
    let mut reasons = Vec::new();
    let max_tare = baseline
        .sweep
        .tare_cycles
        .saturating_add(MAX_TARE_CYCLE_DELTA);
    if current.sweep.tare_cycles > max_tare {
        reasons.push(format!(
            "tare_cycles regressed from {} to {} (limit {})",
            baseline.sweep.tare_cycles, current.sweep.tare_cycles, max_tare
        ));
    }

    compare_stack_watermarks(&baseline.sweep, &current.sweep, &mut reasons);

    match (
        masked_fit(&baseline.sweep.spin_samples),
        masked_fit(&current.sweep.spin_samples),
    ) {
        (Some(base_fit), Some(cur_fit)) if base_fit.alpha > 0.0 => {
            let pct = (cur_fit.alpha - base_fit.alpha) / base_fit.alpha * 100.0;
            if pct > MAX_SPIN_REGRESSION_PCT {
                reasons.push(format!(
                    "spin slope regressed from {:.4} to {:.4} cyc/iter ({pct:+.2}%, limit +{MAX_SPIN_REGRESSION_PCT:.2}%)",
                    base_fit.alpha, cur_fit.alpha
                ));
            }
        }
        _ => reasons.push(
            "spin slope could not be computed from baseline or current samples"
                .to_string(),
        ),
    }

    compare_unmasked_rates(
        &baseline.sweep.spin_unmasked_samples,
        &current.sweep.spin_unmasked_samples,
        &mut reasons,
    );

    if reasons.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "hardware regression detected: {}",
            reasons.join("; ")
        ))
    }
}

fn compare_stack_watermarks(
    baseline: &DiagnosticSweep,
    current: &DiagnosticSweep,
    reasons: &mut Vec<String>,
) {
    for base in &baseline.recurse_samples {
        match current
            .recurse_samples
            .iter()
            .find(|s| s.depth == base.depth)
        {
            None => reasons.push(format!(
                "recurse(depth={}) missing from current artifact",
                base.depth
            )),
            Some(cur) => {
                let limit =
                    base.stack_peak.saturating_add(MAX_STACK_GROWTH_BYTES);
                if cur.stack_peak > limit {
                    reasons.push(format!(
                        "recurse(depth={}) stack_peak regressed from {} B to {} B (limit {} B)",
                        base.depth, base.stack_peak, cur.stack_peak, limit
                    ));
                }
            }
        }
    }
    for (label, base_slice, cur_slice) in [
        ("spin", &baseline.spin_samples, &current.spin_samples),
        (
            "spin_unmasked",
            &baseline.spin_unmasked_samples,
            &current.spin_unmasked_samples,
        ),
    ] {
        let base_peak =
            base_slice.iter().map(|s| s.stack_peak).max().unwrap_or(0);
        let cur_peak =
            cur_slice.iter().map(|s| s.stack_peak).max().unwrap_or(0);
        let limit = base_peak.saturating_add(MAX_STACK_GROWTH_BYTES);
        if cur_peak > limit {
            reasons.push(format!(
                "{label} stack_peak regressed from {base_peak} B to {cur_peak} B (limit {limit} B)"
            ));
        }
    }
}

fn compare_unmasked_rates(
    baseline: &[SpinSample],
    current: &[SpinSample],
    reasons: &mut Vec<String>,
) {
    if baseline.is_empty() || baseline.len() != current.len() {
        reasons.push(format!(
            "spin_unmasked sample count mismatch (baseline={}, current={})",
            baseline.len(),
            current.len()
        ));
        return;
    }
    for (idx, (base, cur)) in baseline.iter().zip(current).enumerate() {
        match (sample_rate(base), sample_rate(cur)) {
            (Some(base_rate), Some(cur_rate)) if base_rate > 0.0 => {
                let pct = (cur_rate - base_rate) / base_rate * 100.0;
                if pct > MAX_SPIN_UNMASKED_REGRESSION_PCT {
                    reasons.push(format!(
                        "spin_unmasked[{idx}] rate regressed from {base_rate:.4} to {cur_rate:.4} cyc/iter ({pct:+.2}%, limit +{MAX_SPIN_UNMASKED_REGRESSION_PCT:.2}%)"
                    ));
                }
            }
            _ => reasons.push(format!(
                "spin_unmasked[{idx}] rate could not be computed"
            )),
        }
    }
}

fn sample_rate(sample: &SpinSample) -> Option<f64> {
    if sample.iters == 0 {
        return None;
    }
    let cycles = f64::from(u32::try_from(sample.cycles).ok()?);
    Some(cycles / f64::from(sample.iters))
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

    type DigestMutator = fn(&mut Digests);

    fn sample_digests() -> Digests {
        Digests {
            firmware: "aaaa1111".to_string(),
            host_runner: "bbbb2222".to_string(),
            lockfile: "cccc3333".to_string(),
        }
    }

    fn valid_sample_artifact() -> HardwareGateArtifact {
        HardwareGateArtifact {
            digests: sample_digests(),
            fault_verdicts: FaultVerdicts {
                exception_captured: true,
                panic_captured: true,
            },
            sweep: DiagnosticSweep {
                board_id: 0x0401,
                core_clock_hz: 600_000_000,
                discovery_elapsed_ns: 45_000_000,
                discovery_record_count: 256,
                fpu_flags: 0b11,
                recurse_samples: [(4, 128), (8, 256), (16, 512)]
                    .map(|(depth, stack_peak)| RecurseSample {
                        depth,
                        stack_peak,
                    })
                    .to_vec(),
                setting_echo_ok: true,
                spin_probe: SpinSample {
                    cycles: 2_012,
                    iters: 1_000,
                    stack_peak: 0,
                    time_ns: 3_353,
                },
                spin_samples: masked_sweep_samples(),
                spin_unmasked_samples: vec![
                    unmasked_sample(3_000_000, 1_000, 10_001_687),
                    unmasked_sample(15_000_000, 5_000, 50_008_353),
                    unmasked_sample(60_000_000, 20_000, 200_033_353),
                ],
                suite0_test_count: 4,
                tare_cycles: 12,
                tare_stack_peak: 0,
                tare_time_ns: 20,
                type_mismatch_rejected: true,
            },
        }
    }

    /// Masked line used by the fixtures: 2 cycles per iteration + 12.
    fn masked_line(iters: u32) -> u64 {
        u64::from(iters).saturating_mul(2).saturating_add(12)
    }

    /// 5 masked points, 3 runs each, within one 1 ms tick at 600 MHz.
    fn masked_sweep_samples() -> Vec<SpinSample> {
        [15_000_u32, 75_000, 150_000, 225_000, 270_000]
            .iter()
            .flat_map(|&iters| {
                (0..3_u64).map(move |jitter| {
                    let cycles = masked_line(iters).saturating_add(jitter);
                    SpinSample {
                        cycles,
                        iters,
                        stack_peak: 0,
                        time_ns: cycles.saturating_mul(5) / 3,
                    }
                })
            })
            .collect()
    }

    fn unmasked_sample(iters: u32, excess: u64, time_ns: u64) -> SpinSample {
        SpinSample {
            cycles: masked_line(iters).saturating_add(excess),
            iters,
            stack_peak: 104,
            time_ns,
        }
    }

    /// Writes `artifact` to a per-test temporary path and validates it.
    fn validate_written(
        tag: &str,
        artifact: &HardwareGateArtifact,
        expected: &Digests,
    ) -> SessionResult<HardwareGateArtifact> {
        let path = std::env::temp_dir()
            .join(format!("ets_teensy4_{tag}_{}.json", std::process::id()));
        fs::write(&path, serde_json::to_string_pretty(artifact).unwrap())
            .unwrap();
        let res =
            validate_hardware_gate_artifact(&path, expected, TEENSY41_BOARD);
        let _ = fs::remove_file(&path);
        res
    }

    #[test]
    fn test_artifact_json_round_trip_skips_host_only_fields() {
        let artifact = valid_sample_artifact();
        let parsed =
            validate_written("roundtrip", &artifact, &sample_digests())
                .unwrap();
        assert_eq!(parsed.digests, artifact.digests);
        assert_eq!(parsed.fault_verdicts, artifact.fault_verdicts);
        assert_eq!(parsed.sweep.spin_samples, artifact.sweep.spin_samples);
        assert_eq!(parsed.sweep.tare_stack_peak, 0);
        assert_eq!(parsed.sweep.suite0_test_count, 0);
        let json = serde_json::to_string(&artifact).unwrap();
        assert!(!json.contains("tare_stack_peak"));
        assert!(!json.contains("spin_probe"));
    }

    #[test]
    fn test_gate_fails_on_missing_artifact() {
        let missing = PathBuf::from(
            "/nonexistent/examples/teensy4/results/teensy41-ets.json",
        );
        let res = validate_hardware_gate_artifact(
            &missing,
            &sample_digests(),
            TEENSY41_BOARD,
        );
        assert!(res.unwrap_err().contains("missing or unreadable"));
    }

    #[test]
    fn test_gate_fails_on_binary_digest_mismatch() {
        let artifact = valid_sample_artifact();
        let wrong = |edit: DigestMutator| {
            let mut d = sample_digests();
            edit(&mut d);
            validate_written("digest", &artifact, &d).unwrap_err()
        };
        assert!(
            wrong(|d| d.firmware.push('x'))
                .contains("firmware_sha256 mismatch")
        );
        assert!(
            wrong(|d| d.host_runner.push('x'))
                .contains("host_runner_sha256 mismatch")
        );
        assert!(
            wrong(|d| d.lockfile.push('x'))
                .contains("lockfile_sha256 mismatch")
        );
    }

    #[test]
    fn test_gate_fails_on_table_a_bound_violation() {
        let digests = sample_digests();

        // 1. Non-linear spin cycles (R^2 < 0.999)
        let mut bad_spin = valid_sample_artifact();
        bad_spin.sweep.spin_samples.get_mut(1).unwrap().cycles = 500;
        assert!(validate_written("bounds", &bad_spin, &digests).is_err());

        // 2. Non-4B stack resolution in recurse
        let mut bad_stack = valid_sample_artifact();
        bad_stack
            .sweep
            .recurse_samples
            .get_mut(1)
            .unwrap()
            .stack_peak = 255;
        assert!(validate_written("bounds", &bad_stack, &digests).is_err());

        // 3. Discovery exceeding Table C link budget
        let mut bad_disc = valid_sample_artifact();
        bad_disc.sweep.discovery_elapsed_ns =
            TABLE_C_USB_FS_256_DISCOVERY_MAX_NS + 1;
        assert!(validate_written("bounds", &bad_disc, &digests).is_err());
    }

    #[test]
    fn test_spin_sweep_accepts_two_regime_fixture() {
        let a = valid_sample_artifact().sweep;
        let fit =
            validate_spin_sweep(&a.spin_samples, &a.spin_unmasked_samples)
                .unwrap();
        assert!((fit.alpha - 2.0).abs() < 1e-3);
        assert!(fit.r_squared >= 0.999);
        assert_eq!(fit.masked_stack_peak, 0);
    }

    #[test]
    fn test_spin_sweep_rejects_bound_violations() {
        let a = valid_sample_artifact().sweep;
        let check = |spin: &[SpinSample], unmasked: &[SpinSample]| {
            validate_spin_sweep(spin, unmasked).unwrap_err()
        };

        // Fewer than 5 masked points.
        let four_points = a.spin_samples.get(..12).unwrap();
        assert!(
            check(four_points, &a.spin_unmasked_samples)
                .contains("iteration points")
        );

        // Masked run longer than one tick.
        let mut long_masked = a.spin_samples.clone();
        long_masked.last_mut().unwrap().time_ns = T_TICK_NS + 1;
        assert!(
            check(&long_masked, &a.spin_unmasked_samples).contains("masked")
        );

        // Unmasked point below the fitted masked line.
        let mut below = a.spin_unmasked_samples.clone();
        below.first_mut().unwrap().cycles = 5_000_000;
        assert!(check(&a.spin_samples, &below).contains("did not exceed"));

        // Unmasked point not longer than one tick.
        let mut short = a.spin_unmasked_samples.clone();
        short.first_mut().unwrap().time_ns = T_TICK_NS;
        assert!(check(&a.spin_samples, &short).contains("did not exceed"));

        // Excess not increasing with duration.
        let mut flat = a.spin_unmasked_samples.clone();
        flat.last_mut().unwrap().cycles = masked_line(60_000_000) + 500;
        assert!(check(&a.spin_samples, &flat).contains("does not increase"));

        // Unmasked stack below the masked peak.
        let mut masked_stack = a.spin_samples.clone();
        for m in &mut masked_stack {
            m.stack_peak = 112;
        }
        assert!(
            check(&masked_stack, &a.spin_unmasked_samples)
                .contains("below masked")
        );

        // Equal stacks pass on every target.
        for m in &mut masked_stack {
            m.stack_peak = 104;
        }
        assert!(
            validate_spin_sweep(&masked_stack, &a.spin_unmasked_samples)
                .is_ok()
        );

        // 2 of the 3 required unmasked samples.
        let two = a.spin_unmasked_samples.get(..2).unwrap();
        assert!(check(&a.spin_samples, two).contains("spin_unmasked samples"));
    }

    #[test]
    fn test_spin_iters_for_probe_scaling() {
        // 2_012 probe cycles at 600 MHz: ~2.012 cycles per iteration.
        assert_eq!(spin_iters_for(900, 600_000_000, 2_012).unwrap(), 268_389);
        assert_eq!(
            spin_iters_for(200_000, 600_000_000, 2_012).unwrap(),
            59_642_147
        );
        assert_eq!(spin_iters_for(1, 1_000, 1_000_000).unwrap(), 1);
        assert!(spin_iters_for(900, 600_000_000, 0).is_err());
        assert!(spin_iters_for(u64::MAX / 2, 2, 1).is_err());
    }

    #[test]
    fn test_sweep_report_lists_spread_and_isr_estimates() {
        let sweep = valid_sample_artifact().sweep;
        let report = format_sweep_report(&sweep);
        assert_eq!(report.matches("spin ").count(), 5);
        assert!(report.contains("30012..30014 cyc (30000..30002 net)"));
        assert_eq!(report.matches("spin_unmasked ").count(), 3);
        assert!(report.contains("cyc/tick"));

        let empty = DiagnosticSweep {
            spin_samples: Vec::new(),
            ..sweep
        };
        assert!(format_sweep_report(&empty).contains("no masked baseline fit"));
    }

    #[test]
    fn test_regression_passes_within_bounds() {
        let base = valid_sample_artifact();
        assert!(validate_regression_against_baseline(&base, &base).is_ok());

        let mut within = base.clone();
        within.sweep.tare_cycles =
            base.sweep.tare_cycles.saturating_add(MAX_TARE_CYCLE_DELTA);
        assert!(validate_regression_against_baseline(&base, &within).is_ok());
    }

    #[test]
    fn test_regression_fails_each_metric_breach() {
        let base = valid_sample_artifact();
        let check = |cur: &HardwareGateArtifact, needle: &str| {
            let err =
                validate_regression_against_baseline(&base, cur).unwrap_err();
            assert!(err.contains(needle), "expected '{needle}' in '{err}'");
        };

        let mut cur = base.clone();
        cur.sweep.tare_cycles = base
            .sweep
            .tare_cycles
            .saturating_add(MAX_TARE_CYCLE_DELTA + 1);
        check(&cur, "tare_cycles");

        let mut cur = base.clone();
        cur.sweep.recurse_samples.first_mut().unwrap().stack_peak += 4;
        check(&cur, "recurse(depth=4) stack_peak");

        let mut cur = base.clone();
        cur.sweep.recurse_samples.pop();
        check(&cur, "missing");

        let mut cur = base.clone();
        cur.sweep.spin_samples.first_mut().unwrap().stack_peak += 4;
        check(&cur, "spin stack_peak");

        let mut cur = base.clone();
        cur.sweep
            .spin_unmasked_samples
            .first_mut()
            .unwrap()
            .stack_peak += 4;
        check(&cur, "spin_unmasked stack_peak");

        let mut cur = base.clone();
        for s in &mut cur.sweep.spin_samples {
            s.cycles = u64::from(s.iters).saturating_mul(3).saturating_add(12);
        }
        check(&cur, "spin slope");

        let mut cur = base.clone();
        let first = cur.sweep.spin_unmasked_samples.first_mut().unwrap();
        first.cycles = first.cycles.saturating_add(first.cycles / 10);
        check(&cur, "spin_unmasked[0] rate");
    }
}
