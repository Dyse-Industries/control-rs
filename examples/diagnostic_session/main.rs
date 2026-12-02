//! Generic host-side ETS diagnostic session, `--serial` hardware runner,
//! `--verify` artifact gate, and `--virtual-ets` QEMU runner.
//!
//! Operational modes:
//! - `--serial <port> [--record <artifact.json>] [--firmware <elf>]`:
//!   Connects to any live ETS server over a serial/USB CDC port, executes the
//!   built-in `DIAGNOSTIC_SUITE` (`suite_id = 0`) sweep via
//!   [`session::DiagnosticSession`], and optionally writes a verified
//!   `HardwareGateArtifact` JSON with firmware ELF, toolchain, and lockfile
//!   SHA-256 digests.
//! - `--verify [artifact.json]`: Recomputes the SHA-256 digests of the compiled
//!   Teensy 4.1 firmware ELF, toolchain (`rustc --version --verbose`), and
//!   workspace `Cargo.lock`, and validates the recorded hardware artifact
//!   against all §7 Table A and Table C bounds.
//! - `--virtual-ets`: Builds `examples/qemu` across ARM Cortex-M (`mps2-an500`:
//!   `thumbv7em-none-eabihf`, `thumbv7em-none-eabi`, plus `thumbv6m-none-eabi`
//!   compile check) and RISC-V (`virt`: `riscv32imac-unknown-none-elf`,
//!   `riscv64gc-unknown-none-elf`) in default, `diagnostics`-off, and zero-suite
//!   configurations, drives each image via [`session::DiagnosticSession`] over
//!   QEMU stdio pipes, and writes `target/ci-artifacts/ets-results.json`.

use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command as ProcessCommand, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use control_rs_ets::comms::{
    Command, MetricReport, PROTOCOL_VERSION, Telemetry, TestState,
};
use control_rs_ets::server::BoardInfo;
use control_rs_ets::settings::SettingValue;
use session::{
    DiagnosticSession, ExpectedDigests, FaultVerdicts, HardwareGateArtifact,
    OwnedFrame, PayloadList, SessionResult, format_hardware_artifact_json,
    sha256_file_hex, sha256_hex, spawn_byte_reader,
    validate_hardware_gate_artifact, verify_golden_suite0_discovery,
};

mod session;

/// Default tracked path for the Teensy 4.1 hardware verification artifact.
const DEFAULT_ARTIFACT_PATH: &str = "examples/teensy4/results/ets-teensy4.json";

/// Command script for the default QEMU build. Each entry pairs a command with
/// whether its response ends on a `MetricReport`.
const DEFAULT_BUILD_SCRIPT: [ScriptStep; 17] = [
    (Command::ListSuites, false),
    (
        Command::SetSetting {
            suite_id: 0,
            setting_id: 0,
            value: SettingValue::U32(200),
        },
        false,
    ),
    (
        Command::RunExecutable {
            suite_id: 0,
            test_id: 0,
        },
        true,
    ),
    (
        Command::RunExecutable {
            suite_id: 0,
            test_id: 1,
        },
        true,
    ),
    (
        Command::RunExecutable {
            suite_id: 0,
            test_id: 2,
        },
        true,
    ),
    (
        Command::SetSetting {
            suite_id: 0,
            setting_id: 0,
            value: SettingValue::U32(1_500),
        },
        false,
    ),
    (
        Command::RunExecutable {
            suite_id: 0,
            test_id: 1,
        },
        true,
    ),
    (
        Command::SetSetting {
            suite_id: 0,
            setting_id: 0,
            value: SettingValue::U32(2_000_000),
        },
        false,
    ),
    (
        Command::RunExecutable {
            suite_id: 0,
            test_id: 2,
        },
        true,
    ),
    (
        Command::SetSetting {
            suite_id: 0,
            setting_id: 1,
            value: SettingValue::U32(4),
        },
        false,
    ),
    (
        Command::RunExecutable {
            suite_id: 0,
            test_id: 3,
        },
        true,
    ),
    (
        Command::SetSetting {
            suite_id: 0,
            setting_id: 1,
            value: SettingValue::U32(12),
        },
        false,
    ),
    (
        Command::RunExecutable {
            suite_id: 0,
            test_id: 3,
        },
        true,
    ),
    (
        Command::RunExecutable {
            suite_id: 1,
            test_id: 0,
        },
        true,
    ),
    (
        Command::RunExecutable {
            suite_id: 1,
            test_id: 1,
        },
        true,
    ),
    (
        Command::RunExecutable {
            suite_id: 1,
            test_id: 2,
        },
        false,
    ),
    (
        Command::RunExecutable {
            suite_id: 1,
            test_id: 3,
        },
        true,
    ),
];

/// Sentinel byte (`0x04` EOT) instructing `examples/qemu` to exit `Server::run`
/// and invoke `Server::exit()`.
const QEMU_EOF_BYTE: u8 = 0x04;

/// Emulated targets executed under QEMU during `--virtual-ets`.
const QEMU_TARGETS: [&str; 4] = [
    "thumbv7em-none-eabihf",
    "thumbv7em-none-eabi",
    "riscv32imac-unknown-none-elf",
    "riscv64gc-unknown-none-elf",
];

/// Per-command wall-clock timeout when reading framed telemetry from a target.
const SESSION_READ_TIMEOUT: Duration = Duration::from_secs(15);

/// Expected Teensy 4.1 board hardware identity (`600 MHz`, single + double FPU).
const TEENSY41_BOARD: BoardInfo = BoardInfo {
    board_id: 0x0401,
    core_clock_hz: 600_000_000,
    fpu_flags: 0b11,
};

/// Path to the compiled Teensy 4.1 ELF image.
const TEENSY41_FIRMWARE_BIN: &str =
    "examples/teensy4/target/thumbv7em-none-eabihf/release/teensy4";

/// Output path for the virtual-ets JSON summary artifact.
const VIRTUAL_ETS_ARTIFACT_PATH: &str = "target/ci-artifacts/ets-results.json";

/// One scripted command and whether its response ends on a `MetricReport`.
type ScriptStep = (Command, bool);

/// Serial-backed host diagnostic session.
type SerialSession = DiagnosticSession<File>;

/// Recomputed SHA-256 verification digests `(firmware, toolchain, lockfile)`.
struct ComputedDigests {
    firmware: String,
    lockfile: String,
    toolchain: String,
}

/// Captured frames and raw payloads from one QEMU session.
struct QemuCapture {
    frames: Vec<OwnedFrame>,
    raw_payloads: PayloadList,
}

fn ensure_teensy_firmware_built() -> SessionResult<PathBuf> {
    let fw_path = PathBuf::from(TEENSY41_FIRMWARE_BIN);
    let status = ProcessCommand::new("cargo")
        .current_dir("examples/teensy4")
        .args([
            "build",
            "--offline",
            "--target",
            "thumbv7em-none-eabihf",
            "--release",
        ])
        .env("CARGO_INCREMENTAL", "0")
        .env_remove("CARGO_TARGET_DIR")
        .status()
        .map_err(|e| {
            format!("failed to invoke cargo build for teensy4: {e}")
        })?;
    if !status.success() {
        return Err("teensy4 firmware build failed".to_string());
    }
    if !fw_path.exists() {
        return Err(format!(
            "compiled firmware binary missing at '{}'",
            fw_path.display()
        ));
    }
    Ok(fw_path)
}

fn compute_digests_for_firmware(
    fw_path: &Path,
) -> SessionResult<ComputedDigests> {
    let firmware = sha256_file_hex(fw_path)?;
    let rustc_out = ProcessCommand::new("rustc")
        .args(["--version", "--verbose"])
        .output()
        .map_err(|e| format!("failed to run rustc --version --verbose: {e}"))?;
    if !rustc_out.status.success() {
        return Err("rustc --version --verbose exited non-zero".to_string());
    }
    let toolchain = sha256_hex(&rustc_out.stdout);
    let lockfile = sha256_file_hex(Path::new("Cargo.lock"))?;
    Ok(ComputedDigests {
        firmware,
        lockfile,
        toolchain,
    })
}

fn configure_serial_raw(port: &str) -> SessionResult<()> {
    let flag = if cfg!(target_os = "macos") {
        "-f"
    } else {
        "-F"
    };
    let status = ProcessCommand::new("stty")
        .args([flag, port, "raw", "-echo", "-echoe", "-echok", "clocal"])
        .status()
        .map_err(|e| format!("failed to invoke stty on '{port}': {e}"))?;
    if !status.success() {
        return Err(format!("stty raw configuration failed for '{port}'"));
    }
    Ok(())
}

fn write_recorded_artifact(
    out_path: &Path,
    firmware_path: Option<&Path>,
    sweep: session::DiagnosticSweep,
    fault_verdicts: FaultVerdicts,
) -> SessionResult<()> {
    let fw = match firmware_path {
        Some(p) => p.to_path_buf(),
        None => ensure_teensy_firmware_built()?,
    };
    let digests = compute_digests_for_firmware(&fw)?;
    let artifact = HardwareGateArtifact {
        board_id: sweep.board.board_id,
        core_clock_hz: sweep.board.core_clock_hz,
        discovery_elapsed_ns: sweep.discovery_elapsed_ns,
        discovery_record_count: sweep.discovery_record_count,
        fault_verdicts,
        firmware_bin_sha256: digests.firmware,
        fpu_flags: sweep.board.fpu_flags,
        lockfile_sha256: digests.lockfile,
        recurse_samples: sweep.recurse_samples,
        setting_echo_ok: sweep.setting_echo_ok,
        spin_samples: sweep.spin_samples,
        spin_unmasked_samples: sweep.spin_unmasked_samples,
        stream_records: 0,
        stream_sequence_gaps: 0,
        suite0_golden_match: sweep.suite0_golden_match,
        tare_cycles: sweep.tare_cycles,
        tare_time_ns: sweep.tare_time_ns,
        toolchain_sha256: digests.toolchain,
        type_mismatch_rejected: sweep.type_mismatch_rejected,
    };
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).map_err(|e| {
            format!("failed to create directory '{}': {e}", parent.display())
        })?;
    }
    let json = format_hardware_artifact_json(&artifact);
    fs::write(out_path, json).map_err(|e| {
        format!("failed to write '{}': {e}", out_path.display())
    })?;
    println!("Recorded hardware artifact to '{}'", out_path.display());
    Ok(())
}

fn open_serial_session(port: &str) -> SessionResult<SerialSession> {
    // Keep the port file handle open across `stty` so the kernel preserves raw
    // mode instead of resetting serial line settings when `stty` exits.
    let writer = OpenOptions::new()
        .read(true)
        .write(true)
        .open(port)
        .map_err(|e| format!("failed to open serial port '{port}': {e}"))?;
    configure_serial_raw(port)?;
    let reader = writer
        .try_clone()
        .map_err(|e| format!("failed to clone serial port handle: {e}"))?;
    let rx = spawn_byte_reader(reader);
    Ok(DiagnosticSession::new(rx, writer, SESSION_READ_TIMEOUT))
}

fn reconnect_serial_session(port: &str) -> SessionResult<SerialSession> {
    thread::sleep(Duration::from_millis(600));
    let start = Instant::now();
    loop {
        if let Ok(session) = open_serial_session(port) {
            thread::sleep(Duration::from_millis(200));
            return Ok(session);
        }
        if start.elapsed() >= SESSION_READ_TIMEOUT {
            return Err(format!(
                "timed out waiting for '{port}' to re-enumerate after reset"
            ));
        }
        thread::sleep(Duration::from_millis(250));
    }
}

fn run_serial_session(
    port: &str,
    record_path: Option<&Path>,
    firmware_path: Option<&Path>,
) -> SessionResult<()> {
    if cfg!(target_os = "macos") && port.starts_with("/dev/tty.") {
        eprintln!(
            "Warning: on macOS, '{port}' may block in open() waiting for DCD; prefer the matching '/dev/cu.*' device."
        );
    }
    let mut session = open_serial_session(port)?;
    let sweep = session.run_diagnostic_sweep()?;

    let fault_verdicts = if sweep.suite0_test_count >= 6 {
        let panic_captured = session.run_fault_case(0, 4)?;
        drop(session);
        let mut session = reconnect_serial_session(port)?;
        let exception_captured = session.run_fault_case(0, 5)?;
        FaultVerdicts {
            exception_captured,
            panic_captured,
        }
    } else {
        FaultVerdicts {
            exception_captured: false,
            panic_captured: false,
        }
    };

    println!(
        "Serial diagnostic sweep PASS on '{port}': board_id={:#06x}, clock={} Hz, fpu={:#04b}, tare={} cyc / {} ns, discovery={} records in {} ns, faults=(panic={}, exception={})",
        sweep.board.board_id,
        sweep.board.core_clock_hz,
        sweep.board.fpu_flags,
        sweep.tare_cycles,
        sweep.tare_time_ns,
        sweep.discovery_record_count,
        sweep.discovery_elapsed_ns,
        fault_verdicts.panic_captured,
        fault_verdicts.exception_captured,
    );

    if let Some(out_path) = record_path {
        write_recorded_artifact(
            out_path,
            firmware_path,
            sweep,
            fault_verdicts,
        )?;
    }

    Ok(())
}

fn verify_only(artifact_path: &Path) -> SessionResult<()> {
    let fw_path = ensure_teensy_firmware_built()?;
    let digests = compute_digests_for_firmware(&fw_path)?;
    let expected = ExpectedDigests {
        firmware: &digests.firmware,
        lockfile: &digests.lockfile,
        toolchain: &digests.toolchain,
    };
    let artifact = validate_hardware_gate_artifact(
        artifact_path,
        expected,
        TEENSY41_BOARD,
    )?;
    println!(
        "Verified '{}' (board_id={:#06x}, clock={} Hz, fpu={:#04b}, discovery={} records in {} ns)",
        artifact_path.display(),
        artifact.board_id,
        artifact.core_clock_hz,
        artifact.fpu_flags,
        artifact.discovery_record_count,
        artifact.discovery_elapsed_ns
    );
    Ok(())
}

fn build_qemu_elf(
    target: &str,
    feature_args: &[&str],
) -> SessionResult<PathBuf> {
    let mut args = vec!["build", "--offline", "--release", "--target", target];
    args.extend_from_slice(feature_args);
    let status = ProcessCommand::new("cargo")
        .current_dir("examples/qemu")
        .args(&args)
        .env("CARGO_INCREMENTAL", "0")
        .env_remove("CARGO_TARGET_DIR")
        .status()
        .map_err(|e| {
            format!("failed to build examples/qemu ({target}): {e}")
        })?;
    if !status.success() {
        return Err(format!(
            "examples/qemu build failed for {target} with args {feature_args:?}"
        ));
    }
    Ok(PathBuf::from(format!(
        "examples/qemu/target/{target}/release/qemu-ets"
    )))
}

fn spawn_qemu_for_target(target: &str, elf: &Path) -> SessionResult<Child> {
    let mut cmd = if target.starts_with("thumb") {
        let mut c = ProcessCommand::new("qemu-system-arm");
        c.args([
            "-machine",
            "mps2-an500",
            "-cpu",
            "cortex-m7",
            "-nographic",
            "-semihosting-config",
            "enable=on,target=native",
            "-serial",
            "stdio",
            "-monitor",
            "none",
            "-kernel",
        ]);
        c
    } else if target.starts_with("riscv32") {
        let mut c = ProcessCommand::new("qemu-system-riscv32");
        c.args([
            "-machine",
            "virt",
            "-bios",
            "none",
            "-nographic",
            "-serial",
            "stdio",
            "-monitor",
            "none",
            "-kernel",
        ]);
        c
    } else {
        let mut c = ProcessCommand::new("qemu-system-riscv64");
        c.args([
            "-machine",
            "virt",
            "-bios",
            "none",
            "-nographic",
            "-serial",
            "stdio",
            "-monitor",
            "none",
            "-kernel",
        ]);
        c
    };
    cmd.arg(elf)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|e| format!("failed to spawn QEMU for {target}: {e}"))
}

/// Reports whether `frame` ends the target's response to `cmd`.
const fn completes(
    cmd: &Command,
    wait_metric: bool,
    frame: &OwnedFrame,
) -> bool {
    match cmd {
        Command::ListSuites => matches!(frame, OwnedFrame::DiscoveryComplete),
        Command::SetSetting { .. } => {
            matches!(frame, OwnedFrame::Setting { .. })
        }
        Command::RunExecutable { .. } if wait_metric => {
            matches!(frame, OwnedFrame::Metric(_))
        }
        Command::RunExecutable { .. } => matches!(
            frame,
            OwnedFrame::TestState {
                state: TestState::Passed | TestState::Failed,
                ..
            }
        ),
        Command::TryReset => false,
    }
}

fn run_qemu_command_script(
    target: &str,
    elf: &Path,
    commands: &[ScriptStep],
) -> SessionResult<QemuCapture> {
    let mut child = spawn_qemu_for_target(target, elf)?;
    let stdin = child.stdin.take().ok_or("missing QEMU stdin")?;
    let stdout = child.stdout.take().ok_or("missing QEMU stdout")?;
    let rx = spawn_byte_reader(stdout);
    let mut session = DiagnosticSession::new(rx, stdin, SESSION_READ_TIMEOUT);

    if let Err(err) = session.wait_for_byte(b'\n') {
        let _ = child.kill();
        let _ = child.wait();
        return Err(err);
    }

    for (cmd, wait_metric) in commands {
        let step_res = session.send_command(cmd).and_then(|()| {
            if matches!(cmd, Command::TryReset) {
                Ok(())
            } else {
                session
                    .read_until(|f| completes(cmd, *wait_metric, f))
                    .map(|_| ())
            }
        });
        if let Err(err) = step_res {
            let _ = child.kill();
            let _ = child.wait();
            return Err(err);
        }
    }

    let frames = core::mem::take(&mut session.frames);
    let raw_payloads = core::mem::take(&mut session.raw_payloads);
    let mut stdin = session.into_writer();
    stdin
        .write_all(&[QEMU_EOF_BYTE])
        .and_then(|()| stdin.flush())
        .map_err(|e| format!("failed to write EOF sentinel to QEMU: {e}"))?;

    let status = child
        .wait()
        .map_err(|e| format!("failed waiting for QEMU exit ({target}): {e}"))?;
    if !status.success() {
        return Err(format!(
            "QEMU exited with non-zero status {status} on {target}"
        ));
    }

    Ok(QemuCapture {
        frames,
        raw_payloads,
    })
}

fn verify_default_target_frames(
    target: &str,
    capture: &QemuCapture,
) -> SessionResult<()> {
    let frames = &capture.frames;
    let mut borrowed = Vec::with_capacity(capture.raw_payloads.len());
    for p in &capture.raw_payloads {
        let t: Telemetry<'_> = postcard::from_bytes(p)
            .map_err(|e| format!("re-decode error on {target}: {e}"))?;
        borrowed.push(t);
    }
    verify_golden_suite0_discovery(&borrowed)?;

    let has_user_suite = frames.iter().any(|f| {
        matches!(
            f,
            OwnedFrame::Suite {
                suite_id: 1,
                name,
                constant_count: 1,
                setting_count: 1,
                test_count: 4,
            } if name == "qemu_ets_suite"
        )
    });
    if !has_user_suite {
        return Err(format!(
            "missing qemu_ets_suite at suite_id=1 on {target}"
        ));
    }

    verify_diagnostic_metrics(target, frames)
}

fn verify_diagnostic_metrics(
    target: &str,
    frames: &[OwnedFrame],
) -> SessionResult<()> {
    let collect_metrics = |tid: u16| -> Vec<&MetricReport> {
        frames
            .iter()
            .filter_map(|f| match f {
                OwnedFrame::Metric(m)
                    if m.suite_id == 0 && m.test_id == tid =>
                {
                    Some(m)
                }
                _ => None,
            })
            .collect()
    };

    // Verify monotonicity across `spin_unmasked` (`test_id = 2`, 200 vs 200_000
    // iterations) where SysTick fires freely on ARM and 200_000 iterations
    // dominates TCG JIT warmup on RISC-V.
    let unmasked = collect_metrics(2);
    let check_cycles = !target.starts_with("thumb");
    if let (Some(m1), Some(m2)) = (unmasked.first(), unmasked.get(1)) {
        if m2.time_ns < m1.time_ns
            || m2.time_ns == 0
            || (check_cycles && (m2.cycles < m1.cycles || m2.cycles == 0))
        {
            return Err(format!(
                "non-monotonic spin_unmasked metrics on {target}: m1={m1:?}, m2={m2:?}"
            ));
        }
    } else {
        return Err(format!(
            "missing 2 spin_unmasked MetricReports on {target}"
        ));
    }

    let rec_metrics = collect_metrics(3);
    if let (Some(r1), Some(r2)) = (rec_metrics.first(), rec_metrics.get(1)) {
        if r1.stack_peak == 0
            || r2.stack_peak <= r1.stack_peak
            || !r1.stack_peak.is_multiple_of(4)
            || !r2.stack_peak.is_multiple_of(4)
        {
            return Err(format!(
                "invalid recurse stack watermark on {target}: r1={r1:?}, r2={r2:?}"
            ));
        }
    } else {
        return Err(format!("missing 2 recurse MetricReports on {target}"));
    }

    Ok(())
}

fn check_zero_suite_build(target: &str) -> SessionResult<()> {
    let zero_elf = build_qemu_elf(
        target,
        &["--no-default-features", "--features", "diagnostics"],
    )?;
    let zero_frames = run_qemu_command_script(
        target,
        &zero_elf,
        &[(Command::ListSuites, false)],
    )?
    .frames;
    let zero_suite_count = zero_frames
        .iter()
        .filter(|f| matches!(f, OwnedFrame::Suite { .. }))
        .count();
    if zero_suite_count != 1 {
        return Err(format!(
            "zero-suite build on {target} reported {zero_suite_count} suites (expected 1)"
        ));
    }
    Ok(())
}

fn check_diagnostics_off_build(target: &str) -> SessionResult<()> {
    let no_diag_elf = build_qemu_elf(
        target,
        &["--no-default-features", "--features", "user-suites"],
    )?;
    let no_diag_frames = run_qemu_command_script(
        target,
        &no_diag_elf,
        &[
            (Command::ListSuites, false),
            (
                Command::RunExecutable {
                    suite_id: 0,
                    test_id: 3,
                },
                true,
            ),
        ],
    )?
    .frames;
    let suite0_is_user = no_diag_frames.iter().any(|f| {
        matches!(
            f,
            OwnedFrame::Suite { suite_id: 0, name, .. } if name == "qemu_ets_suite"
        )
    });
    if !suite0_is_user {
        return Err(format!(
            "diagnostics-off build on {target} did not place qemu_ets_suite at suite_id=0"
        ));
    }
    Ok(())
}

fn run_one_virtual_target(target: &str) -> SessionResult<usize> {
    check_zero_suite_build(target)?;
    check_diagnostics_off_build(target)?;

    let def_elf = build_qemu_elf(target, &[])?;
    let capture =
        run_qemu_command_script(target, &def_elf, &DEFAULT_BUILD_SCRIPT)?;
    verify_default_target_frames(target, &capture)?;

    let passed_count = capture
        .frames
        .iter()
        .filter(|f| {
            matches!(
                f,
                OwnedFrame::TestState {
                    state: TestState::Passed,
                    ..
                }
            )
        })
        .count();
    let expected_runs = DEFAULT_BUILD_SCRIPT
        .iter()
        .filter(|(cmd, _)| matches!(cmd, Command::RunExecutable { .. }))
        .count();
    if passed_count != expected_runs {
        return Err(format!(
            "expected {expected_runs} Passed cases on {target}, got {passed_count}"
        ));
    }
    println!(
        "virtual-ets [{target}]: PASS (protocol=v{PROTOCOL_VERSION}, {passed_count} cases passed)"
    );
    Ok(passed_count)
}

fn run_virtual_ets() -> SessionResult<()> {
    let _ = build_qemu_elf("thumbv6m-none-eabi", &[])?;
    println!("virtual-ets [thumbv6m-none-eabi]: build check PASS");

    let mut total_cases = 0_usize;
    for target in QEMU_TARGETS {
        let count = run_one_virtual_target(target)?;
        total_cases = total_cases.saturating_add(count);
    }

    let out_path = PathBuf::from(VIRTUAL_ETS_ARTIFACT_PATH);
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let summary_json = format!(
        "{{\n  \"protocol_version\": {PROTOCOL_VERSION},\n  \"targets\": 4,\n  \"total_cases_passed\": {total_cases}\n}}\n"
    );
    fs::write(&out_path, summary_json).map_err(|e| e.to_string())?;
    println!(
        "virtual-ets complete: {total_cases} cases passed across 4 QEMU targets"
    );
    Ok(())
}

fn parse_serial_args(args: &[String]) -> SessionResult<()> {
    let port = args
        .get(1)
        .ok_or("missing serial port path after `--serial`")?;
    let mut record_path: Option<PathBuf> = None;
    let mut firmware_path: Option<PathBuf> = None;
    let mut idx = 2_usize;
    while let Some(flag) = args.get(idx) {
        match flag.as_str() {
            "--record" => {
                let p = args
                    .get(idx.saturating_add(1))
                    .ok_or("missing path after `--record`")?;
                record_path = Some(PathBuf::from(p));
                idx = idx.saturating_add(2);
            }
            "--firmware" => {
                let p = args
                    .get(idx.saturating_add(1))
                    .ok_or("missing path after `--firmware`")?;
                firmware_path = Some(PathBuf::from(p));
                idx = idx.saturating_add(2);
            }
            other => {
                return Err(format!(
                    "unrecognized `--serial` option '{other}'"
                ));
            }
        }
    }
    run_serial_session(port, record_path.as_deref(), firmware_path.as_deref())
}

fn run_cli() -> SessionResult<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    let mode = args.first().map_or("--verify", String::as_str);

    match mode {
        "--serial" => parse_serial_args(&args),
        "--verify" => {
            let path_str =
                args.get(1).map_or(DEFAULT_ARTIFACT_PATH, String::as_str);
            verify_only(Path::new(path_str))
        }
        "--virtual-ets" => run_virtual_ets(),
        other => Err(format!(
            "unrecognized option '{other}'; expected `--serial <port> [--record <path>] [--firmware <elf>]`, `--verify [path]`, or `--virtual-ets`"
        )),
    }
}

fn main() {
    if let Err(err) = run_cli() {
        eprintln!("diagnostic_session failed: {err}");
        std::process::exit(1);
    }
}
