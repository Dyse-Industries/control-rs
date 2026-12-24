//! Generic host-side ETS diagnostic session: `--auto` hardware runner and
//! artifact gate, and `--virtual-ets` QEMU runner.
//!
//! Operational modes:
//! - `--auto [artifact.json] [--port <path>] [--firmware <elf>]` (default):
//!   Builds the Teensy 4.1 firmware unless `--firmware` names an ELF. When
//!   `--port` is given or a `teensy41-ets` USB CDC board is detected (macOS
//!   `ioreg`, Linux `/dev/serial/by-id`), executes the built-in
//!   `DIAGNOSTIC_SUITE` (`suite_id = 0`) sweep via
//!   [`session::DiagnosticSession`] and records `artifact.json`. Then
//!   validates `artifact.json` against recomputed SHA-256 digests of the
//!   target firmware sources, host runner sources, and
//!   `examples/teensy4/Cargo.lock`, and against all §7 Table A and Table C
//!   bounds.
//! - `--virtual-ets`: Builds `examples/qemu` across ARM Cortex-M (`mps2-an500`:
//!   `thumbv7em-none-eabihf`, `thumbv7em-none-eabi`, plus `thumbv6m-none-eabi`
//!   compile check) and RISC-V (`virt`: `riscv32imac-unknown-none-elf`,
//!   `riscv64gc-unknown-none-elf`) in default, `diagnostics`-off, and zero-suite
//!   configurations, drives each image via [`session::DiagnosticSession`] over
//!   QEMU stdio pipes, ends each run with `Command::TryReset`, and writes
//!   `target/ci-artifacts/ets-results.json`.

use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command as ProcessCommand, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use control_rs_ets::comms::{
    Command, MetricReport, PROTOCOL_VERSION, Telemetry, TestState,
    TestStateChange,
};
use control_rs_ets::server::BoardInfo;
use control_rs_ets::settings::SettingValue;
use session::{
    DiagnosticSession, Digests, FaultVerdicts, HardwareGateArtifact,
    PayloadList, SessionResult, decode_all, format_sweep_report,
    spawn_byte_reader, validate_hardware_gate_artifact,
    validate_regression_against_baseline, validate_spin_sweep,
    verify_golden_suite0_discovery,
};

mod session;

/// Default tracked path for the Teensy 4.1 hardware verification artifact.
const DEFAULT_ARTIFACT_PATH: &str =
    "examples/teensy4/results/teensy41-ets.json";

/// Command script for the default QEMU build.
const DEFAULT_BUILD_SCRIPT: [ScriptStep; 17] = [
    (Command::ListSuites, false),
    set(0, 0, 200),
    run(0, 0, true),
    run(0, 1, true),
    run(0, 2, true),
    set(0, 0, 1_500),
    run(0, 1, true),
    set(0, 0, 2_000_000),
    run(0, 2, true),
    set(0, 1, 4),
    run(0, 3, true),
    set(0, 1, 12),
    run(0, 3, true),
    run(1, 0, true),
    run(1, 1, true),
    run(1, 2, false),
    run(1, 3, true),
];

/// Source files and directories hashed into `firmware_sha256`.
const FIRMWARE_SOURCE_INPUTS: [&str; 8] = [
    "control-rs-ets/Cargo.toml",
    "control-rs-ets/src",
    "control-rs-macros/Cargo.toml",
    "control-rs-macros/src",
    "examples/teensy4/.cargo/config.toml",
    "examples/teensy4/Cargo.toml",
    "examples/teensy4/build.rs",
    "examples/teensy4/src",
];

/// Source directory hashed into `host_runner_sha256`.
const HOST_RUNNER_SOURCE_INPUTS: [&str; 1] = ["examples/diagnostic_session"];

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

/// Tracked lockfile path for the Teensy 4.1 firmware workspace.
const TEENSY41_LOCKFILE_PATH: &str = "examples/teensy4/Cargo.lock";

/// Teensy 4.1 ETS USB product string (`examples/teensy4/src/main.rs`).
#[cfg(any(target_os = "macos", target_os = "linux"))]
const TEENSY41_USB_PRODUCT: &str = "teensy41-ets";

/// Output path for the virtual-ets JSON summary artifact.
const VIRTUAL_ETS_ARTIFACT_PATH: &str = "target/ci-artifacts/ets-results.json";

/// POSIX relative path paired with its host filesystem path.
type KeyedPath = (String, PathBuf);

/// One scripted command and whether its response ends on a `MetricReport`.
type ScriptStep = (Command, bool);

/// Executable name and its leading arguments.
type ToolArgs = (&'static str, &'static [&'static str]);

/// Serial-backed host diagnostic session.
type SerialSession = DiagnosticSession<File>;

/// Parsed `--auto` options.
struct AutoArgs {
    artifact: PathBuf,
    firmware: Option<PathBuf>,
    port: Option<String>,
}

fn build_qemu_elf(
    target: &str,
    feature_args: &[&str],
) -> SessionResult<PathBuf> {
    let mut args = vec![
        "build",
        "--offline",
        "--locked",
        "--release",
        "--target",
        target,
    ];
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

/// Compares `current` against `<artifact_path>.old` when the baseline exists.
fn check_baseline_regression(
    artifact_path: &Path,
    current: &HardwareGateArtifact,
) -> SessionResult<()> {
    let mut old = artifact_path.as_os_str().to_os_string();
    old.push(".old");
    let baseline_path = PathBuf::from(old);
    if !baseline_path.exists() {
        println!(
            "No prior baseline '{}'; skipping hardware regression check",
            baseline_path.display()
        );
        return Ok(());
    }
    let raw = fs::read_to_string(&baseline_path).map_err(|e| {
        format!("failed to read baseline '{}': {e}", baseline_path.display())
    })?;
    let baseline: HardwareGateArtifact =
        serde_json::from_str(&raw).map_err(|e| {
            format!(
                "failed to parse baseline '{}': {e}",
                baseline_path.display()
            )
        })?;
    validate_regression_against_baseline(&baseline, current)?;
    println!(
        "Hardware regression check passed against '{}'",
        baseline_path.display()
    );
    Ok(())
}

fn check_diagnostics_off_build(target: &str) -> SessionResult<()> {
    let elf = build_qemu_elf(
        target,
        &["--no-default-features", "--features", "user-suites"],
    )?;
    let payloads = run_qemu_command_script(
        target,
        &elf,
        &[(Command::ListSuites, false), run(0, 3, true)],
    )?;
    let suite0_is_user = decode_all(&payloads)?.iter().any(|t| {
        matches!(t, Telemetry::SuiteInfo(s) if s.suite_id == 0 && s.name == "qemu_ets_suite")
    });
    if !suite0_is_user {
        return Err(format!(
            "diagnostics-off build on {target} did not place qemu_ets_suite at suite_id=0"
        ));
    }
    Ok(())
}

fn check_zero_suite_build(target: &str) -> SessionResult<()> {
    let elf = build_qemu_elf(
        target,
        &["--no-default-features", "--features", "diagnostics"],
    )?;
    let payloads =
        run_qemu_command_script(target, &elf, &[(Command::ListSuites, false)])?;
    let suite_count = decode_all(&payloads)?
        .iter()
        .filter(|t| matches!(t, Telemetry::SuiteInfo(_)))
        .count();
    if suite_count != 1 {
        return Err(format!(
            "zero-suite build on {target} reported {suite_count} suites (expected 1)"
        ));
    }
    Ok(())
}

/// Collects regular source files beneath `path`, skipping hidden entries and
/// `.bk` backup files during directory traversal.
fn collect_source_files(
    path: &Path,
    files: &mut Vec<PathBuf>,
) -> SessionResult<()> {
    let meta = fs::metadata(path)
        .map_err(|e| format!("failed to stat '{}': {e}", path.display()))?;
    if meta.is_file() {
        files.push(path.to_path_buf());
        return Ok(());
    }
    for entry in fs::read_dir(path)
        .map_err(|e| format!("failed to read '{}': {e}", path.display()))?
    {
        let child = entry
            .map_err(|e| {
                format!("directory entry error in '{}': {e}", path.display())
            })?
            .path();
        let name = child
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        let is_backup = child
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("bk"));
        let is_dir = child.is_dir();
        let is_rs = child
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("rs"));
        if name.starts_with('.') || is_backup || (!is_dir && !is_rs) {
            continue;
        }
        collect_source_files(&child, files)?;
    }
    Ok(())
}

/// Reports whether `frame` ends the target's response to `cmd`.
const fn completes(
    cmd: &Command,
    wait_metric: bool,
    frame: &Telemetry<'_>,
) -> bool {
    match cmd {
        Command::ListSuites => matches!(frame, Telemetry::DiscoveryComplete),
        Command::SetSetting { .. } => {
            matches!(frame, Telemetry::SettingInfo(_))
        }
        Command::RunExecutable { .. } if wait_metric => {
            matches!(frame, Telemetry::MetricReport(_))
        }
        Command::RunExecutable { .. } => matches!(
            frame,
            Telemetry::TestStateChange(TestStateChange {
                state: TestState::Passed | TestState::Failed,
                ..
            })
        ),
        Command::TryReset => false,
    }
}

/// Recomputes the target firmware source, host runner source, and target
/// lockfile SHA-256 digests.
fn compute_digests() -> SessionResult<Digests> {
    let lockfile_raw =
        fs::read(Path::new(TEENSY41_LOCKFILE_PATH)).map_err(|e| {
            format!("failed to read '{TEENSY41_LOCKFILE_PATH}': {e}")
        })?;
    Ok(Digests {
        firmware: hash_source_tree(&FIRMWARE_SOURCE_INPUTS)?,
        host_runner: hash_source_tree(&HOST_RUNNER_SOURCE_INPUTS)?,
        lockfile: sha256_hex(&normalize_lf(&lockfile_raw))?,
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

fn detect_teensy_port() -> Option<String> {
    #[cfg(target_os = "macos")]
    {
        let out = ProcessCommand::new("ioreg")
            .args(["-r", "-n", TEENSY41_USB_PRODUCT, "-l", "-w0"])
            .output()
            .ok()?;
        ioreg_callout(&String::from_utf8_lossy(&out.stdout))
    }
    #[cfg(target_os = "linux")]
    {
        fs::read_dir("/dev/serial/by-id")
            .ok()?
            .filter_map(Result::ok)
            .map(|e| e.path())
            .find(|p| p.to_string_lossy().contains(TEENSY41_USB_PRODUCT))
            .map(|p| p.display().to_string())
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

/// Runs `commands` on a spawned QEMU child, then sends `Command::TryReset`,
/// which ends the emulator through `QemuComms::close`.
fn drive_qemu(
    child: &mut Child,
    commands: &[ScriptStep],
) -> SessionResult<PayloadList> {
    let stdin = child.stdin.take().ok_or("missing QEMU stdin")?;
    let stdout = child.stdout.take().ok_or("missing QEMU stdout")?;
    let mut session = DiagnosticSession::new(
        spawn_byte_reader(stdout),
        stdin,
        SESSION_READ_TIMEOUT,
    );
    session.wait_for_byte(b'\n')?;
    for (cmd, wait_metric) in commands {
        session.send_command(cmd)?;
        session
            .read_until(|t| completes(cmd, *wait_metric, t).then_some(()))?;
    }
    session.send_command(&Command::TryReset)?;
    Ok(session.into_payloads())
}

fn ensure_teensy_firmware_built() -> SessionResult<PathBuf> {
    let fw_path = PathBuf::from(TEENSY41_FIRMWARE_BIN);
    let status = ProcessCommand::new("cargo")
        .current_dir("examples/teensy4")
        .args([
            "build",
            "--offline",
            "--locked",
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

/// Computes a deterministic SHA-256 digest across sorted POSIX relative paths
/// and LF-normalized file contents.
fn hash_source_tree(inputs: &[&str]) -> SessionResult<String> {
    let mut files = Vec::new();
    for &entry in inputs {
        collect_source_files(Path::new(entry), &mut files)?;
    }
    let mut keyed: Vec<KeyedPath> =
        files.into_iter().map(|p| (posix_rel_path(&p), p)).collect();
    keyed.sort_by(|(a, _), (b, _)| a.cmp(b));
    keyed.dedup_by(|(a, _), (b, _)| a == b);

    let mut canonical = Vec::new();
    for (rel, path) in keyed {
        let raw = fs::read(&path)
            .map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
        let norm = normalize_lf(&raw);
        canonical.extend_from_slice(rel.as_bytes());
        canonical.push(0);
        canonical.extend_from_slice(norm.len().to_string().as_bytes());
        canonical.push(0);
        canonical.extend_from_slice(&norm);
        canonical.push(0);
    }
    sha256_hex(&canonical)
}

/// Returns the first `IOCalloutDevice` path in `ioreg -l` output.
#[cfg(any(target_os = "macos", test))]
fn ioreg_callout(ioreg: &str) -> Option<String> {
    ioreg
        .lines()
        .find_map(|l| l.split_once("\"IOCalloutDevice\" = "))
        .map(|(_, v)| v.trim().trim_matches('"').to_string())
}

fn main() {
    if let Err(err) = run_cli() {
        eprintln!("diagnostic_session failed: {err}");
        std::process::exit(1);
    }
}

/// `MetricReport`s of diagnostic suite case `test_id` in arrival order.
fn metrics<'a>(
    frames: &'a [Telemetry<'_>],
    test_id: u16,
) -> Vec<&'a MetricReport> {
    frames
        .iter()
        .filter_map(|t| match t {
            Telemetry::MetricReport(m)
                if m.suite_id == 0 && m.test_id == test_id =>
            {
                Some(m)
            }
            _ => None,
        })
        .collect()
}

/// Converts `\r\n` sequences to `\n` for cross-platform digest stability.
fn normalize_lf(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len());
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'\r' && bytes.get(i.saturating_add(1)) == Some(&b'\n') {
            continue;
        }
        out.push(b);
    }
    out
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

fn parse_auto_args(args: &[String]) -> SessionResult<AutoArgs> {
    let mut parsed = AutoArgs {
        artifact: PathBuf::from(DEFAULT_ARTIFACT_PATH),
        firmware: None,
        port: None,
    };
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--port" => {
                parsed.port = Some(
                    it.next().ok_or("missing path after `--port`")?.clone(),
                );
            }
            "--firmware" => {
                let elf = it.next().ok_or("missing path after `--firmware`")?;
                parsed.firmware = Some(PathBuf::from(elf));
            }
            flag if flag.starts_with("--") => {
                return Err(format!("unrecognized `--auto` option '{flag}'"));
            }
            path => parsed.artifact = PathBuf::from(path),
        }
    }
    Ok(parsed)
}

fn posix_rel_path(path: &Path) -> String {
    path.components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/")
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

/// Backs up `path` to `<path>.old` and warns when `digests` diverge from it.
fn rotate_prior_if_stale(
    path: &Path,
    digests: &Digests,
) -> SessionResult<bool> {
    let prior = fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str::<HardwareGateArtifact>(&s).ok())
        .map(|a| a.digests);
    let stale = prior.as_ref() != Some(digests);
    if stale {
        if path.exists() {
            let mut backup = path.as_os_str().to_os_string();
            backup.push(".old");
            let backup_path = PathBuf::from(backup);
            fs::copy(path, &backup_path).map_err(|e| {
                format!(
                    "failed to back up '{}' to '{}': {e}",
                    path.display(),
                    backup_path.display()
                )
            })?;
        }
        eprintln!(
            "WARNING: bad sha for '{}'; ensure current firmware is flashed and commit the updated artifact",
            path.display()
        );
    }
    Ok(stale)
}

/// `RunExecutable` step; `metric` marks a response that ends on a `MetricReport`.
const fn run(suite_id: u16, test_id: u16, metric: bool) -> ScriptStep {
    (Command::RunExecutable { suite_id, test_id }, metric)
}

fn run_auto(args: &AutoArgs) -> SessionResult<()> {
    match &args.firmware {
        Some(p) if !p.exists() => {
            return Err(format!(
                "firmware binary missing at '{}'",
                p.display()
            ));
        }
        Some(_) => {}
        None => {
            let _ = ensure_teensy_firmware_built()?;
        }
    }
    let digests = compute_digests()?;
    let mut stale_sha = false;
    if let Some(port) = args.port.clone().or_else(detect_teensy_port) {
        stale_sha = rotate_prior_if_stale(&args.artifact, &digests)?;
        if stale_sha || args.port.is_some() {
            println!("Running live diagnostic sweep on '{port}'...");
            run_serial_session(&port, &args.artifact, &digests)?;
        } else {
            println!(
                "Teensy 4.1 ETS detected, but '{}' already matches current digests; skipping live sweep.",
                args.artifact.display()
            );
        }
    } else {
        println!(
            "No Teensy 4.1 ETS detected; verifying committed artifact '{}'",
            args.artifact.display()
        );
    }
    let artifact = validate_hardware_gate_artifact(
        &args.artifact,
        &digests,
        TEENSY41_BOARD,
    )?;
    check_baseline_regression(&args.artifact, &artifact)?;
    println!(
        "Verified '{}' (board_id={:#06x}, clock={} Hz, fpu={:#04b}, discovery={} records in {} ns)",
        args.artifact.display(),
        artifact.sweep.board_id,
        artifact.sweep.core_clock_hz,
        artifact.sweep.fpu_flags,
        artifact.sweep.discovery_record_count,
        artifact.sweep.discovery_elapsed_ns
    );
    if stale_sha {
        println!(
            "Refreshed '{}'; commit the updated artifact.",
            args.artifact.display()
        );
    }
    Ok(())
}

fn run_cli() -> SessionResult<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        None => run_auto(&parse_auto_args(&[])?),
        Some("--auto") => {
            run_auto(&parse_auto_args(args.get(1..).unwrap_or(&[]))?)
        }
        Some("--virtual-ets") => run_virtual_ets(),
        Some(other) => Err(format!(
            "unrecognized option '{other}'; expected `--auto [path] [--port <path>] [--firmware <elf>]` or `--virtual-ets`"
        )),
    }
}

fn run_one_virtual_target(target: &str) -> SessionResult<usize> {
    check_zero_suite_build(target)?;
    check_diagnostics_off_build(target)?;

    let elf = build_qemu_elf(target, &[])?;
    let payloads =
        run_qemu_command_script(target, &elf, &DEFAULT_BUILD_SCRIPT)?;
    let frames = decode_all(&payloads)?;
    verify_default_target_frames(target, &frames)?;

    let passed_count = frames
        .iter()
        .filter(|t| {
            matches!(
                t,
                Telemetry::TestStateChange(TestStateChange {
                    state: TestState::Passed,
                    ..
                })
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

fn run_qemu_command_script(
    target: &str,
    elf: &Path,
    commands: &[ScriptStep],
) -> SessionResult<PayloadList> {
    let mut child = spawn_qemu_for_target(target, elf)?;
    let result = drive_qemu(&mut child, commands);
    if result.is_err() {
        let _ = child.kill();
    }
    let status = child
        .wait()
        .map_err(|e| format!("failed waiting for QEMU exit ({target}): {e}"))?;
    let payloads = result?;
    if !status.success() {
        return Err(format!(
            "QEMU exited with non-zero status {status} on {target}"
        ));
    }
    Ok(payloads)
}

fn run_serial_session(
    port: &str,
    artifact_path: &Path,
    digests: &Digests,
) -> SessionResult<()> {
    if cfg!(target_os = "macos") && port.starts_with("/dev/tty.") {
        eprintln!(
            "Warning: on macOS, '{port}' may block in open() waiting for DCD; prefer the matching '/dev/cu.*' device."
        );
    }
    let mut session = open_serial_session(port)?;
    let sweep = session.run_diagnostic_sweep()?;
    print!("{}", format_sweep_report(&sweep));
    if sweep.tare_stack_peak > 8 {
        return Err(format!(
            "tare stack_peak={} B exceeds 8 B leaf prologue bound",
            sweep.tare_stack_peak
        ));
    }
    validate_spin_sweep(&sweep.spin_samples, &sweep.spin_unmasked_samples)?;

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
        "Serial diagnostic sweep PASS on '{port}': board_id={:#06x}, clock={} Hz, fpu={:#04b}, tare={} cyc / {} ns / {} B, discovery={} records in {} ns, faults=(panic={}, exception={})",
        sweep.board_id,
        sweep.core_clock_hz,
        sweep.fpu_flags,
        sweep.tare_cycles,
        sweep.tare_time_ns,
        sweep.tare_stack_peak,
        sweep.discovery_record_count,
        sweep.discovery_elapsed_ns,
        fault_verdicts.panic_captured,
        fault_verdicts.exception_captured,
    );

    let artifact = HardwareGateArtifact {
        digests: digests.clone(),
        fault_verdicts,
        sweep,
    };
    write_artifact(artifact_path, &artifact)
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

/// `SetSetting` step with a `u32` value.
const fn set(suite_id: u16, setting_id: u16, value: u32) -> ScriptStep {
    (
        Command::SetSetting {
            suite_id,
            setting_id,
            value: SettingValue::U32(value),
        },
        false,
    )
}

/// Returns the lowercase hex SHA-256 digest of `data` from `shasum -a 256`
/// (macOS) or `sha256sum` (Linux).
fn sha256_hex(data: &[u8]) -> SessionResult<String> {
    let (tool, args): ToolArgs = if cfg!(target_os = "macos") {
        ("shasum", &["-a", "256"])
    } else {
        ("sha256sum", &[])
    };
    let mut child = ProcessCommand::new(tool)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to run {tool}: {e}"))?;
    child
        .stdin
        .take()
        .ok_or("missing digest tool stdin")?
        .write_all(data)
        .map_err(|e| format!("failed to write to {tool}: {e}"))?;
    let out = child
        .wait_with_output()
        .map_err(|e| format!("failed waiting for {tool}: {e}"))?;
    String::from_utf8_lossy(&out.stdout)
        .split_whitespace()
        .next()
        .filter(|hex| hex.len() == 64)
        .map(str::to_string)
        .ok_or_else(|| format!("{tool} returned no SHA-256 digest"))
}

fn spawn_qemu_for_target(target: &str, elf: &Path) -> SessionResult<Child> {
    let (binary, machine): ToolArgs = if target.starts_with("thumb") {
        (
            "qemu-system-arm",
            &[
                "-machine",
                "mps2-an500",
                "-cpu",
                "cortex-m7",
                "-semihosting-config",
                "enable=on,target=native",
            ],
        )
    } else if target.starts_with("riscv32") {
        (
            "qemu-system-riscv32",
            &["-machine", "virt", "-bios", "none"],
        )
    } else {
        (
            "qemu-system-riscv64",
            &["-machine", "virt", "-bios", "none"],
        )
    };
    ProcessCommand::new(binary)
        .args(machine)
        .args([
            "-nographic",
            "-serial",
            "stdio",
            "-monitor",
            "none",
            "-kernel",
        ])
        .arg(elf)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|e| format!("failed to spawn QEMU for {target}: {e}"))
}

fn verify_default_target_frames(
    target: &str,
    frames: &[Telemetry<'_>],
) -> SessionResult<()> {
    verify_golden_suite0_discovery(frames)?;

    let has_user_suite = frames.iter().any(|t| {
        matches!(
            t,
            Telemetry::SuiteInfo(s) if s.suite_id == 1
                && s.name == "qemu_ets_suite"
                && s.constant_count == 1
                && s.setting_count == 1
                && s.test_count == 4
        )
    });
    if !has_user_suite {
        return Err(format!(
            "missing qemu_ets_suite at suite_id=1 on {target}"
        ));
    }

    verify_tare(target, frames)?;
    verify_diagnostic_metrics(target, frames)
}

fn verify_diagnostic_metrics(
    target: &str,
    frames: &[Telemetry<'_>],
) -> SessionResult<()> {
    // Verify monotonicity across `spin_unmasked` (`test_id = 2`, 200 vs 200_000
    // iterations) where SysTick fires freely on ARM and 200_000 iterations
    // dominates TCG JIT warmup on RISC-V.
    let unmasked = metrics(frames, 2);
    let check_cycles = !target.starts_with("thumb");
    let (Some(m1), Some(m2)) = (unmasked.first(), unmasked.get(1)) else {
        return Err(format!(
            "missing 2 spin_unmasked MetricReports on {target}"
        ));
    };
    if m2.time_ns < m1.time_ns
        || m2.time_ns == 0
        || (check_cycles && (m2.cycles < m1.cycles || m2.cycles == 0))
    {
        return Err(format!(
            "non-monotonic spin_unmasked metrics on {target}: m1={m1:?}, m2={m2:?}"
        ));
    }

    let recurse = metrics(frames, 3);
    let (Some(r1), Some(r2)) = (recurse.first(), recurse.get(1)) else {
        return Err(format!("missing 2 recurse MetricReports on {target}"));
    };
    if r1.stack_peak == 0
        || r2.stack_peak <= r1.stack_peak
        || !r1.stack_peak.is_multiple_of(4)
        || !r2.stack_peak.is_multiple_of(4)
    {
        return Err(format!(
            "invalid recurse stack watermark on {target}: r1={r1:?}, r2={r2:?}"
        ));
    }
    Ok(())
}

fn verify_tare(target: &str, frames: &[Telemetry<'_>]) -> SessionResult<()> {
    let tare = metrics(frames, 0);
    let Some(m) = tare.first() else {
        return Err(format!("missing tare MetricReport on {target}"));
    };
    println!(
        "virtual-ets [{target}]: tare {} cyc, {} ns, {} B",
        m.cycles, m.time_ns, m.stack_peak
    );
    let expected_stack = if target.starts_with("thumb") { 8 } else { 0 };
    if m.stack_peak != expected_stack {
        return Err(format!(
            "unexpected tare stack_peak={} B on {target}; expected {expected_stack} B",
            m.stack_peak
        ));
    }
    Ok(())
}

fn write_artifact(
    path: &Path,
    artifact: &HardwareGateArtifact,
) -> SessionResult<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| {
            format!("failed to create directory '{}': {e}", parent.display())
        })?;
    }
    let json = serde_json::to_string_pretty(artifact)
        .map_err(|e| format!("failed to serialize artifact: {e}"))?;
    fs::write(path, json)
        .map_err(|e| format!("failed to write '{}': {e}", path.display()))?;
    println!("Recorded hardware artifact to '{}'", path.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ioreg_callout_reads_first_callout_device() {
        let ioreg = r#"+-o teensy41-ets@01100000  <class IOUSBHostDevice>
    | {
    |   "USB Product Name" = "teensy41-ets"
    | }
    +-o IOSerialBSDClient  <class IOSerialBSDClient>
        {
          "IOCalloutDevice" = "/dev/cu.usbmodem123401"
          "IODialinDevice" = "/dev/tty.usbmodem123401"
        }
"#;
        assert_eq!(
            ioreg_callout(ioreg).as_deref(),
            Some("/dev/cu.usbmodem123401")
        );
        assert_eq!(ioreg_callout("+-o other  <class IOUSBHostDevice>"), None);
    }

    #[test]
    fn test_normalize_lf_and_source_tree_digest() {
        assert_eq!(normalize_lf(b"a\r\nb\nc\r"), b"a\nb\nc\r");
        let dir = env::temp_dir()
            .join(format!("ets_src_digest_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let file = dir.join("sample.rs");
        let path_str = file.to_string_lossy().into_owned();
        fs::write(&file, b"fn a() {}\r\nfn b() {}\r\n").unwrap();
        let crlf_hash = hash_source_tree(&[path_str.as_str()]).unwrap();
        fs::write(&file, b"fn a() {}\nfn b() {}\n").unwrap();
        let lf_hash = hash_source_tree(&[path_str.as_str()]).unwrap();
        let _ = fs::remove_dir_all(&dir);
        assert_eq!(crlf_hash, lf_hash);
    }

    #[test]
    fn test_rs_filter_in_source_tree_digest() {
        let dir = env::temp_dir()
            .join(format!("ets_rs_filter_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("lib.rs"), b"fn a() {}\n").unwrap();
        fs::write(dir.join("README.md"), b"notes\n").unwrap();
        let dir_str = dir.to_string_lossy().into_owned();
        let before = hash_source_tree(&[dir_str.as_str()]).unwrap();
        fs::write(dir.join("README.md"), b"updated notes\n").unwrap();
        let after = hash_source_tree(&[dir_str.as_str()]).unwrap();
        let _ = fs::remove_dir_all(&dir);
        assert_eq!(before, after);
    }

    #[test]
    fn test_parse_auto_args() {
        let args: Vec<String> =
            ["out.json", "--port", "/dev/cu.x", "--firmware", "fw.elf"]
                .map(String::from)
                .to_vec();
        let parsed = parse_auto_args(&args).unwrap();
        assert_eq!(parsed.artifact, PathBuf::from("out.json"));
        assert_eq!(parsed.port.as_deref(), Some("/dev/cu.x"));
        assert_eq!(parsed.firmware, Some(PathBuf::from("fw.elf")));
        assert!(parse_auto_args(&["--record".to_string()]).is_err());
        assert!(parse_auto_args(&["--port".to_string()]).is_err());
    }

    #[test]
    fn test_sha256_known_answer() {
        assert_eq!(
            sha256_hex(b"abc").unwrap(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
