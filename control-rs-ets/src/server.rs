//! On-target Server event loop, execution context, and built-in diagnostic suite.
//!
//! # Description
//!
//! This module implements the target-side `Server`, `Context`, `BoardInfo`,
//! atomic execution trackers (`CURRENT_SUITE`, `CURRENT_TEST`), and the
//! built-in self-diagnostic suite (`DIAGNOSTIC_SUITE`).
//!
//! # Core Concepts
//!
//! - **`Server`**: Processes host commands (`ListSuites`, `RunExecutable`,
//!   `SetSetting`, `TryReset`), dispatches test cases across `Profile` arms, and
//!   streams telemetry frames back to the host.
//! - **`Context`**: Bundles `FramedComms<C>`, `P: CPUProfiler`, and `BoardInfo`.
//! - **`TestIndexIndicator`**: Thread-safe atomic indicator tracking the active
//!   suite and test indices for fault attribution.

use core::sync::atomic::{AtomicIsize, Ordering};

use crate::comms::{
    Command, FramedComms, HostComms, LogMessage, MetricReport,
    PROTOCOL_VERSION, Telemetry, TestState, TestStateChange,
};
use crate::profiler::CPUProfiler;
pub use crate::profiler::TestMetrics;
use crate::settings::{Setting, SettingValue, TripleBuffer};
use crate::{
    ConstantDescriptor, ConstantInfo, ExecDescriptor, Profile, SettingInfo,
    SuiteDescriptor, SuiteInfo, TestInfo,
};

// --- Static variables ---

/// Global tracker for the currently executing suite ID.
pub static CURRENT_SUITE: TestIndexIndicator = TestIndexIndicator::new();

/// Global tracker for the currently executing test ID.
pub static CURRENT_TEST: TestIndexIndicator = TestIndexIndicator::new();

static DIAGNOSTIC_CONSTANTS: [ConstantDescriptor; 0] = [];

#[cfg(not(feature = "diagnostics-fault"))]
static DIAGNOSTIC_EXECS: [ExecDescriptor; 4] =
    [DIAG_TARE, DIAG_SPIN, DIAG_SPIN_UNMASKED, DIAG_RECURSE];

#[cfg(feature = "diagnostics-fault")]
static DIAGNOSTIC_EXECS: [ExecDescriptor; 6] = [
    DIAG_TARE,
    DIAG_SPIN,
    DIAG_SPIN_UNMASKED,
    DIAG_RECURSE,
    ExecDescriptor {
        description: "Triggers a controlled panic to verify fault attribution",
        name: "panic",
        test_fn: diag_panic,
        profile: Profile::Full,
    },
    ExecDescriptor {
        description: "Triggers a fault exception to verify trap handling",
        name: "exception",
        test_fn: diag_exception,
        profile: Profile::Full,
    },
];

static DIAGNOSTIC_SETTINGS: [Setting; 2] = [
    Setting::new(
        "spin_iters",
        "Iteration count for spin and spin_unmasked",
        &DIAG_SPIN_ITERS,
    ),
    Setting::new(
        "recurse_depth",
        "Recursion depth for recurse",
        &DIAG_RECURSE_DEPTH,
    ),
];

/// Built-in target self-diagnostic and calibration suite reserved at `suite_id = 0`
/// when the `diagnostics` feature is enabled.
pub static DIAGNOSTIC_SUITE: SuiteDescriptor = SuiteDescriptor {
    constants: &DIAGNOSTIC_CONSTANTS,
    description: "Built-in target self-diagnostic and calibration suite",
    executables: &DIAGNOSTIC_EXECS,
    name: "__ets_diagnostics",
    settings: &DIAGNOSTIC_SETTINGS,
};

const DIAG_RECURSE: ExecDescriptor = ExecDescriptor {
    description: "Recurses recurse_depth frames to calibrate stack watermark",
    name: "recurse",
    test_fn: diag_recurse,
    profile: Profile::Full,
};

/// Default recursion depth for the built-in `recurse` diagnostic case.
pub static DIAG_RECURSE_DEPTH: TripleBuffer<u32> = TripleBuffer::new(16);

const DIAG_SPIN: ExecDescriptor = ExecDescriptor {
    description: "Loops spin_iters times with interrupts masked",
    name: "spin",
    test_fn: diag_spin,
    profile: Profile::Full,
};

/// Default loop iteration count for the built-in `spin` and `spin_unmasked` diagnostic cases.
pub static DIAG_SPIN_ITERS: TripleBuffer<u32> = TripleBuffer::new(10_000);

const DIAG_SPIN_UNMASKED: ExecDescriptor = ExecDescriptor {
    description: "Loops spin_iters times with interrupts unmasked",
    name: "spin_unmasked",
    test_fn: diag_spin,
    profile: Profile::Unmasked,
};

const DIAG_TARE: ExecDescriptor = ExecDescriptor {
    description: "Measures masked harness dispatch and profiling baseline",
    name: "tare",
    test_fn: tare_noop,
    profile: Profile::Full,
};

// --- Type definitions ---

/// Result of server event loop operations.
pub type ServerResult<E> = Result<(), E>;

/// Immutable target board hardware identity constants reported in [`Telemetry::TargetInfo`].
///
/// # Safety
/// This struct does not use `unsafe` code.
///
/// # Panics
/// Instantiating or accessing `BoardInfo` does not panic.
///
/// # Example
/// ```
/// use control_rs_ets::server::BoardInfo;
/// let info = BoardInfo {
///     board_id: 0x0401,
///     core_clock_hz: 600_000_000,
///     fpu_flags: BoardInfo::derive_fpu_flags(),
/// };
/// assert_eq!(info.board_id, 0x0401);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoardInfo {
    /// Target board identifier (`0` when unknown).
    pub board_id: u16,
    /// Core clock frequency in hertz (`0` when unknown).
    pub core_clock_hz: u32,
    /// FPU capability bits: bit 0 single precision, bit 1 double precision.
    pub fpu_flags: u8,
}

/// Execution context pairing a framed host communication channel, CPU profiler,
/// and target board identity metadata.
///
/// # Safety
/// This struct does not use `unsafe` code directly.
///
/// # Panics
/// Context operations do not panic.
///
/// # Example
/// ```
/// use control_rs_ets::comms::{HostComms, SendResult};
/// use control_rs_ets::profiler::MockProfiler;
/// use control_rs_ets::server::{BoardInfo, Context};
///
/// struct DummyComms;
/// impl HostComms for DummyComms {
///     type Error = ();
///     fn flush(&mut self) -> SendResult<()> { Ok(()) }
///     fn read(&mut self, buf: &mut [u8]) -> Result<usize, ()> { let _ = buf; Ok(0) }
///     fn write(&mut self, bytes: &[u8]) -> SendResult<()> { let _ = bytes; Ok(()) }
/// }
///
/// let mut ctx = Context::new(
///     DummyComms,
///     MockProfiler,
///     BoardInfo { board_id: 0, core_clock_hz: 0, fpu_flags: 0 },
/// );
/// assert!(ctx.comms.flush().is_ok());
/// ```
pub struct Context<C, P> {
    /// Target board hardware identity metadata.
    pub board_info: BoardInfo,
    /// Framed host communication channel wrapping `C`.
    pub comms: FramedComms<C>,
    /// CPU profiling and execution utilities.
    pub cpu_utils: P,
}

/// Interactive Embedded Test Server executive.
///
/// # Safety
/// This structure does not use `unsafe` code.
///
/// # Panics
/// Server loop functions do not panic under normal operation.
///
/// # Example
/// ```
/// use control_rs_ets::comms::{HostComms, SendResult};
/// use control_rs_ets::profiler::MockProfiler;
/// use control_rs_ets::server::{BoardInfo, Context, Server};
///
/// struct DummyComms;
/// impl HostComms for DummyComms {
///     type Error = ();
///     fn flush(&mut self) -> SendResult<()> { Ok(()) }
///     fn read(&mut self, buf: &mut [u8]) -> Result<usize, ()> { let _ = buf; Ok(0) }
///     fn write(&mut self, bytes: &[u8]) -> SendResult<()> { let _ = bytes; Ok(()) }
/// }
///
/// let ctx = Context::new(
///     DummyComms,
///     MockProfiler,
///     BoardInfo { board_id: 0, core_clock_hz: 0, fpu_flags: 0 },
/// );
/// let server = Server::new(ctx, &[]);
/// assert_eq!(server.suites.len(), 0);
/// ```
pub struct Server<'a, C, P> {
    /// The execution context containing framed comms, profiler, and board info.
    pub context: Context<C, P>,
    /// The user-registered test suites.
    pub suites: &'a [&'static SuiteDescriptor],
}

/// Thread-safe atomic execution index tracker for active suite or test attribution.
///
/// # Safety
/// This struct does not use `unsafe` code.
///
/// # Panics
/// Operations do not panic.
///
/// # Example
/// ```
/// use control_rs_ets::server::TestIndexIndicator;
///
/// let indicator = TestIndexIndicator::new();
/// assert!(indicator.get().is_none());
/// indicator.set_active(5);
/// assert_eq!(indicator.get(), Some(5));
/// indicator.set_idle();
/// assert!(indicator.get().is_none());
/// ```
pub struct TestIndexIndicator {
    state: AtomicIsize,
}

impl BoardInfo {
    /// Derives FPU capability flags from the compilation target's ABI and features.
    ///
    /// Bit 0 indicates single-precision hardware floating point; bit 1 indicates
    /// double-precision hardware floating point.
    #[must_use]
    pub const fn derive_fpu_flags() -> u8 {
        Self::fpu_flags_from(
            cfg!(target_abi = "eabihf"),
            cfg!(target_feature = "f"),
            cfg!(target_feature = "d") || cfg!(target_feature = "fp64"),
        )
    }

    #[must_use]
    const fn fpu_flags_from(
        hard_float_abi: bool,
        single: bool,
        double: bool,
    ) -> u8 {
        let s = if hard_float_abi || single { 1_u8 } else { 0_u8 };
        let d = if double { 2_u8 } else { 0_u8 };
        s | d
    }
}

#[allow(clippy::type_complexity)]
impl<C: HostComms, P> Context<C, P> {
    /// Creates a new `Context`, wrapping `comms` in [`FramedComms`].
    ///
    /// # Arguments
    /// * `comms` - Raw byte-stream communication driver.
    /// * `cpu_utils` - CPU profiler implementation.
    /// * `board_info` - Target board hardware identity constants.
    ///
    /// # Returns
    /// * `Self` - Initialized context.
    #[must_use]
    pub const fn new(comms: C, cpu_utils: P, board_info: BoardInfo) -> Self {
        Self {
            board_info,
            comms: FramedComms::new(comms),
            cpu_utils,
        }
    }
}

#[allow(clippy::type_complexity)]
impl<C: HostComms, P: CPUProfiler> Context<C, P> {
    /// Reports a diagnostic error message via [`Telemetry::Log`] with a
    /// nanosecond timestamp.
    ///
    /// # Errors
    /// Propagates transport write or flush errors.
    pub fn report_error_log(
        &mut self,
        suite_id: u16,
        test_id: u16,
        msg: &'static str,
    ) -> ServerResult<C::Error> {
        let timestamp_ns = self.cpu_utils.get_nanos();
        self.comms.send_telemetry(&Telemetry::Log(LogMessage {
            payload: msg,
            suite_id,
            test_id,
            timestamp_ns,
        }))?;
        self.comms.flush()?;
        Ok(())
    }

    /// Reports a setting mutation error via [`Telemetry::Log`] with a
    /// nanosecond timestamp.
    ///
    /// # Errors
    /// Propagates transport write errors.
    pub fn report_setting_error(
        &mut self,
        suite_id: u16,
        setting_name: &str,
        err: &'static str,
    ) -> ServerResult<C::Error> {
        let timestamp_ns = self.cpu_utils.get_nanos();
        let mut err_buf = [0u8; 128];
        let pos = {
            let mut writer = crate::util::FailureBufWriter {
                buf: &mut err_buf,
                pos: 0,
            };
            let _ = core::fmt::write(
                &mut writer,
                format_args!("Failed to set setting '{setting_name}': {err}"),
            );
            writer.pos
        };
        if let Some(Ok(msg)) = err_buf.get(..pos).map(core::str::from_utf8) {
            self.comms.send_telemetry(&Telemetry::Log(LogMessage {
                payload: msg,
                suite_id,
                test_id: 0,
                timestamp_ns,
            }))?;
        }
        Ok(())
    }
}

#[allow(clippy::type_complexity)]
impl<'a, C, P> Server<'a, C, P>
where
    C: HostComms,
    P: CPUProfiler,
{
    /// Creates a new `Server` instance with the given context and user suites.
    #[must_use]
    pub const fn new(
        context: Context<C, P>,
        suites: &'a [&'static SuiteDescriptor],
    ) -> Self {
        Self { context, suites }
    }

    /// Flushes and closes the communication interface, then invokes the target
    /// exit routine.
    pub fn exit(&mut self) -> ! {
        let _ = self.context.comms.flush();
        self.context.comms.close();
        self.context.cpu_utils.exit()
    }

    /// Resolves `suite_id` against `DIAGNOSTIC_SUITE` (at index `0` when
    /// `diagnostics_enabled` is `true`) and the registered user suites slice.
    #[inline]
    #[must_use]
    fn resolve_suite_with(
        suites: &[&'static SuiteDescriptor],
        suite_id: u16,
        diagnostics_enabled: bool,
    ) -> Option<&'static SuiteDescriptor> {
        if diagnostics_enabled {
            suite_id
                .checked_sub(1)
                .map_or(Some(&DIAGNOSTIC_SUITE), |i| {
                    suites.get(usize::from(i)).copied()
                })
        } else {
            suites.get(usize::from(suite_id)).copied()
        }
    }

    #[inline]
    fn resolve_suite(&self, suite_id: u16) -> Option<&'static SuiteDescriptor> {
        Self::resolve_suite_with(
            self.suites,
            suite_id,
            cfg!(feature = "diagnostics"),
        )
    }

    /// Runs the persistent interactive server command loop.
    ///
    /// # Errors
    /// Propagates transport errors from `HostComms::{read, write, flush}`.
    pub fn run(&mut self) -> ServerResult<C::Error> {
        self.context.comms.flush()?;
        loop {
            match self.context.comms.poll_command()? {
                Some(Command::ListSuites) => {
                    self.stream_discovery()?;
                }
                Some(Command::RunExecutable { suite_id, test_id }) => {
                    self.run_test(suite_id, test_id)?;
                }
                Some(Command::SetSetting {
                    suite_id,
                    setting_id,
                    value,
                }) => {
                    self.set_setting(suite_id, setting_id, value)?;
                }
                Some(Command::TryReset) => {
                    self.context.comms.flush()?;
                    self.context.cpu_utils.reset();
                }
                None => {}
            }
            self.context.comms.flush()?;
        }
    }

    fn run_test(
        &mut self,
        suite_id: u16,
        test_id: u16,
    ) -> ServerResult<C::Error> {
        let Some(suite) = self.resolve_suite(suite_id) else {
            self.context.report_error_log(
                suite_id,
                test_id,
                "Error: RunExecutable suite_id out of range",
            )?;
            return Ok(());
        };
        let Some(exec) = suite.executables.get(usize::from(test_id)) else {
            self.context.report_error_log(
                suite_id,
                test_id,
                "Error: RunExecutable test_id out of range",
            )?;
            return Ok(());
        };

        self.context
            .comms
            .send_telemetry(&Telemetry::TestStateChange(TestStateChange {
                state: TestState::Running,
                suite_id,
                test_id,
            }))?;
        self.context.comms.flush()?;

        CURRENT_SUITE.set_active(usize::from(suite_id));
        CURRENT_TEST.set_active(usize::from(test_id));

        let metrics = match exec.profile {
            Profile::Full => {
                Some(self.context.cpu_utils.run_profiled(exec.test_fn))
            }
            Profile::Unmasked => {
                Some(self.context.cpu_utils.run_profiled_unmasked(exec.test_fn))
            }
            Profile::Off => {
                (exec.test_fn)();
                None
            }
        };

        CURRENT_SUITE.set_idle();
        CURRENT_TEST.set_idle();

        self.context
            .comms
            .send_telemetry(&Telemetry::TestStateChange(TestStateChange {
                state: TestState::Passed,
                suite_id,
                test_id,
            }))?;

        if let Some(m) = metrics {
            self.context.comms.send_telemetry(&Telemetry::MetricReport(
                MetricReport {
                    cycles: m.cycles,
                    stack_peak: m.stack_peak,
                    suite_id,
                    test_id,
                    time_ns: m.time_ns,
                },
            ))?;
        }
        self.context.comms.flush()?;

        Ok(())
    }

    fn set_setting(
        &mut self,
        suite_id: u16,
        setting_id: u16,
        value: SettingValue,
    ) -> ServerResult<C::Error> {
        let Some(suite) = self.resolve_suite(suite_id) else {
            self.context.report_error_log(
                suite_id,
                0,
                "Error: SetSetting suite_id out of range",
            )?;
            return Ok(());
        };
        let Some(setting) = suite.settings.get(usize::from(setting_id)) else {
            self.context.report_error_log(
                suite_id,
                0,
                "Error: SetSetting setting_id out of range",
            )?;
            return Ok(());
        };

        if let Err(err) = setting.set(value) {
            self.context
                .report_setting_error(suite_id, setting.name, err)?;
        }

        self.context.comms.send_telemetry(&Telemetry::SettingInfo(
            SettingInfo {
                description: setting.description,
                name: setting.name,
                setting_id,
                suite_id,
                value: setting.get(),
            },
        ))?;
        self.context.comms.flush()?;

        Ok(())
    }

    fn stream_one_suite(
        &mut self,
        suite_id: u16,
        suite: &SuiteDescriptor,
    ) -> ServerResult<C::Error> {
        self.context.comms.send_telemetry(&Telemetry::SuiteInfo(
            SuiteInfo {
                constant_count: u16::try_from(suite.constants.len())
                    .unwrap_or(u16::MAX),
                description: suite.description,
                name: suite.name,
                setting_count: u16::try_from(suite.settings.len())
                    .unwrap_or(u16::MAX),
                suite_id,
                test_count: u16::try_from(suite.executables.len())
                    .unwrap_or(u16::MAX),
            },
        ))?;

        for (test_id, exec) in (0_u16..).zip(suite.executables.iter()) {
            self.context.comms.send_telemetry(&Telemetry::TestInfo(
                TestInfo {
                    description: exec.description,
                    name: exec.name,
                    profile: exec.profile,
                    suite_id,
                    test_id,
                },
            ))?;
        }

        for (constant_id, constant) in (0_u16..).zip(suite.constants.iter()) {
            self.context.comms.send_telemetry(&Telemetry::ConstantInfo(
                ConstantInfo {
                    constant_id,
                    description: constant.description,
                    name: constant.name,
                    suite_id,
                    value: constant.value,
                },
            ))?;
        }

        for (setting_id, setting) in (0_u16..).zip(suite.settings.iter()) {
            self.context.comms.send_telemetry(&Telemetry::SettingInfo(
                SettingInfo {
                    description: setting.description,
                    name: setting.name,
                    setting_id,
                    suite_id,
                    value: setting.get(),
                },
            ))?;
        }

        Ok(())
    }

    /// Streams discovery records to the host (`TargetInfo`, suites, tests,
    /// constants, settings, and `DiscoveryComplete`).
    ///
    /// # Errors
    /// Propagates any transport write or flush errors from `FramedComms`.
    fn stream_discovery_with(
        &mut self,
        diagnostics_enabled: bool,
    ) -> ServerResult<C::Error> {
        let board = self.context.board_info;
        let info = Telemetry::TargetInfo {
            protocol_version: PROTOCOL_VERSION,
            board_id: board.board_id,
            core_clock_hz: board.core_clock_hz,
            fpu_flags: board.fpu_flags,
        };
        self.context.comms.send_telemetry(&info)?;

        if diagnostics_enabled {
            self.stream_one_suite(0, &DIAGNOSTIC_SUITE)?;
            for (suite_id, &suite) in (1_u16..).zip(self.suites.iter()) {
                self.stream_one_suite(suite_id, suite)?;
            }
        } else {
            for (suite_id, &suite) in (0_u16..).zip(self.suites.iter()) {
                self.stream_one_suite(suite_id, suite)?;
            }
        }

        self.context
            .comms
            .send_telemetry(&Telemetry::DiscoveryComplete)?;
        self.context.comms.flush()?;

        Ok(())
    }

    fn stream_discovery(&mut self) -> ServerResult<C::Error> {
        self.stream_discovery_with(cfg!(feature = "diagnostics"))
    }
}

impl Default for TestIndexIndicator {
    fn default() -> Self {
        Self::new()
    }
}

impl TestIndexIndicator {
    const IDLE_STATE: isize = -1;

    /// Returns the active suite or test index, or `None` when idle.
    pub fn get(&self) -> Option<usize> {
        let current_state = self.state.load(Ordering::Acquire);
        if current_state < 0 {
            None
        } else {
            usize::try_from(current_state).ok()
        }
    }

    /// Creates a new `TestIndexIndicator` in the idle state.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: AtomicIsize::new(Self::IDLE_STATE),
        }
    }

    /// Marks the indicator active with the given execution index.
    pub fn set_active(&self, index: usize) {
        let safe_index = isize::try_from(index).unwrap_or(Self::IDLE_STATE);
        self.state.store(safe_index, Ordering::Release);
    }

    /// Resets the indicator to the idle state.
    pub fn set_idle(&self) {
        self.state.store(Self::IDLE_STATE, Ordering::Release);
    }
}

const fn tare_noop() {}

fn diag_spin() {
    let iters = DIAG_SPIN_ITERS.get();
    for i in 0..iters {
        core::hint::black_box(i);
    }
}

#[inline(never)]
fn recurse_step(depth: u32, acc: u32) -> u32 {
    let local = [core::hint::black_box(acc); 4];
    if depth == 0 {
        return local[0];
    }
    core::hint::black_box(recurse_step(
        depth.saturating_sub(1),
        acc.wrapping_add(1),
    ))
}

fn diag_recurse() {
    let depth = DIAG_RECURSE_DEPTH.get();
    let _ = core::hint::black_box(recurse_step(depth, 1));
}

#[cfg(feature = "diagnostics-fault")]
fn diag_panic() {
    assert!(core::hint::black_box(false), "diagnostic panic injection");
}

#[cfg(feature = "diagnostics-fault")]
fn diag_exception() {
    #[cfg(all(target_os = "none", target_arch = "arm"))]
    // SAFETY: Intentional undefined instruction to verify the ETS HardFault trap handler.
    unsafe {
        core::arch::asm!("udf #0", options(nomem, nostack));
    }
    #[cfg(all(
        target_os = "none",
        any(target_arch = "riscv32", target_arch = "riscv64")
    ))]
    // SAFETY: Intentional illegal instruction to verify the ETS ExceptionHandler trap.
    unsafe {
        core::arch::asm!("unimp", options(nomem, nostack));
    }
    #[cfg(not(all(
        target_os = "none",
        any(
            target_arch = "arm",
            target_arch = "riscv32",
            target_arch = "riscv64"
        )
    )))]
    assert!(
        core::hint::black_box(false),
        "diagnostic exception injection"
    );
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::vec::Vec;

    use super::*;
    use crate::comms::{FrameEncoder, FrameReader};
    use crate::profiler::MockProfiler;

    static ARM_CALLS: AtomicUsize = AtomicUsize::new(0);
    static ARM_EXECS: [ExecDescriptor; 3] = [
        ExecDescriptor {
            description: "full arm",
            name: "case_full",
            test_fn: arm_test_fn,
            profile: Profile::Full,
        },
        ExecDescriptor {
            description: "unmasked arm",
            name: "case_unmasked",
            test_fn: arm_test_fn,
            profile: Profile::Unmasked,
        },
        ExecDescriptor {
            description: "off arm",
            name: "case_off",
            test_fn: arm_test_fn,
            profile: Profile::Off,
        },
    ];
    static ARM_SUITE: SuiteDescriptor = SuiteDescriptor {
        constants: &[],
        description: "profile arms suite",
        executables: &ARM_EXECS,
        name: "arms",
        settings: &[],
    };
    static ARM_SUITES: &[&SuiteDescriptor] = &[&ARM_SUITE];
    static GOLDEN_DIAG_CASES: [DiagCase; 4] = [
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
    static SETTING_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    static SUITES: &[&SuiteDescriptor] = &[&SUITE_DESC];
    static SUITE_CONSTANTS: [ConstantDescriptor; 1] = [ConstantDescriptor {
        description: "const_u16_desc",
        name: "const_u16",
        value: SettingValue::U16(7),
    }];
    static SUITE_DESC: SuiteDescriptor = SuiteDescriptor {
        constants: &SUITE_CONSTANTS,
        description: "mock_suite_desc",
        executables: SUITE_EXECUTABLES,
        name: "mock_suite",
        settings: &SUITE_SETTINGS,
    };
    static SUITE_EXECUTABLES: &[ExecDescriptor] = &[ExecDescriptor {
        description: "dummy_desc",
        name: "dummy_test",
        test_fn: dummy_test_fn,
        profile: Profile::Full,
    }];
    static SUITE_SETTINGS: [Setting; 1] =
        [Setting::new("test_u8", "test_u8_desc", &TEST_U8_BUF)];
    static TEST_CALLED: AtomicBool = AtomicBool::new(false);
    static TEST_U8_BUF: TripleBuffer<u8> = TripleBuffer::new(42);

    struct MockComms {
        fail_on_poll: bool,
        flush_count: usize,
        rx: Vec<u8>,
        tx: Vec<u8>,
    }

    struct ClockProfiler {
        cycles: [u64; 2],
        cycle_reads: std::cell::Cell<usize>,
        irq_masked_calls: std::cell::Cell<usize>,
        nanos: [u64; 2],
        nano_reads: std::cell::Cell<usize>,
    }

    type MockServer = Server<'static, MockComms, MockProfiler>;
    type PayloadList = Vec<Vec<u8>>;
    type RunOutcome = (ServerResult<&'static str>, MockServer);
    /// Golden diagnostic `TestInfo`: id, name, description and profile.
    type DiagCase = (u16, &'static str, &'static str, Profile);

    impl MockComms {
        fn with_commands(commands: &[Command]) -> Self {
            let mut rx = Vec::new();
            for cmd in commands {
                let mut buf = [0u8; 64];
                let n = FrameEncoder::frame_command(cmd, &mut buf).unwrap();
                rx.extend_from_slice(buf.get(..n).unwrap_or(&[]));
            }
            Self {
                fail_on_poll: false,
                flush_count: 0,
                rx,
                tx: Vec::new(),
            }
        }

        fn decoded_payloads(&self) -> PayloadList {
            let mut reader = FrameReader::new();
            let mut out = Vec::new();
            for &b in &self.tx {
                if let Some(p) = reader.handle_byte(b) {
                    out.push(p.to_vec());
                }
            }
            out
        }
    }

    impl HostComms for MockComms {
        type Error = &'static str;

        fn flush(&mut self) -> Result<(), Self::Error> {
            self.flush_count = self.flush_count.saturating_add(1);
            Ok(())
        }

        fn read(&mut self, buf: &mut [u8]) -> Result<usize, Self::Error> {
            if self.fail_on_poll {
                return Err("Poll failed");
            }
            if self.rx.is_empty() {
                return Err("Exit loop");
            }
            let n = self.rx.len().min(buf.len());
            if let (Some(dst), Some(src)) = (buf.get_mut(..n), self.rx.get(..n))
            {
                dst.copy_from_slice(src);
            }
            self.rx.drain(..n);
            Ok(n)
        }

        fn write(&mut self, bytes: &[u8]) -> Result<(), Self::Error> {
            self.tx.extend_from_slice(bytes);
            Ok(())
        }
    }

    impl ClockProfiler {
        const fn new(cycles: [u64; 2], nanos: [u64; 2]) -> Self {
            Self {
                cycles,
                cycle_reads: std::cell::Cell::new(0),
                irq_masked_calls: std::cell::Cell::new(0),
                nanos,
                nano_reads: std::cell::Cell::new(0),
            }
        }

        fn next(reads: &std::cell::Cell<usize>, values: [u64; 2]) -> u64 {
            let n = reads.get();
            reads.set(n.saturating_add(1));
            values.get(n & 1).copied().unwrap_or(values[1])
        }
    }

    impl CPUProfiler for ClockProfiler {
        type Cycles = u64;

        fn disable_interrupts<F, R>(&self, f: F) -> R
        where
            F: FnOnce() -> R,
        {
            self.irq_masked_calls
                .set(self.irq_masked_calls.get().saturating_add(1));
            f()
        }

        fn get_cycles(&self) -> u64 {
            Self::next(&self.cycle_reads, self.cycles)
        }

        fn get_nanos(&self) -> u64 {
            Self::next(&self.nano_reads, self.nanos)
        }

        fn get_sp(&self) -> usize {
            0
        }

        fn get_stack_end(&self) -> usize {
            0
        }
    }

    const fn default_board() -> BoardInfo {
        BoardInfo {
            board_id: 0,
            core_clock_hz: 0,
            fpu_flags: BoardInfo::derive_fpu_flags(),
        }
    }

    fn dummy_test_fn() {
        TEST_CALLED.store(true, Ordering::SeqCst);
    }

    fn arm_test_fn() {
        ARM_CALLS.fetch_add(1, Ordering::SeqCst);
    }

    fn lock_setting() -> std::sync::MutexGuard<'static, ()> {
        SETTING_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn run_bounded(server: MockServer) -> RunOutcome {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut server = server;
            let result = server.run();
            let _ = tx.send((result, server));
        });
        rx.recv_timeout(std::time::Duration::from_secs(5))
            .expect("the server loop did not terminate")
    }

    #[test]
    fn test_setting_value_partial_eq() {
        assert_eq!(SettingValue::Bool(true), SettingValue::Bool(true));
        assert_ne!(SettingValue::Bool(true), SettingValue::Bool(false));

        assert_eq!(SettingValue::F32(1.5), SettingValue::F32(1.5));
        assert_ne!(SettingValue::F32(1.5), SettingValue::F32(2.5));

        assert_eq!(SettingValue::I32(-10), SettingValue::I32(-10));
        assert_ne!(SettingValue::I32(-10), SettingValue::I32(10));

        assert_eq!(SettingValue::I8(-5), SettingValue::I8(-5));
        assert_ne!(SettingValue::I8(-5), SettingValue::I8(5));

        assert_eq!(SettingValue::U16(20), SettingValue::U16(20));
        assert_ne!(SettingValue::U16(20), SettingValue::U16(40));

        assert_eq!(SettingValue::U32(100), SettingValue::U32(100));
        assert_ne!(SettingValue::U32(100), SettingValue::U32(200));

        assert_eq!(SettingValue::U64(1000), SettingValue::U64(1000));
        assert_ne!(SettingValue::U64(1000), SettingValue::U64(2000));

        assert_eq!(SettingValue::U8(42), SettingValue::U8(42));
        assert_ne!(SettingValue::U8(42), SettingValue::U8(24));

        assert_ne!(SettingValue::Bool(true), SettingValue::U8(1));
        assert_ne!(SettingValue::F32(1.0), SettingValue::I32(1));
    }

    #[test]
    fn test_server_metric_report_flush_error() {
        struct FailingFlushComms {
            fail_flush: bool,
        }
        impl HostComms for FailingFlushComms {
            type Error = &'static str;
            fn flush(&mut self) -> Result<(), Self::Error> {
                if self.fail_flush {
                    Err("Flush failed")
                } else {
                    Ok(())
                }
            }
            fn read(&mut self, _buf: &mut [u8]) -> Result<usize, Self::Error> {
                Ok(0)
            }
            fn write(&mut self, _bytes: &[u8]) -> Result<(), Self::Error> {
                Ok(())
            }
        }

        let comms = FailingFlushComms { fail_flush: true };
        let mut server = Server::new(
            Context::new(comms, MockProfiler, default_board()),
            SUITES,
        );
        let user_suite_id = u16::from(cfg!(feature = "diagnostics"));
        let res = server.run_test(user_suite_id, 0);
        assert_eq!(res, Err("Flush failed"));
    }

    #[test]
    fn test_server_exit() {
        struct ExitProfiler;
        impl CPUProfiler for ExitProfiler {
            type Cycles = u64;

            fn exit(&self) -> ! {
                panic!("exit called");
            }
            fn get_cycles(&self) -> u64 {
                0
            }
            fn get_nanos(&self) -> u64 {
                0
            }
            fn get_sp(&self) -> usize {
                0
            }
            fn get_stack_end(&self) -> usize {
                0
            }
        }

        let res =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut s = Server::new(
                    Context::new(
                        MockComms::with_commands(&[]),
                        ExitProfiler,
                        default_board(),
                    ),
                    SUITES,
                );
                s.exit();
            }));
        assert!(res.is_err());
    }

    #[test]
    fn test_index_indicator() {
        let indicator = TestIndexIndicator::new();
        assert!(indicator.get().is_none());

        indicator.set_active(0);
        assert_eq!(indicator.get(), Some(0));

        indicator.set_active(5);
        assert_eq!(indicator.get(), Some(5));

        indicator.set_idle();
        assert!(indicator.get().is_none());

        let default_indicator = TestIndexIndicator::default();
        assert!(default_indicator.get().is_none());
    }

    #[test]
    fn test_host_cpu_profile_utils() {
        let utils = ClockProfiler::new([10, 85], [1_000, 2_500]);
        let metrics = utils.run_profiled(|| {});
        assert_eq!(metrics.cycles, 75);
        assert_eq!(metrics.time_ns, 1_500);
        assert_eq!(MockProfiler.get_cycles(), 0);
        assert_eq!(MockProfiler.get_nanos(), 0);
        assert_eq!(MockProfiler.get_sp(), 0);
    }

    fn decode_at(payloads: &PayloadList, idx: usize) -> Telemetry<'_> {
        postcard::from_bytes(payloads.get(idx).unwrap()).unwrap()
    }

    #[test]
    fn test_server_discovery() {
        let _guard = lock_setting();
        TEST_U8_BUF.set(42);
        let comms = MockComms::with_commands(&[Command::ListSuites]);
        let mut server = Server::new(
            Context::new(comms, MockProfiler, default_board()),
            SUITES,
        );
        server.stream_discovery_with(false).unwrap();
        let payloads = server.context.comms.inner().decoded_payloads();
        assert_eq!(payloads.len(), 6);

        let expected = [
            Telemetry::TargetInfo {
                protocol_version: PROTOCOL_VERSION,
                board_id: 0,
                core_clock_hz: 0,
                fpu_flags: BoardInfo::derive_fpu_flags(),
            },
            Telemetry::SuiteInfo(SuiteInfo {
                constant_count: 1,
                description: "mock_suite_desc",
                name: "mock_suite",
                setting_count: 1,
                suite_id: 0,
                test_count: 1,
            }),
            Telemetry::TestInfo(TestInfo {
                description: "dummy_desc",
                name: "dummy_test",
                profile: Profile::Full,
                suite_id: 0,
                test_id: 0,
            }),
            Telemetry::ConstantInfo(ConstantInfo {
                constant_id: 0,
                description: "const_u16_desc",
                name: "const_u16",
                suite_id: 0,
                value: SettingValue::U16(7),
            }),
            Telemetry::SettingInfo(SettingInfo {
                description: "test_u8_desc",
                name: "test_u8",
                setting_id: 0,
                suite_id: 0,
                value: SettingValue::U8(42),
            }),
            Telemetry::DiscoveryComplete,
        ];
        for (idx, want) in expected.iter().enumerate() {
            assert_eq!(&decode_at(&payloads, idx), want, "payload {idx}");
        }
    }

    #[test]
    fn test_golden_diagnostic_suite_discovery_stream() {
        DIAG_SPIN_ITERS.set(10_000);
        DIAG_RECURSE_DEPTH.set(16);
        let comms = MockComms::with_commands(&[]);
        let mut server = Server::new(
            Context::new(comms, MockProfiler, default_board()),
            &[],
        );
        server.stream_discovery_with(true).unwrap();

        let payloads = server.context.comms.inner().decoded_payloads();
        let expected_tests = u16::try_from(DIAGNOSTIC_EXECS.len()).unwrap();
        assert_eq!(payloads.len(), 1 + 1 + usize::from(expected_tests) + 2 + 1);

        assert_eq!(
            decode_at(&payloads, 1),
            Telemetry::SuiteInfo(SuiteInfo {
                constant_count: 0,
                description: "Built-in target self-diagnostic and calibration suite",
                name: "__ets_diagnostics",
                setting_count: 2,
                suite_id: 0,
                test_count: expected_tests,
            })
        );

        for (idx, (tid, name, description, profile)) in
            GOLDEN_DIAG_CASES.into_iter().enumerate()
        {
            assert_eq!(
                decode_at(&payloads, 2 + idx),
                Telemetry::TestInfo(TestInfo {
                    description,
                    name,
                    profile,
                    suite_id: 0,
                    test_id: tid
                })
            );
        }

        let set_base = 2 + usize::from(expected_tests);
        assert_eq!(
            decode_at(&payloads, set_base),
            Telemetry::SettingInfo(SettingInfo {
                description: "Iteration count for spin and spin_unmasked",
                name: "spin_iters",
                setting_id: 0,
                suite_id: 0,
                value: SettingValue::U32(10_000),
            })
        );
        assert_eq!(
            decode_at(&payloads, set_base + 1),
            Telemetry::SettingInfo(SettingInfo {
                description: "Recursion depth for recurse",
                name: "recurse_depth",
                setting_id: 1,
                suite_id: 0,
                value: SettingValue::U32(16),
            })
        );
    }

    #[test]
    fn test_suite_limits() {
        let resolved_0 = Server::<MockComms, MockProfiler>::resolve_suite_with(
            SUITES, 0, true,
        );
        assert_eq!(resolved_0.unwrap().name, "__ets_diagnostics");
        let resolved_1 = Server::<MockComms, MockProfiler>::resolve_suite_with(
            SUITES, 1, true,
        );
        assert_eq!(resolved_1.unwrap().name, "mock_suite");
        let resolved_max =
            Server::<MockComms, MockProfiler>::resolve_suite_with(
                SUITES,
                u16::MAX,
                true,
            );
        assert!(resolved_max.is_none());

        let comms = MockComms::with_commands(&[Command::RunExecutable {
            suite_id: u16::MAX,
            test_id: u16::MAX,
        }]);
        let (res, server) = run_bounded(Server::new(
            Context::new(comms, MockProfiler, default_board()),
            SUITES,
        ));
        assert_eq!(res, Err("Exit loop"));
        let p = server.context.comms.inner().decoded_payloads();
        assert_eq!(p.len(), 1);
        assert!(matches!(decode_at(&p, 0), Telemetry::Log(_)));
    }

    #[test]
    fn test_server_ok_to_reset() {
        struct ResetTrapProfiler;
        impl CPUProfiler for ResetTrapProfiler {
            type Cycles = u64;

            fn get_cycles(&self) -> u64 {
                0
            }
            fn get_nanos(&self) -> u64 {
                0
            }
            fn get_sp(&self) -> usize {
                0
            }
            fn get_stack_end(&self) -> usize {
                0
            }
            fn reset(&self) -> ! {
                panic!("cooperative reset invoked");
            }
        }

        let comms = MockComms::with_commands(&[Command::TryReset]);
        let mut server = Server::new(
            Context::new(comms, ResetTrapProfiler, default_board()),
            SUITES,
        );
        let res =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = server.run();
            }));
        assert!(res.is_err());
    }

    #[test]
    fn test_server_out_of_bounds() {
        let comms = MockComms::with_commands(&[
            Command::RunExecutable {
                suite_id: 99,
                test_id: 0,
            },
            Command::RunExecutable {
                suite_id: 1,
                test_id: 99,
            },
            Command::SetSetting {
                suite_id: 99,
                setting_id: 0,
                value: SettingValue::U8(0),
            },
            Command::SetSetting {
                suite_id: 1,
                setting_id: 99,
                value: SettingValue::U8(0),
            },
        ]);
        let context = Context::new(comms, MockProfiler, default_board());
        let (res, server) = run_bounded(Server::new(context, SUITES));
        assert_eq!(res, Err("Exit loop"));

        let p = server.context.comms.inner().decoded_payloads();
        assert_eq!(p.len(), 4);
        for item in &p {
            let t: Telemetry<'_> = postcard::from_bytes(item).unwrap();
            assert!(matches!(t, Telemetry::Log(_)));
        }
    }

    #[test]
    fn test_server_poll_command_error() {
        let mut comms = MockComms::with_commands(&[]);
        comms.fail_on_poll = true;
        let context = Context::new(comms, MockProfiler, default_board());
        let (res, _server) = run_bounded(Server::new(context, SUITES));
        assert_eq!(res, Err("Poll failed"));
    }

    #[test]
    fn test_server_run_test() {
        TEST_CALLED.store(false, Ordering::SeqCst);
        let user_suite_id = u16::from(cfg!(feature = "diagnostics"));
        let comms = MockComms::with_commands(&[Command::RunExecutable {
            suite_id: user_suite_id,
            test_id: 0,
        }]);
        let context = Context::new(comms, MockProfiler, default_board());
        let (res, server) = run_bounded(Server::new(context, SUITES));
        assert_eq!(res, Err("Exit loop"));
        assert!(TEST_CALLED.load(Ordering::SeqCst));

        let p = server.context.comms.inner().decoded_payloads();
        assert_eq!(p.len(), 3);

        assert_eq!(
            decode_at(&p, 0),
            Telemetry::TestStateChange(TestStateChange {
                state: TestState::Running,
                suite_id: user_suite_id,
                test_id: 0,
            })
        );
        assert_eq!(
            decode_at(&p, 1),
            Telemetry::TestStateChange(TestStateChange {
                state: TestState::Passed,
                suite_id: user_suite_id,
                test_id: 0,
            })
        );
        assert!(matches!(
            decode_at(&p, 2),
            Telemetry::MetricReport(MetricReport {
                suite_id,
                test_id: 0,
                ..
            }) if suite_id == user_suite_id
        ));
    }

    #[test]
    fn test_server_profile_arms() {
        let sid = u16::from(cfg!(feature = "diagnostics"));
        let rows = [
            (0u16, 1usize, true),
            (1u16, 0usize, true),
            (2u16, 0usize, false),
        ];

        for (tid, exp_irq_calls, exp_metric) in rows {
            ARM_CALLS.store(0, Ordering::SeqCst);
            let comms = MockComms::with_commands(&[]);
            let profiler = ClockProfiler::new([10, 50], [100, 500]);
            let mut server = Server::new(
                Context::new(comms, profiler, default_board()),
                ARM_SUITES,
            );
            server.run_test(sid, tid).unwrap();
            assert_eq!(ARM_CALLS.load(Ordering::SeqCst), 1);
            assert_eq!(
                server.context.cpu_utils.irq_masked_calls.get(),
                exp_irq_calls
            );

            let payloads = server.context.comms.inner().decoded_payloads();
            if exp_metric {
                assert_eq!(payloads.len(), 3);
                assert_eq!(
                    decode_at(&payloads, 2),
                    Telemetry::MetricReport(MetricReport {
                        cycles: 40,
                        stack_peak: 0,
                        suite_id: sid,
                        test_id: tid,
                        time_ns: 400
                    })
                );
            } else {
                assert_eq!(payloads.len(), 2);
                assert_eq!(
                    decode_at(&payloads, 1),
                    Telemetry::TestStateChange(TestStateChange {
                        state: TestState::Passed,
                        suite_id: sid,
                        test_id: tid
                    })
                );
            }
        }
    }

    #[test]
    fn test_server_set_setting() {
        let _guard = lock_setting();
        let sid = u16::from(cfg!(feature = "diagnostics"));
        let comms = MockComms::with_commands(&[Command::SetSetting {
            suite_id: sid,
            setting_id: 0,
            value: SettingValue::U8(100),
        }]);
        let context = Context::new(comms, MockProfiler, default_board());
        let (res, server) = run_bounded(Server::new(context, SUITES));
        assert_eq!(res, Err("Exit loop"));

        let p = server.context.comms.inner().decoded_payloads();
        assert_eq!(p.len(), 1);
        assert_eq!(
            decode_at(&p, 0),
            Telemetry::SettingInfo(SettingInfo {
                description: "test_u8_desc",
                name: "test_u8",
                setting_id: 0,
                suite_id: sid,
                value: SettingValue::U8(100),
            })
        );
        assert_eq!(TEST_U8_BUF.get(), 100);
        TEST_U8_BUF.set(42);
    }

    #[test]
    fn test_server_set_setting_type_mismatch() {
        let _guard = lock_setting();
        TEST_U8_BUF.set(42);
        let sid = u16::from(cfg!(feature = "diagnostics"));
        let comms = MockComms::with_commands(&[Command::SetSetting {
            suite_id: sid,
            setting_id: 0,
            value: SettingValue::U32(999),
        }]);
        let context = Context::new(comms, MockProfiler, default_board());
        let (res, server) = run_bounded(Server::new(context, SUITES));
        assert_eq!(res, Err("Exit loop"));

        let p = server.context.comms.inner().decoded_payloads();
        assert_eq!(p.len(), 2);
        assert!(matches!(decode_at(&p, 0), Telemetry::Log(_)));
        assert_eq!(
            decode_at(&p, 1),
            Telemetry::SettingInfo(SettingInfo {
                description: "test_u8_desc",
                name: "test_u8",
                setting_id: 0,
                suite_id: sid,
                value: SettingValue::U8(42),
            })
        );
        assert_eq!(TEST_U8_BUF.get(), 42);
    }

    #[test]
    fn profiling_reports_elapsed_cycles_and_nanoseconds() {
        let context = Context::new(
            MockComms::with_commands(&[]),
            ClockProfiler::new([100, 350], [2_000, 7_500]),
            default_board(),
        );
        let metrics = context.cpu_utils.run_profiled(tare_noop);
        assert_eq!(metrics.cycles, 250);
        assert_eq!(metrics.time_ns, 5_500);
        assert_eq!(metrics.stack_peak, 0);
    }

    #[test]
    fn log_timestamps_are_in_nanoseconds() {
        let mut context = Context::new(
            MockComms::with_commands(&[]),
            ClockProfiler::new([0, 0], [4_321_987, 4_321_987]),
            default_board(),
        );
        context.report_error_log(1, 2, "boom").unwrap();
        context
            .report_setting_error(3, "gain", "out of range")
            .unwrap();
        let payloads = context.comms.inner().decoded_payloads();
        let stamps: Vec<u64> = payloads
            .iter()
            .map(|payload| {
                match postcard::from_bytes::<Telemetry<'_>>(payload).unwrap() {
                    Telemetry::Log(log) => log.timestamp_ns,
                    other => panic!("expected a log, got {other:?}"),
                }
            })
            .collect();
        assert_eq!(stamps, [4_321_987, 4_321_987]);
    }

    #[test]
    fn test_server_diagnostic_suite_enabled_indexing() {
        assert_eq!(
            Server::<MockComms, MockProfiler>::resolve_suite_with(
                SUITES, 0, true
            )
            .unwrap()
            .name,
            "__ets_diagnostics"
        );
        assert_eq!(
            Server::<MockComms, MockProfiler>::resolve_suite_with(
                SUITES, 1, true
            )
            .unwrap()
            .name,
            "mock_suite"
        );
        assert!(
            Server::<MockComms, MockProfiler>::resolve_suite_with(
                SUITES, 2, true
            )
            .is_none()
        );

        let mut server = Server::new(
            Context::new(
                MockComms::with_commands(&[]),
                MockProfiler,
                default_board(),
            ),
            SUITES,
        );
        server.stream_discovery_with(true).unwrap();
        let payloads = server.context.comms.inner().decoded_payloads();
        let mut suites_seen = Vec::new();
        for p in &payloads {
            if let Telemetry::SuiteInfo(s) = postcard::from_bytes(p).unwrap() {
                suites_seen.push((
                    s.suite_id,
                    std::string::ToString::to_string(s.name),
                ));
            }
        }
        assert_eq!(
            suites_seen,
            std::vec![
                (0, std::string::ToString::to_string("__ets_diagnostics")),
                (1, std::string::ToString::to_string("mock_suite")),
            ]
        );
    }

    #[test]
    fn test_server_diagnostic_suite_disabled_indexing() {
        assert_eq!(
            Server::<MockComms, MockProfiler>::resolve_suite_with(
                SUITES, 0, false
            )
            .unwrap()
            .name,
            "mock_suite"
        );
        assert!(
            Server::<MockComms, MockProfiler>::resolve_suite_with(
                SUITES, 1, false
            )
            .is_none()
        );

        let mut server = Server::new(
            Context::new(
                MockComms::with_commands(&[]),
                MockProfiler,
                default_board(),
            ),
            SUITES,
        );
        server.stream_discovery_with(false).unwrap();
        let payloads = server.context.comms.inner().decoded_payloads();
        let mut suites_seen = Vec::new();
        for p in &payloads {
            if let Telemetry::SuiteInfo(s) = postcard::from_bytes(p).unwrap() {
                suites_seen.push((
                    s.suite_id,
                    std::string::ToString::to_string(s.name),
                ));
            }
        }
        assert_eq!(
            suites_seen,
            std::vec![(0, std::string::ToString::to_string("mock_suite"))]
        );
    }

    #[test]
    fn test_server_diagnostic_suite_out_of_bounds() {
        let mut server = Server::new(
            Context::new(
                MockComms::with_commands(&[]),
                MockProfiler,
                default_board(),
            ),
            SUITES,
        );
        server.run_test(99, 0).unwrap();
        server.run_test(0, 99).unwrap();
        server.set_setting(0, 99, SettingValue::U32(1)).unwrap();

        let payloads = server.context.comms.inner().decoded_payloads();
        assert_eq!(payloads.len(), 3);
        for p in &payloads {
            let t: Telemetry<'_> = postcard::from_bytes(p).unwrap();
            assert!(matches!(t, Telemetry::Log(_)));
        }
    }

    #[test]
    fn fpu_flags_combine_abi_single_and_double_precision() {
        assert_eq!(BoardInfo::fpu_flags_from(false, false, false), 0b00);
        assert_eq!(BoardInfo::fpu_flags_from(true, false, false), 0b01);
        assert_eq!(BoardInfo::fpu_flags_from(false, true, false), 0b01);
        assert_eq!(BoardInfo::fpu_flags_from(false, false, true), 0b10);
        assert_eq!(BoardInfo::fpu_flags_from(true, false, true), 0b11);
        assert_eq!(BoardInfo::fpu_flags_from(false, true, true), 0b11);
    }

    #[test]
    fn the_default_fpu_flags_describe_the_compilation_target() {
        let expected = BoardInfo::fpu_flags_from(
            cfg!(target_abi = "eabihf"),
            cfg!(target_feature = "f"),
            cfg!(target_feature = "d") || cfg!(target_feature = "fp64"),
        );
        assert_eq!(BoardInfo::derive_fpu_flags(), expected);
    }
}
