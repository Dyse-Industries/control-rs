//! Embedded Test Server (ETS) testing framework for `control-rs`.
//!
//! # Description
//!
//! The `control-rs-ets` crate implements the on-target Embedded Test Server
//! (ETS) runtime, wire framing and hardware profiling hooks.
//!
//! # Core Concepts
//!
//! 1. **Server**: A persistent loop that listens for framed commands from a
//!    host, executes targeted test functions, and streams status and telemetry.
//! 2. **Descriptors & Settings**: Test suites declare immutable
//!    `SuiteDescriptor`, `ExecDescriptor`, `ConstantDescriptor`, and `Setting`
//!    records in Flash alongside lock-free `TripleBuffer<T>` parameters in RAM.
//! 3. **Hardware Profiling**: Tracks CPU clock cycles, elapsed nanoseconds, and
//!    paint-based peak stack depth using target-specific mechanisms (ARM DWT /
//!    `SysTick` or RISC-V `mcycle` / `time` CSRs).
//! 4. **Structured Telemetry**: Frames and serializes `Command` and `Telemetry`
//!    records with a `0xAA 0x55` sync header, big-endian payload length,
//!    `postcard` payload, and `CRC_16_IBM_SDLC` trailer.
//!
//! # Usage
//!
//! ```
//! use control_rs_ets::{
//!     ConstantDescriptor, ExecDescriptor, Profile, SettingsSlice, SuiteDescriptor,
//! };
//! use control_rs_ets::settings::SettingValue;
//!
//! fn dummy_test() {}
//!
//! static EXEC: ExecDescriptor = ExecDescriptor {
//!     description: "A dummy test executable",
//!     name: "dummy_test",
//!     test_fn: dummy_test,
//!     profile: Profile::Full,
//! };
//!
//! static CONSTS: [ConstantDescriptor; 1] = [ConstantDescriptor {
//!     description: "Sample constant",
//!     name: "K",
//!     value: SettingValue::U32(10),
//! }];
//!
//! static SUITE: SuiteDescriptor = SuiteDescriptor {
//!     constants: &CONSTS,
//!     description: "A suite containing dummy tests",
//!     executables: &[EXEC],
//!     name: "dummy_suite",
//!     settings: &[],
//! };
//!
//! assert_eq!(SUITE.name, "dummy_suite");
//! assert_eq!(SUITE.executables.len(), 1);
//! assert_eq!(SUITE.constants.len(), 1);
//! ```
//!
//! # Features
//!
//! - `stack-paint`: Paints unused stack memory with `0xCDCD_CDCD` sentinels to
//!   measure high-watermark stack depth.
//! - `diagnostics`: Exposes the built-in self-diagnostic suite (`suite_id = 0`)
//!   with `tare`, `spin`, `spin_unmasked`, and `recurse`.
//! - `diagnostics-fault`: Enables destructive fault-injection cases (`panic`,
//!   `exception`) in the diagnostic suite.
//!
//! # Limitations
//!
//! - **Single-Threaded Execution**: ETS executes tests sequentially on a single
//!   cooperative executive thread.
//! - **Hardware Dependency**: Low-level profiler implementations assume access
//!   to target cycle and timer registers.
//! - **No Dynamic Allocation on Target**: Target paths operate strictly under
//!   `#![no_std]` with zero heap allocation.

#![no_std]
#![allow(clippy::multiple_crate_versions)]

#[cfg(test)]
extern crate std;

#[cfg(target_arch = "arm")]
pub use profiler::CortexMProfiler;
#[cfg(any(target_arch = "riscv32", target_arch = "riscv64"))]
pub use profiler::RiscvProfiler;
pub use profiler::{CPUProfiler, CycleCount, MockProfiler, TestMetrics};
pub use server::{BoardInfo, Context, Server};
pub use settings::{Setting, SettingValue, TripleBuffer};

pub mod comms;
pub mod profiler;
pub mod server;
pub mod settings;
#[cfg(test)]
mod test_support;
pub mod util;

/// Slice of concrete [`Setting`] descriptors for a test suite.
pub type SettingsSlice = &'static [Setting];

/// Execution profiling policy for an [`ExecDescriptor`].
///
/// Selects whether the executive runs the case under interrupt-masked
/// profiling, unmasked profiling, or without metric collection.
///
/// # Safety
/// This enum does not use `unsafe` code.
///
/// # Panics
/// Using this enum does not panic.
///
/// # Example
/// ```
/// use control_rs_ets::Profile;
/// assert_eq!(Profile::default(), Profile::Full);
/// ```
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Default,
    serde::Serialize,
    serde::Deserialize,
)]
#[repr(u8)]
pub enum Profile {
    /// Interrupt-masked cycle, duration, and stack profiling.
    #[default]
    Full = 0,
    /// Interrupt-unmasked cycle, duration, and stack profiling.
    Unmasked = 1,
    /// Bare execution with profiling and `MetricReport` omitted.
    Off = 2,
}

/// Describes a single test or benchmark executable in Flash.
///
/// # Safety
/// This struct does not use `unsafe` code.
///
/// # Panics
/// Instantiating or accessing this struct does not panic.
///
/// # Example
/// ```
/// use control_rs_ets::{ExecDescriptor, Profile};
/// fn my_test() {}
/// let exec = ExecDescriptor {
///     description: "A simple unit test",
///     name: "my_test",
///     test_fn: my_test,
///     profile: Profile::Full,
/// };
/// assert_eq!(exec.name, "my_test");
/// ```
#[derive(Debug, Clone, Copy)]
pub struct ExecDescriptor {
    /// The doc-comment description of the test.
    pub description: &'static str,
    /// The name of the test executable.
    pub name: &'static str,
    /// A function pointer to the test executable.
    pub test_fn: fn(),
    /// The profiling policy for this executable.
    pub profile: Profile,
}

/// Describes an inspectable compile-time constant in Flash.
///
/// # Safety
/// This struct does not use `unsafe` code.
///
/// # Panics
/// Instantiating or accessing this struct does not panic.
///
/// # Example
/// ```
/// use control_rs_ets::ConstantDescriptor;
/// use control_rs_ets::settings::SettingValue;
/// let c = ConstantDescriptor {
///     description: "Supply rail in volts",
///     name: "SUPPLY_V",
///     value: SettingValue::U32(12),
/// };
/// assert_eq!(c.name, "SUPPLY_V");
/// ```
#[derive(Debug, Clone, Copy)]
pub struct ConstantDescriptor {
    /// The doc-comment description of the constant.
    pub description: &'static str,
    /// The identifier name of the constant.
    pub name: &'static str,
    /// The compiled constant value.
    pub value: SettingValue,
}

/// Describes a registered test suite in Flash.
///
/// Aggregates test executables, inspectable compile-time constants, and
/// runtime-tunable settings.
///
/// # Safety
/// This struct does not use `unsafe` code.
///
/// # Panics
/// Instantiating or accessing this struct does not panic.
///
/// # Example
/// ```
/// use control_rs_ets::{ExecDescriptor, Profile, SuiteDescriptor};
/// fn test_a() {}
/// static EXECS: &[ExecDescriptor] = &[ExecDescriptor {
///     description: "Test A",
///     name: "test_a",
///     test_fn: test_a,
///     profile: Profile::Full,
/// }];
/// static SUITE: SuiteDescriptor = SuiteDescriptor {
///     constants: &[],
///     description: "Example Test Suite",
///     executables: EXECS,
///     name: "my_suite",
///     settings: &[],
/// };
/// assert_eq!(SUITE.executables.len(), 1);
/// ```
#[derive(Debug, Clone, Copy)]
pub struct SuiteDescriptor {
    /// A slice of inspectable compile-time constants in this suite.
    pub constants: &'static [ConstantDescriptor],
    /// The doc-comment description of the test suite.
    pub description: &'static str,
    /// A slice of test executables in this suite.
    pub executables: &'static [ExecDescriptor],
    /// The name of the test suite.
    pub name: &'static str,
    /// A slice of configurable settings for this suite.
    pub settings: SettingsSlice,
}

/// Borrowed wire-transfer view of a discovered test suite.
///
/// # Safety
/// This struct does not use `unsafe` code.
///
/// # Panics
/// Instantiating or serializing this struct does not panic.
///
/// # Example
/// ```
/// use control_rs_ets::SuiteInfo;
/// let info = SuiteInfo {
///     constant_count: 1,
///     description: "Suite docs",
///     name: "suite",
///     setting_count: 2,
///     suite_id: 0,
///     test_count: 3,
/// };
/// assert_eq!(info.test_count, 3);
/// ```
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SuiteInfo<'a> {
    /// The number of compile-time constants in the suite.
    pub constant_count: u16,
    /// The doc-comment description of the suite.
    pub description: &'a str,
    /// The name of the suite.
    pub name: &'a str,
    /// The number of configurable settings in the suite.
    pub setting_count: u16,
    /// The ID assigned to this suite.
    pub suite_id: u16,
    /// The number of tests in the suite.
    pub test_count: u16,
}

/// Borrowed wire-transfer view of a discovered test case.
///
/// # Safety
/// This struct does not use `unsafe` code.
///
/// # Panics
/// Instantiating or serializing this struct does not panic.
///
/// # Example
/// ```
/// use control_rs_ets::{Profile, TestInfo};
/// let info = TestInfo {
///     description: "Case docs",
///     name: "case",
///     profile: Profile::Full,
///     suite_id: 0,
///     test_id: 1,
/// };
/// assert_eq!(info.profile, Profile::Full);
/// ```
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TestInfo<'a> {
    /// The doc-comment description of the test.
    pub description: &'a str,
    /// The name of the test.
    pub name: &'a str,
    /// The profiling policy of the test.
    pub profile: Profile,
    /// The ID of the suite containing this test.
    pub suite_id: u16,
    /// The ID assigned to this test.
    pub test_id: u16,
}

/// Borrowed wire-transfer view of a discovered compile-time constant.
///
/// # Safety
/// This struct does not use `unsafe` code.
///
/// # Panics
/// Instantiating or serializing this struct does not panic.
///
/// # Example
/// ```
/// use control_rs_ets::ConstantInfo;
/// use control_rs_ets::settings::SettingValue;
/// let info = ConstantInfo {
///     constant_id: 0,
///     description: "Constant docs",
///     name: "K",
///     suite_id: 0,
///     value: SettingValue::U32(5),
/// };
/// assert_eq!(info.value, SettingValue::U32(5));
/// ```
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ConstantInfo<'a> {
    /// The ID assigned to this constant within the suite.
    pub constant_id: u16,
    /// The doc-comment description of the constant.
    pub description: &'a str,
    /// The name of the constant.
    pub name: &'a str,
    /// The ID of the suite containing this constant.
    pub suite_id: u16,
    /// The compiled value of the constant.
    pub value: SettingValue,
}

/// Borrowed wire-transfer view of a discovered runtime-tunable setting.
///
/// # Safety
/// This struct does not use `unsafe` code.
///
/// # Panics
/// Instantiating or serializing this struct does not panic.
///
/// # Example
/// ```
/// use control_rs_ets::SettingInfo;
/// use control_rs_ets::settings::SettingValue;
/// let info = SettingInfo {
///     description: "Setting docs",
///     name: "GAIN",
///     setting_id: 0,
///     suite_id: 0,
///     value: SettingValue::U32(100),
/// };
/// assert_eq!(info.name, "GAIN");
/// ```
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SettingInfo<'a> {
    /// The doc-comment description of the setting.
    pub description: &'a str,
    /// The name of the setting.
    pub name: &'a str,
    /// The ID assigned to this setting.
    pub setting_id: u16,
    /// The ID of the suite containing this setting.
    pub suite_id: u16,
    /// The current value of the setting.
    pub value: SettingValue,
}

#[cfg(test)]
mod tests {
    use core::mem::{needs_drop, size_of};
    use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    use super::{
        ConstantDescriptor, ExecDescriptor, Profile, Setting, SettingValue,
        SuiteDescriptor, SuiteInfo, TripleBuffer,
    };
    use crate::comms::{Telemetry, frame_telemetry};

    static CASE_INVOKED: AtomicBool = AtomicBool::new(false);
    static EXTERNAL_GLOBAL: AtomicU32 = AtomicU32::new(77);

    fn sample_case_fn() {
        CASE_INVOKED.store(true, Ordering::Relaxed);
    }

    fn external_reader_fn() {
        let _ = EXTERNAL_GLOBAL.load(Ordering::Relaxed);
    }

    #[test]
    fn test_exec_descriptor_metadata() {
        CASE_INVOKED.store(false, Ordering::Relaxed);
        let desc = ExecDescriptor {
            description: "Verifies step response settling time.",
            name: "step_settling",
            test_fn: sample_case_fn,
            profile: Profile::Full,
        };
        assert_eq!(desc.name, "step_settling");
        assert_eq!(desc.description, "Verifies step response settling time.");
        assert_eq!(desc.profile, Profile::Full);
        (desc.test_fn)();
        assert!(CASE_INVOKED.load(Ordering::Relaxed));
    }

    #[test]
    fn test_constant_descriptor_metadata() {
        const NOMINAL_HZ: u32 = 1000;
        const BUF_LEN: usize = NOMINAL_HZ as usize / 100;
        static CONST_DESC: ConstantDescriptor = ConstantDescriptor {
            description: "Control loop frequency in Hz.",
            name: "NOMINAL_HZ",
            value: SettingValue::U32(NOMINAL_HZ),
        };
        let arr = [0u8; BUF_LEN];
        assert_eq!(arr.len(), 10);
        assert_eq!(CONST_DESC.name, "NOMINAL_HZ");
        assert_eq!(CONST_DESC.description, "Control loop frequency in Hz.");
        assert_eq!(CONST_DESC.value, SettingValue::U32(1000));
    }

    #[test]
    fn test_duplicate_constant_names_in_distinct_suites() {
        static C_A: [ConstantDescriptor; 1] = [ConstantDescriptor {
            description: "Suite A rail",
            name: "SUPPLY_VOLTAGE",
            value: SettingValue::U32(12),
        }];
        static C_B: [ConstantDescriptor; 1] = [ConstantDescriptor {
            description: "Suite B rail",
            name: "SUPPLY_VOLTAGE",
            value: SettingValue::U32(24),
        }];
        static SUITE_A: SuiteDescriptor = SuiteDescriptor {
            constants: &C_A,
            description: "Suite A",
            executables: &[],
            name: "suite_a",
            settings: &[],
        };
        static SUITE_B: SuiteDescriptor = SuiteDescriptor {
            constants: &C_B,
            description: "Suite B",
            executables: &[],
            name: "suite_b",
            settings: &[],
        };

        let ca = SUITE_A.constants.first().unwrap();
        let cb = SUITE_B.constants.first().unwrap();
        assert_eq!(ca.name, "SUPPLY_VOLTAGE");
        assert_eq!(cb.name, "SUPPLY_VOLTAGE");
        assert_eq!(ca.value, SettingValue::U32(12));
        assert_eq!(cb.value, SettingValue::U32(24));
    }

    #[test]
    fn test_external_globals_are_not_suite_metadata() {
        static LOCAL_BUF: TripleBuffer<u32> = TripleBuffer::new(5);
        static LOCAL_SET: [Setting; 1] =
            [Setting::new("LOCAL_BUF", "Suite-local setting", &LOCAL_BUF)];
        static CASES: [ExecDescriptor; 1] = [ExecDescriptor {
            description: "Reads external state",
            name: "reads_external",
            test_fn: external_reader_fn,
            profile: Profile::Full,
        }];
        static SUITE: SuiteDescriptor = SuiteDescriptor {
            constants: &[],
            description: "Boundary check suite",
            executables: &CASES,
            name: "boundary_suite",
            settings: &LOCAL_SET,
        };

        (SUITE.executables.first().unwrap().test_fn)();
        assert!(SUITE.constants.is_empty());
        assert_eq!(SUITE.settings.len(), 1);
        assert_eq!(SUITE.settings.first().unwrap().name, "LOCAL_BUF");
    }

    #[test]
    fn test_flash_descriptor_sizes() {
        static CASES: [ExecDescriptor; 1] = [ExecDescriptor {
            description: "Const Flash case",
            name: "flash_case",
            test_fn: sample_case_fn,
            profile: Profile::Full,
        }];
        static SUITE: SuiteDescriptor = SuiteDescriptor {
            constants: &[],
            description: "Const Flash suite",
            executables: &CASES,
            name: "flash_suite",
            settings: &[],
        };
        assert!(!needs_drop::<ExecDescriptor>());
        assert!(!needs_drop::<ConstantDescriptor>());
        assert!(!needs_drop::<Setting>());
        assert!(!needs_drop::<SuiteDescriptor>());

        let w = size_of::<usize>();
        let suite_with_ptr =
            size_of::<SuiteDescriptor>() + size_of::<&SuiteDescriptor>();
        assert!(suite_with_ptr <= 11 * w);
        assert!(size_of::<ExecDescriptor>() <= 6 * w);
        assert!(size_of::<Setting>() <= 7 * w);
        assert!(size_of::<ConstantDescriptor>() <= 4 * w + 16);

        assert_eq!(SUITE.name, "flash_suite");
        assert_eq!(SUITE.executables.len(), 1);
        assert!(SUITE.settings.is_empty());
    }

    #[test]
    fn test_descriptor_string_bounds() {
        let max_name = "n".repeat(64);
        let max_desc = "d".repeat(384);
        let info = Telemetry::SuiteInfo(SuiteInfo {
            constant_count: u16::MAX,
            description: &max_desc,
            name: &max_name,
            setting_count: u16::MAX,
            suite_id: u16::MAX,
            test_count: u16::MAX,
        });
        let mut buf = [0u8; crate::comms::MAX_FRAME_SIZE];
        let framed_len = frame_telemetry(&info, &mut buf)
            .expect("max bounds fit in 1 frame");
        assert!(framed_len <= crate::comms::MAX_FRAME_SIZE);
    }
}
