//! Utility module for target-agnostic server operations.
//!
//! # Description
//!
//! This module provides auxiliary structures and functions to support ETS
//! diagnostics, linker-section suite discovery, and panic/exception capture.
//!
//! # Core Concepts
//!
//! - **Panic Buffering**: `FailureBufWriter` formats dynamic panic messages
//!   into a fixed byte buffer without heap allocation.
//! - **Boundary Retrieval**: `get_suites` reconstructs the registered
//!   `SuiteDescriptor` slice from `.ets_test_suites` linker section pointers.
//! - **Divergent Fault Handlers**: `handle_failure` and `handle_exception`
//!   attribute crashes to the active test case, transmit forensic telemetry,
//!   and wait for a cooperative `Command::TryReset` before resetting the CPU.

use core::fmt::Write;

use crate::SuiteDescriptor;
use crate::comms::{
    Command, HostComms, PanicReport, Telemetry, TestState, TestStateChange,
};
use crate::profiler::CPUProfiler;
use crate::server::{CURRENT_SUITE, CURRENT_TEST, Context};

/// Fixed-capacity buffer writer implementing `core::fmt::Write` for zero-heap
/// panic and diagnostic string formatting.
///
/// # Safety
/// This struct does not use `unsafe` code.
///
/// # Panics
/// Writing to `FailureBufWriter` never panics; writes exceeding remaining
/// capacity return `Err(core::fmt::Error)` and leave `pos` unchanged.
///
/// # Example
/// ```
/// use control_rs_ets::util::FailureBufWriter;
/// use core::fmt::Write;
///
/// let mut buf = [0u8; 12];
/// let mut writer = FailureBufWriter { buf: &mut buf, pos: 0 };
/// write!(writer, "Hello")?;
/// assert_eq!(writer.pos, 5);
/// assert_eq!(&writer.buf[..5], b"Hello");
/// # Ok::<(), core::fmt::Error>(())
/// ```
pub struct FailureBufWriter<'a> {
    /// Mutable backing byte slice.
    pub buf: &'a mut [u8],
    /// Current write offset in bytes.
    pub pos: usize,
}

impl Write for FailureBufWriter<'_> {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let bytes = s.as_bytes();
        let len = bytes.len();
        if self.pos.saturating_add(len) > self.buf.len() {
            return Err(core::fmt::Error);
        }
        let dest = self
            .buf
            .get_mut(self.pos..self.pos.saturating_add(len))
            .ok_or(core::fmt::Error)?;
        dest.copy_from_slice(bytes);
        self.pos = self.pos.saturating_add(len);
        Ok(())
    }
}

/// Reconstructs the static slice of registered test suites from raw linker
/// section boundary pointers (`__ets_test_suites_start`, `__ets_test_suites_end`).
///
/// # Arguments
/// * `start` - Pointer to the start of `.ets_test_suites`.
/// * `end` - Pointer to the end of `.ets_test_suites`.
///
/// # Returns
/// * `&'static [&'static SuiteDescriptor]` - Reconstructed slice of suite pointers.
///
/// # Safety
/// * `start` and `end` must be valid aligned pointers bounding a contiguous,
///   immutable array of `&'static SuiteDescriptor` pointers in static memory.
///
/// # Panics
/// This function does not panic.
///
/// # Example
/// ```
/// use control_rs_ets::SuiteDescriptor;
/// use control_rs_ets::util::get_suites;
///
/// static S1: SuiteDescriptor = SuiteDescriptor {
///     constants: &[],
///     description: "d1",
///     executables: &[],
///     name: "s1",
///     settings: &[],
/// };
/// static SUITES_ARR: &[&SuiteDescriptor] = &[&S1];
/// let start = SUITES_ARR.as_ptr();
/// let end = unsafe { start.add(1) };
/// let suites = unsafe { get_suites(start, end) };
/// assert_eq!(suites.len(), 1);
/// assert_eq!(suites[0].name, "s1");
/// ```
#[must_use]
pub unsafe fn get_suites(
    start: *const &'static SuiteDescriptor,
    end: *const &'static SuiteDescriptor,
) -> &'static [&'static SuiteDescriptor] {
    let len = (end as usize)
        .saturating_sub(start as usize)
        .checked_div(core::mem::size_of::<&SuiteDescriptor>())
        .unwrap_or(0);
    // SAFETY: Caller guarantees `[start, start + len)` is a valid immutable static array.
    unsafe { core::slice::from_raw_parts(start, len) }
}

/// Target-agnostic handler for unhandled panics and assertion failures.
///
/// Permanently disables interrupts, emits `TestState::Failed` (when a test case
/// is active) and `Telemetry::TargetPanic`, waits for `Command::TryReset` when
/// `comms_ok` is `true`, and resets the processor.
///
/// # Generic Arguments
/// * `C` - Transport driver implementing [`HostComms`].
/// * `P` - Profiler implementing [`CPUProfiler`].
///
/// # Arguments
/// * `context` - Mutable reference to the server execution context.
/// * `msg` - Formatted diagnostic message.
/// * `file` - Source filename where the failure occurred.
/// * `line` - Source line number.
/// * `comms_ok` - Whether the communication link is operational.
///
/// # Safety
/// * Must be invoked only in a terminal panic or fault handler context where
///   permanently disabling interrupts and resetting the processor is safe.
///
/// # Panics
/// Never returns (`!`).
///
/// # Example
/// ```should_panic
/// # fn main() {
/// use control_rs_ets::comms::{HostComms, SendResult};
/// use control_rs_ets::profiler::CPUProfiler;
/// use control_rs_ets::server::{BoardInfo, Context};
/// use control_rs_ets::util::handle_failure;
///
/// struct DummyComms;
/// impl HostComms for DummyComms {
///     type Error = ();
///     fn flush(&mut self) -> SendResult<()> { Ok(()) }
///     fn read(&mut self, buf: &mut [u8]) -> Result<usize, ()> { let _ = buf; Ok(0) }
///     fn write(&mut self, bytes: &[u8]) -> SendResult<()> { let _ = bytes; Ok(()) }
/// }
/// struct ResettingProfiler;
/// impl CPUProfiler for ResettingProfiler {
///     type Cycles = u64;
///     type Timestamp = u64;
///     fn elapsed_nanos(&self, _t0: u64, _t1: u64) -> u64 { 0 }
///     fn get_cycles(&self) -> u64 { 0 }
///     fn get_sp(&self) -> usize { 0 }
///     fn get_stack_end(&self) -> usize { 0 }
///     fn read_timestamp(&self) -> u64 { 0 }
///     fn reset(&self) -> ! { panic!("System Reset Triggered!") }
/// }
///
/// let mut ctx = Context::new(
///     DummyComms,
///     ResettingProfiler,
///     BoardInfo { board_id: 0, core_clock_hz: 0, fpu_flags: 0 },
/// );
/// unsafe {
///     handle_failure(&mut ctx, "Failure message", "main.rs", 10, false);
/// }
/// # }
/// ```
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub unsafe fn handle_failure<C: HostComms, P: CPUProfiler>(
    context: &mut Context<C, P>,
    msg: &str,
    file: &str,
    line: u32,
    comms_ok: bool,
) -> ! {
    context.cpu_utils.disable_interrupts_permanently();

    if comms_ok {
        let suite = CURRENT_SUITE.get();
        let test = CURRENT_TEST.get();

        if let (Some(suite_id), Some(test_id)) = (
            suite.and_then(|s| u16::try_from(s).ok()),
            test.and_then(|t| u16::try_from(t).ok()),
        ) {
            let _ = context.comms.send_telemetry(&Telemetry::TestStateChange(
                TestStateChange {
                    state: TestState::Failed,
                    suite_id,
                    test_id,
                },
            ));
        }

        let _ = context.comms.send_telemetry(&Telemetry::TargetPanic(
            PanicReport {
                file,
                line,
                message: msg,
            },
        ));
        let _ = context.comms.flush();

        loop {
            let command = context.comms.poll_command().ok().flatten();
            if matches!(command, Some(Command::TryReset)) {
                break;
            }
            let _ = context.comms.flush();
            for _ in 0..1000 {
                core::hint::spin_loop();
            }
        }

        context.comms.close_on_failure();
    }

    context.cpu_utils.reset();
}

/// Target-agnostic handler for hardware exceptions (`HardFault`, RISC-V trap).
///
/// Delegates to [`handle_failure`] with `file = "exception_handler"` and
/// `line = 0`.
///
/// # Generic Arguments
/// * `C` - Transport driver implementing [`HostComms`].
/// * `P` - Profiler implementing [`CPUProfiler`].
///
/// # Arguments
/// * `context` - Mutable reference to the server execution context.
/// * `msg` - Formatted exception reason and register dump.
/// * `comms_ok` - Whether the communication link is operational.
///
/// # Safety
/// * Must be invoked only in a terminal hardware exception context.
///
/// # Panics
/// Never returns (`!`).
///
/// # Example
/// ```should_panic
/// # fn main() {
/// use control_rs_ets::comms::{HostComms, SendResult};
/// use control_rs_ets::profiler::CPUProfiler;
/// use control_rs_ets::server::{BoardInfo, Context};
/// use control_rs_ets::util::handle_exception;
///
/// struct DummyComms;
/// impl HostComms for DummyComms {
///     type Error = ();
///     fn flush(&mut self) -> SendResult<()> { Ok(()) }
///     fn read(&mut self, buf: &mut [u8]) -> Result<usize, ()> { let _ = buf; Ok(0) }
///     fn write(&mut self, bytes: &[u8]) -> SendResult<()> { let _ = bytes; Ok(()) }
/// }
/// struct ResettingProfiler;
/// impl CPUProfiler for ResettingProfiler {
///     type Cycles = u64;
///     type Timestamp = u64;
///     fn elapsed_nanos(&self, _t0: u64, _t1: u64) -> u64 { 0 }
///     fn get_cycles(&self) -> u64 { 0 }
///     fn get_sp(&self) -> usize { 0 }
///     fn get_stack_end(&self) -> usize { 0 }
///     fn read_timestamp(&self) -> u64 { 0 }
///     fn reset(&self) -> ! { panic!("System Reset Triggered!") }
/// }
///
/// let mut ctx = Context::new(
///     DummyComms,
///     ResettingProfiler,
///     BoardInfo { board_id: 0, core_clock_hz: 0, fpu_flags: 0 },
/// );
/// unsafe {
///     handle_exception(&mut ctx, "HardFault Exception", false);
/// }
/// # }
/// ```
#[allow(clippy::type_complexity)]
pub unsafe fn handle_exception<C: HostComms, P: CPUProfiler>(
    context: &mut Context<C, P>,
    msg: &str,
    comms_ok: bool,
) -> ! {
    // SAFETY: Caller upholds terminal exception context invariants required by `handle_failure`.
    unsafe {
        handle_failure(context, msg, "exception_handler", 0, comms_ok);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::BoardInfo;
    use crate::test_support::{MockComms, ScriptedProfiler};

    type EventLog =
        std::rc::Rc<std::cell::RefCell<std::vec::Vec<&'static str>>>;

    struct TraceComms {
        inner: MockComms,
        log: EventLog,
    }

    struct TraceProfiler {
        log: EventLog,
    }

    impl CPUProfiler for TraceProfiler {
        type Cycles = u64;
        type Timestamp = u64;

        fn disable_interrupts<F: FnOnce() -> R, R>(&self, f: F) -> R {
            f()
        }
        fn disable_interrupts_permanently(&self) {
            self.log.borrow_mut().push("disable_interrupts_permanently");
        }
        fn elapsed_nanos(&self, _: u64, _: u64) -> u64 {
            0
        }
        fn exit(&self) -> ! {
            panic!("exit")
        }
        fn get_cycles(&self) -> u64 {
            0
        }
        fn get_sp(&self) -> usize {
            0
        }
        fn get_stack_end(&self) -> usize {
            0
        }
        fn read_timestamp(&self) -> u64 {
            0
        }
        fn reset(&self) -> ! {
            self.log.borrow_mut().push("reset");
            panic!("reset")
        }
    }

    impl HostComms for TraceComms {
        type Error = &'static str;

        fn close_on_failure(&mut self) {
            self.log.borrow_mut().push("close_on_failure");
            self.inner.close_on_failure();
        }
        fn flush(&mut self) -> Result<(), Self::Error> {
            self.inner.flush()
        }
        fn read(&mut self, buf: &mut [u8]) -> Result<usize, Self::Error> {
            self.log.borrow_mut().push("read");
            self.inner.read(buf)
        }
        fn write(&mut self, bytes: &[u8]) -> Result<(), Self::Error> {
            self.log.borrow_mut().push("write");
            self.inner.write(bytes)
        }
    }

    const fn dummy_board() -> BoardInfo {
        BoardInfo {
            board_id: 0,
            core_clock_hz: 0,
            fpu_flags: 0,
        }
    }

    #[test]
    fn test_get_suites_fn() {
        static S1: SuiteDescriptor = SuiteDescriptor {
            constants: &[],
            description: "d1",
            executables: &[],
            name: "s1",
            settings: &[],
        };
        static S2: SuiteDescriptor = SuiteDescriptor {
            constants: &[],
            description: "d2",
            executables: &[],
            name: "s2",
            settings: &[],
        };
        static SUITES_ARR: &[&SuiteDescriptor] = &[&S1, &S2];
        let start = SUITES_ARR.as_ptr();
        let end = unsafe { start.add(2) };
        let suites = unsafe { get_suites(start, end) };
        assert_eq!(suites.len(), 2);
        assert_eq!(suites.first().unwrap().name, "s1");
        assert_eq!(suites.get(1).unwrap().name, "s2");

        let empty = unsafe { get_suites(start, start) };
        assert!(empty.is_empty());

        let reversed = unsafe { get_suites(end, start) };
        assert!(reversed.is_empty());
    }

    #[test]
    fn test_failure_buf_writer_fn() {
        let mut buf = [0u8; 10];
        let mut writer = FailureBufWriter {
            buf: &mut buf,
            pos: 0,
        };
        assert!(write!(writer, "hello").is_ok());
        assert_eq!(writer.pos, 5);
        assert_eq!(writer.buf.get(..5).unwrap(), b"hello");
        assert!(write!(writer, "world!").is_err());
    }

    #[test]
    fn test_handle_failure_comms_disabled() {
        let _guard = crate::test_support::lock_current_indices();
        let comms = MockComms::with_commands(&[]);
        let mut context =
            Context::new(comms, ScriptedProfiler::default(), dummy_board());
        let res =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                handle_failure(&mut context, "panic msg", "file.rs", 42, false);
            }));
        assert!(res.is_err());
        assert_eq!(context.comms.inner().close_on_failure_count, 0);
    }

    #[test]
    fn test_handle_failure_comms_idle() {
        let _guard = crate::test_support::lock_current_indices();
        CURRENT_SUITE.set_idle();
        CURRENT_TEST.set_idle();
        let comms = MockComms::with_commands(&[Command::TryReset]);
        let mut context =
            Context::new(comms, ScriptedProfiler::default(), dummy_board());
        let res =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                handle_failure(&mut context, "panic msg", "file.rs", 42, true);
            }));
        assert!(res.is_err());
        assert_eq!(
            context.comms.inner().close_on_failure_count,
            1,
            "the failure loop must exit through TryReset"
        );

        let payloads = context.comms.inner().decoded_payloads();
        assert_eq!(payloads.len(), 1);
        let t: Telemetry<'_> =
            postcard::from_bytes(payloads.first().unwrap()).unwrap();
        assert_eq!(
            t,
            Telemetry::TargetPanic(PanicReport {
                file: "file.rs",
                line: 42,
                message: "panic msg",
            })
        );
    }

    #[test]
    fn test_handle_failure_comms_active() {
        let _guard = crate::test_support::lock_current_indices();
        CURRENT_SUITE.set_active(1);
        CURRENT_TEST.set_active(2);
        let comms = MockComms::with_commands(&[Command::TryReset]);
        let mut context =
            Context::new(comms, ScriptedProfiler::default(), dummy_board());
        let res =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                handle_failure(&mut context, "panic msg", "file.rs", 42, true);
            }));
        assert!(res.is_err());
        assert_eq!(
            context.comms.inner().close_on_failure_count,
            1,
            "the failure loop must exit through TryReset"
        );

        let payloads = context.comms.inner().decoded_payloads();
        assert_eq!(payloads.len(), 2);
        let t0: Telemetry<'_> =
            postcard::from_bytes(payloads.first().unwrap()).unwrap();
        assert_eq!(
            t0,
            Telemetry::TestStateChange(TestStateChange {
                state: TestState::Failed,
                suite_id: 1,
                test_id: 2,
            })
        );
        let t1: Telemetry<'_> =
            postcard::from_bytes(payloads.get(1).unwrap()).unwrap();
        assert_eq!(
            t1,
            Telemetry::TargetPanic(PanicReport {
                file: "file.rs",
                line: 42,
                message: "panic msg",
            })
        );

        // Also verify max fault record partition (128 B location + 256 B message) encodes into 1 frame
        let max_file = "f".repeat(128);
        let max_msg = "m".repeat(256);
        let max_panic = Telemetry::TargetPanic(PanicReport {
            file: &max_file,
            line: u32::MAX,
            message: &max_msg,
        });
        let mut frame_buf = [0u8; crate::comms::MAX_FRAME_SIZE];
        assert!(
            crate::comms::frame_telemetry(&max_panic, &mut frame_buf).is_ok()
        );
    }

    #[test]
    fn test_handle_exception_fn() {
        let _guard = crate::test_support::lock_current_indices();
        let comms = MockComms::with_commands(&[]);
        let mut context =
            Context::new(comms, ScriptedProfiler::default(), dummy_board());
        let res =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                handle_exception(&mut context, "fault msg", false);
            }));
        assert!(res.is_err());
    }

    #[test]
    fn the_buffer_writer_fills_its_buffer_exactly_and_refuses_more() {
        let mut buf = [0u8; 5];
        let mut writer = FailureBufWriter {
            buf: &mut buf,
            pos: 0,
        };
        assert!(writer.write_str("Hello").is_ok());
        assert_eq!(writer.pos, 5);
        assert!(writer.write_str("!").is_err());
        assert_eq!(writer.pos, 5);
        assert_eq!(&buf, b"Hello");

        let mut small = [0u8; 3];
        let mut writer = FailureBufWriter {
            buf: &mut small,
            pos: 0,
        };
        assert!(writer.write_str("Hello").is_err());
        assert_eq!(writer.pos, 0);
    }

    #[test]
    fn test_handle_failure_disables_interrupts_before_poll() {
        let _guard = crate::test_support::lock_current_indices();
        CURRENT_SUITE.set_idle();
        CURRENT_TEST.set_idle();

        let log =
            std::rc::Rc::new(std::cell::RefCell::new(std::vec::Vec::new()));
        let comms = TraceComms {
            inner: MockComms::with_commands(&[Command::TryReset]),
            log: std::rc::Rc::clone(&log),
        };
        let profiler = TraceProfiler {
            log: std::rc::Rc::clone(&log),
        };
        let mut context = Context::new(comms, profiler, dummy_board());
        let res =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                handle_failure(&mut context, "panic msg", "file.rs", 42, true);
            }));
        assert!(res.is_err());

        let events = log.borrow();
        assert_eq!(
            events.first().copied(),
            Some("disable_interrupts_permanently")
        );
        assert!(events.contains(&"write"));
        assert!(events.contains(&"read"));
        let len = events.len();
        assert!(len >= 2);
        assert_eq!(events.get(len - 2).copied(), Some("close_on_failure"));
        assert_eq!(events.get(len - 1).copied(), Some("reset"));
    }
}
