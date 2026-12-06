//! Shared `HostComms` and `CPUProfiler` test doubles.

use core::cell::Cell;
use std::vec::Vec;

use crate::comms::{Command, FrameEncoder, FrameReader, HostComms};
use crate::profiler::CPUProfiler;

/// Raw `postcard` payloads in arrival order.
pub type PayloadList = Vec<Vec<u8>>;

/// Byte-queue transport: `rx` holds framed host commands and `tx` captures
/// every byte the target writes.
pub struct MockComms {
    /// Number of `close` calls.
    pub close_count: usize,
    /// Number of `close_on_failure` calls.
    pub close_on_failure_count: usize,
    /// Number of `read` calls answered with `Err("Exit loop")`; a second
    /// one panics, so a caller that discards transport errors cannot spin.
    pub exit_reads: usize,
    /// Return `Err("Exit loop")` from `read` once `rx` is drained.
    pub exit_when_empty: bool,
    /// Fail every `flush` with `Err("Flush failed")`.
    pub fail_flush: bool,
    /// Fail every `read` with `Err("Poll failed")`.
    pub fail_on_poll: bool,
    /// Number of `flush` calls.
    pub flush_count: usize,
    /// Pending host bytes.
    pub rx: Vec<u8>,
    /// Bytes written by the target.
    pub tx: Vec<u8>,
}

/// Profiler that replays `[start, end]` cycle and timer readings, counts
/// interrupt-masked sections, and panics on `exit` and `reset`.
pub struct ScriptedProfiler {
    cycles: [u64; 2],
    cycle_reads: Cell<usize>,
    /// Number of `disable_interrupts` calls.
    pub irq_masked_calls: Cell<usize>,
    nanos: [u64; 2],
    nano_reads: Cell<usize>,
}

impl MockComms {
    /// Queues `commands` as framed host input; `read` ends a server loop
    /// with `Err("Exit loop")` once they are drained.
    pub fn with_commands(commands: &[Command]) -> Self {
        let mut rx = Vec::new();
        for cmd in commands {
            let mut buf = [0u8; 64];
            let n = FrameEncoder::frame_command(cmd, &mut buf).unwrap();
            rx.extend_from_slice(buf.get(..n).unwrap_or(&[]));
        }
        Self {
            close_count: 0,
            close_on_failure_count: 0,
            exit_reads: 0,
            exit_when_empty: true,
            fail_flush: false,
            fail_on_poll: false,
            flush_count: 0,
            rx,
            tx: Vec::new(),
        }
    }

    /// Decodes the framed payloads written to `tx`.
    pub fn decoded_payloads(&self) -> PayloadList {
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

    fn close(&mut self) {
        self.close_count = self.close_count.saturating_add(1);
    }

    fn close_on_failure(&mut self) {
        self.close_on_failure_count =
            self.close_on_failure_count.saturating_add(1);
    }

    fn flush(&mut self) -> Result<(), Self::Error> {
        self.flush_count = self.flush_count.saturating_add(1);
        if self.fail_flush {
            return Err("Flush failed");
        }
        Ok(())
    }

    fn read(&mut self, buf: &mut [u8]) -> Result<usize, Self::Error> {
        if self.fail_on_poll {
            return Err("Poll failed");
        }
        if self.exit_when_empty && self.rx.is_empty() {
            assert_eq!(
                self.exit_reads, 0,
                "read after Err(\"Exit loop\"): the caller discards transport errors"
            );
            self.exit_reads = self.exit_reads.saturating_add(1);
            return Err("Exit loop");
        }
        let n = self.rx.len().min(buf.len());
        if let (Some(dst), Some(src)) = (buf.get_mut(..n), self.rx.get(..n)) {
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

impl ScriptedProfiler {
    /// Replays `cycles` and `nanos` as alternating start and end readings.
    pub const fn new(cycles: [u64; 2], nanos: [u64; 2]) -> Self {
        Self {
            cycles,
            cycle_reads: Cell::new(0),
            irq_masked_calls: Cell::new(0),
            nanos,
            nano_reads: Cell::new(0),
        }
    }

    fn next(reads: &Cell<usize>, values: [u64; 2]) -> u64 {
        let n = reads.get();
        reads.set(n.saturating_add(1));
        values.get(n & 1).copied().unwrap_or(values[1])
    }
}

impl Default for ScriptedProfiler {
    fn default() -> Self {
        Self::new([0; 2], [0; 2])
    }
}

impl CPUProfiler for ScriptedProfiler {
    type Cycles = u64;
    type Timestamp = u64;

    fn disable_interrupts<F, R>(&self, f: F) -> R
    where
        F: FnOnce() -> R,
    {
        self.irq_masked_calls
            .set(self.irq_masked_calls.get().saturating_add(1));
        f()
    }

    fn elapsed_nanos(&self, t0: u64, t1: u64) -> u64 {
        t1.wrapping_sub(t0)
    }

    fn exit(&self) -> ! {
        panic!("exit");
    }

    fn get_cycles(&self) -> u64 {
        Self::next(&self.cycle_reads, self.cycles)
    }

    fn get_sp(&self) -> usize {
        0
    }

    fn get_stack_end(&self) -> usize {
        0
    }

    fn read_timestamp(&self) -> u64 {
        Self::next(&self.nano_reads, self.nanos)
    }

    fn reset(&self) -> ! {
        panic!("reset");
    }
}

/// Serializes host unit tests that read or mutate the process-global
/// `CURRENT_SUITE` and `CURRENT_TEST` indicators.
pub fn lock_current_indices() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}
