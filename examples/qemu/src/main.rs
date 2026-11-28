#![no_std]
#![no_main]

extern crate control_rs;

use control_rs_ets::comms::HostComms;
use control_rs_ets::server::{BoardInfo, Context};
use control_rs_macros::ets_setup;
#[cfg(feature = "user-suites")]
use control_rs_macros::ets_suite;

#[cfg(target_arch = "arm")]
use control_rs_ets::CortexMProfiler as TargetProfiler;
#[cfg(any(target_arch = "riscv32", target_arch = "riscv64"))]
use control_rs_ets::RiscvProfiler as TargetProfiler;
#[cfg(target_arch = "arm")]
use core::sync::atomic::AtomicU32;
#[cfg(all(target_arch = "arm", target_has_atomic = "8"))]
use core::sync::atomic::Ordering;

/// Sentinel byte (`0x04` EOT) sent by the host harness after all commands to
/// request a clean `Server::exit()` shutdown on QEMU.
const QEMU_EOF_BYTE: u8 = 0x04;

#[cfg(target_arch = "arm")]
static MILLISECONDS: AtomicU32 = AtomicU32::new(0);

#[cfg(all(target_arch = "arm", target_has_atomic = "8"))]
#[cortex_m_rt::exception]
fn SysTick() {
    MILLISECONDS.fetch_add(1, Ordering::Relaxed);
}

/// Emulated UART transport for QEMU `mps2-an500` (CMSDK UART0 at `0x4000_4000`)
/// and QEMU RISC-V `virt` (16550A UART0 at `0x1000_0000`).
pub struct QemuComms {
    in_frame_remaining: usize,
    len_hi: Option<u8>,
    sync_state: u8,
}

impl QemuComms {
    const fn new() -> Self {
        Self {
            in_frame_remaining: 0,
            len_hi: None,
            sync_state: 0,
        }
    }

    fn init_uart() {
        #[cfg(target_arch = "arm")]
        unsafe {
            // Enable TX (bit 0) and RX (bit 1) on CMSDK APB UART0
            let ctrl = 0x4000_4008 as *mut u32;
            core::ptr::write_volatile(ctrl, 0x03);
        }
        // Emit an unframed newline byte to signal to the host harness that UART is ready.
        Self::write_byte(b'\n');
    }

    fn try_read_byte() -> Option<u8> {
        #[cfg(target_arch = "arm")]
        unsafe {
            let state = core::ptr::read_volatile(0x4000_4004 as *const u32);
            if (state & 0x02) != 0 {
                let data = core::ptr::read_volatile(0x4000_4000 as *const u32);
                Some((data & 0xFF) as u8)
            } else {
                None
            }
        }
        #[cfg(any(target_arch = "riscv32", target_arch = "riscv64"))]
        unsafe {
            let lsr = core::ptr::read_volatile(0x1000_0005 as *const u8);
            if (lsr & 0x01) != 0 {
                Some(core::ptr::read_volatile(0x1000_0000 as *const u8))
            } else {
                None
            }
        }
    }

    fn write_byte(b: u8) {
        #[cfg(target_arch = "arm")]
        unsafe {
            let state_ptr = 0x4000_4004 as *const u32;
            let data_ptr = 0x4000_4000 as *mut u32;
            while (core::ptr::read_volatile(state_ptr) & 0x01) != 0 {
                core::hint::spin_loop();
            }
            core::ptr::write_volatile(data_ptr, u32::from(b));
        }
        #[cfg(any(target_arch = "riscv32", target_arch = "riscv64"))]
        unsafe {
            let lsr_ptr = 0x1000_0005 as *const u8;
            let thr_ptr = 0x1000_0000 as *mut u8;
            while (core::ptr::read_volatile(lsr_ptr) & 0x20) == 0 {
                core::hint::spin_loop();
            }
            core::ptr::write_volatile(thr_ptr, b);
        }
    }

    fn exit_emulator(code: u32) -> ! {
        #[cfg(target_arch = "arm")]
        unsafe {
            let status: u32 = if code == 0 { 0x0002_0026 } else { 1 };
            core::arch::asm!(
                "bkpt 0xAB",
                in("r0") 0x18_u32,
                in("r1") status,
                options(noreturn, nomem, nostack),
            );
        }
        #[cfg(any(target_arch = "riscv32", target_arch = "riscv64"))]
        unsafe {
            let finisher = 0x0010_0000 as *mut u32;
            let val = if code == 0 {
                0x5555_u32
            } else {
                (code << 16) | 0x3333_u32
            };
            core::ptr::write_volatile(finisher, val);
            loop {
                core::hint::spin_loop();
            }
        }
    }

    /// Tracks frame boundaries so `QEMU_EOF_BYTE` (`0x04`) outside a frame
    /// signals clean session termination (`Err(())` -> `server.exit()`).
    fn observe_rx_byte(&mut self, b: u8) -> Result<u8, ()> {
        if self.in_frame_remaining > 0 {
            self.in_frame_remaining = self.in_frame_remaining.saturating_sub(1);
            return Ok(b);
        }
        match self.sync_state {
            0 => {
                if b == QEMU_EOF_BYTE {
                    return Err(());
                }
                if b == 0xAA {
                    self.sync_state = 1;
                }
            }
            1 => {
                self.sync_state = if b == 0x55 { 2 } else { 0 };
            }
            2 => {
                self.len_hi = Some(b);
                self.sync_state = 3;
            }
            _ => {
                let hi = u16::from(self.len_hi.take().unwrap_or(0));
                let payload_len = usize::from((hi << 8) | u16::from(b));
                if (1..=512).contains(&payload_len) {
                    // payload + 2 CRC bytes
                    self.in_frame_remaining = payload_len.saturating_add(2);
                }
                self.sync_state = 0;
            }
        }
        Ok(b)
    }
}

impl HostComms for QemuComms {
    type Error = ();

    fn close(&mut self) {
        Self::exit_emulator(0);
    }

    fn close_on_failure(&mut self) {
        Self::exit_emulator(1);
    }

    fn flush(&mut self) -> Result<(), ()> {
        Ok(())
    }

    fn read(&mut self, buf: &mut [u8]) -> Result<usize, ()> {
        let mut count = 0_usize;
        while count < buf.len() {
            let Some(raw) = Self::try_read_byte() else {
                break;
            };
            let checked = self.observe_rx_byte(raw)?;
            if let Some(slot) = buf.get_mut(count) {
                *slot = checked;
                count = count.saturating_add(1);
            }
        }
        Ok(count)
    }

    fn write(&mut self, bytes: &[u8]) -> Result<(), ()> {
        for &b in bytes {
            Self::write_byte(b);
        }
        Ok(())
    }
}

#[cfg(feature = "user-suites")]
#[ets_suite]
/// Emulated target verification suite for `virtual-ets`.
pub mod qemu_ets_suite {
    /// Sample rate constant in hertz.
    pub const SAMPLE_RATE_HZ: u32 = 1_000;

    /// Proportional gain setting in milli-units.
    pub static GAIN_MILLI: u32 = 1_500;

    /// Verifies that `Profile::Full` masks interrupts during test execution.
    fn test_profile_full_masks_interrupts() {
        #[cfg(target_arch = "arm")]
        {
            let primask = cortex_m::register::primask::read();
            assert!(
                primask.is_inactive(),
                "interrupts must be inactive (masked via PRIMASK) under Profile::Full"
            );
        }
        #[cfg(any(target_arch = "riscv32", target_arch = "riscv64"))]
        {
            let mstatus = riscv::register::mstatus::read();
            assert!(
                !mstatus.mie(),
                "mstatus.mie must be false under Profile::Full"
            );
        }
    }

    /// Verifies that `Profile::Unmasked` leaves interrupts unmasked.
    #[ets_profile(unmasked)]
    fn test_profile_unmasked_leaves_interrupts_enabled() {
        #[cfg(target_arch = "arm")]
        {
            let primask = cortex_m::register::primask::read();
            assert!(
                primask.is_active(),
                "interrupts must be active (unmasked via PRIMASK) under Profile::Unmasked"
            );
        }
        #[cfg(any(target_arch = "riscv32", target_arch = "riscv64"))]
        {
            let mstatus = riscv::register::mstatus::read();
            assert!(
                mstatus.mie(),
                "mstatus.mie must remain true under Profile::Unmasked"
            );
        }
    }

    /// Verifies that `Profile::Off` executes without emitting a `MetricReport`.
    #[ets_profile(off)]
    fn test_profile_off_case() {
        let g = GAIN_MILLI.get();
        assert!(g >= 500);
    }

    /// Executes a discrete closed-loop PID step on the emulated target.
    fn test_pid_step() {
        use control_rs::classical_control::{AntiWindup, Pid, PidParams};

        let kp = f64::from(GAIN_MILLI.get()) / 1000.0;
        let mut pid = Pid::new(PidParams {
            kp,
            ki: 0.4,
            kd: 0.08,
            tf: 0.01,
            h: 1.0 / f64::from(SAMPLE_RATE_HZ),
            u_min: -10.0,
            u_max: 10.0,
            anti_windup: AntiWindup::Clamping,
        })
        .expect("valid PID parameters");

        let u0 = pid.step(1.0, 0.0);
        assert!(u0 > 0.0);
    }
}

#[ets_setup]
fn setup() -> Context<QemuComms, TargetProfiler> {
    QemuComms::init_uart();

    #[cfg(target_arch = "arm")]
    let (profiler, board_info) = {
        #[cfg(target_has_atomic = "8")]
        if let Some(p) = cortex_m::Peripherals::take() {
            let mut syst = p.SYST;
            syst.set_clock_source(
                cortex_m::peripheral::syst::SystClkSource::Core,
            );
            syst.set_reload(25_000 - 1);
            syst.clear_current();
            syst.enable_counter();
            syst.enable_interrupt();
        }
        let prof = TargetProfiler::new(25_000_000, &MILLISECONDS);
        let info = BoardInfo {
            board_id: 0x0500,
            core_clock_hz: 25_000_000,
            fpu_flags: BoardInfo::derive_fpu_flags(),
        };
        (prof, info)
    };

    #[cfg(any(target_arch = "riscv32", target_arch = "riscv64"))]
    let (profiler, board_info) = {
        unsafe {
            riscv::register::mstatus::set_fs(
                riscv::register::mstatus::FS::Initial,
            );
            riscv::interrupt::enable();
        }
        let prof = TargetProfiler::new(10_000_000);
        let info = BoardInfo {
            board_id: 0x5256,
            core_clock_hz: 10_000_000,
            fpu_flags: BoardInfo::derive_fpu_flags(),
        };
        (prof, info)
    };

    Context::new(QemuComms::new(), profiler, board_info)
}
