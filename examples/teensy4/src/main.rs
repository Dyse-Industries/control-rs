#![no_std]
#![no_main]

extern crate control_rs;

use bsp::board;
use bsp::hal::usbd::{BusAdapter, EndpointMemory, EndpointState, Speed};
use teensy4_bsp as bsp;

use control_rs_ets::CortexMProfiler;
use control_rs_ets::comms::HostComms;
use control_rs_ets::server::{BoardInfo, Context};
use control_rs_macros::{ets_setup, ets_suite};
use core::sync::atomic::{AtomicU32, Ordering};
use cortex_m::peripheral::syst::SystClkSource;

use usb_device::bus::UsbBusAllocator;
use usb_device::device::{
    UsbDevice, UsbDeviceBuilder, UsbDeviceState, UsbVidPid,
};
use usbd_serial::SerialPort;

type UsbBus = UsbBusAllocator<BusAdapter>;

// --- Millisecond Counter & SysTick Interrupt Handler ---

static MILLISECONDS: AtomicU32 = AtomicU32::new(0);

#[cortex_m_rt::exception]
fn SysTick() {
    MILLISECONDS.fetch_add(1, Ordering::Relaxed);
}

// --- Communication Implementation ---
//
// `TeensyComms` implements raw byte-stream `HostComms` over the Teensy 4.1
// USB CDC virtual serial port. `Context::new` wraps `TeensyComms` in
// `FramedComms<TeensyComms>` to handle packet framing and CRC-16 verification.

struct TeensyComms {
    /// USB CDC class representing the virtual serial port.
    usb_class: SerialPort<'static, BusAdapter>,
    /// USB device manager driving the overall USB descriptor and state.
    usb_device: UsbDevice<'static, BusAdapter>,
    /// Flag indicating whether the host has configured the USB connection.
    configured: bool,
}

impl TeensyComms {
    fn poll_usb(&mut self) {
        if self.usb_device.poll(&mut [&mut self.usb_class]) {
            if self.usb_device.state() == UsbDeviceState::Configured {
                if !self.configured {
                    self.usb_device.bus().configure();
                    self.configured = true;
                }
            } else {
                self.configured = false;
            }
        }
    }
}

impl HostComms for TeensyComms {
    type Error = ();

    fn flush(&mut self) -> Result<(), ()> {
        if self.configured {
            for _ in 0..10_000 {
                self.poll_usb();
                core::hint::spin_loop();
            }
        }
        Ok(())
    }

    fn read(&mut self, buf: &mut [u8]) -> Result<usize, ()> {
        self.poll_usb();
        if self.configured {
            match self.usb_class.read(buf) {
                Ok(count) => Ok(count),
                Err(usb_device::UsbError::WouldBlock) => Ok(0),
                Err(_) => Err(()),
            }
        } else {
            Ok(0)
        }
    }

    fn write(&mut self, bytes: &[u8]) -> Result<(), ()> {
        self.poll_usb();
        if !self.configured {
            return Ok(());
        }
        let mut data = bytes;
        while !data.is_empty() {
            self.poll_usb();
            match self.usb_class.write(data) {
                Ok(written) => {
                    data = data.get(written..).unwrap_or(&[]);
                }
                Err(usb_device::UsbError::WouldBlock) => {
                    core::hint::spin_loop();
                }
                Err(_) => return Err(()),
            }
        }
        Ok(())
    }
}

// --- Test Suite Definitions ---

#[ets_suite]
/// PID controller hardware-in-the-loop test suite.
pub mod teensy_pid_suite {
    /// Closed-loop update rate in hertz.
    pub const CONTROL_FREQ_HZ: u32 = 1_000;

    /// Proportional gain setting (milli-units). Scales controller response to system error.
    pub static PROPORTIONAL_GAIN: u32 = 1500;
    /// Integral gain setting (milli-units). Minimizes steady-state tracking error over time.
    pub static INTEGRAL_GAIN: u32 = 400;
    /// Derivative gain setting (milli-units). Dampens transient response and overshoot.
    pub static DERIVATIVE_GAIN: u32 = 80;

    /// Verifies that Proportional > Integral > Derivative gains constraint holds.
    fn test_gain_inequality() {
        let kp = PROPORTIONAL_GAIN.get();
        let ki = INTEGRAL_GAIN.get();
        let kd = DERIVATIVE_GAIN.get();

        assert!(kp > ki);
        assert!(ki > kd);
    }

    /// Verifies that the proportional gain lies within the nominal tuning envelope.
    fn test_kp_bounds() {
        let kp = PROPORTIONAL_GAIN.get();
        assert!((500..=5000).contains(&kp));
    }

    /// Executes a discrete closed-loop PID step from the core control-rs library.
    fn test_core_pid_closed_loop_step() {
        use control_rs::classical_control::{AntiWindup, Pid, PidParams};

        let kp = f64::from(PROPORTIONAL_GAIN.get()) / 1000.0;
        let ki = f64::from(INTEGRAL_GAIN.get()) / 1000.0;
        let kd = f64::from(DERIVATIVE_GAIN.get()) / 1000.0;

        let mut pid = Pid::new(PidParams {
            kp,
            ki,
            kd,
            tf: 0.01,
            h: 0.001,
            u_min: -10.0,
            u_max: 10.0,
            anti_windup: AntiWindup::Clamping,
        })
        .expect("valid PID parameters");

        let u0 = pid.step(1.0, 0.0);
        assert!(u0 > 0.0);
        let u1 = pid.step(1.0, 0.5);
        assert!(u1 < u0);
    }
}

// --- Profiler Implementation for ARM Cortex-M7 (i.MX RT1062) ---

fn enable_dwt_cycle_counter() {
    unsafe {
        let core_debug_demcr = 0xE000_EDFC as *mut u32;
        let dwt_lar = 0xE000_1FB0 as *mut u32;
        let dwt_ctrl = 0xE000_1000 as *mut u32;
        let dwt_cyccnt = 0xE000_1004 as *mut u32;

        // 1. Enable DWT and ITM trace blocks via DEMCR.TRCENA
        core_debug_demcr
            .write_volatile(core_debug_demcr.read_volatile() | 0x0100_0000);
        // 2. Unlock CoreSight DWT Lock Access Register on Cortex-M7 (i.MX RT1062)
        dwt_lar.write_volatile(0xC5AC_CE55);
        // 3. Reset and enable cycle counter
        dwt_cyccnt.write_volatile(0);
        dwt_ctrl.write_volatile(dwt_ctrl.read_volatile() | 1);
    }
}

// --- Main Setup Entrypoint ---

#[ets_setup]
#[allow(dead_code)]
fn setup() -> Context<TeensyComms, CortexMProfiler> {
    let p = cortex_m::Peripherals::take().unwrap();
    let d = board::instances();

    enable_dwt_cycle_counter();

    // 1. Initialize Teensy 4.1 Board Resources
    let board::Resources {
        usb, pins, gpio2, ..
    } = board::t41(d);

    // 2. Set up the status LED (pin 13) to indicate ETS status
    let mut gpio2 = gpio2;
    let led = board::led(&mut gpio2, pins.p13);
    led.set();

    // 3. Set up the USB device stack statically
    static mut EP_MEMORY: EndpointMemory<1024> = EndpointMemory::new();
    static mut EP_STATE: EndpointState = EndpointState::max_endpoints();
    static mut USB_BUS: Option<UsbBus> = None;

    let ep_memory = unsafe { &mut *core::ptr::addr_of_mut!(EP_MEMORY) };
    let ep_state = unsafe { &mut *core::ptr::addr_of_mut!(EP_STATE) };
    let usb_bus_opt = unsafe { &mut *core::ptr::addr_of_mut!(USB_BUS) };

    const SPEED: Speed = Speed::LowFull;
    let bus_adapter = BusAdapter::with_speed(usb, ep_memory, ep_state, SPEED);

    bus_adapter.set_interrupts(false);

    let usb_bus = usb_bus_opt.insert(UsbBusAllocator::new(bus_adapter));
    let usb_class = SerialPort::new(usb_bus);

    const VID_PID: UsbVidPid = UsbVidPid(0x16c0, 0x0483);
    const PRODUCT: &str = "teensy41-ets";
    let usb_device = UsbDeviceBuilder::new(usb_bus, VID_PID)
        .product(PRODUCT)
        .device_class(usbd_serial::USB_CLASS_CDC)
        .build();

    // 4. Configure SysTick for 1 millisecond ticks
    let mut syst = p.SYST;
    syst.set_clock_source(SystClkSource::Core);
    let reload = board::ARM_FREQUENCY / 1000;
    syst.set_reload(reload - 1);
    syst.clear_current();
    syst.enable_counter();
    syst.enable_interrupt();

    let comms = TeensyComms {
        usb_class,
        usb_device,
        configured: false,
    };
    let cpu_utils = CortexMProfiler::new(board::ARM_FREQUENCY, &MILLISECONDS);
    let board_info = BoardInfo {
        board_id: 0x0401,
        core_clock_hz: board::ARM_FREQUENCY,
        fpu_flags: 0b11,
    };
    Context::new(comms, cpu_utils, board_info)
}
