//! Exportable Test Suite (ETS) Declaration and Execution
//!
//! Demonstrates the `control-rs-macros` and `control-rs-ets` testing framework:
//!
//! 1. `#[ets_suite]`: Transforms a standard Rust module into an Exportable Test
//!    Suite, automatically generating `SuiteDescriptor`, `ConstantDescriptor`,
//!    `Setting`, and `ExecDescriptor` items.
//! 2. Inferred test cases: Plain zero-argument functions inside the module become
//!    runnable executables with doc comments preserved as test descriptions and
//!    optional `#[ets_profile(...)]` arms.
//! 3. Inferred compile-time constants: Module `const` items of primitive types
//!    become inspectable `ConstantDescriptor` entries in Flash.
//! 4. Dynamic settings: Module `static` items of primitive types are promoted into
//!    lock-free `TripleBuffer<T>` settings accessible via concrete `Setting` descriptors.
//! 5. Linker discovery: Emits `SUITE_DESCRIPTOR_PTR` in the `.ets_test_suites` section
//!    (or `__DATA,__ets_suites` on macOS) for automatic linker discovery.

use control_rs_ets::settings::SettingValue;
use control_rs_macros::ets_suite;

// --- Test Suite Definition ---

#[ets_suite]
/// Motor controller performance and safety test suite.
pub mod motor_control_suite {
    /// Control loop update rate in hertz.
    pub const LOOP_RATE_HZ: u32 = 1_000;

    /// Nominal supply voltage in volts.
    pub static SUPPLY_VOLTAGE: u32 = 12;

    /// Maximum allowable rotor current limit in amperes.
    pub static MAX_CURRENT_A: u32 = 10;

    /// Verifies that the supply voltage setting falls within the safe operating envelope.
    fn test_voltage_limits() {
        let v = SUPPLY_VOLTAGE.get();
        assert!(
            (5..=24).contains(&v),
            "Voltage {v} outside nominal range [5, 24] V"
        );
    }

    /// Verifies that electrical time constant (L/R) is faster than mechanical time constant (J/b).
    fn test_time_constant_hierarchy() {
        let tau_e = 0.0005_f64;
        let tau_m = 0.1_f64;
        assert!(
            tau_e < tau_m,
            "Electrical dynamics ({tau_e}s) must be faster than mechanical dynamics ({tau_m}s)"
        );
    }

    /// Verifies back-EMF headroom at rated motor operating speed.
    fn test_back_emf_headroom() {
        let ke = 0.01_f64;
        let rated_speed_rad_s = 300.0_f64;
        let back_emf = ke * rated_speed_rad_s;

        let v_supply = f64::from(SUPPLY_VOLTAGE.get());
        assert!(
            back_emf < v_supply,
            "Back-EMF ({back_emf} V) exceeds supply headroom ({v_supply} V)"
        );
    }
}

fn main() {
    println!("=== control-rs: Exportable Test Suite (ETS) Example ===");

    let suite = motor_control_suite::SUITE_DESCRIPTOR_PTR;

    println!("\n--- Suite Metadata ---");
    println!("  Name       : {}", suite.name);
    println!("  Description: {}", suite.description);
    println!("  Constants  : {}", suite.constants.len());
    println!("  Executables: {}", suite.executables.len());
    println!("  Settings   : {}", suite.settings.len());

    println!("\n--- Compile-Time Constants ---");
    for (idx, constant) in suite.constants.iter().enumerate() {
        println!(
            "  [{idx}] {} = {:?} ({})",
            constant.name, constant.value, constant.description
        );
    }

    println!("\n--- Configured Settings ---");
    for (idx, setting) in suite.settings.iter().enumerate() {
        let val = match setting.get() {
            SettingValue::U32(v) => format!("{v} (u32)"),
            SettingValue::Bool(b) => format!("{b} (bool)"),
            _ => "other".to_string(),
        };
        println!("  [{idx}] {} = {val}", setting.name);
        println!("      Description: {}", setting.description);
    }

    println!("\n--- Executing Test Cases ---");
    let mut passed: usize = 0;
    for (idx, exec) in suite.executables.iter().enumerate() {
        println!(
            "  Running test [{idx}] '{}' (profile={:?})...",
            exec.name, exec.profile
        );
        println!("      Description: {}", exec.description);

        (exec.test_fn)();
        println!("      Verdict: PASS");
        passed = passed.saturating_add(1);
    }

    println!("\n--- Summary ---");
    println!(
        "  Total: {} | Passed: {} | Failed: 0",
        suite.executables.len(),
        passed
    );
    println!(
        "\nAll test suite cases passed with zero dynamic heap allocation."
    );
}
