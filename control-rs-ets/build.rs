//! Build script for control-rs-ets crate.
//! Generates custom linker scripts for the ETS test suite execution.

use std::env;
use std::error::Error;
use std::fs::File;
use std::io::Write;
use std::path::PathBuf;

/// Build-script outcome; any I/O or environment error fails the build.
type BuildResult = Result<(), Box<dyn Error>>;

fn main() -> BuildResult {
    let out_dir = PathBuf::from(env::var("OUT_DIR")?);
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let is_riscv = arch == "riscv32" || arch == "riscv64";

    let linker_script = if is_riscv {
        "
SECTIONS
{
  .ets_test_suites :
  {
    . = ALIGN(8);
    PROVIDE_HIDDEN (__ets_test_suites_start = .);
    KEEP (*(.ets_test_suites));
    . = ALIGN(8);
    PROVIDE_HIDDEN (__ets_test_suites_end = .);
  } > REGION_RODATA
}
INSERT AFTER .rodata;

/* Calculate the absolute RAM address of the stack start */
PROVIDE(_profiler_stack_start = _stack_start - _hart_stack_size);
"
    } else {
        "
SECTIONS
{
  .ets_test_suites :
  {
    . = ALIGN(8);
    PROVIDE_HIDDEN (__ets_test_suites_start = .);
    KEEP (*(.ets_test_suites));
    . = ALIGN(8);
    PROVIDE_HIDDEN (__ets_test_suites_end = .);
  } > FLASH
}

PROVIDE(_stack_end = __sheap);
"
    };

    // Custom Linker Section for ETS Test Suites
    let mut ets_file = File::create(out_dir.join("ets_suites.x"))?;
    ets_file.write_all(linker_script.as_bytes())?;

    println!("cargo:rustc-link-search={}", out_dir.display());
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=CARGO_CFG_TARGET_ARCH");
    Ok(())
}
