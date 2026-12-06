//! Build script for the QEMU ETS target firmware (`mps2-an500` and RISC-V `virt`).
//!
//! Emits `memory.x` and `ets_suites.x` into `OUT_DIR` for both ARM Cortex-M
//! (`cortex-m-rt`) and RISC-V (`riscv-rt`) targets.

use std::env;
use std::fs;
use std::path::PathBuf;

/// `mps2-an500` memory layout.
const ARM_MEMORY_X: &str = "
MEMORY
{
  FLASH : ORIGIN = 0x00000000, LENGTH = 1024K
  RAM   : ORIGIN = 0x20000000, LENGTH = 32K
}
";

/// RISC-V `virt` memory layout and `riscv-rt` region aliases.
const RISCV_MEMORY_X: &str = "
MEMORY
{
  FLASH : ORIGIN = 0x80000000, LENGTH = 1024K
  RAM   : ORIGIN = 0x80100000, LENGTH = 32K
}

REGION_ALIAS(\"REGION_TEXT\", FLASH);
REGION_ALIAS(\"REGION_RODATA\", FLASH);
REGION_ALIAS(\"REGION_DATA\", RAM);
REGION_ALIAS(\"REGION_BSS\", RAM);
REGION_ALIAS(\"REGION_HEAP\", RAM);
REGION_ALIAS(\"REGION_STACK\", RAM);

PROVIDE(_hart_stack_size = 16K);

SECTIONS
{
  /DISCARD/ :
  {
    *(.eh_frame)
    *(.eh_frame.*)
    *(.eh_frame_hdr)
  }
}
";

fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let arm = env::var("CARGO_CFG_TARGET_ARCH").is_ok_and(|a| a == "arm");
    let (memory_x, stack_symbol, region, tail) = if arm {
        (ARM_MEMORY_X, "_stack_end = __sheap", "FLASH", "")
    } else {
        (
            RISCV_MEMORY_X,
            "_profiler_stack_start = _estack",
            "REGION_RODATA",
            "INSERT AFTER .rodata;\n",
        )
    };
    let ets_suites_x = format!(
        "
PROVIDE({stack_symbol});

SECTIONS
{{
  .ets_test_suites :
  {{
    . = ALIGN(8);
    PROVIDE_HIDDEN (__ets_test_suites_start = .);
    KEEP (*(.ets_test_suites));
    PROVIDE_HIDDEN (__ets_test_suites_end = .);
  }} > {region}
}}
{tail}"
    );
    fs::write(out.join("memory.x"), memory_x).unwrap();
    fs::write(out.join("ets_suites.x"), ets_suites_x).unwrap();

    println!("cargo:rustc-link-search={}", out.display());
    if !arm {
        println!("cargo:rustc-link-arg=-Tmemory.x");
    }
    println!("cargo:rustc-link-arg=-Tlink.x");
    println!("cargo:rustc-link-arg=-Tets_suites.x");
    println!("cargo:rerun-if-changed=build.rs");
}
