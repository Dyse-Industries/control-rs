//! Build script for the QEMU ETS target firmware (`mps2-an500` and RISC-V `virt`).
//!
//! Emits `memory.x` and `ets_suites.x` into `OUT_DIR` for both ARM Cortex-M
//! (`cortex-m-rt`) and RISC-V (`riscv-rt`) targets.

use std::env;
use std::fs::File;
use std::io::Write;
use std::path::PathBuf;

fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();

    let mut memory_x = File::create(out.join("memory.x")).unwrap();
    let mut ets_x = File::create(out.join("ets_suites.x")).unwrap();

    if target_arch == "arm" {
        memory_x
            .write_all(
                b"
MEMORY
{
  FLASH : ORIGIN = 0x00000000, LENGTH = 1024K
  RAM   : ORIGIN = 0x20000000, LENGTH = 32K
}
",
            )
            .unwrap();

        ets_x
            .write_all(
                b"
PROVIDE(_stack_end = __sheap);

SECTIONS
{
  .ets_test_suites :
  {
    . = ALIGN(8);
    PROVIDE_HIDDEN (__ets_test_suites_start = .);
    KEEP (*(.ets_test_suites));
    PROVIDE_HIDDEN (__ets_test_suites_end = .);
  } > FLASH
}
",
            )
            .unwrap();
    } else {
        memory_x
            .write_all(
                b"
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
",
            )
            .unwrap();

        ets_x
            .write_all(
                b"
PROVIDE(_profiler_stack_start = _estack);

SECTIONS
{
  .ets_test_suites :
  {
    . = ALIGN(8);
    PROVIDE_HIDDEN (__ets_test_suites_start = .);
    KEEP (*(.ets_test_suites));
    PROVIDE_HIDDEN (__ets_test_suites_end = .);
  } > REGION_RODATA
}
INSERT AFTER .rodata;
",
            )
            .unwrap();
    }

    println!("cargo:rustc-link-search={}", out.display());
    if target_arch != "arm" {
        println!("cargo:rustc-link-arg=-Tmemory.x");
    }
    println!("cargo:rustc-link-arg=-Tlink.x");
    println!("cargo:rustc-link-arg=-Tets_suites.x");
    println!("cargo:rerun-if-changed=build.rs");
}
