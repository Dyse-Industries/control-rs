# `qemu-ets`

Bare-metal Embedded Test Server firmware for QEMU virtual targets:

- ARM Cortex-M7 (`mps2-an500`): `thumbv7em-none-eabihf`, `thumbv7em-none-eabi`
  (plus compile check on `thumbv6m-none-eabi`)
- RISC-V (`virt`): `riscv32imac-unknown-none-elf`, `riscv64gc-unknown-none-elf`

Driven over emulated UART stdio by the repo-level `diagnostic_session` host
example (`cargo run --example diagnostic_session -- --virtual-ets`).
