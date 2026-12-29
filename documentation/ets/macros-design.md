# Procedural Macros for Distributed Test Discovery (macros)

![Date Badge](https://img.shields.io/badge/Date-August_29,_2026-blue)
![Author Badge](https://img.shields.io/badge/Author-@MitchellDScott-blueviolet)
![Design Status Badge](https://img.shields.io/badge/Design%20Status-Shipped-blue)

### 1. Introduction

Bare-metal embedded systems lack traditional operating system loaders, making
dynamic test discovery and runtime test registration difficult. Procedural
macros provide a compile-time solution by automatically analyzing source code
and generating the underlying test registry metadata and target runtime hooks.

This design document establishes the architecture for `control-rs-macros`, a
procedural macro library containing `#[ets_suite]` and `#[ets_setup]`.
`#[ets_suite]` enables
developers to declare ETS tests, compile-time constants, and configurable
parameters directly in their
modules with zero boilerplate. Rather than requiring explicit per-item marker
attributes on every declaration, `#[ets_suite]` operates under an
inference-first contract: the suite contains what the user defines in the module
(plus the ETS wrapping), identifying zero-argument functions as test cases,
promoting primitive `const` items into inspectable compile-time constants, and
promoting primitive `static` items into lock-free triple-buffer settings. It
generates all registration hooks, wraps descriptors into a static
`SuiteDescriptor`,
and places its pointer in a custom linker section,
permitting automated discovery without a centralized registry. `#[ets_setup]`
generates the bare-metal `main`
entrypoint, wires the server context, and registers panic and hardware fault
handlers.

---

### 2. Requirements

#### 2.1 Functional Requirements

- **FR-1 - Distributed Module Annotation (#[ets_suite])**: Developers declare a
  suite by
  tagging a module with `#[ets_suite]`, generating a `SuiteDescriptor` and
  registering it in `.ets_test_suites`.
- **FR-2 - Inferred Test Case Identification**: The macro automatically
  identifies zero-argument
  functions within the module, parses optional `#[ets_profile(...)]` attributes
  (`unmasked`,
  `off`, defaulting to `Full`), and generates `ExecDescriptor` entries capturing
  name,
  doc-comment metadata, callable entry point, and profile arm.
- **FR-3 - Inferred Compile-Time Constant Identification**: The macro
  automatically identifies
  module `const` items of supported primitive types (`bool`, `u8`, `u16`, `u32`,
  `u64`, `i8`, `i32`, `f32`)
  and generates `ConstantDescriptor` entries with doc-comment metadata and
  compiled `SettingValue` values,
  registered in the suite's `constants` slice.
- **FR-4 - Static Parameter Promotion**: The macro identifies module `static`
  items of supported
  primitive types (`bool`, `u8`, `u16`, `u32`, `u64`, `i8`, `i32`, `f32`),
  rewriting them into
  `TripleBuffer<T>` statics registered in the suite's `settings` slice via
  `Setting::new` descriptors
  while passing non-primitive statics through unchanged.
- **FR-5 - Target Entrypoint and Fault Handler Generation (`#[ets_setup]`)**:
  The macro crate must provide the `#[ets_setup]` attribute macro to generate
  the bare-metal `main` entrypoint, store `addr_of_mut!(server)` into the
  `ETS_SERVER` atomic pointer, and register single-entry panic and hardware
  exception handlers that claim exclusive ownership via
  `ETS_SERVER.swap(null_mut(), AcqRel)` under `target_has_atomic = "ptr"` or an
  interrupt-masked load-and-clear via `cortex_m::interrupt::free` on ARMv6-M,
  routing diagnostics through `control-rs-ets::util`.
- **FR-6 - Ignored Module Functions**: The macro excludes functions with a
  leading underscore
  or parameters from test case generation, allowing internal helper functions
  within the module.
- **FR-7 - Compile Error Reporting**: Invalid syntax, non-inline modules,
  invalid `#[ets_setup]` signatures, and unrecognized `#[ets_profile(...)]`
  arguments produce
  spanned compiler errors pointing to the offending code without macro panics.
- **FR-8 - Collision-free suite expansion**: Separate `#[ets_suite]` modules may
  declare constants
  with identical identifiers. Generated symbols and descriptors must remain
  distinct and compile without collisions.
- **FR-9 - Direct-item inference boundary**: `#[ets_suite]` must generate
  descriptors only for
  supported items declared directly within the annotated module. Imported items
  and items from
  enclosing or nested scopes must not be inferred.

#### 2.2 Non-Functional Requirements

- **NFR-1 - Zero Static RAM at Idle**: Emitted test descriptors, constant
  descriptors, and registration
  tables reside entirely in read-only Flash/ROM (`.ets_test_suites`), consuming
  0 bytes of static RAM at idle.
- **NFR-2 - Linker Retention Safety**: Generated descriptors survive aggressive
  linker garbage collection (`--gc-sections`) via `KEEP` directives and link
  section attributes.
- **NFR-3 - Rust 2024/2027 Compliance**: Generated structures eliminate
  `static mut` usage in favor of type-safe `TripleBuffer<T>` interior mutability
  and `AtomicPtr`.

#### 2.3 Constraints

- **C-1 - Strict `#![no_std]` and Zero Runtime Allocation**: Code emitted by the
  macros compiles on bare-metal targets without standard library or dynamic heap
  allocator support.
- **C-2 - Target Architecture Independence**: `#[ets_suite]` emits
  target-agnostic Rust code, while `#[ets_setup]` emits conditional bare-metal
  entry and trap bindings for ARM Cortex-M and RISC-V.

---

### 3. Technical Overview

The procedural macros are contained within the `control-rs-macros` library. This
library depends on standard compiler crates (`proc-macro`, `syn`, `quote`) and
operates as a compiler plugin. It interacts with other workspace crates to form
the test registry and target runtime harness:

```mermaid
flowchart TD
    subgraph Host ["Host Compiler"]
        Macros["control-rs-macros (syn/quote)"]
    end

    subgraph Target ["Target Codebase"]
        UserCode["User Module (#[ets_suite]) + Setup (#[ets_setup])"]
        ETS["control-rs-ets (SuiteDescriptor, Server, util)"]
        LinkerScript["ets_suites.x (KEEP Section)"]
    end

    Macros -->|Parses & Generates| UserCode
    UserCode -->|Implements| ETS
    UserCode -->|Emits to Linker| LinkerScript
```

---

### 4. Architecture

#### 4.1. `#[ets_suite]` Module Inference and Code Generation

Serves: FR-1, FR-2, FR-3, FR-4, FR-6, FR-7, FR-8, FR-9, NFR-1, NFR-3, C-1, C-2

When the compiler encounters `#[ets_suite]` on an inline module, the macro
operates on
an inference contract: the generated suite contains what the user declared
in the module, with wrapping for ETS runtime registration. Developers do not
need
to decorate items with specific markers; the macro infers semantics from item
types
and positions:

1. **Test Case Inference & Profiling Arms**: The macro scans functions within
   the module. Every function
   without a leading underscore and without parameters is recognized as an
   executable test case.
   The macro inspects the function attributes for `#[ets_profile(...)]`:
    - `#[ets_profile(unmasked)]`: maps to `::control_rs_ets::Profile::Unmasked`.
    - `#[ets_profile(off)]`: maps to `::control_rs_ets::Profile::Off`.
    - Unannotated functions default to `::control_rs_ets::Profile::Full`.
    - Any other attribute argument emits a spanned `compile_error!`.
      The macro strips the `#[ets_profile(...)]` helper attribute before
      emitting the module items and wraps the
      function pointer, profile arm, function name, and doc comments into an
      `ExecDescriptor`
      ([test-suite-design.md](test-suite-design.md) §4.1).
2. **Compile-Time Constant Inference**: The macro scans `const` items within the
   module.
   Constants of supported primitive types (`bool`, `u8`, `u16`, `u32`, `u64`,
   `i8`, `i32`, `f32`)
   are mapped into `ConstantDescriptor` entries with their name, doc comments,
   and compiled
   `SettingValue` representation ([test-suite-design.md](test-suite-design.md)
   §4.1).
3. **Static Parameter Promotion**: The macro scans `static` items in the module
   (for example, `pub static KP: f32 = 1.2;` or
   `pub static TIMEOUT_MS: u32 = 500;`).
   Statics of supported primitive types (`bool`, `u8`, `u16`, `u32`, `u64`,
   `i8`, `i32`, `f32`)
   are rewritten into `::control_rs_ets::settings::TripleBuffer<T>` statics
   (`TripleBuffer::new(init)`)
   and registered in the suite's `settings` slice via
   `::control_rs_ets::settings::Setting::new(name, description, &NAME)`
   ([test-suite-design.md](test-suite-design.md) §4.2).
   Non-primitive statics pass through unchanged.
4. **Ignored Helper Functions**: Functions prefixed with a leading underscore
   `_` or defining
   parameters are excluded from test case generation and treated as internal
   helper routines.
5. **Registry Pointer Emission**: The macro emits static arrays for
   `CASES: [ExecDescriptor; N]`,
   `CONSTANTS: [ConstantDescriptor; M]`, and `SETTINGS: [Setting; K]`,
   constructs a static
   `SuiteDescriptor`, and places a `&'static SuiteDescriptor` in the
   `.ets_test_suites` linker section (or `__DATA,__ets_suites` on Apple
   targets):
    ```rust
    static CASES: [::control_rs_ets::ExecDescriptor; N] = [ ... ];
    static CONSTANTS: [::control_rs_ets::ConstantDescriptor; M] = [ ... ];
    static SETTINGS: [::control_rs_ets::Setting; K] = [ ... ];

    static SUITE: ::control_rs_ets::SuiteDescriptor = ::control_rs_ets::SuiteDescriptor {
        constants: &CONSTANTS,
        description: #suite_doc,
        executables: &CASES,
        name: #suite_name,
        settings: &SETTINGS,
    };

    #[cfg_attr(not(target_vendor = "apple"), unsafe(link_section = ".ets_test_suites"))]
    #[cfg_attr(target_vendor = "apple", unsafe(link_section = "__DATA,__ets_suites"))]
    #[used]
    pub static SUITE_DESCRIPTOR_PTR: &::control_rs_ets::SuiteDescriptor = &SUITE;
    ```
6. **Direct-Item Inference & Collision Safety**: The macro inspects only
   top-level items declared directly within the annotated module body
   (`item_mod.content`). `Item::Use` imports, items within nested blocks or
   modules, and enclosing scope items are ignored (`FR-9`). Emitted static
   items (`CASES`, `CONSTANTS`, `SETTINGS`, `SUITE`, `SUITE_DESCRIPTOR_PTR`)
   remain module-scoped, allowing separate `#[ets_suite]` modules with identical
   constant identifiers to expand and compile cleanly without symbol collision
   (`FR-8`).

#### 4.2. Conformance to the Suites Section ABI

Serves: FR-1, NFR-2

The expansion of `#[ets_suite]` is equivalent to the hand-written suite form of
`test-suite-design.md` §4.5. The section name, element type, linker fragment and
retention strategy are owned by `test-suite-design.md` §4.3 and §4.4; the macro
emits only the `#[used]` pointer static with `#[unsafe(link_section)]`. The
attribute is unsafe because it "allows users to place data and code into
sections of memory not expecting them" [3], which is why the macro never
chooses a section name or element type of its own.

#### 4.3. Target Entrypoint and Fault Handler Generation (`#[ets_setup]`)

Serves: FR-5, FR-7, NFR-3, C-1, C-2

To eliminate target startup and trap boilerplate on bare-metal builds
(`#[cfg(target_os = "none")]`), `#[ets_setup]` is an attribute procedural macro
applied to a hardware initialization function returning
`control_rs_ets::server::Context<C, P>` (for example,
`fn setup() -> Context<MyComms, CortexMProfiler>`), interfacing
with [ets-executive-design.md](ets-executive-design.md) §4.1 and §4.5:

1. **Context Extraction and Server Pointer**: Extracts the transport type `C`
   and profiler type `P` from the return type and emits
   `static ETS_SERVER: core::sync::atomic::AtomicPtr<Server<'static, C, P>> = AtomicPtr::new(core::ptr::null_mut());`.
   If the annotated function does not return `Context<C, P>`, the macro emits a
   spanned `compile_error!`.
2. **Entrypoint (`main`)**: Generates the bare-metal `main() -> !` entrypoint
   (`#[cortex_m_rt::entry]` on ARM, `#[riscv_rt::entry]` on RISC-V). At startup,
   `main` declares the linker section boundary symbols `__ets_test_suites_start`
   and `__ets_test_suites_end`, reconstructs the suite slice via
   `control_rs_ets::util::get_suites`
   ([test-suite-design.md](test-suite-design.md) §4.3), calls the annotated
   setup function, instantiates `Server::new(ctx, suites)`, stores `&mut server`
   into `ETS_SERVER` with `Ordering::Release`, executes `server.run()`, and
   terminates via `server.exit()`.
3. **Panic Handler (`#[panic_handler]`)**: Generates the bare-metal
   `#[panic_handler] fn panic(info: &core::panic::PanicInfo) -> !`. It formats
   the panic message into a 128-byte stack buffer using
   `control_rs_ets::util::FailureBufWriter`, claims and clears `ETS_SERVER` via
   `ETS_SERVER.swap(core::ptr::null_mut(), Ordering::AcqRel)` under
   `#[cfg(target_has_atomic = "ptr")]` (or an interrupt-masked `load`/`store`
   inside `cortex_m::interrupt::free` under
   `#[cfg(all(not(target_has_atomic = "ptr"), target_arch = "arm"))]`), and
   delegates to `control_rs_ets::util::handle_failure` to transmit the failure
   frame and reset or halt the target.
4. **Hardware Exception Handlers**: Generates bare-metal hardware fault
   handlers:
   `#[cortex_m_rt::exception] unsafe fn HardFault(ef: &cortex_m_rt::ExceptionFrame) -> !`
   on ARM (formatting `pc` and `lr` into a 128-byte stack buffer) and
   `#[unsafe(no_mangle)] unsafe fn ExceptionHandler(trap_frame: &mut riscv_rt::TrapFrame) -> !`
   on RISC-V (reading `mcause` and `mepc` CSRs into a 128-byte stack buffer).
   Both handlers claim and clear `ETS_SERVER` (with the ARMv6-M
   `cortex_m::interrupt::free` fallback on ARM) and delegate to
   `control_rs_ets::util::handle_exception`.

#### 4.4. Error Handling

- Macro expansion errors return spanned `syn::Error::to_compile_error()` token
  streams without panicking during compilation:
    - Non-inline module declarations on `#[ets_suite]` (`mod foo;`).
    - Unrecognized arguments passed to `#[ets_profile(...)]` (outside `unmasked`
      or `off`).
    - `#[ets_setup]` applied to a function whose return type is not
      `Context<C, P>`.

#### 4.5. Dependencies

| Crate         | Features                      | `no_std`              | Justification                                                                              |
|:--------------|:------------------------------|:----------------------|:-------------------------------------------------------------------------------------------|
| `proc-macro2` | default                       | N/A (host proc-macro) | Token stream manipulation across unit tests and compiler plugin boundaries.                |
| `quote`       | default                       | N/A (host proc-macro) | Quasi-quoting AST templates for descriptors and target entrypoints.                        |
| `syn`         | `full`, `parsing`, `printing` | N/A (host proc-macro) | Parsing Rust module items (`ItemMod`, `ItemFn`, `ItemStatic`, `ItemConst`) and type paths. |

---

### 5. Alternatives

* **Constructor-based runtime registries (`inventory`, `ctor`)**: Rejected on
  mechanism. `inventory` registers types from "any source file linked into your
  application" with no central list [2], but relies on runtime initialization
  functions similar to `__attribute__((constructor))` in C [2]. Its documented
  platform support is restricted to hosted operating systems; bare-metal targets
  are not supported.
* **`linkme::DistributedSlice`**: Not adopted. `linkme` handles distributed
  slices [1], but on bare metal a custom `SECTIONS` script must still place the
  section explicitly, so `linkme` would add a proc-macro dependency without
  removing linker-script work.
* **Global Compiler `-C link-dead-code` Flag**: Rejected. While it prevents test
  registry deletion, it also disables dead code elimination for the entire
  project, leading to bloated binaries that exceed the MCU's Flash capacity.

---

### 6. Verification & Validation

#### 6.1 Verification

| Condition | Requirement | Method    | Target                                                                                                                                                         | Criterion                                                                                                                                                                                                                          |
|:----------|:------------|:----------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| VC-1.1    | FR-1        | `libtest` | `control_rs_macros::tests::generate_suite_descriptors_emits_four_items`, `control_rs_macros::tests::ets_suite_impl_expands_inline_module_and_rejects_external` | `#[ets_suite]` generates valid `SuiteDescriptor` and places pointer in `.ets_test_suites` section; FR-1 holds iff this condition holds                                                                                             |
| VC-2.1    | FR-2        | `libtest` | `control_rs_macros::tests::process_test_fn_skips_helpers_and_keeps_docs`, `control_rs_macros::tests::extract_doc_string_strips_and_truncates`                  | Zero-argument functions in the module are identified as test cases and populate `ExecDescriptor` fields with doc comments and default `Profile::Full`; FR-2 holds iff both conditions hold                                         |
| VC-2.2    | FR-2        | `libtest` | `control_rs_macros::tests::process_test_fn_profile_attributes`                                                                                                 | `#[ets_profile(unmasked)]` and `#[ets_profile(off)]` map to expected `Profile` variants, and helper attributes are stripped from emitted functions                                                                                 |
| VC-3.1    | FR-3        | `libtest` | `control_rs_macros::tests::process_const_descriptor_matches_supported_types`                                                                                   | Module `const` items of supported primitive types are converted to `ConstantDescriptor` entries in the constants slice; FR-3 holds iff this condition holds                                                                        |
| VC-4.1    | FR-4        | `libtest` | `control_rs_macros::tests::process_static_setting_rewrites_supported_types`                                                                                    | Module `static` items of supported primitive types are rewritten into `TripleBuffer` statics and registered as `Setting` entries; FR-4 holds iff both conditions hold                                                              |
| VC-4.2    | FR-4        | `libtest` | `control_rs_macros::tests::qualified_self_types_are_not_settings`, `control_rs_macros::tests::atomic_wrapper_names_cover_supported_types`                      | Non-setting types pass through unchanged without false setting registration                                                                                                                                                        |
| VC-5.1    | FR-5        | `libtest` | `control_rs_macros::tests::ets_setup_and_helper_macros_expand`, `control_rs_macros::tests::extract_context_generics_parses_context_path`                       | `#[ets_setup]` extracts `Context<C, P>` generics, binds `ETS_SERVER` with `addr_of_mut!`, and emits single-entry panic/exception handlers using `.swap(` with an ARMv6-M `cortex_m::interrupt::free` fallback; FR-5 holds iff this condition holds               |
| VC-6.1    | FR-6        | `libtest` | `control_rs_macros::tests::process_test_fn_skips_parameterized_helpers`                                                                                        | Functions prefixed with an underscore or taking parameters are excluded from test case registration; FR-6 holds iff this condition holds                                                                                           |
| VC-7.1    | FR-7        | `libtest` | `control_rs_macros::tests::ets_suite_impl_expands_inline_module_and_rejects_external`, `control_rs_macros::tests::ets_setup_and_helper_macros_expand`          | Invalid syntax, non-inline module declarations, invalid `#[ets_setup]` signatures, and unrecognized `#[ets_profile]` arguments produce `compile_error!` tokens pointing to the offending code; FR-7 holds iff this condition holds |
| VC-8.1    | FR-8        | `libtest` | `control_rs_macros::tests::duplicate_const_names_in_separate_suites_compile`                                                                                   | Separate `#[ets_suite]` modules with identical constant identifiers compile with distinct descriptors and no symbol collision; FR-8 holds iff this condition holds                                                                 |
| VC-9.1    | FR-9        | `libtest` | `control_rs_macros::tests::suite_inference_ignores_outer_scope_items`                                                                                          | Generated descriptors contain only supported items declared directly within the annotated module; FR-9 holds iff this condition holds                                                                                              |
| VC-10.1   | NFR-1       | `libtest` | `control_rs_macros::tests::test_zero_static_ram_descriptors`                                                                                                   | Generated descriptors reside entirely in read-only Flash, consuming zero bytes of static RAM at idle; NFR-1 holds iff this condition holds                                                                                         |
| VC-11.1   | NFR-2       | `gate`    | `build`                                                                                                                                                        | Emitted descriptors survive `--gc-sections` under release profile linking; NFR-2 holds iff this condition holds                                                                                                                    |
| VC-12.1   | NFR-3       | `gate`    | `clippy`                                                                                                                                                       | Generated macro code eliminates `static mut` usage across all emitted structures in favor of `TripleBuffer<T>` and `AtomicPtr`; NFR-3 holds iff this condition holds                                                               |
| VC-13.1   | C-1         | `gate`    | `clippy`                                                                                                                                                       | Generated code compiles cleanly in `#![no_std]` bare-metal targets without heap allocation; C-1 holds iff this condition holds                                                                                                     |
| VC-14.1   | C-2         | `gate`    | `build`                                                                                                                                                        | Generated code compiles across all supported target architectures; C-2 holds iff this condition holds                                                                                                                              |

#### 6.2 Acceptance

| Claim                        | Oracle                                                        | Measure                                         | Bound                                                                  |
|:-----------------------------|:--------------------------------------------------------------|:------------------------------------------------|:-----------------------------------------------------------------------|
| Registration completeness    | The annotations in the source tree                            | Descriptors recovered from the ELF              | Exact set equality, no duplicates, no omissions                        |
| Retention under GC           | Same ELF linked with `--gc-sections`                          | Descriptors present                             | Unchanged from the non-GC link                                         |
| Diagnostic quality           | Invalid macro inputs in unit tests                            | Emitted `compile_error!` token stream           | Contains descriptive message, spans the offending token, no panic text |
| Allocation freedom           | Disassembly of a target build                                 | Allocator symbols reachable from generated code | 0                                                                      |
| Cross-suite collision safety | Distinct `#[ets_suite]` modules declaring identical constants | Build and symbol emission                       | Compiles cleanly with independent descriptors, zero collision          |
| Direct-item inference scope  | Module containing `use` imports and nested items              | Inferred descriptors in `SuiteDescriptor`       | Only direct module items are present in descriptor slices              |

#### 6.3 Limits

- Proc-macro hygiene against adversarial input. Compile-error tests cover
  expected misuse, not hostile token streams.
- Linker behaviour outside LLD and GNU ld. The section and script coordination
  is exercised only with the linkers the matrix uses.

### 7. Performance & Resource Considerations

* **Static Flash Storage**: Since the macro places all descriptors in
  `.ets_test_suites` marked as read-only, they reside entirely in Flash (ROM)
  and consume zero RAM during idle state.
* **Compiler Timing**: To maintain fast build times, the macro relies on minimal
  syn features and avoids complex, recursive macro expansion paths.

---

### 8. Risks & Open Questions

* **Rust compiler updates**: Shifts in compiler syntax/AST structure in future
  Rust editions could disrupt the syn-based parser. Pinning dependencies in
  Cargo.toml mitigates this.

---

### 9. Development Plan

| Phase                                               | Delivers                                                                                         | Requirements                                    | Effort | Status   |
|:----------------------------------------------------|:-------------------------------------------------------------------------------------------------|:------------------------------------------------|:-------|:---------|
| 1. Parser Core                                      | `syn` parser implementation for `#[ets_suite]`                                                   | FR-1                                            | 2 days | Complete |
| 2. Code Generation                                  | AST templates for `SuiteDescriptor` and `ExecDescriptor`                                         | FR-1, FR-2, FR-6, FR-8, FR-9, NFR-1, NFR-3, C-1 | 2 days | Complete |
| 3. Section Emission                                 | `#[used]` pointer static conforming to the suites section ABI                                    | FR-1, NFR-2, C-2                                | 1 day  | Complete |
| 4. Static Settings, Entrypoint Macros & Diagnostics | Static parameter promotion via `TripleBuffer<T>`, compile-time constants, and target entrypoints | FR-3, FR-4, FR-5, FR-7                          | 2 days | Planned  |

---

### 10. Revision History

| Revision | Date              | Author                                              | Description                                                                                                                                                                                                                                     |
|:---------|:------------------|:----------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1.0      | August 29, 2026   | @MitchellDScott                                     | Test registration and discovery macros; linker-section codegen and span diagnostics.                                                                                                                                                            |
| 1.1      | November 8, 2026  | @MitchellDScott, Claude Opus 5.5, Antigravity       | Requirement traceability matrix, #[ets_suite] static setting promotion, ExecDescriptor codegen, #[ets_setup]/ets_entrypoint!/ets_panic!/ets_exception! target macros, and spanned diagnostics. Affects C-2, FR-2, FR-3, FR-4, FR-5, FR-7, FR-8. |
| 1.2      | November 24, 2026 | @MitchellDScott, Antigravity, Gemini 4 Argon (High) | Link descriptor schemas, align fault buffers, fold target handlers into #[ets_setup], and add error and dependency sections. Affects C-2, FR-3, FR-5, FR-7, FR-8, FR-9, NFR-1.                                                                  |
| 1.3 | December 10, 2026 | @MitchellDScott, Gemini 4 Argon (High), Gemini 4 Carbon (Medium) | Renumber requirements and verification conditions contiguously, and add an ARMv6-M interrupt-free ETS_SERVER fallback in #[ets_setup]. |

---

## References

[1] D. Tolnay, *linkme*: safe cross-platform linker shenanigans. [Online].
Available: https://docs.rs/linkme. Accessed: Sep. 9, 2026.

[2] D. Tolnay, *inventory*: typed distributed plugin registration. [Online].
Available: https://docs.rs/inventory. Accessed: Sep. 9, 2026.

[3] Rust Project Developers, "Application Binary Interface," *The Rust
Reference*. [Online]. Available:
https://doc.rust-lang.org/beta/reference/abi.html. Accessed: Sep. 9, 2026.
