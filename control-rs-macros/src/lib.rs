//! Procedural macros for `control-rs` Embedded Test Server (ETS) firmware.
//!
//! | Macro | Generates |
//! |:--|:--|
//! | `#[ets_suite]` | Suite descriptor, constants, settings, and case registration in `.ets_test_suites` |
//! | `#[ets_setup]` | Target `main` that runs the server with the returned `Context` |
//! | `ets_entrypoint!` | Target `main` for a given setup function |
//! | `ets_panic!` | Panic handler that reports the failure to the host and resets |
//! | `ets_exception!` | Exception handler |
//!
//! Firmware usage: `examples/qemu` and `examples/teensy4` in the repository.

use proc_macro::TokenStream;
use quote::{format_ident, quote};
use syn::{Item, ItemConst, ItemFn, ItemMod, ItemStatic, parse_quote};

/// Parsed compile-time constant metadata for `ConstantDescriptor` emission.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ConstSpec {
    /// Extracted doc comment string (truncated to 160 chars).
    doc: String,
    /// Constant identifier.
    ident: syn::Ident,
    /// `SettingValue` enum variant name (for example, `"U32"` or `"F32"`).
    variant: &'static str,
}

/// Profiling isolation mode parsed from `#[ets_profile(...)]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProfileArm {
    /// Interrupts masked, cycle/time/stack metrics reported (`Profile::Full`).
    Full,
    /// No interrupt masking, no stack painting, no `MetricReport` (`Profile::Off`).
    Off,
    /// Interrupts unmasked, cycle/time/stack metrics reported (`Profile::Unmasked`).
    Unmasked,
}

/// Parsed mutable setting metadata for `TripleBuffer<T>` and `Setting::new` emission.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SettingSpec {
    /// Extracted doc comment string (truncated to 160 chars).
    doc: String,
    /// Static setting identifier.
    ident: syn::Ident,
}

/// Aggregated inferred items inside an `#[ets_suite]` module.
#[derive(Default)]
struct SuiteItems {
    /// Inferred compile-time constants.
    constants: Vec<ConstSpec>,
    /// Inferred triple-buffered settings.
    settings: Vec<SettingSpec>,
    /// Inferred zero-argument test cases.
    tests: Vec<TestCaseSpec>,
}

/// Parsed test function metadata for `ExecDescriptor` emission.
#[derive(Debug, Clone, PartialEq, Eq)]
struct TestCaseSpec {
    /// Extracted doc comment string (truncated to 160 chars).
    doc: String,
    /// Function identifier.
    ident: syn::Ident,
    /// Profiling arm for the executable.
    profile: ProfileArm,
}

/// Result alias for optional parsed test case metadata.
type TestCaseResult = syn::Result<Option<TestCaseSpec>>;

/// Helper to extract doc comments from syn attributes, strip compiler-injected leading space,
/// and truncate to a maximum of 160 characters (appending `...` if truncated).
fn extract_doc_string(attrs: &[syn::Attribute]) -> String {
    let mut docs = Vec::new();
    for attr in attrs {
        if attr.path().is_ident("doc")
            && let syn::Meta::NameValue(syn::MetaNameValue {
                value:
                    syn::Expr::Lit(syn::ExprLit {
                        lit: syn::Lit::Str(lit_str),
                        ..
                    }),
                ..
            }) = &attr.meta
        {
            let val = lit_str.value();
            let trimmed = val.strip_prefix(' ').unwrap_or(&val);
            docs.push(trimmed.to_string());
        }
    }
    let full_doc = docs.join("\n");
    let full_doc = full_doc.trim();
    if full_doc.chars().count() > 160 {
        let truncated: String = full_doc.chars().take(157).collect();
        format!("{truncated}...")
    } else {
        full_doc.to_string()
    }
}

/// Checks if a given `syn::Type` is a supported primitive setting or constant type.
/// Returns the corresponding `SettingValue` variant name if matched.
fn setting_value_variant_name(ty: &syn::Type) -> Option<&'static str> {
    let path = match ty {
        syn::Type::Path(type_path) if type_path.qself.is_none() => {
            &type_path.path
        }
        _ => return None,
    };

    let ident = &path.segments.last()?.ident;

    match ident.to_string().as_str() {
        "u8" => Some("U8"),
        "u16" => Some("U16"),
        "u32" => Some("U32"),
        "u64" => Some("U64"),
        "i8" => Some("I8"),
        "i32" => Some("I32"),
        "bool" => Some("Bool"),
        "f32" => Some("F32"),
        _ => None,
    }
}

/// If the `const` item has a supported primitive type, returns its `ConstSpec`
/// for registration in the suite's `CONSTANTS` slice.
fn process_const_descriptor(item_const: &ItemConst) -> Option<ConstSpec> {
    let variant = setting_value_variant_name(&item_const.ty)?;
    let doc = extract_doc_string(&item_const.attrs);
    Some(ConstSpec {
        doc,
        ident: item_const.ident.clone(),
        variant,
    })
}

/// If the `static` item matches a supported primitive setting type, rewrites it
/// into a `TripleBuffer<T>` static and returns its `SettingSpec`.
fn process_static_setting(item_static: &mut ItemStatic) -> Option<SettingSpec> {
    setting_value_variant_name(&item_static.ty)?;

    let vis = item_static.vis.clone();
    let name_ident = item_static.ident.clone();
    let ty = (*item_static.ty).clone();
    let init_expr = item_static.expr.clone();
    let attrs = item_static.attrs.clone();
    let setting_doc = extract_doc_string(&attrs);

    let new_static: ItemStatic = parse_quote! {
        #(#attrs)*
        #vis static #name_ident: ::control_rs_ets::settings::TripleBuffer<#ty> =
            ::control_rs_ets::settings::TripleBuffer::new(#init_expr);
    };

    *item_static = new_static;

    Some(SettingSpec {
        doc: setting_doc,
        ident: name_ident,
    })
}

/// Parses and strips `#[ets_profile(...)]` attributes from a function.
fn extract_and_strip_profile_attr(
    attrs: &mut Vec<syn::Attribute>,
) -> syn::Result<ProfileArm> {
    let mut profile = ProfileArm::Full;
    let mut keep = Vec::with_capacity(attrs.len());

    for attr in attrs.drain(..) {
        if attr.path().is_ident("ets_profile") {
            let arg: syn::Ident = attr.parse_args().map_err(|_| {
                syn::Error::new_spanned(
                    &attr,
                    "expected `#[ets_profile(unmasked)]` or `#[ets_profile(off)]`",
                )
            })?;
            match arg.to_string().as_str() {
                "unmasked" => profile = ProfileArm::Unmasked,
                "off" => profile = ProfileArm::Off,
                _ => {
                    return Err(syn::Error::new_spanned(
                        &arg,
                        "unrecognized ets_profile mode; expected `unmasked` or `off`",
                    ));
                }
            }
        } else {
            keep.push(attr);
        }
    }

    *attrs = keep;
    Ok(profile)
}

/// If the function is a test executable (`fn()` and does not start with `_`),
/// extracts its identifier, doc comments, and optional `#[ets_profile(...)]` mode.
///
/// Parameterized functions are helpers: `ExecDescriptor::test_fn` is `fn()`, so
/// registering them fails compilation with E0308.
fn process_test_fn(item_fn: &mut ItemFn) -> TestCaseResult {
    let profile = extract_and_strip_profile_attr(&mut item_fn.attrs)?;
    let fn_name = &item_fn.sig.ident;
    let fn_name_str = fn_name.to_string();
    if fn_name_str.starts_with('_') || !item_fn.sig.inputs.is_empty() {
        Ok(None)
    } else {
        let test_doc = extract_doc_string(&item_fn.attrs);
        Ok(Some(TestCaseSpec {
            doc: test_doc,
            ident: fn_name.clone(),
            profile,
        }))
    }
}

/// Generates the static descriptor items to append to an `#[ets_suite]` module.
fn generate_suite_descriptors(
    suite_name: &str,
    suite_doc: &str,
    suite_items: &SuiteItems,
) -> [Item; 5] {
    let test_descriptors = suite_items.tests.iter().map(|t| {
        let (ident, doc) = (&t.ident, &t.doc);
        let prof = match t.profile {
            ProfileArm::Full => quote!(::control_rs_ets::Profile::Full),
            ProfileArm::Unmasked => quote!(::control_rs_ets::Profile::Unmasked),
            ProfileArm::Off => quote!(::control_rs_ets::Profile::Off),
        };
        quote!(::control_rs_ets::ExecDescriptor { description: #doc, name: stringify!(#ident), profile: #prof, test_fn: #ident })
    });
    let const_descriptors = suite_items.constants.iter().map(|c| {
        let (ident, doc, var) = (&c.ident, &c.doc, format_ident!("{}", c.variant));
        quote!(::control_rs_ets::ConstantDescriptor { description: #doc, name: stringify!(#ident), value: ::control_rs_ets::settings::SettingValue::#var(#ident) })
    });
    let setting_descriptors = suite_items.settings.iter().map(|s| {
        let (ident, doc) = (&s.ident, &s.doc);
        quote!(::control_rs_ets::settings::Setting::new(stringify!(#ident), #doc, &#ident))
    });
    let (n_tests, n_consts, n_settings) = (
        suite_items.tests.len(),
        suite_items.constants.len(),
        suite_items.settings.len(),
    );
    [
        parse_quote!(static EXECUTABLES: [::control_rs_ets::ExecDescriptor; #n_tests] = [#(#test_descriptors),*];),
        parse_quote!(static CONSTANTS: [::control_rs_ets::ConstantDescriptor; #n_consts] = [#(#const_descriptors),*];),
        parse_quote!(static SETTINGS: [::control_rs_ets::Setting; #n_settings] = [#(#setting_descriptors),*];),
        parse_quote! {
            /// Static descriptor for this ETS test suite.
            pub static SUITE_DESCRIPTOR: ::control_rs_ets::SuiteDescriptor = ::control_rs_ets::SuiteDescriptor {
                constants: &CONSTANTS,
                description: #suite_doc,
                executables: &EXECUTABLES,
                name: #suite_name,
                settings: &SETTINGS,
            };
        },
        parse_quote! {
            /// Pointer to the suite descriptor, linked into the ETS test suites section.
            #[cfg_attr(target_vendor = "apple", unsafe(link_section = "__DATA,__ets_suites"))]
            #[cfg_attr(not(target_vendor = "apple"), unsafe(link_section = ".ets_test_suites"))]
            #[used]
            pub static SUITE_DESCRIPTOR_PTR: &::control_rs_ets::SuiteDescriptor = &SUITE_DESCRIPTOR;
        },
    ]
}

/// Expand `#[ets_suite]` for an inline module.
fn ets_suite_impl(item: proc_macro2::TokenStream) -> proc_macro2::TokenStream {
    let mut item_mod: ItemMod = match syn::parse2(item) {
        Ok(m) => m,
        Err(e) => return e.to_compile_error(),
    };
    if item_mod.content.is_none() {
        return syn::Error::new_spanned(
            &item_mod,
            "#[ets_suite] attribute is only supported on inline modules (e.g., mod foo { ... })",
        )
        .to_compile_error();
    }
    let suite_name = item_mod.ident.to_string();
    let suite_doc = extract_doc_string(&item_mod.attrs);

    let mut suite_items = SuiteItems::default();

    if let Some((_, ref mut items)) = item_mod.content {
        for inner_item in items.iter_mut() {
            match inner_item {
                Item::Const(item_const) => {
                    if let Some(c) = process_const_descriptor(item_const) {
                        suite_items.constants.push(c);
                    }
                }
                Item::Static(item_static) => {
                    if let Some(setting) = process_static_setting(item_static) {
                        suite_items.settings.push(setting);
                    }
                }
                Item::Fn(item_fn) => match process_test_fn(item_fn) {
                    Ok(Some(test)) => suite_items.tests.push(test),
                    Ok(None) => {}
                    Err(e) => return e.to_compile_error(),
                },
                _ => {}
            }
        }

        let suite_desc_code =
            generate_suite_descriptors(&suite_name, &suite_doc, &suite_items);
        items.extend(suite_desc_code);
    }

    quote! {
        #item_mod
    }
}

/// Attribute macro for declaring an ETS test suite.
///
/// Promotes primitive `static` items to `TripleBuffer<T>` settings, captures
/// primitive `const` items as `ConstantDescriptor` entries, and registers
/// zero-argument functions as `ExecDescriptor` test executables.
#[proc_macro_attribute]
pub fn ets_suite(_attr: TokenStream, item: TokenStream) -> TokenStream {
    TokenStream::from(ets_suite_impl(item.into()))
}

/// Helper to extract `C` and `P` generic type arguments from `Context<C, P>`.
#[allow(clippy::type_complexity)]
fn extract_context_generics(ty: &syn::Type) -> Option<(syn::Type, syn::Type)> {
    let syn::Type::Path(type_path) = ty else {
        return None;
    };
    let segment = type_path.path.segments.last()?;
    if segment.ident != "Context" {
        return None;
    }
    let syn::PathArguments::AngleBracketed(generic_args) = &segment.arguments
    else {
        return None;
    };
    let mut args = generic_args.args.iter();
    let syn::GenericArgument::Type(c_ty) = args.next()? else {
        return None;
    };
    let syn::GenericArgument::Type(p_ty) = args.next()? else {
        return None;
    };
    Some((c_ty.clone(), p_ty.clone()))
}

/// Expand `#[ets_setup]` for a function returning `Context<C, P>`.
fn ets_setup_impl(item: proc_macro2::TokenStream) -> proc_macro2::TokenStream {
    let setup_fn: ItemFn = match syn::parse2(item) {
        Ok(f) => f,
        Err(e) => return e.to_compile_error(),
    };
    let setup_name = &setup_fn.sig.ident;

    let syn::ReturnType::Type(_, return_type) = &setup_fn.sig.output else {
        return syn::Error::new_spanned(
            &setup_fn.sig,
            "setup function must return a Context<C, P>",
        )
        .to_compile_error();
    };

    let Some((c_ty, p_ty)) = extract_context_generics(return_type) else {
        return syn::Error::new_spanned(
            return_type,
            "setup function return type must be Context<C, P>",
        )
        .to_compile_error();
    };

    quote! {
        #setup_fn

        static ETS_SERVER: ::core::sync::atomic::AtomicPtr<::control_rs_ets::Server<'static, #c_ty, #p_ty>> =
            ::core::sync::atomic::AtomicPtr::new(::core::ptr::null_mut());

        ::control_rs_macros::ets_entrypoint!(#setup_name);
        ::control_rs_macros::ets_panic!();
        ::control_rs_macros::ets_exception!();
    }
}

/// Attribute macro for setting up the bare-metal ETS entrypoint and fault handlers.
#[proc_macro_attribute]
pub fn ets_setup(_attr: TokenStream, item: TokenStream) -> TokenStream {
    TokenStream::from(ets_setup_impl(item.into()))
}

/// Expand `ets_entrypoint!(setup_fn)`.
fn ets_entrypoint_impl(
    input: proc_macro2::TokenStream,
) -> proc_macro2::TokenStream {
    let setup_name: syn::Ident = match syn::parse2(input) {
        Ok(i) => i,
        Err(e) => return e.to_compile_error(),
    };
    quote! {
        #[cfg(target_os = "none")]
        unsafe extern "Rust" {
            static __ets_test_suites_start: u8;
            static __ets_test_suites_end: u8;
        }

        // ==================== Unified Entry Point ====================
        #[cfg(target_os = "none")]
        #[cfg_attr(target_arch = "arm", ::cortex_m_rt::entry)]
        #[cfg_attr(any(target_arch = "riscv32", target_arch = "riscv64"), ::riscv_rt::entry)]
        fn main() -> ! {
            // SAFETY: Linker script exports `__ets_test_suites_start` as the start symbol of `.ets_test_suites`.
            let start = unsafe {
                &__ets_test_suites_start as *const u8 as *const &::control_rs_ets::SuiteDescriptor
            };
            // SAFETY: Linker script exports `__ets_test_suites_end` as the end symbol of `.ets_test_suites`.
            let end = unsafe {
                &__ets_test_suites_end as *const u8 as *const &::control_rs_ets::SuiteDescriptor
            };

            // SAFETY: `[start, end)` bounds valid `SuiteDescriptor` pointers retained by `.ets_test_suites`.
            let suites = unsafe { ::control_rs_ets::util::get_suites(start, end) };

            let context = #setup_name();
            let mut server = ::control_rs_ets::Server::new(context, suites);
            ETS_SERVER.store(::core::ptr::addr_of_mut!(server), ::core::sync::atomic::Ordering::Release);

            let _ = server.run();
            server.exit();
        }
    }
}

/// Helper macro to define the unified ETS entrypoint `main`.
#[proc_macro]
pub fn ets_entrypoint(input: TokenStream) -> TokenStream {
    TokenStream::from(ets_entrypoint_impl(input.into()))
}

/// Emit target-conditional single-entry take of `ETS_SERVER` into `server_ptr`.
fn take_server_stmt() -> proc_macro2::TokenStream {
    quote! {
        #[cfg(target_has_atomic = "ptr")]
        let server_ptr = ETS_SERVER.swap(
            ::core::ptr::null_mut(),
            ::core::sync::atomic::Ordering::AcqRel,
        );
        #[cfg(all(not(target_has_atomic = "ptr"), target_arch = "arm"))]
        let server_ptr = ::cortex_m::interrupt::free(|_| {
            let ptr = ETS_SERVER.load(::core::sync::atomic::Ordering::Acquire);
            ETS_SERVER.store(
                ::core::ptr::null_mut(),
                ::core::sync::atomic::Ordering::Release,
            );
            ptr
        });
    }
}

/// Expand `ets_panic!()`.
fn ets_panic_impl() -> proc_macro2::TokenStream {
    let take_server = take_server_stmt();
    quote! {
        // ==================== Unified Panic Handler ====================
        #[cfg(target_os = "none")]
        #[panic_handler]
        fn panic(info: &::core::panic::PanicInfo) -> ! {
            let mut msg_buf = [0u8; 128];
            let pos = {
                let mut writer = ::control_rs_ets::util::FailureBufWriter { buf: &mut msg_buf, pos: 0 };
                let _ = ::core::fmt::write(&mut writer, format_args!("{}", info.message()));
                writer.pos
            };
            let msg = ::core::str::from_utf8(&msg_buf[..pos]).unwrap_or("panic occurred");

            let file = info.location().map_or("unknown", |l| l.file());
            let line = info.location().map_or(0, |l| l.line());

            #take_server
            if !server_ptr.is_null() {
                // SAFETY: Single-entry take clears `ETS_SERVER` on the diverging panic path,
                // and `main` never resumes after entering the panic handler.
                let server = unsafe { &mut *server_ptr };
                let comms_ok = true;
                // SAFETY: Single-entry diverging panic handler holds exclusive `&mut server.context`.
                unsafe {
                    ::control_rs_ets::util::handle_failure(
                        &mut server.context,
                        msg,
                        file,
                        line,
                        comms_ok,
                    );
                }
            } else {
                loop {
                    ::core::hint::spin_loop();
                }
            }
        }
    }
}

/// Helper macro to define the target ETS panic handler.
#[proc_macro]
pub fn ets_panic(input: TokenStream) -> TokenStream {
    let _ = input;
    TokenStream::from(ets_panic_impl())
}

/// Expand `ets_exception!()`.
#[allow(clippy::too_many_lines)]
fn ets_exception_impl() -> proc_macro2::TokenStream {
    let take_server = take_server_stmt();
    quote! {
        // ==================== Unified Exception Handler Implementation ====================
        #[cfg(all(target_os = "none", target_arch = "arm"))]
        #[::cortex_m_rt::exception]
        unsafe fn HardFault(ef: &::cortex_m_rt::ExceptionFrame) -> ! {
            let mut msg_buf = [0u8; 128];
            let pos = {
                let mut writer = ::control_rs_ets::util::FailureBufWriter { buf: &mut msg_buf, pos: 0 };
                let _ = ::core::fmt::write(
                    &mut writer,
                    format_args!("HardFault at pc=0x{:08x}, lr=0x{:08x}", ef.pc() as usize, ef.lr() as usize),
                );
                writer.pos
            };
            let msg = ::core::str::from_utf8(&msg_buf[..pos]).unwrap_or("exception occurred");

            #take_server
            if !server_ptr.is_null() {
                // SAFETY: Single-entry take clears `ETS_SERVER` on the diverging exception path,
                // and `main` never resumes after entering the fault handler.
                let server = unsafe { &mut *server_ptr };
                let comms_ok = true;
                // SAFETY: Single-entry diverging exception handler holds exclusive `&mut server.context`.
                unsafe {
                    ::control_rs_ets::util::handle_exception(
                        &mut server.context,
                        msg,
                        comms_ok,
                    );
                }
            } else {
                loop {
                    ::core::hint::spin_loop();
                }
            }
        }

        #[cfg(all(target_os = "none", any(target_arch = "riscv32", target_arch = "riscv64")))]
        #[unsafe(no_mangle)]
        unsafe fn ExceptionHandler(_ef: &mut ::riscv_rt::TrapFrame) -> ! {
            let mut msg_buf = [0u8; 128];
            let pos = {
                let mut writer = ::control_rs_ets::util::FailureBufWriter { buf: &mut msg_buf, pos: 0 };
                let _ = ::core::fmt::write(
                    &mut writer,
                    format_args!(
                        "Exception mcause=0x{:08x}, mepc=0x{:08x}",
                        ::riscv::register::mcause::read().bits(),
                        ::riscv::register::mepc::read()
                    ),
                );
                writer.pos
            };
            let msg = ::core::str::from_utf8(&msg_buf[..pos]).unwrap_or("exception occurred");

            let server_ptr = ETS_SERVER.swap(::core::ptr::null_mut(), ::core::sync::atomic::Ordering::AcqRel);
            if !server_ptr.is_null() {
                // SAFETY: `swap` guarantees exclusive single-entry access to the diverging exception path,
                // and `main` never resumes after entering the trap handler.
                let server = unsafe { &mut *server_ptr };
                let comms_ok = true;
                // SAFETY: Single-entry diverging exception handler holds exclusive `&mut server.context`.
                unsafe {
                    ::control_rs_ets::util::handle_exception(
                        &mut server.context,
                        msg,
                        comms_ok,
                    );
                }
            } else {
                loop {
                    ::core::hint::spin_loop();
                }
            }
        }
    }
}

/// Helper macro to define the target ETS trap/exception handlers.
#[proc_macro]
pub fn ets_exception(input: TokenStream) -> TokenStream {
    let _ = input;
    TokenStream::from(ets_exception_impl())
}

#[cfg(test)]
mod tests {
    use syn::{ItemConst, ItemFn, ItemStatic, parse_quote};

    use super::{
        ConstSpec, ProfileArm, SettingSpec, SuiteItems, TestCaseSpec,
        ets_entrypoint_impl, ets_exception_impl, ets_panic_impl,
        ets_setup_impl, ets_suite_impl, extract_context_generics,
        extract_doc_string, generate_suite_descriptors,
        process_const_descriptor, process_static_setting, process_test_fn,
        setting_value_variant_name,
    };

    #[test]
    fn extract_doc_string_strips_and_truncates() {
        let item: ItemFn = parse_quote! {
            #[doc = " hello"]
            #[doc = "world"]
            fn sample() {}
        };
        assert_eq!(extract_doc_string(&item.attrs), "hello\nworld");

        let long: ItemFn = parse_quote! {
            #[doc = " aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"]
            fn long_doc() {}
        };
        let extracted = extract_doc_string(&long.attrs);
        assert!(extracted.ends_with("..."));
        assert!(extracted.chars().count() <= 160);
    }

    #[test]
    fn extract_doc_string_keeps_exactly_160_chars() {
        let doc = "b".repeat(160);
        let item: ItemFn = parse_quote! {
            #[doc = #doc]
            fn boundary() {}
        };
        assert_eq!(extract_doc_string(&item.attrs), doc);
    }

    #[test]
    fn qualified_self_types_are_not_settings() {
        let qualified: syn::Type = parse_quote!(<Wrapper as Trait>::u8);
        assert_eq!(setting_value_variant_name(&qualified), None);
    }

    #[test]
    fn atomic_wrapper_names_cover_supported_types() {
        let u8_ty: syn::Type = parse_quote!(u8);
        let u16_ty: syn::Type = parse_quote!(u16);
        let u32_ty: syn::Type = parse_quote!(u32);
        let u64_ty: syn::Type = parse_quote!(u64);
        let i8_ty: syn::Type = parse_quote!(i8);
        let i32_ty: syn::Type = parse_quote!(i32);
        let bool_ty: syn::Type = parse_quote!(bool);
        let f32_ty: syn::Type = parse_quote!(f32);
        let other: syn::Type = parse_quote!(String);
        let tuple: syn::Type = parse_quote!((u8, u8));
        assert_eq!(setting_value_variant_name(&u8_ty), Some("U8"));
        assert_eq!(setting_value_variant_name(&u16_ty), Some("U16"));
        assert_eq!(setting_value_variant_name(&u32_ty), Some("U32"));
        assert_eq!(setting_value_variant_name(&u64_ty), Some("U64"));
        assert_eq!(setting_value_variant_name(&i8_ty), Some("I8"));
        assert_eq!(setting_value_variant_name(&i32_ty), Some("I32"));
        assert_eq!(setting_value_variant_name(&bool_ty), Some("Bool"));
        assert_eq!(setting_value_variant_name(&f32_ty), Some("F32"));
        assert_eq!(setting_value_variant_name(&other), None);
        assert_eq!(setting_value_variant_name(&tuple), None);
    }

    #[test]
    fn process_test_fn_skips_helpers_and_keeps_docs() {
        let mut helper: ItemFn = parse_quote! {
            fn _hidden() {}
        };
        assert!(process_test_fn(&mut helper).unwrap().is_none());
        let mut test_fn: ItemFn = parse_quote! {
            /// a case
            fn visible() {}
        };
        let spec = process_test_fn(&mut test_fn).unwrap().unwrap();
        assert_eq!(spec.ident.to_string(), "visible");
        assert_eq!(spec.doc, "a case");
        assert_eq!(spec.profile, ProfileArm::Full);
    }

    #[test]
    fn process_test_fn_profile_attributes() {
        let mut unmasked_fn: ItemFn = parse_quote! {
            /// ISR-active case
            #[ets_profile(unmasked)]
            fn run_with_isr() {}
        };
        let spec_unmasked = process_test_fn(&mut unmasked_fn).unwrap().unwrap();
        assert_eq!(spec_unmasked.profile, ProfileArm::Unmasked);
        assert!(
            !unmasked_fn
                .attrs
                .iter()
                .any(|a| a.path().is_ident("ets_profile"))
        );

        let mut off_fn: ItemFn = parse_quote! {
            /// Non-profiled stream case
            #[ets_profile(off)]
            fn stream_loop() {}
        };
        let spec_off = process_test_fn(&mut off_fn).unwrap().unwrap();
        assert_eq!(spec_off.profile, ProfileArm::Off);
        assert!(
            !off_fn
                .attrs
                .iter()
                .any(|a| a.path().is_ident("ets_profile"))
        );

        let mut invalid_fn: ItemFn = parse_quote! {
            #[ets_profile(bogus)]
            fn bad_profile() {}
        };
        let err = process_test_fn(&mut invalid_fn).unwrap_err();
        assert!(err.to_string().contains("unrecognized ets_profile mode"));
    }

    #[test]
    fn process_const_descriptor_matches_supported_types() {
        let const_rate: ItemConst = parse_quote! {
            /// Control loop frequency in Hz
            pub const RATE_HZ: u32 = 1000;
        };
        let spec = process_const_descriptor(&const_rate).unwrap();
        assert_eq!(spec.ident.to_string(), "RATE_HZ");
        assert_eq!(spec.doc, "Control loop frequency in Hz");
        assert_eq!(spec.variant, "U32");

        let const_skip: ItemConst = parse_quote! {
            pub const UNSUPPORTED: f64 = 1.0;
        };
        assert!(process_const_descriptor(&const_skip).is_none());
    }

    /// Regression: helpers with arguments used to be registered as ETS tests
    /// (`fn()`), which failed QEMU compile (E0308) on PR #47.
    #[test]
    fn process_test_fn_skips_parameterized_helpers() {
        let mut helper: ItemFn = parse_quote! {
            fn inf_norm_from_identity(m: &u8) -> f64 {
                0.0
            }
        };
        assert!(process_test_fn(&mut helper).unwrap().is_none());
        let mut generic: ItemFn = parse_quote! {
            fn assert_inv_identity_roundtrip<const N: usize>(a: &u8) {}
        };
        assert!(process_test_fn(&mut generic).unwrap().is_none());
    }

    #[test]
    fn process_static_setting_rewrites_supported_types() {
        let mut item: ItemStatic = parse_quote! {
            /// gain
            pub static GAIN: u32 = 3;
        };
        let spec = process_static_setting(&mut item).unwrap();
        assert_eq!(spec.ident.to_string(), "GAIN");
        assert_eq!(spec.doc, "gain");
        let rewritten = quote::quote!(#item).to_string();
        assert!(rewritten.contains("TripleBuffer"));

        let mut skip: ItemStatic = parse_quote! {
            static OTHER: f64 = 1.0;
        };
        assert!(process_static_setting(&mut skip).is_none());
    }

    #[test]
    fn extract_context_generics_parses_context_path() {
        let ty: syn::Type = parse_quote!(Context<u8, bool>);
        let (c, p) = extract_context_generics(&ty).unwrap();
        assert_eq!(quote::quote!(#c).to_string(), "u8");
        assert_eq!(quote::quote!(#p).to_string(), "bool");
        let bad: syn::Type = parse_quote!(u32);
        assert!(extract_context_generics(&bad).is_none());
        let not_ctx: syn::Type = parse_quote!(Server<u8, bool>);
        assert!(extract_context_generics(&not_ctx).is_none());
        let missing_args: syn::Type = parse_quote!(Context);
        assert!(extract_context_generics(&missing_args).is_none());
        let one_arg: syn::Type = parse_quote!(Context<u8>);
        assert!(extract_context_generics(&one_arg).is_none());
        let reference: syn::Type = parse_quote!(&u8);
        assert!(extract_context_generics(&reference).is_none());
        let lifetime_first: syn::Type = parse_quote!(Context<'static, u8>);
        assert!(extract_context_generics(&lifetime_first).is_none());
        let lifetime_second: syn::Type = parse_quote!(Context<u8, 'static>);
        assert!(extract_context_generics(&lifetime_second).is_none());
    }

    #[test]
    fn generate_suite_descriptors_emits_four_items() {
        let foo = syn::Ident::new("foo", proc_macro2::Span::call_site());
        let rate = syn::Ident::new("RATE_HZ", proc_macro2::Span::call_site());
        let gain = syn::Ident::new("GAIN", proc_macro2::Span::call_site());
        let suite_items = SuiteItems {
            constants: vec![ConstSpec {
                doc: "rate".to_string(),
                ident: rate,
                variant: "U32",
            }],
            settings: vec![SettingSpec {
                doc: "gain".to_string(),
                ident: gain,
            }],
            tests: vec![TestCaseSpec {
                doc: "a test".to_string(),
                ident: foo,
                profile: ProfileArm::Full,
            }],
        };
        let items = generate_suite_descriptors("suite", "docs", &suite_items);
        assert_eq!(items.len(), 5);
    }

    #[test]
    fn ets_suite_impl_expands_inline_module_and_rejects_external() {
        let expanded = ets_suite_impl(quote::quote! {
            /// suite docs
            mod sample {
                /// gain
                static GAIN: u32 = 3;
                /// step rate
                const STEP_HZ: u16 = 500;
                #[ets_profile(unmasked)]
                fn case_a() {}
                fn inf_norm_from_identity(m: &u8) -> f64 {
                    0.0
                }
            }
        });
        let text = expanded.to_string();
        assert!(text.contains("SUITE_DESCRIPTOR"));
        assert!(text.contains("CONSTANTS"));
        assert!(text.contains("STEP_HZ"));
        assert!(text.contains("case_a"));
        assert!(text.contains("Profile :: Unmasked"));
        assert!(
            !text.contains("test_fn : inf_norm_from_identity")
                && !text.contains("test_fn: inf_norm_from_identity"),
            "parameterized helpers must not be ETS executables: {text}"
        );

        let err = ets_suite_impl(quote::quote! {
            mod external;
        });
        assert!(err.to_string().contains("inline modules"));
        assert!(
            ets_suite_impl(quote::quote! { 123 })
                .to_string()
                .contains("expected")
        );

        let bad_profile = ets_suite_impl(quote::quote! {
            mod bad_prof {
                #[ets_profile(unknown_mode)]
                fn case_bad() {}
            }
        });
        assert!(bad_profile.to_string().contains("compile_error"));
    }

    #[test]
    fn duplicate_const_names_in_separate_suites_compile() {
        let suite_a = ets_suite_impl(quote::quote! {
            mod alpha {
                pub const N: u32 = 4;
                fn case_alpha() {}
            }
        });
        let suite_b = ets_suite_impl(quote::quote! {
            mod beta {
                pub const N: u32 = 8;
                fn case_beta() {}
            }
        });
        let text_a = suite_a.to_string();
        let text_b = suite_b.to_string();
        assert!(text_a.contains("mod alpha"));
        assert!(text_b.contains("mod beta"));
        assert!(text_a.contains("SettingValue :: U32 (N)"));
        assert!(text_b.contains("SettingValue :: U32 (N)"));
    }

    #[test]
    fn suite_inference_ignores_outer_scope_items() {
        let expanded = ets_suite_impl(quote::quote! {
            mod scoped_suite {
                use crate::OUTER_CONST;
                pub const LOCAL_CONST: u32 = 10;
                mod nested {
                    pub const NESTED_CONST: u32 = 99;
                    pub static NESTED_SETTING: u32 = 77;
                    fn nested_fn() {}
                }
                fn direct_case() {}
            }
        });
        let text = expanded.to_string();
        assert!(text.contains("stringify ! (LOCAL_CONST)"));
        assert!(!text.contains("stringify ! (OUTER_CONST)"));
        assert!(!text.contains("stringify ! (NESTED_CONST)"));
        assert!(!text.contains("stringify ! (NESTED_SETTING)"));
        assert!(!text.contains("stringify ! (nested_fn)"));
        assert!(text.contains("stringify ! (direct_case)"));
    }

    #[test]
    fn ets_setup_and_helper_macros_expand() {
        let setup = ets_setup_impl(quote::quote! {
            fn setup() -> Context<u8, bool> {
                unimplemented!()
            }
        });
        let setup_text = setup.to_string();
        assert!(setup_text.contains("ets_entrypoint"));
        assert!(setup_text.contains("ets_panic"));

        let entry = ets_entrypoint_impl(quote::quote!(setup));
        let entry_text = entry.to_string();
        assert!(entry_text.contains("fn main"));
        assert!(entry_text.contains("addr_of_mut"));
        assert!(
            ets_entrypoint_impl(quote::quote!(123))
                .to_string()
                .contains("expected identifier")
        );

        let panic_text = ets_panic_impl().to_string();
        assert!(panic_text.contains("panic_handler"));
        assert!(panic_text.contains("ETS_SERVER . swap"));
        assert!(panic_text.contains("interrupt :: free"));
        assert!(panic_text.contains("ETS_SERVER . load"));
        assert!(panic_text.contains("ETS_SERVER . store"));

        let exc_text = ets_exception_impl().to_string();
        assert!(exc_text.contains("HardFault"));
        assert!(exc_text.contains("ETS_SERVER . swap"));
        assert!(exc_text.contains("interrupt :: free"));
        assert!(exc_text.contains("ETS_SERVER . load"));
        assert!(exc_text.contains("ETS_SERVER . store"));
        assert!(
            ets_setup_impl(quote::quote! { 0 })
                .to_string()
                .contains("expected")
        );
        let non_ctx = ets_setup_impl(quote::quote! {
            fn setup() -> u32 { 0 }
        });
        assert!(non_ctx.to_string().contains("compile_error"));
        let no_ret = ets_setup_impl(quote::quote! {
            fn setup() {}
        });
        assert!(no_ret.to_string().contains("compile_error"));
    }

    #[test]
    fn test_zero_static_ram_descriptors() {
        let expanded = ets_suite_impl(quote::quote! {
            /// Read-only suite
            mod rom_suite {
                /// Compile-time bound
                pub const LIMIT: u32 = 64;
                /// Case doc
                fn check_invariant() {}
            }
        });
        let text = expanded.to_string();
        assert!(text.contains("pub static SUITE_DESCRIPTOR"));
        assert!(text.contains("pub static SUITE_DESCRIPTOR_PTR"));
        assert!(text.contains(".ets_test_suites"));
        assert!(!text.contains("static mut"));
        assert!(!text.contains("Box::"));
        assert!(!text.contains("Vec::"));
    }
}
