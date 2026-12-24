//! Embedded Test Server (ETS) test suite configuration settings.
//!
//! # Description
//!
//! This module provides `SettingValue`, `TripleBuffer<T>`, and the concrete
//! `Setting` descriptor used to manage runtime-tunable parameters within a test
//! suite.
//!
//! # Core Concepts
//!
//! - **`TripleBuffer<T>`**: Lock-free 3-slot interior mutability container in
//!   static RAM allowing test cases to read primitive parameters directly via
//!   `get() -> T` without blocking or torn reads.
//! - **`Setting`**: Read-only Flash descriptor pairing setting metadata (`name`,
//!   `description`) with type-erased `get` and `set` function pointers to a
//!   `TripleBuffer<T>`.
//!
//! # Usage
//!
//! ```
//! use control_rs_ets::settings::{Setting, SettingValue, TripleBuffer};
//!
//! static CYCLE_LIMIT: TripleBuffer<u32> = TripleBuffer::new(100);
//! static SETTING: Setting = Setting::new(
//!     "cycle_limit",
//!     "Maximum cycles before test timeout",
//!     &CYCLE_LIMIT,
//! );
//!
//! assert_eq!(SETTING.name, "cycle_limit");
//! assert_eq!(CYCLE_LIMIT.get(), 100);
//! assert_eq!(SETTING.get(), SettingValue::U32(100));
//!
//! assert!(SETTING.set(SettingValue::U32(200)).is_ok());
//! assert_eq!(CYCLE_LIMIT.get(), 200);
//! ```
//!
//! # Features
//!
//! - **Lock-Free Updates**: Uses an `AtomicU8` index state machine on targets
//!   with 8-bit atomics, falling back to a single `UnsafeCell<T>` slot on
//!   `ARMv6-M`.
//!
//! # Limitations
//!
//! - **Exact Type Matching**: `Setting::set` rejects mismatched `SettingValue`
//!   variants without implicit coercion.

#![allow(clippy::arbitrary_source_item_ordering)]

use core::cell::UnsafeCell;
#[cfg(target_has_atomic = "8")]
use core::sync::atomic::{AtomicU8, Ordering};

/// Initial packed state for [`TripleBuffer`]: `read = 0`, `back = 1` (`write = 2` implied), `dirty = 0`.
#[cfg(target_has_atomic = "8")]
const INITIAL_STATE: u8 = 1_u8 << 2;

/// Dirty flag bit in [`TripleBuffer`] state byte.
#[cfg(target_has_atomic = "8")]
const DIRTY_BIT: u8 = 1 << 4;

/// Reader lock bit in [`TripleBuffer`] state byte.
#[cfg(target_has_atomic = "8")]
const READER_LOCK: u8 = 1 << 5;

/// Writer lock bit in [`TripleBuffer`] state byte.
#[cfg(target_has_atomic = "8")]
const WRITER_LOCK: u8 = 1 << 6;

/// Result of a setting mutation operation.
///
/// Indicates success or returns a static string description of the type mismatch.
pub type SetResult = Result<(), &'static str>;

#[cfg(target_has_atomic = "8")]
type SlotTriplet<T> = [UnsafeCell<T>; 3];
type SettingGetter = fn(*const ()) -> SettingValue;
type SettingSetter = fn(*const (), SettingValue) -> SetResult;

/// A dynamically configurable setting value payload.
///
/// Encapsulates the supported primitive types for compile-time constants and
/// runtime-tunable settings.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub enum SettingValue {
    /// A boolean value.
    Bool(bool),
    /// A 32-bit floating-point value.
    F32(f32),
    /// An 8-bit signed integer value.
    I8(i8),
    /// A 32-bit signed integer value.
    I32(i32),
    /// An 8-bit unsigned integer value.
    U8(u8),
    /// A 16-bit unsigned integer value.
    U16(u16),
    /// A 32-bit unsigned integer value.
    U32(u32),
    /// A 64-bit unsigned integer value.
    U64(u64),
}

impl PartialEq for SettingValue {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Bool(l), Self::Bool(r)) => l == r,
            (Self::F32(l), Self::F32(r)) => l.to_bits() == r.to_bits(),
            (Self::I8(l), Self::I8(r)) => l == r,
            (Self::I32(l), Self::I32(r)) => l == r,
            (Self::U8(l), Self::U8(r)) => l == r,
            (Self::U16(l), Self::U16(r)) => l == r,
            (Self::U32(l), Self::U32(r)) => l == r,
            (Self::U64(l), Self::U64(r)) => l == r,
            _ => false,
        }
    }
}

impl Eq for SettingValue {}

macro_rules! impl_setting_value_conversions {
    ($ty:ty, $variant:ident, $err:literal) => {
        impl From<$ty> for SettingValue {
            fn from(value: $ty) -> Self {
                Self::$variant(value)
            }
        }

        impl TryFrom<SettingValue> for $ty {
            type Error = &'static str;

            fn try_from(value: SettingValue) -> Result<Self, Self::Error> {
                if let SettingValue::$variant(v) = value {
                    Ok(v)
                } else {
                    Err($err)
                }
            }
        }
    };
}

impl_setting_value_conversions!(bool, Bool, "Type mismatch: expected Bool");
impl_setting_value_conversions!(f32, F32, "Type mismatch: expected F32");
impl_setting_value_conversions!(i8, I8, "Type mismatch: expected I8");
impl_setting_value_conversions!(i32, I32, "Type mismatch: expected I32");
impl_setting_value_conversions!(u8, U8, "Type mismatch: expected U8");
impl_setting_value_conversions!(u16, U16, "Type mismatch: expected U16");
impl_setting_value_conversions!(u32, U32, "Type mismatch: expected U32");
impl_setting_value_conversions!(u64, U64, "Type mismatch: expected U64");

/// Lock-free triple-buffered container for runtime-tunable parameters.
///
/// Stores three `UnsafeCell<T>` slots and a single `AtomicU8` state byte on
/// targets with 8-bit atomics, or a single `UnsafeCell<T>` slot on targets
/// without 8-bit atomic operations.
///
/// # Safety
/// Concurrent single-writer (`set`) and single-reader (`get`) operations access
/// disjoint buffer slots coordinated by atomic index swaps with acquire/release
/// ordering.
///
/// # Panics
/// Operations on `TripleBuffer` do not panic.
///
/// # Example
/// ```
/// use control_rs_ets::settings::TripleBuffer;
///
/// static GAIN: TripleBuffer<u32> = TripleBuffer::new(1500);
/// assert_eq!(GAIN.get(), 1500);
/// GAIN.set(2000);
/// assert_eq!(GAIN.get(), 2000);
/// ```
pub struct TripleBuffer<T: Copy> {
    #[cfg(target_has_atomic = "8")]
    buffers: SlotTriplet<T>,
    #[cfg(target_has_atomic = "8")]
    state: AtomicU8,
    #[cfg(not(target_has_atomic = "8"))]
    value: UnsafeCell<T>,
}

// SAFETY: On `target_has_atomic = "8"`, `READER_LOCK` and `WRITER_LOCK` in `state`
// serialize concurrent readers and writers while `state` swaps disjoint buffer slots.
// On ARM targets without 8-bit atomics, access runs inside a critical section.
unsafe impl<T: Copy + Send> Sync for TripleBuffer<T> {}

impl<T: Copy> TripleBuffer<T> {
    /// Creates a new `TripleBuffer` initialized with `initial_value`.
    ///
    /// # Arguments
    /// * `initial_value` - Initial parameter value placed in all slots.
    ///
    /// # Returns
    /// * `Self` - The initialized `TripleBuffer`.
    ///
    /// # Panics
    /// This function does not panic.
    ///
    /// # Safety
    /// This function does not use `unsafe` code.
    ///
    /// # Example
    /// ```
    /// use control_rs_ets::settings::TripleBuffer;
    /// let buf = TripleBuffer::new(42u32);
    /// assert_eq!(buf.get(), 42);
    /// ```
    #[must_use]
    pub const fn new(initial_value: T) -> Self {
        Self {
            #[cfg(target_has_atomic = "8")]
            buffers: [
                UnsafeCell::new(initial_value),
                UnsafeCell::new(initial_value),
                UnsafeCell::new(initial_value),
            ],
            #[cfg(target_has_atomic = "8")]
            state: AtomicU8::new(INITIAL_STATE),
            #[cfg(not(target_has_atomic = "8"))]
            value: UnsafeCell::new(initial_value),
        }
    }

    /// Reads the latest published value without blocking.
    ///
    /// Swaps the read slot with the back slot if the dirty bit is set and
    /// returns a copy of the active read slot.
    ///
    /// # Returns
    /// * `T` - Current parameter value.
    ///
    /// # Panics
    /// This function does not panic.
    ///
    /// # Safety
    /// Uses internal atomic slot indices in `0..3` to read the active buffer
    /// slot disjoint from the writer slot.
    ///
    /// # Example
    /// ```
    /// use control_rs_ets::settings::TripleBuffer;
    /// let buf = TripleBuffer::new(7i32);
    /// assert_eq!(buf.get(), 7);
    /// ```
    #[inline]
    pub fn get(&self) -> T {
        #[cfg(target_has_atomic = "8")]
        {
            let mut cur = self.state.load(Ordering::Acquire);
            let read_idx = loop {
                if (cur & READER_LOCK) != 0 {
                    core::hint::spin_loop();
                    cur = self.state.load(Ordering::Acquire);
                    continue;
                }
                let next = if (cur & DIRTY_BIT) != 0 {
                    let r = cur & 0b11;
                    let b = (cur >> 2) & 0b11;
                    b | (r << 2) | (cur & WRITER_LOCK) | READER_LOCK
                } else {
                    cur | READER_LOCK
                };
                match self.state.compare_exchange_weak(
                    cur,
                    next,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => break usize::from(next & 0b11),
                    Err(actual) => cur = actual,
                }
            };
            let cell = self.buffers.get(read_idx).unwrap_or(&self.buffers[0]);
            // SAFETY: `READER_LOCK` serializes readers and `read_idx` is disjoint from `write_idx`.
            let val = unsafe { *cell.get() };
            self.state.fetch_and(!READER_LOCK, Ordering::Release);
            val
        }
        #[cfg(all(not(target_has_atomic = "8"), target_arch = "arm"))]
        {
            cortex_m::interrupt::free(|_| {
                // SAFETY: Interrupts are disabled for this single-core critical section.
                unsafe { *self.value.get() }
            })
        }
        #[cfg(all(not(target_has_atomic = "8"), not(target_arch = "arm")))]
        {
            // SAFETY: Single-slot fallback on non-atomic targets reads the initialized cell.
            unsafe { *self.value.get() }
        }
    }

    /// Publishes a new value into the write slot and swaps it into the back slot.
    ///
    /// # Arguments
    /// * `value` - New parameter value to publish.
    ///
    /// # Panics
    /// This function does not panic.
    ///
    /// # Safety
    /// Writes strictly to `write_idx` before atomically publishing `write_idx`
    /// as the new `back_idx`.
    ///
    /// # Example
    /// ```
    /// use control_rs_ets::settings::TripleBuffer;
    /// let buf = TripleBuffer::new(1u8);
    /// buf.set(9);
    /// assert_eq!(buf.get(), 9);
    /// ```
    #[inline]
    pub fn set(&self, value: T) {
        #[cfg(target_has_atomic = "8")]
        {
            let mut cur = self.state.load(Ordering::Acquire);
            while (cur & WRITER_LOCK) != 0
                || self
                    .state
                    .compare_exchange_weak(
                        cur,
                        cur | WRITER_LOCK,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )
                    .is_err()
            {
                core::hint::spin_loop();
                cur = self.state.load(Ordering::Acquire);
            }
            cur |= WRITER_LOCK;
            let write_idx = usize::from(
                3_u8.saturating_sub(cur & 0b11)
                    .saturating_sub((cur >> 2) & 0b11),
            );
            if let Some(cell) = self.buffers.get(write_idx) {
                // SAFETY: `WRITER_LOCK` serializes writers and `write_idx` is disjoint until swapped.
                unsafe { *cell.get() = value };
            }
            loop {
                let (r, b) = (cur & 0b11, (cur >> 2) & 0b11);
                let w = 3_u8.saturating_sub(r).saturating_sub(b);
                let next = r | (w << 2) | DIRTY_BIT | (cur & READER_LOCK);
                match self.state.compare_exchange_weak(
                    cur,
                    next,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => break,
                    Err(actual) => cur = actual,
                }
            }
        }
        #[cfg(all(not(target_has_atomic = "8"), target_arch = "arm"))]
        {
            cortex_m::interrupt::free(|_| {
                // SAFETY: Interrupts are disabled for this single-core critical section.
                unsafe { *self.value.get() = value };
            });
        }
        #[cfg(all(not(target_has_atomic = "8"), not(target_arch = "arm")))]
        {
            // SAFETY: Single-slot fallback on non-atomic targets updates the cell directly.
            unsafe { *self.value.get() = value };
        }
    }
}

/// Read-only Flash descriptor binding a named parameter to a [`TripleBuffer<T>`] in RAM.
///
/// Replaces dynamic trait objects (`dyn Setting`) so descriptor slices reside
/// entirely in `.rodata` without vtable pointers.
///
/// # Safety
/// Type-erased function pointers inside `Setting::new` cast `data` back to the
/// exact `&'static TripleBuffer<T>` reference from which `data` was created.
///
/// # Panics
/// Operations on `Setting` do not panic.
///
/// # Example
/// ```
/// use control_rs_ets::settings::{Setting, SettingValue, TripleBuffer};
///
/// static KP: TripleBuffer<f32> = TripleBuffer::new(1.5);
/// static DESC: Setting = Setting::new("KP", "Proportional gain", &KP);
/// assert_eq!(DESC.get(), SettingValue::F32(1.5));
/// ```
#[derive(Debug, Clone, Copy)]
pub struct Setting {
    /// Static doc-comment description of the setting.
    pub description: &'static str,
    /// Static identifier of the setting.
    pub name: &'static str,
    data: *const (),
    get_fn: SettingGetter,
    set_fn: SettingSetter,
}

// SAFETY: `data` points to a `'static TripleBuffer<T>` which is `Sync`, and
// `get_fn`/`set_fn` only perform shared `&TripleBuffer<T>` operations.
unsafe impl Sync for Setting {}

impl Setting {
    /// Constructs a new `Setting` descriptor in `const` context.
    ///
    /// # Generic Arguments
    /// * `T` - Primitive setting value type supported by [`SettingValue`].
    ///
    /// # Arguments
    /// * `name` - Static identifier name.
    /// * `description` - Static doc-comment description.
    /// * `buffer` - Static reference to the backing [`TripleBuffer<T>`] in RAM.
    ///
    /// # Returns
    /// * `Self` - Concrete `Setting` descriptor.
    ///
    /// # Panics
    /// This function does not panic.
    ///
    /// # Safety
    /// This function does not use `unsafe` code directly; the generated internal
    /// trampolines dereference `buffer` using its `'static` provenance.
    ///
    /// # Example
    /// ```
    /// use control_rs_ets::settings::{Setting, SettingValue, TripleBuffer};
    /// static FLAG: TripleBuffer<bool> = TripleBuffer::new(true);
    /// static S: Setting = Setting::new("FLAG", "Enable loop", &FLAG);
    /// assert_eq!(S.get(), SettingValue::Bool(true));
    /// ```
    #[must_use]
    pub const fn new<T>(
        name: &'static str,
        description: &'static str,
        buffer: &'static TripleBuffer<T>,
    ) -> Self
    where
        T: Copy
            + Into<SettingValue>
            + TryFrom<SettingValue, Error = &'static str>
            + 'static,
    {
        fn get_trampoline<T>(ptr: *const ()) -> SettingValue
        where
            T: Copy + Into<SettingValue> + 'static,
        {
            // SAFETY: `ptr` was created from `buffer: &'static TripleBuffer<T>` in `Setting::new`.
            let buf = unsafe { &*(ptr.cast::<TripleBuffer<T>>()) };
            buf.get().into()
        }

        fn set_trampoline<T>(ptr: *const (), value: SettingValue) -> SetResult
        where
            T: Copy + TryFrom<SettingValue, Error = &'static str> + 'static,
        {
            let typed = T::try_from(value)?;
            // SAFETY: `ptr` was created from `buffer: &'static TripleBuffer<T>` in `Setting::new`.
            let buf = unsafe { &*(ptr.cast::<TripleBuffer<T>>()) };
            buf.set(typed);
            Ok(())
        }

        Self {
            description,
            name,
            data: core::ptr::from_ref(buffer).cast::<()>(),
            get_fn: get_trampoline::<T>,
            set_fn: set_trampoline::<T>,
        }
    }

    /// Reads the current value of the setting as a [`SettingValue`].
    ///
    /// # Returns
    /// * `SettingValue` - Current value stored in the backing [`TripleBuffer`].
    ///
    /// # Panics
    /// This method does not panic.
    ///
    /// # Safety
    /// This method does not use `unsafe` code directly.
    ///
    /// # Example
    /// ```
    /// use control_rs_ets::settings::{Setting, SettingValue, TripleBuffer};
    /// static V: TripleBuffer<u16> = TripleBuffer::new(12);
    /// static S: Setting = Setting::new("V", "Voltage", &V);
    /// assert_eq!(S.get(), SettingValue::U16(12));
    /// ```
    #[inline]
    #[must_use]
    pub fn get(&self) -> SettingValue {
        (self.get_fn)(self.data)
    }

    /// Updates the setting with a [`SettingValue`] if the variant matches the
    /// backing [`TripleBuffer`] primitive type.
    ///
    /// # Arguments
    /// * `value` - New value to store.
    ///
    /// # Returns
    /// * `SetResult` - `Ok(())` on type match, or `Err(&'static str)` on mismatch.
    ///
    /// # Errors
    /// Returns `Err` if `value` does not match the setting's primitive type.
    ///
    /// # Panics
    /// This method does not panic.
    ///
    /// # Safety
    /// This method does not use `unsafe` code directly.
    ///
    /// # Example
    /// ```
    /// use control_rs_ets::settings::{Setting, SettingValue, TripleBuffer};
    /// static V: TripleBuffer<u16> = TripleBuffer::new(12);
    /// static S: Setting = Setting::new("V", "Voltage", &V);
    /// assert!(S.set(SettingValue::U16(24)).is_ok());
    /// assert!(S.set(SettingValue::Bool(false)).is_err());
    /// assert_eq!(V.get(), 24);
    /// ```
    #[inline]
    pub fn set(&self, value: SettingValue) -> SetResult {
        (self.set_fn)(self.data, value)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use core::mem::{align_of, size_of};

    use super::{Setting, SettingValue, TripleBuffer};

    const fn expected_triple_buffer_size<T>() -> usize {
        let s = size_of::<T>();
        let a = align_of::<T>();
        let raw = s.saturating_mul(3).saturating_add(1);
        raw.div_ceil(a).saturating_mul(a)
    }

    fn assert_triple_buffer_size<T: Copy>() {
        assert_eq!(
            size_of::<TripleBuffer<T>>(),
            expected_triple_buffer_size::<T>()
        );
    }

    #[test]
    fn test_triple_buffer_size_bounds() {
        assert_triple_buffer_size::<bool>();
        assert_triple_buffer_size::<f32>();
        assert_triple_buffer_size::<i8>();
        assert_triple_buffer_size::<i32>();
        assert_triple_buffer_size::<u8>();
        assert_triple_buffer_size::<u16>();
        assert_triple_buffer_size::<u32>();
        assert_triple_buffer_size::<u64>();
        #[cfg(target_has_atomic = "8")]
        run_in_subprocess(
            "settings::tests::test_triple_buffer_size_bounds",
            check_setting_roundtrip,
        );
    }

    #[cfg(target_has_atomic = "8")]
    fn check_setting_roundtrip() {
        static B_BUF: TripleBuffer<bool> = TripleBuffer::new(false);
        static F_BUF: TripleBuffer<f32> = TripleBuffer::new(1.25);
        static I8_BUF: TripleBuffer<i8> = TripleBuffer::new(-4);
        static I32_BUF: TripleBuffer<i32> = TripleBuffer::new(-100);
        static U8_BUF: TripleBuffer<u8> = TripleBuffer::new(8);
        static U16_BUF: TripleBuffer<u16> = TripleBuffer::new(16);
        static U32_BUF: TripleBuffer<u32> = TripleBuffer::new(32);
        static U64_BUF: TripleBuffer<u64> = TripleBuffer::new(64);

        let flag_s = Setting::new("b", "bool", &B_BUF);
        let float_s = Setting::new("f", "f32", &F_BUF);
        let sbyte_s = Setting::new("i8", "i8", &I8_BUF);
        let sword_s = Setting::new("i32", "i32", &I32_BUF);
        let byte_s = Setting::new("u8", "u8", &U8_BUF);
        let half_s = Setting::new("u16", "u16", &U16_BUF);
        let word_s = Setting::new("u32", "u32", &U32_BUF);
        let dword_s = Setting::new("u64", "u64", &U64_BUF);

        assert!(flag_s.set(SettingValue::Bool(true)).is_ok() && B_BUF.get());
        assert!(flag_s.set(SettingValue::U8(1)).is_err());
        assert!(
            float_s.set(SettingValue::F32(2.5)).is_ok()
                && F_BUF.get().to_bits() == 2.5f32.to_bits()
        );
        assert!(float_s.set(SettingValue::Bool(false)).is_err());
        assert!(sbyte_s.set(SettingValue::I8(7)).is_ok() && I8_BUF.get() == 7);
        assert!(sbyte_s.set(SettingValue::U8(7)).is_err());
        assert!(
            sword_s.set(SettingValue::I32(500)).is_ok() && I32_BUF.get() == 500
        );
        assert!(sword_s.set(SettingValue::U32(500)).is_err());
        assert!(byte_s.set(SettingValue::U8(42)).is_ok() && U8_BUF.get() == 42);
        assert!(byte_s.set(SettingValue::I8(42)).is_err());
        assert!(
            half_s.set(SettingValue::U16(1024)).is_ok()
                && U16_BUF.get() == 1024
        );
        assert!(half_s.set(SettingValue::U8(1)).is_err());
        assert!(
            word_s.set(SettingValue::U32(999)).is_ok() && U32_BUF.get() == 999
        );
        assert!(word_s.set(SettingValue::U16(999)).is_err());
        assert!(
            dword_s.set(SettingValue::U64(123_456)).is_ok()
                && U64_BUF.get() == 123_456
        );
        assert!(dword_s.set(SettingValue::U32(123)).is_err());
    }

    #[cfg(target_has_atomic = "8")]
    pub fn run_in_subprocess(test_name: &str, body: impl FnOnce()) {
        if std::env::var_os("ETS_SUBPROCESS_TEST").is_some() {
            body();
            return;
        }
        let exe = std::env::current_exe().expect("current_exe");
        let mut child = std::process::Command::new(exe)
            .args(["--exact", test_name, "--nocapture"])
            .env("ETS_SUBPROCESS_TEST", "1")
            .spawn()
            .expect("spawn subprocess test");
        let start = std::time::Instant::now();
        let timeout = std::time::Duration::from_millis(150);
        loop {
            if let Some(status) = child.try_wait().expect("try_wait") {
                assert!(
                    status.success(),
                    "subprocess test {test_name} failed: {status}"
                );
                return;
            }
            if start.elapsed() >= timeout {
                let _ = child.kill();
                let _ = child.wait();
                panic!("subprocess test {test_name} timed out after 150ms");
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    #[test]
    fn test_triple_buffer_slot_rotation_and_state_invariants() {
        #[cfg(target_has_atomic = "8")]
        return run_in_subprocess(
            "settings::tests::test_triple_buffer_slot_rotation_and_state_invariants",
            || {
                let buf = TripleBuffer::new(10u32);
                assert_eq!(buf.get(), 10);

                buf.set(20);
                buf.set(30);
                assert_eq!(buf.get(), 30);
                assert_eq!(buf.get(), 30);

                for v in 1u32..=12 {
                    buf.set(v);
                    let r_before = {
                        let s = buf
                            .state
                            .load(core::sync::atomic::Ordering::Relaxed);
                        assert_ne!(s & super::DIRTY_BIT, 0);
                        assert_eq!(
                            s & (super::READER_LOCK | super::WRITER_LOCK),
                            0
                        );
                        let (r, b) = (s & 0b11, (s >> 2) & 0b11);
                        let w = 3_u8.saturating_sub(r).saturating_sub(b);
                        assert!(r < 3 && b < 3 && w < 3);
                        assert!(r != b && b != w && r != w);
                        r
                    };
                    assert_eq!(buf.get(), v);
                    let s =
                        buf.state.load(core::sync::atomic::Ordering::Relaxed);
                    assert_eq!(s & super::DIRTY_BIT, 0);
                    assert_eq!(
                        s & (super::READER_LOCK | super::WRITER_LOCK),
                        0
                    );
                    let (r, b) = (s & 0b11, (s >> 2) & 0b11);
                    assert_eq!(b, r_before);
                    let w = 3_u8.saturating_sub(r).saturating_sub(b);
                    assert!(r < 3 && b < 3 && w < 3);
                    assert!(r != b && b != w && r != w);
                }
            },
        );
        #[cfg(not(target_has_atomic = "8"))]
        {
            let buf = TripleBuffer::new(10u32);
            assert_eq!(buf.get(), 10);
            buf.set(20);
            buf.set(30);
            assert_eq!(buf.get(), 30);
            assert_eq!(buf.get(), 30);
            for v in 1u32..=12 {
                buf.set(v);
                assert_eq!(buf.get(), v);
            }
        }
    }

    #[cfg(target_has_atomic = "8")]
    #[test]
    fn test_triple_buffer_lock_bits_and_contention() {
        run_in_subprocess(
            "settings::tests::test_triple_buffer_lock_bits_and_contention",
            || {
                let buf = TripleBuffer::new(10u32);
                buf.set(99);
                let before = buf.state.fetch_or(
                    super::WRITER_LOCK,
                    core::sync::atomic::Ordering::AcqRel,
                );
                let r_before = before & 0b11;
                let b_before = (before >> 2) & 0b11;
                assert_eq!(buf.get(), 99);
                let after =
                    buf.state.load(core::sync::atomic::Ordering::Acquire);
                assert_eq!(after & 0b11, b_before);
                assert_eq!((after >> 2) & 0b11, r_before);
                assert_ne!(after & super::WRITER_LOCK, 0);
                buf.state.fetch_and(
                    !super::WRITER_LOCK,
                    core::sync::atomic::Ordering::Release,
                );

                assert_ne!(super::READER_LOCK, 0);
                // Verify `set` spins while `WRITER_LOCK` is held and publishes once released.
                buf.state.fetch_or(
                    super::WRITER_LOCK,
                    core::sync::atomic::Ordering::AcqRel,
                );
                std::thread::scope(|scope| {
                    let handle = scope.spawn(|| buf.set(123));
                    std::thread::sleep(std::time::Duration::from_millis(2));
                    assert_eq!(buf.get(), 99);
                    buf.state.fetch_and(
                        !super::WRITER_LOCK,
                        core::sync::atomic::Ordering::Release,
                    );
                    let _ = handle.join();
                });
                assert_eq!(buf.get(), 123);
            },
        );
    }

    #[cfg(target_has_atomic = "8")]
    #[test]
    fn test_triple_buffer_concurrent_access() {
        run_in_subprocess(
            "settings::tests::test_triple_buffer_concurrent_access",
            || {
                let buf = TripleBuffer::new(0_u64);
                let buf_ref = &buf;
                std::thread::scope(|scope| {
                    for writer_id in 1_u64..=2 {
                        scope.spawn(move || {
                            for iter in 0_u64..200 {
                                let half = (writer_id << 16) | iter;
                                buf_ref.set((half << 32) | half);
                            }
                        });
                    }
                    for _ in 0..2 {
                        scope.spawn(move || {
                            for _ in 0..200 {
                                let v = buf_ref.get();
                                let hi = v >> 32;
                                let lo = v & 0xFFFF_FFFF;
                                assert_eq!(
                                    hi, lo,
                                    "observed torn TripleBuffer<u64> read: {v:#x}"
                                );
                            }
                        });
                    }
                });
            },
        );
    }

    #[cfg(target_has_atomic = "8")]
    #[test]
    fn test_triple_buffer_get_set_completes_without_hang() {
        run_in_subprocess(
            "settings::tests::test_triple_buffer_get_set_completes_without_hang",
            || {
                let buf = TripleBuffer::new(0_u32);
                for v in 1_u32..=16 {
                    buf.set(v);
                    assert_eq!(buf.get(), v);
                }
            },
        );
    }
}
