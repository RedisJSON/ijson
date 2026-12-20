//! Functionality relating to the JSON number type
#![allow(clippy::float_cmp)]

use half::{bf16, f16};
use std::alloc::{alloc, dealloc, Layout};
use std::cmp::Ordering;
use std::convert::{TryFrom, TryInto};
use std::fmt::{self, Debug, Formatter};
use std::hash::Hash;

use crate::{
    decimal::Decimal,
    value::{TypeTag, ALIGNMENT, TAG_SIZE_BITS},
    Defrag, DefragAllocator, IValue,
};

#[repr(usize)]
#[derive(Copy, Clone, PartialEq, Eq)]
enum NumberTag {
    F64 = TypeTag::F64 as usize,
    I64 = TypeTag::I64 as usize,
    U64OrDec128 = TypeTag::U64OrDec128 as usize,
    Inline = TypeTag::InlineInt as usize,
}

impl From<usize> for NumberTag {
    fn from(other: usize) -> Self {
        // Safety: `% ALIGNMENT` can only return valid variants
        unsafe { std::mem::transmute(other % ALIGNMENT) }
    }
}
impl From<NumberTag> for TypeTag {
    fn from(tag: NumberTag) -> Self {
        // Safety: all NumberTag variants are equal to their corresponding TypeTags
        unsafe { std::mem::transmute(tag as usize) }
    }
}

/// High word of a `NumberTag::U64OrDec128` cell that holds a u64 at or above 2^63. It is a
/// decimal128 sNaN pattern, which a finite decimal never has; any other high word is a decimal's.
const WIDE_U64_MARKER: u64 = 0x7E00_0000_0000_0000;

/// What a number holds. `NumberTag::U64OrDec128` is a 16-byte cell shared by u64 values at or
/// above 2^63 and decimals, told apart by its high word.
#[derive(Copy, Clone, PartialEq, Eq)]
enum Kind {
    Inline,
    I64,
    U64,
    F64,
    Dec,
}

/// The value an [`INumber`] holds, by kind.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum NumberRepr {
    /// An integer in the i64 range.
    Int(i64),
    /// An integer above `i64::MAX`.
    UInt(u64),
    /// A finite binary floating point number.
    Float(f64),
    /// A finite decimal floating point number.
    Decimal(Decimal),
}

impl PartialEq for NumberRepr {
    fn eq(&self, other: &Self) -> bool {
        self.partial_cmp(other) == Some(Ordering::Equal)
    }
}

impl PartialOrd for NumberRepr {
    /// Exact across kinds, as [`INumber`] orders: `1 == 1.0`, and a decimal compares by its value.
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        use NumberRepr::{Float, Int, UInt};
        if matches!(self, Float(x) if x.is_nan()) || matches!(other, Float(x) if x.is_nan()) {
            return None;
        }
        Some(match (*self, *other) {
            (Int(a), Int(b)) => a.cmp(&b),
            (UInt(a), UInt(b)) => a.cmp(&b),
            (Float(a), Float(b)) => a.partial_cmp(&b)?,
            (NumberRepr::Decimal(a), NumberRepr::Decimal(b)) => a.cmp(&b),
            // An INumber's UInt is above i64::MAX, but a constructed one may not be.
            (Int(a), UInt(b)) => u64::try_from(a).map_or(Ordering::Less, |a| a.cmp(&b)),
            (Int(a), Float(b)) => cmp_i64_to_f64(a, b),
            (UInt(a), Float(b)) => cmp_u64_to_f64(a, b),
            (NumberRepr::Decimal(a), Int(b)) => a.cmp_i64(b),
            (NumberRepr::Decimal(a), UInt(b)) => a.cmp_u64(b),
            // Every decimal is finite.
            (NumberRepr::Decimal(_), Float(b)) if b == f64::INFINITY => Ordering::Less,
            (NumberRepr::Decimal(_), Float(b)) if b == f64::NEG_INFINITY => Ordering::Greater,
            (NumberRepr::Decimal(a), Float(b)) => a.cmp_f64(b),
            (UInt(_) | Float(_), Int(_))
            | (Float(_), UInt(_))
            | (Int(_) | UInt(_) | Float(_), NumberRepr::Decimal(_)) => {
                other.partial_cmp(self)?.reverse()
            }
        })
    }
}

fn can_represent_as_f64(x: u64) -> bool {
    x.leading_zeros() + x.trailing_zeros() >= 11
}
fn can_represent_as_f32(x: u64) -> bool {
    x.leading_zeros() + x.trailing_zeros() >= 40
}

fn cmp_i64_to_f64(a: i64, b: f64) -> Ordering {
    if a < 0 {
        cmp_u64_to_f64(a.wrapping_neg() as u64, -b).reverse()
    } else {
        cmp_u64_to_f64(a as u64, b)
    }
}
fn cmp_u64_to_f64(a: u64, b: f64) -> Ordering {
    if can_represent_as_f64(a) {
        // If we can represent as an f64, we can just cast and compare
        (a as f64).partial_cmp(&b).unwrap()
    } else if b <= (0x0020_0000_0000_0000_u64 as f64) {
        // If the floating point number is less than all non-representable
        // integers, and our integer is non-representable, then we know
        // the integer is greater.
        Ordering::Greater
    } else if b >= u64::MAX as f64 {
        // If the floating point number is larger than the largest u64, then
        // the integer is smaller.
        Ordering::Less
    } else {
        // The remaining floating point values can be losslessly converted to u64.
        a.cmp(&(b as u64))
    }
}

// Range of a 61-bit signed integer.
const INLINE_LOWER: i64 = i64::MIN >> TAG_SIZE_BITS;
const INLINE_UPPER: i64 = i64::MAX >> TAG_SIZE_BITS;

/// The `INumber` type represents a JSON number. It is decoupled from any specific
/// representation, and internally uses several. `INumber::repr()` tells which one
/// a number holds: an `i64`, a `u64` above `i64::MAX`, an `f64` or a `Decimal`.
/// To use a number as a given type, the caller converts it using one of the
/// fallible `to_xxx` functions and handles the cases where the number does not
/// convert to the desired type.
///
/// Special floating point values (eg. NaN, Infinity, etc.) cannot be stored within
/// an `INumber`.
///
/// Whilst `INumber` does not consider `2.0` and `2` to be different numbers (ie.
/// they will compare equal) it does allow you to distinguish them using the
/// method `INumber::has_decimal_point()`. That said, calling `to_i32` on
/// `2.0` will succeed with the value `2`.
///
/// `INumber` can store any number representable with an `f64`, `i64` or `u64`, and
/// any other JSON number as an IEEE 754 decimal128 (`Decimal`): 34 significant
/// digits, rounded half-even, with exponents from -6176 to 6111. `ijson::parse_str`
/// reads each number's text: an int stays an int; any other number is an `f64` when
/// the f64's shortest text has the literal's value, else a decimal, so
/// `0.10000000000000001` and `1e400` keep their value. A serde `Deserializer`
/// hands over each number as serde's `f64` instead: `serde_json::from_str::<IValue>`
/// reads `0.10000000000000001` back as `0.1`.
///
/// Any number representable with an `i8` or a `u8` can be stored in an `INumber`
/// without a heap allocation (so JSON byte arrays are relatively efficient).
/// Integers up to 24 bits can be stored with a 4-byte heap allocation.
#[repr(transparent)]
#[derive(Clone)]
pub struct INumber(pub(crate) IValue);

value_subtype_impls!(INumber, into_number, as_number, as_number_mut);

impl INumber {
    fn layout(tag: NumberTag) -> Layout {
        match tag {
            NumberTag::I64 => Layout::new::<i64>(),
            NumberTag::U64OrDec128 => Layout::new::<[u64; 2]>(),
            NumberTag::F64 => Layout::new::<f64>(),
            // Inline numbers are stored in the pointer itself, so no layout is needed
            NumberTag::Inline => unreachable!(),
        }
    }

    /// Returns the number zero (without a decimal point). Does not allocate.
    #[must_use]
    pub fn zero() -> Self {
        // Safety: 0 is in the inline range
        unsafe { Self::new_inline(0) }
    }
    /// Returns the number one (without a decimal point). Does not allocate.
    #[must_use]
    pub fn one() -> Self {
        // Safety: 1 is in the inline range
        unsafe { Self::new_inline(1) }
    }
    // Safety: Value must be in the range INLINE_LOWER..=INLINE_UPPER
    unsafe fn new_inline(value: i64) -> Self {
        INumber(IValue::new_ptr(
            (value << TAG_SIZE_BITS) as *mut u8,
            TypeTag::InlineInt,
        ))
    }
    fn new_ptr(tag: NumberTag) -> Self {
        unsafe { INumber(IValue::new_ptr(alloc(Self::layout(tag)), tag.into())) }
    }

    fn type_tag(&self) -> NumberTag {
        self.0.ptr_usize().into()
    }
    fn kind(&self) -> Kind {
        match self.type_tag() {
            NumberTag::Inline => Kind::Inline,
            NumberTag::I64 => Kind::I64,
            NumberTag::F64 => Kind::F64,
            NumberTag::U64OrDec128 => {
                // SAFETY: a U64-tagged number points to an initialized 16-byte cell.
                if unsafe { self.wide_unchecked() }[1] == WIDE_U64_MARKER {
                    Kind::U64
                } else {
                    Kind::Dec
                }
            }
        }
    }
    fn is_inline(&self) -> bool {
        self.type_tag() == NumberTag::Inline
    }

    fn new_i64(value: i64) -> Self {
        if (INLINE_LOWER..=INLINE_UPPER).contains(&value) {
            // Safety: We know this is in the inline range
            unsafe { Self::new_inline(value) }
        } else {
            let mut res = Self::new_ptr(NumberTag::I64);
            // Safety: We know this is an i64 because we just created it
            unsafe {
                res.ptr_mut().cast::<i64>().write(value);
            }
            res
        }
    }
    fn new_u64(value: u64) -> Self {
        if let Ok(val) = i64::try_from(value) {
            Self::new_i64(val)
        } else {
            // Safety: We know this is a u64 because we just created it
            Self::new_wide([value, WIDE_U64_MARKER])
        }
    }
    fn new_wide(words: [u64; 2]) -> Self {
        let mut res = Self::new_ptr(NumberTag::U64OrDec128);
        // SAFETY: new_ptr allocated a 16-byte, 8-aligned cell for the U64 tag.
        unsafe {
            res.ptr_mut().cast::<[u64; 2]>().write(words);
        }
        res
    }
    /// Boxes a decimal exactly, without classifying it (see [`Decimal::into_inumber`]).
    pub(crate) fn new_decimal(value: Decimal) -> Self {
        Self::new_wide(value.to_words())
    }
    pub(crate) fn new_f64(value: f64) -> Self {
        let mut res = Self::new_ptr(NumberTag::F64);
        // Safety: We know this is an f64 because we just created it
        unsafe {
            res.ptr_mut().cast::<f64>().write(value);
        }
        res
    }

    pub(crate) fn clone_impl(&self) -> IValue {
        // Safety: We only call methods appropriate for the matched type
        unsafe {
            match self.type_tag() {
                NumberTag::Inline => self.0.raw_copy(),
                NumberTag::I64 => Self::new_i64(*self.i64_unchecked()).0,
                NumberTag::U64OrDec128 => Self::new_wide(*self.wide_unchecked()).0,
                NumberTag::F64 => Self::new_f64(*self.f64_unchecked()).0,
            }
        }
    }
    pub(crate) fn drop_impl(&mut self) {
        if !self.is_inline() {
            unsafe {
                dealloc(self.0.ptr(), Self::layout(self.type_tag()));
            }
        }
    }

    unsafe fn ptr_mut(&mut self) -> *mut u64 {
        self.0.ptr().cast()
    }
    unsafe fn ptr(&self) -> *const u64 {
        self.0.ptr().cast()
    }
    unsafe fn inline_int_unchecked(&self) -> i64 {
        self.0.ptr_usize() as i64 >> TAG_SIZE_BITS
    }
    unsafe fn i64_unchecked(&self) -> &i64 {
        &*self.ptr().cast()
    }
    unsafe fn u64_unchecked(&self) -> &u64 {
        &*self.ptr()
    }
    unsafe fn f64_unchecked(&self) -> &f64 {
        &*self.ptr().cast()
    }
    /// # Safety
    ///
    /// The type tag must be `U64OrDec128`.
    unsafe fn wide_unchecked(&self) -> &[u64; 2] {
        &*self.ptr().cast()
    }
    /// # Safety
    ///
    /// The kind must be `Dec`.
    unsafe fn decimal_unchecked(&self) -> Decimal {
        Decimal::from_words(*self.wide_unchecked())
    }
    // Currently unused, but may be useful in the future
    // unsafe fn i64_unchecked_mut(&mut self) -> &mut i64 {
    //     &mut *self.ptr_mut().cast()
    // }
    // unsafe fn u64_unchecked_mut(&mut self) -> &mut u64 {
    //     &mut *self.ptr_mut()
    // }
    // unsafe fn f64_unchecked_mut(&mut self) -> &mut f64 {
    //     &mut *self.ptr_mut().cast()
    // }

    /// Converts this number to an i64 if it can be represented exactly.
    /// A decimal gives `None`: the result would not keep its digits, even when it has the same
    /// value (see [`INumber::is_decimal`]).
    #[must_use]
    pub fn to_i64(&self) -> Option<i64> {
        // Safety: We only call methods appropriate for the type
        unsafe {
            match self.kind() {
                Kind::Inline => Some(self.inline_int_unchecked()),
                Kind::I64 => Some(*self.i64_unchecked()),
                // all u64 values are in the range [i64::MAX, u64::MAX)
                Kind::U64 => None,
                Kind::F64 => {
                    let v = *self.f64_unchecked();
                    if v.fract() == 0.0 && i64::MIN as f64 <= v && v < i64::MAX as f64 {
                        Some(v as i64)
                    } else {
                        None
                    }
                }
                Kind::Dec => None,
            }
        }
    }
    /// Converts this number to an f64 if it can be represented exactly.
    /// A decimal gives `None`: the result would not keep its digits, even when it has the same
    /// value (see [`INumber::is_decimal`]).
    #[must_use]
    pub fn to_u64(&self) -> Option<u64> {
        // Safety: We only call methods appropriate for the type
        unsafe {
            match self.kind() {
                Kind::Inline => u64::try_from(self.inline_int_unchecked()).ok(),
                Kind::I64 => u64::try_from(*self.i64_unchecked()).ok(),
                Kind::U64 => Some(*self.u64_unchecked()),
                Kind::F64 => {
                    let v = *self.f64_unchecked();
                    if v.fract() == 0.0 && 0.0 <= v && v < u64::MAX as f64 {
                        Some(v as u64)
                    } else {
                        None
                    }
                }
                Kind::Dec => None,
            }
        }
    }
    /// Converts this number to an isize if it can be represented exactly.
    #[must_use]
    pub fn to_isize(&self) -> Option<isize> {
        self.to_i64().map(|v| v as _)
    }
    /// Converts this number to a usize if it can be represented exactly.
    #[must_use]
    pub fn to_usize(&self) -> Option<usize> {
        self.to_u64().map(|v| v as _)
    }
    /// Converts this number to an i8 if it can be represented exactly.
    #[must_use]
    pub fn to_i8(&self) -> Option<i8> {
        self.to_i64().and_then(|x| x.try_into().ok())
    }
    /// Converts this number to a u8 if it can be represented exactly.
    #[must_use]
    pub fn to_u8(&self) -> Option<u8> {
        self.to_u64().and_then(|x| x.try_into().ok())
    }
    /// Converts this number to an i16 if it can be represented exactly.
    #[must_use]
    pub fn to_i16(&self) -> Option<i16> {
        self.to_i64().and_then(|x| x.try_into().ok())
    }
    /// Converts this number to a u16 if it can be represented exactly.
    #[must_use]
    pub fn to_u16(&self) -> Option<u16> {
        self.to_u64().and_then(|x| x.try_into().ok())
    }
    /// Converts this number to an i32 if it can be represented exactly.
    #[must_use]
    pub fn to_i32(&self) -> Option<i32> {
        self.to_i64().and_then(|x| x.try_into().ok())
    }
    /// Converts this number to a u32 if it can be represented exactly.
    #[must_use]
    pub fn to_u32(&self) -> Option<u32> {
        self.to_u64().and_then(|x| x.try_into().ok())
    }
    /// The value this number holds, by kind.
    #[must_use]
    pub fn repr(&self) -> NumberRepr {
        // SAFETY: We only call methods appropriate for the kind
        unsafe {
            match self.kind() {
                Kind::Inline => NumberRepr::Int(self.inline_int_unchecked()),
                Kind::I64 => NumberRepr::Int(*self.i64_unchecked()),
                Kind::U64 => NumberRepr::UInt(*self.u64_unchecked()),
                Kind::F64 => NumberRepr::Float(*self.f64_unchecked()),
                Kind::Dec => NumberRepr::Decimal(self.decimal_unchecked()),
            }
        }
    }
    /// Whether this number is a decimal (see [`Decimal`]).
    #[must_use]
    pub fn is_decimal(&self) -> bool {
        match self.kind() {
            Kind::Dec => true,
            Kind::Inline | Kind::I64 | Kind::U64 | Kind::F64 => false,
        }
    }
    /// This allows distinguishing between `1.0` and `1` in the original JSON.
    /// Numeric operations will otherwise treat these two values as equivalent.
    #[must_use]
    pub fn has_decimal_point(&self) -> bool {
        match self.kind() {
            Kind::F64 | Kind::Dec => true,
            Kind::Inline | Kind::I64 | Kind::U64 => false,
        }
    }
    /// Converts this number to an f64, potentially losing precision in the process.
    #[must_use]
    pub fn to_f64_lossy(&self) -> f64 {
        // SAFETY: We only call methods appropriate for the kind
        unsafe {
            match self.kind() {
                Kind::Inline => self.inline_int_unchecked() as f64,
                Kind::I64 => *self.i64_unchecked() as f64,
                Kind::U64 => *self.u64_unchecked() as f64,
                Kind::F64 => *self.f64_unchecked(),
                Kind::Dec => self.decimal_unchecked().to_f64_lossy(),
            }
        }
    }
    /// Converts this number to an f64 if it can be represented exactly.
    /// A decimal gives `None`: the result would not keep its digits, even when it has the same
    /// value (see [`INumber::is_decimal`]).
    #[must_use]
    pub fn to_f64(&self) -> Option<f64> {
        // Safety: We only call methods appropriate for the type
        unsafe {
            match self.kind() {
                Kind::Inline => {
                    let v = self.inline_int_unchecked();
                    let can_represent = if v < 0 {
                        can_represent_as_f64(v.wrapping_neg() as u64)
                    } else {
                        can_represent_as_f64(v as u64)
                    };
                    if can_represent {
                        Some(v as f64)
                    } else {
                        None
                    }
                }
                Kind::I64 => {
                    let v = *self.i64_unchecked();
                    let can_represent = if v < 0 {
                        can_represent_as_f64(v.wrapping_neg() as u64)
                    } else {
                        can_represent_as_f64(v as u64)
                    };
                    if can_represent {
                        Some(v as f64)
                    } else {
                        None
                    }
                }
                Kind::U64 => {
                    let v = *self.u64_unchecked();
                    if can_represent_as_f64(v) {
                        Some(v as f64)
                    } else {
                        None
                    }
                }
                Kind::F64 => Some(*self.f64_unchecked()),
                Kind::Dec => None,
            }
        }
    }
    /// Converts this number to an f32, potentially losing precision in the process.
    #[must_use]
    pub fn to_f32_lossy(&self) -> f32 {
        self.to_f64_lossy() as f32
    }
    /// Converts this number to an f32 if it can be represented exactly.
    /// A decimal gives `None`: the result would not keep its digits, even when it has the same
    /// value (see [`INumber::is_decimal`]).
    #[must_use]
    pub fn to_f32(&self) -> Option<f32> {
        // Safety: We only call methods appropriate for the type
        unsafe {
            match self.kind() {
                Kind::Inline => {
                    let v = self.inline_int_unchecked();
                    let can_represent = if v < 0 {
                        can_represent_as_f32(v.wrapping_neg() as u64)
                    } else {
                        can_represent_as_f32(v as u64)
                    };
                    if can_represent {
                        Some(v as f32)
                    } else {
                        None
                    }
                }
                Kind::I64 => {
                    let v = *self.i64_unchecked();
                    let can_represent = if v < 0 {
                        can_represent_as_f32(v.wrapping_neg() as u64)
                    } else {
                        can_represent_as_f32(v as u64)
                    };
                    if can_represent {
                        Some(v as f32)
                    } else {
                        None
                    }
                }
                Kind::U64 => {
                    let v = *self.u64_unchecked();
                    if can_represent_as_f32(v) {
                        Some(v as f32)
                    } else {
                        None
                    }
                }
                Kind::F64 => {
                    let v = *self.f64_unchecked();
                    let u = v as f32;
                    if v == f64::from(u) {
                        Some(u)
                    } else {
                        None
                    }
                }
                Kind::Dec => None,
            }
        }
    }
    /// Converts this number to an f16, potentially losing precision in the process.
    #[must_use]
    pub fn to_f16_lossy(&self) -> f16 {
        f16::from_f32(self.to_f32_lossy())
    }
    /// Converts this number to an f16 if it can be represented exactly.
    #[must_use]
    pub fn to_f16(&self) -> Option<f16> {
        self.to_f32().and_then(|v| {
            let u = f16::from_f32(v);
            if v == f32::from(u) {
                Some(u)
            } else {
                None
            }
        })
    }
    /// Converts this number to a bf16, potentially losing precision in the process.
    #[must_use]
    pub fn to_bf16_lossy(&self) -> bf16 {
        bf16::from_f32(self.to_f32_lossy())
    }
    /// Converts this number to a bf16 if it can be represented exactly.
    #[must_use]
    pub fn to_bf16(&self) -> Option<bf16> {
        self.to_f32().and_then(|v| {
            let u = bf16::from_f32(v);
            if v == f32::from(u) {
                Some(u)
            } else {
                None
            }
        })
    }

    fn cmp_impl(&self, other: &Self) -> Ordering {
        if self.kind() == other.kind() {
            // Safety: we know type tags are the same
            unsafe { self.cmp_homogenous_tags(other) }
        } else {
            // Safety: we know type tags are different
            unsafe { self.cmp_heterogenous_tags(other) }
        }
    }
    // Safety: type tags must be the same
    unsafe fn cmp_homogenous_tags(&self, other: &Self) -> Ordering {
        use Kind::*;
        // Safety: We only call methods appropriate for the matched type
        match self.kind() {
            Inline => self
                .inline_int_unchecked()
                .cmp(&other.inline_int_unchecked()),
            I64 => self.i64_unchecked().cmp(other.i64_unchecked()),
            U64 => self.u64_unchecked().cmp(other.u64_unchecked()),
            F64 => self
                .f64_unchecked()
                .partial_cmp(other.f64_unchecked())
                .unwrap(),
            Dec => self.decimal_unchecked().cmp(&other.decimal_unchecked()),
        }
    }
    // Safety: type tags must be different
    unsafe fn cmp_heterogenous_tags(&self, other: &Self) -> Ordering {
        use Kind::*;
        // Safety: We only call methods appropriate for the matched type
        match (self.kind(), other.kind()) {
            (Inline, I64) => self.inline_int_unchecked().cmp(&*other.i64_unchecked()),
            // all inline values are in the range [-2^61, 2^61)
            (Inline, U64) => Ordering::Less,
            (Inline, F64) => cmp_i64_to_f64(self.inline_int_unchecked(), *other.f64_unchecked()),
            (Inline, Dec) => other
                .decimal_unchecked()
                .cmp_i64(self.inline_int_unchecked())
                .reverse(),

            // all u64 values are in the range [i64::MAX, u64::MAX)
            (I64, U64) => Ordering::Less,
            (I64, F64) => cmp_i64_to_f64(*self.i64_unchecked(), *other.f64_unchecked()),
            (I64, Dec) => other
                .decimal_unchecked()
                .cmp_i64(*self.i64_unchecked())
                .reverse(),

            (U64, F64) => cmp_u64_to_f64(*self.u64_unchecked(), *other.f64_unchecked()),
            (U64, Dec) => other
                .decimal_unchecked()
                .cmp_u64(*self.u64_unchecked())
                .reverse(),

            (F64, Dec) => other
                .decimal_unchecked()
                .cmp_f64(*self.f64_unchecked())
                .reverse(),

            // Equal kinds are sent to cmp_homogenous_tags instead.
            (Inline, Inline) | (I64, I64) | (U64, U64) | (F64, F64) | (Dec, Dec) => {
                self.cmp_homogenous_tags(other)
            }

            // Non-number types do not exist for INumbers. All cases covered here are inverse of the above.
            (I64, Inline)
            | (U64, Inline)
            | (U64, I64)
            | (F64, Inline)
            | (F64, I64)
            | (F64, U64)
            | (Dec, Inline)
            | (Dec, I64)
            | (Dec, U64)
            | (Dec, F64) => other.cmp_heterogenous_tags(self).reverse(),
        }
    }

    pub(crate) fn mem_allocated(&self) -> usize {
        if self.is_inline() {
            0
        } else {
            Self::layout(self.type_tag()).size()
        }
    }
}

impl Hash for INumber {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        match self.repr() {
            // A decimal hashes like the int, u64 or f64 it equals.
            NumberRepr::Decimal(d) => d.hash(state),
            NumberRepr::Int(_) | NumberRepr::UInt(_) | NumberRepr::Float(_) => {
                if let Some(v) = self.to_i64() {
                    v.hash(state);
                } else if let Some(v) = self.to_u64() {
                    v.hash(state);
                } else if let Some(v) = self.to_f64() {
                    let bits = if v == 0.0 {
                        0 // this accounts for +0.0 and -0.0
                    } else {
                        v.to_bits()
                    };
                    bits.hash(state);
                }
            }
        }
    }
}

impl From<u64> for INumber {
    fn from(v: u64) -> Self {
        Self::new_u64(v)
    }
}
/// Classifies the decimal as a parse does (see [`Decimal::into_inumber`]).
impl From<Decimal> for INumber {
    fn from(v: Decimal) -> Self {
        v.into_inumber()
    }
}
impl From<u32> for INumber {
    fn from(v: u32) -> Self {
        // Safety: All u32s are in the inline range
        unsafe { Self::new_inline(v as i64) }
    }
}
impl From<u16> for INumber {
    fn from(v: u16) -> Self {
        // Safety: All u16s are in the inline range
        unsafe { Self::new_inline(v as i64) }
    }
}
impl From<u8> for INumber {
    fn from(v: u8) -> Self {
        // Safety: All u8s are in the inline range
        unsafe { Self::new_inline(v as i64) }
    }
}
impl From<usize> for INumber {
    fn from(v: usize) -> Self {
        Self::new_u64(v as u64)
    }
}
impl From<i64> for INumber {
    fn from(v: i64) -> Self {
        Self::new_i64(v)
    }
}
impl From<i32> for INumber {
    fn from(v: i32) -> Self {
        // Safety: All i32s are in the inline range
        unsafe { Self::new_inline(v as i64) }
    }
}
impl From<i16> for INumber {
    fn from(v: i16) -> Self {
        // Safety: All i16s are in the inline range
        unsafe { Self::new_inline(v as i64) }
    }
}
impl From<i8> for INumber {
    fn from(v: i8) -> Self {
        // Safety: All i8s are in the inline range
        unsafe { Self::new_inline(v as i64) }
    }
}
impl From<isize> for INumber {
    fn from(v: isize) -> Self {
        Self::new_i64(v as i64)
    }
}
impl TryFrom<f64> for INumber {
    type Error = ();
    fn try_from(v: f64) -> Result<Self, ()> {
        if v.is_finite() {
            Ok(Self::new_f64(v))
        } else {
            Err(())
        }
    }
}
impl TryFrom<f32> for INumber {
    type Error = ();
    fn try_from(v: f32) -> Result<Self, ()> {
        if v.is_finite() {
            Ok(Self::new_f64(v as f64))
        } else {
            Err(())
        }
    }
}
impl TryFrom<f16> for INumber {
    type Error = ();
    fn try_from(v: f16) -> Result<Self, ()> {
        if v.is_finite() {
            Ok(Self::new_f64(f64::from(v)))
        } else {
            Err(())
        }
    }
}
impl TryFrom<bf16> for INumber {
    type Error = ();
    fn try_from(v: bf16) -> Result<Self, ()> {
        if v.is_finite() {
            Ok(Self::new_f64(f64::from(v)))
        } else {
            Err(())
        }
    }
}

impl PartialEq for INumber {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for INumber {}
impl Ord for INumber {
    fn cmp(&self, other: &Self) -> Ordering {
        // Fast path, pointers are equal
        if self.0.raw_eq(&other.0) {
            Ordering::Equal
        } else {
            self.cmp_impl(other)
        }
    }
}
impl PartialOrd for INumber {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Debug for INumber {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self.repr() {
            NumberRepr::Decimal(d) => Debug::fmt(&d, f),
            NumberRepr::Int(_) | NumberRepr::UInt(_) | NumberRepr::Float(_) => {
                if let Some(v) = self.to_i64() {
                    Debug::fmt(&v, f)
                } else if let Some(v) = self.to_u64() {
                    Debug::fmt(&v, f)
                } else if let Some(v) = self.to_f64() {
                    Debug::fmt(&v, f)
                } else {
                    unreachable!()
                }
            }
        }
    }
}

impl Default for INumber {
    fn default() -> Self {
        Self::zero()
    }
}

impl<A: DefragAllocator> Defrag<A> for INumber {
    fn defrag(mut self, defrag_allocator: &mut A) -> Self {
        match self.type_tag() {
            NumberTag::Inline => self,
            t => {
                let layout = Self::layout(t);
                unsafe {
                    let ptr = self.ptr_mut();
                    self.0
                        .set_ptr(defrag_allocator.realloc_ptr(ptr.cast(), layout));
                }
                self
            }
        }
    }
}

#[cfg(test)]
mod tests;
