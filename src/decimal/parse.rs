//! Text to decimal: the JSON grammar, then rounding to 34 digits.

use std::error::Error;
use std::fmt::{self, Display, Formatter};
use std::str::FromStr;

use crate::number::INumber;

use super::repr::PRECISION;
use super::Decimal;

/// Digits the canonical constructor keeps before the sticky digit: one more than the
/// precision, so the rounding digit is exact.
const KEPT_DIGITS: usize = PRECISION as usize + 1;

/// The digits of the low u64 half of a kept coefficient.
const LOW_DIGITS: usize = 18;

/// 10^n for every n a u64 holds.
const POWERS_OF_TEN: [u64; 20] = {
    let mut powers = [1; 20];
    let mut n = 1;
    while n < powers.len() {
        powers[n] = powers[n - 1] * 10;
        n += 1;
    }
    powers
};

/// The error of parsing a [`Decimal`] from text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParseDecimalError {
    kind: ParseErrorKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParseErrorKind {
    /// The text is not a JSON number.
    Syntax,
    /// The magnitude is at least 10^6145 after rounding to 34 digits.
    OutOfRange,
}

impl ParseDecimalError {
    pub(crate) const SYNTAX: Self = Self {
        kind: ParseErrorKind::Syntax,
    };
    pub(super) const OUT_OF_RANGE: Self = Self {
        kind: ParseErrorKind::OutOfRange,
    };
}

impl Display for ParseDecimalError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self.kind {
            ParseErrorKind::Syntax => f.write_str("invalid JSON number"),
            ParseErrorKind::OutOfRange => f.write_str("number out of range"),
        }
    }
}

impl Error for ParseDecimalError {}

impl Decimal {
    /// `[-]coefficient * 10^exponent`, rounded as [`Decimal::from_str`] rounds its text.
    pub(crate) fn from_coefficient(
        is_negative: bool,
        coefficient: u128,
        exponent: i64,
    ) -> Result<Self, ParseDecimalError> {
        if let Some(decimal) = Self::from_reduced_parts(is_negative, coefficient, exponent) {
            return Ok(decimal);
        }
        Self::rounded(is_negative, coefficient, false, exponent)
            .ok_or(ParseDecimalError::OUT_OF_RANGE)
    }

    /// [`Decimal::from_digits`] for a non-zero value whose digits spell a u64 at an in-range
    /// quantum, which needs no rounding: `None` otherwise.
    fn from_u64_digits(
        is_negative: bool,
        integer: &[u8],
        fraction: &[u8],
        exponent: i64,
    ) -> Option<Self> {
        // At most 19 digits, so the coefficient fits.
        if integer.len() + fraction.len() > POWERS_OF_TEN.len() - 1 {
            return None;
        }
        let mut coefficient =
            digits_value(integer) * POWERS_OF_TEN[fraction.len()] + digits_value(fraction);
        if coefficient == 0 {
            return None;
        }
        let mut exponent = exponent.checked_sub(i64::try_from(fraction.len()).ok()?)?;
        while coefficient.is_multiple_of(10) {
            coefficient /= 10;
            exponent = exponent.checked_add(1)?;
        }
        Self::from_reduced_parts(is_negative, u128::from(coefficient), exponent)
    }

    /// `[-]integer.fraction * 10^exponent` (ASCII digits), rounded half-even to 34 digits with
    /// gradual underflow, from its first 35 significant digits and whether any later digit is
    /// non-zero.
    fn from_digits(
        is_negative: bool,
        integer: &[u8],
        fraction: &[u8],
        exponent: i64,
    ) -> Result<Self, ParseDecimalError> {
        if let Some(decimal) = Self::from_u64_digits(is_negative, integer, fraction, exponent) {
            return Ok(decimal);
        }
        // The zeros at each end of the digits, across the decimal point.
        let mut leading = leading_zeros(integer);
        if leading == integer.len() {
            leading += leading_zeros(fraction);
        }
        let mut trailing = trailing_zeros(fraction);
        if trailing == fraction.len() {
            trailing += trailing_zeros(integer);
        }
        let total = integer.len() + fraction.len();
        let significant = total.saturating_sub(leading + trailing);
        let mut last_exponent = exponent
            .saturating_sub(saturating_i64(fraction.len()))
            .saturating_add(saturating_i64(trailing));

        let kept = significant.min(KEPT_DIGITS);
        // The kept digits start after the leading zeros and end at most at the trailing ones
        // (at `total` for all zeros), so both ranges are in bounds.
        let end = leading + kept;
        let from_integer = &integer[leading.min(integer.len())..end.min(integer.len())];
        let from_fraction =
            &fraction[leading.saturating_sub(integer.len())..end.saturating_sub(integer.len())];
        let mut digits = [0_u8; KEPT_DIGITS];
        let (head, rest) = digits.split_at_mut(from_integer.len());
        head.copy_from_slice(from_integer);
        rest[..from_fraction.len()].copy_from_slice(from_fraction);
        let (high, low) = digits[..kept].split_at(kept.saturating_sub(LOW_DIGITS));
        let coefficient = u128::from(digits_value(high)) * u128::from(POWERS_OF_TEN[low.len()])
            + u128::from(digits_value(low));
        // The last significant digit is non-zero, so the dropped digits are never all zero.
        let is_sticky = significant > KEPT_DIGITS;
        if is_sticky {
            last_exponent = last_exponent.saturating_add(saturating_i64(significant - KEPT_DIGITS));
        }
        Self::rounded(is_negative, coefficient, is_sticky, last_exponent)
            .ok_or(ParseDecimalError::OUT_OF_RANGE)
    }
}

impl FromStr for Decimal {
    type Err = ParseDecimalError;

    /// Parses a JSON number (RFC 8259 grammar, no surrounding whitespace), rounded half-even to
    /// 34 digits with gradual underflow. The result is not classified (see
    /// [`Decimal::into_inumber`]).
    fn from_str(text: &str) -> Result<Self, ParseDecimalError> {
        let number = NumberText::scan(text).ok_or(ParseDecimalError::SYNTAX)?;
        Self::from_digits(
            number.is_negative,
            number.integer,
            number.fraction,
            number.exponent,
        )
    }
}

impl FromStr for INumber {
    type Err = ParseDecimalError;

    /// Parses a JSON number (RFC 8259 grammar, no surrounding whitespace) and classifies it as
    /// a parse does: an integer-shaped number that fits i64 or u64 is that int; any other
    /// number is classified by [`Decimal::into_inumber`] (`15.0` is the f64 15).
    fn from_str(text: &str) -> Result<Self, ParseDecimalError> {
        let decimal: Decimal = text.parse()?;
        // `-0` is a float, as a parse reads it: the integer 0 would drop the sign.
        let is_integer_shaped =
            text != "-0" && !text.bytes().any(|b| matches!(b, b'.' | b'e' | b'E'));
        if is_integer_shaped {
            if let Ok(v) = text.parse::<i64>() {
                return Ok(v.into());
            }
            if let Ok(v) = text.parse::<u64>() {
                return Ok(v.into());
            }
        }
        Ok(decimal.into_inumber())
    }
}

/// A JSON number split at its decimal point and exponent.
struct NumberText<'t> {
    is_negative: bool,
    integer: &'t [u8],
    fraction: &'t [u8],
    /// Saturated at the i64 range.
    exponent: i64,
}

impl<'t> NumberText<'t> {
    /// `-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?`, the whole text.
    fn scan(text: &'t str) -> Option<Self> {
        let bytes = text.as_bytes();
        let is_negative = bytes.first() == Some(&b'-');
        let mut rest = if is_negative { &bytes[1..] } else { bytes };

        let integer = match rest.first() {
            Some(b'0') => &rest[..1],
            Some(b'1'..=b'9') => &rest[..count_digits(rest)],
            _ => return None,
        };
        rest = &rest[integer.len()..];

        let mut fraction: &[u8] = &[];
        if rest.first() == Some(&b'.') {
            let digits = count_digits(&rest[1..]);
            if digits == 0 {
                return None;
            }
            fraction = &rest[1..=digits];
            rest = &rest[1 + digits..];
        }

        let mut exponent: i64 = 0;
        if let Some(b'e' | b'E') = rest.first() {
            rest = &rest[1..];
            let is_negative_exponent = rest.first() == Some(&b'-');
            if let Some(b'+' | b'-') = rest.first() {
                rest = &rest[1..];
            }
            let digits = count_digits(rest);
            if digits == 0 {
                return None;
            }
            for &digit in &rest[..digits] {
                exponent = exponent
                    .saturating_mul(10)
                    .saturating_add(i64::from(digit - b'0'));
            }
            if is_negative_exponent {
                exponent = -exponent;
            }
            rest = &rest[digits..];
        }

        rest.is_empty().then_some(Self {
            is_negative,
            integer,
            fraction,
            exponent,
        })
    }
}

/// The value of at most 19 ASCII digits, the first the most significant: eight at a time, as a
/// fold of one digit at a time chains a multiplication per digit.
fn digits_value(digits: &[u8]) -> u64 {
    let mut chunks = digits.chunks_exact(8);
    let value = chunks.by_ref().fold(0, |value, chunk| {
        value * POWERS_OF_TEN[8] + eight_digits_value(chunk.try_into().expect("a chunk of 8"))
    });
    chunks
        .remainder()
        .iter()
        .fold(value, |value, &digit| value * 10 + u64::from(digit - b'0'))
}

/// The value of eight ASCII digits, the first the most significant. Each step merges every
/// pair of neighbouring lanes of the u64 at once: into 2 digits, then 4, then 8.
fn eight_digits_value(digits: [u8; 8]) -> u64 {
    // Little-endian: the first digit is in the lowest lane.
    let value = u64::from_le_bytes(digits) - 0x3030_3030_3030_3030;
    let value = (value * 10 + (value >> 8)) & 0x00FF_00FF_00FF_00FF;
    let value = (value * 100 + (value >> 16)) & 0x0000_FFFF_0000_FFFF;
    (value * 10_000 + (value >> 32)) & 0xFFFF_FFFF
}

/// The number of leading `0` digits.
fn leading_zeros(digits: &[u8]) -> usize {
    digits
        .iter()
        .position(|&digit| digit != b'0')
        .unwrap_or(digits.len())
}

/// The number of trailing `0` digits.
fn trailing_zeros(digits: &[u8]) -> usize {
    digits
        .iter()
        .rev()
        .position(|&digit| digit != b'0')
        .unwrap_or(digits.len())
}

/// The number of leading ASCII digits.
fn count_digits(bytes: &[u8]) -> usize {
    bytes
        .iter()
        .take_while(|byte| byte.is_ascii_digit())
        .count()
}

fn saturating_i64(value: usize) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}
