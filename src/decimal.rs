//! Decimal floating point numbers: finite IEEE 754-2008 decimal128 values (34 digits, round
//! half-even, gradual underflow), for the JSON numbers that no int or f64 holds exactly. The
//! `dec` crate stores, parses, prints, compares and computes them; this module connects it to JSON
//! text, ints and f64s.

mod arith;

use std::cmp::Ordering;
use std::error::Error;
use std::fmt::{self, Debug, Display, Formatter};
use std::hash::{Hash, Hasher};
use std::io::Write as _;
use std::str::FromStr;

use dec::{Context, Decimal128, Rounding};
use serde::de::IgnoredAny;
use serde_json::ser::{CompactFormatter, Formatter as _};

pub use arith::{DecimalOp, IntegralMode, NumberOpError};

/// An f64's shortest text has at most this many significant digits.
pub(crate) const MAX_SHORTEST_DIGITS: u32 = 17;

/// dec writes a value with a fraction plain if its first digit is at 10^-6 or above.
const MIN_PLAIN_EXPONENT: i32 = -6;

/// decNumber's arbitrary-precision type, at 36 digits.
type WideDecimal = dec::Decimal<12>;

/// From this length a literal takes [`parse_long`]. decQuad caps an exponent of five digits or
/// more, which changes the value only if thousands of digits make up for the exponent.
const LONG_LITERAL: usize = 3000;

/// A finite IEEE 754-2008 decimal128 number. It keeps the trailing zeros it was written with
/// (`1.10` and `1.1` print differently). Only ijson constructs one.
///
/// `Eq`, `Ord` and `Hash` are numeric: `1.10` equals `1.1`, `0` equals `-0`, and a decimal hashes
/// like the `INumber` int, u64 or f64 it equals.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct Decimal(Decimal128);

/// The error of parsing a [`Decimal`] from text.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParseDecimalError {
    /// The text is not a JSON number.
    Syntax,
    /// The magnitude is at least 10^6145 after rounding to 34 digits.
    OutOfRange,
}

impl Display for ParseDecimalError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Syntax => f.write_str("invalid JSON number"),
            Self::OutOfRange => f.write_str("number out of range"),
        }
    }
}

impl Error for ParseDecimalError {}

impl Decimal {
    /// Size of the buffer [`Decimal::to_json_text`] writes into. The longest text is 42 bytes.
    pub const JSON_TEXT_CAPACITY: usize = 48;

    /// Parses a literal serde_json has accepted, rounded half-even to 34 digits with gradual
    /// underflow. Its grammar is dec's, which is wider than JSON's.
    pub(crate) fn from_literal(text: &str) -> Result<Self, ParseDecimalError> {
        let value = if text.len() < LONG_LITERAL {
            Context::<Decimal128>::default().parse(text)
        } else {
            parse_long(text)
        }
        .map_err(|_| ParseDecimalError::Syntax)?;
        if value.is_finite() {
            Ok(Self(value))
        } else {
            Err(ParseDecimalError::OutOfRange)
        }
    }

    /// The IEEE 754-2008 densely packed decimal (DPD) encoding, as little-endian bytes.
    #[must_use]
    pub fn to_le_bytes(self) -> [u8; 16] {
        self.0.to_le_bytes()
    }

    /// The f64 whose shortest text has this value.
    fn shortest_f64(self) -> Option<f64> {
        if self.0.is_zero() {
            return Some(if self.0.is_signed() { -0.0 } else { 0.0 });
        }
        // Trailing zeros do not count: 1000000000000000100 is the f64 1.0000000000000001e18.
        let reduced = Context::<Decimal128>::default().reduce(self.0);
        if reduced.digits() > MAX_SHORTEST_DIGITS {
            return None;
        }
        let nearest = self.to_f64_lossy();
        let is_shortest = nearest != 0.0
            && nearest.is_finite()
            && Self::from_literal(f64_shortest_text(nearest, &mut zmij::Buffer::new())) == Ok(self);
        is_shortest.then_some(nearest)
    }

    /// The nearest f64 (half-even), ±infinity beyond the f64 range.
    #[must_use]
    pub fn to_f64_lossy(self) -> f64 {
        let mut buf = [0; Self::JSON_TEXT_CAPACITY];
        let length = self.write_text(&mut buf);
        ascii(&buf[..length])
            .parse()
            .expect("the text of a finite decimal is a float literal")
    }

    /// Writes the JSON text of the value into `buf` and returns it: the text of the f64 it is
    /// the shortest text of, otherwise its own digits, trailing zeros included. A whole number
    /// ends in `.0`, or a parse would read it as an int.
    pub fn to_json_text<'b>(&self, buf: &'b mut [u8; Decimal::JSON_TEXT_CAPACITY]) -> &'b str {
        let length = self.write_text(buf);
        // The common case: digits around a point, too many of them for an f64's shortest text.
        let (digits, exponent) = (self.0.digits(), self.0.exponent());
        let is_plain = exponent < 0 && exponent + digits as i32 > MIN_PLAIN_EXPONENT;
        if is_plain && digits > MAX_SHORTEST_DIGITS && buf[length - 1] != b'0' {
            return ascii(&buf[..length]);
        }
        if let Some(value) = self.shortest_f64() {
            return f64_json_text(value, buf);
        }
        let text = &mut buf[..length];
        text.make_ascii_lowercase();
        if let Some(plus) = text.iter().position(|&byte| byte == b'+') {
            if !writes_positive_exponent_sign() {
                buf.copy_within(plus + 1..length, plus);
                return ascii(&buf[..length - 1]);
            }
        } else if !text.iter().any(|byte| matches!(byte, b'.' | b'e')) {
            buf[length..length + 2].copy_from_slice(b".0");
            return ascii(&buf[..length + 2]);
        }
        ascii(&buf[..length])
    }

    /// Writes dec's text and returns its length: plain notation for an exponent up to 0 and a
    /// value from 1e-6, otherwise scientific.
    fn write_text(&self, buf: &mut [u8; Decimal::JSON_TEXT_CAPACITY]) -> usize {
        let mut rest: &mut [u8] = buf;
        write!(rest, "{}", self.0).expect("48 bytes hold the longest decimal text (42 bytes)");
        Self::JSON_TEXT_CAPACITY - rest.len()
    }

    /// The value as an i64, if it is an integer in the i64 range.
    #[must_use]
    pub fn exact_i64(self) -> Option<i64> {
        Context::<WideDecimal>::default()
            .try_into_i64(self.0.into())
            .ok()
    }

    /// The value as a u64, if it is an integer in the u64 range.
    pub(crate) fn exact_u64(self) -> Option<u64> {
        Context::<WideDecimal>::default()
            .try_into_u64(self.0.into())
            .ok()
    }
}

/// A parse whose exponent may have any length. Rounding to 36 digits with `ZeroFiveUp` keeps what
/// the rounding to 34 needs, so the value rounds as if once.
fn parse_long(text: &str) -> Result<Decimal128, dec::ParseDecimalError> {
    let mut context = Context::<WideDecimal>::default();
    context.set_rounding(Rounding::ZeroFiveUp);
    let value = context.parse(text)?;
    Ok(Context::<Decimal128>::default().from_decimal(&value))
}

fn ascii(text: &[u8]) -> &str {
    std::str::from_utf8(text).expect("a number's text is ASCII")
}

impl FromStr for Decimal {
    type Err = ParseDecimalError;

    /// Parses a JSON number (RFC 8259 grammar, no surrounding whitespace), rounded half-even to
    /// 34 digits with gradual underflow.
    fn from_str(text: &str) -> Result<Self, ParseDecimalError> {
        let is_number = text.starts_with(|c: char| c == '-' || c.is_ascii_digit())
            && text.ends_with(|c: char| c.is_ascii_digit())
            && serde_json::from_str::<IgnoredAny>(text).is_ok();
        if is_number {
            Self::from_literal(text)
        } else {
            Err(ParseDecimalError::Syntax)
        }
    }
}

impl Display for Decimal {
    /// The JSON text, see [`Decimal::to_json_text`].
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(self.to_json_text(&mut [0; Self::JSON_TEXT_CAPACITY]))
    }
}

impl Debug for Decimal {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        Display::fmt(self, f)
    }
}

impl PartialEq for Decimal {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl Eq for Decimal {}

impl Ord for Decimal {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.partial_cmp(&other.0).expect("both are finite")
    }
}

impl PartialOrd for Decimal {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Hash for Decimal {
    /// Hashes like the `INumber` int, u64 or f64 the value equals, so that numbers that compare
    /// equal hash equal. Decimals that share a nearest f64 share a hash.
    fn hash<H: Hasher>(&self, state: &mut H) {
        if let Some(value) = self.exact_i64() {
            value.hash(state);
        } else if let Some(value) = self.exact_u64() {
            value.hash(state);
        } else {
            self.to_f64_lossy().to_bits().hash(state);
        }
    }
}

/// The shortest round-trip text of a finite f64, for its value: its digits are the ones serde_json
/// writes whichever formatter it links (ryu or zmij), but not always its layout, so printing
/// takes [`f64_json_text`]. Formatting into zmij's buffer skips copying the text out of it.
pub(crate) fn f64_shortest_text(value: f64, buf: &mut zmij::Buffer) -> &str {
    buf.format_finite(value)
}

/// The text the linked serde_json writes for a finite f64.
fn f64_json_text(value: f64, buf: &mut [u8; Decimal::JSON_TEXT_CAPACITY]) -> &str {
    let mut rest: &mut [u8] = buf;
    CompactFormatter
        .write_f64(&mut rest, value)
        .expect("48 bytes hold an f64's shortest text");
    let written = Decimal::JSON_TEXT_CAPACITY - rest.len();
    ascii(&buf[..written])
}

/// Whether the linked serde_json writes `+` in the positive exponent of an f64 (1.0.146 writes
/// `1e16`, 1.0.149 writes `1e+16`), so that a decimal prints like the f64 the same binary prints.
fn writes_positive_exponent_sign() -> bool {
    f64_json_text(1e16, &mut [0; Decimal::JSON_TEXT_CAPACITY]).contains('+')
}

#[cfg(test)]
mod tests;
