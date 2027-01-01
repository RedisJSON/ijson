//! JSON text to [`IValue`]. serde_json parses, and a side scanner finds the text of each number
//! serde hands over as an f64, so that a literal a double would change becomes a decimal.

use std::cell::Cell;
use std::ops::Range;

use serde_json::error::Category;
use serde_json::{Deserializer, Error};

use crate::de::{FPHAConfig, IValueDeserSeed};
use crate::decimal::{f64_shortest_text, COEFFICIENT_DIGITS, MAX_SHORTEST_DIGITS};
use crate::{Decimal, INumber, IValue, ParseDecimalError};

/// The nesting limit of [`parse_str`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecursionLimit {
    /// serde_json's limit of 128 nested arrays and objects.
    Default,
    /// No limit: deep enough input overflows the stack.
    Disabled,
}

/// Parses JSON text as [`IValueDeserSeed::deserialize_compact_objects`] does, reading each
/// number's text: an int stays an int; any other number is an f64 when the f64's shortest text
/// has the literal's value, else a [`Decimal`](crate::Decimal), rounded half-even to 34 digits.
/// A literal beyond the f64 range, such as `1e400`, is a decimal too; one beyond decimal128 is an
/// error, as serde_json reports it.
///
/// The elements of an FPHA float array are rounded to the element type without their text being
/// read, as before. [`FloatType::Dec128`](crate::FloatType::Dec128) stores each literal exactly.
pub fn parse_str(
    text: &str,
    fpha_config: Option<FPHAConfig>,
    limit: RecursionLimit,
) -> Result<IValue, Error> {
    let error = match parse_once(
        text,
        NumberScanner::new(text, Pass::First),
        fpha_config,
        limit,
    ) {
        Ok(value) => return Ok(value),
        Err(error) => error,
    };
    if !is_number_out_of_range(&error) {
        return Err(error);
    }
    // serde_json rejects a literal beyond the f64 range before a visitor sees it. Parse again with
    // each such literal replaced by `0.0`: the scanner reads the literal back from `text`.
    let Some(in_range) = replace_out_of_range(text) else {
        return Err(error);
    };
    // A failure here is one the first pass would report later, or a literal beyond decimal128:
    // serde_json's error for the original text names it.
    parse_once(
        &in_range,
        NumberScanner::new(text, Pass::Retry),
        fpha_config,
        limit,
    )
    .map_err(|_| error)
}

fn parse_once(
    serde_text: &str,
    numbers: NumberScanner<'_>,
    fpha_config: Option<FPHAConfig>,
    limit: RecursionLimit,
) -> Result<IValue, Error> {
    let mut deserializer = Deserializer::from_str(serde_text);
    if limit == RecursionLimit::Disabled {
        deserializer.disable_recursion_limit();
    }
    let value =
        IValueDeserSeed::new(fpha_config).deserialize_with_numbers(&mut deserializer, &numbers)?;
    deserializer.end()?;
    Ok(value)
}

fn is_number_out_of_range(error: &Error) -> bool {
    error.classify() == Category::Syntax && error.to_string().starts_with("number out of range")
}

/// `text` with every number literal beyond the f64 range replaced by `0.0`, or `None` if there is
/// none.
fn replace_out_of_range(text: &str) -> Option<String> {
    let scanner = NumberScanner::new(text, Pass::Retry);
    // Only reached after serde_json's out-of-range error.
    let mut copy = String::with_capacity(text.len());
    let mut copied = 0;
    while let Some(span) = scanner.next_literal() {
        if text[span.clone()]
            .parse::<f64>()
            .is_ok_and(f64::is_infinite)
        {
            copy.push_str(&text[copied..span.start]);
            copy.push_str("0.0");
            copied = span.end;
        }
    }
    if copied == 0 {
        return None;
    }
    copy.push_str(&text[copied..]);
    Some(copy)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Pass {
    /// serde_json parses the scanned text itself.
    First,
    /// serde_json parses a copy with out-of-range literals replaced: its strings are not in the
    /// scanned text, and every f64 needs its literal.
    Retry,
}

/// Finds number literals in JSON text, in the order serde_json reads them. Strings are skipped,
/// so a literal is a run of `-+.0-9eE` outside one. The visitors share it, so its state is in
/// cells.
pub(crate) struct NumberScanner<'t> {
    text: &'t str,
    position: Cell<usize>,
    /// Numbers serde read since the last one whose literal was read.
    unread: Cell<usize>,
    pass: Pass,
}

/// The bytes of a number literal: digits, signs, the decimal point and the exponent mark.
const IS_LITERAL_BYTE: [bool; 256] = {
    let mut table = [false; 256];
    let mut digit = b'0';
    while digit <= b'9' {
        table[digit as usize] = true;
        digit += 1;
    }
    table[b'-' as usize] = true;
    table[b'+' as usize] = true;
    table[b'.' as usize] = true;
    table[b'e' as usize] = true;
    table[b'E' as usize] = true;
    table
};

impl<'t> NumberScanner<'t> {
    fn new(text: &'t str, pass: Pass) -> Self {
        Self {
            text,
            position: Cell::new(0),
            unread: Cell::new(0),
            pass,
        }
    }

    /// Counts a number serde read whose literal is not needed.
    #[inline]
    pub(crate) fn skip(&self) {
        self.unread.set(self.unread.get() + 1);
    }

    /// Whether serde's f64 can be stored without its literal, as for an element of an FPHA float
    /// array, which rounds it anyway. Not a zero after a retry: `0.0` may stand for an
    /// out-of-range literal. Any other f64 is serde's, correctly rounded from the literal.
    #[inline]
    pub(crate) fn can_skip_lossy(&self, parsed: f64) -> bool {
        self.pass == Pass::First || parsed != 0.0
    }

    /// serde read `string` without escapes, a slice of the text: every number before it was read,
    /// so the scan resumes after its closing quote instead of reading through it.
    #[inline]
    pub(crate) fn skip_past(&self, string: &str) {
        if self.pass == Pass::Retry {
            return;
        }
        let offset = (string.as_ptr() as usize).wrapping_sub(self.text.as_ptr() as usize);
        let end = offset.wrapping_add(string.len());
        if end < self.text.len() && offset >= self.position.get() {
            self.position.set(end + 1);
            self.unread.set(0);
        }
    }

    /// The number serde read as `parsed`: that f64 when the literal is its shortest text, else the
    /// literal's classification.
    pub(crate) fn classify(&self, parsed: f64) -> Result<IValue, ParseDecimalError> {
        for _ in 0..self.unread.replace(0) {
            self.next_literal();
        }
        // serde read a number here, so the text has one.
        let span = self.next_literal().ok_or(ParseDecimalError::Syntax)?;
        let text = &self.text[span];
        let classified = match exactness(text, parsed) {
            Exactness::Double => return Ok(parsed.into()),
            Exactness::Decimal => Decimal::from_literal(text).map(INumber::new_decimal),
            Exactness::Unknown => Decimal::from_literal(text).map(Decimal::into_inumber),
        };
        match classified {
            // Not a number: the literal runs into more literal bytes (`0.1-2`), an error serde
            // reports itself once it has its f64 back.
            Err(ParseDecimalError::Syntax) => Ok(parsed.into()),
            result => result.map(Into::into),
        }
    }

    fn next_literal(&self) -> Option<Range<usize>> {
        let bytes = self.text.as_bytes();
        let mut start = self.position.get();
        loop {
            match *bytes.get(start)? {
                b'"' => start = string_end(bytes, start + 1)?,
                b'-' | b'0'..=b'9' => break,
                _ => start += 1,
            }
        }
        let length = bytes[start..]
            .iter()
            .position(|&byte| !IS_LITERAL_BYTE[usize::from(byte)])
            .unwrap_or(bytes.len() - start);
        self.position.set(start + length);
        Some(start..start + length)
    }
}

/// The index after the closing quote of the string whose content starts at `from`.
fn string_end(bytes: &[u8], mut from: usize) -> Option<usize> {
    loop {
        from += memchr::memchr2(b'"', b'\\', bytes.get(from..)?)?;
        if bytes[from] == b'"' {
            return Some(from + 1);
        }
        // An escape: the next byte is never the closing quote.
        from += 2;
    }
}

enum Exactness {
    /// serde's f64 has the literal's value.
    Double,
    /// No f64 has the literal's value, which has at most 17 digits.
    Decimal,
    /// Only the full classification can tell.
    Unknown,
}

/// Whether `parsed`, serde_json's correctly rounded f64 of the literal `text`, has the literal's
/// value. A literal of at most 15 significant digits round-trips through a normal f64
/// (`DBL_DIG`), and zero is zero. One of 16 or 17 is an f64 iff it is the shortest text of its
/// nearest f64, `parsed`: if their digits differ, no f64 has its value.
fn exactness(text: &str, parsed: f64) -> Exactness {
    const ROUND_TRIP_DIGITS: u32 = f64::DIGITS;
    // A literal of at most 15 bytes has at most 15 digits.
    if text.len() <= ROUND_TRIP_DIGITS as usize && parsed.is_normal() {
        return Exactness::Double;
    }
    let digits = significant_digits(text);
    if digits == 0 || (digits <= ROUND_TRIP_DIGITS && parsed.is_normal()) {
        return Exactness::Double;
    }
    if digits as usize > COEFFICIENT_DIGITS || !parsed.is_finite() || parsed == 0.0 {
        return Exactness::Unknown;
    }
    // More digits than an f64's shortest text has, all of which a decimal keeps.
    if digits > MAX_SHORTEST_DIGITS {
        return Exactness::Decimal;
    }
    let mut buf = zmij::Buffer::new();
    let shortest = f64_shortest_text(parsed, &mut buf);
    // Most shortest literals are spelled as serde_json spells them.
    if shortest == text {
        return Exactness::Double;
    }
    let Some(literal) = SignificantDigits::of(text) else {
        return Exactness::Unknown;
    };
    if SignificantDigits::of(shortest) == Some(literal) {
        Exactness::Double
    } else {
        Exactness::Decimal
    }
}

/// The digits of a literal's coefficient from its first to its last non-zero one.
fn significant_digits(text: &str) -> u32 {
    let bytes = text.as_bytes();
    let mantissa = bytes
        .iter()
        .position(|&byte| matches!(byte, b'e' | b'E'))
        .map_or(bytes, |end| &bytes[..end]);
    let is_non_zero = |byte: &u8| matches!(byte, b'1'..=b'9');
    let (Some(first), Some(last)) = (
        mantissa.iter().position(is_non_zero),
        mantissa.iter().rposition(is_non_zero),
    ) else {
        return 0;
    };
    let span = &mantissa[first..=last];
    let digits = span.len() - usize::from(span.contains(&b'.'));
    u32::try_from(digits).unwrap_or(u32::MAX)
}

/// A non-zero number literal's value as its digits from the first to the last non-zero one and
/// the power of ten of the first: `-0.0120e3` is `12` from 10^1. Comparing digits, not a
/// coefficient built from them, skips a multiplication per digit that each waits on the last.
#[derive(Debug)]
struct SignificantDigits<'t> {
    /// The mantissa from its first to its last non-zero digit; it may hold the decimal point.
    span: &'t [u8],
    /// The power of ten of the first digit of `span`, saturated at the i64 range.
    exponent: i64,
}

impl<'t> SignificantDigits<'t> {
    /// `None` if the literal is zero.
    fn of(text: &'t str) -> Option<Self> {
        let bytes = text.as_bytes();
        let mantissa_end = bytes
            .iter()
            .position(|&byte| matches!(byte, b'e' | b'E'))
            .unwrap_or(bytes.len());
        let (mantissa, exponent_text) = bytes.split_at(mantissa_end);
        let first = mantissa
            .iter()
            .position(|byte| matches!(byte, b'1'..=b'9'))?;
        let last = mantissa
            .iter()
            .rposition(|byte| matches!(byte, b'1'..=b'9'))?;
        let point = mantissa
            .iter()
            .position(|&byte| byte == b'.')
            .unwrap_or(mantissa.len());
        // The digits between the first one and the point, or the zeros between them.
        let offset = if first < point {
            i64::try_from(point - first - 1)
        } else {
            i64::try_from(first - point).map(i64::wrapping_neg)
        }
        .unwrap_or(i64::MAX);
        Some(Self {
            span: &mantissa[first..=last],
            exponent: literal_exponent(exponent_text).saturating_add(offset),
        })
    }
}

impl PartialEq for SignificantDigits<'_> {
    fn eq(&self, other: &Self) -> bool {
        let is_digit = |byte: &&u8| **byte != b'.';
        self.exponent == other.exponent
            && self
                .span
                .iter()
                .filter(is_digit)
                .eq(other.span.iter().filter(is_digit))
    }
}

/// The value of an exponent part (`e-7`, `E+21`, or nothing for 0), saturated at the i64 range.
fn literal_exponent(text: &[u8]) -> i64 {
    let digits = text.get(1..).unwrap_or_default();
    let (is_negative, digits) = match digits.split_first() {
        Some((b'-', rest)) => (true, rest),
        Some((b'+', rest)) => (false, rest),
        _ => (false, digits),
    };
    let magnitude =
        digits
            .iter()
            .filter(|byte| byte.is_ascii_digit())
            .fold(0_i64, |value, &digit| {
                value
                    .saturating_mul(10)
                    .saturating_add(i64::from(digit - b'0'))
            });
    if is_negative {
        -magnitude
    } else {
        magnitude
    }
}

#[cfg(test)]
mod tests;
