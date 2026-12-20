//! The f64 bridge: classification, conversions and the nearest f64.

use std::fmt::Write as _;

use serde_json::ser::{CompactFormatter, Formatter as _};

use crate::number::{INumber, NumberRepr};

use super::repr::digit_count;
use super::text::TextBuffer;
use super::Decimal;

/// An f64's shortest text has at most this many significant digits.
pub(crate) const MAX_SHORTEST_DIGITS: u32 = 17;

impl Decimal {
    /// The decimal equal to a number: ints and u64 exactly, an f64 through the shortest text
    /// serde_json writes for it (the number a user sees, not its binary expansion), a decimal
    /// unchanged. `None` iff the f64 is not finite.
    #[must_use]
    pub fn of(number: NumberRepr) -> Option<Self> {
        match number {
            NumberRepr::Int(value) => {
                Self::rounded(value < 0, u128::from(value.unsigned_abs()), false, 0)
            }
            NumberRepr::UInt(value) => Self::rounded(false, u128::from(value), false, 0),
            NumberRepr::Float(value) => Self::from_f64(value),
            NumberRepr::Decimal(value) => Some(value),
        }
    }

    /// Classifies the value into the number it is stored as: an f64 when `self` is zero or the
    /// shortest text of an f64 (`0.1`, `15`, `1e23`), a decimal otherwise.
    #[must_use]
    pub fn into_inumber(self) -> INumber {
        let parts = self.parts();
        if parts.coefficient == 0 {
            return INumber::new_f64(if parts.is_negative { -0.0 } else { 0.0 });
        }
        if digit_count(parts.coefficient) <= MAX_SHORTEST_DIGITS {
            let nearest = self.to_f64_lossy();
            if nearest.is_finite() && nearest != 0.0 && Self::from_f64(nearest) == Some(self) {
                return INumber::new_f64(nearest);
            }
        }
        INumber::new_decimal(self)
    }

    /// The nearest f64 (half-even), ±infinity beyond the f64 range.
    #[must_use]
    pub fn to_f64_lossy(self) -> f64 {
        // The nearest f64, parsed (correctly rounded by std) from the exact text `[-]CeQ`.
        let parts = self.parts();
        let mut buf = [0_u8; Decimal::JSON_TEXT_CAPACITY];
        let mut text = TextBuffer::new(&mut buf);
        let sign = if parts.is_negative { "-" } else { "" };
        write!(text, "{sign}{}e{}", parts.coefficient, parts.exponent)
            .expect("48 bytes hold a sign, 34 digits and an exponent");
        text.into_str()
            .parse()
            .expect("a coefficient and an exponent are a float literal")
    }

    /// The value as an f64, if an f64 holds it exactly.
    pub(crate) fn exact_f64(self) -> Option<f64> {
        let parts = self.parts();
        if parts.coefficient == 0 {
            return Some(if parts.is_negative { -0.0 } else { 0.0 });
        }
        // C * 10^q = C * 5^q * 2^q; C / 10^|q| = (C / 5^|q|) * 2^-|q|, exact iff 5^|q| divides C.
        // The factors of two of C go into the exponent first: what is left times (or divided by)
        // 5^|q| is odd, and it overflows only when it is far above 2^53.
        let shift = parts.coefficient.trailing_zeros();
        let odd_coefficient = parts.coefficient >> shift;
        let fives = 5_u128.checked_pow(parts.exponent.unsigned_abs())?;
        let odd = if parts.exponent >= 0 {
            odd_coefficient.checked_mul(fives)?
        } else if odd_coefficient.is_multiple_of(fives) {
            odd_coefficient / fives
        } else {
            return None;
        };
        if odd >= 1 << f64::MANTISSA_DIGITS {
            return None;
        }
        // Both factors are exact: odd < 2^53, and the power of two is between 2^-48 and 2^183.
        let exponent = parts.exponent + i32::try_from(shift).ok()?;
        let magnitude = odd as f64 * 2_f64.powi(exponent);
        Some(if parts.is_negative {
            -magnitude
        } else {
            magnitude
        })
    }

    /// The decimal equal to the text serde_json writes for an f64.
    fn from_f64(value: f64) -> Option<Self> {
        if !value.is_finite() {
            return None;
        }
        f64_shortest_text(value, &mut zmij::Buffer::new())
            .parse()
            .ok()
    }
}

/// The shortest round-trip text of a finite f64, for its value: its digits are the ones serde_json
/// writes whichever formatter it links (ryu or zmij), but not always its layout, so printing
/// takes [`f64_json_text`]. Formatting into zmij's buffer skips copying the text out of it.
pub(crate) fn f64_shortest_text(value: f64, buf: &mut zmij::Buffer) -> &str {
    buf.format_finite(value)
}

/// The text the linked serde_json writes for an f64: its shortest round-trip digits, in the
/// layout `ijson::to_string` and `serde_json::to_string` give it.
pub(crate) fn f64_json_text(
    value: f64,
    buf: &mut [u8; Decimal::JSON_TEXT_CAPACITY],
) -> Option<&str> {
    let mut rest: &mut [u8] = buf;
    CompactFormatter.write_f64(&mut rest, value).ok()?;
    let written = Decimal::JSON_TEXT_CAPACITY - rest.len();
    std::str::from_utf8(&buf[..written]).ok()
}
