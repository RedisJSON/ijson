//! The f64 bridge: classification, conversions and the nearest f64.

use std::fmt::Write as _;

use serde_json::ser::{CompactFormatter, Formatter as _};

use super::text::TextBuffer;
use super::Decimal;

/// An f64's shortest text has at most this many significant digits.
pub(crate) const MAX_SHORTEST_DIGITS: u32 = 17;

impl Decimal {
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
