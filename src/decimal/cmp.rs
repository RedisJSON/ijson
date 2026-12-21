//! Comparison and hashing, numeric across ints, u64, f64 and decimals.

use std::cmp::Ordering;
use std::fmt::Write as _;
use std::hash::{Hash, Hasher};

use super::repr::{digit_count, Parts, POWERS_OF_TEN_128};
use super::text::TextBuffer;
use super::Decimal;

/// Size of the buffer for the exact text of an f64 (`{:.766e}`): an f64 has at most 767
/// significant digits, plus a point and an exponent of at most 5 bytes.
const F64_EXACT_TEXT_CAPACITY: usize = 800;

impl Decimal {
    /// Compares `self` with an i64, exactly.
    pub(crate) fn cmp_i64(self, other: i64) -> Ordering {
        cmp_parts(
            self.parts(),
            Parts::new(other < 0, u128::from(other.unsigned_abs()), 0),
        )
    }

    /// Compares `self` with a u64, exactly.
    pub(crate) fn cmp_u64(self, other: u64) -> Ordering {
        cmp_parts(self.parts(), Parts::new(false, u128::from(other), 0))
    }

    /// Compares `self` with a finite f64, exactly.
    pub(crate) fn cmp_f64(self, other: f64) -> Ordering {
        // Rounding is monotonic, so a different nearest f64 decides; a tie needs exact values.
        let nearest = self.to_f64_lossy();
        if nearest < other {
            Ordering::Less
        } else if nearest > other {
            Ordering::Greater
        } else {
            self.cmp_f64_exact(other)
        }
    }

    /// The value as an i64, if it is an integer in the i64 range.
    pub fn exact_i64(self) -> Option<i64> {
        self.exact_integer().and_then(|v| i64::try_from(v).ok())
    }

    /// The value as a u64, if it is an integer in the u64 range.
    pub(crate) fn exact_u64(self) -> Option<u64> {
        self.exact_integer().and_then(|v| u64::try_from(v).ok())
    }

    fn cmp_f64_exact(self, other: f64) -> Ordering {
        let parts = self.parts();
        let other_signum: i8 = if other == 0.0 {
            0
        } else if other < 0.0 {
            -1
        } else {
            1
        };
        let signum = parts.signum();
        if signum != other_signum || signum == 0 {
            return signum.cmp(&other_signum);
        }
        // Both magnitudes as d.ddd * 10^adjusted with no trailing zeros: the adjusted exponents
        // decide, then the digits compare lexicographically.
        let mut lhs_buf = [0_u8; Decimal::JSON_TEXT_CAPACITY];
        let mut lhs = TextBuffer::new(&mut lhs_buf);
        write!(lhs, "{}", parts.coefficient).expect("48 bytes hold 34 digits");
        let lhs_digits = lhs.into_str();
        let lhs_adjusted = parts.exponent + lhs_digits.len() as i32 - 1;
        // std writes the exact binary value when asked for enough digits.
        let mut rhs_buf = [0_u8; F64_EXACT_TEXT_CAPACITY];
        let mut rhs = TextBuffer::new(&mut rhs_buf);
        write!(rhs, "{:.766e}", other.abs()).expect("800 bytes hold 767 digits and an exponent");
        let (rhs_mantissa, rhs_exponent) = rhs
            .into_str()
            .split_once('e')
            .expect("LowerExp writes an exponent");
        let rhs_adjusted: i32 = rhs_exponent
            .parse()
            .expect("LowerExp writes an i32 exponent");
        let rhs_digits = rhs_mantissa
            .trim_end_matches('0')
            .bytes()
            .filter(|&byte| byte != b'.');
        let magnitude = lhs_adjusted
            .cmp(&rhs_adjusted)
            .then_with(|| lhs_digits.bytes().cmp(rhs_digits));
        if signum < 0 {
            magnitude.reverse()
        } else {
            magnitude
        }
    }

    fn exact_integer(self) -> Option<i128> {
        let parts = self.parts();
        // The coefficient has no trailing zeros, so a negative exponent leaves a fraction.
        let exponent = u32::try_from(parts.exponent).ok()?;
        let magnitude = parts
            .coefficient
            .checked_mul(10_u128.checked_pow(exponent)?)?;
        let magnitude = i128::try_from(magnitude).ok()?;
        Some(if parts.is_negative {
            -magnitude
        } else {
            magnitude
        })
    }
}

impl PartialEq for Decimal {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Decimal {}

impl Ord for Decimal {
    fn cmp(&self, other: &Self) -> Ordering {
        cmp_parts(self.parts(), other.parts())
    }
}

impl PartialOrd for Decimal {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Hash for Decimal {
    /// Hashes like the `INumber` int, u64 or f64 the value equals, so that numbers that compare
    /// equal hash equal.
    fn hash<H: Hasher>(&self, state: &mut H) {
        if let Some(value) = self.exact_i64() {
            value.hash(state);
        } else if let Some(value) = self.exact_u64() {
            value.hash(state);
        } else if let Some(value) = self.exact_f64() {
            value.to_bits().hash(state);
        } else {
            let parts = self.parts();
            (parts.is_negative, parts.coefficient, parts.exponent).hash(state);
        }
    }
}

/// Compares two values by their parts (`0` equals `-0`).
fn cmp_parts(lhs: Parts, rhs: Parts) -> Ordering {
    let (signum, other_signum) = (lhs.signum(), rhs.signum());
    if signum != other_signum || signum == 0 {
        return signum.cmp(&other_signum);
    }
    let lhs_digits = digit_count(lhs.coefficient);
    let rhs_digits = digit_count(rhs.coefficient);
    let lhs_adjusted = lhs.exponent + lhs_digits as i32;
    let rhs_adjusted = rhs.exponent + rhs_digits as i32;
    // With equal adjusted exponents the shorter coefficient, scaled to the length of the other,
    // compares digit by digit; it stays below 10^34.
    let magnitude = lhs_adjusted.cmp(&rhs_adjusted).then_with(|| {
        if lhs_digits < rhs_digits {
            let scale = POWERS_OF_TEN_128[(rhs_digits - lhs_digits) as usize];
            (lhs.coefficient * scale).cmp(&rhs.coefficient)
        } else {
            let scale = POWERS_OF_TEN_128[(lhs_digits - rhs_digits) as usize];
            lhs.coefficient.cmp(&(rhs.coefficient * scale))
        }
    });
    if signum < 0 {
        magnitude.reverse()
    } else {
        magnitude
    }
}
