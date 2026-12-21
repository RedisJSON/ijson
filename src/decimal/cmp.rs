//! Comparison and hashing, numeric across ints, u64, f64 and decimals.

use std::cmp::Ordering;
use std::hash::{Hash, Hasher};

use super::repr::{digit_count, Parts, POWERS_OF_TEN_128};
use super::Decimal;

impl Decimal {
    /// The value as an i64, if it is an integer in the i64 range.
    pub fn exact_i64(self) -> Option<i64> {
        self.exact_integer().and_then(|v| i64::try_from(v).ok())
    }

    /// The value as a u64, if it is an integer in the u64 range.
    pub(crate) fn exact_u64(self) -> Option<u64> {
        self.exact_integer().and_then(|v| u64::try_from(v).ok())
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
