//! The decimal type: the BID encoding of a reduced, finite decimal128, and its parts.

/// A finite IEEE 754-2008 decimal128 number, stored reduced (no trailing zeros in the
/// coefficient, except where the exponent would exceed its maximum) in its binary integer
/// decimal (BID) encoding, as little-endian words. Only ijson constructs one.
///
/// `Eq`, `Ord` and `Hash` are numeric: `0` equals `-0`, and a decimal hashes like the `INumber`
/// int, u64 or f64 it equals.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct Decimal([u64; 2]);

// Number cells hold a decimal as two u64 words, and Dec128 array cells are 16 bytes from an
// 8-aligned start.
const _: () = assert!(size_of::<Decimal>() == 16 && align_of::<Decimal>() <= 8);

/// Significant digits of a decimal128.
pub(super) const PRECISION: u32 = 34;

/// The quanta (exponents of the last coefficient digit) of a decimal128.
pub(super) const MIN_QUANTUM: i32 = -6176;
pub(super) const MAX_QUANTUM: i32 = 6111;

/// The BID fields: the sign bit, then a 14-bit biased exponent above a 113-bit coefficient.
const SIGN_SHIFT: u32 = 127;
const EXPONENT_SHIFT: u32 = 113;
const EXPONENT_MASK: u128 = 0x3FFF;
const COEFFICIENT_MASK: u128 = (1 << EXPONENT_SHIFT) - 1;

/// 10^n for every n a u128 holds.
pub(super) const POWERS_OF_TEN_128: [u128; 39] = {
    let mut powers = [1; 39];
    let mut n = 1;
    while n < powers.len() {
        powers[n] = powers[n - 1] * 10;
        n += 1;
    }
    powers
};

/// One past the largest coefficient.
const COEFFICIENT_LIMIT: u128 = POWERS_OF_TEN_128[PRECISION as usize];

/// A decimal's sign, coefficient and exponent, with the trailing zeros of the coefficient
/// moved into the exponent (zero has exponent 0).
#[derive(Clone, Copy)]
pub(super) struct Parts {
    pub(super) is_negative: bool,
    pub(super) coefficient: u128,
    pub(super) exponent: i32,
}

impl Parts {
    pub(super) fn new(is_negative: bool, mut coefficient: u128, mut exponent: i32) -> Self {
        if coefficient == 0 {
            exponent = 0;
        } else {
            while coefficient.is_multiple_of(10) {
                coefficient /= 10;
                exponent += 1;
            }
        }
        Self {
            is_negative,
            coefficient,
            exponent,
        }
    }

    pub(super) fn signum(&self) -> i8 {
        if self.coefficient == 0 {
            0
        } else if self.is_negative {
            -1
        } else {
            1
        }
    }
}

impl Decimal {
    /// Rebuilds a decimal from the words [`Decimal::to_words`] gave.
    pub(crate) fn from_words(words: [u64; 2]) -> Self {
        Self(words)
    }

    /// The little-endian words of the BID encoding.
    pub(crate) fn to_words(self) -> [u64; 2] {
        self.0
    }

    /// The stored (exponent, signed coefficient): the CBOR decimal fraction.
    pub(crate) fn exponent_and_mantissa(self) -> (i32, i128) {
        let (is_negative, coefficient, exponent) = self.fields();
        let magnitude = i128::try_from(coefficient).expect("a coefficient below 10^34");
        (exponent, if is_negative { -magnitude } else { magnitude })
    }

    pub(super) fn parts(self) -> Parts {
        let (is_negative, coefficient, exponent) = self.fields();
        if exponent < MAX_QUANTUM {
            // Stored reduced.
            Parts {
                is_negative,
                coefficient,
                exponent,
            }
        } else {
            Parts::new(is_negative, coefficient, exponent)
        }
    }

    pub(super) fn bits(self) -> u128 {
        u128::from(self.0[0]) | (u128::from(self.0[1]) << 64)
    }

    pub(super) fn is_zero(self) -> bool {
        self.bits() & COEFFICIENT_MASK == 0
    }

    /// The finite decimal128 that `bits` encode, reduced. `None` for bits no finite decimal128
    /// encodes: ±infinity, NaNs, the large-coefficient form (exponent field `11...`, coefficient
    /// 2^113 and up, which BID reads as zero) and coefficients from 10^34.
    pub(super) fn from_bits(bits: u128) -> Option<Self> {
        let biased = (bits >> EXPONENT_SHIFT) & EXPONENT_MASK;
        let coefficient = bits & COEFFICIENT_MASK;
        if biased >> 12 == 0b11 || coefficient >= COEFFICIENT_LIMIT {
            return None;
        }
        // Below 3 << 12, so the quantum is in range and nothing rounds.
        let exponent = i64::try_from(biased).expect("14 bits") + i64::from(MIN_QUANTUM);
        Self::rounded(bits >> SIGN_SHIFT == 1, coefficient, false, exponent)
    }

    /// `[-]coefficient * 10^exponent` when that is reduced as it stands: a coefficient below
    /// 10^34 without trailing zeros, at a quantum in -6176..=6111. It needs no rounding or
    /// reduction.
    pub(super) fn from_reduced_parts(
        is_negative: bool,
        coefficient: u128,
        exponent: i64,
    ) -> Option<Self> {
        let is_reduced =
            coefficient != 0 && !coefficient.is_multiple_of(10) && coefficient < COEFFICIENT_LIMIT;
        let exponent = i32::try_from(exponent).ok()?;
        if !is_reduced || !(MIN_QUANTUM..=MAX_QUANTUM).contains(&exponent) {
            return None;
        }
        Some(Self::pack(is_negative, coefficient, exponent))
    }

    /// The canonical constructor: `[-]coefficient * 10^exponent`, plus a non-zero tail below its
    /// last digit when `is_sticky`, rounded half-even to 34 digits with gradual underflow, then
    /// reduced. `None` when the magnitude is at least 10^6145 after rounding.
    pub(super) fn rounded(
        is_negative: bool,
        coefficient: u128,
        is_sticky: bool,
        exponent: i64,
    ) -> Option<Self> {
        if coefficient == 0 {
            return Some(Self::pack(is_negative, 0, 0));
        }
        // One rounding: of the digits beyond the precision, or below the minimum quantum.
        let excess = i64::from(digit_count(coefficient)) - i64::from(PRECISION);
        let dropped = excess.max(i64::from(MIN_QUANTUM).saturating_sub(exponent));
        let (mut coefficient, mut exponent) = if dropped > 0 {
            (
                round_off(coefficient, dropped, is_sticky),
                exponent.saturating_add(dropped),
            )
        } else {
            (coefficient, exponent)
        };
        if coefficient == COEFFICIENT_LIMIT {
            // Rounding carried into a 35th digit.
            coefficient /= 10;
            exponent = exponent.saturating_add(1);
        }
        if coefficient == 0 {
            return Some(Self::pack(is_negative, 0, 0));
        }
        if exponent > i64::from(MAX_QUANTUM) {
            // Clamped: a short coefficient takes zeros instead of the exponent it cannot have.
            let padding = exponent - i64::from(MAX_QUANTUM);
            let room = i64::from(PRECISION - digit_count(coefficient));
            if padding > room {
                return None;
            }
            coefficient *= POWERS_OF_TEN_128[usize::try_from(padding).expect("at most 33")];
            exponent = i64::from(MAX_QUANTUM);
        }
        let mut exponent = i32::try_from(exponent).expect("a quantum in -6176..=6111");
        // An odd coefficient has no trailing zero, which skips the u128 remainder.
        while exponent < MAX_QUANTUM
            && coefficient.is_multiple_of(2)
            && coefficient.is_multiple_of(10)
        {
            coefficient /= 10;
            exponent += 1;
        }
        Some(Self::pack(is_negative, coefficient, exponent))
    }

    /// The encoding of `[-]coefficient * 10^exponent`, for a coefficient below 10^34 and an
    /// exponent in -6176..=6111.
    fn pack(is_negative: bool, coefficient: u128, exponent: i32) -> Self {
        let biased = u128::try_from(exponent - MIN_QUANTUM).expect("a quantum from -6176");
        let bits =
            (u128::from(is_negative) << SIGN_SHIFT) | (biased << EXPONENT_SHIFT) | coefficient;
        Self([bits as u64, (bits >> 64) as u64])
    }

    /// The sign, coefficient and exponent as stored.
    fn fields(self) -> (bool, u128, i32) {
        let bits = self.bits();
        let biased = i32::try_from((bits >> EXPONENT_SHIFT) & EXPONENT_MASK).expect("14 bits");
        (
            bits >> SIGN_SHIFT == 1,
            bits & COEFFICIENT_MASK,
            biased + MIN_QUANTUM,
        )
    }
}

/// `coefficient / 10^digits`, rounded half-even; `is_sticky` says a non-zero tail lies below
/// `coefficient`'s last digit.
fn round_off(coefficient: u128, digits: i64, is_sticky: bool) -> u128 {
    let scale = usize::try_from(digits)
        .ok()
        .and_then(|digits| POWERS_OF_TEN_128.get(digits));
    // From 10^39 the half is above every u128, so everything rounds away.
    let Some(&scale) = scale else {
        return 0;
    };
    let (quotient, remainder) = (coefficient / scale, coefficient % scale);
    let half = scale / 2;
    let is_up = remainder > half || (remainder == half && (is_sticky || quotient % 2 == 1));
    quotient + u128::from(is_up)
}

/// The number of decimal digits of `value` (0 for 0).
pub(super) fn digit_count(value: u128) -> u32 {
    // floor(bits * log10(2)), then one comparison fixes it up.
    let estimate = ((128 - value.leading_zeros()) * 1233) >> 12;
    estimate + u32::from(value >= POWERS_OF_TEN_128[estimate as usize])
}
