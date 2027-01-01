//! Arithmetic on decimals: exact when the result has at most 34 digits, otherwise rounded
//! half-even to 34 digits, as a parse rounds.

use std::error::Error;
use std::fmt::{self, Display, Formatter};
use std::ops::Neg;

use dec::{Context, Decimal128, Rounding, Status};

use super::{Decimal, WideDecimal};

/// 51 digits for a power before its rounding to 34.
type Power = dec::Decimal<17>;

/// The largest exponent decNumber accepts for a fractional power. Beyond it every power is out of
/// the decimal128 range.
const MAX_POWER_EXPONENT: isize = 999_999;

/// Holds the integer quotient of any two decimals: 6145 + 6176 digits.
type LongestQuotient = dec::Decimal<4108>;

/// The sign bit of the last little-endian byte.
const SIGN_BIT: u8 = 0x80;

/// A binary operation on decimals, see [`Decimal::checked`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DecimalOp {
    /// `lhs + rhs`
    Add,
    /// `lhs - rhs`
    Sub,
    /// `lhs * rhs`
    Mul,
    /// `lhs / rhs`
    Div,
    /// The remainder of the integer division `lhs / rhs`, truncated toward zero. It has the
    /// sign of `lhs`.
    Rem,
    /// `lhs` raised to the power `rhs`. Its last digit may be off by one when the exact power
    /// lies halfway between two decimals.
    Pow,
}

/// The rounding direction of [`Decimal::to_integral`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IntegralMode {
    /// Toward positive infinity.
    Ceiling,
    /// Toward negative infinity.
    Floor,
    /// Toward zero (truncation).
    TowardZero,
}

/// Why an operation on decimals has no decimal result.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NumberOpError {
    /// The magnitude of the result is at least 10^6145 after rounding.
    Overflow,
    /// The result is not a finite number: division by zero, `0 ** -1`, the square root of a
    /// negative number, and so on.
    Undefined,
}

impl Display for NumberOpError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Overflow => f.write_str("result is beyond the decimal128 range"),
            Self::Undefined => f.write_str("result is not a finite number"),
        }
    }
}

impl Error for NumberOpError {}

impl Decimal {
    /// `self op rhs`. A result below the smallest subnormal rounds to zero or to it.
    ///
    /// # Errors
    ///
    /// [`NumberOpError::Overflow`] when the result is beyond the decimal128 range, and
    /// [`NumberOpError::Undefined`] when it is not a finite number.
    pub fn checked(self, op: DecimalOp, rhs: Self) -> Result<Self, NumberOpError> {
        let mut context = Context::<Decimal128>::default();
        let result = match op {
            DecimalOp::Add => context.add(self.0, rhs.0),
            DecimalOp::Sub => context.sub(self.0, rhs.0),
            DecimalOp::Mul => context.mul(self.0, rhs.0),
            DecimalOp::Div => context.div(self.0, rhs.0),
            DecimalOp::Rem => context.rem(self.0, rhs.0),
            DecimalOp::Pow => return self.pow(rhs),
        };
        if context.status().division_impossible() {
            // The integer quotient has more than 34 digits; the remainder itself is exact.
            let mut remainder = LongestQuotient::from(self.0);
            Context::<LongestQuotient>::default()
                .rem(&mut remainder, &LongestQuotient::from(rhs.0));
            return round(&remainder);
        }
        finish(result, context.status())
    }

    /// `|self|` (exact).
    #[must_use]
    pub fn abs(self) -> Self {
        self.map_sign(|byte| byte & !SIGN_BIT)
    }

    /// The integral value next to `self` in the direction `mode` (`self` if it is integral).
    #[must_use]
    pub fn to_integral(self, mode: IntegralMode) -> Self {
        let mut context = Context::<Decimal128>::default();
        context.set_rounding(match mode {
            IntegralMode::Ceiling => Rounding::Ceiling,
            IntegralMode::Floor => Rounding::Floor,
            IntegralMode::TowardZero => Rounding::Down,
        });
        Self(context.round(self.0))
    }

    /// The square root, correctly rounded to 34 digits.
    ///
    /// # Errors
    ///
    /// [`NumberOpError::Undefined`] when `self` is below zero.
    pub fn sqrt(self) -> Result<Self, NumberOpError> {
        let mut context = Context::<WideDecimal>::default();
        context
            .set_precision(decnumber_sys::DECQUAD_Pmax)
            .expect("12 units hold 34 digits");
        let mut value = WideDecimal::from(self.0);
        context.sqrt(&mut value);
        round(&value)
    }

    fn pow(self, rhs: Self) -> Result<Self, NumberOpError> {
        if self.0.is_zero() && rhs.0.is_zero() {
            return Ok(Self(Decimal128::ONE));
        }
        let mut context = Context::<Power>::default();
        context
            .set_max_exponent(MAX_POWER_EXPONENT)
            .and_then(|()| context.set_min_exponent(-MAX_POWER_EXPONENT))
            .expect("the exponents are in decNumber's range");
        let mut value = Power::from(self.0);
        context.pow(&mut value, &Power::from(rhs.0));
        // The flag decides, not the value: inverting the base of a negative power can overflow
        // and leave a finite 1.
        if context.status().overflow() {
            return Err(NumberOpError::Overflow);
        }
        round(&value)
    }

    fn map_sign(self, map: fn(u8) -> u8) -> Self {
        let mut bytes = self.0.to_le_bytes();
        bytes[15] = map(bytes[15]);
        Self(Decimal128::from_le_bytes(bytes))
    }
}

impl Neg for Decimal {
    type Output = Self;

    /// `-self` (exact; the negation of 0 is -0, as for f64, which dec's own negation is not).
    fn neg(self) -> Self {
        self.map_sign(|byte| byte ^ SIGN_BIT)
    }
}

/// A value rounded half-even to decimal128.
fn round<const N: usize>(value: &dec::Decimal<N>) -> Result<Decimal, NumberOpError> {
    let mut context = Context::<Decimal128>::default();
    let result = context.from_decimal(value);
    finish(result, context.status())
}

fn finish(result: Decimal128, status: Status) -> Result<Decimal, NumberOpError> {
    if result.is_finite() {
        // Rounding fills the coefficient to 34 digits: `1e400 + 1` is 1e400, not 1.000…e400.
        Ok(Decimal(if status.inexact() || status.rounded() {
            Context::<Decimal128>::default().reduce(result)
        } else {
            result
        }))
    } else if status.overflow() {
        Err(NumberOpError::Overflow)
    } else {
        Err(NumberOpError::Undefined)
    }
}

#[cfg(test)]
mod tests;
