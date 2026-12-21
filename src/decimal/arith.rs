//! Arithmetic on decimals: exact when the result has at most 34 digits, otherwise rounded
//! half-even to 34 digits, as a parse rounds.

use std::cmp::Ordering;
use std::error::Error;
use std::fmt::{self, Display, Formatter};
use std::ops::Neg;

use dec::{Context, Decimal128, Rounding, Status};
use decnumber_sys::{DECQUAD_Emax, DECQUAD_Emin, DECQUAD_Pmax};

use super::Decimal;

/// decNumber's arbitrary-precision type, for the square root and powers, which decQuad does not
/// have. 12 units of 3 digits hold 34 digits.
type WideDecimal = dec::Decimal<12>;

/// The units (3 digits each) of the two precisions a power is computed at before its one rounding
/// to 34 digits: 51 digits, then 111 for a value too close to a rounding boundary to call.
const POWER_UNITS: usize = 17;
const RETRY_UNITS: usize = 37;

/// The units (1002 digits) of a last try at a power that still straddles a rounding boundary at
/// 111 digits and whose exponent rules out an exact tie.
const DEEP_UNITS: usize = 334;

/// The largest term p or q of a power p / q (in lowest terms) for which `base ** (p / q)` can be
/// a tie, a 35-digit decimal ending in 5. A tie m = base ** (p / q) needs base = t ** q and
/// m = t ** p for a rational t. Either t has a factor u > 1 prime to 10, and u ** q divides
/// base's 34-digit coefficient and u ** p the tie's 35-digit one (q <= 71, p <= 73), or
/// t = 2^a 5^b with a != b, and q |a - b| is the difference of the powers of 2 and 5 in base's
/// coefficient (q <= 112) and p |a - b| the power of 5 in the tie's (p <= 50).
const TIE_TERM_LIMIT: u32 = 112;

/// The units holding `base ** p * midpoint ** q` exactly for p, q up to [`TIE_TERM_LIMIT`]:
/// (34 + 35) * 112 digits.
const EXACT_UNITS: usize = 2576;

/// The exponent limits of a power's context, far beyond decimal128's, so that only its final
/// rounding overflows or underflows.
const POWER_EXPONENT_LIMIT: isize = 999_999;

/// The sign bit of a decimal's high word.
const SIGN_BIT: u64 = 1 << 63;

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
    /// `lhs` raised to the power `rhs`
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
        match op {
            DecimalOp::Add => self.apply(rhs, Context::<Decimal128>::add),
            DecimalOp::Sub => self.apply(rhs, Context::<Decimal128>::sub),
            DecimalOp::Mul => self.apply(rhs, Context::<Decimal128>::mul),
            DecimalOp::Div => self.apply(rhs, Context::<Decimal128>::div),
            DecimalOp::Rem => self.rem(rhs),
            DecimalOp::Pow => self.pow(rhs),
        }
    }

    /// `|self|` (exact).
    #[must_use]
    pub fn abs(self) -> Self {
        let [low, high] = self.to_words();
        Self::from_words([low, high & !SIGN_BIT])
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
        // A finite value rounds to a finite integral value.
        Self::from_dec(context.round(self.to_dec()))
    }

    /// The square root, correctly rounded to 34 digits.
    ///
    /// # Errors
    ///
    /// [`NumberOpError::Undefined`] when `self` is below zero.
    pub fn sqrt(self) -> Result<Self, NumberOpError> {
        let mut context = wide_context();
        let mut value = WideDecimal::from(self.to_dec());
        context.sqrt(&mut value);
        if !value.is_finite() {
            return Err(NumberOpError::Undefined);
        }
        // A wide result as a decimal. It is already rounded to decimal128, so this is exact.
        round_to_decimal128(&value)
    }

    fn apply(
        self,
        rhs: Self,
        op: fn(&mut Context<Decimal128>, Decimal128, Decimal128) -> Decimal128,
    ) -> Result<Self, NumberOpError> {
        let mut context = Context::<Decimal128>::default();
        let result = op(&mut context, self.to_dec(), rhs.to_dec());
        finish(result, context.status())
    }

    fn rem(self, rhs: Self) -> Result<Self, NumberOpError> {
        let mut context = Context::<Decimal128>::default();
        let result = context.rem(self.to_dec(), rhs.to_dec());
        if result.is_finite() {
            Ok(Self::from_dec(result))
        } else if context.status().division_impossible() && !rhs.is_zero() {
            // The integer quotient has more than 34 digits; the remainder itself is exact.
            self.exact_rem(rhs)
        } else {
            Err(NumberOpError::Undefined)
        }
    }

    /// a mod b for a = ca * 10^ea, b = cb * 10^eb, ea >= eb:
    /// ((ca mod cb) * (10^(ea - eb) mod cb) mod cb) * 10^eb, with the sign of a.
    fn exact_rem(self, rhs: Self) -> Result<Self, NumberOpError> {
        let lhs = self.parts();
        let rhs = rhs.parts();
        // decNumber only reports an impossible division when the quotient is too long, which
        // needs ea > eb since both coefficients have at most 34 digits.
        let shift =
            u32::try_from(lhs.exponent - rhs.exponent).map_err(|_| NumberOpError::Undefined)?;
        let scale = pow_mod(10, shift, rhs.coefficient);
        let remainder = mul_mod(lhs.coefficient % rhs.coefficient, scale, rhs.coefficient);
        Self::from_coefficient(lhs.is_negative, remainder, i64::from(rhs.exponent))
            .map_err(|_| NumberOpError::Undefined)
    }

    fn pow(self, rhs: Self) -> Result<Self, NumberOpError> {
        if self.is_zero() && rhs.is_zero() {
            return Ok(Self::from_dec(Decimal128::ONE));
        }
        // decNumber takes a negative base only on its integer path, for exponents below 10^9,
        // and rejects it past that. For an integral exponent n, (-b) ** n is b ** n signed by
        // the parity of n (the coefficient is reduced, so n is odd iff its exponent is 0 and its
        // coefficient is odd).
        let power = rhs.parts();
        let is_integral = power.exponent >= 0;
        let is_odd = power.exponent == 0 && power.coefficient % 2 == 1;
        let (base, is_negated) = if self.parts().is_negative && is_integral {
            (self.abs(), is_odd)
        } else {
            (self, false)
        };
        // decNumber's power can be an ulp off at its precision, so rounding it straight to 34
        // digits can round twice. Computed wider, the value decides the rounding unless it lies
        // within an ulp of a rounding boundary.
        let result = match power_at::<POWER_UNITS>(base, rhs) {
            Power::Rounded(result) => result,
            Power::Straddles(..) => match power_at::<RETRY_UNITS>(base, rhs) {
                Power::Rounded(result) => result,
                Power::Straddles(Ok(below), Ok(above)) => resolve_straddle(base, rhs, below, above),
                // At the overflow boundary the even neighbour is the one that overflows.
                Power::Straddles(_, above) => above,
            },
        }?;
        Ok(if is_negated { -result } else { result })
    }
}

/// A power computed at a fixed precision, before its rounding to decimal128.
enum Power {
    /// The value is exact, or it and both its neighbours round to this.
    Rounded(Result<Decimal, NumberOpError>),
    /// Its neighbours round to these two.
    Straddles(
        Result<Decimal, NumberOpError>,
        Result<Decimal, NumberOpError>,
    ),
}

/// `base ** power` at `3 * N` digits.
fn power_at<const N: usize>(base: Decimal, power: Decimal) -> Power {
    let mut context = power_context::<N>();
    let mut value = dec::Decimal::<N>::from(base.to_dec());
    context.pow(&mut value, &dec::Decimal::<N>::from(power.to_dec()));
    let status = context.status();
    // The integer path inverts the base of a negative power first; when that overflows it
    // stops with the accumulator at a finite 1, so the flag decides, not the value.
    if status.overflow() {
        return Power::Rounded(Err(NumberOpError::Overflow));
    }
    if !value.is_finite()
        || status.invalid_operation()
        || status.division_by_zero()
        || status.insufficient_storage()
    {
        // decNumber gives 0 ** -y as +Infinity with no status flag.
        return Power::Rounded(Err(NumberOpError::Undefined));
    }
    let rounded = round_to_decimal128(&value);
    // A value that underflows this context is far below the smallest decimal128 subnormal.
    if !status.inexact() || value.is_zero() {
        return Power::Rounded(rounded);
    }
    let (mut below, mut above) = (value, value);
    context.next_minus(&mut below);
    context.next_plus(&mut above);
    let (below, above) = (round_to_decimal128(&below), round_to_decimal128(&above));
    let words = |result: Result<Decimal, NumberOpError>| result.map(Decimal::to_words);
    if words(below) == words(rounded) && words(above) == words(rounded) {
        Power::Rounded(rounded)
    } else {
        Power::Straddles(below, above)
    }
}

/// `base ** power` when it still lies within an ulp at 111 digits of the midpoint of its
/// decimal neighbours `below` and `above`.
fn resolve_straddle(
    base: Decimal,
    power: Decimal,
    below: Decimal,
    above: Decimal,
) -> Result<Decimal, NumberOpError> {
    match cmp_power_to_midpoint(base, power, below, above) {
        Some(Ordering::Less) => Ok(below),
        Some(Ordering::Greater) => Ok(above),
        Some(Ordering::Equal) => Ok(round_midpoint(below, above)),
        // No tie is possible, so enough precision decides.
        None => match power_at::<DEEP_UNITS>(base, power) {
            Power::Rounded(result) => result,
            // Within 10^-1000 of a midpoint it is not. Heuristically no decimal128 power comes
            // closer than about 10^-110: a 34-digit base and power make about 10^75 values of
            // a given magnitude. Rounded as a tie, the result is at most an ulp off.
            Power::Straddles(..) => Ok(round_midpoint(below, above)),
        },
    }
}

/// Where `base ** power` lies against the midpoint m of its decimal neighbours `below` and
/// `above`, decided exactly: for power = p / q, as `base ** p` against `m ** q`, and for
/// power = -p / q, as 1 against `base ** p * m ** q`. `None` when p or q is beyond
/// [`TIE_TERM_LIMIT`], or the powers are inexact.
fn cmp_power_to_midpoint(
    base: Decimal,
    power: Decimal,
    below: Decimal,
    above: Decimal,
) -> Option<Ordering> {
    let (numerator, denominator) = power_terms(power)?;
    let mut context = power_context::<EXACT_UNITS>();
    let mut midpoint = dec::Decimal::<EXACT_UNITS>::from(below.to_dec());
    context.add(
        &mut midpoint,
        &dec::Decimal::<EXACT_UNITS>::from(above.to_dec()),
    );
    context.div(&mut midpoint, &dec::Decimal::<EXACT_UNITS>::from(2));
    context.pow(
        &mut midpoint,
        &dec::Decimal::<EXACT_UNITS>::from(denominator),
    );
    let mut lhs = dec::Decimal::<EXACT_UNITS>::from(base.to_dec());
    context.pow(&mut lhs, &dec::Decimal::<EXACT_UNITS>::from(numerator));
    let (lhs, rhs) = if power.parts().is_negative {
        context.mul(&mut lhs, &midpoint);
        (dec::Decimal::<EXACT_UNITS>::from(1), lhs)
    } else {
        (lhs, midpoint)
    };
    if context.status().inexact() {
        return None;
    }
    lhs.partial_cmp(&rhs)
}

/// The terms p and q of `|power|` = p / q in lowest terms, when both are at most
/// [`TIE_TERM_LIMIT`].
fn power_terms(power: Decimal) -> Option<(u32, u32)> {
    let parts = power.parts();
    let scale = 10_u128.checked_pow(parts.exponent.unsigned_abs())?;
    let (numerator, denominator) = if parts.exponent >= 0 {
        (parts.coefficient.checked_mul(scale)?, 1)
    } else {
        let divisor = gcd(parts.coefficient, scale);
        (parts.coefficient / divisor, scale / divisor)
    };
    let term = |term: u128| {
        u32::try_from(term)
            .ok()
            .filter(|&term| term <= TIE_TERM_LIMIT)
    };
    Some((term(numerator)?, term(denominator)?))
}

fn gcd(mut lhs: u128, mut rhs: u128) -> u128 {
    while rhs != 0 {
        (lhs, rhs) = (rhs, lhs % rhs);
    }
    lhs
}

/// The midpoint of two neighbouring decimals, rounded half-even.
fn round_midpoint(below: Decimal, above: Decimal) -> Decimal {
    let mut context = power_context::<RETRY_UNITS>();
    let mut midpoint = dec::Decimal::<RETRY_UNITS>::from(below.to_dec());
    context.add(
        &mut midpoint,
        &dec::Decimal::<RETRY_UNITS>::from(above.to_dec()),
    );
    context.div(&mut midpoint, &dec::Decimal::<RETRY_UNITS>::from(2));
    round_to_decimal128(&midpoint).expect("a midpoint of two decimals is in range")
}

/// A decNumber context for powers: `3 * N` digits, half-even, a wide exponent range.
fn power_context<const N: usize>() -> Context<dec::Decimal<N>> {
    let mut context = Context::<dec::Decimal<N>>::default();
    context.set_rounding(Rounding::HalfEven);
    context
        .set_precision(3 * N)
        .expect("N units hold 3 N digits");
    context
        .set_max_exponent(POWER_EXPONENT_LIMIT)
        .expect("a valid decNumber exponent");
    context
        .set_min_exponent(-POWER_EXPONENT_LIMIT)
        .expect("a valid decNumber exponent");
    context
}

impl Neg for Decimal {
    type Output = Self;

    /// `-self` (exact; the negation of 0 is -0, as for f64).
    fn neg(self) -> Self {
        let [low, high] = self.to_words();
        Self::from_words([low, high ^ SIGN_BIT])
    }
}

/// `lhs * rhs mod modulus`, without overflow for a modulus below 2^127.
fn mul_mod(mut lhs: u128, mut rhs: u128, modulus: u128) -> u128 {
    let mut product = 0;
    lhs %= modulus;
    while rhs > 0 {
        if rhs & 1 == 1 {
            product = (product + lhs) % modulus;
        }
        lhs = (lhs << 1) % modulus;
        rhs >>= 1;
    }
    product
}

/// `base ^ exponent mod modulus`, by squaring.
fn pow_mod(mut base: u128, mut exponent: u32, modulus: u128) -> u128 {
    let mut result = 1 % modulus;
    base %= modulus;
    while exponent > 0 {
        if exponent & 1 == 1 {
            result = mul_mod(result, base, modulus);
        }
        base = mul_mod(base, base, modulus);
        exponent >>= 1;
    }
    result
}

/// A decNumber context with decimal128's precision, exponent range and rounding, so that a
/// result rounds once, as a decQuad operation rounds it.
fn wide_context() -> Context<WideDecimal> {
    let mut context = Context::<WideDecimal>::default();
    context.set_rounding(Rounding::HalfEven);
    context
        .set_precision(DECQUAD_Pmax)
        .expect("12 units hold 34 digits");
    context
        .set_max_exponent(DECQUAD_Emax as isize)
        .expect("decimal128's maximum exponent is valid");
    context
        .set_min_exponent(DECQUAD_Emin)
        .expect("decimal128's minimum exponent is valid");
    context.set_clamp(true);
    context
}

/// A value rounded half-even to decimal128.
fn round_to_decimal128<const N: usize>(value: &dec::Decimal<N>) -> Result<Decimal, NumberOpError> {
    let mut context = Context::<Decimal128>::default();
    let result = context.from_decimal(value);
    finish(result, context.status())
}

fn finish(result: Decimal128, status: Status) -> Result<Decimal, NumberOpError> {
    if result.is_finite() {
        Ok(Decimal::from_dec(result))
    } else if status.overflow() {
        Err(NumberOpError::Overflow)
    } else {
        Err(NumberOpError::Undefined)
    }
}

#[cfg(test)]
mod tests;
