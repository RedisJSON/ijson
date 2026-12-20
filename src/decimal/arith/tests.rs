use super::*;
use crate::test_support::{dec, MAX};
use crate::NumberRepr;

#[test]
fn checked_is_exact_or_rounds_half_even_to_34_digits() {
    use DecimalOp::{Add, Div, Mul, Pow, Rem, Sub};
    #[rustfmt::skip]
    let cases = [
        ("0.10000000000000001", Add, "0", "0.10000000000000001"),
        ("123456789012345678901234567.1", Add, "1", "123456789012345678901234568.1"),
        ("0.3", Sub, "0.1", "0.2"),
        ("1.1", Mul, "1.1", "1.21"),
        ("1", Div, "3", "0.3333333333333333333333333333333333"),
        ("2", Div, "3", "0.6666666666666666666666666666666667"),
        // A tie rounds to the even coefficient, and a carry past 34 digits moves the exponent.
        ("1234567890123456789012345678901234", Add, "0.5", "1234567890123456789012345678901234"),
        ("1234567890123456789012345678901235", Add, "0.5", "1234567890123456789012345678901236"),
        ("9999999999999999999999999999999999", Add, "1", "1e34"),
        // Below the smallest subnormal, a result rounds to zero or to it, half-even.
        ("1e-6176", Div, "2", "0"),
        ("3e-6176", Div, "2", "2e-6176"),
        ("7", Rem, "3", "1"),
        ("-7", Rem, "3", "-1"),
        ("7.5", Rem, "2", "1.5"),
        // The integer quotient has more than 34 digits; the remainder is still exact.
        ("1e100", Rem, "7", "4"),
        ("-1e100", Rem, "7", "-4"),
        ("1e6000", Rem, "9999999999999999999999999999999999", "1e16"),
        ("2", Pow, "10", "1024"),
        ("-2", Pow, "3", "-8"),
        ("-2", Pow, "2", "4"),
        ("10", Pow, "-2", "0.01"),
        ("4", Pow, "0.5", "2"),
        ("0", Pow, "0", "1"),
    ];
    for (lhs, op, rhs, want) in cases {
        assert_eq!(
            dec(lhs).checked(op, dec(rhs)),
            Ok(dec(want)),
            "{lhs} {op:?} {rhs}"
        );
    }
}

#[test]
fn checked_reports_an_overflow_or_an_undefined_result() {
    use DecimalOp::{Add, Div, Mul, Pow, Rem};
    use NumberOpError::{Overflow, Undefined};
    let cases = [
        (MAX, Add, "1e6111", Overflow),
        ("1e6144", Mul, "10", Overflow),
        ("10", Pow, "6145", Overflow),
        ("1", Div, "0", Undefined),
        ("0", Div, "0", Undefined),
        ("1", Rem, "0", Undefined),
        ("0", Pow, "-1", Undefined),
        ("-2", Pow, "0.5", Undefined),
    ];
    for (lhs, op, rhs, want) in cases {
        assert_eq!(
            dec(lhs).checked(op, dec(rhs)),
            Err(want),
            "{lhs} {op:?} {rhs}"
        );
    }
}

#[test]
fn a_result_is_classified_like_a_parse_and_an_f64_operand_is_its_shortest_text() {
    let sum = dec("0.1").checked(DecimalOp::Add, dec("0.2"));
    // `to_f64` is `None` for a decimal, so this is an f64.
    assert_eq!(
        sum.map(|value| value.into_inumber().to_f64()),
        Ok(Some(0.3))
    );

    let operand = Decimal::of(NumberRepr::Float(0.1)).expect("finite");
    let sum = operand.checked(DecimalOp::Add, dec("0.00000000000000001"));
    assert_eq!(sum, Ok(dec("0.10000000000000001")));
}

#[test]
fn negation_and_abs_flip_and_clear_the_sign() {
    assert_eq!(-dec("1.5"), dec("-1.5"));
    assert_eq!(-dec("-1.5"), dec("1.5"));
    assert_eq!(dec("-1.5").abs(), dec("1.5"));
    assert_eq!(dec("1.5").abs(), dec("1.5"));
    // As for f64, the negation of 0 is -0.
    let negative_zero = (-dec("0")).into_inumber().to_f64().expect("zero is an f64");
    assert!(negative_zero.is_sign_negative());
}

#[test]
fn to_integral_rounds_in_the_direction_of_the_mode() {
    use IntegralMode::{Ceiling, Floor, TowardZero};
    let cases = [
        ("1.5", Ceiling, "2"),
        ("1.5", Floor, "1"),
        ("-1.5", Ceiling, "-1"),
        ("-1.5", Floor, "-2"),
        ("-1.5", TowardZero, "-1"),
        ("1e400", Floor, "1e400"),
        (
            "123456789012345678901234567.1",
            Floor,
            "123456789012345678901234567",
        ),
    ];
    for (value, mode, want) in cases {
        assert_eq!(dec(value).to_integral(mode), dec(want), "{value} {mode:?}");
    }
}

#[test]
fn sqrt_rounds_correctly_and_is_undefined_below_zero() {
    let cases = [
        ("2", "1.414213562373095048801688724209698"),
        ("0.01", "0.1"),
        ("1e400", "1e200"),
    ];
    for (value, want) in cases {
        assert_eq!(dec(value).sqrt(), Ok(dec(want)), "sqrt({value})");
    }
    assert_eq!(dec("-1").sqrt(), Err(NumberOpError::Undefined));
}

#[test]
fn pow_rounds_the_exact_power_once() {
    // Each expected value is the exact power rounded once to 34 digits (Python's decimal).
    #[rustfmt::skip]
    let cases = [
        ("4315863744494171011195198494291852E-33", "2", "18.62667986103924703735055556510087"),
        ("9126579321635787560721658852918029E-33", "2", "83.29445011410995224986687287008493"),
        ("7455808776394022849774325163056027E-33", "3", "414.4615841625162394274114673598247"),
        ("880.804", "-8", "2.760360309319059909205351519451371e-24"),
        ("1.000000000000000000000000006929013", "3.5", "1.000000000000000000000000024251546"),
        // Exact ties: 5^49 has 35 digits and ends in 5, so it rounds to the even neighbour.
        ("5", "49", "1.776356839400250464677810668945312e34"),
        ("0.5", "49", "1.776356839400250464677810668945312e-15"),
        ("2", "-49", "1.776356839400250464677810668945312e-15"),
        ("3125", "9.8", "1.776356839400250464677810668945312e34"),
        ("25", "24.5", "1.776356839400250464677810668945312e34"),
        // (t^2) ** 1.5 = t^3, a 35-digit tie for a t ending in 5: one rounds down, one up.
        ("104629957951432643379225", "1.5", "3.384418623449884881531773025894412e34"),
        ("192802557156921180015625", "1.5", "8.465823006929681322144407874804688e34"),
    ];
    for (base, power, want) in cases {
        assert_eq!(
            dec(base).checked(DecimalOp::Pow, dec(power)),
            Ok(dec(want)),
            "{base} ** {power}"
        );
    }
}

#[test]
fn a_power_is_placed_exactly_against_the_midpoint_of_its_neighbours() {
    use std::cmp::Ordering::{Equal, Greater, Less};
    // 25 ** 24.5 = 5^49 = 17763568394002504646778106689453125, 2 ** -49 = 5^49 * 10^-49.
    #[rustfmt::skip]
    let cases = [
        ("25", "24.5", "1776356839400250464677810668945312e1", "1776356839400250464677810668945313e1", Equal),
        ("25", "24.5", "1776356839400250464677810668945311e1", "1776356839400250464677810668945312e1", Greater),
        ("25", "24.5", "1776356839400250464677810668945313e1", "1776356839400250464677810668945314e1", Less),
        ("2", "-49", "1.776356839400250464677810668945312e-15", "1.776356839400250464677810668945313e-15", Equal),
        ("2", "-49", "1.776356839400250464677810668945313e-15", "1.776356839400250464677810668945314e-15", Less),
    ];
    for (base, power, below, above, want) in cases {
        assert_eq!(
            cmp_power_to_midpoint(dec(base), dec(power), dec(below), dec(above)),
            Some(want),
            "{base} ** {power} against the midpoint of {below} and {above}"
        );
    }
}

#[test]
fn a_power_too_long_to_compute_exactly_is_not_placed() {
    // A tie needs both terms of the power p / q at most 112, see `TIE_TERM_LIMIT`.
    for power in ["113", "0.0123", "1e-37"] {
        assert_eq!(
            cmp_power_to_midpoint(dec("3"), dec(power), dec("1"), dec("2")),
            None,
            "3 ** {power}"
        );
    }
}
