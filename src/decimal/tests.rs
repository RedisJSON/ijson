use super::*;
use crate::test_support::{dec, exponent_text, hash_of, MAX, NEG_MAX, PROPERTY_SEED};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

#[test]
fn json_text_fits_the_buffer_for_the_longest_layouts() {
    let longest = [
        "-9.999999999999999999999999999999999e6144",
        "-0.000001234567890123456789012345678901234",
        "-1234567890123456789012345678901234",
        "-1.234567890123456789012345678901234e-6143",
        "-1e-6176",
    ];
    for text in longest {
        let mut buf = [0_u8; Decimal::JSON_TEXT_CAPACITY];

        assert!(dec(text).to_json_text(&mut buf).len() <= 42, "{text}");
    }
}

#[test]
fn from_str_keeps_34_digits_and_rounds_the_rest_half_even() {
    #[rustfmt::skip]
    let cases = [
        ("1234567890123456789012345678901234", "1234567890123456789012345678901234.0"),
        ("0.1234567890123456789012345678901234", "0.1234567890123456789012345678901234"),
        ("-9.999999999999999999999999999999999", "-9.999999999999999999999999999999999"),
        ("123456789012345678901234567.1", "123456789012345678901234567.1"),
        // A tie keeps an even last digit and rounds an odd one up.
        ("0.12345678901234567890123456789012345", "0.1234567890123456789012345678901234"),
        ("0.12345678901234567890123456789012355", "0.1234567890123456789012345678901236"),
        ("-0.12345678901234567890123456789012355", "-0.1234567890123456789012345678901236"),
        ("0.123456789012345678901234567890123451", "0.1234567890123456789012345678901235"),
        ("0.123456789012345678901234567890123449999", "0.1234567890123456789012345678901234"),
        // A non-zero digit far past the 35th still breaks the tie.
        ("0.1234567890123456789012345678901234500000000000001", "0.1234567890123456789012345678901235"),
        ("12345678901234567890123456789012345", "1.234567890123456789012345678901234e+34"),
        // 2^128 and the exact binary value of 0.1.
        ("340282366920938463463374607431768211456", "3.402823669209384634633746074317682e+38"),
        ("0.1000000000000000055511151231257827021181583404541015625", "0.1000000000000000055511151231257827"),
    ];
    for (text, want) in cases {
        assert_eq!(dec(text).to_string(), exponent_text(want), "{text}");
    }
}

#[test]
fn from_str_underflows_gradually_and_rejects_values_from_1e6145() {
    #[rustfmt::skip]
    let in_range = [
        ("1e-6176", "1e-6176"), ("2E-6176", "2e-6176"), ("1.5e-6176", "2e-6176"),
        ("2.5e-6176", "2e-6176"), ("-1.5e-6176", "-2e-6176"), ("6e-6177", "1e-6176"),
        ("1.23456789e-6170", "1.234568e-6170"), ("1e-6177", "0.0"), ("5e-6177", "0.0"),
        ("1e-7000", "0.0"), ("1e-99999999999", "0.0"), ("-1e-7000", "-0.0"), ("0.1e6145", "1.000000000000000000000000000000000e+6144"),
        ("10e-9223372036854775808", "0.0"), ("1.0e-99999999999999999999", "0.0"),
        (MAX, "9.999999999999999999999999999999999e+6144"),
        ("9.99999999999999999999999999999999949e6144", "9.999999999999999999999999999999999e+6144"),
    ];
    for (text, want) in in_range {
        assert_eq!(dec(text).to_string(), exponent_text(want), "{text}");
    }
    #[rustfmt::skip]
    let overflowing = [
        "1e6145", "-1e6145", "10e6144", "9.9999999999999999999999999999999995e6144",
        "1e99999999999", "-1e99999999999", "10e9223372036854775807", "1e99999999999999999999",
        "99999999999999999999999999999999995e9223372036854775807",
    ];
    for text in overflowing {
        assert_eq!(
            text.parse::<Decimal>(),
            Err(ParseDecimalError::OutOfRange),
            "{text}"
        );
    }
}

#[test]
fn from_str_reads_the_value_not_the_spelling() {
    let compensated = format!("0.{}12345678901234567891e10000", "0".repeat(9999));
    let long_integer = format!("1234567890123456789{}1e-10000", "0".repeat(10000));
    #[rustfmt::skip]
    let same_values = [
        (compensated.as_str(), "1.2345678901234567891"), (long_integer.as_str(), "12345678901234567890"),
        ("1.50", "1.5"), ("100", "1E2"), ("1e+5", "100000"), ("15.000", "15"), ("0e7000", "0"),
        ("0.000e-99999999999", "0"),
    ];
    for (text, want) in same_values {
        assert_eq!(dec(text), dec(want), "{want}");
        assert_eq!(hash_of(&dec(text)), hash_of(&dec(want)), "{want}");
    }
    let negative_zero = dec("-0");
    assert_eq!(negative_zero, dec("0"));
    assert_eq!(hash_of(&negative_zero), hash_of(&dec("0")));
    assert_eq!(negative_zero.to_string(), "-0.0", "as the f64 -0.0 prints");
}

#[test]
fn from_str_rejects_text_outside_the_json_number_grammar() {
    #[rustfmt::skip]
    let not_numbers = [
        "", "-", "+1", "01", "-01", "00", "1.", "-1.", ".5", "-.5", "1e", "1e+", "1E-", "e5",
        "1.5.5", "1..5", "--1", "1-", "0x10", "1_000", "1,5", "1 000", "NaN", "nan",
        "Infinity", "-Infinity", "inf", " 1", "1 ", "\t1", "1\n", "1e5.5", "1e+-5", "\u{661}",
    ];
    for text in not_numbers {
        assert_eq!(
            text.parse::<Decimal>(),
            Err(ParseDecimalError::Syntax),
            "{text:?}"
        );
    }
}

#[test]
fn exact_i64_accepts_only_integral_values_inside_i64() {
    #[rustfmt::skip]
    let cases = [
        ("5", Some(5)), ("-5", Some(-5)), ("1.0", Some(1)), ("1e3", Some(1000)),
        ("1e18", Some(1_000_000_000_000_000_000)), ("0", Some(0)), ("-0", Some(0)),
        ("9223372036854775807", Some(i64::MAX)), ("-9223372036854775808", Some(i64::MIN)),
        ("5.5", None), ("0.1", None), ("9223372036854775808", None), ("-9223372036854775809", None),
        ("1e40", None), ("1e-6176", None), (MAX, None),
    ];
    for (input, want) in cases {
        assert_eq!(dec(input).exact_i64(), want, "{input}");
    }
}

#[test]
fn to_f64_lossy_rounds_to_nearest_and_saturates_to_infinity() {
    #[rustfmt::skip]
    let inputs = [
        "0.1", "0.10000000000000001", "1.00000095367431640625", "9007199254740993", "9007199254740995",
        "123456789012345678901234567.1", "0.3333333333333333333333333333333333", "99999999999999991611392",
        "1e400", "-1e400", "1e-400", "-1e-400", "2e-324", "3e-324", "2.4703282292062328e-324",
        "2.4703282292062327e-324", "1.7976931348623157e308", "1.7976931348623158e308",
        "1.7976931348623159e308", "-1.7976931348623159e308", MAX, NEG_MAX, "1e-6176", "-1e-6176",
        "0", "-0",
    ];
    for input in inputs {
        // std's parser is correctly rounded and gives ±inf beyond the f64 range.
        let want: f64 = input.parse().expect("std parses every JSON number");

        assert_eq!(
            dec(input).to_f64_lossy().to_bits(),
            want.to_bits(),
            "{input}"
        );
    }
}

#[test]
fn to_le_bytes_encodes_dpd_and_keeps_trailing_zeros() {
    #[rustfmt::skip]
    let cases = [
        ("1", 0x2208_0000_0000_0000_0000_0000_0000_0001_u128),
        ("-1", 0xA208_0000_0000_0000_0000_0000_0000_0001),
        ("1.0", 0x2207_C000_0000_0000_0000_0000_0000_0010),
        ("1e-6176", 1),
        ("1e6144", 0x47FF_C000_0000_0000_0000_0000_0000_0000),
        (MAX, 0x77FF_CFF3_FCFF_3FCF_F3FC_FF3F_CFF3_FCFF),
    ];
    for (input, want) in cases {
        assert_eq!(dec(input).to_le_bytes(), want.to_le_bytes(), "{input}");
    }
}

#[test]
fn display_and_to_json_text_write_the_canonical_layout() {
    // An f64's shortest text prints as serde_json lays out that f64. Any other value prints as
    // dec does, plain iff its exponent is at most 0 and its adjusted exponent at least -6, with
    // the trailing zeros of the literal.
    #[rustfmt::skip]
    let cases = [
        ("0", "0.0"), ("-0", "-0.0"), ("1.5", "1.5"), ("-15", "-15.0"), ("15.000", "15.0"),
        ("100", "100.0"), ("0.00001", "0.00001"), ("-0.00001", "-0.00001"), ("0.0000123", "0.0000123"),
        ("0.000001", "1e-6"), ("0.0000015", "1.5e-6"), ("0.000012345678901234567", "0.000012345678901234567"),
        ("0.0000012345678901234567", "1.2345678901234567e-6"), ("1000000000000000", "1000000000000000.0"),
        ("-1000000000000000", "-1000000000000000.0"), ("9999999999999999", "9999999999999999.0"),
        ("1234567890123456.7", "1234567890123456.7"), ("9007199254740993", "9007199254740993.0"),
        ("1e16", "1e+16"), ("-1e16", "-1e+16"), ("10000000000000001", "10000000000000001.0"),
        ("12345678901234567", "12345678901234567.0"), ("1.0000000000000001", "1.0000000000000001"),
        ("0.10000000000000001", "0.10000000000000001"), ("-0.10000000000000001", "-0.10000000000000001"),
        ("0.100000000000000010", "0.100000000000000010"), ("1e400", "1e+400"), ("1E400", "1e+400"),
        ("10e399", "1.0e+400"), ("-1e400", "-1e+400"), ("1e-400", "1e-400"), ("-1.5e-400", "-1.5e-400"),
        ("1e-6176", "1e-6176"), ("123456789012345678", "123456789012345678.0"),
        ("-123456789012345678", "-123456789012345678.0"), ("100000000000000001", "100000000000000001.0"),
        ("18446744073709551616", "18446744073709551616.0"), ("1.00000095367431640625", "1.00000095367431640625"),
        ("-123456789012345678901234567.1", "-123456789012345678901234567.1"),
        ("0.3333333333333333333333333333333333", "0.3333333333333333333333333333333333"),
        ("1234567890123456789012345678901234", "1234567890123456789012345678901234.0"),
        ("1.23456789012345678e33", "1.23456789012345678e+33"),
        ("1.23456789012345678e34", "1.23456789012345678e+34"),
        ("12345678901234567890123456789012340", "1.234567890123456789012345678901234e+34"),
        ("0.00000123456789012345678", "0.00000123456789012345678"),
        ("-0.000000123456789012345678", "-1.23456789012345678e-7"),
        (MAX, "9.999999999999999999999999999999999e+6144"),
    ];
    for (input, template) in cases {
        let (value, want) = (dec(input), exponent_text(template));
        let mut buf = [0_u8; Decimal::JSON_TEXT_CAPACITY];

        assert_eq!(value.to_string(), want, "{input}");
        assert_eq!(value.to_json_text(&mut buf), want, "{input}");
    }
}

#[test]
fn every_spelling_of_a_value_and_both_parse_paths_round_alike() {
    let mut rng = StdRng::seed_from_u64(PROPERTY_SEED);
    for _ in 0..10_000 {
        let coefficient = rng.gen::<u128>() % 10_u128.pow(rng.gen_range(1..=36));
        let exponent: i64 = rng.gen_range(-6200..=6140);
        let sign = if rng.gen_bool(0.5) { "-" } else { "" };
        let text = format!("{sign}{coefficient}e{exponent}");
        // The same value behind leading zeros and before trailing ones.
        let digits = coefficient.to_string();
        let leading_zeros = rng.gen_range(0..=40);
        let padded = format!(
            "{sign}0.{}{digits}{}e{}",
            "0".repeat(leading_zeros),
            "0".repeat(rng.gen_range(0..=3)),
            exponent + i64::try_from(leading_zeros + digits.len()).expect("at most 76 digits")
        );
        // More digits than the precision keeps: the tail rounds, ties included.
        let tail = ["5", "50", "49", "51", "500000001"][rng.gen_range(0..5)];
        let filler: String = (0..rng.gen_range(0..=34))
            .map(|_| char::from(b'0' + rng.gen_range(0..10)))
            .collect();
        let extended = format!("{sign}{digits}.{filler}{tail}e{exponent}");
        let parsed: Result<Decimal, ParseDecimalError> = text.parse();

        assert_eq!(padded.parse(), parsed, "{padded}");
        for text in [&text, &extended] {
            let long = parse_long(text).expect("a number");
            let long = long.is_finite().then_some(Decimal(long));
            assert_eq!(long, Decimal::from_literal(text).ok(), "{text}");
        }
    }
}
