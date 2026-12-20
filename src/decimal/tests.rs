use super::*;
use crate::test_support::{bid, dec, exponent_text, MAX, NEG_MAX, PROPERTY_SEED};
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
        ("1e-7000", "0.0"), ("1e-99999999999", "0.0"), ("-1e-7000", "-0.0"), ("0.1e6145", "1e+6144"),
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
            Err(ParseDecimalError::OUT_OF_RANGE),
            "{text}"
        );
    }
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
            Err(ParseDecimalError::SYNTAX),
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
fn to_bid_le_encodes_the_reduced_value() {
    // Reduced: no trailing zeros in the coefficient, except that q is at most 6111, so 1e6144
    // is 10^33 * 10^6111. Zero has q = 0 and keeps its sign.
    #[rustfmt::skip]
    let cases = [
        ("1", bid(false, 0, 1)), ("1.000", bid(false, 0, 1)), ("-1", bid(true, 0, 1)),
        ("0.1", bid(false, -1, 1)), ("100", bid(false, 2, 1)), ("0", bid(false, 0, 0)),
        ("-0", bid(true, 0, 0)), ("1e-6176", bid(false, -6176, 1)),
        ("1e6144", bid(false, 6111, 10u128.pow(33))), (MAX, bid(false, 6111, 10u128.pow(34) - 1)),
        ("123456789012345678901234567.1", bid(false, -1, 1_234_567_890_123_456_789_012_345_671)),
        ("-0.10000000000000001", bid(true, -17, 10_000_000_000_000_001)),
    ];
    for (input, want) in cases {
        assert_eq!(dec(input).to_bid_le(), want, "{input}");
    }
    #[rustfmt::skip]
    let words = [
        (bid(false, 0, 1), 0x3040_0000_0000_0000_0000_0000_0000_0001_u128),
        (bid(false, 6111, 10u128.pow(33)), 0x5FFE_314D_C644_8D93_38C1_5B0A_0000_0000),
        (bid(false, 6111, 10u128.pow(34) - 1), 0x5FFF_ED09_BEAD_87C0_378D_8E63_FFFF_FFFF),
    ];
    for (encoded, want) in words {
        assert_eq!(encoded, want.to_le_bytes(), "{want:#x}");
    }
}

#[test]
fn display_and_to_json_text_write_the_canonical_layout() {
    // Up to 17 digits: plain iff -5 <= adjusted exponent < 16, as serde_json lays out an f64.
    // From 18 digits: plain iff -6 <= adjusted exponent < 34. The spelling and trailing zeros
    // of the literal are not kept.
    #[rustfmt::skip]
    let cases = [
        ("0", "0.0"), ("-0", "-0.0"), ("1.5", "1.5"), ("-15", "-15.0"), ("15.000", "15.0"),
        ("100", "100.0"), ("0.00001", "0.00001"), ("-0.00001", "-0.00001"), ("0.0000123", "0.0000123"),
        ("0.000001", "1e-6"), ("0.0000015", "1.5e-6"), ("0.000012345678901234567", "0.000012345678901234567"),
        ("0.0000012345678901234567", "1.2345678901234567e-6"), ("1000000000000000", "1000000000000000.0"),
        ("-1000000000000000", "-1000000000000000.0"), ("9999999999999999", "9999999999999999.0"),
        ("1234567890123456.7", "1234567890123456.7"), ("9007199254740993", "9007199254740993.0"),
        ("1e16", "1e+16"), ("-1e16", "-1e+16"), ("10000000000000001", "1.0000000000000001e+16"),
        ("12345678901234567", "1.2345678901234567e+16"), ("1.0000000000000001", "1.0000000000000001"),
        ("0.10000000000000001", "0.10000000000000001"), ("-0.10000000000000001", "-0.10000000000000001"),
        ("0.100000000000000010", "0.10000000000000001"), ("1e400", "1e+400"), ("1E400", "1e+400"),
        ("10e399", "1e+400"), ("-1e400", "-1e+400"), ("1e-400", "1e-400"), ("-1.5e-400", "-1.5e-400"),
        ("1e-6176", "1e-6176"), ("123456789012345678", "123456789012345678.0"),
        ("-123456789012345678", "-123456789012345678.0"), ("100000000000000001", "100000000000000001.0"),
        ("18446744073709551616", "18446744073709551616.0"), ("1.00000095367431640625", "1.00000095367431640625"),
        ("-123456789012345678901234567.1", "-123456789012345678901234567.1"),
        ("0.3333333333333333333333333333333333", "0.3333333333333333333333333333333333"),
        ("1234567890123456789012345678901234", "1234567890123456789012345678901234.0"),
        ("1.23456789012345678e33", "1234567890123456780000000000000000.0"),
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
fn from_coefficient_and_from_str_build_the_decimal_decnumber_parses() {
    let mut rng = StdRng::seed_from_u64(PROPERTY_SEED);
    let largest = 10_u128.pow(34) - 1;
    #[rustfmt::skip]
    let mut cases: Vec<(bool, u128, i64)> = vec![
        (false, 1, -6176), (true, 1, 6111), (false, largest, 6111), (true, largest, -6176),
        (false, 12_345_678_901_234_567, -17), (true, 10, 0), (false, 120, -6177), (false, 7, 6112),
        (false, 0, 5), (true, 0, -3), (false, largest + 1, 0), (false, 1, -7000), (false, 1, 7000),
    ];
    cases.extend((0..10_000).map(|_| {
        let coefficient = rng.gen::<u128>() % 10_u128.pow(rng.gen_range(1..=36));
        (rng.gen_bool(0.5), coefficient, rng.gen_range(-6200..=6140))
    }));
    for (is_negative, coefficient, exponent) in cases {
        let sign = if is_negative { "-" } else { "" };
        let text = format!("{sign}{coefficient}e{exponent}");
        let digits = coefficient.to_string();
        let point = rng.gen_range(1..=digits.len());
        let fraction_digits = i64::try_from(digits.len() - point).expect("at most 36 digits");
        let pointed = format!(
            "{sign}{}.{}e{}",
            &digits[..point],
            if point == digits.len() {
                "0"
            } else {
                &digits[point..]
            },
            exponent + fraction_digits
        );
        // The same value behind leading zeros and before trailing ones.
        let leading_zeros = rng.gen_range(0..=40);
        let padded = format!(
            "{sign}0.{}{digits}{}e{}",
            "0".repeat(leading_zeros),
            "0".repeat(rng.gen_range(0..=3)),
            exponent + i64::try_from(leading_zeros + digits.len()).expect("at most 76 digits")
        );
        // More digits than the precision keeps: the tail rounds.
        let tail: String = (0..rng.gen_range(1..=20))
            .map(|_| char::from(b'0' + rng.gen_range(0..10)))
            .collect();
        let extended = format!("{sign}{digits}.{tail}e{exponent}");
        let expected = decnumber_parse(&text).map(Decimal::to_words);

        let built = Decimal::from_coefficient(is_negative, coefficient, exponent);
        let parsed: Result<Decimal, ParseDecimalError> = text.parse();
        let parsed_pointed: Result<Decimal, ParseDecimalError> = pointed.parse();
        let parsed_padded: Result<Decimal, ParseDecimalError> = padded.parse();
        let parsed_extended: Result<Decimal, ParseDecimalError> = extended.parse();

        assert_eq!(built.map(Decimal::to_words), expected, "{text}");
        assert_eq!(parsed.map(Decimal::to_words), expected, "{text}");
        assert_eq!(parsed_pointed.map(Decimal::to_words), expected, "{pointed}");
        assert_eq!(parsed_padded.map(Decimal::to_words), expected, "{padded}");
        assert_eq!(
            parsed_extended.map(Decimal::to_words),
            decnumber_parse(&extended).map(Decimal::to_words),
            "{extended}"
        );
    }
}

/// The decimal decNumber's own parse gives for `text`, reduced.
fn decnumber_parse(text: &str) -> Result<Decimal, ParseDecimalError> {
    let value = ::dec::Context::<::dec::Decimal128>::default()
        .parse(text)
        .expect("the case is a valid number");
    if value.is_finite() {
        Ok(Decimal::from_dec(value))
    } else {
        Err(ParseDecimalError::OUT_OF_RANGE)
    }
}
