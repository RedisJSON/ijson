use super::*;
use crate::test_support::{
    bid, classified, dec, exact, exponent_text, hash_of, random_decimal, random_finite_f64,
    refused_bid_cells, Exact, MAX, NEG_MAX, PROPERTY_SEED,
};
use crate::{INumber, IValue, NumberRepr};
use mockalloc::record_allocs;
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
fn the_shortest_text_has_the_value_of_the_text_serde_json_writes() {
    let mut rng = StdRng::seed_from_u64(PROPERTY_SEED);
    for _ in 0..10_000 {
        let value = random_finite_f64(&mut rng);
        let serde_text = serde_json::to_string(&value).expect("a finite f64 is JSON");
        let mut buf = zmij::Buffer::new();

        let shortest = f64_shortest_text(value, &mut buf);

        assert_eq!(
            shortest.parse::<Decimal>().map(Decimal::to_words),
            serde_text.parse::<Decimal>().map(Decimal::to_words),
            "{shortest} vs {serde_text}"
        );
    }
}

#[test]
fn of_converts_ints_exactly_and_floats_through_their_shortest_text() {
    #[rustfmt::skip]
    let ints = [
        (NumberRepr::Int(0), "0"), (NumberRepr::Int(-1), "-1"),
        (NumberRepr::Int(i64::MIN), "-9223372036854775808"),
        (NumberRepr::Int(i64::MAX), "9223372036854775807"),
        (NumberRepr::UInt(1 << 63), "9223372036854775808"),
        (NumberRepr::UInt((1 << 63) + 1), "9223372036854775809"),
        (NumberRepr::UInt(u64::MAX), "18446744073709551615"),
    ];
    for (input, want) in ints {
        let got = Decimal::of(input).expect("an int converts");

        assert_eq!(got.to_string(), format!("{want}.0"), "{input:?}");
    }
    #[rustfmt::skip]
    let floats = [
        (0.1, "0.1"), (0.30000000000000004, "0.30000000000000004"), (1e23, "1e23"),
        (5e-324, "5e-324"), (f64::MAX, "1.7976931348623157e308"), (-2.5, "-2.5"),
        (f64::from(0.1_f32), "0.10000000149011612"), (1.0 + 2f64.powi(-20), "1.0000009536743164"),
    ];
    for (input, want) in floats {
        let got = Decimal::of(NumberRepr::Float(input)).map(Decimal::to_bid_le);

        assert_eq!(got, Some(dec(want).to_bid_le()), "{input:e}");
    }
    assert_ne!(
        Decimal::of(NumberRepr::Float(0.1)),
        Some(dec("0.1000000000000000055511151231257827")),
        "a float converts through the number the user sees, not its binary value"
    );
    for input in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(Decimal::of(NumberRepr::Float(input)), None, "{input}");
    }
    let value = dec("0.10000000000000001");
    let same = Decimal::of(NumberRepr::Decimal(value)).map(Decimal::to_bid_le);
    assert_eq!(same, Some(value.to_bid_le()));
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
        assert_eq!(dec(text).to_bid_le(), dec(want).to_bid_le(), "{want}");
    }
    let negative_zero = dec("-0");
    assert_eq!(negative_zero, dec("0"));
    assert_eq!(hash_of(&negative_zero), hash_of(&dec("0")));
    assert_eq!(negative_zero.to_string(), "-0.0", "as the f64 -0.0 prints");
    let stored = exact(&negative_zero.into_inumber());
    assert_eq!(stored, Exact::Float((-0.0_f64).to_bits()));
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
fn into_inumber_stores_the_shortest_text_of_an_f64_as_that_f64() {
    #[rustfmt::skip]
    let cases: [(&str, Option<f64>); 26] = [
        ("0.1", Some(0.1)), ("0.10000000000000001", None), ("15.0", Some(15.0)), ("15", Some(15.0)),
        ("-2.5", Some(-2.5)), ("0", Some(0.0)), ("-0", Some(-0.0)),
        ("0.30000000000000004", Some(0.30000000000000004)), ("1.00000095367431640625", None),
        ("123456789012345678901234567.1", None), ("9007199254740992", Some(9007199254740992.0)),
        ("9007199254740993", None), ("18446744073709551616", None), ("100000000000000000000", Some(1e20)),
        ("1e23", Some(1e23)), ("99999999999999991611392", None),
        ("3.4028234663852886e38", Some(3.4028234663852886e38)), ("1.7976931348623157e308", Some(f64::MAX)),
        ("1.7976931348623158e308", None), ("1e400", None), ("1e-400", None), ("2e-324", None),
        ("5e-324", Some(5e-324)), ("1e-7000", Some(0.0)), ("-1e-7000", Some(-0.0)),
        ("0.1000000000000000000000000000000000001", Some(0.1)),
    ];
    for (input, float) in cases {
        let want = match float {
            Some(value) => Exact::Float(value.to_bits()),
            None => Exact::Decimal(dec(input).to_bid_le()),
        };

        assert_eq!(exact(&classified(input)), want, "classify({input})");
    }
    #[rustfmt::skip]
    let results = [
        (Decimal::of(NumberRepr::Int(5)), Some(5.0_f64)),
        (Decimal::of(NumberRepr::UInt(u64::MAX)), None),
    ];
    for (result, float) in results {
        let value = result.expect("finite");
        let want = float.map_or(Exact::Decimal(value.to_bid_le()), |f| {
            Exact::Float(f.to_bits())
        });

        assert_eq!(exact(&value.into_inumber()), want, "classify({value})");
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
fn text_round_trips_give_back_every_decimal_and_float() {
    let mut rng = StdRng::seed_from_u64(PROPERTY_SEED);
    #[rustfmt::skip]
    let mut decimals: Vec<Decimal> = ["0.10000000000000001", "1e400", "-1e-400", "2e-6176", MAX, "9007199254740993"]
        .into_iter().map(dec).collect();
    decimals.extend((0..3000).map(|_| random_decimal(&mut rng)));
    let mut floats = vec![
        0.0,
        -0.0,
        1e16,
        1e15,
        1e-5,
        1e-6,
        1e20,
        0.1,
        5e-324,
        f64::MAX,
    ];
    floats.push(-f64::MIN_POSITIVE);
    floats.extend((0..3000).map(|_| random_finite_f64(&mut rng)));
    for value in decimals {
        let text = value.to_string();
        assert_eq!(dec(&text).to_bid_le(), value.to_bid_le(), "{text}");
        // A stored scalar: its serialized text classifies back into the same number.
        let scalar = IValue::from(value.into_inumber());
        let written = crate::to_string(&scalar).expect("in-memory write");
        let number = scalar.as_number().expect("a number");
        assert_eq!(
            exact(&classified(&written)),
            exact(number),
            "classify({written})"
        );
        assert_eq!(serde_json::to_string(&scalar).expect("serializes"), written);
    }
    for float in floats {
        let value = Decimal::of(NumberRepr::Float(float)).expect("finite");
        let want = serde_json::to_string(&float).expect("a finite f64 serializes");

        assert_eq!(value.to_string(), want, "Decimal::of({float:e})");
        assert_eq!(value.to_f64_lossy().to_bits(), float.to_bits(), "{float:e}");
        assert_eq!(
            exact(&value.into_inumber()),
            Exact::Float(float.to_bits()),
            "{float:e}"
        );
        let written = crate::to_string(&IValue::from(float)).expect("in-memory write");
        assert_eq!(
            exact(&classified(&written)),
            Exact::Float(float.to_bits()),
            "{written}"
        );
    }
}

#[test]
fn from_bid_le_inverts_to_bid_le_and_refuses_what_no_finite_decimal_encodes() {
    let mut rng = StdRng::seed_from_u64(PROPERTY_SEED);
    #[rustfmt::skip]
    let mut decimals: Vec<Decimal> = ["0", "-0", "1e-6176", "-1e6144", MAX, NEG_MAX, "0.10000000000000001"]
        .into_iter().map(dec).collect();
    decimals.extend((0..3000).map(|_| random_decimal(&mut rng)));
    for value in decimals {
        let decoded = Decimal::from_bid_le(value.to_bid_le()).map(Decimal::to_bid_le);
        assert_eq!(decoded, Some(value.to_bid_le()), "{value}");
    }
    // Another encoder may leave trailing zeros in the coefficient: the cell decodes reduced.
    let decoded = Decimal::from_bid_le(bid(false, -1, 10)).map(Decimal::to_bid_le);
    assert_eq!(decoded, Some(bid(false, 0, 1)));

    for (cell, what) in refused_bid_cells() {
        assert_eq!(
            Decimal::from_bid_le(cell).map(Decimal::to_bid_le),
            None,
            "{what}"
        );
    }
}

#[test]
fn an_inumber_parses_a_json_number_and_classifies_it_as_a_parse_does() {
    #[rustfmt::skip]
    let cases = [
        ("1", "Int(1)"),
        ("-9223372036854775808", "Int(-9223372036854775808)"),
        ("18446744073709551615", "UInt(18446744073709551615)"),
        // The integer 0 would drop the sign.
        ("-0", "Float(-0.0)"),
        ("15.0", "Float(15.0)"),
        ("1e2", "Float(100.0)"),
        ("0.1", "Float(0.1)"),
        ("18446744073709551616", "Decimal(18446744073709551616.0)"),
        ("0.10000000000000001", "Decimal(0.10000000000000001)"),
    ];
    for (text, want) in cases {
        let number: INumber = text.parse().expect("a JSON number");
        assert_eq!(format!("{:?}", number.repr()), want, "{text}");
    }
}

#[test]
fn an_inumber_rejects_what_a_decimal_rejects() {
    let syntax = [
        "", "abc", " 1", "1 ", "+1", ".5", "1.", "01", "NaN", "Infinity", "1e",
    ];
    for text in syntax {
        let parsed = text.parse::<INumber>().map(|_| ());
        assert_eq!(parsed, Err(ParseDecimalError::SYNTAX), "{text:?}");
    }
    let parsed = "1e7000".parse::<INumber>().map(|_| ());
    assert_eq!(parsed, Err(ParseDecimalError::OUT_OF_RANGE));
}

#[test]
fn parsing_allocates_nothing_and_classifying_allocates_only_the_number() {
    let texts = [
        "0.10000000000000001",
        "123456789012345678901234567.1",
        "1e400",
        "0.1",
    ];
    let allocations = record_allocs(|| {
        for text in texts {
            std::hint::black_box(text.parse::<Decimal>().expect("a JSON number"));
        }
    });
    assert_eq!(allocations.num_allocs(), 0, "parse");

    let decimals = texts.map(dec);
    let allocations = record_allocs(|| {
        for decimal in decimals {
            std::hint::black_box(decimal.into_inumber());
        }
    });
    // Each number is one heap cell; the text work of classifying it allocates nothing.
    assert_eq!(allocations.num_allocs(), texts.len() as u64, "classify");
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

#[test]
fn comparisons_order_as_decnumber_and_to_f64_lossy_rounds_as_std() {
    let mut rng = StdRng::seed_from_u64(PROPERTY_SEED);
    for _ in 0..20_000 {
        let lhs = random_decimal(&mut rng);
        // Equal and nearby values too: the same value with fewer digits, its nearest f64.
        let rhs = match rng.gen_range(0..4) {
            0 => lhs,
            1 => lhs.to_integral(crate::IntegralMode::Floor),
            2 => Decimal::of(NumberRepr::Float(lhs.to_f64_lossy())).unwrap_or(lhs),
            _ => random_decimal(&mut rng),
        };
        let int: i64 = match rng.gen_range(0..3) {
            0 => lhs.to_f64_lossy() as i64,
            1 => rng.gen(),
            _ => rng.gen_range(-1000..1000),
        };
        let parts = lhs.parts();
        let sign = if parts.is_negative { "-" } else { "" };
        let exact_text = format!("{sign}{}e{}", parts.coefficient, parts.exponent);

        assert_eq!(
            Some(lhs.cmp(&rhs)),
            lhs.to_dec().partial_cmp(&rhs.to_dec()),
            "{lhs} vs {rhs}"
        );
        assert_eq!(
            Some(lhs.cmp_i64(int)),
            lhs.to_dec().partial_cmp(&::dec::Decimal128::from(int)),
            "{lhs} vs {int}"
        );
        assert_eq!(
            lhs.to_f64_lossy().to_bits(),
            exact_text
                .parse::<f64>()
                .expect("a float literal")
                .to_bits(),
            "{exact_text}"
        );
    }
}
