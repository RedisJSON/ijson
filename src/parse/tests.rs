use super::*;
use crate::array::ArrayTag;
use crate::test_support::{exponent_text, random_decimal, random_finite_f64, PROPERTY_SEED};
use crate::{Decimal, FloatType};
use rand::rngs::StdRng;
use rand::SeedableRng;

fn parse(text: &str) -> IValue {
    parse_str(text, None, RecursionLimit::Default).expect("valid JSON")
}

fn parse_fpha(text: &str, fpha_type: FloatType) -> Result<IValue, Error> {
    parse_str(
        text,
        Some(FPHAConfig::new_with_type(fpha_type)),
        RecursionLimit::Default,
    )
}

/// What `IValueDeserSeed::deserialize_compact_objects` reads, the parse before `parse_str`.
fn parse_with_serde_numbers(text: &str) -> Result<IValue, Error> {
    let mut deserializer = Deserializer::from_str(text);
    let value = IValueDeserSeed::new(None).deserialize_compact_objects(&mut deserializer)?;
    deserializer.end()?;
    Ok(value)
}

fn repr(value: &IValue) -> String {
    format!("{:?}", value.as_number().expect("a number").repr())
}

/// The repr of `text` parsed alone into an [`INumber`].
fn repr_of(text: &str) -> String {
    let number: INumber = text.parse().expect("a number in range");
    format!("{:?}", number.repr())
}

fn array_tag(value: &IValue) -> ArrayTag {
    value.as_array().expect("an array").as_slice().type_tag()
}

#[test]
fn a_number_is_classified_as_its_text_parses_into_an_inumber() {
    let texts = [
        "0",
        "-0",
        "0.0",
        "-0.0e5",
        "1",
        "-1",
        "15.0",
        "1e2",
        "1.5",
        "0.1",
        "0.10000000000000001",
        "1.0000000000000001",
        "123456789012345678901234567.1",
        "1.2345678901234567890123456789012345678",
        "18446744073709551615",
        "18446744073709551616",
        "-9223372036854775808",
        "-9223372036854775809",
        "100000000000000000000",
        "1.7976931348623157e308",
        "2.2250738585072014e-308",
        "5e-324",
        "4.9406564584124654e-324",
        "1e-320",
        "1e-400",
        "1e400",
        "-1.5e400",
        "9.999999999999999999999999999999999e6144",
        "1e-7000",
    ];
    for text in texts {
        let got = parse(text);

        assert_eq!(repr(&got), repr_of(text), "{text}");
    }
}

#[test]
fn random_literals_are_classified_as_their_text_parses_into_an_inumber() {
    let mut rng = StdRng::seed_from_u64(PROPERTY_SEED);
    for _ in 0..3000 {
        let value = random_finite_f64(&mut rng);
        let texts = [
            value.to_string(),
            format!("{value:e}"),
            format!("{value:.15e}"),
            format!("{value:.16e}"),
            format!("{value:.20e}"),
            random_decimal(&mut rng).to_string(),
        ];
        for text in texts {
            let got = parse(&text);

            assert_eq!(repr(&got), repr_of(&text), "{text}");
        }
    }
}

#[test]
fn numbers_keep_their_order_around_strings_keys_and_ints() {
    let text = r#"{"1.5": "2.5 \"3\" \\", "a": [1, -2, "4", 0.10000000000000001, true, null,
        {"b": 18446744073709551616, "c": [1e400, 7]}], "d": 1.0000000000000001, "e": 0.5}"#;

    let got = parse(text);

    let a = got["a"].as_array().expect("an array");
    assert_eq!(repr(&a[0]), repr_of("1"));
    assert_eq!(repr(&a[1]), repr_of("-2"));
    assert_eq!(a[2], IValue::from("4"));
    assert_eq!(repr(&a[3]), repr_of("0.10000000000000001"));
    assert_eq!(repr(&a[6]["b"]), repr_of("18446744073709551616"));
    assert_eq!(repr(&a[6]["c"][0]), repr_of("1e400"));
    assert_eq!(repr(&a[6]["c"][1]), repr_of("7"));
    assert_eq!(repr(&got["d"]), repr_of("1.0000000000000001"));
    assert_eq!(repr(&got["e"]), repr_of("0.5"));
    assert!(
        a[3].as_number().is_some_and(INumber::is_decimal),
        "17 digits a double changes"
    );
    assert_eq!(got["1.5"], IValue::from(r#"2.5 "3" \"#));
}

#[test]
fn numbers_keep_their_order_when_a_literal_is_beyond_f64() {
    let text = r#"{"1e400": "1e400", "a": [1e400, "x\"9", 2, "y", 0.10000000000000001, -2e400]}"#;

    let got = parse(text);

    let a = got["a"].as_array().expect("an array");
    assert_eq!(repr(&a[0]), repr_of("1e400"));
    assert_eq!(a[1], IValue::from("x\"9"));
    assert_eq!(repr(&a[2]), repr_of("2"));
    assert_eq!(repr(&a[4]), repr_of("0.10000000000000001"));
    assert_eq!(repr(&a[5]), repr_of("-2e400"));
    assert_eq!(got["1e400"], IValue::from("1e400"));
}

#[test]
fn a_document_without_decimals_parses_as_serde_numbers_do() {
    let text = r#"{"ints": [1, 2, 300000], "floats": [0.5, 1.25, -3.75e10, 0.1],
        "mixed": [1, 2.5, "x", {"y": 1e-5}], "big": 18446744073709551615, "neg": -0}"#;

    let got = parse(text);

    let want = parse_with_serde_numbers(text).expect("valid JSON");
    assert_eq!(got, want);
    assert_eq!(array_tag(&got["ints"]), array_tag(&want["ints"]));
    assert_eq!(array_tag(&got["floats"]), array_tag(&want["floats"]));
    assert_eq!(repr(&got["neg"]), "Float(-0.0)");
}

#[test]
fn a_float_array_with_a_decimal_is_a_dec128_array() {
    let got = parse("[0.5, 0.10000000000000001, 2.5]");

    assert_eq!(array_tag(&got), ArrayTag::Dec128);
    let items: Vec<IValue> = got
        .as_array()
        .expect("an array")
        .iter()
        .map(IValue::from)
        .collect();
    assert_eq!(repr(&items[1]), "Decimal(0.10000000000000001)");
    assert_eq!(repr(&items[2]), "Float(2.5)");
}

#[test]
fn errors_are_serde_jsons() {
    let texts = [
        "",
        "[1, 2",
        "[1 2]",
        "01",
        "1.",
        "[1e400, x]",
        "[1e400, 01]",
        "1e7000",
        "[1e400, 1e7000]",
        "[999999999999999999999999999999999999e99999999999999999999]",
        "{\"a\": 1e400",
        "[1] x",
        // A literal that runs into more literal bytes, on each classification path.
        "[0.10000000000000001-2]",
        "0.10000000000000001-2",
        "{\"a\": 0.10000000000000001+1}",
        "[123456789012345678901234567890.5-1]",
        "[1e400, 0.10000000000000001.5]",
    ];
    for text in texts {
        let want = parse_with_serde_numbers(text).expect_err("invalid or out of range");

        let got = parse_str(text, None, RecursionLimit::Default).expect_err("an error");

        assert_eq!(got.to_string(), want.to_string(), "{text}");
    }
}

#[test]
fn the_recursion_limit_is_serde_jsons_unless_disabled() {
    let deep = format!("{}1.5{}", "[".repeat(200), "]".repeat(200));

    let limited = parse_str(&deep, None, RecursionLimit::Default);
    let unlimited = parse_str(&deep, None, RecursionLimit::Disabled);

    assert!(
        limited.is_err_and(|e| e.to_string().starts_with("recursion limit exceeded")),
        "200 nested arrays pass serde_json's limit of 128"
    );
    assert!(unlimited.is_ok(), "no limit when disabled");
}

#[test]
fn an_fpha_float_array_rounds_every_element_to_its_type() {
    let got = parse_fpha("[0.10000000000000001, 1.5, 2]", FloatType::F32).expect("in range");

    let want = [0.1_f32, 1.5, 2.0];
    assert_eq!(array_tag(&got), ArrayTag::F32);
    let cells = got.as_array().expect("an array").as_slice_of::<f32>();
    assert_eq!(cells, Some(&want[..]));
}

#[test]
fn an_fpha_float_array_still_rejects_a_literal_beyond_its_type() {
    let text = "[1.5, 1e400]";
    let want = parse_with_serde_numbers(text).expect_err("out of range");

    let got = parse_fpha(text, FloatType::F64).expect_err("out of range");

    assert_eq!(got.to_string(), want.to_string());
}

#[test]
fn an_fpha_dec128_array_stores_each_literal_exactly() {
    let got = parse_fpha("[0.1, 41208047024.702700, 2, 1e400]", FloatType::Dec128)
        .expect("in decimal128 range");

    assert_eq!(array_tag(&got), ArrayTag::Dec128);
    let cells = got.as_array().expect("an array").as_slice_of::<Decimal>();
    let want = ["0.1", "41208047024.7027", "2.0", &exponent_text("1e+400")];
    let got: Vec<String> = cells
        .expect("decimal cells")
        .iter()
        .map(ToString::to_string)
        .collect();
    assert_eq!(got, want);
}

#[test]
fn an_unrelated_literal_beyond_f64_leaves_fpha_elements_as_they_were() {
    let cases = [
        (FloatType::F64, "[1.000000000000000111022302462515654045]"),
        (FloatType::F32, "[0.10000000000000001, 1.5, 0]"),
        (FloatType::F32, "[null, 0.10000000000000001]"),
        (FloatType::F64, "[\"x\", 0.10000000000000001, 1e400]"),
    ];
    for (fpha_type, array) in cases {
        let alone = parse_fpha(&format!(r#"{{"v":{array}}}"#), fpha_type).expect("in range");
        let with_sibling =
            parse_fpha(&format!(r#"{{"v":{array},"z":1e400}}"#), fpha_type).expect("in range");

        let (alone, with_sibling) = (&alone["v"], &with_sibling["v"]);
        assert_eq!(array_tag(with_sibling), array_tag(alone), "{array}");
        assert_eq!(
            crate::to_string(with_sibling).expect("in memory"),
            crate::to_string(alone).expect("in memory"),
            "{array}"
        );
    }
}

#[test]
fn a_number_after_a_non_number_in_an_fpha_float_array_keeps_its_literal() {
    for fpha_type in [
        FloatType::F16,
        FloatType::BF16,
        FloatType::F32,
        FloatType::F64,
    ] {
        for (text, want) in [
            ("[null, 0.10000000000000001]", "[null,0.10000000000000001]"),
            (
                "[null, 0.10000000000000001, 1e400]",
                "[null,0.10000000000000001,1e+400]",
            ),
        ] {
            let got = parse_fpha(text, fpha_type).expect("in range");

            assert_eq!(
                array_tag(&got),
                ArrayTag::Heterogeneous,
                "{fpha_type:?} {text}"
            );
            assert_eq!(
                crate::to_string(&got).expect("in memory"),
                exponent_text(want),
                "{fpha_type:?} {text}"
            );
        }
    }
}

#[test]
fn an_fpha_float_array_element_rounds_once_from_its_literal() {
    // Above the midpoint of 1 and the next f64 by less than 34 digits show: rounded to 34 digits
    // first, it would fall to 1.
    let text = r#"{"v":[1.000000000000000111022302462515654045],"z":1e400}"#;

    let got = parse_fpha(text, FloatType::F64).expect("in range");

    let cells = got["v"].as_array().expect("an array").as_slice_of::<f64>();
    assert_eq!(cells, Some(&[1.0000000000000002][..]));
}

#[test]
fn significant_digits_count_from_the_first_to_the_last_non_zero_digit() {
    let cases = [
        ("0", 0),
        ("-0.000e5", 0),
        ("100", 1),
        ("-0.0120e3", 2),
        ("10.01", 4),
        ("1.0001E-7", 5),
        ("12.34e5", 4),
        ("0.10000000000000001", 17),
        ("123456789012345678901234567890.5", 31),
    ];
    for (text, want) in cases {
        assert_eq!(significant_digits(text), want, "{text}");
    }
}

#[test]
fn a_long_literal_that_underflows_to_zero_is_an_f64_zero() {
    assert_eq!(repr(&parse("1.23456789012345678901e-7000")), "Float(0.0)");
    assert_eq!(repr(&parse("-1.23456789012345678901e-7000")), "Float(-0.0)");
}
