use crate::array::{ArraySliceRef, ArrayTag, FloatType};
use crate::test_support::documents_with_decimals;
use crate::test_support::{classified, decimal_value, exponent_text};
use crate::{FPHAConfig, IArray, INumber, IValue, IValueDeserSeed, NumberRepr};
use serde_json::value::RawValue;
use std::collections::BTreeMap;

#[test]
fn test_f32_array_serialization_preserves_short_representation() {
    let mut arr = IArray::new();
    arr.push_with_fp_type(IValue::from(0.3), FloatType::F32)
        .unwrap();
    assert!(matches!(arr.as_slice(), ArraySliceRef::F32(_)));

    let json = serde_json::to_string(&arr).unwrap();
    assert_eq!(
        json, "[0.3]",
        "F32 array should serialize 0.3 as '0.3', not with extra f64 precision digits"
    );
}

#[test]
fn test_f64_array_serialization_preserves_short_representation() {
    let mut arr = IArray::new();
    arr.push_with_fp_type(IValue::from(0.3), FloatType::F64)
        .unwrap();
    assert!(matches!(arr.as_slice(), ArraySliceRef::F64(_)));

    let json = serde_json::to_string(&arr).unwrap();
    assert_eq!(json, "[0.3]");
}

#[test]
fn test_f16_array_serialization_preserves_short_representation() {
    let mut arr = IArray::new();
    arr.push_with_fp_type(IValue::from(1.5), FloatType::F16)
        .unwrap();
    assert_eq!(serde_json::to_string(&arr).unwrap(), "[1.5]");

    let mut arr2 = IArray::new();
    arr2.push_with_fp_type(IValue::from(0.3), FloatType::F16)
        .unwrap();
    assert_eq!(
        serde_json::to_string(&arr2).unwrap(),
        "[0.3]",
        "F16 array should serialize 0.3 as '0.3', not '0.30004883' or '0.300048828125'"
    );
}

#[test]
fn test_bf16_array_serialization_preserves_short_representation() {
    let mut arr = IArray::new();
    arr.push_with_fp_type(IValue::from(1.5), FloatType::BF16)
        .unwrap();
    assert_eq!(serde_json::to_string(&arr).unwrap(), "[1.5]");

    let mut arr2 = IArray::new();
    arr2.push_with_fp_type(IValue::from(0.3), FloatType::BF16)
        .unwrap();
    assert_eq!(
        serde_json::to_string(&arr2).unwrap(),
        "[0.3]",
        "BF16 array should serialize 0.3 as '0.3'"
    );
}

#[test]
fn test_typed_float_array_serialization_roundtrip() {
    let input = "[0.3,0.1,0.7,1.0,2.5,100.0]";
    let fp_types = [
        FloatType::F16,
        FloatType::BF16,
        FloatType::F32,
        FloatType::F64,
    ];

    let jsons: Vec<String> = fp_types
        .iter()
        .map(|&fp_type| {
            let seed = IValueDeserSeed::new(Some(FPHAConfig::new_with_type(fp_type)));
            let mut de = serde_json::Deserializer::from_str(input);
            let arr = serde::de::DeserializeSeed::deserialize(seed, &mut de)
                .unwrap()
                .into_array()
                .unwrap();
            let json_out = serde_json::to_string(&arr).unwrap();
            assert_eq!(
                json_out, input,
                "{fp_type} round-trip should preserve the original JSON string"
            );
            json_out
        })
        .collect();

    for pair in jsons.windows(2) {
        assert_eq!(
            pair[0], pair[1],
            "all float types should produce identical JSON"
        );
    }
}

#[test]
fn test_f16_precision_loss_produces_different_but_short_representation() {
    // Values with more significant digits than f16 can represent (~3.3 digits).
    // The stored f16 value differs from the original, so the serialized string
    // must differ too — but it should still be the shortest string that
    // round-trips through f16.
    let cases: &[(&str, &str)] = &[
        ("3.14159", "3.14"), // pi truncated: f16 stores 3.140625
        ("42.42", "42.4"),   // f16 stores 42.40625
        ("12.345", "12.34"), // f16 stores 12.34375
        ("0.5678", "0.568"), // f16 stores 0.56787109375
    ];

    for &(input, expected_f16) in cases {
        let json_input = format!("[{input}]");

        let f16_arr: IArray = {
            let seed = IValueDeserSeed::new(Some(FPHAConfig::new_with_type(FloatType::F16)));
            let mut de = serde_json::Deserializer::from_str(&json_input);
            serde::de::DeserializeSeed::deserialize(seed, &mut de)
                .unwrap()
                .into_array()
                .unwrap()
        };
        let f16_json = serde_json::to_string(&f16_arr).unwrap();
        assert_eq!(
            f16_json,
            format!("[{expected_f16}]"),
            "F16 of {input}: should serialize as shortest f16 representation"
        );

        // Same values through F32 should preserve the original (enough precision)
        let f32_arr: IArray = {
            let seed = IValueDeserSeed::new(Some(FPHAConfig::new_with_type(FloatType::F32)));
            let mut de = serde_json::Deserializer::from_str(&json_input);
            serde::de::DeserializeSeed::deserialize(seed, &mut de)
                .unwrap()
                .into_array()
                .unwrap()
        };
        let f32_json = serde_json::to_string(&f32_arr).unwrap();
        assert_eq!(
            f32_json, json_input,
            "F32 of {input}: should preserve the original representation"
        );
    }
}

#[test]
fn test_negative_float_array_serialization() {
    let input = "[-0.3,-0.1,-1.0,-2.5,-100.0]";
    let fp_types = [
        FloatType::F16,
        FloatType::BF16,
        FloatType::F32,
        FloatType::F64,
    ];

    for &fp_type in &fp_types {
        let seed = IValueDeserSeed::new(Some(FPHAConfig::new_with_type(fp_type)));
        let mut de = serde_json::Deserializer::from_str(input);
        let arr = serde::de::DeserializeSeed::deserialize(seed, &mut de)
            .unwrap()
            .into_array()
            .unwrap();
        let json_out = serde_json::to_string(&arr).unwrap();
        assert_eq!(
            json_out, input,
            "{fp_type} negative round-trip should preserve the original JSON string"
        );
    }
}

#[test]
fn test_negative_f16_precision_loss_produces_short_representation() {
    let cases: &[(&str, &str)] = &[
        ("-3.14159", "-3.14"),
        ("-42.42", "-42.4"),
        ("-0.5678", "-0.568"),
    ];

    for &(input, expected_f16) in cases {
        let json_input = format!("[{input}]");
        let seed = IValueDeserSeed::new(Some(FPHAConfig::new_with_type(FloatType::F16)));
        let mut de = serde_json::Deserializer::from_str(&json_input);
        let arr = serde::de::DeserializeSeed::deserialize(seed, &mut de)
            .unwrap()
            .into_array()
            .unwrap();
        let json_out = serde_json::to_string(&arr).unwrap();
        assert_eq!(
            json_out,
            format!("[{expected_f16}]"),
            "F16 of {input}: negative should serialize as shortest f16 representation"
        );
    }
}

#[mockalloc::test]
fn to_value_gives_back_documents_with_decimals_and_keeps_a_decimal_scalar_a_decimal() {
    for (value, template) in documents_with_decimals() {
        let converted = crate::to_value(&value).expect("to_value accepts decimals");

        assert_eq!(converted, value, "to_value changed {template}");
        assert_eq!(
            crate::to_string(&converted).expect("in memory"),
            exponent_text(template)
        );
    }
    let scalar = crate::to_value(decimal_value("0.10000000000000001")).expect("to_value");
    assert!(
        scalar.as_number().is_some_and(INumber::is_decimal),
        "{scalar:?}"
    );
}

#[mockalloc::test]
fn to_value_of_decimal_numbers_builds_dec128_within_capacity_or_unpacks_on_an_int() {
    let first = || classified("0.10000000000000001");
    let cases: [(Vec<INumber>, ArrayTag); 3] = [
        (vec![first()], ArrayTag::Dec128),
        (
            vec![
                first(),
                INumber::try_from(0.5).expect("finite"),
                classified("1e400"),
            ],
            ArrayTag::Dec128,
        ),
        (
            vec![first(), INumber::from(2), INumber::from(3)],
            ArrayTag::Heterogeneous,
        ),
    ];
    for (numbers, want_tag) in cases {
        let converted = crate::to_value(&numbers).expect("to_value accepts decimals");
        let array = converted.as_array().expect("a Vec converts to an array");

        assert_eq!(array.as_slice().type_tag(), want_tag, "{converted:?}");
        assert_eq!(array.len() as usize, numbers.len());
        assert!(
            array.len() <= array.capacity(),
            "len {} > capacity {}",
            array.len(),
            array.capacity()
        );
        assert_eq!(
            crate::to_string(&converted).expect("in memory"),
            serde_json::to_string(&numbers).expect("serializes"),
            "every cell keeps its value"
        );
    }
}

fn to_value_of_raw(text: &str) -> IValue {
    let raw = RawValue::from_string(text.to_owned()).expect("valid JSON");
    crate::to_value(&*raw).expect("to_value accepts a RawValue")
}

#[test]
fn to_value_of_raw_negative_zero_keeps_its_sign_like_a_parse() {
    let parsed: IValue = serde_json::from_str("-0").expect("valid JSON");
    let raw = to_value_of_raw("-0");

    let sign = |value: &IValue| {
        value
            .as_number()
            .and_then(INumber::to_f64)
            .map(f64::is_sign_negative)
    };
    assert!(matches!(
        raw.as_number().map(INumber::repr),
        Some(NumberRepr::Float(_))
    ));
    assert_eq!(sign(&raw), sign(&parsed));
    assert_eq!(sign(&raw), Some(true));
}

#[test]
fn to_value_of_raw_number_text_reads_ints_as_ints_and_classifies_the_rest() {
    let repr = |text| to_value_of_raw(text).as_number().expect("a number").repr();
    assert!(matches!(repr("1"), NumberRepr::Int(1)));
    assert!(matches!(repr("-1"), NumberRepr::Int(-1)));
    assert!(matches!(
        repr("18446744073709551615"),
        NumberRepr::UInt(u64::MAX)
    ));
    assert!(
        matches!(repr("1.0"), NumberRepr::Float(v) if v == 1.0),
        "the shortest text of 1.0"
    );
    assert!(
        matches!(repr("1E2"), NumberRepr::Float(v) if v == 100.0),
        "float-shaped"
    );
    let decimals = [
        ("0.10000000000000001", "0.10000000000000001"),
        ("1e400", "1e+400"),
        ("18446744073709551616", "18446744073709551616.0"),
    ];
    for (text, template) in decimals {
        let converted = to_value_of_raw(text);

        assert_eq!(converted, decimal_value(text), "{text}");
        assert_eq!(
            crate::to_string(&converted).expect("in memory"),
            exponent_text(template)
        );
    }
    let document: IValue = serde_json::from_str(r#"{"a":1}"#).expect("valid JSON");
    assert_eq!(to_value_of_raw(r#"{"a":1}"#), document);
    assert_eq!(
        to_value_of_raw(r#"{"a":0.10000000000000001}"#),
        crate::ijson!({"a": (decimal_value("0.10000000000000001"))}),
        "a document keeps its decimals too"
    );

    let raw = RawValue::from_string("0.10000000000000001".to_owned()).expect("valid JSON");
    let map: BTreeMap<&str, Box<RawValue>> = BTreeMap::from([("n", raw)]);
    let converted = crate::to_value(&map).expect("to_value accepts a RawValue member");
    assert_eq!(
        converted,
        crate::ijson!({"n": (decimal_value("0.10000000000000001"))})
    );
}
