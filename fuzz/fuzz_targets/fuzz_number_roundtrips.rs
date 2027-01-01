#![no_main]

//! A number keeps its kind, bits and text through every way it is stored and read back: a clone,
//! both CBOR encoders, serde, and JSON text. In a plain array each element is the number its
//! literal parses to alone, and the array prints as its elements do. An FPHA array rounds by
//! design, so it is held to idempotence: storing what it reads back changes nothing.
//!
//! The arbitrary-input side of `src/roundtrip_tests.rs`; the skips follow its two ignored tests.

use arbitrary::Arbitrary;
use ijson::{
    FPHAConfig, FloatType, IValue, RecursionLimit, StreamDecoder, StreamEncoder,
    StreamEncoderConfig,
};
use ijson_fuzz::{identity, number_shaped};
use libfuzzer_sys::fuzz_target;

#[derive(Arbitrary, Debug)]
struct Input {
    literals: Vec<String>,
    fpha: u8,
}

fn parse(text: &str, fpha: Option<FPHAConfig>) -> Option<IValue> {
    ijson::parse_str(text, fpha, RecursionLimit::Default).ok()
}

fn print(value: &IValue) -> String {
    ijson::to_string(value).expect("writing to a String never fails")
}

/// Each element's kind and bits, or text if it is no number; a scalar is one element.
fn identities(value: &IValue) -> Vec<String> {
    let of = |item: &IValue| item.as_number().map_or_else(|| print(item), identity);
    match value.as_array() {
        Some(array) => array.iter().map(|item| of(&item.into_owned())).collect(),
        None => vec![of(value)],
    }
}

/// The value back from each store that keeps its cells: the CBOR bytes hold an array's type and
/// every cell's bits.
fn cell_stores(value: &IValue) -> [(&'static str, IValue); 3] {
    let mut encoder = StreamEncoder::new(StreamEncoderConfig {
        table_budget_bytes: 1 << 16,
    });
    let mut stream = Vec::new();
    encoder.encode_into(&mut stream, value);
    [
        ("clone", value.clone()),
        (
            "CBOR",
            ijson::decode(&ijson::encode(value)).expect("our own encoding decodes"),
        ),
        (
            "stream CBOR",
            StreamDecoder::new()
                .decode(&stream, true)
                .expect("our own encoding decodes"),
        ),
    ]
}

/// The value back from each store that keeps only its printed numbers, filed into tags anew.
fn text_stores(value: &IValue) -> [(&'static str, IValue); 2] {
    [
        (
            "to_value",
            ijson::to_value(value).expect("an IValue serializes"),
        ),
        (
            "text",
            parse(&print(value), None).expect("our own text parses"),
        ),
    ]
}

/// Whether `[literal]` prints another number than `literal` alone: the known narrowing bug.
fn is_changed_by_narrowing(literal: &str, alone: &IValue) -> bool {
    let array = parse(&format!("[{literal}]"), None).expect("an element alone parses");
    print(&array) != format!("[{}]", print(alone))
}

/// `value` reads back as `want` and prints as it does, from every store.
fn check_stores(value: &IValue, want: &[String]) {
    let text = print(value);
    assert_eq!(identities(value), want, "{text}");
    let cells = cell_stores(value);
    for (store, kept) in &cells {
        assert_eq!(ijson::encode(kept), ijson::encode(value), "{store}: {text}");
    }
    for (store, kept) in cells.iter().chain(&text_stores(value)) {
        assert_eq!(identities(kept), want, "{store}: {text}");
        assert_eq!(print(kept), text, "{store}");
    }
}

fn check_fpha(literals: &[String], fpha: u8) {
    let fp_type = match fpha % 5 {
        0 => FloatType::F16,
        1 => FloatType::BF16,
        2 => FloatType::F32,
        3 => FloatType::F64,
        _ => FloatType::Dec128,
    };
    let config = Some(FPHAConfig::new_with_type(fp_type));
    let Some(value) = parse(&format!("[{}]", literals.join(",")), config) else {
        return;
    };
    let text = print(&value);
    let reparsed = parse(&text, config).expect("our own text parses");
    // Not the encodings: a whole decimal prints with `.0`, a digit more than its cell may hold.
    assert_eq!(reparsed, value, "{fp_type:?} {text}");
    assert_eq!(print(&reparsed), text, "{fp_type:?}");
    for (store, kept) in cell_stores(&value) {
        assert_eq!(
            ijson::encode(&kept),
            ijson::encode(&value),
            "{store}: {fp_type:?} {text}"
        );
    }
    // A narrow float cell reads back as its widened f64, not as it prints: the known FPHA bug.
    if matches!(fp_type, FloatType::F64 | FloatType::Dec128) {
        let array = value.as_array().expect("an FPHA parse of an array");
        let elements: Vec<String> = array.iter().map(|item| print(&item.into_owned())).collect();
        assert_eq!(text, format!("[{}]", elements.join(",")), "{fp_type:?}");
    }
}

fuzz_target!(|input: Input| {
    let scalars: Vec<(String, IValue)> = input
        .literals
        .iter()
        .map(|literal| number_shaped(literal))
        .filter_map(|literal| parse(&literal, None).map(|value| (literal, value)))
        .collect();
    for (_, scalar) in &scalars {
        check_stores(scalar, &identities(scalar));
    }

    let elements: Vec<&(String, IValue)> = scalars
        .iter()
        .filter(|(literal, alone)| !is_changed_by_narrowing(literal, alone))
        .collect();
    let literals: Vec<&str> = elements
        .iter()
        .map(|(literal, _)| literal.as_str())
        .collect();
    let array = parse(&format!("[{}]", literals.join(",")), None).expect("valid elements");
    let want: Vec<String> = elements
        .iter()
        .flat_map(|(_, alone)| identities(alone))
        .collect();
    let alone_texts: Vec<String> = elements.iter().map(|(_, alone)| print(alone)).collect();
    assert_eq!(print(&array), format!("[{}]", alone_texts.join(",")));
    check_stores(&array, &want);

    let literals: Vec<String> = scalars.into_iter().map(|(literal, _)| literal).collect();
    check_fpha(&literals, input.fpha);
});
