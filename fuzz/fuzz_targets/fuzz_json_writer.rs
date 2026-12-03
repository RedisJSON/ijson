#![no_main]

//! Differential target: `ijson::to_vec` (and `write_json` with a pretty
//! formatter) must produce exactly the bytes serde_json produces for the same
//! `IValue`, on structured random documents and on arbitrary bytes that parse.

use arbitrary::{Arbitrary, Unstructured};
use arbitrary_json::ArbitraryValue;
use ijson::{FPHAConfig, FloatType, IValue, IValueDeserSeed};
use libfuzzer_sys::fuzz_target;
use serde::de::DeserializeSeed;
use serde::Serialize;

#[path = "../../tests/support/recording_formatter.rs"]
mod recording_formatter;

fn check(v: &IValue) {
    recording_formatter::check(v);
    let expected = serde_json::to_vec(v).unwrap();
    assert_eq!(
        ijson::to_vec(v).unwrap(),
        expected,
        "compact output differs"
    );

    let mut got = Vec::new();
    ijson::write_json(
        &mut got,
        &mut serde_json::ser::PrettyFormatter::with_indent(b"\t"),
        v,
    )
    .unwrap();
    let mut want = Vec::new();
    v.serialize(&mut serde_json::Serializer::with_formatter(
        &mut want,
        serde_json::ser::PrettyFormatter::with_indent(b"\t"),
    ))
    .unwrap();
    assert_eq!(got, want, "pretty output differs");
}

fn parse_all_ways(text: &str) {
    let mut de = serde_json::Deserializer::from_str(text);
    if let Ok(v) = IValueDeserSeed::new(None).deserialize_compact_objects(&mut de) {
        check(&v);
    }
    for t in [
        FloatType::F16,
        FloatType::BF16,
        FloatType::F32,
        FloatType::F64,
    ] {
        let mut de = serde_json::Deserializer::from_str(text);
        if let Ok(v) = IValueDeserSeed::new(Some(FPHAConfig::new_with_type(t))).deserialize(&mut de)
        {
            check(&v);
        }
    }
}

fuzz_target!(|data: &[u8]| {
    // Raw input: whatever parses (control characters, escapes, unicode, numbers).
    if let Ok(text) = std::str::from_utf8(data) {
        parse_all_ways(text);
    }
    // Structured input: a random document.
    let mut u = Unstructured::new(data);
    if let Ok(value) = ArbitraryValue::arbitrary(&mut u) {
        parse_all_ways(&value.to_string());
    }
});
