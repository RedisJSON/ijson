#![no_main]

//! `parse_str` never panics, and stores each number literal as `INumber::from_str` reads it:
//! the scanner that hands serde_json's visitor the literal text must stay in step with it. An
//! unrelated literal beyond the f64 range, which makes `parse_str` parse again, changes no FPHA
//! array.

use arbitrary::Arbitrary;
use ijson::{parse_str, FPHAConfig, FloatType, INumber, IValue, NumberRepr, RecursionLimit};
use libfuzzer_sys::fuzz_target;

#[derive(Arbitrary, Debug)]
struct Input {
    raw: String,
    leaves: Vec<Leaf>,
    fpha: u8,
}

/// One `{"<key>": <literal>}` object, then `"<key>"` as a string: both may hold digits.
#[derive(Arbitrary, Debug)]
struct Leaf {
    key: String,
    literal: String,
}

fn number_shaped(text: &str) -> String {
    text.chars()
        .filter(|c| "0123456789+-.eE".contains(*c))
        .collect()
}

/// The stored kind and bits, which `==` (`1 == 1.0`) does not compare and `Debug` does not show
/// for a zero's sign.
fn identity(number: &INumber) -> String {
    match number.repr() {
        NumberRepr::Int(value) => format!("int {value}"),
        NumberRepr::UInt(value) => format!("uint {value}"),
        NumberRepr::Float(value) => format!("f64 {:#018x}", value.to_bits()),
        NumberRepr::Decimal(value) => format!("decimal {:?}", value.to_bid_le()),
        other => format!("{other:?}"),
    }
}

fn check_literals(leaves: &[Leaf], literals: &[String]) {
    let objects: Vec<String> = leaves
        .iter()
        .zip(literals)
        .map(|(leaf, literal)| {
            let key = serde_json::to_string(&leaf.key).expect("a string serializes");
            format!("{{{key}: {literal}}}, {key}")
        })
        .collect();
    let text = format!("[{}]", objects.join(","));
    let wants: Vec<Option<INumber>> = literals
        .iter()
        .map(|literal| literal.parse().ok())
        .collect();

    let parsed = parse_str(&text, None, RecursionLimit::Default);

    let Ok(parsed) = parsed else {
        assert!(
            wants.iter().any(Option::is_none),
            "every literal is valid: {text}"
        );
        return;
    };
    let array = parsed.as_array().expect("an array");
    for ((object, leaf), want) in array.iter().step_by(2).zip(leaves).zip(&wants) {
        let want = want.as_ref().expect("parse_str accepted the literal");
        let got = object
            .as_object()
            .and_then(|object| object.get(leaf.key.as_str()))
            .and_then(IValue::as_number)
            .expect("the leaf holds its number");
        assert_eq!(identity(got), identity(want), "{text}");
    }
}

fn check_fpha_sibling(literals: &[String], fpha: u8) {
    let fpha_type = match fpha % 5 {
        0 => FloatType::F16,
        1 => FloatType::BF16,
        2 => FloatType::F32,
        3 => FloatType::F64,
        _ => FloatType::Dec128,
    };
    let config = Some(FPHAConfig::new_with_type(fpha_type));
    let array = format!("[{}]", literals.join(","));
    let alone = parse_str(
        &format!(r#"{{"v":{array}}}"#),
        config,
        RecursionLimit::Default,
    );
    let with_sibling = parse_str(
        &format!(r#"{{"v":{array},"z":1e400}}"#),
        config,
        RecursionLimit::Default,
    );

    match (alone, with_sibling) {
        // The CBOR bytes hold the array's type and every cell's bits.
        (Ok(alone), Ok(with_sibling)) => assert_eq!(
            ijson::encode(&with_sibling["v"]),
            ijson::encode(&alone["v"]),
            "{fpha_type:?} {array}"
        ),
        (Err(_), Err(_)) => {}
        (alone, with_sibling) => panic!(
            "{fpha_type:?} {array}: alone {:?}, with a sibling {:?}",
            alone.map(|_| ()),
            with_sibling.map(|_| ())
        ),
    }
}

fuzz_target!(|input: Input| {
    let _ = parse_str(&input.raw, None, RecursionLimit::Default);

    let literals: Vec<String> = input
        .leaves
        .iter()
        .map(|leaf| number_shaped(&leaf.literal))
        .collect();
    check_literals(&input.leaves, &literals);
    check_fpha_sibling(&literals, input.fpha);
});
