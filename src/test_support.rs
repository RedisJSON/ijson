//! Helpers shared by the unit tests of several modules.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use rand::rngs::StdRng;
use rand::Rng;

use crate::array::ArraySliceRef;
use crate::{Decimal, INumber, IValue, NumberRepr};

pub(crate) const MAX: &str = "9.999999999999999999999999999999999e6144";
pub(crate) const NEG_MAX: &str = "-9.999999999999999999999999999999999e6144";
pub(crate) const PROPERTY_SEED: u64 = 0x5EED_DEC1_28AB_CDEF;

/// The BID encoding of `[-]coefficient * 10^q` as little-endian bytes: the sign in bit 127,
/// q + 6176 in bits 126..113, the coefficient (below 2^113) in bits 112..0.
pub(crate) fn bid(is_negative: bool, q: i32, coefficient: u128) -> [u8; 16] {
    let biased = u128::try_from(q + 6176).expect("q is in -6176..=6111");
    ((u128::from(is_negative) << 127) | (biased << 113) | coefficient).to_le_bytes()
}

/// 16-byte cells no finite decimal128 encodes, with what each one is.
pub(crate) fn refused_bid_cells() -> [([u8; 16], &'static str); 7] {
    let top_byte = |byte: u8| (u128::from(byte) << 120).to_le_bytes();
    [
        (top_byte(0x78), "+infinity"),
        (top_byte(0xF8), "-infinity"),
        (top_byte(0x7C), "quiet NaN"),
        (top_byte(0x7E), "signalling NaN"),
        // The exponent field starts 11 but the cell is no infinity or NaN.
        (top_byte(0x60), "large-coefficient form"),
        (bid(false, 0, 10u128.pow(34)), "a coefficient of 10^34"),
        (bid(true, 0, (1 << 113) - 1), "a coefficient of 2^113 - 1"),
    ]
}

pub(crate) fn dec(text: &str) -> Decimal {
    text.parse().expect("a JSON number in range")
}

/// A number as a stored scalar holds it: parsed, then classified.
pub(crate) fn classified(text: &str) -> INumber {
    dec(text).into_inumber()
}

/// A decimal-class scalar (not the shortest text of any f64) as an `IValue`.
pub(crate) fn decimal_value(text: &str) -> IValue {
    let number = classified(text);
    assert!(number.is_decimal(), "{text} classifies as {number:?}");
    number.into()
}

/// `template` with each `e+` spelled as the linked serde_json spells a positive f64 exponent
/// (1.0.146 writes `1e16`, 1.0.149 `1e+16`); a decimal follows the same binary.
pub(crate) fn exponent_text(template: &str) -> String {
    let f64_text = serde_json::to_string(&1e16_f64).expect("a finite f64 serializes");
    template.replace("e+", if f64_text.contains('+') { "e+" } else { "e" })
}

pub(crate) fn hash_of<T: Hash + ?Sized>(value: &T) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

/// The kind and bits of a number: a float by its bits (sign of zero included), a decimal by
/// its BID encoding (reduced form included).
#[derive(Debug, PartialEq)]
pub(crate) enum Exact {
    Int(i64),
    UInt(u64),
    Float(u64),
    Decimal([u8; 16]),
}

pub(crate) fn exact(number: &INumber) -> Exact {
    match number.repr() {
        NumberRepr::Int(v) => Exact::Int(v),
        NumberRepr::UInt(v) => Exact::UInt(v),
        NumberRepr::Float(v) => Exact::Float(v.to_bits()),
        NumberRepr::Decimal(d) => Exact::Decimal(d.to_bid_le()),
    }
}

pub(crate) fn random_finite_f64(rng: &mut StdRng) -> f64 {
    match rng.gen_range(0..4) {
        0 => loop {
            let value = f64::from_bits(rng.gen());
            if value.is_finite() {
                break value;
            }
        },
        1 => rng.gen_range(-1e6..1e6),
        2 => f64::from(rng.gen_range(-2000_i32..2000)) * 0.5,
        _ => rng.gen::<f64>() * 10f64.powi(rng.gen_range(-30..30)),
    }
}

/// A decimal of 1 to 34 digits, which parses without rounding.
pub(crate) fn random_decimal(rng: &mut StdRng) -> Decimal {
    let sign = if rng.gen_bool(0.5) { "-" } else { "" };
    let mut digits = rng.gen_range(1..10_u8).to_string();
    for _ in 1..rng.gen_range(1..=34) {
        digits.push(char::from(b'0' + rng.gen_range(0..10_u8)));
    }
    let exponent: i32 = if rng.gen_bool(0.9) {
        rng.gen_range(-40..40)
    } else {
        rng.gen_range(-6176..=6111)
    };
    dec(&format!("{sign}{digits}e{exponent}"))
}

/// Documents holding decimals, with their compact text (`e+` spelled by `exponent_text`).
pub(crate) fn documents_with_decimals() -> Vec<(IValue, &'static str)> {
    let dec128 = crate::ijson!([
        (decimal_value("0.10000000000000001")),
        (decimal_value("1e400")),
        0.5,
        1e15,
        1e16,
        1e-6
    ]);
    let cells = dec128.as_array().expect("an array").as_slice();
    assert!(matches!(cells, ArraySliceRef::Dec128(_)), "{dec128:?}");
    vec![
        (decimal_value("0.10000000000000001"), "0.10000000000000001"),
        (
            crate::ijson!([
                "x",
                (decimal_value("0.10000000000000001")),
                1,
                0.5,
                null,
                true,
                (decimal_value("1e400")),
                (decimal_value("-123456789012345678901234567.1"))
            ]),
            r#"["x",0.10000000000000001,1,0.5,null,true,1e+400,-123456789012345678901234567.1]"#,
        ),
        (
            crate::ijson!({
                "a": {"b": ["x", (decimal_value("0.10000000000000001"))], "c": (decimal_value("1e400"))},
                "d": [(decimal_value("18446744073709551616")), 0.5], "e": 1.5, "f": "s"
            }),
            r#"{"a":{"b":["x",0.10000000000000001],"c":1e+400},"d":[18446744073709551616.0,0.5],"e":1.5,"f":"s"}"#,
        ),
        (
            dec128,
            "[0.10000000000000001,1e+400,0.5,1000000000000000.0,1e+16,1e-6]",
        ),
    ]
}

/// `leaf` inside `depth` nested `{"a": …}` objects.
pub(crate) fn nested_in_objects(leaf: IValue, depth: usize) -> IValue {
    (0..depth).fold(leaf, |value, _| crate::ijson!({ "a": value }))
}

/// Leaves of each number encoding: an f64, a decimal with a small mantissa and one with a bignum
/// mantissa.
pub(crate) fn number_leaves() -> [IValue; 3] {
    [
        IValue::from(0.1),
        decimal_value("0.10000000000000001"),
        decimal_value("0.1234567890123456789012345678901234"),
    ]
}
