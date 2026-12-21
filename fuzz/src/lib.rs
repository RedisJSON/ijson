//! Helpers the fuzz targets share.

use ijson::{INumber, NumberRepr};

/// Keeps only the characters a JSON number literal is made of.
pub fn number_shaped(text: &str) -> String {
    text.chars()
        .filter(|c| "0123456789+-.eE".contains(*c))
        .collect()
}

/// The stored kind and bits, which `==` (`1 == 1.0`) does not compare and `Debug` does not show
/// for a zero's sign.
pub fn identity(number: &INumber) -> String {
    match number.repr() {
        NumberRepr::Int(value) => format!("int {value}"),
        NumberRepr::UInt(value) => format!("uint {value}"),
        NumberRepr::Float(value) => format!("f64 {:#018x}", value.to_bits()),
        NumberRepr::Decimal(value) => format!("decimal {:?}", value.to_bid_le()),
        other => format!("{other:?}"),
    }
}
