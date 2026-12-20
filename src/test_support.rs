//! Helpers shared by the unit tests of several modules.

use crate::Decimal;

pub(crate) const MAX: &str = "9.999999999999999999999999999999999e6144";
pub(crate) const NEG_MAX: &str = "-9.999999999999999999999999999999999e6144";
pub(crate) const PROPERTY_SEED: u64 = 0x5EED_DEC1_28AB_CDEF;

/// The BID encoding of `[-]coefficient * 10^q` as little-endian bytes: the sign in bit 127,
/// q + 6176 in bits 126..113, the coefficient (below 2^113) in bits 112..0.
pub(crate) fn bid(is_negative: bool, q: i32, coefficient: u128) -> [u8; 16] {
    let biased = u128::try_from(q + 6176).expect("q is in -6176..=6111");
    ((u128::from(is_negative) << 127) | (biased << 113) | coefficient).to_le_bytes()
}

pub(crate) fn dec(text: &str) -> Decimal {
    text.parse().expect("a JSON number in range")
}

/// `template` with each `e+` spelled as the linked serde_json spells a positive f64 exponent
/// (1.0.146 writes `1e16`, 1.0.149 `1e+16`); a decimal follows the same binary.
pub(crate) fn exponent_text(template: &str) -> String {
    let f64_text = serde_json::to_string(&1e16_f64).expect("a finite f64 serializes");
    template.replace("e+", if f64_text.contains('+') { "e+" } else { "e" })
}
