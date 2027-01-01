//! Helpers shared by the unit tests of several modules.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use crate::Decimal;

pub(crate) const MAX: &str = "9.999999999999999999999999999999999e6144";
pub(crate) const NEG_MAX: &str = "-9.999999999999999999999999999999999e6144";
pub(crate) const PROPERTY_SEED: u64 = 0x5EED_DEC1_28AB_CDEF;

pub(crate) fn dec(text: &str) -> Decimal {
    text.parse().expect("a JSON number in range")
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
