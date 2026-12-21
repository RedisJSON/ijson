//! Decimal floating point numbers: finite IEEE 754-2008 decimal128 values (34 digits, round
//! half-even, gradual underflow), as an [`INumber`](crate::INumber) holds them when a JSON
//! number is not an int and is not the shortest text of an f64.

mod arith;
mod bid;
mod cmp;
mod float;
mod parse;
mod repr;
mod text;

pub use arith::{DecimalOp, IntegralMode, NumberOpError};
pub(crate) use float::{f64_shortest_text, MAX_SHORTEST_DIGITS};
pub use parse::ParseDecimalError;
pub use repr::Decimal;

#[cfg(test)]
mod tests;
