//! Decimal to JSON text, in the style serde_json writes an f64.

use std::fmt::{self, Debug, Display, Formatter};
use std::sync::OnceLock;

use super::float::{f64_json_text, MAX_SHORTEST_DIGITS};
use super::Decimal;

impl Decimal {
    /// Size of the buffer [`Decimal::to_json_text`] writes into. The longest text is 42 bytes.
    pub const JSON_TEXT_CAPACITY: usize = 48;

    /// Writes the canonical JSON text of the value into `buf` and returns it.
    ///
    /// Up to 17 significant digits the layout is the one serde_json gives an f64: plain notation
    /// for an adjusted exponent in -5..16, scientific otherwise. From 18 digits plain notation
    /// covers -6..34. An integral value in plain notation ends in `.0`. The exponent is written
    /// with a lowercase `e`, and with a `+` when positive iff the linked serde_json writes one
    /// for an f64.
    pub fn to_json_text<'b>(&self, buf: &'b mut [u8; Decimal::JSON_TEXT_CAPACITY]) -> &'b str {
        let mut text = TextBuffer::new(buf);
        self.write_json(&mut text)
            .expect("48 bytes hold the longest decimal text (42 bytes)");
        text.into_str()
    }

    fn write_json<W: fmt::Write>(&self, out: &mut W) -> fmt::Result {
        let parts = self.parts();
        if parts.is_negative {
            out.write_char('-')?;
        }
        if parts.coefficient == 0 {
            return out.write_str("0.0");
        }
        let mut digit_buf = itoa::Buffer::new();
        let digits = digit_buf.format(parts.coefficient);
        let count = i32::try_from(digits.len()).map_err(|_| fmt::Error)?;
        let adjusted = parts.exponent + count - 1;
        let is_plain = if count <= MAX_SHORTEST_DIGITS as i32 {
            (-5..16).contains(&adjusted)
        } else {
            (-6..34).contains(&adjusted)
        };
        if !is_plain {
            let (first, rest) = digits.split_at(1);
            out.write_str(first)?;
            if !rest.is_empty() {
                out.write_char('.')?;
                out.write_str(rest)?;
            }
            let plus = if adjusted >= 0 && positive_exponent_sign() {
                "+"
            } else {
                ""
            };
            return write!(out, "e{plus}{adjusted}");
        }
        if parts.exponent >= 0 {
            out.write_str(digits)?;
            write_zeros(out, parts.exponent)?;
            out.write_str(".0")
        } else if adjusted >= 0 {
            let point = usize::try_from(adjusted + 1).map_err(|_| fmt::Error)?;
            let (integer, fraction) = digits.split_at(point);
            out.write_str(integer)?;
            out.write_char('.')?;
            out.write_str(fraction)
        } else {
            out.write_str("0.")?;
            write_zeros(out, -adjusted - 1)?;
            out.write_str(digits)
        }
    }
}

impl Display for Decimal {
    /// The canonical JSON text, see [`Decimal::to_json_text`].
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        self.write_json(f)
    }
}

impl Debug for Decimal {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        Display::fmt(self, f)
    }
}

fn write_zeros<W: fmt::Write>(out: &mut W, count: i32) -> fmt::Result {
    for _ in 0..count {
        out.write_char('0')?;
    }
    Ok(())
}

/// Whether the linked serde_json writes `+` in the positive exponent of an f64 (1.0.146 writes
/// `1e16`, 1.0.149 writes `1e+16`), so that a decimal prints like the f64 the same binary prints.
fn positive_exponent_sign() -> bool {
    static HAS_PLUS: OnceLock<bool> = OnceLock::new();
    *HAS_PLUS.get_or_init(|| {
        let mut buf = [0_u8; Decimal::JSON_TEXT_CAPACITY];
        f64_json_text(1e16, &mut buf).is_some_and(|text| text.contains('+'))
    })
}

/// Text written into a fixed buffer; a write that does not fit fails instead of growing.
pub(super) struct TextBuffer<'b> {
    buf: &'b mut [u8],
    len: usize,
}

impl<'b> TextBuffer<'b> {
    pub(super) fn new(buf: &'b mut [u8]) -> Self {
        Self { buf, len: 0 }
    }

    pub(super) fn into_str(self) -> &'b str {
        let Self { buf, len } = self;
        std::str::from_utf8(&buf[..len]).expect("only whole str pieces are written")
    }
}

impl fmt::Write for TextBuffer<'_> {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        let end = self.len.checked_add(text.len()).ok_or(fmt::Error)?;
        self.buf
            .get_mut(self.len..end)
            .ok_or(fmt::Error)?
            .copy_from_slice(text.as_bytes());
        self.len = end;
        Ok(())
    }
}
