//! A JSON text writer that walks an [`IValue`] directly.
//!
//! The output is byte-identical to `serde_json::to_writer(writer, &value)` (or
//! `serde_json::Serializer::with_formatter(writer, formatter)`) on the same
//! value: every token goes through the same [`Formatter`] method serde_json
//! would call, in the same order, with the same arguments. Numbers are
//! therefore formatted by whatever `serde_json` (and so `ryu` / `itoa`) is
//! linked, and a custom formatter (indentation, newlines, spaces) sees exactly
//! the calls it sees from serde_json.
//!
//! What differs is how the work is done:
//!
//! - strings are scanned for bytes that need escaping (`"`, `\` and bytes
//!   below 0x20) eight bytes per step instead of one table lookup per byte,
//!   and every clean run is written with one `write_string_fragment` call;
//! - typed (homogeneous numeric) arrays are written from their slices without
//!   building an owned [`IValue`] per element;
//! - there is no `Serialize` / `Serializer` indirection per value.

use std::io;

use half::{bf16, f16};
use serde_json::ser::{CharEscape, CompactFormatter, Formatter};

use crate::array::ArraySliceRef;
use crate::ser::find_shortest_roundtrip_f64;
use crate::{Decimal, DestructuredRef, IArray, INumber, IObject, IValue, NumberRepr};

/// Writes `value` as JSON text to `writer`, with the tokens laid out by
/// `formatter`.
///
/// Produces exactly the bytes `value.serialize(&mut
/// serde_json::Serializer::with_formatter(writer, formatter))` produces.
///
/// # Errors
///
/// Returns any error the writer returns.
pub fn write_json<W, F>(writer: &mut W, formatter: &mut F, value: &IValue) -> io::Result<()>
where
    W: ?Sized + io::Write,
    F: ?Sized + Formatter,
{
    write_value(writer, formatter, value)
}

/// Writes `value` as compact JSON text to `writer`.
///
/// Produces exactly the bytes `serde_json::to_writer(writer, value)` produces.
///
/// # Errors
///
/// Returns any error the writer returns.
pub fn to_writer<W>(mut writer: W, value: &IValue) -> io::Result<()>
where
    W: io::Write,
{
    write_value(&mut writer, &mut CompactFormatter, value)
}

/// Serialises `value` as compact JSON text into a new byte vector.
///
/// Produces exactly the bytes `serde_json::to_vec(value)` produces.
///
/// # Errors
///
/// Propagates errors from the writer.
pub fn to_vec(value: &IValue) -> io::Result<Vec<u8>> {
    to_vec_with_formatter(value, &mut CompactFormatter)
}

/// Serialises `value` as compact JSON text into a new string.
///
/// Produces exactly the string `serde_json::to_string(value)` produces.
///
/// # Errors
///
/// Propagates errors from the writer.
pub fn to_string(value: &IValue) -> io::Result<String> {
    let out = to_vec(value)?;
    // Safety: the compact formatter emits ASCII tokens and escapes, and
    // copies valid UTF-8 fragments split at ASCII byte boundaries.
    Ok(unsafe { String::from_utf8_unchecked(out) })
}

/// Serialises `value` into a new byte vector, with the tokens laid out by
/// `formatter`.
///
/// # Errors
///
/// Returns the first error from the formatter.
pub fn to_vec_with_formatter<F>(value: &IValue, formatter: &mut F) -> io::Result<Vec<u8>>
where
    F: ?Sized + Formatter,
{
    let mut out = Vec::with_capacity(INITIAL_CAPACITY);
    write_value(&mut out, formatter, value)?;
    Ok(out)
}

/// First allocation of the output of [`to_vec`]. serde_json starts at 128
/// bytes; a whole document rarely fits in that.
const INITIAL_CAPACITY: usize = 128;

#[inline]
fn write_value<W, F>(w: &mut W, f: &mut F, value: &IValue) -> io::Result<()>
where
    W: ?Sized + io::Write,
    F: ?Sized + Formatter,
{
    match value.destructure_ref() {
        DestructuredRef::Null => f.write_null(w),
        DestructuredRef::Bool(b) => f.write_bool(w, b),
        DestructuredRef::Number(n) => write_number(w, f, n),
        DestructuredRef::String(s) => write_str(w, f, s.as_str()),
        DestructuredRef::Array(a) => write_array(w, f, a),
        DestructuredRef::Object(o) => write_object(w, f, o),
    }
}

/// Same choice as `impl Serialize for INumber`, then serde_json's
/// `serialize_f64` / `serialize_i64` / `serialize_u64`.
#[inline]
fn write_number<W, F>(w: &mut W, f: &mut F, n: &INumber) -> io::Result<()>
where
    W: ?Sized + io::Write,
    F: ?Sized + Formatter,
{
    match n.repr() {
        NumberRepr::Int(v) => f.write_i64(w, v),
        NumberRepr::UInt(v) => f.write_u64(w, v),
        NumberRepr::Float(v) => write_f64(w, f, v),
        // serde_json's RawValue: `Serialize for INumber` emits a decimal's text as one.
        NumberRepr::Decimal(d) => {
            f.write_raw_fragment(w, d.to_json_text(&mut [0; Decimal::JSON_TEXT_CAPACITY]))
        }
    }
}

/// serde_json's `serialize_f64`: NaN and infinities are written as `null`.
#[inline]
fn write_f64<W, F>(w: &mut W, f: &mut F, v: f64) -> io::Result<()>
where
    W: ?Sized + io::Write,
    F: ?Sized + Formatter,
{
    if v.is_finite() {
        f.write_f64(w, v)
    } else {
        f.write_null(w)
    }
}

/// serde_json's `serialize_f32`.
#[inline]
fn write_f32<W, F>(w: &mut W, f: &mut F, v: f32) -> io::Result<()>
where
    W: ?Sized + io::Write,
    F: ?Sized + Formatter,
{
    if v.is_finite() {
        f.write_f32(w, v)
    } else {
        f.write_null(w)
    }
}

/// Writes a sequence the way serde_json's `serialize_seq` + `SerializeSeq`
/// does: `begin_array`, then per element `begin_array_value(first)`, the
/// element, `end_array_value`, then `end_array`.
#[inline]
fn write_seq<W, F, T>(
    w: &mut W,
    f: &mut F,
    items: &[T],
    mut item: impl FnMut(&mut W, &mut F, &T) -> io::Result<()>,
) -> io::Result<()>
where
    W: ?Sized + io::Write,
    F: ?Sized + Formatter,
{
    f.begin_array(w)?;
    let mut first = true;
    for v in items {
        f.begin_array_value(w, first)?;
        item(w, f, v)?;
        f.end_array_value(w)?;
        first = false;
    }
    f.end_array(w)
}

fn write_array<W, F>(w: &mut W, f: &mut F, a: &IArray) -> io::Result<()>
where
    W: ?Sized + io::Write,
    F: ?Sized + Formatter,
{
    // Each arm reproduces what `impl Serialize for IArray` emits for that
    // storage type (see `ser.rs`): integers go through `INumber`, so through
    // `serialize_i64` (or `serialize_u64` above `i64::MAX`); F64 elements are
    // numbers with a decimal point, so `serialize_f64`; F32 elements go
    // through `serialize_f32`; F16/BF16 elements through the shortest f64
    // that round-trips the half value.
    match a.as_slice() {
        ArraySliceRef::Heterogeneous(s) => write_seq(w, f, s, |w, f, v| write_value(w, f, v)),
        ArraySliceRef::I8(s) => write_seq(w, f, s, |w, f, &v| f.write_i64(w, v.into())),
        ArraySliceRef::U8(s) => write_seq(w, f, s, |w, f, &v| f.write_i64(w, v.into())),
        ArraySliceRef::I16(s) => write_seq(w, f, s, |w, f, &v| f.write_i64(w, v.into())),
        ArraySliceRef::U16(s) => write_seq(w, f, s, |w, f, &v| f.write_i64(w, v.into())),
        ArraySliceRef::I32(s) => write_seq(w, f, s, |w, f, &v| f.write_i64(w, v.into())),
        ArraySliceRef::U32(s) => write_seq(w, f, s, |w, f, &v| f.write_i64(w, v.into())),
        ArraySliceRef::I64(s) => write_seq(w, f, s, |w, f, &v| f.write_i64(w, v)),
        ArraySliceRef::U64(s) => write_seq(w, f, s, |w, f, &v| match i64::try_from(v) {
            Ok(v) => f.write_i64(w, v),
            Err(_) => f.write_u64(w, v),
        }),
        ArraySliceRef::F64(s) => write_seq(w, f, s, |w, f, &v| {
            // A non-finite f64 converts to `IValue::NULL` on the serde path.
            if v.is_finite() {
                f.write_f64(w, v)
            } else {
                f.write_null(w)
            }
        }),
        ArraySliceRef::F32(s) => write_seq(w, f, s, |w, f, &v| write_f32(w, f, v)),
        ArraySliceRef::F16(s) => write_seq(w, f, s, |w, f, &v| {
            let shortest = find_shortest_roundtrip_f64(f64::from(v), |p| f16::from_f64(p) == v);
            write_f64(w, f, shortest)
        }),
        ArraySliceRef::BF16(s) => write_seq(w, f, s, |w, f, &v| {
            let shortest = find_shortest_roundtrip_f64(f64::from(v), |p| bf16::from_f64(p) == v);
            write_f64(w, f, shortest)
        }),
        // Each cell as its exact text, a raw fragment as for a decimal scalar.
        ArraySliceRef::Dec128(s) => write_seq(w, f, s, |w, f, d| {
            f.write_raw_fragment(w, d.to_json_text(&mut [0; Decimal::JSON_TEXT_CAPACITY]))
        }),
    }
}

fn write_object<W, F>(w: &mut W, f: &mut F, o: &IObject) -> io::Result<()>
where
    W: ?Sized + io::Write,
    F: ?Sized + Formatter,
{
    f.begin_object(w)?;
    let mut first = true;
    for (k, v) in o {
        f.begin_object_key(w, first)?;
        write_str(w, f, k.as_str())?;
        f.end_object_key(w)?;
        f.begin_object_value(w)?;
        write_value(w, f, v)?;
        f.end_object_value(w)?;
        first = false;
    }
    f.end_object(w)
}

/// serde_json's `format_escaped_str`.
#[inline]
fn write_str<W, F>(w: &mut W, f: &mut F, s: &str) -> io::Result<()>
where
    W: ?Sized + io::Write,
    F: ?Sized + Formatter,
{
    f.begin_string(w)?;
    write_str_contents(w, f, s)?;
    f.end_string(w)
}

/// serde_json's `format_escaped_str_contents`, with the same formatter calls:
/// each maximal clean run as one `write_string_fragment` (never empty), each
/// byte that needs escaping as one `write_char_escape`.
///
/// The word scan only looks for the first byte that needs escaping. Most
/// strings have none and are written in one call; a string that has one goes
/// to [`write_escaped_tail`], serde_json's byte loop, out of line.
#[inline]
fn write_str_contents<W, F>(w: &mut W, f: &mut F, s: &str) -> io::Result<()>
where
    W: ?Sized + io::Write,
    F: ?Sized + Formatter,
{
    match find_escape(s.as_bytes(), 0) {
        None if s.is_empty() => Ok(()),
        None => f.write_string_fragment(w, s),
        Some(i) => write_escaped_tail(w, f, s, i),
    }
}

/// The rest of [`write_str_contents`] from the first byte that needs
/// escaping, at `first`: one byte at a time through a table, as serde_json
/// does, so an escape-dense string costs what it costs there.
#[cold]
#[inline(never)]
fn write_escaped_tail<W, F>(w: &mut W, f: &mut F, s: &str, first: usize) -> io::Result<()>
where
    W: ?Sized + io::Write,
    F: ?Sized + Formatter,
{
    let bytes = s.as_bytes();
    let mut start = 0;
    let mut i = first;
    while i < bytes.len() {
        let b = bytes[i];
        let escape = ESCAPE[b as usize];
        if escape != 0 {
            if start < i {
                // Safety: `start` and `i` are 0, the length, or the index of
                // an ASCII byte (or one past it), so both are char boundaries.
                f.write_string_fragment(w, unsafe { s.get_unchecked(start..i) })?;
            }
            f.write_char_escape(w, char_escape(escape, b))?;
            start = i + 1;
        }
        i += 1;
    }
    if start < bytes.len() {
        // Safety: as above.
        f.write_string_fragment(w, unsafe { s.get_unchecked(start..) })?;
    }
    Ok(())
}

/// serde_json's `ESCAPE` table: for each byte, 0 if it is written as it is,
/// else the letter of its escape (`u` for `\u00XX`). Keeping the letter in the
/// table (rather than mapping the byte to a `CharEscape` with a match) lets the
/// compiler fold the mapping and the formatter's own match into a lookup, as
/// it does in serde_json; a compare chain there mispredicts on mixed escapes.
static ESCAPE: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut b = 0;
    while b < 0x20 {
        t[b] = b'u';
        b += 1;
    }
    t[0x08] = b'b';
    t[0x09] = b't';
    t[0x0A] = b'n';
    t[0x0C] = b'f';
    t[0x0D] = b'r';
    t[b'"' as usize] = b'"';
    t[b'\\' as usize] = b'\\';
    t
};

/// The `CharEscape` for an [`ESCAPE`] table entry, as in serde_json.
#[inline]
fn char_escape(escape: u8, byte: u8) -> CharEscape {
    match escape {
        b'b' => CharEscape::Backspace,
        b't' => CharEscape::Tab,
        b'n' => CharEscape::LineFeed,
        b'f' => CharEscape::FormFeed,
        b'r' => CharEscape::CarriageReturn,
        b'"' => CharEscape::Quote,
        b'\\' => CharEscape::ReverseSolidus,
        b'u' => CharEscape::AsciiControl(byte),
        _ => unreachable!(),
    }
}

/// Whether a byte needs escaping inside a JSON string: exactly the non-zero
/// entries of serde_json's `ESCAPE` table.
#[inline(always)]
const fn needs_escape(b: u8) -> bool {
    b < 0x20 || b == b'"' || b == b'\\'
}

const ONES: u64 = 0x0101_0101_0101_0101;
const HIGHS: u64 = 0x8080_8080_8080_8080;

/// For each byte of `x` (little-endian lanes), the high bit is set in the
/// result if the byte needs escaping. Bits above the lowest set lane can be
/// false positives (borrows propagate upwards), so only the lowest set lane is
/// meaningful; it is exact. Same test as serde_json's reader
/// (`read.rs`, `skip_to_escape`), with one `& !x` shared by the three terms:
/// `"` and `\\` are below 0x80, so XOR with them leaves each lane's high bit as
/// it is in `x`.
#[inline(always)]
fn escape_mask(x: u64) -> u64 {
    let control = x.wrapping_sub(ONES * 0x20);
    let quote = (x ^ (ONES * u64::from(b'"'))).wrapping_sub(ONES);
    let backslash = (x ^ (ONES * u64::from(b'\\'))).wrapping_sub(ONES);
    (control | quote | backslash) & !x & HIGHS
}

#[inline(always)]
fn load_le(bytes: &[u8], at: usize) -> u64 {
    let mut word = [0u8; 8];
    word.copy_from_slice(&bytes[at..at + 8]);
    u64::from_le_bytes(word)
}

/// Index of the first byte at or after `from` that needs escaping.
#[inline]
fn find_escape(bytes: &[u8], from: usize) -> Option<usize> {
    let len = bytes.len();
    let mut i = from;
    if len - i < 8 {
        while i < len {
            if needs_escape(bytes[i]) {
                return Some(i);
            }
            i += 1;
        }
        return None;
    }
    while i + 8 <= len {
        let m = escape_mask(load_le(bytes, i));
        if m != 0 {
            return Some(i + (m.trailing_zeros() / 8) as usize);
        }
        i += 8;
    }
    if i < len {
        // The last 8 bytes, overlapping bytes already found clean, so the
        // lowest flagged lane is at or after `i`.
        let at = len - 8;
        let m = escape_mask(load_le(bytes, at));
        if m != 0 {
            return Some(at + (m.trailing_zeros() / 8) as usize);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{dec, decimal_value, documents_with_decimals, exponent_text, MAX};
    use serde_json::ser::CompactFormatter;

    #[test]
    fn escape_mask_matches_bytewise_test() {
        // Every byte value in every lane, with clean and dirty neighbours.
        for b in 0..=255u8 {
            for lane in 0..8 {
                for fill in [b'a', 0xFFu8, 0x80, b' '] {
                    let mut word = [fill; 8];
                    word[lane] = b;
                    let m = escape_mask(u64::from_le_bytes(word));
                    let expected = word.iter().position(|&x| needs_escape(x));
                    let got = if m == 0 {
                        None
                    } else {
                        Some((m.trailing_zeros() / 8) as usize)
                    };
                    assert_eq!(got, expected, "byte {b:#x} lane {lane} fill {fill:#x}");
                }
            }
        }
    }

    #[test]
    fn escape_table_matches_needs_escape() {
        for b in 0..=255u8 {
            assert_eq!(ESCAPE[b as usize] != 0, needs_escape(b), "byte {b:#x}");
        }
    }

    #[test]
    fn find_escape_every_position_and_length() {
        for len in 0..40usize {
            for pos in 0..=len {
                for &b in &[b'"', b'\\', 0u8, 0x1F, b'\n'] {
                    let mut v = vec![b'x'; len];
                    if pos < len {
                        v[pos] = b;
                    }
                    for from in 0..=len {
                        let expected = (from..len).find(|&i| needs_escape(v[i]));
                        assert_eq!(
                            find_escape(&v, from),
                            expected,
                            "len {len} pos {pos} from {from}"
                        );
                    }
                }
            }
        }
    }

    fn check(v: &IValue) {
        let expected = serde_json::to_vec(v).unwrap();
        assert_eq!(
            String::from_utf8_lossy(&to_vec(v).unwrap()),
            String::from_utf8_lossy(&expected)
        );
        let mut pretty = Vec::new();
        write_json(&mut pretty, &mut serde_json::ser::PrettyFormatter::new(), v).unwrap();
        let mut expected_pretty = Vec::new();
        serde::Serialize::serialize(
            v,
            &mut serde_json::Serializer::with_formatter(
                &mut expected_pretty,
                serde_json::ser::PrettyFormatter::new(),
            ),
        )
        .unwrap();
        assert_eq!(
            String::from_utf8_lossy(&pretty),
            String::from_utf8_lossy(&expected_pretty)
        );
    }

    #[test]
    fn matches_serde_json_on_scalars_and_containers() {
        let text = r#"{"a":[1,2.5,-3,1e300,18446744073709551615,-9223372036854775808,0.1,1.0],
            "b":{"":"","x\"y":"tab\there\u0001\u001f\\ \"q\" é 日本 😀","nested":[[],{},[{}],null,true,false]},
            "long":"0123456789abcdefghijklmnopqrstuvwxyz\n0123456789abcdefghijklmnopqrstuvwxyz\u007f"}"#;
        let v: IValue = serde_json::from_str(text).unwrap();
        check(&v);
        check(&IValue::NULL);
        check(&IValue::from("plain"));
        check(&IValue::from(""));
    }

    #[test]
    fn matches_serde_json_on_typed_arrays() {
        use crate::{FPHAConfig, FloatType, IValueDeserSeed};
        let ints = "[0,1,-1,127,-128,255,32767,-32768,65535,2147483647,-2147483648,4294967295,9223372036854775807,-9223372036854775808,18446744073709551615]";
        let floats = "[0.3,0.1,-0.7,1.0,2.5,100.0,1e-7,3.4e38,65504.0,-0.0,6.1e-5,123456.789]";
        for text in [
            ints,
            floats,
            "[1,2,3]",
            "[300,-2]",
            "[70000]",
            "[-70000]",
            "[5000000000]",
            "[18446744073709551615,1]",
        ] {
            let v: IValue = serde_json::from_str(text).unwrap();
            check(&v);
            for t in [
                FloatType::F16,
                FloatType::BF16,
                FloatType::F32,
                FloatType::F64,
            ] {
                let seed = IValueDeserSeed::new(Some(FPHAConfig::new_with_type(t)));
                let mut de = serde_json::Deserializer::from_str(text);
                // Values out of range for the forced type are rejected; skip them.
                if let Ok(v) = serde::de::DeserializeSeed::deserialize(seed, &mut de) {
                    check(&v);
                }
            }
        }
    }

    /// Marks each number call, so two writers agree only if they call the same Formatter method.
    struct Tagging;

    impl serde_json::ser::Formatter for Tagging {
        fn write_i64<W: ?Sized + io::Write>(&mut self, w: &mut W, v: i64) -> io::Result<()> {
            w.write_all(format!("i{v}").as_bytes())
        }
        fn write_u64<W: ?Sized + io::Write>(&mut self, w: &mut W, v: u64) -> io::Result<()> {
            w.write_all(format!("u{v}").as_bytes())
        }
        fn write_f64<W: ?Sized + io::Write>(&mut self, w: &mut W, v: f64) -> io::Result<()> {
            w.write_all(format!("f{:x}", v.to_bits()).as_bytes())
        }
        fn write_raw_fragment<W: ?Sized + io::Write>(
            &mut self,
            w: &mut W,
            v: &str,
        ) -> io::Result<()> {
            w.write_all(format!("r{v}").as_bytes())
        }
    }

    #[test]
    fn every_writer_path_and_serialize_print_a_decimal_as_its_display_text() {
        #[rustfmt::skip]
        let texts = [
            "0.10000000000000001", "-0.10000000000000001", "1e400", "1e-400", "10000000000000001",
            "18446744073709551616", "123456789012345678901234567.1", MAX, "1.00000095367431640625",
        ];
        for text in texts {
            let value = decimal_value(text);
            let want = dec(text).to_string();
            let mut writer_out = Vec::new();
            to_writer(&mut writer_out, &value).expect("in memory");
            let mut compact = Vec::new();
            write_json(&mut compact, &mut CompactFormatter, &value).expect("in memory");

            assert_eq!(to_string(&value).expect("in memory"), want, "to_string");
            assert_eq!(
                to_vec(&value).expect("in memory"),
                want.as_bytes(),
                "to_vec"
            );
            assert_eq!(writer_out, want.as_bytes(), "to_writer");
            assert_eq!(compact, want.as_bytes(), "write_json");
            assert_eq!(
                serde_json::to_string(&value).expect("serializes"),
                want,
                "Serialize"
            );
            check(&value);
        }
        // 17 digits at adjusted exponent 16 print in scientific form, spelled as serde_json
        // spells the f64 1e16.
        let text = to_string(&decimal_value("10000000000000001")).expect("in memory");
        assert_eq!(text, exponent_text("1.0000000000000001e+16"));
    }

    #[test]
    fn documents_with_decimals_print_like_serialize_through_the_same_formatter_calls() {
        for (value, template) in documents_with_decimals() {
            let mut native = Vec::new();
            write_json(&mut native, &mut Tagging, &value).expect("in memory");
            let mut serialized = Vec::new();
            let mut serializer = serde_json::Serializer::with_formatter(&mut serialized, Tagging);
            serde::Serialize::serialize(&value, &mut serializer).expect("serializes");

            assert_eq!(
                to_string(&value).expect("in memory"),
                exponent_text(template)
            );
            check(&value);
            assert_eq!(
                String::from_utf8_lossy(&native),
                String::from_utf8_lossy(&serialized),
                "the native writer calls the formatter as serde_json does"
            );
        }
    }
}
