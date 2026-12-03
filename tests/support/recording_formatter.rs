//! Shared by the differential tests and the writer fuzz target.
use ijson::IValue;
use serde::Serialize;
use serde_json::ser::{CharEscape, Formatter};
use std::io::{self, Write};

// Keep the callback name and one payload per call, so two adjacent fragments
// never compare equal to a single fragment with the same concatenated bytes.
type Call = (&'static str, Vec<u8>);
struct Recorder<'a>(&'a mut Vec<Call>);

macro_rules! record {
    ($name:ident $(, $arg:ident: $ty:ty => $bytes:expr)?) => {
        fn $name<W: ?Sized + Write>(&mut self, _: &mut W $(, $arg: $ty)?) -> io::Result<()> {
            self.0.push((stringify!($name), record!(@payload $($bytes)?)));
            Ok(())
        }
    };
    (@payload) => { Vec::new() };
    (@payload $bytes:expr) => { $bytes.to_vec() };
}

impl Formatter for Recorder<'_> {
    record!(write_null);
    record!(write_bool, v: bool => [u8::from(v)]);
    record!(write_i8, v: i8 => v.to_le_bytes());
    record!(write_i16, v: i16 => v.to_le_bytes());
    record!(write_i32, v: i32 => v.to_le_bytes());
    record!(write_i64, v: i64 => v.to_le_bytes());
    record!(write_i128, v: i128 => v.to_le_bytes());
    record!(write_u8, v: u8 => v.to_le_bytes());
    record!(write_u16, v: u16 => v.to_le_bytes());
    record!(write_u32, v: u32 => v.to_le_bytes());
    record!(write_u64, v: u64 => v.to_le_bytes());
    record!(write_u128, v: u128 => v.to_le_bytes());
    record!(write_f32, v: f32 => v.to_le_bytes());
    record!(write_f64, v: f64 => v.to_le_bytes());
    record!(write_number_str, v: &str => v.as_bytes());
    record!(begin_string);
    record!(end_string);
    record!(write_string_fragment, v: &str => v.as_bytes());
    fn write_char_escape<W: ?Sized + Write>(
        &mut self,
        _: &mut W,
        escape: CharEscape,
    ) -> io::Result<()> {
        let payload = match escape {
            CharEscape::Quote => vec![b'"'],
            CharEscape::ReverseSolidus => vec![b'\\'],
            CharEscape::Solidus => vec![b'/'],
            CharEscape::Backspace => vec![b'b'],
            CharEscape::FormFeed => vec![b'f'],
            CharEscape::LineFeed => vec![b'n'],
            CharEscape::CarriageReturn => vec![b'r'],
            CharEscape::Tab => vec![b't'],
            CharEscape::AsciiControl(byte) => vec![b'u', byte],
        };
        self.0.push(("write_char_escape", payload));
        Ok(())
    }
    record!(write_byte_array, v: &[u8] => v);
    record!(begin_array);
    record!(end_array);
    record!(begin_array_value, first: bool => [u8::from(first)]);
    record!(end_array_value);
    record!(begin_object);
    record!(end_object);
    record!(begin_object_key, first: bool => [u8::from(first)]);
    record!(end_object_key);
    record!(begin_object_value);
    record!(end_object_value);
    record!(write_raw_fragment, v: &str => v.as_bytes());
}

pub fn check(value: &IValue) {
    let mut native = Vec::new();
    ijson::write_json(&mut io::sink(), &mut Recorder(&mut native), value).unwrap();
    let mut reference = Vec::new();
    value
        .serialize(&mut serde_json::Serializer::with_formatter(
            io::sink(),
            Recorder(&mut reference),
        ))
        .unwrap();
    assert_eq!(native, reference, "formatter calls differ");
}
