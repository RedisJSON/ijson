//! Differential test: `ijson::to_vec` / `write_json` against serde_json on the
//! same `IValue`, over seeded random documents (control characters, every
//! escape, unicode, random floats and integers, typed arrays of every width,
//! nesting) and with a pretty formatter. Any byte difference fails.

use ijson::{FPHAConfig, FloatType, IValue, IValueDeserSeed};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::de::DeserializeSeed;
use serde::Serialize;

#[path = "support/recording_formatter.rs"]
mod recording_formatter;

fn check(v: &IValue) {
    recording_formatter::check(v);
    let want = serde_json::to_vec(v).unwrap();
    let got = ijson::to_vec(v).unwrap();
    assert!(
        got == want,
        "compact differs:\n got {}\nwant {}",
        String::from_utf8_lossy(&got),
        String::from_utf8_lossy(&want)
    );
    assert_eq!(
        ijson::to_string(v).unwrap(),
        serde_json::to_string(v).unwrap()
    );

    for indent in [&b"  "[..], &b"\t"[..]] {
        let mut got = Vec::new();
        ijson::write_json(
            &mut got,
            &mut serde_json::ser::PrettyFormatter::with_indent(indent),
            v,
        )
        .unwrap();
        let mut want = Vec::new();
        v.serialize(&mut serde_json::Serializer::with_formatter(
            &mut want,
            serde_json::ser::PrettyFormatter::with_indent(indent),
        ))
        .unwrap();
        assert_eq!(got, want, "pretty differs");
    }
}

fn random_string(rng: &mut StdRng) -> String {
    let len = match rng.gen_range(0..4) {
        0 => rng.gen_range(0..8),
        1 => rng.gen_range(8..17),
        2 => rng.gen_range(17..64),
        _ => rng.gen_range(64..300),
    };
    let dirty = rng.gen_bool(0.3);
    let mut s = String::new();
    for _ in 0..len {
        let c = match rng.gen_range(0..100) {
            0..=59 => rng.gen_range(b' '..=b'~') as char,
            60..=69 if dirty => rng.gen_range(0u8..0x20) as char,
            70..=74 if dirty => '"',
            75..=79 if dirty => '\\',
            80..=84 => '\u{7f}',
            85..=89 => char::from_u32(rng.gen_range(0x80..0x800)).unwrap(),
            90..=94 => char::from_u32(rng.gen_range(0x800..0xD800)).unwrap(),
            95..=99 => char::from_u32(rng.gen_range(0x10000..0x110000)).unwrap(),
            _ => 'a',
        };
        s.push(c);
    }
    s
}

fn random_f64(rng: &mut StdRng) -> f64 {
    loop {
        let v = match rng.gen_range(0..4) {
            0 => f64::from_bits(rng.gen()),
            1 => rng.gen_range(-1e6..1e6),
            2 => (rng.gen_range(-100000i64..100000) as f64) / 100.0,
            _ => rng.gen_range(-10i64..10) as f64,
        };
        if v.is_finite() {
            return v;
        }
    }
}

fn random_value(rng: &mut StdRng, depth: u32) -> serde_json::Value {
    use serde_json::Value;
    let leaf = depth == 0 || rng.gen_bool(0.4);
    let kind = if leaf {
        rng.gen_range(0..6)
    } else {
        rng.gen_range(0..9)
    };
    match kind {
        0 => Value::Null,
        1 => Value::Bool(rng.gen()),
        2 => Value::from(rng.gen::<i64>() >> rng.gen_range(0..64)),
        3 => Value::from(rng.gen::<u64>()),
        4 => Value::from(random_f64(rng)),
        5 => Value::String(random_string(rng)),
        6 | 7 => {
            let n = rng.gen_range(0..20);
            Value::Object(
                (0..n)
                    .map(|_| (random_string(rng), random_value(rng, depth - 1)))
                    .collect(),
            )
        }
        _ => {
            // Homogeneous numeric arrays become typed arrays in ijson.
            let n = rng.gen_range(0..40);
            match rng.gen_range(0..5) {
                0 => Value::Array(
                    (0..n)
                        .map(|_| Value::from(rng.gen_range(-128i64..128)))
                        .collect(),
                ),
                1 => Value::Array((0..n).map(|_| Value::from(rng.gen::<u64>())).collect()),
                2 => Value::Array((0..n).map(|_| Value::from(random_f64(rng))).collect()),
                3 => Value::Array(
                    (0..n)
                        .map(|_| Value::from(rng.gen::<i32>() as i64))
                        .collect(),
                ),
                _ => Value::Array((0..n).map(|_| random_value(rng, depth - 1)).collect()),
            }
        }
    }
}

fn parse_all_ways(text: &str) -> usize {
    let mut checked = 0;
    let mut de = serde_json::Deserializer::from_str(text);
    let v = IValueDeserSeed::new(None)
        .deserialize_compact_objects(&mut de)
        .unwrap();
    check(&v);
    checked += 1;
    let v: IValue = serde_json::from_str(text).unwrap();
    check(&v);
    checked += 1;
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
            checked += 1;
        }
    }
    checked
}

#[test]
fn random_documents_match_serde_json() {
    let mut rng = StdRng::seed_from_u64(0x0043_4a53_4f4e);
    let mut checked = 0;
    for _ in 0..3000 {
        let doc = random_value(&mut rng, 4);
        checked += parse_all_ways(&serde_json::to_string(&doc).unwrap());
    }
    assert!(checked > 6000);
}

#[test]
fn every_byte_escape_matches_serde_json() {
    // Each byte below 0x80 at every offset of strings around the 8-byte word size.
    for len in 0..34usize {
        for at in 0..len.max(1) {
            for b in 0u8..0x80 {
                let mut s = vec![b'x'; len];
                if at < len {
                    s[at] = b;
                }
                let s = String::from_utf8(s).unwrap();
                let v = IValue::from(s.as_str());
                assert_eq!(ijson::to_vec(&v).unwrap(), serde_json::to_vec(&v).unwrap());
            }
        }
    }
}

#[test]
fn typed_float_arrays_match_serde_json() {
    let mut rng = StdRng::seed_from_u64(7);
    for _ in 0..500 {
        let n = rng.gen_range(1..64);
        let arr: Vec<f64> = (0..n)
            .map(|_| match rng.gen_range(0..3) {
                0 => rng.gen_range(-70000.0..70000.0),
                1 => rng.gen_range(-1.0..1.0),
                _ => rng.gen_range(-100i64..100) as f64 / 8.0,
            })
            .collect();
        parse_all_ways(&serde_json::to_string(&arr).unwrap());
    }
}

#[test]
fn integer_storage_widths_match_serde_json() {
    use ijson::{array::ArraySliceRef, IArray};

    macro_rules! check_array {
        ($tag:ident, $($v:expr),+ ) => {{
            let array = IArray::try_from(vec![$($v),+]).unwrap();
            assert!(matches!(array.as_slice(), ArraySliceRef::$tag(_)));
            check(&array.into());
        }};
    }
    check_array!(I8, i8::MIN, -1, 2, i8::MAX);
    check_array!(U8, 0, u8::MAX);
    check_array!(I16, i16::MIN, i16::MAX);
    check_array!(U16, 0, 40000, u16::MAX);
    check_array!(I32, i32::MIN, i32::MAX);
    check_array!(U32, 0, 3000000000, u32::MAX);
    check_array!(I64, i64::MIN, i64::MAX);
    check_array!(U64, 0, i64::MAX as u64, i64::MAX as u64 + 1, u64::MAX);

    let mixed: IValue =
        serde_json::from_str("[-9223372036854775808,18446744073709551615]").unwrap();
    assert!(matches!(
        mixed.as_array().unwrap().as_slice(),
        ArraySliceRef::Heterogeneous(_)
    ));
    check(&mixed);
}

#[test]
fn formatter_error_reaches_caller() {
    use std::io::{self, Write};

    struct RejectValue;
    impl serde_json::ser::Formatter for RejectValue {
        fn write_null<W: ?Sized + Write>(&mut self, _: &mut W) -> io::Result<()> {
            Err(io::Error::other("rejected null"))
        }
    }

    let err =
        ijson::json_writer::to_vec_with_formatter(&IValue::NULL, &mut RejectValue).unwrap_err();
    assert_eq!(err.to_string(), "rejected null");
}
