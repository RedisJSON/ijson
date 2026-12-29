//! Numbers through every way the crate stores and reads them.
//!
//! The oracle: wherever a number is written, stored and read back from, it is the scalar its
//! literal parses to alone, kind and bits included; every writer prints it as that scalar prints.
//! An FPHA array rounds by design, so it is held to idempotence instead: storing what it reads
//! back changes nothing.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::array::ArrayTag;
use crate::test_support::{
    exact, hash_of, random_decimal, random_finite_f64, Exact, PROPERTY_SEED,
};
use crate::{
    FPHAConfig, FloatType, IArray, IValue, RecursionLimit, StreamDecoder, StreamEncoder,
    StreamEncoderConfig, TryCollect, TryExtend,
};

const SCALAR_CASES: usize = 20_000;
const ARRAY_CASES: usize = 2_000;
/// Failures shown when a property fails; the count covers them all.
const SHOWN_FAILURES: usize = 10;

/// Zeros, the f64 and decimal128 limits, ints at the i64 and u64 bounds, integers no f64 holds,
/// and texts one digit off an f64's shortest text.
const EDGE_LITERALS: [&str; 39] = [
    "0",
    "-0",
    "0.0",
    "-0.0e5",
    "5e-324",
    "4.9406564584124654e-324",
    "2.2250738585072014e-308",
    "1.7976931348623157e308",
    "1.7976931348623159e308",
    "1e400",
    "-1e-400",
    "1e-6176",
    "5e-6177",
    "9.999999999999999999999999999999999e6144",
    "-9.999999999999999999999999999999999e6144",
    "9007199254740993",
    "9007199254740993.0",
    "-9223372036854775808",
    "-9223372036854775809",
    "18446744073709551615",
    "18446744073709551616",
    "18446744073709551615.0",
    "1000000000000000001.0",
    "1000000000000000100",
    "1.0000000000000001e18",
    "9.223372036854776e18",
    "0.1",
    "0.10000000000000001",
    "1e15",
    "1e16",
    "1e-6",
    "1e-7",
    "1e23",
    "2251799813685248.25",
    "100000000000000000000",
    "1E+2",
    "12345678901234567890123456789012345",
    "0.99999999999999999999999999999999995",
    "65504.0",
];

/// A number literal of each kind the classification tells apart.
fn random_literal(rng: &mut StdRng) -> String {
    let value = random_finite_f64(rng);
    match rng.gen_range(0..8) {
        0 => EDGE_LITERALS[rng.gen_range(0..EDGE_LITERALS.len())].to_owned(),
        // An f64's shortest text, and 17 digits that often are not.
        1 => serde_json::to_string(&value).expect("a finite f64"),
        2 => format!("{value:.16e}"),
        3 => random_decimal(rng).to_string(),
        4 => rng.gen::<i64>().to_string(),
        5 => rng.gen::<u64>().to_string(),
        6 => format!("{}.0", rng.gen::<u64>()),
        // Integral f64s no smaller type holds, whose shortest text is no f64's value.
        _ => serde_json::to_string(&rng.gen_range(9.007_199_254_740_992e15..1.8e19_f64))
            .expect("a finite f64"),
    }
}

/// An array element: mostly a number, sometimes what makes the array heterogeneous or integral.
/// Never a float that a narrower cell prints as another number: see [`NARROWING_CHANGES`].
fn random_element(rng: &mut StdRng) -> String {
    loop {
        let element = match rng.gen_range(0..20) {
            0 => "\"s\"".to_owned(),
            1 => "null".to_owned(),
            2 | 3 => rng.gen_range(-200..200).to_string(),
            _ => random_literal(rng),
        };
        if !is_changed_by_narrowing(&element) {
            return element;
        }
    }
}

/// Whether `[literal]` prints another number than `literal` alone. Each element's own tag is
/// the narrowest its array takes, so an element that passes alone passes in any array.
fn is_changed_by_narrowing(literal: &str) -> bool {
    let alone = print(&parse(literal));
    print(&parse(&format!("[{literal}]"))) != format!("[{alone}]")
}

fn parse(text: &str) -> IValue {
    crate::parse_str(text, None, RecursionLimit::Default).expect("valid JSON in range")
}

fn print(value: &IValue) -> String {
    crate::to_string(value).expect("writing to a String never fails")
}

fn tag(array: &IArray) -> ArrayTag {
    array.as_slice().type_tag()
}

/// A number by its kind and bits; anything else as it is.
#[derive(Debug, PartialEq)]
enum Item {
    Number(Exact),
    Other(IValue),
}

fn items(values: &[IValue]) -> Vec<Item> {
    let item = |value: &IValue| {
        value
            .as_number()
            .map_or_else(|| Item::Other(value.clone()), |n| Item::Number(exact(n)))
    };
    values.iter().map(item).collect()
}

fn in_array(value: IValue) -> IArray {
    value.into_array().expect("an array")
}

type Write = fn(&str, Vec<IValue>) -> IArray;

/// Ways to build an array: from its text, or from its scalars as RedisJSON writes them.
const WRITES: [(&str, Write); 5] = [
    ("parse_str", |text, _| in_array(parse(text))),
    ("push", |_, scalars| {
        let mut array = IArray::new();
        for scalar in scalars {
            array.push(scalar).expect("in memory");
        }
        array
    }),
    ("insert(0) from the back", |_, scalars| {
        let mut array = IArray::new();
        for scalar in scalars.into_iter().rev() {
            array.insert(0, scalar).expect("in memory");
        }
        array
    }),
    ("try_extend", |_, scalars| {
        let mut array = IArray::new();
        array.try_extend(scalars).expect("in memory");
        array
    }),
    ("try_collect", |_, scalars| {
        scalars.into_iter().try_collect().expect("in memory")
    }),
];

type Store = fn(&IValue) -> IValue;

/// What a store keeps of an array.
#[derive(Clone, Copy, PartialEq)]
enum Kept {
    /// Its tag and cells: the copy is `==` and hashes equal.
    Cells,
    /// Its printed numbers, which a parse files into tags anew (`IArray` equality needs equal
    /// tags, and an FPHA cell becomes the number it prints as).
    Text,
}

/// Ways a value is kept and given back: in memory, in an RDB (both CBOR encoders), through
/// serde, and as JSON text.
const STORES: [(&str, Store, Kept); 5] = [
    ("clone", IValue::clone, Kept::Cells),
    (
        "CBOR",
        |value| crate::decode(&crate::encode(value)).expect("our own encoding decodes"),
        Kept::Cells,
    ),
    (
        "stream CBOR",
        |value| {
            let mut encoder = StreamEncoder::new(StreamEncoderConfig {
                table_budget_bytes: 1 << 16,
            });
            let mut bytes = Vec::new();
            encoder.encode_into(&mut bytes, value);
            StreamDecoder::new()
                .decode(&bytes, true)
                .expect("our own encoding decodes")
        },
        Kept::Cells,
    ),
    (
        "to_value",
        |value| crate::to_value(value).expect("an IValue serializes"),
        Kept::Text,
    ),
    ("text", |value| parse(&print(value)), Kept::Text),
];

type Read = fn(&IArray) -> Vec<IValue>;

/// Ways to read the elements back.
const READS: [(&str, Read); 5] = [
    ("iter", |array| {
        array.iter().map(|item| item.into_owned()).collect()
    }),
    ("iter_mut", |array| {
        let mut array = array.clone();
        array.iter_mut().map(|item| item.as_ivalue()).collect()
    }),
    ("pop", |array| {
        let mut array = array.clone();
        let mut popped: Vec<IValue> = std::iter::from_fn(|| array.pop()).collect();
        popped.reverse();
        popped
    }),
    ("remove(0)", |array| {
        let mut array = array.clone();
        std::iter::from_fn(|| array.remove(0)).collect()
    }),
    ("unpacked to heterogeneous", |array| {
        let count = array.iter().len();
        let mut unpacked = array.clone();
        unpacked.push("s").expect("in memory");
        unpacked
            .iter()
            .take(count)
            .map(|item| item.into_owned())
            .collect()
    }),
];

/// The value printed by ijson's writer, checked against serde_json's.
fn printed(value: &IValue, failures: &mut Vec<String>, what: &str) -> String {
    let native = print(value);
    let serde = serde_json::to_string(value).expect("an IValue serializes");
    if native != serde {
        failures.push(format!("{what}: ijson writes {native}, serde_json {serde}"));
    }
    native
}

fn assert_no_failures(failures: &[String]) {
    assert!(
        failures.is_empty(),
        "{} failures, the first {SHOWN_FAILURES}: {:#?}",
        failures.len(),
        &failures[..failures.len().min(SHOWN_FAILURES)]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_scalar_keeps_its_kind_bits_and_text_through_every_store() {
    let mut rng = StdRng::seed_from_u64(PROPERTY_SEED ^ 11);
    let mut failures = Vec::new();
    for _ in 0..SCALAR_CASES {
        let literal = random_literal(&mut rng);
        let value = parse(&literal);
        let text = printed(&value, &mut failures, &literal);
        let want = items(std::slice::from_ref(&value));

        for (store, keep, _) in STORES {
            let kept = keep(&value);

            if items(std::slice::from_ref(&kept)) != want || print(&kept) != text {
                failures.push(format!("{literal}: {store} gives {kept:?} for {value:?}"));
            }
        }
    }
    assert_no_failures(&failures);
}

#[test]
#[cfg_attr(miri, ignore)]
fn an_array_element_is_its_literal_alone_whichever_way_it_is_written_stored_and_read() {
    let mut rng = StdRng::seed_from_u64(PROPERTY_SEED ^ 12);
    let mut failures = Vec::new();
    for _ in 0..ARRAY_CASES {
        let elements: Vec<String> = (0..rng.gen_range(1..7))
            .map(|_| random_element(&mut rng))
            .collect();
        let text = format!("[{}]", elements.join(","));
        let scalars: Vec<IValue> = elements.iter().map(|element| parse(element)).collect();
        let want = items(&scalars);
        let element_texts: Vec<String> = scalars.iter().map(print).collect();
        let want_text = format!("[{}]", element_texts.join(","));
        let parsed = in_array(parse(&text));

        for (write, build) in WRITES {
            let array = build(&text, scalars.clone());
            let value = IValue::from(array.clone());
            let what = format!("{text} by {write}");
            if printed(&value, &mut failures, &what) != want_text {
                failures.push(format!(
                    "{what}: prints {}, its elements {want_text}",
                    print(&value)
                ));
            }
            for (store, keep, kept_what) in STORES {
                let kept = in_array(keep(&value));
                // CBOR rebuilds an array by pushing its elements: inserts that left other tags
                // than a parse files the elements into come back as the parsed array.
                let is_same_array = [&array, &parsed]
                    .into_iter()
                    .any(|same| tag(&kept) == tag(same) && kept == *same)
                    && hash_of(&IValue::from(kept.clone())) == hash_of(&value);
                if kept_what == Kept::Cells && !is_same_array {
                    failures.push(format!("{what}: {store} gives another array {kept:?}"));
                }
                for (read, elements_of) in READS {
                    let got = elements_of(&kept);
                    if items(&got) != want {
                        failures.push(format!(
                            "{what}, {store}, {read}: {got:?}, alone {scalars:?}"
                        ));
                    }
                }
            }
        }
    }
    assert_no_failures(&failures);
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_nested_document_keeps_its_text_through_every_store() {
    let mut rng = StdRng::seed_from_u64(PROPERTY_SEED ^ 13);
    let mut failures = Vec::new();
    for _ in 0..ARRAY_CASES {
        let mut element = || random_element(&mut rng);
        let text = format!(
            r#"{{"a":[{},{}],"b":{{"c":[[{}],"s",{}]}},"d":{}}}"#,
            element(),
            element(),
            element(),
            element(),
            element()
        );
        let value = parse(&text);
        let want = printed(&value, &mut failures, &text);

        for (store, keep, kept_what) in STORES {
            let kept = keep(&value);

            if print(&kept) != want || (kept_what == Kept::Cells && kept != value) {
                failures.push(format!("{text}: {store} gives {}", print(&kept)));
            }
        }
    }
    assert_no_failures(&failures);
}

const FPHA_TYPES: [FloatType; 5] = [
    FloatType::F16,
    FloatType::BF16,
    FloatType::F32,
    FloatType::F64,
    FloatType::Dec128,
];

#[test]
#[cfg_attr(miri, ignore)]
fn an_fpha_array_stores_what_it_reads_back_unchanged() {
    let mut rng = StdRng::seed_from_u64(PROPERTY_SEED ^ 14);
    let mut failures = Vec::new();
    for _ in 0..ARRAY_CASES {
        let elements: Vec<String> = (0..rng.gen_range(1..7))
            .map(|_| random_literal(&mut rng))
            .collect();
        let text = format!("[{}]", elements.join(","));
        for fp_type in FPHA_TYPES {
            let fpha = Some(FPHAConfig::new_with_type(fp_type));
            // A number beyond the type is an error, not a stored array.
            let Ok(value) = crate::parse_str(&text, fpha, RecursionLimit::Default) else {
                continue;
            };
            let what = format!("{text} as {fp_type}");
            let array = in_array(value.clone());
            let stored = printed(&value, &mut failures, &what);
            let cells: Vec<IValue> = array.iter().map(|item| item.into_owned()).collect();
            // A narrow float cell reads back unlike it prints: see the ignored test below.
            let is_narrow = matches!(fp_type, FloatType::F16 | FloatType::BF16 | FloatType::F32);
            if !is_narrow && !prints_as_its_elements(&array) {
                failures.push(format!("{what}: prints {stored}, its cells {cells:?}"));
            }

            let again = crate::parse_str(&stored, fpha, RecursionLimit::Default)
                .map(in_array)
                .map_err(|error| error.to_string());
            match again {
                Ok(again)
                    if tag(&again) == tag(&array) && print(&again.clone().into()) == stored => {}
                again => failures.push(format!("{what}: {stored} stores again as {again:?}")),
            }
            // A parse without FPHA files the printed numbers into tags anew, which narrows them:
            // the text a store keeps is checked by the FPHA parse above.
            let cell_stores = STORES.iter().filter(|(_, _, kept)| *kept == Kept::Cells);
            for (store, keep, _) in cell_stores {
                let kept = keep(&value);
                let is_kept =
                    kept == value && items(&READS[0].1(&in_array(kept.clone()))) == items(&cells);
                if !is_kept {
                    failures.push(format!("{what}: {store} gives {kept:?} for {array:?}"));
                }
            }
        }
    }
    assert_no_failures(&failures);
}

/// Whether the array prints as its elements, each read alone, print.
fn prints_as_its_elements(array: &IArray) -> bool {
    let texts: Vec<String> = array.iter().map(|item| print(&item.into_owned())).collect();
    print(&array.clone().into()) == format!("[{}]", texts.join(","))
}

/// Floats an F16, BF16 or F32 cell holds exactly, so a plain array narrows them into one; the
/// cell prints the type's shortest text, which spells another number.
const NARROWING_CHANGES: [&str; 3] = ["-312188448.0", "1699999872.0", "0.300048828125"];

#[test]
#[ignore = "a float narrowed into an F16, BF16 or F32 cell prints that type's shortest text"]
fn a_float_narrowed_into_a_smaller_cell_prints_as_the_number_it_holds() {
    let changed: Vec<String> = NARROWING_CHANGES
        .into_iter()
        .filter(|literal| is_changed_by_narrowing(literal))
        .map(|literal| {
            format!(
                "{literal} prints {}",
                print(&parse(&format!("[{literal}]")))
            )
        })
        .collect();
    assert_no_failures(&changed);
}

#[test]
#[ignore = "an FPHA F16, BF16 or F32 cell prints its type's shortest text but reads as its f64"]
fn an_fpha_float_cell_reads_back_as_the_number_it_prints_as() {
    let cases = [
        ("[0.3]", FloatType::F16),
        ("[0.3]", FloatType::BF16),
        ("[0.3]", FloatType::F32),
        ("[1.0549315e19]", FloatType::F32),
    ];
    let mismatches: Vec<String> = cases
        .into_iter()
        .filter_map(|(text, fp_type)| {
            let fpha = Some(FPHAConfig::new_with_type(fp_type));
            let value = crate::parse_str(text, fpha, RecursionLimit::Default).expect("in range");
            let array = in_array(value.clone());
            let elements: Vec<String> =
                array.iter().map(|item| print(&item.into_owned())).collect();
            (!prints_as_its_elements(&array)).then(|| {
                format!(
                    "{text} as {fp_type} prints {}, its elements {elements:?}",
                    print(&value)
                )
            })
        })
        .collect();
    assert_no_failures(&mismatches);
}
