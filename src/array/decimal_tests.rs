//! Dec128 arrays, and a decimal-free baseline of the typed-array behaviour that they must not change.
//!
//! Miri cannot run dec's C code. The mechanics tests (retag and capacity, `TryExtend` bounds,
//! insert, remove, clone, grow and drop) therefore build their cells from fixed BID words and
//! compare cells by their words; the tests that need dec are ignored under Miri.

use std::any::type_name;

use super::*;
use crate::test_support::{dec, decimal_value, exponent_text, hash_of};
use crate::{DestructuredRef, INumber};

/// The BID words of 0.10000000000000001, 123456789012345678901234567.1 and 1e400.
const TENTH_WORDS: [u64; 2] = [0x0023_86F2_6FC1_0001, 0x301E_0000_0000_0000];
const WIDE_WORDS: [u64; 2] = [0x6D79_7A91_BE38_F347, 0x303E_0000_03FD_35EB];
const HUGE_WORDS: [u64; 2] = [0x0000_0000_0000_0001, 0x3360_0000_0000_0000];
/// Seventeen digits whose nearest f64 prints as `0.1`, so it is a decimal.
const DECIMAL: &str = "0.10000000000000001";

type InsertFn = fn(&mut IArray, IValue) -> Result<(), IJsonError>;

/// How a value enters an array: push (plain parse), insert at 0 (ARRINSERT), try_extend
/// (ARRAPPEND); and whether it lands at the front.
const INSERT_PATHS: [(&str, InsertFn, bool); 3] = [
    ("push", |array, value| array.push(value), false),
    ("insert(0)", |array, value| array.insert(0, value), true),
    (
        "try_extend",
        |array, value| array.try_extend(vec![value]),
        false,
    ),
];

type EmptyFn = fn(&mut IArray);

/// Ways to empty an array; none of them retags it.
const EMPTIERS: [(&str, EmptyFn); 4] = [
    ("pop", |array| while array.pop().is_some() {}),
    ("remove", |array| while array.remove(0).is_some() {}),
    ("clear", |array| array.clear()),
    ("truncate", |array| array.truncate(0)),
];

fn cell(words: [u64; 2]) -> IValue {
    INumber::new_decimal(Decimal::from_words(words)).into()
}

fn tag(array: &IArray) -> ArrayTag {
    array.as_slice().type_tag()
}

fn dec128_cells(array: &IArray) -> Vec<Decimal> {
    let cells = array.as_slice_of::<Decimal>();
    cells
        .unwrap_or_else(|| panic!("not a Dec128 array: {:?}", tag(array)))
        .to_vec()
}

fn words(array: &IArray) -> Vec<[u64; 2]> {
    dec128_cells(array)
        .into_iter()
        .map(Decimal::to_words)
        .collect()
}

/// The decimal that an f64 cell of a Dec128 array holds: the one its shortest text spells.
fn cell_of(x: f64) -> Decimal {
    Decimal::of(NumberRepr::Float(x)).expect("finite")
}

fn dec128_of(items: Vec<IValue>) -> IArray {
    let array: IArray = items.into_iter().try_collect().expect("try_collect");
    assert_eq!(tag(&array), ArrayTag::Dec128, "fixture");
    array
}

/// The cells of a heterogeneous array, numbers by kind: `d` decimal, `f` f64, `i` int, `u` u64.
/// A stored decimal must still be a decimal when classified again.
fn heterogeneous_cells(array: &IArray) -> Vec<String> {
    let values = array.as_slice_of::<IValue>();
    let values = values.unwrap_or_else(|| panic!("not heterogeneous: {:?}", tag(array)));
    let describe = |value: &IValue| match value.destructure_ref() {
        DestructuredRef::Null => "null".to_owned(),
        DestructuredRef::String(s) => format!("{:?}", s.as_str()),
        DestructuredRef::Number(n) => match n.repr() {
            NumberRepr::Int(i) => format!("i{i}"),
            NumberRepr::UInt(u) => format!("u{u}"),
            NumberRepr::Float(f) => format!("f{f:?}"),
            NumberRepr::Decimal(d) => {
                assert!(d.into_inumber().is_decimal(), "unclassified decimal {d}");
                format!("d{d}")
            }
        },
        DestructuredRef::Bool(_) | DestructuredRef::Array(_) | DestructuredRef::Object(_) => {
            panic!("unexpected cell {value:?}")
        }
    };
    values.iter().map(describe).collect()
}

/// `existing` with `new` placed at the front or at the back.
fn placed<T>(mut existing: Vec<T>, new: T, at_front: bool) -> Vec<T> {
    existing.insert(if at_front { 0 } else { existing.len() }, new);
    existing
}

/// Compact text from the native writer, checked byte-identical to serde_json's.
fn json(array: &IArray) -> String {
    let value = IValue::from(array.clone());
    let native = crate::to_string(&value).expect("writing to a String never fails");
    let serde = serde_json::to_string(&value).expect("serde_json serializes every IValue");
    assert_eq!(native, serde, "native writer and serde_json differ");
    native
}

/// Pushes five more decimals, so the block is reallocated with the layout its header records.
fn grow_with_decimals(array: &mut IArray) {
    let start = array.len() as usize;
    for _ in 0..5 {
        array.push(cell(WIDE_WORDS)).expect("push");
    }
    let (len, cap) = (array.len(), array.capacity());
    assert!(len <= cap, "len {len} > cap {cap}");
    assert!(words(array)[start..].iter().all(|w| *w == WIDE_WORDS));
}

#[test]
#[cfg_attr(miri, ignore)]
fn fixed_words_are_the_decimals_dec_builds() {
    let cases = [
        (TENTH_WORDS, DECIMAL),
        (WIDE_WORDS, "123456789012345678901234567.1"),
        (HUGE_WORDS, "1e400"),
    ];
    for (words, text) in cases {
        assert_eq!(dec(text).to_words(), words, "{text}");
    }
}

#[test]
fn dec128_tags_have_their_fixed_values() {
    assert_eq!(ArrayTag::Dec128 as u8, 13);
    assert_eq!(FloatType::Dec128 as u8, 5);
    assert_eq!(FloatType::Dec128.to_string(), "DEC128");
    assert_eq!(FloatType::try_from(5u8), Ok(FloatType::Dec128));
    assert_eq!(ArrayTag::from(FloatType::Dec128), ArrayTag::Dec128);
}

#[test]
fn promote_with_handles_every_pair_of_tags_symmetrically() {
    use ArrayTag::{
        Dec128, Heterogeneous, BF16, F16, F32, F64, I16, I32, I64, I8, U16, U32, U64, U8,
    };
    let tags = [
        Heterogeneous,
        I8,
        U8,
        I16,
        U16,
        F16,
        BF16,
        I32,
        U32,
        F32,
        I64,
        U64,
        F64,
        Dec128,
    ];
    for a in tags {
        for b in tags {
            assert_eq!(a.promote_with(b), b.promote_with(a), "{a:?} with {b:?}");
        }
    }
}

#[cfg_attr(miri, test)]
#[cfg_attr(not(miri), mockalloc::test)]
fn emptied_arrays_retag_to_dec128_in_a_block_that_matches_the_layout() {
    for (emptied_by, empty) in EMPTIERS {
        // `[1]` is I8 with capacity 4: an 8-byte payload holds no 16-byte cell.
        for (path, insert, _) in INSERT_PATHS {
            let mut array = IArray::new();
            array.push(1).expect("push");
            assert_eq!((tag(&array), array.capacity()), (ArrayTag::I8, 4));
            empty(&mut array);

            insert(&mut array, cell(TENTH_WORDS)).expect("insert");

            assert_eq!(words(&array), [TENTH_WORDS], "I8, {emptied_by}, {path}");
            grow_with_decimals(&mut array);
        }
        // Capacity == length, as after a reload: a 40-byte payload, not a multiple of 16.
        let mut array = IArray::try_from(vec![0.5f64, 1.5, 2.5, 3.5, 4.5]).expect("F64");
        assert_eq!((tag(&array), array.capacity()), (ArrayTag::F64, 5));
        empty(&mut array);

        array.push(cell(TENTH_WORDS)).expect("push");

        assert_eq!(words(&array), [TENTH_WORDS], "F64, {emptied_by}");
        grow_with_decimals(&mut array);
    }
    // The new capacity is what the old payload holds, and at least one cell.
    for (len, want_cap) in [(1, 1), (8, 1), (24, 1), (32, 2), (40, 2), (1000, 62)] {
        let mut array = IArray::try_from(vec![1u8; len]).expect("U8");
        assert_eq!(
            (tag(&array), array.capacity() as usize),
            (ArrayTag::U8, len)
        );
        array.clear();

        array.push(cell(TENTH_WORDS)).expect("push");

        let got = (words(&array), array.capacity());
        assert_eq!(got, (vec![TENTH_WORDS], want_cap), "U8 length {len}");
        grow_with_decimals(&mut array);
    }
}

#[cfg_attr(miri, test)]
#[cfg_attr(not(miri), mockalloc::test)]
fn a_first_decimal_builds_dec128_in_a_block_that_matches_the_layout() {
    // TryFrom is with_capacity(n), a Heterogeneous block of 8n bytes, then a push per item:
    // 8 bytes for n = 1, 24 (not a multiple of 16) for n = 3.
    let one = vec![cell(TENTH_WORDS)];
    let three = vec![cell(TENTH_WORDS), cell(WIDE_WORDS), cell(HUGE_WORDS)];
    let number = INumber::new_decimal(Decimal::from_words(TENTH_WORDS));
    let built = [
        ("Vec<IValue>", IArray::try_from(one.clone()), 1),
        ("&[IValue]", IArray::try_from(&one[..]), 1),
        ("Vec<INumber>", IArray::try_from(vec![number]), 1),
        ("three values", IArray::try_from(three.clone()), 3),
        ("try_collect", three.into_iter().try_collect(), 3),
        (
            "IArray::new() + push",
            IArray::try_from(Vec::<IValue>::new()),
            0,
        ),
    ];
    for (source, array, len) in built {
        let mut array = array.expect("an array");
        if len == 0 {
            array.push(cell(TENTH_WORDS)).expect("push");
        }

        let want = &[TENTH_WORDS, WIDE_WORDS, HUGE_WORDS][..len.max(1)];
        assert_eq!(words(&array), want, "{source}");
        let (len, cap) = (array.len(), array.capacity());
        assert!(len <= cap && cap >= 1, "{source}: len {len}, cap {cap}");
        grow_with_decimals(&mut array);
    }
}

/// `TryExtend` from an iterator whose `size_hint` is 0 (`Filter`), into an empty array and into
/// one with a single cell and capacity == length: every item must land inside the block.
fn assert_try_extend_stays_within_capacity<T, C>(make: fn(usize) -> T, stored: fn(usize) -> C)
where
    IArray: TryExtend<T> + TryFrom<Vec<T>, Error = IJsonError>,
    C: TypedElement + PartialEq + Debug,
{
    // One item already exceeds the one-cell array, five the four cells reserved for an empty one.
    for n in [1, 5, 100] {
        for start in [0, 1] {
            let what = format!("{start} + {n} x {}", type_name::<T>());
            let first: Vec<T> = (0..start).map(make).collect();
            let mut array = IArray::try_from(first).expect("try_from");

            array
                .try_extend((start..start + n).map(make).filter(|_| true))
                .expect(&what);

            let (len, cap) = (array.len(), array.capacity());
            assert!(
                len <= cap,
                "{what}: len {len} > cap {cap}, written past the block"
            );
            let want: Vec<C> = (0..start + n).map(stored).collect();
            assert_eq!(array.as_slice_of::<C>(), Some(&want[..]), "{what}");
        }
    }
}

#[test]
fn typed_try_extend_stays_within_capacity_when_size_hint_under_reports() {
    assert_try_extend_stays_within_capacity(|i| i as i8, |i| i as i8);
    assert_try_extend_stays_within_capacity(|i| i as u8, |i| i as u8);
    assert_try_extend_stays_within_capacity(|i| i as i16, |i| i as i16);
    assert_try_extend_stays_within_capacity(|i| i as u16, |i| i as u16);
    assert_try_extend_stays_within_capacity(|i| i as i32, |i| i as i32);
    assert_try_extend_stays_within_capacity(|i| i as u32, |i| i as u32);
    assert_try_extend_stays_within_capacity(|i| i as i64, |i| i as i64);
    assert_try_extend_stays_within_capacity(|i| i as u64, |i| i as u64);
    // isize and usize are stored as I64 and U64 cells.
    assert_try_extend_stays_within_capacity(|i| i as isize, |i| i as i64);
    assert_try_extend_stays_within_capacity(|i| i, |i| i as u64);
    let to_f16 = |i: usize| f16::from_f64(i as f64);
    let to_bf16 = |i: usize| bf16::from_f64(i as f64);
    assert_try_extend_stays_within_capacity(to_f16, to_f16);
    assert_try_extend_stays_within_capacity(to_bf16, to_bf16);
    assert_try_extend_stays_within_capacity(|i| i as f32, |i| i as f32);
    assert_try_extend_stays_within_capacity(|i| i as f64, |i| i as f64);
    // The Dec128 arm converts each value with dec, which Miri cannot run.
    if !cfg!(miri) {
        let mut array = dec128_of(vec![decimal_value(DECIMAL)]);
        let values = (0..9).map(|i| i as f32 + 0.5);

        array
            .try_extend(values.clone().filter(|_| true))
            .expect("TryExtend<f32>");

        let (len, cap) = (array.len(), array.capacity());
        assert!(len <= cap, "Dec128 + 9 f32: len {len} > cap {cap}");
        let widened = values.map(|v| cell_of(f64::from(v)));
        let want: Vec<Decimal> = std::iter::once(dec(DECIMAL)).chain(widened).collect();
        assert_eq!(dec128_cells(&array), want);
    }
}

#[cfg_attr(miri, test)]
#[cfg_attr(not(miri), mockalloc::test)]
fn dec128_cells_survive_insert_remove_reads_clone_growth_and_drop() {
    let mut array = IArray::new();
    array.push(cell(TENTH_WORDS)).expect("push");
    array.push(cell(HUGE_WORDS)).expect("push");

    array.insert(1, cell(WIDE_WORDS)).expect("in bounds");

    let all = [TENTH_WORDS, WIDE_WORDS, HUGE_WORDS];
    assert_eq!(words(&array), all, "insert shifts the later cells");
    // Reads classify the cell, which needs dec, so Miri skips them. These cells are decimals, so
    // a read gives back the same words.
    #[cfg(not(miri))]
    {
        let read = |value: Option<IValue>| match value
            .as_ref()
            .map(|v| v.as_number().map(INumber::repr))
        {
            Some(Some(NumberRepr::Decimal(d))) => d.to_words(),
            _ => panic!("not a decimal"),
        };
        let iterated: Vec<[u64; 2]> = array
            .iter()
            .map(|item| read(Some(item.into_owned())))
            .collect();
        assert_eq!(iterated, all, "iter");
        let mut copy = array.clone();
        assert_eq!(read(copy.remove(0)), TENTH_WORDS, "remove");
        assert_eq!(read(copy.swap_remove(0)), WIDE_WORDS, "swap_remove");
        assert_eq!(
            words(&copy),
            [HUGE_WORDS],
            "swap_remove moves the last cell"
        );
        assert_eq!(read(copy.pop()), HUGE_WORDS, "pop");
    }
    for item in array.iter_mut() {
        let ArrayIterItemMut::Dec128(cell) = item else {
            panic!("iter_mut of a Dec128 array yields decimals");
        };
        *cell = Decimal::from_words(WIDE_WORDS);
    }
    array.as_mut_slice_of::<Decimal>().expect("Dec128")[0] = Decimal::from_words(HUGE_WORDS);
    assert_eq!(
        words(&array),
        [HUGE_WORDS, WIDE_WORDS, WIDE_WORDS],
        "written in place"
    );
    assert!(matches!(array.as_slice(), ArraySliceRef::Dec128(cells) if cells.len() == 3));
    assert!(array.as_slice_of::<f64>().is_none() && array.as_slice_of::<IValue>().is_none());
    let f64_array = IArray::try_from(vec![0.5f64]).expect("F64");
    let heterogeneous = IArray::try_from(vec![IValue::NULL]).expect("Heterogeneous");
    assert!(f64_array.as_slice_of::<Decimal>().is_none());
    assert!(heterogeneous.as_slice_of::<Decimal>().is_none());

    // 16 bytes per cell after the 8-byte header; a first push allocates 4 cells.
    let mut value = IValue::from(array);
    assert_eq!(value.mem_allocated(), 8.0 + 16.0 * 4.0);
    value.as_array_mut().expect("an array").shrink_to_fit();
    assert_eq!(value.mem_allocated(), 8.0 + 16.0 * 3.0);
    let mut array = value.into_array().expect("an array");
    grow_with_decimals(&mut array);
    let copy = array.clone();
    let want = words(&array);
    drop(array);
    assert_eq!(words(&copy), want, "a clone outlives its original");
    assert_eq!(
        copy.capacity(),
        copy.len(),
        "a clone has capacity == length"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn float_arrays_promote_to_dec128_which_keeps_floats_and_decimals() {
    for (path, insert, at_front) in INSERT_PATHS {
        let sources = [
            IArray::try_from(vec![f16::from_f64(1.5)]),
            IArray::try_from(vec![bf16::from_f64(1.5)]),
            IArray::try_from(vec![1.5f32]),
            IArray::try_from(vec![1.5f64]),
        ];
        for source in sources {
            let mut array = source.expect("a typed array");
            let from = tag(&array);

            insert(&mut array, decimal_value(DECIMAL)).expect("insert");

            let want = placed(vec![cell_of(1.5)], dec(DECIMAL), at_front);
            assert_eq!(
                dec128_cells(&array),
                want,
                "{from:?} + a decimal via {path}"
            );
        }
        let floats = [0.1, 2.0, 1e300, -5e-324].map(|x| (IValue::from(x), cell_of(x)));
        let decimals = ["123456789012345678901234567.1", "1e400", "1e-400"];
        let decimals = decimals.map(|text| (decimal_value(text), dec(text)));
        for (item, item_cell) in floats.into_iter().chain(decimals) {
            let mut array = dec128_of(vec![decimal_value(DECIMAL), IValue::from(0.5)]);

            insert(&mut array, item).expect("insert");

            let want = placed(vec![dec(DECIMAL), cell_of(0.5)], item_cell, at_front);
            assert_eq!(
                dec128_cells(&array),
                want,
                "Dec128 + {item_cell} via {path}"
            );
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn typed_try_extend_on_dec128_widens_floats_and_unpacks_on_ints_or_non_finite_values() {
    let mut array = dec128_of(vec![decimal_value(DECIMAL)]);

    array.try_extend(vec![0.1f32, 2e20f32]).expect("f32");
    array.try_extend(vec![0.1f64, 1e16]).expect("f64");
    array.try_extend(vec![f16::from_f64(0.1)]).expect("f16");
    array.try_extend(vec![bf16::from_f64(0.1)]).expect("bf16");

    assert_eq!(tag(&array), ArrayTag::Dec128);
    let want = "[0.10000000000000001,0.10000000149011612,2.0000000400817547e+20,0.1,1e+16,\
                0.0999755859375,0.10009765625]";
    assert_eq!(
        json(&array),
        exponent_text(want),
        "each value as its widened f64"
    );

    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut array = dec128_of(vec![decimal_value(DECIMAL)]);

        array
            .try_extend(vec![0.5, bad, 0.25])
            .expect("not an error");

        let want = ["d0.10000000000000001", "f0.5", "null", "f0.25"];
        assert_eq!(
            heterogeneous_cells(&array),
            want,
            "Dec128 + [0.5, {bad}, 0.25]"
        );
    }
    let mut array = dec128_of(vec![decimal_value(DECIMAL)]);
    array.try_extend(vec![f32::NAN]).expect("not an error");
    assert_eq!(
        heterogeneous_cells(&array),
        ["d0.10000000000000001", "null"]
    );

    let mut array = dec128_of(vec![decimal_value(DECIMAL), IValue::from(0.1)]);
    array.try_extend(vec![1i32, 2]).expect("TryExtend<i32>");
    array.try_extend(vec![u64::MAX]).expect("TryExtend<u64>");
    let want = [
        "d0.10000000000000001",
        "f0.1",
        "i1",
        "i2",
        "u18446744073709551615",
    ];
    assert_eq!(
        heterogeneous_cells(&array),
        want,
        "int x float is heterogeneous"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn an_int_or_a_non_number_unpacks_dec128_cells_through_classify() {
    for (path, insert, at_front) in INSERT_PATHS {
        let items = [
            (IValue::from(2), "i2"),
            (IValue::from(u64::MAX), "u18446744073709551615"),
            (IValue::from("x"), "\"x\""),
            (IValue::NULL, "null"),
        ];
        for (item, item_cell) in items {
            let mut array = dec128_of(vec![decimal_value(DECIMAL), IValue::from(0.1)]);

            insert(&mut array, item).expect("insert");

            // The 0.1 cell becomes the f64 0.1; the decimal-class cell stays a decimal.
            let want = placed(vec!["d0.10000000000000001", "f0.1"], item_cell, at_front);
            assert_eq!(
                heterogeneous_cells(&array),
                want,
                "Dec128 + {item_cell} via {path}"
            );
        }
    }
    let mut array = dec128_of(vec![decimal_value(DECIMAL), IValue::from(0.1)]);
    array.push("x").expect("push");
    assert_eq!(json(&array), r#"[0.10000000000000001,0.1,"x"]"#);
}

#[mockalloc::test]
#[cfg_attr(miri, ignore)]
fn an_unpacked_dec128_block_is_freed_with_its_own_layout() {
    // with_capacity(3) retags to a transient Dec128 block for the decimal, then the int unpacks it.
    let array = IArray::try_from(vec![
        decimal_value(DECIMAL),
        IValue::from(2),
        IValue::from(3),
    ]);
    let array = array.expect("try_from");

    assert_eq!(
        heterogeneous_cells(&array),
        ["d0.10000000000000001", "i2", "i3"]
    );
    assert!(array.capacity() >= 3, "cap {}", array.capacity());
}

/// Element SET as RedisJSON does it on typed arrays: remove, then insert.
fn set_index(array: &mut IArray, index: usize, value: IValue) {
    array.remove(index).expect("index is in bounds");
    array.insert(index, value).expect("insert");
}

#[test]
#[cfg_attr(miri, ignore)]
fn set_index_retags_a_singleton_dec128_array_and_keeps_a_longer_one() {
    use ArrayTag::{Dec128, Heterogeneous, F16, F64};
    #[rustfmt::skip]
    let cases = [
        (1, 0, IValue::from(0.1), F64, "[0.1]"), (1, 0, 1.5.into(), F16, "[1.5]"),
        (1, 0, decimal_value(DECIMAL), Dec128, "[0.10000000000000001]"),
        (2, 0, 0.1.into(), Dec128, "[0.1,1.5]"),
        (2, 1, decimal_value("1e400"), Dec128, "[0.10000000000000001,1e+400]"),
        (2, 0, 1.into(), Heterogeneous, "[1,1.5]"),
    ];
    for (len, index, value, want_tag, want_text) in cases {
        let mut array = dec128_of(vec![decimal_value(DECIMAL), IValue::from(1.5)]);
        if len == 1 {
            array.remove(0);
        }

        set_index(&mut array, index, value);

        let got = (tag(&array), json(&array));
        assert_eq!(
            got,
            (want_tag, exponent_text(want_text)),
            "SET $[{index}] of {len} cells"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn cells_promoted_to_dec128_print_as_todays_promotion_to_f64_prints_them() {
    #[rustfmt::skip]
    let f64_cells = [1e16, 1e15, 0.00001, 0.000001, 1e20, 1.5e-7, -2.5e-5, 5e-324, f64::MAX, 0.0, -0.0];
    let promoted = |array: &IArray| {
        let mut array = array.clone();
        array.push(decimal_value(DECIMAL)).expect("push");
        assert_eq!(tag(&array), ArrayTag::Dec128);
        json(&array)
    };
    // Each cell prints as its f64 widening, spelling included.
    #[rustfmt::skip]
    let arrays = [
        (IArray::try_from(vec![0.1f32]), Some("[0.10000000149011612,")),
        (IArray::try_from(vec![f16::from_f64(0.1)]), Some("[0.0999755859375,")),
        (IArray::try_from(vec![bf16::from_f64(0.1)]), Some("[0.10009765625,")),
        (IArray::try_from(vec![0.000003f32, 2e20f32]), Some("[3.000000106112566e-6,2.0000000400817547e+20,")),
        (IArray::try_from(&f64_cells[..5]), Some("[1e+16,1000000000000000.0,0.00001,1e-6,1e+20,")),
        (IArray::try_from(&f64_cells[..]), None),
    ];
    for (array, pinned) in arrays {
        let array = array.expect("a typed array");
        // Today an f64 push promotes every cell to F64 (an F64 array stays F64).
        let mut to_f64 = array.clone();
        to_f64.push(0.1).expect("push");
        let today = json(&to_f64);
        let cells = today
            .strip_suffix(",0.1]")
            .expect("the pushed cell is last");

        let text = promoted(&array);

        assert_eq!(text, format!("{cells},{DECIMAL}]"), "{:?}", tag(&array));
        if let Some(pinned) = pinned {
            assert_eq!(text, exponent_text(&format!("{pinned}{DECIMAL}]")));
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_non_finite_float_cell_makes_a_decimal_go_heterogeneous_with_null() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for (path, insert, at_front) in INSERT_PATHS {
            let mut array = IArray::try_from(vec![bad, 1.0]).expect("F64");

            insert(&mut array, decimal_value(DECIMAL)).expect("not an error");

            let want = placed(vec!["null", "f1.0"], "d0.10000000000000001", at_front);
            assert_eq!(
                heterogeneous_cells(&array),
                want,
                "F64 [{bad}, 1.0] via {path}"
            );
        }
    }
    let mut array = IArray::try_from(vec![f32::NAN, 1.0f32]).expect("F32");
    array.push(decimal_value(DECIMAL)).expect("not an error");
    assert_eq!(json(&array), format!("[null,1.0,{DECIMAL}]"));
}

#[test]
#[cfg_attr(miri, ignore)]
fn reads_classify_a_cell_like_a_scalar_so_a_pushed_f64_reads_back_equal() {
    let mut array = dec128_of(vec![decimal_value(DECIMAL), IValue::from(0.1)]);
    let tenth = IValue::from(0.1);

    assert_eq!(
        array.iter().nth(1).map(|item| item.into_owned()),
        Some(tenth.clone()),
        "iter"
    );
    let mutable: Vec<IValue> = array.iter_mut().map(|item| item.as_ivalue()).collect();
    assert_eq!(mutable, [decimal_value(DECIMAL), tenth.clone()], "iter_mut");
    assert_eq!(array.clone().remove(1), Some(tenth.clone()), "remove");
    assert_eq!(array.pop(), Some(tenth), "pop");
    let decimal = array.pop().expect("one cell left");
    assert!(
        matches!(
            decimal.as_number().map(INumber::repr),
            Some(NumberRepr::Decimal(_))
        ),
        "a decimal cell still reads as a decimal"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn equal_dec128_arrays_are_equal_and_hash_equal() {
    let build = |second: f64| dec128_of(vec![decimal_value(DECIMAL), IValue::from(second)]);
    let array = build(0.5);
    let (copy, rebuilt) = (array.clone(), build(0.5));
    let (positive_zero, negative_zero) = (build(0.0), build(-0.0));

    assert_eq!(copy, array, "a Dec128 array equals its clone");
    assert_eq!(hash_of(&copy), hash_of(&array));
    assert_eq!(rebuilt, array, "equal cells built separately");
    assert_eq!(hash_of(&rebuilt), hash_of(&array));
    assert_eq!(positive_zero, negative_zero, "cells compare numerically");
    assert_eq!(
        hash_of(&positive_zero),
        hash_of(&negative_zero),
        "Eq => Hash"
    );
    assert_ne!(array, build(1.5));
    assert_eq!(array.partial_cmp(&build(1.5)), Some(Ordering::Less));
    assert!(!format!("{array:?}").is_empty());
}

// Decimal-free baseline: promotions and retagging that the Dec128 changes went through.

fn parse(text: &str) -> IArray {
    let value: IValue = serde_json::from_str(text).expect("valid JSON");
    value.into_array().expect("an array")
}

#[test]
fn decimal_free_arrays_keep_todays_tags_capacities_and_text() {
    use ArrayTag::{Heterogeneous, BF16, F16, F32, F64, I16, I8, U64, U8};
    // Plain parse auto-types each array, a nested one on its own.
    #[rustfmt::skip]
    let parsed = [
        ("[0.5]", F16, "[0.5]"), ("[0.1,0.2]", F64, "[0.1,0.2]"), ("[1.5,2]", Heterogeneous, "[1.5,2]"),
        ("[1048576.0]", BF16, "[1048576.0]"), ("[1.0009765625,1048576.0]", F32, "[1.0009766,1048576.0]"),
        // serde_json (float_roundtrip) reads this 17-digit literal as f64(f32::MAX), so it is F32.
        ("[3.4028234663852886e38]", F32, "[3.4028235e+38]"), ("[1e300]", F64, "[1e+300]"),
        ("[-0.0]", F16, "[-0.0]"), ("[1,200]", I16, "[1,200]"), ("[200]", U8, "[200]"),
        ("[-1,18446744073709551615]", Heterogeneous, "[-1,18446744073709551615]"),
        ("[18446744073709551615]", U64, "[18446744073709551615]"), ("[]", Heterogeneous, "[]"),
    ];
    for (text, want_tag, want_text) in parsed {
        let array = parse(text);
        assert_eq!(
            (tag(&array), json(&array)),
            (want_tag, exponent_text(want_text)),
            "{text}"
        );
    }
    let nested = parse("[[0.5]]");
    assert_eq!(
        nested.as_slice_of::<IValue>().expect("Heterogeneous")[0]
            .as_array()
            .map(tag),
        Some(F16)
    );
    // A promotion prints each old cell as its f64 widening.
    #[rustfmt::skip]
    let pushed = [
        (IArray::try_from(vec![0.1f32]), IValue::from(0.1), F64, "[0.10000000149011612,0.1]"),
        (IArray::try_from(vec![f16::from_f64(0.1)]), "x".into(), Heterogeneous, r#"[0.0999755859375,"x"]"#),
        (IArray::try_from(vec![bf16::from_f64(0.1)]), 0.1.into(), F64, "[0.10009765625,0.1]"),
        (IArray::try_from(vec![f16::from_f64(0.1)]), 1048576.0.into(), F32, "[0.099975586,1048576.0]"),
        (IArray::try_from(vec![0.1f32]), 2.into(), Heterogeneous, "[0.10000000149011612,2]"),
        (Ok(parse("[200]")), (-1).into(), I16, "[200,-1]"),
    ];
    for (array, item, want_tag, want_text) in pushed {
        let mut array = array.expect("an array");
        array.push(item).expect("push");
        assert_eq!((tag(&array), json(&array).as_str()), (want_tag, want_text));
    }
    // An emptied four-cell F32 array keeps its tag; the next push retags its 16 bytes in place.
    #[rustfmt::skip]
    let retagged = [(IValue::from(0.1), F64, 2), (0.5.into(), F16, 8), (1.into(), I8, 16), ("x".into(), Heterogeneous, 2)];
    for (item, want_tag, want_cap) in retagged {
        let mut array = IArray::try_from(vec![1.5f32, 2.5, 3.5, 4.5]).expect("F32");
        array.truncate(0);
        array.push(item).expect("push");
        assert_eq!((tag(&array), array.capacity()), (want_tag, want_cap));
    }
    // TryFrom<Vec<IValue>>, CBOR decode and to_value are with_capacity(n), 8n bytes, retagged in
    // place by the first push.
    let from_values = |items: Vec<IValue>| IArray::try_from(items).expect("try_from");
    let decoded =
        |text| crate::decode(&crate::encode(&parse(text).into())).expect("CBOR round trip");
    let to_value = crate::to_value(vec![0.5f64, 0.25, 0.125]).expect("to_value");
    #[rustfmt::skip]
    let built = [
        (from_values(vec![0.5.into()]), F16, 4), (from_values(vec![1.into()]), I8, 8),
        (from_values(vec![1e10.into()]), F32, 2), (from_values(vec![1e300.into()]), F64, 1),
        (from_values(vec![u64::MAX.into()]), U64, 1), (from_values(vec![1.into(), 2.into(), 3.into()]), I8, 24),
        (from_values(vec!["x".into(), 0.5.into()]), Heterogeneous, 2),
        (decoded(r#"[0.5,"x",1]"#).into_array().expect("an array"), Heterogeneous, 4),
        (to_value.into_array().expect("an array"), F16, 12),
    ];
    for (array, want_tag, want_cap) in built {
        assert_eq!(
            (tag(&array), array.capacity()),
            (want_tag, want_cap),
            "{array:?}"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn an_fpha_cell_reads_back_as_the_scalar_its_printed_text_parses_to() {
    let repr_of = |value: IValue| format!("{:?}", value.as_number().expect("a number").repr());
    let parse = |text: &str, fpha| {
        crate::parse_str(text, fpha, crate::RecursionLimit::Default).expect("in range")
    };
    let fpha = Some(crate::FPHAConfig::new_with_type(FloatType::Dec128));
    for text in [
        "1000000000000000100",
        "-1000000000000000100",
        "18446744073709551615",
        "9007199254740993",
        "1.0000000000000001e18",
        "1",
    ] {
        let mut array = parse(&format!("[{text}, 0.5]"), fpha)
            .into_array()
            .expect("an array");
        assert_eq!(tag(&array), ArrayTag::Dec128, "{text}");
        let printed = json(&array);
        let cell_text = printed
            .trim_start_matches('[')
            .split(',')
            .next()
            .expect("two cells");
        let want = Some(repr_of(parse(cell_text, None)));

        let iter = array.iter().next().map(|item| repr_of(item.into_owned()));
        let iter_mut = array
            .iter_mut()
            .next()
            .map(|item| repr_of(item.as_ivalue()));
        let removed = array.clone().remove(0).map(repr_of);
        let mut promoted = array.clone();
        promoted.push(false).expect("in memory");
        let promoted = promoted
            .iter()
            .next()
            .map(|item| repr_of(item.into_owned()));
        array.pop();
        let popped = array.pop().map(repr_of);

        assert_eq!(iter, want, "iter {text}");
        assert_eq!(iter_mut, want, "iter_mut {text}");
        assert_eq!(removed, want, "remove {text}");
        assert_eq!(promoted, want, "promotion {text}");
        assert_eq!(popped, want, "pop {text}");
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_plain_array_element_reads_back_as_the_literal_alone_parses() {
    let repr_of = |value: IValue| format!("{:?}", value.as_number().expect("a number").repr());
    let parse = |text: &str| {
        crate::parse_str(text, None, crate::RecursionLimit::Default).expect("in range")
    };
    for literal in [
        "1.0000000000000001e18",
        "9.223372036854776e18",
        "3.341184200763204e17",
        "9007199254740993.0",
        "1000000000000000001.0",
        "-1000000000000000001.0",
        "7.9848408448446147e18",
    ] {
        let want = repr_of(parse(literal));
        for (template, index) in [
            ("[{x}, {d}]", 0),
            ("[{d}, {x}]", 1),
            ("[{x}, {d}, \"s\"]", 0),
            ("[{x}, \"s\"]", 0),
            ("[{x}, 1]", 0),
        ] {
            let text = template.replace("{x}", literal).replace("{d}", DECIMAL);
            let array = parse(&text).into_array().expect("an array");

            let item = array
                .iter()
                .nth(index)
                .map(|item| repr_of(item.into_owned()));

            assert_eq!(item.as_ref(), Some(&want), "{text}");
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn an_f64_pushed_to_an_fpha_dec128_array_pops_unchanged() {
    for value in [1.0000000000000001e18, 9.223372036854776e18, 0.1] {
        let mut array = IArray::new();
        array
            .push_with_fp_type(value, FloatType::Dec128)
            .expect("in range");

        let popped = array.pop().map(|item| item.to_f64());

        assert_eq!(popped, Some(Some(value)), "{value}");
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn dec128_arrays_keep_their_order_when_unpacked() {
    let pairs = [
        ("[0.1, 1e400]", "[0.100000000000000001, 1e400]"),
        ("[0.100000000000000001, 1e400]", "[0.1, 1e400]"),
        ("[1e400, 0.1]", "[1e400, 0.1, 0.5]"),
        ("[0.5, 1e400]", "[0.5, 1e400]"),
    ];
    let parse = |text: &str| {
        crate::parse_str(text, None, crate::RecursionLimit::Default)
            .expect("in range")
            .into_array()
            .expect("an array")
    };
    for (left, right) in pairs {
        let (mut x, mut y) = (parse(left), parse(right));
        assert_eq!(
            (tag(&x), tag(&y)),
            (ArrayTag::Dec128, ArrayTag::Dec128),
            "{left} {right}"
        );
        let before = x.partial_cmp(&y);

        x.push(false).expect("in memory");
        y.push(false).expect("in memory");

        assert_eq!(tag(&x), ArrayTag::Heterogeneous, "{left}");
        assert_eq!(before, x.partial_cmp(&y), "{left} {right}");
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn setting_a_float_cell_refuses_a_value_beyond_its_type_and_keeps_the_cell() {
    let beyond_f64 =
        crate::parse_str("1e400", None, crate::RecursionLimit::Default).expect("a decimal");
    let mut f64s = IArray::try_from(vec![0.5_f64]).expect("F64");
    let mut f32s = IArray::try_from(vec![0.5_f32]).expect("F32");

    let set_f64 = f64s
        .iter_mut()
        .next()
        .expect("a cell")
        .set_from_ivalue(&beyond_f64);
    let set_f32 = f32s
        .iter_mut()
        .next()
        .expect("a cell")
        .set_from_ivalue(&IValue::from(1e300));

    assert!(!set_f64, "1e400 is beyond f64");
    assert!(!set_f32, "1e300 is beyond f32");
    assert_eq!(f64s.as_slice_of::<f64>(), Some(&[0.5][..]));
    assert_eq!(f32s.as_slice_of::<f32>(), Some(&[0.5][..]));
}
