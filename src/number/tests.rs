use super::*;
use crate::test_support::{
    classified, dec, exact, hash_of, random_decimal, random_finite_f64, Exact, MAX, NEG_MAX,
    PROPERTY_SEED,
};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

fn float(value: f64) -> INumber {
    INumber::try_from(value).expect("the tests pass finite floats only")
}

/// An unclassified decimal, as a transient DEC128 element read gives it.
fn boxed(text: &str) -> INumber {
    INumber::new_decimal(dec(text))
}

#[mockalloc::test]
fn can_create() {
    let x = INumber::zero();
    let y: INumber = (0.0).try_into().unwrap();

    assert_eq!(x, y);
    assert!(!x.has_decimal_point());
    assert!(y.has_decimal_point());
    assert_eq!(x.to_i32(), Some(0));
    assert_eq!(y.to_i32(), Some(0));
    assert!(INumber::try_from(f32::INFINITY).is_err());
    assert!(INumber::try_from(f64::INFINITY).is_err());
    assert!(INumber::try_from(f32::NEG_INFINITY).is_err());
    assert!(INumber::try_from(f64::NEG_INFINITY).is_err());
    assert!(INumber::try_from(f32::NAN).is_err());
    assert!(INumber::try_from(f64::NAN).is_err());
}

#[mockalloc::test]
fn can_store_various_numbers() {
    let x: INumber = 256.into();
    assert_eq!(x.to_i64(), Some(256));
    assert_eq!(x.to_u64(), Some(256));
    assert_eq!(x.to_f64(), Some(256.0));

    let x: INumber = 0x1000000.into();
    assert_eq!(x.to_i64(), Some(0x1000000));
    assert_eq!(x.to_u64(), Some(0x1000000));
    assert_eq!(x.to_f64(), Some(16_777_216.0));

    let x: INumber = i64::MIN.into();
    assert_eq!(x.to_i64(), Some(i64::MIN));
    assert_eq!(x.to_u64(), None);
    assert_eq!(x.to_f64(), Some(-9_223_372_036_854_775_808.0));

    let x: INumber = (i64::MIN as f64).try_into().unwrap();
    assert_eq!(x.to_i64(), Some(i64::MIN));
    assert_eq!(x.to_u64(), None);
    assert_eq!(x.to_f64(), Some(-9_223_372_036_854_775_808.0));

    let x: INumber = i64::MAX.into();
    assert_eq!(x.to_i64(), Some(i64::MAX));
    assert_eq!(x.to_u64(), Some(i64::MAX as u64));
    assert_eq!(x.to_f64(), None);

    let x: INumber = u64::MAX.into();
    assert_eq!(x.to_i64(), None);
    assert_eq!(x.to_u64(), Some(u64::MAX));
    assert_eq!(x.to_f64(), None);

    let x: INumber = 13369629.into();
    assert_eq!(x.to_i64(), Some(13_369_629));
    assert_eq!(x.to_u64(), Some(13_369_629));
    assert_eq!(x.to_f64(), Some(13_369_629.0));

    let x: INumber = 0x800000.into();
    assert_eq!(x.to_i64(), Some(0x800000));
    assert_eq!(x.to_u64(), Some(0x800000));

    let x: INumber = (-0x800000).into();
    assert_eq!(x.to_i64(), Some(-0x800000));
    assert_eq!(x.to_u64(), None);

    let x: INumber = 0x7FFFFF.into();
    assert_eq!(x.to_i64(), Some(0x7FFFFF));
    assert_eq!(x.to_u64(), Some(0x7FFFFF));

    let x: INumber = (-0x7FFFFF).into();
    assert_eq!(x.to_i64(), Some(-0x7FFFFF));
    assert_eq!(x.to_u64(), None);
}

#[mockalloc::test]
fn can_compare_various_numbers() {
    assert!(INumber::from(1) < INumber::try_from(1.5).unwrap());
    assert!(INumber::from(2) > INumber::try_from(1.5).unwrap());
    assert!(INumber::from(-2) < INumber::try_from(1.5).unwrap());
    assert!(INumber::from(-2) < INumber::try_from(-1.5).unwrap());
    assert!(INumber::from(-2) == INumber::try_from(-2.0).unwrap());
    assert!(INumber::try_from(-1.5).unwrap() > INumber::from(-2));
    assert!(INumber::try_from(1e30).unwrap() > INumber::from(u64::MAX));
    assert!(INumber::try_from(1e30).unwrap() > INumber::from(i64::MAX));
    assert!(INumber::try_from(-1e30).unwrap() < INumber::from(i64::MIN));
    assert!(INumber::try_from(-1e30).unwrap() < INumber::from(i64::MIN));
    assert!(INumber::try_from(99_999_999_000.0).unwrap() < INumber::from(99_999_999_001_u64));
}

#[test]
fn u64_above_i64_max_keeps_todays_value_conversions_order_and_hash() {
    let values = [
        1_u64 << 63,
        (1 << 63) + 1,
        0xFE00_0000_0000_0000,
        0xFFFF_FFFF_FFFF_F800,
        u64::MAX - 1,
        u64::MAX,
    ];
    for v in values {
        let number = INumber::from(v);
        let is_exact_f64 = (v as f64) as u128 == u128::from(v);
        let value = IValue::from(number.clone());
        let decoded = crate::decode(&crate::encode(&value)).expect("CBOR round trip");

        assert_eq!(exact(&number), Exact::UInt(v));
        assert!(!number.is_decimal() && !number.has_decimal_point(), "{v}");
        assert_eq!(number.to_u64(), Some(v));
        assert_eq!(number.to_i64(), None);
        assert_eq!(number.to_u32(), None);
        assert_eq!(number.to_f64(), is_exact_f64.then_some(v as f64), "{v}");
        assert_eq!(number.to_f64_lossy(), v as f64);
        assert_eq!(number.to_f32_lossy(), v as f64 as f32);
        assert_eq!(hash_of(&number), hash_of(&v), "hashes as the u64, as today");
        assert_eq!(format!("{number:?}"), v.to_string());
        assert_eq!(exact(&number.clone()), Exact::UInt(v));
        assert_eq!(crate::to_string(&value).expect("in memory"), v.to_string());
        assert_eq!(
            serde_json::to_string(&value).expect("serializes"),
            v.to_string()
        );
        assert_eq!(
            exact(decoded.as_number().expect("a number")),
            Exact::UInt(v)
        );
        assert!(
            INumber::from(i64::MAX) < number && float(1e30) > number,
            "{v}"
        );
        assert_eq!(
            number.cmp(&float(v as f64)),
            u128::from(v).cmp(&((v as f64) as u128)),
            "{v} against its nearest f64"
        );
        if v > 1 << 63 {
            assert!(INumber::from(v - 1) < number, "{v}");
        }
        if v < u64::MAX {
            assert!(number < INumber::from(v + 1), "{v}");
        }
        assert_eq!(
            boxed(&v.to_string()),
            number,
            "{v} equals its exact decimal"
        );
        assert!(boxed(&format!("{v}.5")) > number && boxed(&format!("{}.5", v - 1)) < number);
    }
}

#[test]
fn repr_is_decimal_and_debug_report_the_stored_kind() {
    #[rustfmt::skip]
    let cases: [(INumber, Exact); 10] = [
        (INumber::from(0), Exact::Int(0)), (INumber::from(-5), Exact::Int(-5)),
        (INumber::from(i64::MIN), Exact::Int(i64::MIN)), (INumber::from(i64::MAX), Exact::Int(i64::MAX)),
        (INumber::from(i64::MAX as u64), Exact::Int(i64::MAX)), (INumber::from(1_u64 << 63), Exact::UInt(1 << 63)),
        (INumber::from(u64::MAX), Exact::UInt(u64::MAX)), (float(1.5), Exact::Float(1.5_f64.to_bits())),
        (float(-0.0), Exact::Float((-0.0_f64).to_bits())), (float(5.0), Exact::Float(5.0_f64.to_bits())),
    ];
    for (number, want) in cases {
        assert!(!number.is_decimal(), "{want:?}");
        assert_eq!(exact(&number), want);
    }
    // From<Decimal> boxes the value as is, without classifying it.
    for text in ["0.1", "5", "0", "1e400", "0.10000000000000001"] {
        let number = boxed(text);

        assert!(number.is_decimal(), "{text}");
        assert_eq!(
            exact(&number),
            Exact::Decimal(dec(text).to_bid_le()),
            "{text}"
        );
        assert!(!format!("{number:?}").is_empty(), "{text}");
    }
    let decimal = classified("0.10000000000000001");
    assert!(matches!(decimal.repr(), NumberRepr::Decimal(d) if d == dec("0.10000000000000001")));
}

#[test]
fn a_decimal_has_no_exact_conversion_and_its_lossy_f64_is_nearest() {
    let inputs = [
        "0.10000000000000001",
        "1e400",
        "-1e400",
        "1e-400",
        "-1e-400",
        "9007199254740993",
        "1.00000095367431640625",
        "123456789012345678901234567.1",
    ];
    let numbers = inputs.iter().map(|text| classified(text));
    let unclassified = ["5", "0.5", "0"].iter().map(|text| boxed(text));
    for number in numbers.chain(unclassified) {
        let label = format!("{number:?}");

        assert!(number.is_decimal() && number.has_decimal_point(), "{label}");
        #[rustfmt::skip]
        let exact = [
            number.to_i64().is_some(), number.to_u64().is_some(), number.to_isize().is_some(),
            number.to_usize().is_some(), number.to_i8().is_some(), number.to_u8().is_some(),
            number.to_i16().is_some(), number.to_u16().is_some(), number.to_i32().is_some(),
            number.to_u32().is_some(), number.to_f64().is_some(), number.to_f32().is_some(),
            number.to_f16().is_some(), number.to_bf16().is_some(),
        ];
        assert_eq!(
            exact, [false; 14],
            "{label}: no exact conversion, in to_i64..to_bf16 order"
        );
    }
    for input in inputs {
        let number = classified(input);
        let want_f64: f64 = input.parse().expect("std parses every JSON number");

        assert_eq!(
            number.to_f64_lossy().to_bits(),
            want_f64.to_bits(),
            "{input}"
        );
    }
}

#[test]
fn a_decimal_hashes_as_the_int_u64_or_f64_it_equals() {
    // 2^100 * 10^13 = 5^13 * 2^113 and 2^100 * 10^22 = 5^22 * 2^122: 31 digits, so they stay
    // decimals, and an f64 holds them exactly.
    let two_pow_100 = "1267650600228229401496703205376";
    let five_pow_22 = 2_384_185_791_015_625_f64;
    let ten_pow_13_two_pow_100 = 5f64.powi(13) * 2f64.powi(113);
    #[rustfmt::skip]
    let cases: [(INumber, u64); 9] = [
        (classified(&format!("{two_pow_100}e13")), hash_of(&ten_pow_13_two_pow_100.to_bits())),
        (classified(&format!("{two_pow_100}e22")), hash_of(&(five_pow_22 * 2f64.powi(122)).to_bits())),
        (boxed("5"), hash_of(&5_i64)), (boxed("0"), hash_of(&0_i64)), (boxed("-0"), hash_of(&0_i64)),
        (classified("-9223372036854775808"), hash_of(&i64::MIN)),
        (classified("9223372036854775808"), hash_of(&(1_u64 << 63))),
        (boxed("0.5"), hash_of(&0.5_f64.to_bits())),
        (classified("1.00000095367431640625"), hash_of(&(1.0 + 2f64.powi(-20)).to_bits())),
    ];
    for (number, want) in cases {
        assert_eq!(hash_of(&number), want, "{number:?}");
    }
    assert!(classified(&format!("{two_pow_100}e22")).is_decimal());
}

#[test]
fn decimals_compare_by_exact_value_with_ints_u64s_and_floats() {
    let two_63 = 9_223_372_036_854_775_808.0_f64;
    let two_64 = 18_446_744_073_709_551_616.0_f64;
    #[rustfmt::skip]
    let equal_groups: Vec<Vec<INumber>> = vec![
        vec![INumber::from(0), float(0.0), float(-0.0), boxed("0"), boxed("-0"), classified("-0")],
        vec![INumber::from(5), float(5.0), boxed("5"), classified("5")],
        vec![INumber::from(i64::MIN), float(-two_63), classified("-9223372036854775808")],
        vec![INumber::from(1_u64 << 63), float(two_63), classified("9223372036854775808")],
        vec![INumber::from(u64::MAX), classified("18446744073709551615")],
        vec![float(two_64), classified("18446744073709551616")],
        vec![float(0.5), boxed("0.5")],
        vec![float(1.0 + 2f64.powi(-20)), classified("1.00000095367431640625")],
        vec![float(1e23), classified("99999999999999991611392")],
    ];
    for group in &equal_groups {
        for a in group {
            for b in group {
                assert_eq!(a, b);
                assert_eq!(hash_of(a), hash_of(b), "{a:?} == {b:?} must hash equal");
            }
        }
    }
    #[rustfmt::skip]
    let ascending_chains: Vec<Vec<INumber>> = vec![
        vec![
            boxed("0.1"), classified("0.1000000000000000055511151231257827"), float(0.1),
            classified("0.1000000000000000055511151231257828"), classified("0.10000000000000001"),
        ],
        vec![
            classified("0.3333333333333333148296162562473909"), float(1.0 / 3.0),
            classified("0.3333333333333333148296162562473910"),
            classified("0.3333333333333333333333333333333333"),
        ],
        vec![
            classified("4.940656458412465441765687928682213e-324"), float(5e-324),
            classified("4.940656458412465441765687928682214e-324"),
        ],
        vec![float(0.0), classified("1e-6176"), classified("1e-400"), float(5e-324)],
        vec![classified("-1e400"), float(-f64::MAX), INumber::from(i64::MIN), float(-1.5)],
        vec![
            INumber::from(i64::MAX), classified("9223372036854775807.000000000000001"),
            classified("9223372036854775807.5"), INumber::from(1_u64 << 63),
        ],
        vec![
            classified("18446744073709551614.5"), INumber::from(u64::MAX),
            classified("18446744073709551615.5"), float(two_64),
        ],
        vec![float(9007199254740992.0), classified("9007199254740993"), float(9007199254740994.0)],
        vec![classified("99999999999999991611391"), float(1e23), classified("99999999999999991611393")],
        vec![float(f64::MAX), classified("1.7976931348623158e308"), classified("1e400"), classified(MAX)],
    ];
    for chain in &ascending_chains {
        for (i, a) in chain.iter().enumerate() {
            for b in &chain[i + 1..] {
                assert_eq!(a.cmp(b), Ordering::Less, "{a:?} < {b:?}");
                assert_eq!(b.cmp(a), Ordering::Greater, "{b:?} > {a:?}");
                assert_ne!(a, b);
            }
        }
    }
}

/// 2^m * 10^j as an f64 (exact: 5^j < 2^53 for j <= 22) and as its decimal text, whose
/// coefficient 2^m has up to 34 digits for m <= 112.
fn power_of_two_times_ten(m: i32, j: i32) -> (f64, String) {
    (
        5f64.powi(j) * 2f64.powi(m + j),
        format!("{}e{j}", 1_u128 << m),
    )
}

fn fixed_mixed_numbers() -> Vec<INumber> {
    #[rustfmt::skip]
    let mut pool = vec![
        INumber::from(0), float(0.0), float(-0.0), INumber::from(-1), float(-1.5),
        INumber::from(i64::MIN), INumber::from(i64::MAX), INumber::from(1_u64 << 63),
        INumber::from(u64::MAX), float(9007199254740992.0),
        INumber::from(9_007_199_254_740_993_i64), float(1e30), float(-1e30), float(f64::MAX),
        float(-f64::MAX), float(5e-324), float(0.1), float(1.0 / 3.0), float(1e23),
    ];
    #[rustfmt::skip]
    let decimal_texts = [
        "0", "-0", "5", "0.1", "0.5", "0.10000000000000001",
        "0.1000000000000000055511151231257827", "0.1000000000000000055511151231257828",
        "0.3333333333333333333333333333333333", "1.00000095367431640625", "9007199254740993",
        "-9223372036854775808", "9223372036854775807.5", "9223372036854775808",
        "18446744073709551615", "18446744073709551615.5", "18446744073709551616",
        "99999999999999991611392", "4.940656458412465441765687928682214e-324", "1e-6176",
        "-1e-400", "1e400", "-1e400", MAX, NEG_MAX,
    ];
    for text in decimal_texts {
        pool.push(classified(text));
        pool.push(boxed(text));
    }
    for (two_exponent, ten_exponent) in [(100, 13), (100, 22), (112, 0), (90, 22)] {
        let (value, text) = power_of_two_times_ten(two_exponent, ten_exponent);
        pool.extend([float(value), classified(&text), boxed(&text)]);
    }
    pool
}

/// A dyadic fraction m / 2^j as an f64 and as its exact decimal text.
fn binary_fraction(rng: &mut StdRng) -> (f64, String) {
    let m: u32 = rng.gen_range(1..=1 << 24);
    let j: u32 = rng.gen_range(0..=36);
    let sign = if rng.gen_bool(0.5) { "-" } else { "" };
    let value = f64::from(m) / 2f64.powi(i32::try_from(j).expect("j <= 36"));
    let digits = u128::from(m) * 5_u128.pow(j);
    let value = if sign.is_empty() { value } else { -value };
    (value, format!("{sign}{digits}e-{j}"))
}

fn random_mixed_numbers(rng: &mut StdRng) -> Vec<INumber> {
    let mut pool = Vec::new();
    for _ in 0..40 {
        let int: i64 = match rng.gen_range(0..3) {
            0 => rng.gen_range(-1000..1000),
            1 => rng.gen(),
            _ => rng.gen_range(-(1_i64 << 53)..(1 << 53)),
        };
        pool.push(INumber::from(int));
        pool.push(
            Decimal::of(NumberRepr::Int(int))
                .expect("ints convert")
                .into(),
        );
        if (int as f64) as i128 == i128::from(int) {
            pool.push(float(int as f64));
        }

        let wide = rng.gen::<u64>() | (1 << 63);
        let wide_exact_f64 = wide & !0x7FF;
        pool.push(INumber::from(wide));
        pool.push(
            Decimal::of(NumberRepr::UInt(wide))
                .expect("u64 converts")
                .into(),
        );
        pool.extend([INumber::from(wide_exact_f64), float(wide_exact_f64 as f64)]);

        let x = random_finite_f64(rng);
        let shortest = Decimal::of(NumberRepr::Float(x)).expect("finite floats convert");
        pool.extend([float(x), INumber::from(shortest), shortest.into_inumber()]);

        let (fraction, fraction_text) = binary_fraction(rng);
        pool.extend([
            float(fraction),
            boxed(&fraction_text),
            classified(&fraction_text),
        ]);

        let decimal = random_decimal(rng);
        pool.extend([decimal.into_inumber(), INumber::from(decimal)]);

        let (value, text) = power_of_two_times_ten(rng.gen_range(90..=112), rng.gen_range(0..=22));
        pool.extend([float(value), classified(&text), boxed(&text)]);
    }
    pool
}

#[test]
fn mixed_number_order_is_a_total_order_consistent_with_eq_hash_and_the_nearest_f64() {
    let mut rng = StdRng::seed_from_u64(PROPERTY_SEED ^ 3);
    let mut pool = fixed_mixed_numbers();
    pool.extend(random_mixed_numbers(&mut rng));
    let hashes: Vec<u64> = pool.iter().map(hash_of).collect();

    for (i, a) in pool.iter().enumerate() {
        for (j, b) in pool.iter().enumerate() {
            let order = a.cmp(b);
            assert_eq!(order, b.cmp(a).reverse(), "antisymmetry: {a:?} vs {b:?}");
            assert_eq!(a.partial_cmp(b), Some(order), "{a:?} vs {b:?}");
            assert_eq!(a == b, order.is_eq(), "Eq agrees with Ord: {a:?} vs {b:?}");
            let (repr_a, repr_b) = (a.repr(), b.repr());
            assert_eq!(
                repr_a.partial_cmp(&repr_b),
                Some(order),
                "repr: {a:?} vs {b:?}"
            );
            assert_eq!(repr_a == repr_b, order.is_eq(), "repr Eq: {a:?} vs {b:?}");
            if a == b {
                assert_eq!(hashes[i], hashes[j], "Eq => Hash: {a:?} == {b:?}");
            }
            if a.to_f64_lossy() < b.to_f64_lossy() {
                assert!(a < b, "{a:?} < {b:?}: the nearest f64 is monotonic");
            }
        }
    }
    for _ in 0..100_000 {
        let a = &pool[rng.gen_range(0..pool.len())];
        let b = &pool[rng.gen_range(0..pool.len())];
        let c = &pool[rng.gen_range(0..pool.len())];
        if a <= b && b <= c {
            assert!(a <= c, "transitivity: {a:?} <= {b:?} <= {c:?}");
            assert_eq!(a == c, a == b && b == c, "{a:?} {b:?} {c:?}");
        }
    }
    let mut sorted = pool.clone();
    sorted.sort();
    for (i, a) in sorted.iter().enumerate() {
        for b in &sorted[i + 1..] {
            assert!(a <= b, "sorted order is consistent: {a:?} then {b:?}");
        }
    }
}

#[test]
fn from_a_decimal_classifies_it_like_a_parse() {
    // The shortest text of an f64 is stored as that f64; other text stays a decimal.
    for (text, want) in [
        ("0.5", Exact::Float(0.5_f64.to_bits())),
        ("15", Exact::Float(15_f64.to_bits())),
    ] {
        assert_eq!(exact(&INumber::from(dec(text))), want, "{text}");
    }
    let number = INumber::from(dec("0.10000000000000001"));
    assert_eq!(exact(&number), exact(&classified("0.10000000000000001")));
    assert!(number.is_decimal());
}

#[test]
fn narrow_lossy_conversions_of_a_decimal_take_the_f64_path_like_every_other_number() {
    // Just above the f16 (bf16) half-way point between 1 and its next value, with a nearest f64
    // on the half-way point: the f64 path rounds to even, as it does for an f64 input.
    let inputs = [
        "1.00048828125000001",
        "1.00390625000000001",
        "0.10000000000000001",
        "1e400",
        "-1e-400",
        "123456789012345678901234567.1",
    ];
    for text in inputs {
        let number = classified(text);
        let via_f64 = number.to_f64_lossy() as f32;

        assert!(number.is_decimal(), "{text}");
        assert_eq!(number.to_f32_lossy().to_bits(), via_f64.to_bits(), "{text}");
        assert_eq!(number.to_f16_lossy(), f16::from_f32(via_f64), "{text}");
        assert_eq!(number.to_bf16_lossy(), bf16::from_f32(via_f64), "{text}");
    }
}

#[test]
fn repr_orders_infinities_by_sign_and_leaves_nan_unordered() {
    let beyond_f64 = NumberRepr::Decimal(dec("1e400"));
    let negative_beyond_f64 = NumberRepr::Decimal(dec("-1e400"));
    let inf = NumberRepr::Float(f64::INFINITY);
    let neg_inf = NumberRepr::Float(f64::NEG_INFINITY);
    let nan = NumberRepr::Float(f64::NAN);

    assert_eq!(beyond_f64.partial_cmp(&inf), Some(Ordering::Less));
    assert_eq!(
        negative_beyond_f64.partial_cmp(&neg_inf),
        Some(Ordering::Greater)
    );
    assert_eq!(inf.partial_cmp(&beyond_f64), Some(Ordering::Greater));
    let others = [
        NumberRepr::Decimal(dec("1.00000000000000000001")),
        NumberRepr::Int(1),
        NumberRepr::UInt(u64::MAX),
        NumberRepr::Float(1.0),
        nan,
    ];
    for other in others {
        assert_eq!(other.partial_cmp(&nan), None, "{other:?}");
        assert_eq!(nan.partial_cmp(&other), None, "{other:?}");
        assert!(other != nan, "{other:?}");
    }
}

#[test]
fn repr_orders_a_uint_by_value_even_when_it_fits_i64() {
    assert_eq!(
        NumberRepr::Int(10).partial_cmp(&NumberRepr::UInt(5)),
        Some(Ordering::Greater)
    );
    assert_eq!(
        NumberRepr::UInt(5).partial_cmp(&NumberRepr::Int(10)),
        Some(Ordering::Less)
    );
    assert_eq!(NumberRepr::Int(5), NumberRepr::UInt(5));
    assert_eq!(
        NumberRepr::Int(-1).partial_cmp(&NumberRepr::UInt(0)),
        Some(Ordering::Less)
    );
}
