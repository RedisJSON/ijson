use half::{bf16, f16};
use serde::{
    ser::{
        Error as _, Impossible, SerializeMap, SerializeSeq, SerializeStruct,
        SerializeStructVariant, SerializeTuple, SerializeTupleStruct, SerializeTupleVariant,
    },
    Serialize, Serializer,
};
use serde_json::error::Error;

use crate::{
    array::{ArraySliceRef, TryCollect},
    Decimal, DestructuredRef, IArray, INumber, IObject, IString, IValue, NumberRepr,
    RecursionLimit,
};

/// The struct name serde_json gives a `RawValue`; its one field holds the raw JSON text.
const RAW_VALUE_TOKEN: &str = "$serde_json::private::RawValue";

/// Rounds an f64 to the given number of significant decimal digits.
#[inline]
fn round_to_sig_digits(val: f64, sig_digits: u32) -> f64 {
    // how many digits are left of the decimal point, minus one
    // OR: what power of 10 is this number closest to? (e.g. 100 -> 10^2, 0.001 -> 10^-3)
    let order_of_magnitude = val.abs().log10().floor() as i32;
    // Multiplier that shifts the desired significant digits into the integer part,
    // so that f64::round() can snap to the nearest integer and discard the rest.
    // e.g. for val=3.14, order_of_magnitude = 0, sig_digits=2: scale=10, so 3.14*10=31.4 → round→31 → 31/10=3.1
    let scale = 10f64.powi(sig_digits as i32 - 1 - order_of_magnitude);
    (val * scale).round() / scale
}

/// Finds an f64 value that, when formatted by ryu's f64 algorithm, produces
/// the shortest decimal string that still round-trips through the target
/// half-precision type (f16 or bf16).
///
/// ryu only supports f32/f64, and serde has no `serialize_f16`. Since f16/bf16
/// have far fewer distinct values than f32, there exist shorter representations
/// that uniquely identify the half value. For example, f16(0.3) = 0.300048828125,
/// and "0.3" parsed as f16 gives back the same bits — so "0.3" is valid.
///
/// The approach: try rounding to increasing significant digits until the
/// rounded value round-trips through the type. Then return that f64
/// value, so that `serialize_f64` (via ryu) reproduces it.
pub(crate) fn find_shortest_roundtrip_f64(f64_val: f64, roundtrips: impl Fn(f64) -> bool) -> f64 {
    if !f64_val.is_finite() || f64_val.fract() == 0.0 {
        return f64_val;
    }
    // With our usage(F16/BF16), the loop will need only ~4 iterations, since max significant digits needed is ~4
    // Example: f16(3.14159) stores 3.140625
    //   sig_digits=1 → 3.0  → f16(3.0)=3.0 ≠ 3.140625  ❌
    //   sig_digits=2 → 3.1  → f16(3.1)=3.099.. ≠ 3.140625  ❌
    //   sig_digits=3 → 3.14 → f16(3.14)=3.140625  ✅ → returns 3.14
    for sig_digits in 1..=5u32 {
        let rounded = round_to_sig_digits(f64_val, sig_digits);
        if roundtrips(rounded) {
            return rounded;
        }
    }
    f64_val
}

impl Serialize for IValue {
    #[inline]
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match self.destructure_ref() {
            DestructuredRef::Null => serializer.serialize_unit(),
            DestructuredRef::Bool(b) => serializer.serialize_bool(b),
            DestructuredRef::Number(n) => n.serialize(serializer),
            DestructuredRef::String(s) => s.serialize(serializer),
            DestructuredRef::Array(v) => v.serialize(serializer),
            DestructuredRef::Object(o) => o.serialize(serializer),
        }
    }
}

impl Serialize for INumber {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match self.repr() {
            NumberRepr::Int(v) => serializer.serialize_i64(v),
            NumberRepr::UInt(v) => serializer.serialize_u64(v),
            NumberRepr::Float(v) => serializer.serialize_f64(v),
            NumberRepr::Decimal(d) => d.serialize(serializer),
        }
    }
}

impl Serialize for Decimal {
    /// A serde_json `RawValue`: serde_json writes the exact text as a number. Other serializers
    /// see the `RawValue` struct: one field, named like the struct, holding the text.
    ///
    /// `serde_json::to_value` parses the text into a `serde_json::Number`: without serde_json's
    /// `arbitrary_precision` it rounds to the nearest f64, and fails outside the f64 range.
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        // What `RawValue::serialize` emits, without validating text that is a JSON number.
        let mut buf = [0; Decimal::JSON_TEXT_CAPACITY];
        let mut raw = serializer.serialize_struct(RAW_VALUE_TOKEN, 1)?;
        raw.serialize_field(RAW_VALUE_TOKEN, self.to_json_text(&mut buf))?;
        raw.end()
    }
}

impl Serialize for IString {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(self.as_str())
    }
}

impl Serialize for IArray {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match self.as_slice() {
            // Serialize typed float arrays with the shortest representation that
            // round-trips through the stored precision. Without this, all floats
            // would be promoted to f64 via INumber, and ryu's f64 algorithm would
            // emit unnecessarily long strings (e.g. "0.3" stored as f32 would
            // serialize as "0.30000001192092896" instead of "0.3").
            //
            // F32: serialize directly as f32 so ryu uses its f32 algorithm.
            // F16/BF16: ryu has no f16 mode and serde has no serialize_f16, so we
            // find the shortest decimal that round-trips through the half type and
            // pass the corresponding f64 value to serialize_f64.
            ArraySliceRef::F32(slice) => {
                let mut s = serializer.serialize_seq(Some(slice.len()))?;
                for &v in slice {
                    s.serialize_element(&v)?;
                }
                s.end()
            }
            ArraySliceRef::F16(slice) => {
                let mut s = serializer.serialize_seq(Some(slice.len()))?;
                for &v in slice {
                    let f64_val = f64::from(v);
                    let shortest = find_shortest_roundtrip_f64(f64_val, |p| f16::from_f64(p) == v);
                    s.serialize_element(&shortest)?;
                }
                s.end()
            }
            ArraySliceRef::BF16(slice) => {
                let mut s = serializer.serialize_seq(Some(slice.len()))?;
                for &v in slice {
                    let f64_val = f64::from(v);
                    let shortest = find_shortest_roundtrip_f64(f64_val, |p| bf16::from_f64(p) == v);
                    s.serialize_element(&shortest)?;
                }
                s.end()
            }
            // Each cell exactly, as a decimal scalar is.
            ArraySliceRef::Dec128(slice) => {
                let mut s = serializer.serialize_seq(Some(slice.len()))?;
                for &d in slice {
                    s.serialize_element(&d)?;
                }
                s.end()
            }
            ArraySliceRef::Heterogeneous(_)
            | ArraySliceRef::I8(_)
            | ArraySliceRef::U8(_)
            | ArraySliceRef::I16(_)
            | ArraySliceRef::U16(_)
            | ArraySliceRef::I32(_)
            | ArraySliceRef::U32(_)
            | ArraySliceRef::I64(_)
            | ArraySliceRef::U64(_)
            | ArraySliceRef::F64(_) => {
                let mut s = serializer.serialize_seq(Some(self.len() as usize))?;
                for v in self {
                    s.serialize_element(&v)?;
                }
                s.end()
            }
        }
    }
}

impl Serialize for IObject {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut m = serializer.serialize_map(Some(self.len() as usize))?;
        for (k, v) in self {
            m.serialize_entry(k, v)?;
        }
        m.end()
    }
}

pub struct ValueSerializer;

impl Serializer for ValueSerializer {
    type Ok = IValue;
    type Error = Error;

    type SerializeSeq = SerializeArray;
    type SerializeTuple = SerializeArray;
    type SerializeTupleStruct = SerializeArray;
    type SerializeTupleVariant = SerializeArrayVariant;
    type SerializeMap = SerializeObject;
    type SerializeStruct = SerializeStructValue;
    type SerializeStructVariant = SerializeObjectVariant;

    #[inline]
    fn serialize_bool(self, value: bool) -> Result<IValue, Self::Error> {
        Ok(value.into())
    }

    #[inline]
    fn serialize_i8(self, value: i8) -> Result<IValue, Self::Error> {
        Ok(value.into())
    }

    #[inline]
    fn serialize_i16(self, value: i16) -> Result<IValue, Self::Error> {
        Ok(value.into())
    }

    #[inline]
    fn serialize_i32(self, value: i32) -> Result<IValue, Self::Error> {
        Ok(value.into())
    }

    fn serialize_i64(self, value: i64) -> Result<IValue, Self::Error> {
        Ok(value.into())
    }

    #[inline]
    fn serialize_u8(self, value: u8) -> Result<IValue, Self::Error> {
        Ok(value.into())
    }

    #[inline]
    fn serialize_u16(self, value: u16) -> Result<IValue, Self::Error> {
        Ok(value.into())
    }

    #[inline]
    fn serialize_u32(self, value: u32) -> Result<IValue, Self::Error> {
        Ok(value.into())
    }

    #[inline]
    fn serialize_u64(self, value: u64) -> Result<IValue, Self::Error> {
        Ok(value.into())
    }

    #[inline]
    fn serialize_f32(self, value: f32) -> Result<IValue, Self::Error> {
        Ok(value.into())
    }

    #[inline]
    fn serialize_f64(self, value: f64) -> Result<IValue, Self::Error> {
        Ok(value.into())
    }

    #[inline]
    fn serialize_char(self, value: char) -> Result<IValue, Self::Error> {
        let mut buffer = [0_u8; 4];
        Ok(value.encode_utf8(&mut buffer).into())
    }

    #[inline]
    fn serialize_str(self, value: &str) -> Result<IValue, Self::Error> {
        Ok(value.into())
    }

    fn serialize_bytes(self, value: &[u8]) -> Result<IValue, Self::Error> {
        value
            .iter()
            .copied()
            .try_collect::<IArray>()
            .map(Into::into)
            .map_err(|_| Error::custom("Failed to allocate array"))
    }

    #[inline]
    fn serialize_unit(self) -> Result<IValue, Self::Error> {
        Ok(IValue::NULL)
    }

    #[inline]
    fn serialize_unit_struct(self, _name: &'static str) -> Result<IValue, Self::Error> {
        self.serialize_unit()
    }

    #[inline]
    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
    ) -> Result<IValue, Self::Error> {
        self.serialize_str(variant)
    }

    #[inline]
    fn serialize_newtype_struct<T>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<IValue, Self::Error>
    where
        T: ?Sized + Serialize,
    {
        value.serialize(self)
    }

    fn serialize_newtype_variant<T>(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<IValue, Self::Error>
    where
        T: ?Sized + Serialize,
    {
        let mut obj = IObject::new();
        obj.insert(variant, value.serialize(self)?)
            .map_err(|e| Error::custom(e.to_string()))?;
        Ok(obj.into())
    }

    #[inline]
    fn serialize_none(self) -> Result<IValue, Self::Error> {
        self.serialize_unit()
    }

    #[inline]
    fn serialize_some<T>(self, value: &T) -> Result<IValue, Self::Error>
    where
        T: ?Sized + Serialize,
    {
        value.serialize(self)
    }

    fn serialize_seq(self, len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        Ok(SerializeArray {
            array: IArray::with_capacity(len.unwrap_or(0))
                .map_err(|_| Error::custom("Failed to allocate array"))?,
        })
    }

    fn serialize_tuple(self, len: usize) -> Result<Self::SerializeTuple, Self::Error> {
        self.serialize_seq(Some(len))
    }

    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        len: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        self.serialize_seq(Some(len))
    }

    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        len: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        Ok(SerializeArrayVariant {
            name: variant.into(),
            array: IArray::with_capacity(len)
                .map_err(|_| Error::custom("Failed to allocate array"))?,
        })
    }

    fn serialize_map(self, len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        Ok(SerializeObject {
            object: IObject::with_capacity(len.unwrap_or(0))
                .map_err(|e| Error::custom(e.to_string()))?,
            next_key: None,
        })
    }

    fn serialize_struct(
        self,
        name: &'static str,
        len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        if name == RAW_VALUE_TOKEN {
            Ok(SerializeStructValue::RawValue(None))
        } else {
            self.serialize_map(Some(len))
                .map(SerializeStructValue::Object)
        }
    }

    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        len: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        Ok(SerializeObjectVariant {
            name: variant.into(),
            object: IObject::with_capacity(len).map_err(|e| Error::custom(e.to_string()))?,
        })
    }
}

pub struct SerializeArray {
    array: IArray,
}

pub struct SerializeArrayVariant {
    name: IString,
    array: IArray,
}

pub struct SerializeObject {
    object: IObject,
    next_key: Option<IString>,
}

pub struct SerializeObjectVariant {
    name: IString,
    object: IObject,
}

/// A struct is an object, except serde_json's `RawValue`, which is JSON text to read back.
pub enum SerializeStructValue {
    Object(SerializeObject),
    RawValue(Option<IValue>),
}

impl SerializeSeq for SerializeArray {
    type Ok = IValue;
    type Error = Error;

    fn serialize_element<T>(&mut self, value: &T) -> Result<(), Self::Error>
    where
        T: ?Sized + Serialize,
    {
        self.array
            .push(value.serialize(ValueSerializer)?)
            .map_err(|_| Error::custom("Failed to push to array"))?;
        Ok(())
    }

    fn end(self) -> Result<IValue, Self::Error> {
        Ok(self.array.into())
    }
}

impl SerializeTuple for SerializeArray {
    type Ok = IValue;
    type Error = Error;

    fn serialize_element<T>(&mut self, value: &T) -> Result<(), Self::Error>
    where
        T: ?Sized + Serialize,
    {
        SerializeSeq::serialize_element(self, value)
    }

    fn end(self) -> Result<IValue, Self::Error> {
        SerializeSeq::end(self)
    }
}

impl SerializeTupleStruct for SerializeArray {
    type Ok = IValue;
    type Error = Error;

    fn serialize_field<T>(&mut self, value: &T) -> Result<(), Self::Error>
    where
        T: ?Sized + Serialize,
    {
        SerializeSeq::serialize_element(self, value)
    }

    fn end(self) -> Result<IValue, Self::Error> {
        SerializeSeq::end(self)
    }
}

impl SerializeTupleVariant for SerializeArrayVariant {
    type Ok = IValue;
    type Error = Error;

    fn serialize_field<T>(&mut self, value: &T) -> Result<(), Self::Error>
    where
        T: ?Sized + Serialize,
    {
        self.array
            .push(value.serialize(ValueSerializer)?)
            .map_err(|_| Error::custom("Failed to push to array"))?;
        Ok(())
    }

    fn end(self) -> Result<IValue, Self::Error> {
        let mut object = IObject::new();
        object
            .insert(self.name, self.array)
            .map_err(|e| Error::custom(e.to_string()))?;

        Ok(object.into())
    }
}

impl SerializeMap for SerializeObject {
    type Ok = IValue;
    type Error = Error;

    fn serialize_key<T>(&mut self, key: &T) -> Result<(), Self::Error>
    where
        T: ?Sized + Serialize,
    {
        self.next_key = Some(key.serialize(ObjectKeySerializer)?);
        Ok(())
    }

    fn serialize_value<T>(&mut self, value: &T) -> Result<(), Self::Error>
    where
        T: ?Sized + Serialize,
    {
        // Panic because this indicates a bug in the program rather than an
        // expected failure.
        let key = self
            .next_key
            .take()
            .expect("serialize_value called before serialize_key");
        self.object
            .insert(key, value.serialize(ValueSerializer)?)
            .map_err(|e| Error::custom(e.to_string()))?;
        Ok(())
    }

    fn end(self) -> Result<IValue, Self::Error> {
        Ok(self.object.into())
    }
}

struct ObjectKeySerializer;

fn key_must_be_a_string() -> Error {
    Error::custom("Object key must be a string")
}

impl Serializer for ObjectKeySerializer {
    type Ok = IString;
    type Error = Error;

    type SerializeSeq = Impossible<IString, Error>;
    type SerializeTuple = Impossible<IString, Error>;
    type SerializeTupleStruct = Impossible<IString, Error>;
    type SerializeTupleVariant = Impossible<IString, Error>;
    type SerializeMap = Impossible<IString, Error>;
    type SerializeStruct = Impossible<IString, Error>;
    type SerializeStructVariant = Impossible<IString, Error>;

    #[inline]
    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
    ) -> Result<IString, Self::Error> {
        Ok(variant.into())
    }

    #[inline]
    fn serialize_newtype_struct<T>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<IString, Self::Error>
    where
        T: ?Sized + Serialize,
    {
        value.serialize(self)
    }

    fn serialize_bool(self, _value: bool) -> Result<IString, Self::Error> {
        Err(key_must_be_a_string())
    }

    fn serialize_i8(self, value: i8) -> Result<IString, Self::Error> {
        Ok(value.to_string().into())
    }

    fn serialize_i16(self, value: i16) -> Result<IString, Self::Error> {
        Ok(value.to_string().into())
    }

    fn serialize_i32(self, value: i32) -> Result<IString, Self::Error> {
        Ok(value.to_string().into())
    }

    fn serialize_i64(self, value: i64) -> Result<IString, Self::Error> {
        Ok(value.to_string().into())
    }

    fn serialize_u8(self, value: u8) -> Result<IString, Self::Error> {
        Ok(value.to_string().into())
    }

    fn serialize_u16(self, value: u16) -> Result<IString, Self::Error> {
        Ok(value.to_string().into())
    }

    fn serialize_u32(self, value: u32) -> Result<IString, Self::Error> {
        Ok(value.to_string().into())
    }

    fn serialize_u64(self, value: u64) -> Result<IString, Self::Error> {
        Ok(value.to_string().into())
    }

    fn serialize_f32(self, _value: f32) -> Result<IString, Self::Error> {
        Err(key_must_be_a_string())
    }

    fn serialize_f64(self, _value: f64) -> Result<IString, Self::Error> {
        Err(key_must_be_a_string())
    }

    #[inline]
    fn serialize_char(self, value: char) -> Result<IString, Self::Error> {
        let mut buffer = [0_u8; 4];
        Ok(value.encode_utf8(&mut buffer).into())
    }

    #[inline]
    fn serialize_str(self, value: &str) -> Result<IString, Self::Error> {
        Ok(value.into())
    }

    fn serialize_bytes(self, _value: &[u8]) -> Result<IString, Self::Error> {
        Err(key_must_be_a_string())
    }

    fn serialize_unit(self) -> Result<IString, Self::Error> {
        Err(key_must_be_a_string())
    }

    fn serialize_unit_struct(self, _name: &'static str) -> Result<IString, Self::Error> {
        Err(key_must_be_a_string())
    }

    fn serialize_newtype_variant<T>(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _value: &T,
    ) -> Result<IString, Self::Error>
    where
        T: ?Sized + Serialize,
    {
        Err(key_must_be_a_string())
    }

    fn serialize_none(self) -> Result<IString, Self::Error> {
        Err(key_must_be_a_string())
    }

    fn serialize_some<T>(self, _value: &T) -> Result<IString, Self::Error>
    where
        T: ?Sized + Serialize,
    {
        Err(key_must_be_a_string())
    }

    fn serialize_seq(self, _len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        Err(key_must_be_a_string())
    }

    fn serialize_tuple(self, _len: usize) -> Result<Self::SerializeTuple, Self::Error> {
        Err(key_must_be_a_string())
    }

    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        Err(key_must_be_a_string())
    }

    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        Err(key_must_be_a_string())
    }

    fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        Err(key_must_be_a_string())
    }

    fn serialize_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        Err(key_must_be_a_string())
    }

    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        Err(key_must_be_a_string())
    }
}

impl SerializeStruct for SerializeObject {
    type Ok = IValue;
    type Error = Error;

    fn serialize_field<T>(&mut self, key: &'static str, value: &T) -> Result<(), Self::Error>
    where
        T: ?Sized + Serialize,
    {
        SerializeMap::serialize_entry(self, key, value)
    }

    fn end(self) -> Result<IValue, Self::Error> {
        SerializeMap::end(self)
    }
}

impl SerializeStruct for SerializeStructValue {
    type Ok = IValue;
    type Error = Error;

    fn serialize_field<T>(&mut self, key: &'static str, value: &T) -> Result<(), Self::Error>
    where
        T: ?Sized + Serialize,
    {
        match self {
            Self::Object(object) => SerializeStruct::serialize_field(object, key, value),
            Self::RawValue(slot) => {
                let serde_json::Value::String(text) =
                    value.serialize(serde_json::value::Serializer)?
                else {
                    return Err(Error::custom("a RawValue field must be its JSON text"));
                };
                *slot = Some(raw_text_to_value(&text)?);
                Ok(())
            }
        }
    }

    fn end(self) -> Result<IValue, Self::Error> {
        match self {
            Self::Object(object) => SerializeStruct::end(object),
            Self::RawValue(value) => {
                value.ok_or_else(|| Error::custom("a RawValue must have its JSON text"))
            }
        }
    }
}

/// Reads raw JSON text: an integer-shaped number that fits i64 or u64 is that int, any other
/// number is classified (`15.0` is the f64 15), and anything else is a document, whose numbers
/// are read the same way.
fn raw_text_to_value(text: &str) -> Result<IValue, Error> {
    crate::parse_str(text, None, RecursionLimit::Default)
}

impl SerializeStructVariant for SerializeObjectVariant {
    type Ok = IValue;
    type Error = Error;

    fn serialize_field<T>(&mut self, key: &'static str, value: &T) -> Result<(), Self::Error>
    where
        T: ?Sized + Serialize,
    {
        self.object
            .insert(key, value.serialize(ValueSerializer)?)
            .map_err(|e| Error::custom(e.to_string()))?;
        Ok(())
    }

    fn end(self) -> Result<IValue, Self::Error> {
        let mut object = IObject::new();
        object
            .insert(self.name, self.object)
            .map_err(|e| Error::custom(e.to_string()))?;
        Ok(object.into())
    }
}

/// Converts an arbitrary type to an [`IValue`] using that type's [`serde::Serialize`]
/// implementation.
/// # Errors
///
/// Will return `Error` if `value` fails to serialize.
pub fn to_value<T>(value: T) -> Result<IValue, Error>
where
    T: Serialize,
{
    value.serialize(ValueSerializer)
}

#[cfg(test)]
mod tests;
