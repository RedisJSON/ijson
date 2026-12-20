//! BID (IEEE 754 binary integer decimal) cells, the Dec128 CBOR payload, and the decQuad bridge
//! to decNumber.

use dec::Decimal128;
use decnumber_sys::{decQuad, decQuadFromBCD, DECQUAD_Pmax};

use super::Decimal;

/// decQuad.h's `DECFLOAT_Sign` (0x80000000), the sign argument of `decQuadFromBCD`.
const DECFLOAT_SIGN: i32 = i32::MIN;

impl Decimal {
    /// The IEEE 754-2008 binary integer decimal (BID) encoding of the reduced value, as
    /// little-endian bytes.
    #[must_use]
    pub fn to_bid_le(self) -> [u8; 16] {
        self.bits().to_le_bytes()
    }

    /// Decodes the BID little-endian bytes [`Decimal::to_bid_le`] gives, reduced. `None` for
    /// bytes no finite decimal128 encodes: ±infinity, NaNs, the large-coefficient form (exponent
    /// field `11...`, coefficient 2^113 and up, which BID reads as zero) and coefficients from
    /// 10^34.
    #[must_use]
    pub(crate) fn from_bid_le(bytes: [u8; 16]) -> Option<Self> {
        Self::from_bits(u128::from_le_bytes(bytes))
    }
}

impl Decimal {
    /// The value as a decQuad, for decNumber's power function.
    pub(super) fn to_dec(self) -> Decimal128 {
        let parts = self.parts();
        let sign = if parts.is_negative { DECFLOAT_SIGN } else { 0 };
        // Parts move the trailing zeros of a clamped coefficient into the exponent; the stored
        // fields are what decQuadFromBCD takes.
        let (exponent, mantissa) = self.exponent_and_mantissa();
        let digits = bcd_digits(mantissa.unsigned_abs());
        let mut quad = decQuad { bytes: [0; 16] };
        // SAFETY: decQuadFromBCD reads DECQUAD_Pmax bytes from `digits`, which holds exactly that
        // many, each in 0..=9; the exponent is an in-range q and the sign DECFLOAT_Sign or 0, as
        // its contract asks. It writes only `quad` and sets no status.
        unsafe { decQuadFromBCD(&mut quad, exponent, digits.as_ptr(), sign) };
        Decimal128::from_ne_bytes(quad.bytes)
    }

    /// Takes a finite decQuad and stores it reduced.
    pub(super) fn from_dec(value: Decimal128) -> Self {
        Self::rounded(
            value.is_signed(),
            value.coefficient().unsigned_abs(),
            false,
            i64::from(value.exponent()),
        )
        .expect("a finite decQuad is a decimal128")
    }
}

/// The DECQUAD_Pmax digits of a coefficient below 10^34, most significant first, one per byte.
fn bcd_digits(coefficient: u128) -> [u8; DECQUAD_Pmax] {
    const HALF_DIGITS: usize = DECQUAD_Pmax / 2;
    const EIGHT_DIGITS: u64 = 100_000_000;
    let half = 10_u128.pow(HALF_DIGITS as u32);
    let mut digits = [0; DECQUAD_Pmax];
    // u64 halves: dividing a u128 by 10 per digit costs several times more.
    let halves = if coefficient < half {
        // Skips the u128 division.
        [0, coefficient]
    } else {
        [coefficient / half, coefficient % half]
    };
    for (out, value) in digits.chunks_exact_mut(HALF_DIGITS).zip(halves) {
        let value = u64::try_from(value).expect("a half of a coefficient below 10^34");
        // 17 digits: the first, then two runs of eight.
        out[0] = u8::try_from(value / (EIGHT_DIGITS * EIGHT_DIGITS)).expect("a decimal digit");
        out[1..9].copy_from_slice(&eight_digits(value / EIGHT_DIGITS % EIGHT_DIGITS));
        out[9..].copy_from_slice(&eight_digits(value % EIGHT_DIGITS));
    }
    digits
}

/// The eight digits of a value below 10^8, most significant first, one per byte. Each step splits
/// every lane of the u64 into a quotient lane and a remainder lane, all lanes at once: by 10^4,
/// then 10^2, then 10. Dividing by 10 per digit would chain eight divisions.
fn eight_digits(value: u64) -> [u8; 8] {
    // Little-endian: the lower lane holds the more significant digits, which come first.
    let value = (value / 10_000) | ((value % 10_000) << 32);
    // x * 10486 >> 20 is x / 100 for x below 10^4.
    let hundreds = ((value * 10_486) >> 20) & 0x0000_007F_0000_007F;
    let value = hundreds | ((value - hundreds * 100) << 16);
    // x * 103 >> 10 is x / 10 for x below 100.
    let tens = ((value * 103) >> 10) & 0x000F_000F_000F_000F;
    let value = tens | ((value - tens * 10) << 8);
    value.to_le_bytes()
}
