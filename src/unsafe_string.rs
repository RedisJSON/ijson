//! Functionality relating to the JSON string type

use hashbrown::HashSet;
use std::alloc::{alloc, dealloc, Layout, LayoutError};
use std::borrow::Borrow;
use std::cmp::Ordering;
use std::fmt::{self, Debug, Formatter};
use std::hash::Hash;
use std::mem::{self, transmute};
use std::num::NonZeroUsize;
use std::ops::Deref;
use std::ptr::{addr_of_mut, copy_nonoverlapping, NonNull};
use std::sync::{atomic::AtomicU32, Mutex, MutexGuard, OnceLock};

use crate::{
    thin::{ThinMut, ThinMutExt, ThinRef, ThinRefExt},
    value::{TypeTag, ALIGNMENT, TAG_SIZE_BITS},
    Defrag, DefragAllocator, IValue,
};

#[repr(align(8))]
struct Header {
    rc: AtomicU32,
    // We use 32 bits for the length, which allows up to 4 GiB (safely covers 512MB)
    len: u32,
}

trait HeaderRef<'a>: ThinRefExt<'a, Header> {
    fn len(&self) -> usize {
        self.len as usize
    }
    fn str_ptr(&self) -> *const u8 {
        // Safety: pointers to the end of structs are allowed
        unsafe { self.ptr().add(1).cast() }
    }
    fn bytes(&self) -> &'a [u8] {
        // Safety: Header `len` must be accurate
        unsafe { std::slice::from_raw_parts(self.str_ptr(), self.len()) }
    }
    fn str(&self) -> &'a str {
        // Safety: UTF-8 enforced on construction
        unsafe { std::str::from_utf8_unchecked(self.bytes()) }
    }
}

trait HeaderMut<'a>: ThinMutExt<'a, Header> {
    fn str_ptr_mut(mut self) -> *mut u8 {
        // Safety: pointers to the end of structs are allowed
        unsafe { self.ptr_mut().add(1).cast() }
    }
}

impl<'a, T: ThinRefExt<'a, Header>> HeaderRef<'a> for T {}
impl<'a, T: ThinMutExt<'a, Header>> HeaderMut<'a> for T {}

// Constants for inline string storage
const INLINE_STRING_MAX_LEN: usize = 7;
/// Check if a string can be stored inline
fn can_inline_string(s: &str) -> bool {
    let bytes = s.as_bytes();
    bytes.len() <= INLINE_STRING_MAX_LEN
}

enum StringCache {
    ThreadSafe(Mutex<HashSet<WeakIString>>),
    ThreadUnsafe(HashSet<WeakIString>),
}

static mut STRING_CACHE: OnceLock<StringCache> = OnceLock::new();

pub(crate) fn reinit_cache() {
    let s_c = get_cache_mut();
    match s_c {
        StringCache::ThreadUnsafe(s_c) => *s_c = HashSet::new(),
        StringCache::ThreadSafe(s_c) => {
            let mut s_c: std::sync::MutexGuard<'_, HashSet<WeakIString>> =
                s_c.lock().expect("Mutex lock should succeed");
            *s_c = HashSet::new();
        }
    }
}

pub(crate) fn init_cache(thread_safe: bool) -> Result<(), String> {
    let s_c = unsafe { &*addr_of_mut!(STRING_CACHE) };
    s_c.set(if thread_safe {
        StringCache::ThreadSafe(Mutex::new(HashSet::new()))
    } else {
        StringCache::ThreadUnsafe(HashSet::new())
    })
    .map_err(|_| "Cache is already initialized".to_owned())
}

fn get_cache_mut() -> &'static mut StringCache {
    let s_c = unsafe { &mut *addr_of_mut!(STRING_CACHE) };
    s_c.get_or_init(|| StringCache::ThreadUnsafe(HashSet::new()));
    s_c.get_mut().unwrap()
}

fn is_thread_safe() -> bool {
    match get_cache_mut() {
        StringCache::ThreadSafe(_) => true,
        StringCache::ThreadUnsafe(_) => false,
    }
}

enum CacheGuard {
    ThreadUnsafe(&'static mut HashSet<WeakIString>),
    ThreadSafe(MutexGuard<'static, HashSet<WeakIString>>),
}

impl CacheGuard {
    fn get_or_insert<'a>(
        &mut self,
        value: &str,
        f: Box<dyn FnOnce(&str) -> WeakIString + 'a>,
    ) -> &WeakIString {
        match self {
            CacheGuard::ThreadSafe(c_g) => c_g.get_or_insert_with(value, |val| f(val)),
            CacheGuard::ThreadUnsafe(c_g) => c_g.get_or_insert_with(value, |val| f(val)),
        }
    }

    #[cfg(test)]
    fn get_val(&self, val: &str) -> Option<&WeakIString> {
        match self {
            CacheGuard::ThreadSafe(c_g) => c_g.get(val),
            CacheGuard::ThreadUnsafe(c_g) => c_g.get(val),
        }
    }

    /// Removes the entry for this heap copy, if the cache holds it, with one hash and one probe.
    fn remove_copy(&mut self, copy: &ThisCopy<'_>) {
        match self {
            CacheGuard::ThreadSafe(c_g) => c_g.remove(copy),
            CacheGuard::ThreadUnsafe(c_g) => c_g.remove(copy),
        };
    }

    #[cfg(test)]
    fn check_if_empty(&self) -> bool {
        match self {
            CacheGuard::ThreadSafe(c_g) => c_g.is_empty(),
            CacheGuard::ThreadUnsafe(c_g) => c_g.is_empty(),
        }
    }

    #[cfg(test)]
    fn shrink(&mut self) {
        match self {
            CacheGuard::ThreadSafe(c_g) => c_g.shrink_to_fit(),
            CacheGuard::ThreadUnsafe(c_g) => c_g.shrink_to_fit(),
        }
    }
}

fn get_cache_guard() -> CacheGuard {
    let s_c = get_cache_mut();
    match s_c {
        StringCache::ThreadUnsafe(s_c) => CacheGuard::ThreadUnsafe(s_c),
        StringCache::ThreadSafe(s_c) => {
            CacheGuard::ThreadSafe(s_c.lock().expect("Mutex lock should succeed"))
        }
    }
}

struct WeakIString {
    ptr: NonNull<Header>,
}

impl PartialEq for WeakIString {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}
impl Eq for WeakIString {}
impl Hash for WeakIString {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        (**self).hash(state);
    }
}

/// Cache key for one particular heap copy: hashed like its text, so it probes the same slots
/// as the `WeakIString` entries, but equivalent only to the entry that points at this copy.
struct ThisCopy<'a> {
    text: &'a str,
    ptr: *const Header,
}
impl Hash for ThisCopy<'_> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.text.hash(state);
    }
}
impl hashbrown::Equivalent<WeakIString> for ThisCopy<'_> {
    fn equivalent(&self, key: &WeakIString) -> bool {
        std::ptr::eq(key.ptr.as_ptr(), self.ptr)
    }
}

impl Deref for WeakIString {
    type Target = str;
    fn deref(&self) -> &str {
        self.borrow()
    }
}

impl Borrow<str> for WeakIString {
    fn borrow(&self) -> &str {
        self.header().str()
    }
}
impl WeakIString {
    fn header(&self) -> ThinMut<'_, Header> {
        // Safety: pointer is always valid
        unsafe { ThinMut::new(self.ptr.as_ptr()) }
    }
    fn upgrade(&self) -> IString {
        unsafe {
            self.header()
                .rc
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            IString(IValue::new_ptr(
                self.ptr.as_ptr().cast::<u8>(),
                TypeTag::StringOrNull,
            ))
        }
    }
}

/// The `IString` type is an interned, immutable string, and is where this crate
/// gets its name.
///
/// Cloning an `IString` is cheap, and it can be easily converted from `&str` or
/// `String` types. Comparisons between `IString`s is a simple pointer
/// comparison.
///
/// The memory backing an `IString` is reference counted, so that unlike many
/// string interning libraries, memory is not leaked as new strings are interned.
/// Interning uses `DashSet`, an implementation of a concurrent hash-set, allowing
/// many strings to be interned concurrently without becoming a bottleneck.
///
/// Given the nature of `IString` it is better to intern a string once and reuse
/// it, rather than continually convert from `&str` to `IString`.
#[repr(transparent)]
#[derive(Clone)]
pub struct IString(pub(crate) IValue);

value_subtype_impls!(IString, into_string, as_string, as_string_mut);

static EMPTY_HEADER: Header = Header {
    len: 0,
    rc: AtomicU32::new(0),
};

impl IString {
    fn layout(len: usize) -> Result<Layout, LayoutError> {
        Ok(Layout::new::<Header>()
            .extend(Layout::array::<u8>(len)?)?
            .0
            .pad_to_align())
    }

    fn alloc<A: FnOnce(Layout) -> *mut u8>(s: &str, allocator: A) -> *mut Header {
        assert!((s.len()) < u32::MAX as usize);
        unsafe {
            let ptr = allocator(
                Self::layout(s.len()).expect("layout is expected to return a valid value"),
            )
            .cast::<Header>();
            ptr.write(Header {
                len: s.len() as u32,
                rc: AtomicU32::new(0),
            });
            let hd = ThinMut::new(ptr);
            copy_nonoverlapping(s.as_ptr(), hd.str_ptr_mut(), s.len());
            ptr
        }
    }

    fn dealloc<D: FnOnce(*mut u8, Layout)>(ptr: *mut Header, deallocator: D) {
        unsafe {
            let hd = ThinRef::new(ptr);
            let layout = Self::layout(hd.len()).unwrap();
            deallocator(ptr.cast::<u8>(), layout);
        }
    }

    fn intern_with_allocator<A: FnOnce(Layout) -> *mut u8>(s: &str, allocator: A) -> Self {
        if s.is_empty() {
            return Self::new();
        }

        let mut cache = get_cache_guard();

        let k = cache.get_or_insert(
            s,
            Box::new(|s| WeakIString {
                ptr: unsafe { NonNull::new_unchecked(Self::alloc(s, allocator)) },
            }),
        );
        k.upgrade()
    }

    /// Create an inline string by storing bytes in upper bits
    /// Safety: String must be < 8 bytes and valid UTF-8
    unsafe fn new_inline_string(s: &str) -> Self {
        // 1 byte for the tag(3 bits for tag and rest for the length), 7 bytes for the string.
        //
        // The handle is assembled in a register. The previous version filled a stack `[u8; 8]`
        // with a byte store and a variable-length `copy_from_slice` (a `memcpy` call for 1..=7
        // bytes) and then reloaded it as one word, which the compiler split into partial loads
        // that could not be forwarded from the preceding narrower stores (EXP-020).
        let bytes = s.as_bytes();
        let len = bytes.len();
        debug_assert!((1..=INLINE_STRING_MAX_LEN).contains(&len));

        // Text bytes in little-endian order: byte i of the string is bits 8*i..8*i+8 of `text`.
        let text: u64 = match len {
            // Two overlapping 4-byte loads cover 4..=7 bytes; the overlap holds identical bytes.
            4..=INLINE_STRING_MAX_LEN => {
                let lo = u32::from_le_bytes(bytes[..4].try_into().unwrap()) as u64;
                let hi = u32::from_le_bytes(bytes[len - 4..].try_into().unwrap()) as u64;
                lo | (hi << (8 * (len - 4)))
            }
            // 1..=3 bytes, one byte at a time.
            1..=3 => {
                let mut t = bytes[0] as u64;
                if len > 1 {
                    t |= (bytes[1] as u64) << 8;
                }
                if len > 2 {
                    t |= (bytes[2] as u64) << 16;
                }
                t
            }
            _ => unreachable!("an inline string holds 1..={} bytes", INLINE_STRING_MAX_LEN),
        };

        // Byte 0 holds the length above the tag bits, bytes 1..=len the text, the rest zero.
        // `from_le` reproduces `usize::from_ne_bytes` of that byte layout on every endianness
        // (a no-op on little-endian targets).
        let le = ((len as u64) << TAG_SIZE_BITS) | (text << 8);
        let data = usize::from_le(le as usize);

        Self(IValue::new_ptr(data as *mut u8, TypeTag::InlineString))
    }

    /// Converts a `&str` to an `IString` by interning it in the global string cache.
    #[must_use]
    pub fn intern(s: &str) -> Self {
        if s.is_empty() {
            return Self::new();
        } else if can_inline_string(s) {
            unsafe { Self::new_inline_string(s) }
        } else {
            Self::intern_with_allocator(s, |layout| unsafe { alloc(layout) })
        }
    }

    fn is_inline(&self) -> bool {
        (self.0.ptr_usize() % ALIGNMENT) == TypeTag::InlineString as usize
    }

    fn header(&self) -> ThinMut<'_, Header> {
        unsafe { ThinMut::new(self.0.ptr().cast()) }
    }

    /// Returns the length (in bytes) of this string.
    #[must_use]
    pub fn len(&self) -> usize {
        if self.is_inline() {
            let data = self.0.ptr_usize() as u64;
            let len_data = (data & 0xFF) >> TAG_SIZE_BITS;
            len_data as usize
        } else {
            self.header().len()
        }
    }

    /// Returns `true` if this is the empty string "".
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Extract string from inline storage
    /// Safety: Must be called on inline string(strings are valid UTF-8)
    unsafe fn extract_inline_str(&self) -> &str {
        let data_ptr = &self.0 as *const IValue as *const u8;
        let bytes: &[u8; 8] = transmute(data_ptr);
        str::from_utf8_unchecked(&bytes[1..self.len() + 1])
    }

    /// Obtains a `&str` from this `IString`. This is a cheap operation.
    #[must_use]
    pub fn as_str(&self) -> &str {
        if self.is_inline() {
            unsafe { self.extract_inline_str() }
        } else {
            self.header().str()
        }
    }

    /// Obtains a byte slice from this `IString`. This is a cheap operation.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        self.as_str().as_bytes()
    }

    /// Returns the empty string.
    #[must_use]
    pub fn new() -> Self {
        unsafe { IString(IValue::new_ref(&EMPTY_HEADER, TypeTag::StringOrNull)) }
    }

    pub(crate) fn clone_impl(&self) -> IValue {
        if self.is_empty() {
            Self::new().0
        } else if self.is_inline() {
            unsafe { self.0.raw_copy() }
        } else {
            self.header()
                .rc
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            unsafe { self.0.raw_copy() }
        }
    }

    fn drop_impl_with_deallocator<D: FnOnce(*mut u8, Layout)>(&mut self, deallocator: D) {
        if !self.is_empty() && !self.is_inline() {
            let hd = self.header();

            if is_thread_safe() {
                // Optimization for the thread safe case, we want to avoid locking the cache if the ref count
                // is not potentially going to reach zero.
                let mut rc = hd.rc.load(std::sync::atomic::Ordering::Relaxed);
                while rc > 1 {
                    match hd.rc.compare_exchange_weak(
                        rc,
                        rc - 1,
                        std::sync::atomic::Ordering::Relaxed,
                        std::sync::atomic::Ordering::Relaxed,
                    ) {
                        Ok(_) => return,
                        Err(new_rc) => rc = new_rc,
                    }
                }
            }

            let mut cache = get_cache_guard();
            if hd.rc.fetch_sub(1, std::sync::atomic::Ordering::Relaxed) == 1 {
                // Reference count reached zero, free the string
                // One hash and one probe, matching by address: after a cache reinit (active
                // defrag) the entry for this text may belong to a newer copy and must stay.
                cache.remove_copy(&ThisCopy {
                    text: hd.str(),
                    ptr: unsafe { self.0.ptr() }.cast(),
                });

                // Shrink the cache if it is empty in tests to verify no memory leaks
                #[cfg(test)]
                if cache.check_if_empty() {
                    cache.shrink();
                }
                Self::dealloc(unsafe { self.0.ptr().cast() }, deallocator);
            }
        }
    }

    pub(crate) fn drop_impl(&mut self) {
        self.drop_impl_with_deallocator(|ptr, layout| unsafe { dealloc(ptr, layout) });
    }

    pub(crate) fn mem_allocated(&self) -> f64 {
        if self.is_empty() || self.is_inline() {
            0.0
        } else {
            // SAFETY: `self` keeps a counted heap reference alive, so rc is nonzero.
            // Relaxed suffices for an estimate that may change with concurrent owners.
            Self::layout(self.len()).unwrap().size() as f64
                / self.header().rc.load(std::sync::atomic::Ordering::Relaxed) as f64
        }
    }

    /// Identity of this string's heap allocation: the untagged header address,
    /// the length in bytes and the number of live owners.
    ///
    /// `None` for the empty string and for strings of 7 bytes or fewer, which are
    /// stored inside the handle and have no allocation. All clones of a string
    /// report the same address. Use this instead of `as_ptr()`, which for an
    /// inline string points into the handle. Reads the header without writing
    /// it or touching the cache. The owner count is a relaxed snapshot.
    pub(crate) fn heap_identity(&self) -> Option<(NonZeroUsize, usize, usize)> {
        if self.is_inline() {
            return None;
        }
        let header = self.header();
        let len = header.len();
        if len == 0 {
            return None;
        }
        // SAFETY: the handle is neither inline nor empty, so it is tagged
        // `StringOrNull` and `ptr()` strips the tag to reach the header.
        let address = unsafe { self.0.ptr() } as usize;
        let owners = header.rc.load(std::sync::atomic::Ordering::Relaxed) as usize;
        NonZeroUsize::new(address).map(|address| (address, len, owners))
    }
}

impl Deref for IString {
    type Target = str;
    fn deref(&self) -> &str {
        self.as_str()
    }
}

impl Borrow<str> for IString {
    fn borrow(&self) -> &str {
        self.as_str()
    }
}

impl From<&str> for IString {
    fn from(other: &str) -> Self {
        Self::intern(other)
    }
}

impl From<&mut str> for IString {
    fn from(other: &mut str) -> Self {
        Self::intern(other)
    }
}

impl From<String> for IString {
    fn from(other: String) -> Self {
        Self::intern(other.as_str())
    }
}

impl From<&String> for IString {
    fn from(other: &String) -> Self {
        Self::intern(other.as_str())
    }
}

impl From<&mut String> for IString {
    fn from(other: &mut String) -> Self {
        Self::intern(other.as_str())
    }
}

impl From<IString> for String {
    fn from(other: IString) -> Self {
        other.as_str().into()
    }
}

impl PartialEq for IString {
    fn eq(&self, other: &Self) -> bool {
        if self.0.raw_eq(&other.0) {
            // if we have the same exact point we know they are equals.
            return true;
        }
        // otherwise we need to compare the strings.
        let s1 = self.as_str();
        let s2 = other.as_str();
        let res = s1 == s2;
        res
    }
}

impl PartialEq<str> for IString {
    fn eq(&self, other: &str) -> bool {
        self.as_str() == other
    }
}

impl PartialEq<IString> for str {
    fn eq(&self, other: &IString) -> bool {
        self == other.as_str()
    }
}

impl PartialEq<String> for IString {
    fn eq(&self, other: &String) -> bool {
        self.as_str() == other
    }
}

impl PartialEq<IString> for String {
    fn eq(&self, other: &IString) -> bool {
        self == other.as_str()
    }
}

impl Default for IString {
    fn default() -> Self {
        Self::new()
    }
}

impl Eq for IString {}
impl Ord for IString {
    fn cmp(&self, other: &Self) -> Ordering {
        if self == other {
            Ordering::Equal
        } else {
            self.as_str().cmp(other.as_str())
        }
    }
}
impl PartialOrd for IString {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Hash for IString {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.as_str().hash(state)
    }
}

impl Debug for IString {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        Debug::fmt(self.as_str(), f)
    }
}

impl<A: DefragAllocator> Defrag<A> for IString {
    fn defrag(mut self, defrag_allocator: &mut A) -> Self {
        let new = Self::intern_with_allocator(self.as_str(), |layout| unsafe {
            defrag_allocator.alloc(layout)
        });
        self.drop_impl_with_deallocator(|ptr, layout| unsafe {
            defrag_allocator.free(ptr, layout)
        });
        mem::forget(self);
        new
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mockalloc::record_allocs;

    // EXP-021: `drop` unregisters a heap string with one `take`; these pin the cases.
    #[test]
    fn drop_of_the_last_reference_removes_the_cache_entry() {
        let s = "EXP-021: a heap string, longer than seven bytes";
        let a = IString::intern(s);
        let b = IString::intern(s);
        assert_eq!(a.0.ptr_usize(), b.0.ptr_usize());
        drop(a);
        assert!(
            get_cache_guard().get_val(s).is_some(),
            "one reference is still alive"
        );
        drop(b);
        assert!(
            get_cache_guard().get_val(s).is_none(),
            "last reference must unregister"
        );
    }

    #[test]
    fn drop_of_a_stale_copy_keeps_the_live_copys_cache_entry() {
        // Active defrag: the cache is rebuilt and the string re-interned into a new copy
        // while the old copy is still alive; the old copy is freed afterwards.
        let s = "EXP-021: a string that active defrag moves";
        let old = IString::intern(s);
        crate::reinit_shared_string_cache();
        let new = IString::intern(s);
        assert_ne!(old.0.ptr_usize(), new.0.ptr_usize());
        drop(old);
        let again = IString::intern(s);
        assert_eq!(
            again.0.ptr_usize(),
            new.0.ptr_usize(),
            "the live copy's entry was removed"
        );
        drop(again);
        drop(new);
        assert!(get_cache_guard().get_val(s).is_none());
    }

    #[test]
    fn drop_of_a_copy_with_no_cache_entry_leaves_the_cache_alone() {
        let s = "EXP-021: a string whose entry was cleared by a cache rebuild";
        let old = IString::intern(s);
        crate::reinit_shared_string_cache();
        drop(old);
        assert!(get_cache_guard().get_val(s).is_none());
        let fresh = IString::intern(s);
        assert_eq!(fresh.as_str(), s);
        assert!(get_cache_guard().get_val(s).is_some());
        drop(fresh);
        assert!(get_cache_guard().get_val(s).is_none());
    }

    // The unit tests share one cache, which an earlier test may have initialized
    // without a lock, so this test runs again in a process of its own.
    #[test]
    fn stream_encoding_never_waits_for_the_cache_lock() {
        use crate::{IArray, IValue, StreamEncoder, StreamEncoderConfig};
        use std::sync::mpsc::channel;
        use std::time::Duration;

        const NAME: &str = "unsafe_string::tests::stream_encoding_never_waits_for_the_cache_lock";
        const CHILD: &str = "IJSON_UNIT_TEST_LOCKED_CACHE";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", NAME, "--test-threads=1"])
                .env(CHILD, "1")
                .output()
                .unwrap();
            let report = format!(
                "{}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(
                output.status.success() && report.contains("1 passed"),
                "{report}"
            );
            return;
        }

        init_cache(true).unwrap();
        let StringCache::ThreadSafe(cache) = &*get_cache_mut() else {
            unreachable!();
        };
        let shared = IString::intern("a string shared by two array slots");
        let doc: IValue = IArray::try_from(vec![
            IValue::from(shared.clone()),
            IValue::from(shared.clone()),
        ])
        .unwrap()
        .into();

        let mut encoder = StreamEncoder::new(StreamEncoderConfig {
            table_budget_bytes: 1 << 20,
        });
        // With the cache locked, interning or freeing a string would block.
        let guard = cache.lock().unwrap();
        let (sender, receiver) = channel();
        let used = std::thread::scope(|scope| {
            scope.spawn(|| {
                let used = encoder.encode_into(&mut Vec::new(), &doc);
                sender.send(used).unwrap();
            });
            let used = receiver.recv_timeout(Duration::from_secs(10));
            // Release the lock first, so that a blocked encoder can finish.
            drop(guard);
            used
        });
        let used = used.expect("encoding waited for the string cache");
        assert_eq!((used.defs, used.refs), (1, 1));
    }

    #[mockalloc::test]
    fn heap_identity_names_the_shared_allocation() {
        let first = IString::intern("heap identity of a long string");
        let (address, len, owners) = first.heap_identity().unwrap();
        assert_eq!((len, owners), (first.len(), 1));
        assert_eq!(address.get() % ALIGNMENT, 0);
        assert_eq!(
            first.as_ptr() as usize,
            address.get() + mem::size_of::<Header>()
        );
        let second = first.clone();
        assert_eq!(second.heap_identity(), Some((address, len, 2)));
        drop(second);
        assert_eq!(first.heap_identity(), Some((address, len, 1)));
        let other = IString::intern("another long string with other bytes");
        let (other_address, other_len, _) = other.heap_identity().unwrap();
        assert_ne!(other_address, address);
        assert_eq!(other_len, other.len());
    }

    #[test]
    fn heap_identity_ignores_the_empty_and_inline_strings() {
        assert_no_allocs(|| {
            for text in ["", "a", "hello", "1234567"] {
                assert_eq!(IString::intern(text).heap_identity(), None, "{text:?}");
            }
        });
        let eight = IString::intern("12345678");
        assert_eq!(eight.heap_identity().unwrap().1, 8);
    }

    fn assert_no_allocs<F: FnOnce()>(f: F) {
        let alloc_info = record_allocs(f);
        assert_eq!(
            alloc_info.num_allocs(),
            0,
            "Expected zero allocations, but {} occurred",
            alloc_info.num_allocs()
        );
    }

    #[test]
    fn test_inline_string_as_str() {
        assert_no_allocs(|| {
            let s = IString::intern("hello");
            assert_eq!(s.as_str(), "hello");
        });
    }

    #[mockalloc::test]
    fn can_intern() {
        let x = IString::intern("foofoofoo");
        let y = IString::intern("bar");
        let z = IString::intern("foofoofoo");

        assert_eq!(x.as_ptr(), z.as_ptr());
        assert_ne!(x.as_ptr(), y.as_ptr());
        assert_eq!(x.as_str(), "foofoofoo");
        assert_eq!(y.as_str(), "bar");
    }

    #[test]
    fn default_interns_string() {
        assert_no_allocs(|| {
            let x = IString::intern("");
            let y = IString::new();
            let z = IString::intern("foo");

            assert_eq!(x.as_ptr(), y.as_ptr());
            assert_ne!(x.as_ptr(), z.as_ptr());
        });
    }

    #[mockalloc::test]
    fn test_inline_strings() {
        // Test strings that should be stored inline (≤ 7 bytes)
        let short_strings = ["", "a", "hi", "hello", "world", "1234567", "12345678"];

        for s in &short_strings {
            let istr = IString::intern(s);

            if s.is_empty() {
                // Empty strings use static header, not inline
                assert!(!istr.is_inline());
            } else if s.len() <= INLINE_STRING_MAX_LEN {
                assert!(istr.is_inline(), "String '{}' should be inline", s);
                assert_eq!(istr.as_str(), *s);
                assert_eq!(istr.len(), s.len());
                assert_eq!(istr.as_bytes(), s.as_bytes());

                // Inline strings should have minimal memory overhead
                assert_eq!(istr.mem_allocated(), 0.0);
            } else {
                assert!(!istr.is_inline(), "String '{}' should not be inline", s);
            }
        }
    }

    #[mockalloc::test]
    fn test_heap_strings() {
        // Test strings that should be stored on heap (> 7 bytes)
        let long_string = "a".repeat(100);
        let long_strings = ["12345678", "toolongstring", &long_string];

        for s in &long_strings {
            let istr = IString::intern(s);
            assert!(!istr.is_inline(), "String '{}' should not be inline", s);
            assert_eq!(istr.as_str(), *s);
            assert_eq!(istr.len(), s.len());
            assert_eq!(istr.as_bytes(), s.as_bytes());

            // Heap strings should have memory overhead
            assert!(istr.mem_allocated() > 0.0);
        }
    }

    #[mockalloc::test]
    fn test_utf8_boundary_safety() {
        // Test that we don't inline strings that would break UTF-8 boundaries
        let emoji = "🦀"; // 4 bytes in UTF-8
        let multi_emoji = "🦀🔥"; // 8 bytes in UTF-8 - too long for inline

        let crab = IString::intern(emoji);
        assert!(crab.is_inline(), "Single emoji should be inline");
        assert_eq!(crab.as_str(), emoji);

        let fire_crab = IString::intern(multi_emoji);
        assert!(!fire_crab.is_inline(), "Two emojis should not be inline");
        assert_eq!(fire_crab.as_str(), multi_emoji);
    }

    #[test]
    fn test_inline_string_cloning() {
        assert_no_allocs(|| {
            let original = IString::intern("hello");
            assert!(original.is_inline());

            let cloned = original.clone();
            assert!(cloned.is_inline());
            assert_eq!(original.as_str(), cloned.as_str());

            // Both should point to the same inline data
            assert_eq!(original.0.ptr_usize(), cloned.0.ptr_usize());
        });
    }

    /// Reference construction of an inline handle: the stack byte-buffer algorithm that EXP-020
    /// replaced with register shifts. Both must produce bit-identical handles.
    fn inline_handle_reference(s: &str) -> usize {
        let bytes = s.as_bytes();
        let mut data_bytes = [0u8; 8];
        data_bytes[0] = (s.len() << TAG_SIZE_BITS) as u8;
        data_bytes[1..1 + bytes.len()].copy_from_slice(bytes);
        usize::from_ne_bytes(data_bytes) | TypeTag::InlineString as usize
    }

    fn hash_of<T: Hash>(t: &T) -> u64 {
        use std::hash::Hasher;
        let mut h = std::collections::hash_map::DefaultHasher::new();
        t.hash(&mut h);
        h.finish()
    }

    /// Every representation pair must agree with `str` on equality, hashing and ordering:
    /// inline/inline, inline/heap (a ≤ 7-byte string is never heap, so those are always
    /// unequal) and the 7/8-byte boundary.
    fn check_against_str(a_str: &str, a: &IString, b_str: &str, b: &IString) {
        assert_eq!(a == b, a_str == b_str, "{a_str:?} vs {b_str:?}");
        assert_eq!(a.cmp(b), a_str.cmp(b_str), "{a_str:?} vs {b_str:?}");
        assert_eq!(
            a.partial_cmp(b),
            a_str.partial_cmp(b_str),
            "{a_str:?} vs {b_str:?}"
        );
        if a_str == b_str {
            assert_eq!(hash_of(a), hash_of(b), "{a_str:?}");
        }
    }

    #[test]
    fn inline_handle_matches_reference_construction_for_every_length() {
        let samples = [
            "a",
            "ab",
            "abc",
            "abcd",
            "abcde",
            "abcdef",
            "abcdefg",
            "k37",
            "id",
            "\u{e9}",
            "\u{e9}t\u{e9}",
            "\u{1F980}",
            "\u{1F980}abc",
            "\u{1F525}\u{e9}",
            "\0\0\0",
            "\u{7f}\u{7f}\u{7f}\u{7f}\u{7f}\u{7f}\u{7f}",
            "\u{ff}\u{ff}\u{ff}",
            "\0a\0b\0c\0",
        ];
        let heap_str = "abcdefgh";
        let heap = IString::intern(heap_str);
        assert!(!heap.is_inline());
        for (n, s) in samples.iter().enumerate() {
            assert!((1..=INLINE_STRING_MAX_LEN).contains(&s.len()), "{s:?}");
            let i = IString::intern(s);
            assert!(i.is_inline(), "{s:?}");
            assert_eq!(i.0.ptr_usize(), inline_handle_reference(s), "{s:?}");
            assert_eq!(i.as_str(), *s);
            assert_eq!(i.len(), s.len());
            assert_eq!(i, IString::intern(s));
            assert_eq!(hash_of(&i), hash_of(&IString::intern(s)));
            check_against_str(s, &i, heap_str, &heap);
            for t in &samples[..n] {
                check_against_str(s, &i, t, &IString::intern(t));
            }
        }
        // 7 bytes is the last inline length; 8 bytes is heap and must compare unequal.
        let seven = IString::intern("abcdefg");
        assert!(seven.is_inline());
        check_against_str("abcdefg", &seven, heap_str, &heap);
    }

    #[test]
    fn inline_handle_round_trips_generated_strings_at_every_length() {
        // Deterministic LCG; 1..=7 byte strings mixing 1-, 2- and 3-byte UTF-8 sequences.
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut prev: Option<(String, IString)> = None;
        for _ in 0..4000 {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let len = (x >> 60) as usize % INLINE_STRING_MAX_LEN + 1;
            let mut s = String::new();
            while s.len() < len {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let c = char::from_u32((x >> 40) as u32 % 0xD800).unwrap();
                if s.len() + c.len_utf8() > len {
                    s.push((b'a' + (x >> 32) as u8 % 26) as char);
                } else {
                    s.push(c);
                }
            }
            assert_eq!(s.len(), len);
            let i = IString::intern(&s);
            assert!(i.is_inline(), "{s:?}");
            assert_eq!(i.0.ptr_usize(), inline_handle_reference(&s), "{s:?}");
            assert_eq!(i.as_str(), s);
            assert_eq!(i, IString::intern(&s));
            assert_eq!(hash_of(&i), hash_of(&IString::intern(&s)));
            let long_str = format!("{s}--------");
            let long = IString::intern(&long_str);
            assert!(!long.is_inline());
            check_against_str(&s, &i, &long_str, &long);
            if let Some((p_str, p)) = &prev {
                check_against_str(&s, &i, p_str, p);
            }
            prev = Some((s, i));
        }
    }
}
