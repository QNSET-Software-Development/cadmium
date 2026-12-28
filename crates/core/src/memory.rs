//! Whether there is memory for what is about to be built. Rust ends the process when an
//! allocation fails, with no message and no crash report, so a Texture Set too large for the
//! memory that is free must be found *before* it is built: then it is a message (or, for a
//! new import, a lower resolution to start at), not the application vanishing.
//!
//! The memory is asked of the allocator itself, by reserving the amount and releasing it at
//! once: no page is touched, so it costs nothing, and on Windows (where memory is committed
//! when it is allocated) the answer is exactly whether the real allocations would succeed.
//! Systems that hand out memory they do not have (Linux, by default) always answer yes, which
//! is no worse than not asking.

/// Bytes of memory per texel that building a Texture Set needs at its peak: the texel-to-
/// surface samples (16) and their grouping by triangle while they are gathered (16), the
/// nearest-triangle search of the gutter (8), each texel's state (1) and the surface
/// attributes computed from them (about 15).
pub const BUILD_BYTES_PER_TEXEL: u64 = 56;

/// The memory building a Texture Set of `texels` texels needs.
pub fn set_bytes(texels: u64) -> u64 {
    texels.saturating_mul(BUILD_BYTES_PER_TEXEL)
}

/// The environment variable that makes [`available`] answer as if only that many bytes could
/// be had, without allocating anything: for trying out the not-enough-memory paths.
pub const RAM_LIMIT_VARIABLE: &str = "CADMIUM_RAM_LIMIT";

#[cfg(test)]
thread_local! {
    static TEST_LIMIT: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with [`available`] answering, on this thread, as if only `limit` bytes could be
/// had.
#[cfg(test)]
pub fn with_limit<R>(limit: u64, f: impl FnOnce() -> R) -> R {
    TEST_LIMIT.with(|l| l.set(Some(limit)));
    let out = f();
    TEST_LIMIT.with(|l| l.set(None));
    out
}

fn pretend_limit() -> Option<u64> {
    #[cfg(test)]
    if let Some(limit) = TEST_LIMIT.with(std::cell::Cell::get) {
        return Some(limit);
    }
    std::env::var(RAM_LIMIT_VARIABLE).ok()?.trim().parse().ok()
}

/// Whether `bytes` more memory can be had now.
pub fn available(bytes: u64) -> bool {
    if let Some(limit) = pretend_limit() {
        return bytes <= limit;
    }
    let Ok(bytes) = usize::try_from(bytes) else {
        return false;
    };
    // Reserved and released at once (dropped here): nothing is written to it.
    Vec::<u8>::new().try_reserve_exact(bytes).is_ok()
}

/// `bytes` as "1.5 GB" or "320 MB".
pub fn size_label(bytes: u64) -> String {
    let mb = bytes as f64 / (1u64 << 20) as f64;
    if mb >= 1000.0 {
        format!("{:.1} GB", mb / 1024.0)
    } else {
        format!("{:.0} MB", mb.max(1.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_is_asked_for_without_being_taken() {
        // A little is there; more than any machine has is not (and asking does not end the
        // test, as allocating it would).
        assert!(available(1 << 20));
        assert!(!available(u64::MAX));
        assert!(!available(1 << 60));
        // An 8K Texture Set needs gigabytes, a 256^2 one next to nothing.
        assert!(set_bytes(8192 * 8192) > 3 << 30);
        assert!(set_bytes(256 * 256) < 4 << 20);
        assert_eq!(size_label(set_bytes(8192 * 8192)), "3.5 GB");
        assert_eq!(size_label(set_bytes(1024 * 1024)), "56 MB");
        // The limit for tests is this thread's only, and ends with the call.
        assert!(with_limit(100, || available(100) && !available(101)));
        assert!(available(101));
    }
}
