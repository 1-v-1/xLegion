//! Capability queries must not consume a prior CUDA error or cache an execution failure.

/// A query with an operation-specific list of expected capability refusals. Only an error
/// created by this query may be cleared. The callbacks also allow CPU-only regression tests.
fn check_with(
    name: &str,
    refused: &[i32],
    mut peek: impl FnMut() -> i32,
    call: impl FnOnce() -> i32,
    clear: impl FnOnce() -> i32,
) -> Result<bool, String> {
    let before = peek();
    if before != 0 {
        return Err(format!("{name}: prior CUDA error {before} (preserved)"));
    }
    let code = call();
    let after = peek();
    if after != 0 && after != code {
        return Err(format!(
            "{name}: pending CUDA error {after} (query returned {code}; preserved)"
        ));
    }
    if code == 0 {
        return Ok(true);
    }
    if !refused.contains(&code) {
        return Err(format!("{name}: CUDA error {code} (preserved)"));
    }
    if after == code {
        let cleared = clear();
        if cleared != code {
            return Err(format!(
                "{name}: CUDA error changed while clearing query error: {cleared}"
            ));
        }
    }
    tracing::warn!(
        probe = name,
        code,
        "CUDA capability refused; using fallback"
    );
    Ok(false)
}

#[cfg(feature = "cuda")]
pub(crate) fn check(
    name: &str,
    refused: &[i32],
    call: impl FnOnce() -> i32,
) -> Result<bool, String> {
    unsafe extern "C" {
        fn cudaPeekAtLastError() -> i32;
        fn cudaGetLastError() -> i32;
    }
    // SAFETY: thread-local CUDA error-slot queries, no pointers.
    check_with(
        name,
        refused,
        || unsafe { cudaPeekAtLastError() },
        call,
        || unsafe { cudaGetLastError() },
    )
}

#[cfg(feature = "cuda")]
pub(crate) fn required(name: &str, call: impl FnOnce() -> i32) -> Result<(), String> {
    check(name, &[], call).map(|_| ())
}

#[cfg(test)]
mod tests;
