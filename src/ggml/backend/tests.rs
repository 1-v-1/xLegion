use super::*;

/// A sibling is a backend of its own on the same device, and shares the record of which kept
/// graphs need initializing again: a reinit counted on one is seen by the other.
#[test]
fn sibling_shares_the_kept_state() {
    let a = Backend::cpu().expect("the CPU backend");
    let b = a.sibling().expect("a second CPU backend");
    assert_ne!(a.raw, b.raw);
    assert_eq!(a.device().name(), b.device().name());
    assert!(std::sync::Arc::ptr_eq(&a.kept_state, &b.kept_state));
    a.kept_state().reinits = (2, 5);
    assert_eq!(b.reinit_counts(), (2, 5));
    let c = Backend::cpu().expect("another CPU backend");
    assert_eq!(c.reinit_counts(), (0, 0));
}
