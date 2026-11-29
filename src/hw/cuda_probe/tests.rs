use super::check_with;
use std::cell::Cell;

#[test]
fn prior_errors_are_preserved_without_running_the_probe() {
    for prior in [1, 98, 700, 719] {
        let result = check_with(
            "probe",
            &[1, 98],
            || prior,
            || panic!("probe ran over a prior error"),
            || panic!("prior error cleared"),
        );
        assert!(result.unwrap_err().contains("prior CUDA error"));
    }
}

#[test]
fn only_the_probes_expected_error_is_cleared() {
    let slot = Cell::new(0);
    let result = check_with(
        "probe",
        &[1],
        || slot.get(),
        || {
            slot.set(1);
            1
        },
        || slot.replace(0),
    );
    assert_eq!(result, Ok(false));
    assert_eq!(slot.get(), 0);
}

#[test]
fn asynchronous_failures_are_not_unsupported() {
    for (code, pending) in [(700, 700), (1, 719), (0, 700), (719, 0)] {
        let slot = Cell::new(0);
        let result = check_with(
            "probe",
            &[1],
            || slot.get(),
            || {
                slot.set(pending);
                code
            },
            || panic!("execution error cleared"),
        );
        assert!(result.is_err());
        assert_eq!(slot.get(), pending);
    }
}

#[test]
fn success_and_refusal_without_a_pending_error_do_not_clear() {
    for (code, expected) in [(0, true), (1, false)] {
        assert_eq!(
            check_with(
                "probe",
                &[1],
                || 0,
                || code,
                || panic!("empty slot cleared")
            ),
            Ok(expected)
        );
    }
}
