use super::*;

fn all(rows: i64) -> Vec<(i64, i64)> {
    chunks(rows).collect()
}

#[test]
fn steps_inside_the_limit_are_one_launch() {
    assert!(all(0).is_empty());
    assert!(all(-3).is_empty());
    assert_eq!(all(1), [(0, 1)]);
    assert_eq!(all(8192), [(0, 8192)]);
    assert_eq!(all(MAX_GRID_Y), [(0, MAX_GRID_Y)]);
}

#[test]
fn bigger_steps_split_at_the_limit() {
    assert_eq!(MAX_GRID_Y, 65_535);
    assert_eq!(all(65_536), [(0, 65_535), (65_535, 1)]);
    assert_eq!(all(65_537), [(0, 65_535), (65_535, 2)]);
    assert_eq!(all(2 * 65_535), [(0, 65_535), (65_535, 65_535)]);
    assert_eq!(all(131_072), [(0, 65_535), (65_535, 65_535), (131_070, 2)]);
}

#[test]
fn ranges_cover_every_row_once_in_order() {
    for rows in [
        2, 3, 65_534, 65_535, 65_536, 65_537, 131_071, 200_000, 262_144,
    ] {
        let mut next = 0;
        for (y0, n) in chunks(rows) {
            assert_eq!(y0, next, "{rows} rows");
            assert!(
                (1..=MAX_GRID_Y).contains(&n),
                "{rows} rows: a launch of {n}"
            );
            next = y0 + n;
        }
        assert_eq!(next, rows);
    }
}
