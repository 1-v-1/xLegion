use super::*;
use crate::spec::adaptive::{AdaptiveState, geometric_gain};

/// One sequence gaining `1 + a + ... + a^k` from `k` drafts, for `k` in `0..=k_max`.
fn geo(a: f32, k_max: usize) -> Vec<Vec<f32>> {
    vec![(0..=k_max).map(|k| geometric_gain(a, k)).collect()]
}

/// A shape timed twice at `ms` (past its graph-building first step, which the policy times
/// again before it moves on).
fn steady(m: &mut DepthModel, rows: usize, ms: f64) {
    m.record_step(rows, ms);
    m.record_step(rows, ms);
}

#[test]
fn unmeasured_rows_are_interpolated_or_held() {
    let mut m = DepthModel::new(false);
    assert_eq!(m.step_ms(3), None);
    m.record_step(2, 10.0);
    m.record_step(6, 18.0);
    assert_eq!(m.step_ms(2), Some(10.0));
    assert_eq!(m.step_ms(4), Some(14.0));
    // Held at the nearest measured value outside the measured range.
    assert_eq!(m.step_ms(1), Some(10.0));
    assert_eq!(m.step_ms(9), Some(18.0));
    // A higher second sample does not count (the first step of a shape builds its graph, so
    // only a lower one replaces it); then EWMA, with spikes clipped at SPIKE x the mean.
    m.record_step(2, 20.0);
    assert_eq!(m.step_ms(2), Some(10.0));
    m.record_step(2, 11.0);
    assert!((m.step_ms(2).unwrap() - 10.2).abs() < 1e-9);
    m.record_step(2, 40.0);
    assert!((m.step_ms(2).unwrap() - (10.2 + EWMA * (SPIKE - 1.0) * 10.2)).abs() < 1e-9);
    let mut first_high = DepthModel::new(false);
    first_high.record_step(3, 30.0);
    first_high.record_step(3, 20.0);
    assert_eq!(first_high.step_ms(3), Some(20.0));
    // Per pass.
    m.record_passes(1, 4, 8.0);
    assert_eq!(m.pass_ms(1), Some(2.0));
    assert_eq!(m.pass_ms(3), Some(2.0));
}

#[test]
fn first_choice_is_moderate_then_follows_costs() {
    let mut m = DepthModel::new(false);
    assert_eq!(m.choose(&geo(0.8, 8), 8), FIRST_DEPTH);
    assert_eq!(m.choose(&[], 8), 0);
    assert_eq!(m.choose(&geo(0.8, 0), 0), 0);
    // A flat verify step and cheap passes: as deep as allowed, one step up per choice.
    for r in 1..=9 {
        steady(&mut m, r, 80.0);
    }
    m.record_passes(1, 1, 1.0);
    let climb: Vec<usize> = (0..8).map(|_| m.choose(&geo(0.9, 8), 8)).collect();
    assert_eq!(climb, [3, 4, 5, 6, 7, 8, 8, 8]);
    // Each row as expensive as the bonus token's whole step: no drafts, at once.
    let mut m = DepthModel::new(false);
    m.choose(&geo(0.5, 4), 4);
    for r in 1..=5 {
        steady(&mut m, r, 10.0 * r as f64);
    }
    m.record_passes(1, 1, 1.0);
    assert_eq!(m.choose(&geo(0.5, 4), 4), 0);
}

/// A fresh server (#1366, GB10 timings at 8K): each shape's first step builds its graph, so a
/// depth timed once is chosen once more before the policy moves on, and the climb compares
/// steady costs instead of build timings.
#[test]
fn a_shape_timed_once_is_timed_again_before_moving_on() {
    let gains = geo(0.8, 8);
    let mut m = DepthModel::new(false);
    let mut picks = vec![m.choose(&gains, 8)];
    m.record_step(3, 62.0);
    picks.push(m.choose(&gains, 8));
    m.record_step(3, 46.6);
    m.record_passes(1, 1, 0.3);
    picks.push(m.choose(&gains, 8));
    m.record_step(4, 64.2);
    picks.push(m.choose(&gains, 8));
    m.record_step(4, 51.2);
    picks.push(m.choose(&gains, 8));
    assert_eq!(picks, [2, 2, 3, 3, 4]);
    assert_eq!(m.step_ms(3), Some(46.6));
    assert_eq!(m.step_ms(4), Some(51.2));
    // Only once: a shape the next step did not time again (another shape ran) is not held.
    m.record_step(5, 70.0);
    let next = m.choose(&gains, 8);
    assert_eq!(next, 4);
    assert_ne!(m.choose(&gains, 8), 4, "held twice");
}

#[test]
fn a_head_that_takes_in_pays_a_pass_at_depth_zero() {
    for (take_in, want) in [(false, 0.1), (true, 1.0 / 12.0)] {
        let mut m = DepthModel::new(take_in);
        m.record_step(1, 10.0);
        m.record_passes(1, 1, 2.0);
        let t = m.throughput(&geo(0.5, 0), 0).unwrap();
        assert!((t - want).abs() < 1e-12, "take_in {take_in}: {t}");
    }
}

#[test]
fn a_block_drafter_pays_one_pass_at_every_depth() {
    let mut m = DepthModel::block();
    for r in 1..=8 {
        steady(&mut m, r, 80.0 + r as f64);
    }
    m.record_passes(1, 1, 12.0);
    for k in 0..=7 {
        let t = m.throughput(&geo(0.7, 7), k).unwrap();
        let want = geometric_gain(0.7, k) as f64 / (80.0 + (1 + k) as f64 + 12.0);
        assert!((t - want).abs() < 1e-9, "k {k}: {t} vs {want}");
    }
    // A flat verify step: as deep as allowed, where a head paying per draft stays shallower.
    let mut per_pass = DepthModel::new(true);
    for r in 1..=8 {
        steady(&mut per_pass, r, 80.0 + r as f64);
    }
    per_pass.record_passes(1, 1, 12.0);
    let settle = |m: &mut DepthModel| (0..12).map(|_| m.choose(&geo(0.8, 7), 7)).last();
    assert_eq!(settle(&mut m), Some(7));
    assert!(settle(&mut per_pass).unwrap() < 7);
}

#[test]
fn a_holding_block_drafter_pays_no_pass_at_depth_zero() {
    let mut m = DepthModel::block_holding();
    for r in 1..=8 {
        m.record_step(r, 80.0 + r as f64);
    }
    m.record_passes(1, 1, 12.0);
    let t0 = m.throughput(&geo(0.7, 7), 0).unwrap();
    assert!((t0 - 1.0 / 81.0).abs() < 1e-9, "{t0}");
    for k in 1..=7 {
        let t = m.throughput(&geo(0.7, 7), k).unwrap();
        let want = geometric_gain(0.7, k) as f64 / (80.0 + (1 + k) as f64 + 12.0);
        assert!((t - want).abs() < 1e-9, "k {k}: {t} vs {want}");
    }
}

#[test]
fn a_batch_adds_its_sequences_gains() {
    let mut m = DepthModel::new(false);
    m.record_step(2, 10.0);
    m.record_step(6, 20.0);
    m.record_passes(2, 1, 1.0);
    let gains = vec![vec![1.0, 1.5, 2.0], vec![1.0, 1.9, 2.7]];
    // Two sequences of three rows each: 6 rows.
    let t = m.throughput(&gains, 2).unwrap();
    assert!((t - (2.0 + 2.7) / (20.0 + 2.0)).abs() < 1e-6, "{t}");
}

#[test]
fn probes_alternate_around_the_best_depth() {
    let mut m = DepthModel::new(false);
    m.choose(&geo(0.9, 8), 8);
    for r in 1..=9 {
        steady(&mut m, r, 50.0);
    }
    m.record_passes(1, 1, 5.0);
    // Climbs while a step up gains more than HYSTERESIS (G(k) / (50 + 5 k) at 0.8: 5 gives
    // 0.0492, 6 0.0494), then probes.
    let gains = geo(0.8, 8);
    let picks: Vec<usize> = (0..3 * PROBE_EVERY).map(|_| m.choose(&gains, 8)).collect();
    assert_eq!(picks[..5], [3, 4, 5, 5, 5]);
    for (i, &k) in picks.iter().enumerate().skip(4) {
        let want = match (i + 1) % (2 * PROBE_EVERY) {
            0 => 4,
            n if n == PROBE_EVERY => 6,
            _ => 5,
        };
        assert_eq!(k, want, "choice {i}: {picks:?}");
    }
}

#[test]
fn small_differences_keep_the_current_depth() {
    let gains = geo(0.75, 6);
    let mut m = DepthModel::new(false);
    m.choose(&gains, 6);
    steady(&mut m, 3, 20.0);
    m.record_passes(1, 1, 2.0);
    // Flat at 20 ms: the policy goes deep first, up to where a step gains less than
    // HYSTERESIS (G(k) / (20 + 2 k) at 0.75: 4 gives 0.1090, 5 0.1095).
    let mut deep = 0;
    for _ in 0..4 {
        deep = m.choose(&gains, 6);
    }
    assert_eq!(deep, 4);
    // Costs that make a neighbour 1% better do not move it.
    let here = m.throughput(&gains, deep).unwrap();
    let step = gains[0][deep + 1] as f64 / (here * 1.01) - 2.0 * (deep + 1) as f64;
    m.record_step(2 + deep, step);
    assert!(m.throughput(&gains, deep + 1).unwrap() > here);
    assert_eq!(m.choose(&gains, 6), deep);
}

/// The whole policy (gain estimates from accepted chains, measured costs) against costs
/// measured on GB10 (Gemma 4 QAT Q4_0 with its Q8_0 assistant: verify step medians at
/// `--spec-fixed` depths, one assistant pass), with drafts accepted at rates that fall along
/// the chain: after a warm-up the depths it picks give within 3% of the best fixed depth's
/// tokens per millisecond, with the measurements jittered by +-3%.
#[test]
fn settles_within_three_percent_of_the_best_fixed_depth() {
    // Verify step (ms) by rows 1..=9, and one assistant pass.
    let moe_26b = ([12.5, 16.0, 17.9, 20.15, 22.1, 24.0, 25.8, 27.6, 29.4], 2.2);
    let dense_31b = ([82.0, 85.0, 85.3, 85.6, 85.3, 86.2, 87.1, 88.0, 102.7], 2.5);
    // Acceptance of draft i given drafts before it were accepted.
    let falling = [0.85, 0.8, 0.78, 0.74, 0.7, 0.68, 0.65, 0.62];
    let good = [0.95, 0.93, 0.92, 0.9, 0.9, 0.88, 0.86, 0.85];
    let poor = [0.5, 0.4, 0.35, 0.3, 0.3, 0.3, 0.3, 0.3];
    for (name, (verify, pass), accept) in [
        ("26B", moe_26b, falling),
        ("31B", dense_31b, falling),
        ("26B, good drafts", moe_26b, good),
        ("26B, poor drafts", moe_26b, poor),
        ("31B, good drafts", dense_31b, good),
        ("31B, poor drafts", dense_31b, poor),
    ] {
        // Expected tokens of a fixed depth, and the best fixed depth's tokens per ms.
        let gain = |k: usize| {
            (0..k)
                .scan(1.0f64, |p, i| {
                    *p *= accept[i];
                    Some(*p)
                })
                .sum::<f64>()
                + 1.0
        };
        let cost = |k: usize| verify[k] + pass * k as f64;
        let best = (0..=8).map(|k| gain(k) / cost(k)).fold(0.0, f64::max);
        let mut m = DepthModel::new(false);
        let mut seq = AdaptiveState::default();
        let mut x = 0x2545_f491_4f6c_dd1d_u64;
        let mut uniform = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 40) as f64 / (1u64 << 24) as f64
        };
        let (mut tokens, mut ms) = (0.0, 0.0);
        for step in 0..1500 {
            let gains = vec![(0..=8).map(|k| seq.gain(k)).collect::<Vec<f32>>()];
            let k = m.choose(&gains, 8);
            let accepted = (0..k).take_while(|&i| uniform() < accept[i]).count();
            seq.record_chain(k, k, accepted);
            let jitter = 1.0 + (uniform() - 0.5) * 0.06;
            m.record_step(1 + k, verify[k] * jitter);
            if k > 0 {
                m.record_passes(1, k, pass * k as f64 * jitter);
            }
            if step >= 100 {
                tokens += gain(k);
                ms += cost(k);
            }
        }
        let got = tokens / ms;
        assert!(
            got >= 0.97 * best,
            "{name}: {got:.4} tokens/ms against the best fixed depth's {best:.4}"
        );
    }
}

#[test]
fn drafts_go_on_while_the_head_is_confident_enough_to_pay_for_a_pass() {
    let gains = geo(0.8, 4);
    let mut m = DepthModel::new(false);
    // Nothing measured: the ceiling.
    assert_eq!(m.confidence_floor(&gains, 2, 0.5), 0.5);
    m.record_step(3, 20.0);
    m.record_passes(1, 1, 2.0);
    // 2.44 tokens per 24 ms: a pass costs 0.203 of a token's time. Calibrated at first (a draft
    // at confidence c is accepted with probability c): from the bucket whose middle beats it.
    assert!((2.0 * m.throughput(&gains, 2).unwrap() - 0.2033).abs() < 1e-3);
    assert_eq!(m.confidence_floor(&gains, 2, 0.5), 0.2);
    // Clamped to the ceiling and to MIN_CONFIDENCE.
    assert_eq!(m.confidence_floor(&gains, 2, 0.1), 0.1);
    let mut dense = DepthModel::new(false);
    dense.record_step(3, 2000.0);
    dense.record_passes(1, 1, 0.1);
    assert_eq!(dense.confidence_floor(&gains, 2, 0.5), MIN_CONFIDENCE);
    // Drafts at 0.2-0.3 turn out to be rejected: the floor rises above them.
    for _ in 0..40 {
        m.record_drafts(2, 2, &[0.9, 0.25], 1);
    }
    assert_eq!(m.confidence_floor(&gains, 2, 0.5), 0.3);
    // Only drafts up to the first rejection are judged: the third one here is not.
    let mut c = DepthModel::new(false);
    c.record_drafts(3, 3, &[0.95, 0.05, 0.05], 0);
    assert_eq!(
        c.calibration.judged[9],
        PRIOR_DRAFTS * CALIBRATION_DECAY + 1.0
    );
    assert_eq!(c.calibration.judged[0], PRIOR_DRAFTS);
}

/// Steps of 7 rows (one sequence at depth 6) costing `base + row` per drafted row, for 1 to 6
/// drafts in turn, `n` steps in all.
fn fill(m: &mut DepthModel, base: f64, row: f64, n: usize) {
    for i in 0..n {
        let drafted = 1 + i % 6;
        let ms = base + row * drafted as f64;
        m.record_step(7, ms);
        m.record_fill(7, drafted, ms);
    }
}

#[test]
fn a_drafted_row_is_priced_from_steps_of_one_shape() {
    let mut m = DepthModel::new(true);
    assert_eq!(m.row_ms(7), None);
    // The first two steps of a shape are left out (graph builds), then a few more are needed.
    fill(&mut m, 60.0, 2.0, 6);
    assert_eq!(m.row_ms(7), None);
    fill(&mut m, 60.0, 2.0, 24);
    assert!(
        (m.row_ms(7).unwrap() - 2.0).abs() < 1e-6,
        "{:?}",
        m.row_ms(7)
    );
    // Other shapes are not priced from it.
    assert_eq!(m.row_ms(5), None);
    // Steps that all drafted the same say nothing.
    let mut same = DepthModel::new(true);
    for _ in 0..30 {
        same.record_step(7, 70.0);
        same.record_fill(7, 4, 70.0);
    }
    assert_eq!(same.row_ms(7), None);
    // Padding that costs more than drafts (noise) prices a row at 0, not below.
    let mut neg = DepthModel::new(true);
    fill(&mut neg, 80.0, -1.0, 30);
    assert_eq!(neg.row_ms(7), Some(0.0));
    // A spike (a graph rebuilt) does not count.
    let mut spiky = DepthModel::new(true);
    fill(&mut spiky, 60.0, 2.0, 30);
    spiky.record_step(7, 200.0);
    spiky.record_fill(7, 6, 200.0);
    assert!((spiky.row_ms(7).unwrap() - 2.0).abs() < 1e-6);
}

#[test]
fn a_priced_row_raises_the_confidence_floor() {
    let gains = geo(0.8, 6);
    let mut m = DepthModel::new(true);
    m.record_passes(1, 1, 0.5);
    // Free drafted rows: the pass alone (72 ms steps and six 0.5 ms passes for 3.95 tokens: a
    // pass is 0.026 of a token's time, under the lowest bucket).
    fill(&mut m, 72.0, 0.0, 30);
    // 0 up to the fit's rounding (2e-14 on aarch64).
    let row = m.row_ms(7).expect("priced");
    assert!(row.abs() < 1e-9, "{row}");
    let free = m.confidence_floor(&gains, 6, 0.5);
    assert_eq!(free, MIN_CONFIDENCE);
    // Rows of 3 ms more than padding: a draft now costs 3.5 ms of a ~19 ms token.
    let mut dear = DepthModel::new(true);
    dear.record_passes(1, 1, 0.5);
    fill(&mut dear, 60.0, 3.0, 30);
    let t = dear.throughput(&gains, 6).unwrap();
    let row = dear.row_ms(7).unwrap();
    let want = Calibration::default().floor((0.5 * t + row * t) as f32);
    assert_eq!(dear.confidence_floor(&gains, 6, 0.5), want);
    assert!(want >= 0.2, "{want}");
    // Without the fit (--spec-row-cost off records none): the pass alone, as before.
    let mut off = DepthModel::new(true);
    off.record_passes(1, 1, 0.5);
    for i in 0..30 {
        off.record_step(7, 60.0 + 3.0 * (1 + i % 6) as f64);
    }
    assert_eq!(off.confidence_floor(&gains, 6, 0.5), MIN_CONFIDENCE);
}

/// A shape's price follows its fill fit to the drafts the head makes under that cap: a head
/// that stops after 2 drafts of 6 makes the 7-row shape cost what its padded steps cost, not
/// what its steps with 1 to 6 drafts averaged.
#[test]
fn a_shape_is_priced_at_the_drafts_the_head_makes() {
    let mut m = DepthModel::new(true);
    // No fit yet: the step average.
    steady(&mut m, 7, 70.0);
    assert_eq!(m.verify_ms(1, 6), Some(70.0));
    fill(&mut m, 60.0, 2.0, 30);
    let (slope, base) = m.buckets[0].fill[7].fit().expect("fitted");
    assert!((slope - 2.0).abs() < 1e-6, "{slope}");
    let step = m.step_ms(7).unwrap();
    // Nothing known of the head yet: every draft made.
    assert!((m.length.expected(6) - 6.0).abs() < 1e-9);
    let full = m.verify_ms(1, 6).unwrap();
    assert!((full - (step + 2.0 * (6.0 - base))).abs() < 1e-9, "{full}");
    // The head stops after 2 drafts (its confidence floor), whatever is accepted.
    for i in 0..60 {
        m.record_drafts(6, 2, &[], i % 3);
    }
    let two = m.length.expected(6);
    assert!((two - 2.0).abs() < 0.05, "{two}");
    let padded = m.verify_ms(1, 6).unwrap();
    assert!(
        (padded - (step + 2.0 * (two - base))).abs() < 1e-9,
        "{padded}"
    );
    assert!(padded < step && padded < full, "{padded} {step} {full}");
    // Within a cap of 1 it makes its one draft; the n-gram's drafts (cap 0) teach nothing.
    assert!((m.length.expected(1) - 1.0).abs() < 1e-3);
    m.record_drafts(0, 6, &[], 6);
    assert_eq!(m.length.expected(6), two);
    // A block drafter that drafts the whole cap stays at the full shape.
    let mut b = DraftLength::default();
    for _ in 0..60 {
        b.record(4, 4);
    }
    assert!((b.expected(4) - 4.0).abs() < 1e-9);
}

/// The step average is moved along the fit from the drafts behind that average (weighted as
/// the average weighs its steps), not from the fit's own slower mean: after 100 steps with 1
/// draft and 12 with 6, a shape costing `60 + 2 x drafted` is priced on that line.
#[test]
fn a_shape_is_moved_from_the_drafts_behind_its_step_average() {
    let mut m = DepthModel::new(true);
    // A graph build at 3 drafts, replaced by a cheaper second step at 1 draft.
    m.record_step(7, 90.0);
    m.record_fill(7, 3, 90.0);
    for i in 0..112 {
        let drafted = if i < 100 { 1 } else { 6 };
        let ms = 60.0 + 2.0 * drafted as f64;
        m.record_step(7, ms);
        m.record_fill(7, drafted, ms);
    }
    let (slope, base) = m.buckets[0].fill[7].fit().expect("fitted");
    assert!((slope - 2.0).abs() < 1e-6, "{slope}");
    let step = m.step_ms(7).unwrap();
    assert!((step - (60.0 + 2.0 * base)).abs() < 1e-9, "{step} {base}");
    // Every draft made: the full shape's cost (moved from the fit's own mean drafts, about
    // 2.2, it would be priced near 78.9).
    let full = m.verify_ms(1, 6).unwrap();
    assert!((full - 72.0).abs() < 1e-6, "{full}");
    // The head stops after 2 drafts: the padded shape's cost.
    for _ in 0..60 {
        m.record_drafts(6, 2, &[], 2);
    }
    let two = m.length.expected(6);
    let padded = m.verify_ms(1, 6).unwrap();
    assert!((padded - (60.0 + 2.0 * two)).abs() < 1e-6, "{padded} {two}");
}

/// Seven sequences decoding and one sequence verifying at depth 6 share the 7-row step
/// average: the decode steps move the drafts behind it too (at 0), so the verify shape is
/// still priced from where the average stands.
#[test]
fn decode_steps_move_the_drafts_behind_a_shared_step_average() {
    let mut m = DepthModel::new(true);
    for i in 0..40 {
        let drafted = if i % 2 == 0 { 1 } else { 6 };
        let ms = 60.0 + 2.0 * drafted as f64;
        m.record_step(7, ms);
        m.record_fill(7, drafted, ms);
    }
    let before = m.verify_ms(1, 6).unwrap();
    assert!((before - 72.0).abs() < 1e-6, "{before}");
    // Decode steps of seven sequences at the fit's 0-draft time.
    for _ in 0..30 {
        m.record_step(7, 60.0);
        m.record_decode_fill(7, 60.0);
    }
    let (slope, base) = m.buckets[0].fill[7].fit().expect("fitted");
    assert!((slope - 2.0).abs() < 1e-6, "{slope}");
    let step = m.step_ms(7).unwrap();
    assert!((step - (60.0 + 2.0 * base)).abs() < 1e-9, "{step} {base}");
    // With the baseline left at the verify steps' drafts, this would sit near 64.
    let after = m.verify_ms(1, 6).unwrap();
    assert!((after - 72.0).abs() < 1e-6, "{after}");
}

/// A bucket's step time is moved only by that bucket's fit: a long context timed twice (no fit
/// yet) keeps its own time rather than the short context's correction, and a bucket with
/// nothing borrows another's time and fit together.
#[test]
fn a_shape_is_priced_from_one_bucket() {
    let mut m = DepthModel::new(true);
    m.set_context(500);
    fill(&mut m, 60.0, 2.0, 30);
    let short = m.verify_ms(1, 6).unwrap();
    assert_ne!(short, m.step_ms(7).unwrap());
    m.set_context(13000);
    steady(&mut m, 7, 200.0);
    assert_eq!(m.verify_ms(1, 6), Some(200.0));
    m.set_context(5000);
    assert_eq!(m.verify_ms(1, 6), Some(short));
}

#[test]
fn pad_longest_prices_a_draft_as_a_whole_row() {
    // One sequence on a MoE whose rows each read their own experts (an RTX 4090, #1371): 6.3 ms
    // for one row, 1.5 ms more per row; a draft pass 0.5 ms.
    let gains = geo(0.8, 2);
    let steps = |m: &mut DepthModel| {
        m.record_passes(1, 1, 0.5);
        for _ in 0..4 {
            for rows in 1..=3 {
                m.record_step(rows, 6.3 + 1.5 * (rows - 1) as f64);
            }
        }
    };
    let mut padded = DepthModel::new(true);
    steps(&mut padded);
    // No fit of drafted rows within a shape: only the pass is charged.
    assert_eq!(padded.row_ms(3), None);
    let t = padded.throughput(&gains, 2).unwrap();
    let pass_only = Calibration::default().floor((0.5 * t) as f32);
    assert_eq!(padded.confidence_floor(&gains, 2, 0.5), pass_only);
    let mut longest = DepthModel::new(true).pad_longest(true);
    steps(&mut longest);
    let row = longest.added_row_ms(1, 2).expect("rows measured");
    assert!((row - 1.5).abs() < 1e-9, "{row}");
    assert_eq!(longest.added_row_ms(1, 0), None);
    let t = longest.throughput(&gains, 2).unwrap();
    let want = Calibration::default().floor((0.5 * t + row * t) as f32);
    assert_eq!(longest.confidence_floor(&gains, 2, 0.5), want);
    assert!(want > pass_only, "{want} {pass_only}");
    // The ceiling (--spec-p-min) still holds.
    assert_eq!(longest.confidence_floor(&gains, 2, 0.2), 0.2);
    // A depth that drafts is the cap, whatever the rows' times (a rarely reached shape timed
    // on its rebuilds), and none without one.
    longest.record_step(4, 40.0);
    let gains = geo(0.8, 3);
    for _ in 0..40 {
        assert_eq!(longest.choose(&gains, 3), 3);
    }
    assert_eq!(longest.choose(&gains, 0), 0);
    assert_eq!(longest.choose(&[], 3), 0);
    // Where no draft pays (dear rows, drafts rarely accepted), no depth.
    let mut dear = DepthModel::new(true).pad_longest(true);
    dear.record_passes(1, 1, 0.5);
    for _ in 0..4 {
        for rows in 1..=4 {
            dear.record_step(rows, 6.0 + 6.0 * (rows - 1) as f64);
        }
    }
    let poor = geo(0.1, 3);
    for _ in 0..8 {
        dear.choose(&poor, 3);
    }
    assert_eq!(dear.choose(&poor, 3), 0);
    // A batch keeps the policy by rows (every sequence pads to the longest draft).
    let mut batch = DepthModel::new(true).pad_longest(true);
    let mut plain = DepthModel::new(true);
    for m in [&mut batch, &mut plain] {
        m.record_passes(2, 1, 0.5);
        for _ in 0..4 {
            for rows in [2, 4, 6, 8] {
                m.record_step(rows, 6.0 + 1.5 * rows as f64);
            }
        }
    }
    let two = [geo(0.8, 3), geo(0.8, 3)].concat();
    for _ in 0..40 {
        assert_eq!(batch.choose(&two, 3), plain.choose(&two, 3));
        assert_eq!(
            batch.confidence_floor(&two, 2, 0.5),
            plain.confidence_floor(&two, 2, 0.5)
        );
    }
}

#[test]
fn context_buckets() {
    assert_eq!(context_bucket(0), 0);
    assert_eq!(context_bucket(4095), 0);
    assert_eq!(context_bucket(4096), 1);
    assert_eq!(context_bucket(8191), 1);
    assert_eq!(context_bucket(8192), 2);
    assert_eq!(context_bucket(13000), 2);
    assert_eq!(context_bucket(32768), 4);
}

/// Costs are kept per context: a long prompt's dear steps (a 13K-token needle) do not change
/// the short chats' costs or depth after it, and a bucket not yet measured borrows the nearest
/// one's costs (the shorter first).
#[test]
fn a_long_context_does_not_price_short_steps() {
    let mut m = DepthModel::new(false);
    m.set_context(500);
    m.choose(&geo(0.8, 3), 3);
    // Short: a verify row costs little.
    for r in 1..=4 {
        steady(&mut m, r, 30.0 + r as f64);
    }
    m.record_passes(1, 1, 1.4);
    let picks: Vec<usize> = (0..4).map(|_| m.choose(&geo(0.8, 3), 3)).collect();
    assert_eq!(*picks.last().unwrap(), 3, "{picks:?}");
    // A needle at 13K: every step dearer, a pass three times dearer.
    m.set_context(13000);
    assert_eq!(
        m.step_ms(4),
        Some(34.0),
        "an empty bucket borrows the nearest"
    );
    for _ in 0..20 {
        for r in 1..=4 {
            m.record_step(r, 40.0 + 10.0 * r as f64);
        }
        m.record_passes(1, 1, 4.5);
    }
    // Back to short chats: their own costs, their own depth.
    m.set_context(600);
    assert_eq!(m.step_ms(4), Some(34.0));
    assert!((m.pass_ms(1).unwrap() - 1.4).abs() < 1e-9);
    assert_eq!(m.choose(&geo(0.8, 3), 3), 3);
    // A context between them borrows the shorter bucket.
    m.set_context(5000);
    assert_eq!(m.step_ms(4), Some(34.0));
}

/// Depth 7 (8 rows) in a run, then depth 6 (7 rows) in a run, then a probe of depth 7 that
/// re-plans its graph (GB10 timings, #1385).
fn run_then_switch(m: &mut DepthModel) {
    for _ in 0..4 {
        m.record_step(8, 36.8);
    }
    for _ in 0..4 {
        m.record_step(7, 36.0);
    }
    m.record_step(8, 40.0);
}

#[test]
fn a_block_drafter_prices_a_shape_from_its_steady_steps() {
    let mut m = DepthModel::block();
    run_then_switch(&mut m);
    assert!((m.step_ms(8).unwrap() - 36.8).abs() < 1e-9);
    assert!((m.switch_ms(8) - 3.2).abs() < 1e-9);
    // Back at depth 6: its first step is a switch too (cheaper than its run here: no charge).
    m.record_step(7, 35.0);
    assert!((m.step_ms(7).unwrap() - 36.0).abs() < 1e-9);
    assert_eq!(m.switch_ms(7), 0.0);
    // Steady steps move the price as before.
    m.record_step(7, 37.0);
    assert!((m.step_ms(7).unwrap() - (36.0 + EWMA * (37.0 - 36.0))).abs() < 1e-9);
    // A shape never run twice in a row keeps every step's price.
    m.record_step(3, 50.0);
    m.record_step(7, 36.0);
    m.record_step(3, 45.0);
    assert_eq!(m.step_ms(3), Some(45.0));
}

#[test]
fn a_heads_switch_steps_keep_their_price() {
    // A MTP head prices every step (#1366: its 8-user policy relies on dear probes).
    let mut m = DepthModel::new(true);
    run_then_switch(&mut m);
    assert!((m.step_ms(8).unwrap() - (36.8 + EWMA * (40.0 - 36.8))).abs() < 1e-9);
    assert_eq!(m.switch_ms(8), 0.0);
}

#[test]
fn a_block_drafter_climbs_past_dear_switch_steps() {
    // One sequence whose chain holds deep: depth 7 pays at its steady price (36.8 ms against
    // 36.0 at depth 6), even with its switch cost, but not at the 40 ms its probes took.
    let gains = geo(0.9, 7);
    let mut m = DepthModel::block();
    run_then_switch(&mut m);
    for _ in 0..40 {
        m.record_step(7, 36.0);
        m.record_step(7, 36.0);
        m.record_step(8, 40.0);
    }
    m.record_passes(1, 1, 4.7);
    assert_eq!((0..20).map(|_| m.choose(&gains, 7)).last(), Some(7));
    let gain = |k: usize| geometric_gain(0.9, k) as f64;
    assert!(gain(7) / (40.0 + 4.7) < gain(6) / (36.0 + 4.7));
}

/// At depth 6 (7 rows, 36 ms steady) with depth 3 (4 rows, 32.5 ms steady) slightly better by
/// its steady price; with `switch` its first step after another shape took 8 ms more.
fn shallow_cheaper(switch: bool) -> (DepthModel, Vec<Vec<f32>>) {
    let mut m = DepthModel::block();
    for _ in 0..4 {
        m.record_step(4, 32.5);
    }
    for _ in 0..4 {
        m.record_step(7, 36.0);
    }
    if switch {
        m.record_step(4, 40.5);
        m.record_step(4, 32.5);
        m.record_step(7, 36.0);
        m.record_step(7, 36.0);
    }
    m.record_passes(1, 1, 4.7);
    m.current = Some(6);
    m.choices = 1;
    (m, vec![vec![1.0, 1.5, 2.0, 3.766, 3.8, 3.9, 4.0]])
}

#[test]
fn a_block_drafter_charges_the_switch_once_per_depth_change() {
    let (mut m, gains) = shallow_cheaper(true);
    assert!((m.step_ms(4).unwrap() - 32.5).abs() < 1e-9);
    assert!((m.switch_ms(4) - 8.0).abs() < 1e-9);
    // 3.766 / 37.2 beats 4 / 40.7 by more than the hysteresis, but not once 8 ms over
    // PROBE_EVERY steps is added.
    assert_eq!(m.choose(&gains, 6), 6);
    let (mut free, gains) = shallow_cheaper(false);
    assert_eq!(free.switch_ms(4), 0.0);
    assert_eq!(free.choose(&gains, 6), 3);
}

#[test]
fn a_block_drafters_probe_runs_two_steps() {
    // A flat verify step: the policy settles at 7, and its probes (6, every PROBE_EVERY
    // choices) run twice, the second a steady step of the probed shape.
    let price = |k: usize| 80.0 + (1 + k) as f64;
    let mut m = DepthModel::block();
    for r in 1..=8 {
        steady(&mut m, r, 80.0 + r as f64);
    }
    m.record_passes(1, 1, 12.0);
    let mut picks = Vec::new();
    for _ in 0..3 * PROBE_EVERY {
        let k = m.choose(&geo(0.8, 7), 7);
        m.record_step(1 + k, price(k));
        picks.push(k);
    }
    let s: String = picks.iter().map(|k| k.to_string()).collect();
    assert!(s.contains("7667"), "{s}");
    assert!(!s.contains("767"), "{s}");
    // A MTP head's probe stays a single step.
    let mut head = DepthModel::new(true);
    for r in 1..=8 {
        steady(&mut head, r, 80.0 + r as f64);
    }
    head.record_passes(1, 1, 0.1);
    let mut picks = Vec::new();
    for _ in 0..3 * PROBE_EVERY {
        let k = head.choose(&geo(0.99, 7), 7);
        head.record_step(1 + k, price(k));
        picks.push(k);
    }
    let s: String = picks.iter().map(|k| k.to_string()).collect();
    assert!(s.contains("767"), "{s}");
}

#[test]
fn a_block_drafter_climbs_on_a_smaller_margin_than_it_drops() {
    let at = |cur: usize| {
        let mut m = DepthModel::block();
        steady(&mut m, 7, 36.0);
        steady(&mut m, 8, 36.0);
        m.record_passes(1, 1, 4.7);
        m.current = Some(cur);
        m.choices = 1;
        m
    };
    // Depth 7 gains 1.5% over 6 at the same cost: past BLOCK_CLIMB, within HYSTERESIS.
    let up = vec![vec![1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.06]];
    assert_eq!(at(6).choose(&up, 7), 7);
    // The other way round it stays.
    let down = vec![vec![1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.06, 4.0]];
    assert_eq!(at(7).choose(&down, 7), 7);
}

/// Depth picks of a lone sequence over `steps` steps whose verify shapes cost 21.8 ms (3 rows)
/// and 22.5 ms (4 rows) in a run, 20 ms more right after another shape, and whose first two
/// steps of a shape build and initialize its graphs, the deeper one's second dearer (Gemma 4
/// 31B on two V100s with `--meta-co-init`, #1361: 59.9 and 43.0 ms, then 55.8 and 100.5 ms).
fn co_init_picks(m: &mut DepthModel, steps: usize) -> Vec<usize> {
    let gains = geo(0.8, 3);
    let mut seen = [0usize; 5];
    let mut last = None;
    let mut picks = Vec::new();
    for _ in 0..steps {
        let k = m.choose(&gains, 3);
        let rows = 1 + k;
        let mut ms = if rows == 4 { 22.5 } else { 21.8 };
        if last != Some(rows) {
            ms += 20.0;
        }
        ms += match (seen[rows], rows) {
            (0, _) => 30.0,
            (1, 4) => 80.0,
            (1, _) => 20.0,
            _ => 0.0,
        };
        seen[rows] += 1;
        last = Some(rows);
        m.record_step(rows, ms);
        if k > 0 {
            m.record_passes(1, k, k as f64);
        }
        picks.push(k);
    }
    picks
}

#[test]
fn a_co_initialized_head_prices_shapes_from_steady_steps() {
    let steps = 4 * PROBE_EVERY;
    let tail = |p: &[usize]| p[steps / 2..].iter().filter(|&&k| k == 3).count();
    // Every step priced: depth 3's shape keeps its build and switch timings (its probes are
    // all switch steps) and the policy stays at 2.
    let plain = co_init_picks(&mut DepthModel::new(false), steps);
    // Steady prices: a probe of depth 3 runs two steps, the second times it at 22.5 ms, and the
    // policy climbs there (2.95 / 25.5 ms against 2.44 / 23.8 ms).
    let mut m = DepthModel::new(false).steady_prices(true);
    let steady = co_init_picks(&mut m, steps);
    assert!(tail(&steady) >= steps / 2 - PROBE_EVERY / 2, "{steady:?}");
    assert!(tail(&plain) < PROBE_EVERY / 2, "{plain:?}");
    assert!((m.step_ms(4).unwrap() - 22.5).abs() < 1e-9);
}

/// A MTP head's depth climbs only where its chains were accepted through every draft of the
/// current depth often enough for one more draft to pay (#1371): flat verify steps and cheap
/// passes make depth 3 look best on the gain prior, but a head whose chains end at the first
/// draft stays at 2, and one whose chains fill the cap climbs.
#[test]
fn a_heads_depth_climbs_only_on_measured_acceptance() {
    let flat = |m: &mut DepthModel| {
        for r in 1..=9 {
            steady(m, r, 26.0);
        }
        m.record_passes(1, 1, 1.0);
    };
    let gains = geo(0.7, 8);
    let mut short = DepthModel::new(true);
    flat(&mut short);
    assert_eq!(short.choose(&gains, 8), FIRST_DEPTH);
    // No chain judged yet at depth 2: no climb.
    short.record_drafts(1, 1, &[], 1);
    assert_eq!(short.choose(&gains, 8), FIRST_DEPTH);
    for _ in 0..10 {
        short.record_drafts(2, 1, &[], 1);
    }
    assert_eq!(short.full.share(2), Some(0.0));
    // Measured: no second draft is accepted, so one sequence is held at depth 1.
    assert_eq!(short.choose(&gains, 8), 1);
    let mut long = DepthModel::new(true);
    flat(&mut long);
    assert_eq!(long.choose(&gains, 8), FIRST_DEPTH);
    for _ in 0..10 {
        long.record_drafts(2, 2, &[], 2);
    }
    assert_eq!(long.choose(&gains, 8), FIRST_DEPTH + 1);
    // Without any judged chain (and for block drafters) the climb is as before.
    let mut fresh = DepthModel::new(true);
    flat(&mut fresh);
    fresh.choose(&gains, 8);
    assert_eq!(fresh.choose(&gains, 8), FIRST_DEPTH + 1);
}

/// A MTP head keeps its depth per batch size (#1371): 4 sequences joining after one user's
/// long chains start at [`BATCH_FIRST_DEPTH`] and climb from there, and the one user's depth
/// is still there when the batch is back to one sequence.
#[test]
fn a_heads_depth_is_kept_per_batch_size() {
    let mut m = DepthModel::new(true);
    for r in 1..=40 {
        steady(&mut m, r, 30.0);
    }
    m.record_passes(1, 1, 0.5);
    let one = geo(0.9, 8);
    let picks: Vec<usize> = (0..8).map(|_| m.choose(&one, 8)).collect();
    assert_eq!(picks, [2, 3, 4, 5, 6, 7, 8, 8]);
    let four = [geo(0.9, 8), geo(0.9, 8), geo(0.9, 8), geo(0.9, 8)].concat();
    assert_eq!(m.choose(&four, 8), BATCH_FIRST_DEPTH);
    assert_eq!(m.choose(&one, 8), 8);
    assert_eq!(m.choose(&four, 8), BATCH_FIRST_DEPTH + 1);
}

/// The first draft's floor comes from first drafts alone (#1371): a head whose first drafts
/// at 0.2-0.5 are all accepted and whose further drafts there mostly are not keeps drafting
/// its first ones down to 0.2, while further drafts stop below 0.5.
#[test]
fn first_drafts_have_their_own_floor() {
    let mut m = DepthModel::new(true);
    for r in 1..=3 {
        steady(&mut m, r, 20.0);
    }
    m.record_passes(1, 1, 8.0);
    for _ in 0..30 {
        for c in [0.25, 0.35, 0.45] {
            m.record_drafts(1, 1, &[c], 1);
            for _ in 0..3 {
                m.record_drafts(2, 2, &[0.95, c], 1);
            }
        }
    }
    // A pass (8 ms) at 2.19 tokens per 36 ms: drafts accepted at least 49% of the time pay.
    let gains = geo(0.7, 2);
    assert_eq!(m.confidence_floor(&gains, 2, 0.9), 0.5);
    assert_eq!(m.first_floor(&gains, 2, 0.9), 0.2);
    // Nothing judged: both from the same prior.
    let fresh = DepthModel::new(true);
    assert_eq!(
        fresh.first_floor(&gains, 2, 0.9),
        fresh.confidence_floor(&gains, 2, 0.9)
    );
}

/// A MTP head skips a probe up that could not pay even with every chain accepted (#1371: a
/// 4-sequence step of a deeper shape costs ~10 ms more right after another shape on a GB10),
/// and still probes down; without judged chains it probes up as before.
#[test]
fn a_heads_probe_up_is_skipped_where_a_climb_cannot_pay() {
    let costs = |m: &mut DepthModel| {
        steady(m, 1, 20.0);
        steady(m, 2, 22.0);
        steady(m, 3, 40.0);
        m.record_passes(1, 1, 3.0);
    };
    let gains = geo(0.7, 2);
    let mut judged = DepthModel::new(true);
    costs(&mut judged);
    for i in 0..10 {
        judged.record_drafts(1, 1, &[], usize::from(i % 3 != 0));
    }
    let picks: Vec<usize> = (0..2 * PROBE_EVERY + 1)
        .map(|_| judged.choose(&gains, 2))
        .collect();
    assert_eq!(picks[0], FIRST_DEPTH);
    assert!(
        picks[1..2 * PROBE_EVERY].iter().all(|&k| k == 1),
        "{picks:?}"
    );
    assert_eq!(picks[2 * PROBE_EVERY], 0, "{picks:?}");
    let mut fresh = DepthModel::new(true);
    costs(&mut fresh);
    let picks: Vec<usize> = (0..PROBE_EVERY + 1)
        .map(|_| fresh.choose(&gains, 2))
        .collect();
    assert_eq!(picks[PROBE_EVERY], 2, "{picks:?}");
}

/// With several sequences, a MTP head's climb is priced at the measured share of chains
/// accepted through the further draft (#1371): chains that always end at draft 3 keep a batch
/// at depth 2 (one sequence stays there too: it climbs only on its own chains under its current
/// cap, and has none under cap 2). A batch's chains are its own: one sequence's do not let a
/// batch climb.
#[test]
fn a_batchs_climb_is_priced_at_the_measured_share_of_the_next_draft() {
    let setup = |seqs: usize| {
        let mut m = DepthModel::new(true);
        for r in 1..=8 {
            steady(&mut m, r, 30.0);
        }
        m.record_passes(1, 1, 1.0);
        m.batch = seqs;
        for _ in 0..10 {
            m.record_drafts(3, 3, &[], 2);
        }
        m
    };
    let mut one = setup(1);
    let gains = geo(0.9, 3);
    let picks: Vec<usize> = (0..3).map(|_| one.choose(&gains, 3)).collect();
    assert_eq!(picks, [2, 2, 2]);
    let two = [geo(0.9, 3), geo(0.9, 3)].concat();
    let mut batch = setup(2);
    let picks: Vec<usize> = (0..4).map(|_| batch.choose(&two, 3)).collect();
    assert_eq!(picks, [1, 2, 2, 2]);
    let mut after_one = setup(1);
    let picks: Vec<usize> = (0..4).map(|_| after_one.choose(&two, 3)).collect();
    assert_eq!(picks, [1, 1, 1, 1]);
}

/// One sequence's depth is held at 1 where its own chains say the second draft does not pay at
/// the measured step costs (#1371: a GB10 with Qwen4-35B-A3B, 1 x 3 rows 31.6 ms a step against
/// 25.5 at 1 x 2, 27% of the chains accepted through the second draft), though its gain
/// estimate (the second draft at the first one's rate) prices depth 2 higher. The next
/// sequence measures its own chains: one that copies its prompt climbs.
#[test]
fn one_sequences_depth_is_held_where_its_second_drafts_do_not_pay() {
    let mut m = DepthModel::new(true);
    for (rows, ms) in [(1, 20.0), (2, 22.4), (3, 25.6), (4, 30.8)] {
        steady(&mut m, rows, ms);
    }
    m.record_passes(1, 1, 3.1);
    let chat = geo(0.78, 3);
    m.one_sequence(1);
    assert_eq!(m.choose(&chat, 3), FIRST_DEPTH);
    for i in 0..20 {
        m.record_drafts(2, 2, &[], [2, 1, 1, 0][i % 4]);
    }
    let picks: Vec<usize> = (0..4).map(|_| m.choose(&chat, 3)).collect();
    assert_eq!(picks, [1, 1, 1, 1]);
    // The same sequence again keeps its chains.
    m.one_sequence(1);
    assert_eq!(m.choose(&chat, 3), 1);
    // A sequence that copies its prompt: depth 1 until its first drafts are measured, then a
    // climb on the best case, held where its second drafts are accepted.
    m.one_sequence(2);
    let copy = geo(0.95, 3);
    assert_eq!(m.choose(&copy, 3), 1);
    for _ in 0..5 {
        m.record_drafts(1, 1, &[], 1);
    }
    assert_eq!(m.choose(&copy, 3), 2);
    for _ in 0..5 {
        m.record_drafts(2, 2, &[], 2);
    }
    assert!(m.choose(&copy, 3) >= 2);
}

/// A batch of several sequences probes the depth above after [`EARLY_PROBE`] choices while its
/// chains under that cap are not measured (#1371: 4 users on a GB10 waited ~64 steps per depth
/// for two probes of 4 chains each), runs that probe two steps when its shape was not timed
/// yet, and climbs at once where the measured chains pay. Chains that end at the first draft
/// keep it at its depth, and it does not probe early again.
#[test]
fn a_batch_probes_up_early_while_the_next_draft_is_unmeasured() {
    let run = |second: usize| {
        let mut m = DepthModel::new(true);
        for r in 1..=8 {
            steady(&mut m, r, 40.0);
        }
        m.record_passes(4, 1, 1.0);
        let four = [geo(0.9, 3), geo(0.9, 3), geo(0.9, 3), geo(0.9, 3)].concat();
        let judge = |m: &mut DepthModel, cap: usize, accepted: usize| {
            for _ in 0..4 {
                m.record_drafts(cap, cap, &[], accepted);
            }
        };
        let (mut picks, mut deeper) = (Vec::new(), 0);
        for _ in 0..14 {
            let k = m.choose(&four, 3);
            picks.push(k);
            let ms = if k == 2 {
                // The probed shape's first step builds its graph.
                deeper += 1;
                if deeper == 1 { 60.0 } else { 44.0 }
            } else {
                40.0
            };
            m.record_step(4 * (1 + k), ms);
            judge(&mut m, k, if k == 2 { second } else { 1 });
        }
        picks
    };
    let pays = run(2);
    assert_eq!(pays[..7], [1, 1, 1, 1, 2, 2, 2], "{pays:?}");
    let stays = run(1);
    assert_eq!(stays[..6], [1, 1, 1, 1, 2, 2], "{stays:?}");
    assert!(stays[6..].iter().all(|&k| k == 1), "{stays:?}");
}

/// A sequence drafting alone after another keeps a quarter of its chains (#1371): a reply at
/// a depth whose chains filled the cap climbs on them at once, where a fresh start waited
/// some 5 steps per depth for its own.
#[test]
fn a_new_sequence_keeps_a_quarter_of_the_last_ones_chains() {
    let mut m = DepthModel::new(true);
    for r in 1..=5 {
        steady(&mut m, r, 30.0);
    }
    m.record_passes(1, 1, 1.0);
    m.one_sequence(1);
    assert_eq!(m.choose(&geo(0.9, 2), 2), FIRST_DEPTH);
    for _ in 0..60 {
        m.record_drafts(2, 2, &[], 2);
    }
    let (before, solo) = (m.full.tries[2], m.solo[2].n);
    m.one_sequence(2);
    assert!((m.full.tries[2] - NEW_SEQUENCE_KEEP * before).abs() < 1e-4);
    assert!((m.solo[2].n - NEW_SEQUENCE_KEEP * solo).abs() < 1e-4);
    assert_eq!(m.full.share(2), Some(1.0));
    assert_eq!(m.solo[2].tokens, 3.0);
    assert_eq!(m.choose(&geo(0.9, 3), 3), FIRST_DEPTH + 1);
    // The same sequence again keeps its counts as they are.
    let now = m.full.tries[2];
    m.one_sequence(2);
    assert_eq!(m.full.tries[2], now);
}

/// One sequence's depth is priced from the tokens its own last chains gained per cap, at the
/// measured cost of each depth's step (#1371: a GB10 with Qwen4-35B-A3B NVFP4, a code reply
/// whose 1 x 4 steps gained 3.3 tokens in 39.3 ms ran at depth 2, 2.2 tokens in 35.6 ms, on a
/// long average of its chains). Chains that fill depth 2 climb it to 3, chains under cap 3
/// that pay keep it there, and a stretch whose chains end at the first draft takes it back
/// down only after [`HOLD_MIN_CHAINS`] of them.
#[test]
fn one_sequence_is_priced_from_its_own_chains_per_cap() {
    let mut m = DepthModel::new(true);
    for (rows, ms) in [(1, 28.0), (2, 30.0), (3, 31.5), (4, 33.5)] {
        steady(&mut m, rows, ms);
    }
    m.record_passes(1, 1, 2.0);
    let code = geo(0.8, 3);
    m.one_sequence(1);
    assert_eq!(m.choose(&code, 3), FIRST_DEPTH);
    // Under 4 chains at depth 2: no climb yet.
    for _ in 0..3 {
        m.record_drafts(2, 2, &[], 2);
    }
    assert_eq!(m.choose(&code, 3), 2);
    for _ in 0..3 {
        m.record_drafts(2, 2, &[], 2);
    }
    assert_eq!(m.choose(&code, 3), 3);
    // Chains that pay at depth 3 (3.3 tokens in 39.5 ms against 2.6 in 35.5): held there.
    for i in 0..12 {
        m.record_drafts(3, 3, &[], [3, 3, 1][i % 3]);
    }
    assert!(m.solo[3].n >= HOLD_MIN_CHAINS);
    assert_eq!(m.choose(&code, 3), 3);
    // Chains that end at the first draft: no drop on a few of them.
    let mut m2 = DepthModel::new(true);
    for (rows, ms) in [(1, 28.0), (2, 30.0), (3, 31.5), (4, 33.5)] {
        steady(&mut m2, rows, ms);
    }
    m2.record_passes(1, 1, 2.0);
    m2.one_sequence(1);
    m2.choose(&code, 3);
    for _ in 0..6 {
        m2.record_drafts(2, 2, &[], 2);
    }
    assert_eq!(m2.choose(&code, 3), 3);
    for _ in 0..7 {
        m2.record_drafts(3, 3, &[], 1);
    }
    assert_eq!(m2.choose(&code, 3), 3);
    for _ in 0..3 {
        m2.record_drafts(3, 3, &[], 1);
    }
    assert_eq!(m2.choose(&code, 3), 2);
}

/// A climb is priced at how often a draft past a chain that filled the cap was accepted, once
/// measured: one sequence whose third drafts are rarely accepted stays at depth 2 though its
/// chains fill depth 2, until a new sequence's own chains say otherwise.
#[test]
fn one_sequences_climb_is_priced_at_the_measured_next_draft() {
    let mut m = DepthModel::new(true);
    for (rows, ms) in [(1, 28.0), (2, 30.0), (3, 31.5), (4, 33.5)] {
        steady(&mut m, rows, ms);
    }
    m.record_passes(1, 1, 2.0);
    let code = geo(0.8, 3);
    m.one_sequence(1);
    m.choose(&code, 3);
    // Chains under cap 3 that fill draft 2 and never draft 3.
    for _ in 0..10 {
        m.record_drafts(3, 3, &[], 2);
    }
    assert_eq!(m.full.next_rate(3), Some(0.0));
    for _ in 0..8 {
        m.record_drafts(2, 2, &[], 2);
    }
    assert_eq!(m.choose(&code, 3), 2);
    // A new sequence: the last one's chains weigh a quarter, too few to price draft 3.
    m.one_sequence(2);
    assert_eq!(m.full.next_rate(3), None);
    for _ in 0..8 {
        m.record_drafts(2, 2, &[], 2);
    }
    assert_eq!(m.choose(&code, 3), 3);
}

/// One cycle of one sequence at depth `k`: the choice, a verify step of its shape alone that
/// took `step_ms`, and `ms` until the next choice.
fn cycle(m: &mut DepthModel, k: usize, step_ms: f64, ms: f64) {
    m.cycle_of = Some(k);
    m.record_step(1 + k, step_ms);
    m.record_cycle(ms);
}

/// A cycle is timed only for the depth chosen, after a verify step of its shape alone, and
/// what it takes more than the modelled step is the host's share of a step.
#[test]
fn a_cycle_is_timed_only_after_its_own_shape() {
    let mut m = DepthModel::new(true);
    for (rows, ms) in [(1, 12.0), (2, 14.0), (3, 16.4)] {
        steady(&mut m, rows, ms);
    }
    m.record_passes(1, 1, 1.0);
    m.one_sequence(1);
    assert_eq!(m.choose(&geo(0.7, 2), 2), FIRST_DEPTH);
    // The first step at a depth (a switch) is not timed, the next one at the same depth is.
    assert_eq!(m.cycle_of, None);
    m.record_step(1 + FIRST_DEPTH, 16.4);
    m.record_cycle(18.0);
    let k = m.choose(&geo(0.7, 2), 2);
    assert_eq!(m.cycle_of, (k == FIRST_DEPTH).then_some(k));
    // After a step with a prompt chunk (no `record_step`) the next cycle is not armed: the
    // chunk's take-in runs after the choice.
    m.record_cycle(30.0);
    let k = m.choose(&geo(0.7, 2), 2);
    assert_eq!(m.cycle_of, None, "{k}");
    m.record_step(1 + k, 16.4);
    m.record_cycle(30.0);
    assert_eq!(m.host.n, 0);
    // No step, or another shape (a prompt chunk's step is not given to `record_step`).
    m.record_cycle(30.0);
    m.cycle_of = Some(2);
    m.record_step(2, 14.0);
    m.record_cycle(30.0);
    assert_eq!(m.host.n, 0);
    assert_eq!(m.solo_cost(2), m.step_cost(1, 2));
    // 18.4 ms modelled at depth 2 (16.4 + 2 passes of 1.0), 20.4 timed after a step of its shape.
    m.record_step(3, 16.4);
    cycle(&mut m, 2, 16.4, 20.4);
    assert_eq!(m.host.n, 1);
    assert!((m.solo_cost(2).unwrap() - 20.4).abs() < 1e-9);
    assert!((m.solo_cost(1).unwrap() - 17.0).abs() < 1e-9);
    // A step of the chosen shape right after another shape (a switch) is not timed.
    m.record_step(2, 14.0);
    cycle(&mut m, 2, 16.4, 40.0);
    assert_eq!(m.host.n, 1);
    // Consumed: a second call without a choice adds nothing.
    m.record_step(3, 16.4);
    m.record_cycle(40.0);
    assert_eq!(m.host.n, 1);
    // A batch's choice is not timed.
    m.choose(&[geo(0.7, 2)[0].clone(), geo(0.7, 2)[0].clone()], 2);
    assert_eq!(m.cycle_of, None);
}

/// One sequence's depth is priced with the host's share of a step its cycles measured: the
/// modelled costs leave it out, it is about the same at every depth, and without it depth 1
/// looked too cheap (#1371: an AC922 with 2 GPUs sank to depth 1 on half of one user's
/// random-prompt steps, 3.6% slower).
#[test]
fn one_sequences_depth_is_priced_with_the_hosts_share_of_a_step() {
    let run = |host: bool| {
        let mut m = DepthModel::new(true);
        for (rows, ms) in [(1, 12.0), (2, 14.0), (3, 16.4)] {
            steady(&mut m, rows, ms);
        }
        m.record_passes(1, 1, 1.0);
        if host {
            // 6 ms past the modelled 15.0 at depth 1, after a step of its shape.
            m.record_step(2, 14.0);
            cycle(&mut m, 1, 14.0, 21.0);
        }
        // Modelled: 18.4 against 15.0 ms (1.23); with the host: 24.4 against 21.0 (1.16).
        let (deep, less) = m.solo_costs(2, 1).unwrap();
        assert_eq!(deep / less < 1.2, host);
        let chat = geo(0.7, 2);
        m.one_sequence(1);
        assert_eq!(m.choose(&chat, 2), FIRST_DEPTH);
        // Chains gaining 1.19 times the tokens they would one draft shorter.
        for i in 0..20 {
            m.record_drafts(2, 2, &[], [2, 2, 1, 1, 0][i % 5]);
        }
        m.choose(&chat, 2)
    };
    assert_eq!(run(false), 1);
    assert_eq!(run(true), 2);
}

/// One sequence's climb back from a drop is priced at its own rate of the further draft over
/// all its chains where that is higher than the recent one, which a bad stretch that took the
/// depth down left low (#1371: one user stayed at depth 1 on an AC922 with 2 GPUs).
#[test]
fn one_sequences_climb_back_is_priced_at_its_own_rate() {
    let mut m = DepthModel::new(true);
    for (rows, ms) in [(1, 12.0), (2, 14.0), (3, 16.4)] {
        steady(&mut m, rows, ms);
    }
    m.record_passes(1, 1, 1.0);
    let code = geo(0.9, 2);
    m.one_sequence(1);
    assert_eq!(m.choose(&code, 2), FIRST_DEPTH);
    for i in 0..40 {
        m.record_drafts(2, 2, &[], [2, 2, 2, 0][i % 4]);
    }
    assert_eq!(m.choose(&code, 2), 2);
    // A stretch whose second drafts are all rejected: down to depth 1.
    for _ in 0..16 {
        m.record_drafts(2, 2, &[], 1);
    }
    assert_eq!(m.choose(&code, 2), 1);
    let recent = m.full.next_rate(2).unwrap();
    assert!(recent < 0.4, "{recent}");
    assert!((m.own_rate(2) - 30.0 / 46.0).abs() < 1e-6);
    // First drafts accepted again: the sequence's own rate (0.65) pays for the climb, the
    // recent one would not (2 + 0.33 tokens in 18.4 ms against 2 in 15 x 1.02).
    for _ in 0..8 {
        m.record_drafts(1, 1, &[], 1);
    }
    assert_eq!(m.choose(&code, 2), 2);
}

/// One sequence under `--meta-co-init` probes the depth above though that shape was timed only
/// at its first steps (Gemma 4 31B on an AC922 with 2 GPUs: its 4-row shape, priced at 51.6 ms
/// against 23.7 steady, was never probed again and one user stayed at depth 2, #1371), and
/// climbs once the probe gave it a steady price.
#[test]
fn a_probe_up_is_not_skipped_on_a_shape_timed_once() {
    let mut m = DepthModel::new(true).steady_prices(true);
    for (rows, ms) in [(1, 18.0), (2, 20.0), (3, 21.8)] {
        steady(&mut m, rows, ms);
    }
    // The 4-row shape timed only at its first two steps, the second a steady one.
    m.record_step(4, 51.6);
    m.record_step(4, 51.6);
    m.record_step(3, 21.8);
    m.record_passes(1, 1, 1.0);
    assert!(!m.settled(4));
    let gains = geo(0.8, 3);
    m.one_sequence(1);
    let mut picks = Vec::new();
    for i in 0..48 {
        let k = m.choose(&gains, 3);
        let ms = [18.0, 20.0, 21.8, 23.7][k];
        m.record_step(1 + k, ms);
        m.record_drafts(k, k, &[], k.min([3, 2, 3, 1][i % 4]));
        picks.push(k);
    }
    let first = picks.iter().position(|&k| k == 3);
    assert!(first.is_some_and(|i| i >= 8), "{picks:?}");
    assert!(m.settled(4));
    assert_eq!(picks.last(), Some(&3), "{picks:?}");
}
