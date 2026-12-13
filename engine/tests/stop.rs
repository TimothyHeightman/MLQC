//! Early stopping: the rule against a hand-worked case, the running monitor against the
//! definition, and both against the Python reference (`exercises/L3/early_stop.py --write`).

use mlqc_engine::fixture::stop_cases;
use mlqc_engine::stop::{EarlyStop, Monitor};
use mlqc_engine::Rng;
use std::path::Path;

#[test]
fn a_case_worked_by_hand() {
    // Window 2. Losses 9, 3, 3, 3 have the medians 9, (9 + 3) / 2 = 6, 3, 3.
    let rule = EarlyStop { window: 2, tolerance: 0.3 };
    assert_eq!(rule.smoothed(&[9.0, 3.0, 3.0, 3.0]), vec![9.0, 6.0, 3.0, 3.0]);
    assert_eq!(rule.gain(&[9.0, 3.0]), None, "two values fill a window of two and leave nothing before it");
    // After three: before {9}, recent {6, 3}: gain 1 - 3/9.
    assert!((rule.gain(&[9.0, 3.0, 3.0]).unwrap() - 2.0 / 3.0).abs() < 1e-15);
    // After four: before {9, 6}, recent {3, 3}: gain 1 - 3/6, still above 0.3.
    assert_eq!(rule.gain(&[9.0, 3.0, 3.0, 3.0]), Some(0.5));
    assert!(!rule.stops(&[9.0, 3.0, 3.0, 3.0]));
    // After five: before {9, 6, 3}, recent {3, 3}: no gain.
    assert_eq!(rule.gain(&[9.0, 3.0, 3.0, 3.0, 3.0]), Some(0.0));
    assert!(rule.stops(&[9.0, 3.0, 3.0, 3.0, 3.0]));
    // An odd window takes the middle value, whatever the order: one bad epoch does not show.
    let three = EarlyStop { window: 3, tolerance: 0.01 };
    assert_eq!(three.smoothed(&[5.0, 1.0, 9.0, 2.0, 2.5]), vec![5.0, 3.0, 5.0, 2.0, 2.5]);
    // The loss of the untrained network is forgotten once it is not a middle value: here after two epochs.
    assert_eq!(three.smoothed(&[230.0, 1.0, 1.0, 1.0]), vec![230.0, 115.5, 1.0, 1.0]);
}

#[test]
fn edge_cases() {
    let rule = EarlyStop { window: 3, tolerance: 0.01 };
    // A rising loss has a negative gain, a constant one zero: both stop. So does a loss of zero.
    assert!(rule.gain(&[1.0, 2.0, 3.0, 4.0, 5.0]).unwrap() < 0.0);
    assert_eq!(rule.gain(&[0.5; 9]), Some(0.0));
    assert_eq!(rule.gain(&[0.0; 9]), Some(0.0));
    assert!(rule.stops(&[0.0; 9]));
    // A loss that has overflowed is not "flat": the pages stop a diverged run themselves.
    assert!(!rule.stops(&[1.0, 1.0, 1.0, 1.0, f64::NAN]));
    assert!(!rule.stops(&[1.0, f64::NAN, 1.0, 1.0, 1.0, 1.0, 1.0]));
    // A window of zero is read as one.
    assert_eq!(EarlyStop { window: 0, tolerance: 0.1 }.gain(&[2.0, 1.0]), Some(0.5));
    assert_eq!(rule.gain(&[]), None);
}

#[test]
fn the_monitor_gives_the_definition_at_every_epoch() {
    let mut rng = Rng::new(7);
    for trial in 0..60 {
        let window = 1 + (rng.uniform() * 12.0) as usize;
        let n = 1 + (rng.uniform() * 80.0) as usize;
        let curve: Vec<f64> = (0..n).map(|e| (0.2 + (-(e as f64) / 9.0).exp()) * (1.0 + 0.1 * rng.normal(0.0, 1.0))).collect();
        let rule = EarlyStop { window, tolerance: 0.01 };
        let mut monitor = Monitor::default();
        // Fed one epoch at a time, or several at once: the same numbers, bit for bit.
        let stride = 1 + trial % 3;
        for len in (1..=n).step_by(stride) {
            assert_eq!(monitor.gain(window, len, |e| curve[e]), rule.gain(&curve[..len]), "trial {trial}, {len} of {n} values, window {window}");
        }
        // An overflow part of the way: neither of the two calls it flat, at any epoch after it.
        let mut broken = curve.clone();
        broken[n / 2] = if trial % 2 == 0 { f64::NAN } else { f64::INFINITY };
        let mut monitor = Monitor::default();
        for len in 1..=n {
            let (a, b) = (monitor.gain(window, len, |e| broken[e]), rule.gain(&broken[..len]));
            assert_eq!(a.map(f64::to_bits), b.map(f64::to_bits), "trial {trial}, {len} of {n} values");
            assert!(len <= n / 2 || len <= window || a.is_some_and(|g| g.is_nan() && !rule.is_flat(g)), "trial {trial}: {a:?}");
        }
        // Another run of the same length or longer is noticed: the monitor does not carry the
        // old one's average into it.
        let other: Vec<f64> = curve.iter().map(|v| v * 1.5 + 0.1).chain([0.3, 0.2]).collect();
        let mut carried = monitor.clone();
        assert_eq!(carried.gain(window, other.len(), |e| other[e]), rule.gain(&other), "trial {trial}");
        // A run that was reset starts the monitor afresh, and so does another window.
        assert_eq!(monitor.gain(window, 1, |e| curve[e] + 1.0), rule.gain(&[curve[0] + 1.0]));
        assert_eq!(monitor.gain(window + 1, n, |e| curve[e]), EarlyStop { window: window + 1, tolerance: 0.01 }.gain(&curve));
    }
}

/// A run that the rule paused and that is told to carry on: the rule watches afresh. Its next
/// verdict needs more than a window of new values, and is the definition applied to those alone.
#[test]
fn a_rearmed_monitor_watches_only_what_comes_after() {
    let mut rng = Rng::new(11);
    for trial in 0..40 {
        let window = 1 + (rng.uniform() * 8.0) as usize;
        let n = 2 * window + 4 + (rng.uniform() * 60.0) as usize;
        let curve: Vec<f64> = (0..n).map(|e| (0.2 + (-(e as f64) / 9.0).exp()) * (1.0 + 0.1 * rng.normal(0.0, 1.0))).collect();
        let rule = EarlyStop { window, tolerance: 0.01 };
        let at = 1 + (rng.uniform() * (n - window - 2) as f64) as usize;
        let mut monitor = Monitor::default();
        monitor.gain(window, at, |e| curve[e]);
        monitor.rearm();
        for len in at..=n {
            let got = monitor.gain(window, len, |e| curve[e]);
            assert_eq!(got, rule.gain(&curve[at..len]), "trial {trial}: re-armed after {at}, {len} of {n} values, window {window}");
            assert!(len > at + window || got.is_none(), "trial {trial}: a verdict {} epochs after carrying on, window {window}", len - at);
        }
        // A flat curve is paused, carried on, and paused again only a window later.
        let flat = vec![1.0; n];
        let mut monitor = Monitor::default();
        let first = (1..=n).find(|len| monitor.gain(window, *len, |e| flat[e]).is_some_and(|g| rule.is_flat(g))).unwrap();
        assert_eq!(first, window + 1);
        monitor.rearm();
        let second = (first..=n).find(|len| monitor.gain(window, *len, |e| flat[e]).is_some_and(|g| rule.is_flat(g))).unwrap();
        assert_eq!(second, first + window + 1, "trial {trial}");
    }
}

#[test]
fn matches_the_python_reference() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ref_stop_curves.txt");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|_| panic!("{} missing: run exercises/L3/early_stop.py --write", path.display()));
    let mut lines = text.lines();
    let cases = stop_cases();
    let mut stops = Vec::new();
    for (k, case) in cases.iter().enumerate() {
        let want_stop: i64 = lines.next().and_then(|l| l.strip_prefix("stop ")).expect("a stop line").parse().unwrap();
        let want: Vec<Option<f64>> = lines.next().and_then(|l| l.strip_prefix("gains ")).expect("a gains line").split(' ').map(|v| v.parse().ok()).collect();
        assert_eq!(want.len(), case.curve.len(), "curve {k}");
        let mut monitor = Monitor::default();
        let mut stop: i64 = -1;
        for e in 0..case.curve.len() {
            let got = case.rule.gain(&case.curve[..=e]);
            assert_eq!(got, monitor.gain(case.rule.window, e + 1, |i| case.curve[i]), "curve {k}, epoch {e}");
            match (got, want[e]) {
                (None, None) => {}
                (Some(g), Some(w)) => assert!((g - w).abs() <= 1e-13 * (1.0 + w.abs()), "curve {k}, epoch {e}: {g} against {w}"),
                other => panic!("curve {k}, epoch {e}: {other:?}"),
            }
            if stop < 0 && got.is_some_and(|g| case.rule.is_flat(g)) {
                stop = e as i64;
            }
        }
        assert_eq!(stop, want_stop, "curve {k}");
        stops.push(stop);
    }
    // The cases cover what they are meant to: runs that stop, the plateau that stops too early
    // (before the fall at epoch 60), and the curve too short for its window, which never stops.
    assert!(stops[0] > 0 && stops[4] > 0 && stops[5] > 0 && stops[5] < 40, "{stops:?}");
    assert_eq!((stops[6], stops[7], stops[8]), (3, 3, -1), "{stops:?}");
}
