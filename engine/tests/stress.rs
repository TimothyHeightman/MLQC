//! Stress: many random configurations, including the corners the interface allows (no hidden
//! layer, one training point, a batch larger than the data, every input, the largest learning
//! rate with the largest penalty). The checks are properties that must hold for any configuration.

use mlqc_engine::{Activation, Config, Dataset, Feature, Init, Net, Optimiser, Penalty, Rng, Trainer};

const LEARNING_RATES: [f64; 9] = [0.0001, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0];
const PENALTY_RATES: [f64; 8] = [0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0];

fn pick<T: Copy>(rng: &mut Rng, items: &[T]) -> T {
    items[(rng.uniform() * items.len() as f64) as usize % items.len()]
}

fn random_config(rng: &mut Rng) -> Config {
    let mut features: Vec<Feature> = Feature::ALL.iter().copied().filter(|_| rng.uniform() < 0.5).collect();
    if features.is_empty() {
        features.push(pick(rng, &Feature::ALL));
    }
    let n_layers = (rng.uniform() * 6.0) as usize; // 0 to 5
    // Few distinct widths, so that layers of equal width (which skip connections need) are common.
    let hidden: Vec<usize> = (0..n_layers).map(|_| pick(rng, &[1, 3, 3, 8, 8, 8])).collect();
    let mut sizes = vec![features.len()];
    sizes.extend_from_slice(&hidden);
    sizes.push(1);
    let skips: Vec<(usize, usize)> = Net::all_skips(&sizes).into_iter().filter(|_| rng.uniform() < 0.5).collect();
    Config {
        dataset: pick(rng, &Dataset::ALL),
        noise: pick(rng, &[0.0, 0.05, 0.25, 0.5]),
        n_points: pick(rng, &[2, 3, 11, 50, 500]),
        train_frac: pick(rng, &[0.1, 0.5, 0.9]),
        seed: rng.next_u64() % 1000,
        init_seed: rng.next_u64() % 1000,
        init: pick(rng, &Init::ALL),
        features,
        hidden,
        activation: pick(rng, &Activation::ALL),
        lr: pick(rng, &LEARNING_RATES),
        batch: pick(rng, &[1, 2, 10, 30]),
        penalty: pick(rng, &[Penalty::None, Penalty::L1, Penalty::L2]),
        rate: pick(rng, &PENALTY_RATES),
        optimiser: pick(rng, &Optimiser::ALL),
        skips,
    }
}

#[test]
fn random_configurations_never_break_the_engine() {
    let mut rng = Rng::new(20261202);
    let (mut diverged, mut bounded_checked) = (0, 0);
    for case in 0..1500 {
        let cfg = random_config(&mut rng);
        let mut a = Trainer::new(cfg.clone());
        let mut b = Trainer::new(cfg.clone());
        let epochs = 12;
        for _ in 0..epochs {
            a.step_epoch();
            b.step_epoch();
        }
        let ctx = format!("case {case}: {cfg:?}");

        // Shapes and bookkeeping.
        assert_eq!(a.train.len() + a.test.len(), cfg.n_points, "{ctx}");
        assert!(!a.train.is_empty(), "{ctx}");
        assert_eq!(a.history.len(), epochs + 1, "{ctx}");
        assert_eq!(a.epoch, epochs, "{ctx}");
        assert_eq!(a.net.n_inputs(), cfg.features.len(), "{ctx}");
        assert_eq!(a.net.layers.len(), cfg.hidden.len() + 1, "{ctx}");
        let grid = a.eval_grid(-6.0, 6.0, -6.0, 6.0, 7, 5);
        assert_eq!(grid.a.len(), a.net.layers.len() + 1, "{ctx}");
        assert_eq!(grid.a[a.net.layers.len()].len(), 35, "{ctx}");

        // Two runs of one configuration are identical, bit for bit (NaN compared as a bit pattern too).
        let bits = |t: &Trainer| t.net.flat_params().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&a), bits(&b), "{ctx}");

        // Losses are never negative, and are finite whenever the weights are.
        let finite = a.net.flat_params().iter().all(|v| v.is_finite());
        for (train, val) in &a.history {
            assert!(!(*train < 0.0) && !(*val < 0.0), "negative loss; {ctx}");
        }
        if !finite {
            diverged += 1;
        }

        // With a squashing output (the two-class problems), squashing hidden units, and a penalty
        // step that shrinks rather than overshoots, nothing can blow up: every loss is at most 4.
        let squashing = matches!(cfg.activation, Activation::Tanh | Activation::Sigmoid);
        let shrinking = cfg.penalty == Penalty::None || cfg.lr * cfg.rate * 2.0 < 1.0;
        if !cfg.dataset.is_regression() && squashing && cfg.skips.is_empty() && shrinking && cfg.optimiser != Optimiser::Adam {
            bounded_checked += 1;
            assert!(finite, "weights not finite; {ctx}");
            for (train, val) in &a.history {
                assert!(*train <= 4.0 && *val <= 4.0, "loss above its bound: {train} {val}; {ctx}");
            }
            let (acc_train, acc_val) = a.accuracy();
            assert!((0.0..=1.0).contains(&acc_train) && (0.0..=1.0).contains(&acc_val), "{ctx}");
        }

        // Reset returns to the starting network, whatever happened.
        let start = Trainer::new(cfg.clone());
        a.reset_net();
        assert_eq!(bits(&a), bits(&start), "{ctx}");
        assert_eq!(a.opt, start.opt, "{ctx}");
    }
    assert!(bounded_checked > 100, "too few bounded cases were exercised: {bounded_checked}");
    // Divergence is allowed (a learning rate of 3 with ReLU will do it) but must not be the norm.
    assert!(diverged < 500, "{diverged} of 1500 random runs diverged");
    println!("random configurations: {bounded_checked} with a guaranteed bound, {diverged} diverged (allowed)");
}

#[test]
fn gradients_stay_correct_during_training() {
    // Finite differences on the live network of random smooth configurations, after some training.
    let mut rng = Rng::new(77);
    let mut checked = 0;
    while checked < 60 {
        let mut cfg = random_config(&mut rng);
        if cfg.activation == Activation::Relu || cfg.n_points < 11 {
            continue;
        }
        cfg.lr = cfg.lr.min(0.03);
        cfg.rate = cfg.rate.min(0.01);
        let mut t = Trainer::new(cfg.clone());
        for _ in 0..5 {
            t.step_epoch();
        }
        // A run that has blown up (linear regression on raw x² inputs will, even at η = 0.03) has
        // losses so large that a finite difference is rounding noise. Divergence is covered by the
        // test above; here only runs that stayed moderate are probed.
        let largest = t.net.flat_params().iter().fold(0.0f64, |m, v| m.max(v.abs()));
        if !(largest < 50.0) || !(t.losses().0 < 50.0) {
            continue;
        }
        let (x, y) = t.train_matrices();
        let n = y.len().min(8);
        let d = t.net.n_inputs();
        let (x, y) = (&x[..n * d], &y[..n]);
        let (loss, grads) = t.net.backward(&t.net.forward(x, n), y);
        let analytic = grads.flat();
        let params = t.net.flat_params();
        let scale = analytic.iter().fold(0.0f64, |m, g| m.max(g.abs())).max(1e-9);
        let h = 1e-6;
        // A central difference cannot be more exact than the rounding of the loss divided by h.
        // Near a minimum the gradient is tiny and that floor is what remains (measured on one such
        // case: the error grew as 1/h while the analytic value stayed within 1e-7 at h = 1e-3).
        let floor = 8.0 * f64::EPSILON * loss.max(1.0) / h;
        let mut probe: Net = t.net.clone();
        for i in 0..params.len() {
            let mut p = params.clone();
            p[i] += h;
            probe.set_flat_params(&p);
            let up = probe.loss(x, y, n);
            p[i] -= 2.0 * h;
            probe.set_flat_params(&p);
            let down = probe.loss(x, y, n);
            let err = ((up - down) / (2.0 * h) - analytic[i]).abs();
            assert!(err < 1e-5 * scale + floor, "parameter {i}: gradient error {err:.2e} (gradient scale {scale:.2e}, floor {floor:.2e}); {cfg:?}");
        }
        checked += 1;
    }
}

#[test]
fn the_corners_the_interface_allows() {
    let base = Config::default();
    let corners = vec![
        Config { hidden: vec![], ..base.clone() },
        Config { hidden: vec![8; 5], features: Feature::ALL.to_vec(), skips: Net::all_skips(&[7, 8, 8, 8, 8, 8, 1]), ..base.clone() },
        Config { hidden: vec![1; 5], ..base.clone() },
        Config { train_frac: 0.1, batch: 30, ..base.clone() },
        Config { train_frac: 0.9, batch: 1, noise: 0.5, ..base.clone() },
        Config { n_points: 2, train_frac: 0.1, batch: 30, ..base.clone() },
        Config { lr: 3.0, penalty: Penalty::L2, rate: 1.0, ..base.clone() },
        Config { lr: 3.0, penalty: Penalty::L1, rate: 1.0, optimiser: Optimiser::AdamW, ..base.clone() },
        Config { lr: 3.0, activation: Activation::Relu, dataset: Dataset::Bumps, optimiser: Optimiser::Adam, ..base.clone() },
        Config { lr: 0.0001, activation: Activation::Linear, dataset: Dataset::Plane, ..base.clone() },
        Config { init: Init::Zero, hidden: vec![8; 5], skips: Net::all_skips(&[2, 8, 8, 8, 8, 8, 1]), ..base.clone() },
        Config { init: Init::He, activation: Activation::Relu, hidden: vec![8; 5], optimiser: Optimiser::AdamW, ..base.clone() },
    ];
    for cfg in corners {
        let mut t = Trainer::new(cfg.clone());
        for _ in 0..50 {
            t.step_epoch();
        }
        assert_eq!(t.history.len(), 51, "{cfg:?}");
        let _ = t.accuracy();
        let _ = t.predictions();
        let _ = t.output_at(0.3, -0.2);
        let _ = t.eval_grid(-1.0, 1.0, -1.0, 1.0, 3, 3);
    }
}
