//! Gate: backpropagation against central finite differences, and the update rule against its
//! definition. Nothing in the site is trusted until these pass.

use mlqc_engine::{Activation, Init, Net, OptState, Optimiser, Penalty, Rng};

fn random_problem(sizes: &[usize], n: usize, rng: &mut Rng) -> (Vec<f64>, Vec<f64>) {
    let x: Vec<f64> = (0..n * sizes[0]).map(|_| rng.range(-2.0, 2.0)).collect();
    let y: Vec<f64> = (0..n * sizes[sizes.len() - 1]).map(|_| rng.range(-1.0, 1.0)).collect();
    (x, y)
}

/// Largest error of the analytic gradient relative to the size of the gradient.
fn gradient_error(net: &Net, x: &[f64], y: &[f64], n: usize) -> f64 {
    let (loss, grads) = net.backward(&net.forward(x, n), y);
    assert!((loss - net.loss(x, y, n)).abs() < 1e-14, "backward and loss disagree on the loss");
    let analytic = grads.flat();
    let params = net.flat_params();
    let h = 1e-6;
    let scale = analytic.iter().fold(0.0f64, |m, g| m.max(g.abs())).max(1e-12);
    let mut worst = 0.0f64;
    let mut probe = net.clone();
    for i in 0..params.len() {
        let mut p = params.clone();
        p[i] += h;
        probe.set_flat_params(&p);
        let up = probe.loss(x, y, n);
        p[i] -= 2.0 * h;
        probe.set_flat_params(&p);
        let down = probe.loss(x, y, n);
        let numeric = (up - down) / (2.0 * h);
        // A central difference is no more exact than the rounding of the loss divided by h; where
        // the gradient is small (a saturated network) that floor is all that is left of the error.
        let floor = 8.0 * f64::EPSILON * loss.max(1.0) / h;
        worst = worst.max(((numeric - analytic[i]).abs() - floor).max(0.0) / scale);
    }
    worst
}

#[test]
fn backpropagation_matches_finite_differences() {
    let shapes: [&[usize]; 6] = [&[2, 1], &[2, 4, 1], &[2, 4, 2, 1], &[7, 8, 8, 8, 1], &[3, 5, 4, 2], &[2, 3, 3, 3, 3, 3, 1]];
    let mut rng = Rng::new(2026);
    let mut with_skip = 0;
    for hidden in Activation::ALL {
        for output in [Activation::Tanh, Activation::Linear, Activation::Sigmoid] {
            for sizes in shapes {
                for skip in [false, true] {
                    // Every skip connection the widths allow, neighbours or not.
                    let skips = if skip { Net::all_skips(sizes) } else { Vec::new() };
                    let net = Net::new(sizes, hidden, output, &skips, Init::Uniform, &mut rng);
                    with_skip += net.layers.iter().map(|l| l.skip_from.len()).sum::<usize>();
                    let n = 9;
                    let (x, y) = random_problem(sizes, n, &mut rng);
                    let err = gradient_error(&net, &x, &y, n);
                    // ReLU has a kink; a finite-difference probe that straddles it is off by O(h).
                    let tol = if hidden == Activation::Relu { 1e-4 } else { 1e-7 };
                    assert!(err < tol, "{hidden:?}/{output:?} {sizes:?} skip={skip}: relative gradient error {err:.2e}");
                }
            }
        }
    }
    assert!(with_skip > 0, "no network in this test had a skip connection");
}

#[test]
fn skip_connections_join_any_two_hidden_layers_of_equal_width() {
    let mut rng = Rng::new(1);
    // Hidden widths 4, 4, 3, 3, 4: the pairs of equal width are 0-1, 0-4, 1-4 and 2-3.
    let sizes = [2, 4, 4, 3, 3, 4, 1];
    assert_eq!(Net::all_skips(&sizes), vec![(0, 1), (0, 4), (1, 4), (2, 3)]);
    assert_eq!(Net::adjacent_skips(&sizes), vec![(0, 1), (2, 3)]);
    // Asked for in any order, with repeats, backwards, between unequal widths, or to the output: only the buildable ones stay.
    let asked = [(1, 4), (0, 4), (0, 4), (4, 0), (0, 2), (4, 5), (3, 9)];
    assert_eq!(Net::valid_skips(&sizes, &asked), vec![(0, 4), (1, 4)]);
    let net = Net::new(&sizes, Activation::Tanh, Activation::Tanh, &asked, Init::Uniform, &mut rng);
    let arriving: Vec<Vec<usize>> = net.layers.iter().map(|l| l.skip_from.clone()).collect();
    assert_eq!(arriving, vec![vec![], vec![], vec![], vec![], vec![0, 1], vec![]]);

    // A skip connection adds the earlier layer's output to the later one's: check it on the stored activations.
    let x = [0.3, -0.7];
    let c = net.forward(&x, 1);
    for k in 0..4 {
        let sigma = net.layers[4].act.f(c.z[4][k]);
        assert!((c.a[5][k] - (sigma + c.a[1][k] + c.a[2][k])).abs() < 1e-15);
    }
    let plain = Net::new(&sizes, Activation::Tanh, Activation::Tanh, &[], Init::Uniform, &mut Rng::new(1));
    assert!(plain.layers.iter().all(|l| l.skip_from.is_empty()));
}

#[test]
fn adam_matches_its_definition() {
    let mut rng = Rng::new(4);
    let sizes = [2, 3, 1];
    let net = Net::new(&sizes, Activation::Tanh, Activation::Tanh, &[], Init::Uniform, &mut rng);
    let (x, y) = random_problem(&sizes, 5, &mut rng);
    let grads = net.backward(&net.forward(&x, 5), &y).1;
    let lr = 0.01;

    // First step, no penalty: m̂ = g and v̂ = g², so every parameter moves by η g / (|g| + ε).
    let mut adam = net.clone();
    let mut state = OptState::new(&adam);
    adam.step(&grads, Optimiser::Adam, &mut state, lr, Penalty::None, 0.0);
    assert_eq!(state.t, 1);
    for ((new, old), g) in adam.flat_params().iter().zip(net.flat_params()).zip(grads.flat()) {
        assert!((new - (old - lr * g / (g.abs() + 1e-8))).abs() < 1e-12);
    }

    // Without a penalty Adam and AdamW are the same optimiser, step after step.
    let (mut a, mut w) = (net.clone(), net.clone());
    let (mut sa, mut sw) = (OptState::new(&a), OptState::new(&w));
    for _ in 0..20 {
        let ga = a.backward(&a.forward(&x, 5), &y).1;
        a.step(&ga, Optimiser::Adam, &mut sa, lr, Penalty::None, 0.0);
        let gw = w.backward(&w.forward(&x, 5), &y).1;
        w.step(&gw, Optimiser::AdamW, &mut sw, lr, Penalty::None, 0.0);
    }
    assert_eq!(a, w);

    // With a penalty they differ, and AdamW's L1 step can put weights at exactly zero.
    let (mut a, mut w) = (net.clone(), net.clone());
    let (mut sa, mut sw) = (OptState::new(&a), OptState::new(&w));
    a.step(&grads, Optimiser::Adam, &mut sa, lr, Penalty::L2, 0.5);
    w.step(&grads, Optimiser::AdamW, &mut sw, lr, Penalty::L2, 0.5);
    assert_ne!(a, w);
    let mut z = net.clone();
    let mut sz = OptState::new(&z);
    z.step(&grads, Optimiser::AdamW, &mut sz, lr, Penalty::L1, 1e3);
    assert!(z.layers.iter().all(|l| l.w.iter().all(|w| *w == 0.0)));

    // Choosing SGD through `step` is plain gradient descent and leaves the Adam state untouched.
    let (mut s1, mut s2) = (net.clone(), net.clone());
    let mut st = OptState::new(&s1);
    s1.step(&grads, Optimiser::Sgd, &mut st, lr, Penalty::L2, 0.1);
    s2.sgd_step(&grads, lr, Penalty::L2, 0.1);
    assert_eq!(s1, s2);
    assert_eq!(st.t, 0);
}

#[test]
fn batch_gradient_is_the_mean_of_single_example_gradients() {
    let mut rng = Rng::new(5);
    let sizes = [2, 5, 3, 1];
    let net = Net::new(&sizes, Activation::Tanh, Activation::Tanh, &[], Init::Uniform, &mut rng);
    let n = 6;
    let (x, y) = random_problem(&sizes, n, &mut rng);
    let whole = net.backward(&net.forward(&x, n), &y).1.flat();
    let mut mean = vec![0.0; whole.len()];
    for s in 0..n {
        let g = net.backward(&net.forward(&x[s * 2..(s + 1) * 2], 1), &y[s..s + 1]).1.flat();
        for (m, gi) in mean.iter_mut().zip(g) {
            *m += gi / n as f64;
        }
    }
    for (a, b) in whole.iter().zip(&mean) {
        assert!((a - b).abs() < 1e-14);
    }
}

#[test]
fn update_rule_matches_its_definition() {
    let mut rng = Rng::new(9);
    let sizes = [2, 3, 1];
    let net = Net::new(&sizes, Activation::Tanh, Activation::Tanh, &[], Init::Uniform, &mut rng);
    let (x, y) = random_problem(&sizes, 4, &mut rng);
    let grads = net.backward(&net.forward(&x, 4), &y).1;
    let (lr, rate) = (0.05, 0.2);

    // No penalty: θ ← θ − η g for every parameter.
    let mut plain = net.clone();
    plain.sgd_step(&grads, lr, Penalty::None, rate);
    for ((new, old), g) in plain.flat_params().iter().zip(net.flat_params()).zip(grads.flat()) {
        assert!((new - (old - lr * g)).abs() < 1e-15);
    }

    // L2: weights shrink by the factor (1 − 2ηλ) after the data step; biases are left alone.
    let mut l2 = net.clone();
    l2.sgd_step(&grads, lr, Penalty::L2, rate);
    for li in 0..net.layers.len() {
        for (i, w) in l2.layers[li].w.iter().enumerate() {
            let w1 = net.layers[li].w[i] - lr * grads.w[li][i];
            assert!((w - w1 * (1.0 - 2.0 * lr * rate)).abs() < 1e-15);
        }
        assert_eq!(l2.layers[li].b, plain.layers[li].b);
    }

    // L1: weights move towards zero by ηλ and stop there instead of crossing.
    let mut l1 = net.clone();
    l1.sgd_step(&grads, lr, Penalty::L1, rate);
    let mut l1_big = net.clone();
    l1_big.sgd_step(&grads, lr, Penalty::L1, 1e3);
    for li in 0..net.layers.len() {
        for (i, w) in l1.layers[li].w.iter().enumerate() {
            let w1 = net.layers[li].w[i] - lr * grads.w[li][i];
            let expect = if w1.abs() <= lr * rate { 0.0 } else { w1 - lr * rate * w1.signum() };
            assert!((w - expect).abs() < 1e-15);
        }
        assert!(l1_big.layers[li].w.iter().all(|w| *w == 0.0), "a huge L1 rate must zero every weight");
        assert_eq!(l1.layers[li].b, plain.layers[li].b);
    }
}

#[test]
fn initialisations_have_the_spread_they_promise() {
    let mut rng = Rng::new(31);
    let (n_in, n_out) = (60, 40);
    let variance = |init: Init, rng: &mut Rng| {
        let net = Net::new(&[n_in, n_out, 1], Activation::Tanh, Activation::Tanh, &[], init, rng);
        let w = &net.layers[0].w;
        let mean = w.iter().sum::<f64>() / w.len() as f64;
        (mean, w.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / w.len() as f64, net.layers[0].b[0])
    };
    let (mean, var, bias) = variance(Init::Xavier, &mut rng);
    assert!(mean.abs() < 0.01 && (var - 2.0 / (n_in + n_out) as f64).abs() < 0.1 * 2.0 / (n_in + n_out) as f64 && bias == 0.0, "Xavier: {mean} {var}");
    let (mean, var, bias) = variance(Init::He, &mut rng);
    assert!(mean.abs() < 0.01 && (var - 2.0 / n_in as f64).abs() < 0.1 * 2.0 / n_in as f64 && bias == 0.0, "He: {mean} {var}");
    let (mean, var, bias) = variance(Init::Uniform, &mut rng);
    assert!(mean.abs() < 0.02 && (var - 1.0 / 12.0).abs() < 0.1 / 12.0 && bias == 0.1, "uniform: {mean} {var}");
    let (mean, var, bias) = variance(Init::Zero, &mut rng);
    assert_eq!((mean, var, bias), (0.0, 0.0, 0.0));
}

#[test]
fn a_network_that_starts_at_zero_keeps_its_neurons_identical() {
    // The reason not to start at zero: with equal weights, the neurons of a layer receive equal
    // gradients, so no step can ever tell them apart.
    let mut rng = Rng::new(3);
    let sizes = [2, 4, 1];
    let mut net = Net::new(&sizes, Activation::Tanh, Activation::Tanh, &[], Init::Zero, &mut rng);
    let (x, y) = random_problem(&sizes, 8, &mut rng);
    for _ in 0..50 {
        let g = net.backward(&net.forward(&x, 8), &y).1;
        net.sgd_step(&g, 0.1, Penalty::None, 0.0);
    }
    let first = &net.layers[0];
    for j in 1..4 {
        assert_eq!(first.w[j * 2..j * 2 + 2], first.w[0..2]);
        assert_eq!(first.b[j], first.b[0]);
    }
}
