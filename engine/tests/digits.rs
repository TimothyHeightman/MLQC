//! Gates for the digits page: the cross-entropy gradient, the incremental trainer, and a run on
//! real MNIST against the Python reference (`exercises/L2/mnist_mlp.py`).

use mlqc_engine::digits::{predicted_digit, to_input, CLASSES, PIXELS};
use mlqc_engine::fixture::{digits_case_to_text, digits_cases, load_mnist, parse_digits_reference};
use mlqc_engine::{softmax_rows, Activation, Digits, DigitsConfig, DigitsTrainer, Init, Loss, Net, Optimiser, Output, Penalty, Rng};
use std::path::{Path, PathBuf};

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../dist/data")
}

#[test]
fn softmax_rows_are_probabilities_even_for_huge_inputs() {
    let z = [1.0, 2.0, 3.0, 1e4, -1e4, 0.0, -5.0, -5.0, -5.0];
    let q = softmax_rows(&z, 3);
    for r in 0..3 {
        let row = &q[r * 3..r * 3 + 3];
        assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(row.iter().all(|v| v.is_finite() && *v >= 0.0));
    }
    assert!((q[2] - 3f64.exp() / (1f64.exp() + 2f64.exp() + 3f64.exp())).abs() < 1e-12);
    assert_eq!(q[3], 1.0);
    assert!((q[6] - 1.0 / 3.0).abs() < 1e-12);
}

#[test]
fn cross_entropy_gradient_matches_finite_differences() {
    let mut rng = Rng::new(808);
    for hidden in Activation::ALL {
        for (sizes, skip) in [(vec![6, 5], false), (vec![6, 7, 4], false), (vec![5, 6, 6, 6, 3], true)] {
            let skips = if skip { Net::all_skips(&sizes) } else { Vec::new() };
            let net = Net::new(&sizes, hidden, Activation::Linear, &skips, Init::Xavier, &mut rng);
            let (n, classes) = (7, sizes[sizes.len() - 1]);
            let x: Vec<f64> = (0..n * sizes[0]).map(|_| rng.range(-1.5, 1.5)).collect();
            let mut y = vec![0.0; n * classes];
            for r in 0..n {
                y[r * classes + (rng.uniform() * classes as f64) as usize % classes] = 1.0;
            }
            let (loss, grads) = net.backward_loss(&net.forward(&x, n), &y, Loss::CrossEntropy);
            assert!(loss > 0.0);
            let analytic = grads.flat();
            let params = net.flat_params();
            let scale = analytic.iter().fold(0.0f64, |m, g| m.max(g.abs()));
            let mut probe = net.clone();
            let h = 1e-6;
            for i in 0..params.len() {
                let mut p = params.clone();
                p[i] += h;
                probe.set_flat_params(&p);
                let up = probe.backward_loss(&probe.forward(&x, n), &y, Loss::CrossEntropy).0;
                p[i] -= 2.0 * h;
                probe.set_flat_params(&p);
                let down = probe.backward_loss(&probe.forward(&x, n), &y, Loss::CrossEntropy).0;
                let err = ((up - down) / (2.0 * h) - analytic[i]).abs() / scale;
                let tol = if hidden == Activation::Relu { 1e-4 } else { 1e-7 };
                assert!(err < tol, "{hidden:?} {sizes:?} skip={skip} parameter {i}: relative error {err:.2e}");
            }
        }
    }
}

/// Images that are noise, with labels that can be learned from them: the digit is which tenth of
/// the image is brightest.
fn synthetic(n: usize, seed: u64) -> Digits {
    let mut rng = Rng::new(seed);
    let (mut pixels, mut labels) = (Vec::with_capacity(n * PIXELS), Vec::with_capacity(n));
    for _ in 0..n {
        let label = (rng.uniform() * 10.0) as usize % 10;
        for p in 0..PIXELS {
            let lit = p * 10 / PIXELS == label;
            pixels.push((rng.uniform() * if lit { 255.0 } else { 60.0 }) as u8);
        }
        labels.push(label as u8);
    }
    Digits::new(pixels, labels).unwrap()
}

fn run_epochs(t: &mut DigitsTrainer, train: &Digits, test: &Digits, epochs: usize, budget: usize) {
    while t.epoch < epochs {
        t.work(train, test, budget);
    }
}

#[test]
fn the_result_does_not_depend_on_how_the_work_is_sliced() {
    let (train, test) = (synthetic(10_000, 1), synthetic(400, 2));
    for output in [Output::TenNodes, Output::OneNode] {
        let cfg = DigitsConfig { n_images: 700, output, batch: 13, hidden: vec![9, 9, 9], skips: vec![(0, 2), (1, 2)], optimiser: Optimiser::Adam, lr: 0.01, ..DigitsConfig::default() };
        let mut a = DigitsTrainer::new(cfg.clone(), train.len(), test.len());
        let mut b = DigitsTrainer::new(cfg.clone(), train.len(), test.len());
        let mut c = DigitsTrainer::new(cfg.clone(), train.len(), test.len());
        run_epochs(&mut a, &train, &test, 3, 1);
        run_epochs(&mut b, &train, &test, 3, usize::MAX);
        let mut rng = Rng::new(5);
        while c.epoch < 3 {
            c.work(&train, &test, (rng.uniform() * 300.0) as usize);
        }
        for other in [&b, &c] {
            assert_eq!(a.net, other.net);
            assert_eq!(a.loss, other.loss);
            assert_eq!(a.accuracy, other.accuracy);
            assert_eq!(a.confusion, other.confusion);
            assert_eq!(a.test_pred, other.test_pred);
        }
        assert_eq!(a.loss.len(), 4);
        assert_eq!((a.train_idx.len(), a.test_idx.len()), (600, 100));
    }
}

#[test]
fn the_books_of_a_run_balance() {
    let (train, test) = (synthetic(10_000, 3), synthetic(1_000, 4));
    let cfg = DigitsConfig { n_images: 1_400, hidden: vec![12], lr: 0.3, ..DigitsConfig::default() };
    let mut t = DigitsTrainer::new(cfg.clone(), train.len(), test.len());
    assert!(!t.ready());
    run_epochs(&mut t, &train, &test, 6, 500);
    assert!(t.ready());
    // The confusion matrix counts every test image once, and its diagonal is the accuracy.
    let total: u32 = t.confusion.iter().flatten().sum();
    let diagonal: u32 = (0..CLASSES).map(|k| t.confusion[k][k]).sum();
    assert_eq!(total as usize, t.test_idx.len());
    assert!((diagonal as f64 / total as f64 - t.accuracy.last().unwrap().1).abs() < 1e-12);
    // The stored predictions are the ones the matrix was built from, and `answer` agrees with them.
    for (pos, i) in t.test_idx.iter().enumerate() {
        let input = to_input(test.image(*i as usize));
        let out = t.net.predict(&input, 1);
        assert_eq!(predicted_digit(cfg.output, &out), t.test_pred[pos]);
        let q = t.answer(&input);
        assert!((q.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    }
    // The task is learnable, and it was learned.
    let (first, last) = (t.accuracy[0].1, t.accuracy.last().unwrap().1);
    assert!(last > 0.9 && last > first + 0.5, "test accuracy {first} -> {last}");
    assert!(t.loss.last().unwrap().0 < t.loss[0].0);
    // Reset returns to the start, exactly.
    let fresh = DigitsTrainer::new(cfg, train.len(), test.len());
    t.reset_net();
    assert_eq!(t.net, fresh.net);
    assert!(t.loss.is_empty() && t.epoch == 0);
}

#[test]
fn a_run_uses_what_is_loaded_and_never_more() {
    let (train, test) = (synthetic(10_000, 5), synthetic(50, 6));
    // 70,000 images asked for, 10,000 training and 50 test images available.
    let cfg = DigitsConfig { n_images: 70_000, ..DigitsConfig::default() };
    assert_eq!(cfg.split(), (60_000, 10_000));
    assert_eq!(cfg.pool(), 60_000);
    let mut t = DigitsTrainer::new(cfg, train.len(), test.len());
    assert_eq!((t.train_idx.len(), t.test_idx.len()), (10_000, 50));
    t.work(&train, &test, 600);
    // No test images at all is survivable too.
    let empty = Digits::default();
    let mut t = DigitsTrainer::new(DigitsConfig { n_images: 1_000, ..DigitsConfig::default() }, train.len(), 0);
    run_epochs(&mut t, &train, &empty, 1, 400);
    assert_eq!(t.loss.len(), 2);
    assert_eq!(t.loss[1].1, 0.0);
    for n in [1_000, 10_000, 50_000, 70_000] {
        let (a, b) = DigitsConfig { n_images: n, ..DigitsConfig::default() }.split();
        assert_eq!(a + b, n);
    }
}

#[test]
fn real_mnist_ten_nodes_beat_one_node() {
    let Ok((train, test)) = load_mnist(&data_dir(), 1) else {
        println!("skipped: no data files (run tools/make_mnist.py)");
        return;
    };
    assert_eq!((train.len(), test.len()), (10_000, 10_000));
    assert_eq!(train.label(0), 5); // the first image of MNIST is a five
    let mut results = Vec::new();
    for output in [Output::TenNodes, Output::OneNode] {
        let cfg = DigitsConfig { n_images: 3_500, output, lr: if output == Output::OneNode { 0.03 } else { 0.1 }, ..DigitsConfig::default() };
        let mut t = DigitsTrainer::new(cfg, train.len(), test.len());
        run_epochs(&mut t, &train, &test, 4, 2_000);
        results.push(t.accuracy.last().unwrap().1);
    }
    println!("real MNIST, 3,000 training images, 4 epochs, 784-21 sigmoid: ten nodes {:.3}, one node {:.3}", results[0], results[1]);
    assert!(results[0] > 0.80, "ten output nodes reached only {}", results[0]);
    assert!(results[0] > results[1] + 0.2, "ten nodes {} should be far ahead of one node {}", results[0], results[1]);
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * a.abs().max(b.abs()).max(1e-3)
}

#[test]
fn digits_training_matches_the_python_reference() {
    let Ok((train, test)) = load_mnist(&data_dir(), 1) else {
        println!("skipped: no data files (run tools/make_mnist.py)");
        return;
    };
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    for case in digits_cases() {
        let case_path = dir.join(format!("case_{}.txt", case.name));
        let banked = std::fs::read_to_string(&case_path)
            .unwrap_or_else(|_| panic!("{} missing: run `cargo run -p mlqc-engine --example export_cases`", case_path.display()));
        assert!(mlqc_engine::fixture::same_case(&banked, &digits_case_to_text(&case, &train, &test)), "case file for {} is stale: re-export and rerun the Python reference", case.name);
        let ref_path = dir.join(format!("ref_{}.txt", case.name));
        let reference = parse_digits_reference(
            &std::fs::read_to_string(&ref_path).unwrap_or_else(|_| panic!("{} missing: run exercises/L2/mnist_mlp.py --all --write", ref_path.display())),
        );
        assert_eq!(reference.loss.len(), case.epochs + 1, "{}", case.name);
        let mut t = DigitsTrainer::new(case.cfg.clone(), train.len(), test.len());
        run_epochs(&mut t, &train, &test, case.epochs, 1_000);
        for e in 0..=case.epochs {
            for (what, got, want) in [
                ("training loss", t.loss[e].0, reference.loss[e].0),
                ("test loss", t.loss[e].1, reference.loss[e].1),
                ("training accuracy", t.accuracy[e].0, reference.accuracy[e].0),
                ("test accuracy", t.accuracy[e].1, reference.accuracy[e].1),
            ] {
                assert!(close(got, want, 1e-9), "{} epoch {e}: {what} {got} vs reference {want}", case.name);
            }
        }
        let params = t.net.flat_params();
        assert_eq!(params.len(), reference.params.len());
        for (i, (got, want)) in params.iter().zip(&reference.params).enumerate() {
            assert!(close(*got, *want, 1e-8), "{} parameter {i}: {got} vs reference {want}", case.name);
        }
    }
    let _ = Penalty::None;
}
