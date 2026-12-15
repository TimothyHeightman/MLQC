//! Gates for the convolutional network: its shapes, the convolution against its definition, the
//! gradient against finite differences, receptive fields, the incremental trainer, and runs on
//! real MNIST against the Python reference (`exercises/L3/cnn.py`).

use mlqc_engine::cnn::{conv_out, dropout_uniform, Block, Cnn, CnnConfig, CnnTrainer, Pool};
use mlqc_engine::digits::PIXELS;
use mlqc_engine::fixture::{cnn_case_to_text, cnn_cases, load_mnist, parse_digits_reference};
use mlqc_engine::{Activation, Digits, Init, Optimiser, Penalty, Rng};
use std::path::{Path, PathBuf};

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../dist/data")
}

fn block(filters: usize, window: usize, stride: usize, same: bool, pool: Pool) -> Block {
    Block { filters, window, stride, same, pool }
}

fn random_image(rng: &mut Rng) -> Vec<f64> {
    (0..PIXELS).map(|_| if rng.uniform() < 0.3 { rng.uniform() } else { 0.0 }).collect()
}

#[test]
fn shapes_parameters_and_cost_of_the_default_network() {
    let cfg = CnnConfig::default();
    let st = cfg.stages().unwrap();
    assert_eq!((st[0].conv.c, st[0].conv.h, st[0].out.h), (6, 24, 12));
    assert_eq!((st[1].conv.c, st[1].conv.h, st[1].out.h), (16, 8, 4));
    // 6·25+6 + 16·6·25+16 + 256·32+32 + 32·10+10
    assert_eq!(cfg.n_params(), Some(11_126));
    assert_eq!(Cnn::new(&cfg, &mut Rng::new(1)).unwrap().n_params(), 11_126);
    // 6·25·24² + 16·6·25·8² + 256·32 + 32·10
    assert_eq!(cfg.multiply_adds(), Some(248_512));

    assert_eq!(conv_out(28, 5, 1, false), Some((24, 0)));
    assert_eq!(conv_out(28, 5, 1, true), Some((28, 2)));
    assert_eq!(conv_out(28, 3, 2, true), Some((14, 0))); // 13·2 + 3 − 28 = 1 cell of padding, all of it after
    assert_eq!(conv_out(28, 7, 2, false), Some((11, 0)));
    assert_eq!(conv_out(4, 7, 1, false), None);

    // A window larger than the map, or a map too small to pool: no network.
    let too_big = CnnConfig { blocks: vec![block(4, 7, 2, false, Pool::Max), block(4, 7, 1, false, Pool::None)], ..CnnConfig::default() };
    assert!(too_big.stages().is_none() && CnnTrainer::new(too_big, 100, 100).is_none());
    // Skip connections only between blocks whose outputs have the same shape.
    let same = CnnConfig { blocks: vec![block(4, 3, 1, true, Pool::None), block(4, 5, 1, true, Pool::None)], skips: vec![(0, 1), (1, 0), (0, 0), (0, 5)], ..CnnConfig::default() };
    assert_eq!(same.valid_skips(), vec![(0, 1)]);
    assert!(CnnConfig { skips: vec![(0, 1)], ..CnnConfig::default() }.valid_skips().is_empty());
}

/// The definition, written as plainly as possible.
fn convolve_by_definition(x: &[f64], n: usize, w: &[f64], bias: f64, k: usize, s: usize, pad: usize, out: usize) -> Vec<f64> {
    let mut z = vec![bias; out * out];
    for i in 0..out {
        for j in 0..out {
            for m in 0..k {
                for q in 0..k {
                    let (r, c) = ((i * s + m) as isize - pad as isize, (j * s + q) as isize - pad as isize);
                    if r >= 0 && c >= 0 && (r as usize) < n && (c as usize) < n {
                        z[i * out + j] += w[m * k + q] * x[r as usize * n + c as usize];
                    }
                }
            }
        }
    }
    z
}

#[test]
fn the_convolution_is_its_definition() {
    let mut rng = Rng::new(12);
    for (k, s, same) in [(3, 1, false), (5, 1, false), (7, 1, false), (3, 1, true), (5, 1, true), (7, 1, true), (3, 2, false), (5, 2, true), (7, 2, true), (7, 2, false)] {
        let cfg = CnnConfig { blocks: vec![block(3, k, s, same, Pool::None)], dense: 0, activation: Activation::Linear, init: Init::Xavier, ..CnnConfig::default() };
        let mut net = Cnn::new(&cfg, &mut rng).unwrap();
        for b in net.layers[0].b.iter_mut() {
            *b = rng.range(-1.0, 1.0);
        }
        let x = random_image(&mut rng);
        let st = net.stages[0];
        let pass = net.forward(&x, None);
        for f in 0..3 {
            let want = convolve_by_definition(&x, 28, &net.layers[0].w[f * k * k..(f + 1) * k * k], net.layers[0].b[f], k, s, st.pad, st.conv.h);
            let got = &pass.conv_z[0][f * st.conv.h * st.conv.w..(f + 1) * st.conv.h * st.conv.w];
            for (a, b) in got.iter().zip(&want) {
                assert!((a - b).abs() < 1e-12, "window {k}, stride {s}, same {same}: {a} vs {b}");
            }
        }
    }
}

fn batch_loss(net: &Cnn, images: &[Vec<f64>], truths: &[usize], dropout: f64) -> f64 {
    images.iter().zip(truths).enumerate().map(|(row, (x, t))| net.loss(&net.forward(x, Some((dropout, 7, 3, row as u64))), *t)).sum::<f64>() / images.len() as f64
}

#[test]
fn the_gradient_matches_finite_differences() {
    let mut rng = Rng::new(2027);
    let configs = vec![
        ("two blocks, max", vec![block(2, 5, 1, false, Pool::Max), block(3, 3, 1, false, Pool::Max)], 5, 0.0, vec![]),
        ("stride 2, same, average", vec![block(2, 3, 2, true, Pool::None), block(2, 3, 1, true, Pool::Avg)], 4, 0.0, vec![]),
        ("window 7, stride 2", vec![block(2, 7, 2, false, Pool::Avg)], 0, 0.0, vec![]),
        ("skip connection, no dense, dropout", vec![block(2, 3, 2, true, Pool::Max), block(2, 5, 1, true, Pool::None), block(2, 3, 1, true, Pool::None)], 0, 0.4, vec![(1, 2)]),
        ("dense only, dropout", vec![], 6, 0.3, vec![]),
        ("one block, dropout on the dense layer", vec![block(3, 5, 2, false, Pool::None)], 5, 0.5, vec![]),
    ];
    for activation in [Activation::Tanh, Activation::Sigmoid, Activation::Relu] {
        for (name, blocks, dense, dropout, skips) in &configs {
            let cfg = CnnConfig { blocks: blocks.clone(), dense: *dense, activation, dropout: *dropout, skips: skips.clone(), init: Init::Xavier, ..CnnConfig::default() };
            let mut net = Cnn::new(&cfg, &mut rng).unwrap_or_else(|| panic!("{name} cannot be built"));
            assert_eq!(net.skips, *skips, "{name}");
            for l in net.layers.iter_mut() {
                for b in l.b.iter_mut() {
                    *b = rng.range(-0.3, 0.3);
                }
            }
            let images: Vec<Vec<f64>> = (0..3).map(|_| random_image(&mut rng)).collect();
            let truths = [3usize, 0, 9];
            let mut grads = net.layers.iter().map(|l| mlqc_engine::cnn::Params { w: vec![0.0; l.w.len()], b: vec![0.0; l.b.len()] }).collect::<Vec<_>>();
            for (row, (x, t)) in images.iter().zip(&truths).enumerate() {
                let pass = net.forward(x, Some((*dropout, 7, 3, row as u64)));
                net.backward(&pass, *t, 1.0 / 3.0, &mut grads);
            }
            let analytic: Vec<f64> = grads.iter().flat_map(|l| l.w.iter().chain(l.b.iter()).copied()).collect();
            let params = net.flat_params();
            let loss = batch_loss(&net, &images, &truths, *dropout);
            let scale = analytic.iter().fold(0.0f64, |m, g| m.max(g.abs()));
            assert!(scale > 0.0, "{name}: the gradient is identically zero");
            let h = 1e-6;
            let floor = 8.0 * f64::EPSILON * loss.max(1.0) / h;
            // Every parameter of the small layers, a sample of the large ones.
            let stride = (params.len() / 400).max(1);
            let mut probe = net.clone();
            let mut worst = 0.0f64;
            for i in (0..params.len()).step_by(stride) {
                let mut p = params.clone();
                p[i] += h;
                probe.set_flat_params(&p);
                let up = batch_loss(&probe, &images, &truths, *dropout);
                p[i] -= 2.0 * h;
                probe.set_flat_params(&p);
                let down = batch_loss(&probe, &images, &truths, *dropout);
                worst = worst.max((((up - down) / (2.0 * h) - analytic[i]).abs() - floor).max(0.0) / scale);
            }
            // ReLU and max pooling have kinks; a finite difference that straddles one is off by O(h).
            let tol = if activation == Activation::Relu { 2e-4 } else { 1e-6 };
            assert!(worst < tol, "{name}, {activation:?}: relative gradient error {worst:.2e}");
        }
    }
}

#[test]
fn an_output_is_its_bias_plus_one_term_per_unit_it_reads() {
    // With a dense layer the output reads its units; without one, every cell of the last block;
    // with no block at all, the pixels. In each case the terms add up to the score.
    let mut rng = Rng::new(31);
    for (blocks, dense, reads) in [(vec![block(4, 5, 1, false, Pool::Max)], 12, 12), (vec![block(3, 5, 2, false, Pool::None)], 0, 3 * 12 * 12), (vec![], 0, 784), (vec![], 9, 9)] {
        let net = Cnn::new(&CnnConfig { blocks, dense, ..CnnConfig::default() }, &mut rng).expect("the network can be built");
        let image = random_image(&mut rng);
        let pass = net.forward(&image, None);
        for k in 0..10 {
            let (bias, terms) = net.output_terms(&pass, k);
            assert_eq!(terms.len(), reads);
            let score = bias + terms.iter().sum::<f64>();
            assert!((score - pass.logits[k]).abs() < 1e-12 * (1.0 + pass.logits[k].abs()), "output {k}: {score} against {}", pass.logits[k]);
        }
        // With dropout the terms are those of the units that were kept, scaled as the pass scaled them.
        let dropped = net.forward(&image, Some((0.5, 3, 7, 0)));
        let (bias, terms) = net.output_terms(&dropped, 4);
        assert!((bias + terms.iter().sum::<f64>() - dropped.logits[4]).abs() < 1e-12 * (1.0 + dropped.logits[4].abs()));
    }
}

#[test]
fn a_cell_depends_on_exactly_its_receptive_field() {
    let mut rng = Rng::new(5);
    for blocks in [
        vec![block(2, 5, 1, false, Pool::Max), block(2, 5, 1, false, Pool::Max)],
        vec![block(2, 3, 2, true, Pool::None), block(2, 3, 1, true, Pool::Avg)],
        vec![block(2, 7, 1, true, Pool::Max)],
        vec![block(2, 3, 1, false, Pool::None), block(2, 5, 2, false, Pool::None)],
    ] {
        let cfg = CnnConfig { blocks: blocks.clone(), activation: Activation::Tanh, init: Init::Xavier, ..CnnConfig::default() };
        let net = Cnn::new(&cfg, &mut rng).unwrap();
        let last = blocks.len() - 1;
        let out = net.stages[last].out;
        let x: Vec<f64> = (0..PIXELS).map(|_| rng.uniform()).collect();
        let base = net.forward(&x, None);
        for _ in 0..6 {
            let (y, xx) = ((rng.uniform() * out.h as f64) as usize % out.h, (rng.uniform() * out.w as f64) as usize % out.w);
            let fields = net.receptive(last, y, xx, true);
            let &(what, top, left, bottom, right) = fields.last().unwrap();
            assert_eq!(what, 0, "the last field is on the image");
            let cell = |pass: &mlqc_engine::cnn::Pass| pass.out[last][y * out.w + xx]; // first map
            let (mut inside_changes, mut outside_changes) = (0, 0);
            for r in 0..28 {
                for c in 0..28 {
                    let mut moved = x.clone();
                    moved[r * 28 + c] += 0.5;
                    let changed = (cell(&net.forward(&moved, None)) - cell(&base)).abs() > 1e-14;
                    if r >= top && r <= bottom && c >= left && c <= right {
                        inside_changes += changed as usize;
                    } else {
                        outside_changes += changed as usize;
                    }
                }
            }
            assert_eq!(outside_changes, 0, "{blocks:?}: a pixel outside the field of cell ({y}, {xx}) changed it");
            assert!(inside_changes > 0, "{blocks:?}: nothing inside the field of cell ({y}, {xx}) matters");
        }
    }
}

fn synthetic(n: usize, seed: u64) -> Digits {
    let mut rng = Rng::new(seed);
    let (mut pixels, mut labels) = (Vec::with_capacity(n * PIXELS), Vec::with_capacity(n));
    for _ in 0..n {
        let label = (rng.uniform() * 10.0) as usize % 10;
        for p in 0..PIXELS {
            pixels.push((rng.uniform() * if p * 10 / PIXELS == label { 255.0 } else { 60.0 }) as u8);
        }
        labels.push(label as u8);
    }
    Digits::new(pixels, labels).unwrap()
}

#[test]
fn the_result_does_not_depend_on_how_the_work_is_sliced() {
    let (train, test) = (synthetic(10_000, 1), synthetic(300, 2));
    let cfg = CnnConfig {
        n_images: 420,
        batch: 13,
        blocks: vec![block(2, 5, 2, false, Pool::Max), block(3, 3, 1, true, Pool::None)],
        dense: 8,
        dropout: 0.5,
        ..CnnConfig::default()
    };
    let run = |budgets: &mut dyn FnMut() -> usize| {
        let mut t = CnnTrainer::new(cfg.clone(), train.len(), test.len()).unwrap();
        while t.epoch < 2 {
            t.work(&train, &test, budgets());
        }
        t
    };
    let a = run(&mut || 1);
    let b = run(&mut || usize::MAX);
    let mut rng = Rng::new(9);
    let c = run(&mut || (rng.uniform() * 200.0) as usize);
    for other in [&b, &c] {
        assert_eq!(a.net, other.net);
        assert_eq!(a.loss, other.loss);
        assert_eq!(a.accuracy, other.accuracy);
        assert_eq!(a.confusion, other.confusion);
    }
    assert_eq!(a.loss.len(), 3);
    // Dropout really dropped something, and the same things each time.
    let kept = (0..1000).filter(|u| dropout_uniform(1, 2, 3, *u) >= 0.5).count();
    assert!((400..600).contains(&kept), "{kept} of 1000 units kept at p = 0.5");
    assert_eq!(dropout_uniform(1, 2, 3, 4), dropout_uniform(1, 2, 3, 4));
    // Reset returns to the start.
    let mut t = run(&mut || 77);
    t.reset_net();
    assert_eq!(t.net, CnnTrainer::new(cfg.clone(), train.len(), test.len()).unwrap().net);
    assert!(t.loss.is_empty());
}

#[test]
fn random_configurations_never_break_the_network() {
    let (train, test) = (synthetic(10_000, 3), synthetic(100, 4));
    let mut rng = Rng::new(404);
    let pick = |rng: &mut Rng, n: usize| (rng.uniform() * n as f64) as usize % n;
    let (mut built, mut refused) = (0, 0);
    for case in 0..300 {
        let n_blocks = pick(&mut rng, 3);
        let blocks: Vec<Block> = (0..n_blocks)
            .map(|_| block([2, 4, 6, 8, 16][pick(&mut rng, 5)], [3, 5, 7][pick(&mut rng, 3)], 1 + pick(&mut rng, 2), rng.uniform() < 0.5, Pool::ALL[pick(&mut rng, 3)]))
            .collect();
        let cfg = CnnConfig {
            n_images: 70,
            seed: case,
            init_seed: case * 7,
            init: Init::ALL[pick(&mut rng, 4)],
            blocks,
            dense: [0, 16, 32][pick(&mut rng, 3)],
            activation: Activation::ALL[pick(&mut rng, 4)],
            lr: [0.0001, 0.003, 0.1, 3.0][pick(&mut rng, 4)],
            batch: [1, 8, 64][pick(&mut rng, 3)],
            penalty: [Penalty::None, Penalty::L1, Penalty::L2][pick(&mut rng, 3)],
            rate: [0.0, 0.001, 1.0][pick(&mut rng, 3)],
            optimiser: Optimiser::ALL[pick(&mut rng, 3)],
            dropout: [0.0, 0.25, 0.5][pick(&mut rng, 3)],
            skips: if rng.uniform() < 0.5 { vec![(0, 1)] } else { vec![] },
            ..CnnConfig::default()
        };
        let ctx = format!("case {case}: {cfg:?}");
        let Some(mut t) = CnnTrainer::new(cfg.clone(), train.len(), test.len()) else {
            assert!(cfg.stages().is_none() && cfg.n_params().is_none(), "refused although buildable; {ctx}");
            refused += 1;
            continue;
        };
        built += 1;
        assert_eq!(Some(t.net.n_params()), cfg.n_params(), "{ctx}");
        while t.epoch < 2 {
            t.work(&train, &test, 25);
        }
        assert_eq!(t.loss.len(), 3, "{ctx}");
        let total: u32 = t.confusion.iter().flatten().sum();
        assert_eq!(total as usize, t.test_idx.len(), "{ctx}");
        for (train_loss, test_loss) in &t.loss {
            assert!(!(*train_loss < 0.0) && !(*test_loss < 0.0), "negative loss; {ctx}");
        }
        let q = t.answer(&vec![0.5; PIXELS]);
        assert_eq!(q.len(), 10, "{ctx}");
        // Every cell of the last block traces back to a patch of the image.
        if let Some(last) = cfg.blocks.len().checked_sub(1) {
            let out = t.net.stages[last].out;
            let fields = t.net.receptive(last, out.h - 1, out.w - 1, true);
            assert_eq!(fields.len(), 2 * cfg.blocks.len(), "{ctx}");
            assert!(fields.iter().all(|(_, top, left, bottom, right)| top <= bottom && left <= right && *bottom < 28 && *right < 28), "{ctx}");
        }
    }
    // Most random choices can be built; the few that cannot must be refused cleanly, and are.
    assert!(built > 150 && refused >= 1, "{built} built, {refused} refused: the sample does not cover both");
    println!("random convolutional configurations: {built} built and trained, {refused} correctly refused");
}

#[test]
fn real_mnist_a_small_network_learns() {
    let Ok((train, test)) = load_mnist(&data_dir(), 1) else {
        println!("skipped: no data files (run tools/make_mnist.py)");
        return;
    };
    let cfg = CnnConfig { n_images: 2_800, blocks: vec![block(4, 5, 1, false, Pool::Max)], dense: 16, ..CnnConfig::default() };
    let mut t = CnnTrainer::new(cfg, train.len(), test.len()).unwrap();
    while t.epoch < 3 {
        t.work(&train, &test, 1_000);
    }
    let (first, last) = (t.accuracy[0].1, t.accuracy[3].1);
    println!("real MNIST, 2,400 training images, 3 epochs, 4 @ 5x5 + pool + dense 16: test accuracy {first:.3} -> {last:.3}");
    assert!(last > 0.85, "test accuracy only {last}");
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * a.abs().max(b.abs()).max(1e-3)
}

#[test]
fn training_matches_the_python_reference() {
    let Ok((train, test)) = load_mnist(&data_dir(), 1) else {
        println!("skipped: no data files (run tools/make_mnist.py)");
        return;
    };
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    for case in cnn_cases() {
        let case_path = dir.join(format!("case_{}.txt", case.name));
        let banked = std::fs::read_to_string(&case_path)
            .unwrap_or_else(|_| panic!("{} missing: run `cargo run -p mlqc-engine --example export_cases`", case_path.display()));
        assert!(mlqc_engine::fixture::same_case(&banked, &cnn_case_to_text(&case, &train, &test)), "case file for {} is stale: re-export and rerun the Python reference", case.name);
        let ref_path = dir.join(format!("ref_{}.txt", case.name));
        let reference = parse_digits_reference(
            &std::fs::read_to_string(&ref_path).unwrap_or_else(|_| panic!("{} missing: run exercises/L3/cnn.py --all --write", ref_path.display())),
        );
        assert_eq!(reference.loss.len(), case.epochs + 1, "{}", case.name);
        let mut t = CnnTrainer::new(case.cfg.clone(), train.len(), test.len()).unwrap();
        while t.epoch < case.epochs {
            t.work(&train, &test, 500);
        }
        for e in 0..=case.epochs {
            for (what, got, want) in [
                ("training loss", t.loss[e].0, reference.loss[e].0),
                ("test loss", t.loss[e].1, reference.loss[e].1),
                ("training accuracy", t.accuracy[e].0, reference.accuracy[e].0),
                ("test accuracy", t.accuracy[e].1, reference.accuracy[e].1),
            ] {
                assert!(close(got, want, 1e-8), "{} epoch {e}: {what} {got} vs reference {want}", case.name);
            }
        }
        let params = t.net.flat_params();
        assert_eq!(params.len(), reference.params.len());
        for (i, (got, want)) in params.iter().zip(&reference.params).enumerate() {
            assert!(close(*got, *want, 1e-7), "{} parameter {i}: {got} vs reference {want}", case.name);
        }
    }
}
