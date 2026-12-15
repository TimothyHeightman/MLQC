//! The reference cases shared by the engine's parity test and the Python reference.
//!
//! `cargo run -p mlqc-engine --example export_cases` writes each case (data, starting weights,
//! hyperparameters) to `engine/tests/fixtures/case_<name>.txt`. The annotated script
//! `exercises/L2/train_mlp.py` reads a case, trains the same network with JAX gradients, and
//! writes `ref_<name>.txt`. The test `tests/reference.rs` trains the engine and compares.
//!
//! The files are plain text so that neither side needs a parser library.

use crate::data::{Dataset, Feature};
use crate::cnn::{Block, CnnConfig, CnnTrainer, Pool};
use crate::digits::{Digits, DigitsConfig, DigitsTrainer, Output, SHARD};
use crate::net::{Activation, Init, Optimiser, Penalty};
use crate::train::{Config, Trainer};
use std::fmt::Write;

pub struct Case {
    pub name: &'static str,
    pub cfg: Config,
    pub epochs: usize,
}

pub fn cases() -> Vec<Case> {
    vec![
        Case { name: "circle_tanh", cfg: Config::default(), epochs: 40 },
        Case {
            name: "xor_relu_l2",
            cfg: Config {
                dataset: Dataset::Xor,
                noise: 0.1,
                seed: 11,
                hidden: vec![4, 4],
                activation: Activation::Relu,
                penalty: Penalty::L2,
                rate: 0.003,
                ..Config::default()
            },
            epochs: 40,
        },
        Case {
            name: "bumps_sigmoid_l1",
            cfg: Config {
                dataset: Dataset::Bumps,
                seed: 5,
                n_points: 600,
                train_frac: 0.6,
                features: vec![Feature::X, Feature::Y, Feature::X2, Feature::SinX, Feature::SinY],
                hidden: vec![6],
                activation: Activation::Sigmoid,
                lr: 0.1,
                batch: 16,
                penalty: Penalty::L1,
                rate: 0.001,
                ..Config::default()
            },
            epochs: 40,
        },
        Case {
            name: "spiral_tanh_l1",
            cfg: Config {
                dataset: Dataset::Spiral,
                noise: 0.15,
                seed: 3,
                features: Feature::ALL.to_vec(),
                hidden: vec![6, 5, 3],
                lr: 0.03,
                batch: 7,
                penalty: Penalty::L1,
                rate: 0.01,
                ..Config::default()
            },
            epochs: 40,
        },
        Case {
            name: "circle_adam",
            cfg: Config { lr: 0.01, optimiser: Optimiser::Adam, init: Init::Xavier, init_seed: 7, ..Config::default() },
            epochs: 40,
        },
        Case {
            name: "xor_adam_l2",
            cfg: Config {
                dataset: Dataset::Xor,
                noise: 0.1,
                seed: 11,
                hidden: vec![4, 4],
                activation: Activation::Relu,
                lr: 0.01,
                optimiser: Optimiser::Adam,
                penalty: Penalty::L2,
                rate: 0.01,
                ..Config::default()
            },
            epochs: 40,
        },
        Case {
            name: "xor_adamw_l2",
            cfg: Config {
                dataset: Dataset::Xor,
                noise: 0.1,
                seed: 11,
                hidden: vec![4, 4],
                activation: Activation::Relu,
                init: Init::He,
                init_seed: 2,
                lr: 0.01,
                optimiser: Optimiser::AdamW,
                penalty: Penalty::L2,
                rate: 0.01,
                ..Config::default()
            },
            epochs: 40,
        },
        Case {
            name: "spiral_skip_adamw_l1",
            cfg: Config {
                dataset: Dataset::Spiral,
                noise: 0.1,
                seed: 3,
                features: vec![Feature::X, Feature::Y, Feature::SinX, Feature::SinY],
                hidden: vec![6, 6, 6],
                lr: 0.01,
                batch: 12,
                optimiser: Optimiser::AdamW,
                penalty: Penalty::L1,
                rate: 0.003,
                skips: vec![(0, 1), (1, 2), (0, 2)],
                ..Config::default()
            },
            epochs: 40,
        },
        Case {
            name: "plane_skip_sgd",
            cfg: Config {
                dataset: Dataset::Plane,
                noise: 0.2,
                seed: 8,
                hidden: vec![5, 5],
                activation: Activation::Sigmoid,
                lr: 0.03,
                skips: vec![(0, 1)],
                ..Config::default()
            },
            epochs: 40,
        },
    ]
}

/// The skip connections of a network as " from>to" pairs of layer positions.
fn skip_text(net: &crate::net::Net) -> String {
    let mut s = String::new();
    for (to, layer) in net.layers.iter().enumerate() {
        for from in &layer.skip_from {
            write!(s, " {from}>{to}").unwrap();
        }
    }
    s
}

fn row(out: &mut String, values: &[f64]) {
    for (i, v) in values.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        // 17 significant digits: an f64 survives the trip through text unchanged.
        write!(out, "{v:.16e}").unwrap();
    }
    out.push('\n');
}

/// Is a banked case file the one this build would export? Words have to agree to the letter and
/// numbers to twelve digits. The last digit is left free because `cos`, `exp`, `ln` and `tanh`
/// come from the maths library of the machine, and the libraries of macOS and Linux round the
/// last bit differently; a case file banked on one would otherwise count as stale on the other.
pub fn same_case(banked: &str, fresh: &str) -> bool {
    let (mut a, mut b) = (banked.split_whitespace(), fresh.split_whitespace());
    loop {
        match (a.next(), b.next()) {
            (None, None) => return true,
            (Some(x), Some(y)) if x == y => {}
            (Some(x), Some(y)) => match (x.parse::<f64>(), y.parse::<f64>()) {
                (Ok(p), Ok(q)) if (p - q).abs() <= 1e-12 * p.abs().max(q.abs()).max(1.0) => {}
                _ => return false,
            },
            _ => return false,
        }
    }
}

/// The case as text: hyperparameters, both data splits as feature matrices, starting weights.
pub fn case_to_text(case: &Case) -> String {
    let t = Trainer::new(case.cfg.clone());
    let cfg = &case.cfg;
    let d = cfg.features.len();
    let mut s = String::new();
    writeln!(s, "case {}", case.name).unwrap();
    writeln!(s, "sizes {}", cfg.sizes().iter().map(|n| n.to_string()).collect::<Vec<_>>().join(" ")).unwrap();
    writeln!(s, "hidden {}", cfg.activation.key()).unwrap();
    writeln!(s, "output {}", cfg.output_activation().key()).unwrap();
    writeln!(s, "lr {:.16e}", cfg.lr).unwrap();
    writeln!(s, "batch {}", cfg.batch).unwrap();
    writeln!(s, "penalty {}", cfg.penalty.key()).unwrap();
    writeln!(s, "rate {:.16e}", cfg.rate).unwrap();
    writeln!(s, "optimiser {}", cfg.optimiser.key()).unwrap();
    writeln!(s, "skips{}", skip_text(&t.net)).unwrap();
    writeln!(s, "epochs {}", case.epochs).unwrap();
    for (name, (x, y)) in [("train", t.train_matrices()), ("test", t.test_matrices())] {
        writeln!(s, "{name} {} {d}", y.len()).unwrap();
        for (i, label) in y.iter().enumerate() {
            let mut r = x[i * d..(i + 1) * d].to_vec();
            r.push(*label);
            row(&mut s, &r);
        }
    }
    for (li, layer) in t.net.layers.iter().enumerate() {
        writeln!(s, "layer {li} {} {}", layer.n_out, layer.n_in).unwrap();
        for j in 0..layer.n_out {
            row(&mut s, &layer.w[j * layer.n_in..(j + 1) * layer.n_in]);
        }
        row(&mut s, &layer.b);
    }
    s
}

/// What the Python reference reports.
pub struct Reference {
    /// (training loss, validation loss): entry 0 before training, then after each epoch.
    pub losses: Vec<(f64, f64)>,
    /// Final parameters in `Net::flat_params` order.
    pub params: Vec<f64>,
}

pub fn parse_reference(text: &str) -> Reference {
    let mut losses = Vec::new();
    let mut params = Vec::new();
    for line in text.lines() {
        let mut it = line.split_whitespace();
        match it.next() {
            Some("epoch") => {
                let v: Vec<f64> = it.skip(1).map(|t| t.parse().expect("bad number in reference")).collect();
                losses.push((v[0], v[1]));
            }
            Some("params") => params = it.map(|t| t.parse().expect("bad number in reference")).collect(),
            _ => {}
        }
    }
    Reference { losses, params }
}

// ------------------------------------------------------------------------------------ digits

/// A reference case on MNIST. The case file lists which images are used, by position in the data
/// files, and the starting weights; the Python reference reads the same data files.
pub struct DigitsCase {
    pub name: &'static str,
    pub cfg: DigitsConfig,
    pub epochs: usize,
}

pub fn digits_cases() -> Vec<DigitsCase> {
    vec![
        DigitsCase { name: "digits_ten_sigmoid", cfg: DigitsConfig { n_images: 420, batch: 16, ..DigitsConfig::default() }, epochs: 4 },
        DigitsCase {
            name: "digits_one_tanh_adam_l2_skip",
            cfg: DigitsConfig {
                n_images: 350,
                seed: 4,
                init_seed: 3,
                hidden: vec![16, 16],
                activation: Activation::Tanh,
                output: Output::OneNode,
                lr: 0.003,
                batch: 20,
                optimiser: Optimiser::Adam,
                penalty: Penalty::L2,
                rate: 0.001,
                skips: vec![(0, 1)],
                ..DigitsConfig::default()
            },
            epochs: 4,
        },
        DigitsCase {
            name: "digits_ten_relu_adamw_l1",
            cfg: DigitsConfig {
                n_images: 420,
                seed: 9,
                init: Init::He,
                hidden: vec![32],
                activation: Activation::Relu,
                lr: 0.003,
                batch: 25,
                optimiser: Optimiser::AdamW,
                penalty: Penalty::L1,
                rate: 0.0005,
                ..DigitsConfig::default()
            },
            epochs: 3,
        },
    ]
}

/// Read MNIST from the site's data folder: the first `train_files` files of training images, and
/// the test images.
pub fn load_mnist(dir: &std::path::Path, train_files: usize) -> Result<(Digits, Digits), String> {
    let read = |name: &str| std::fs::read(dir.join(name)).map_err(|e| format!("{}: {e}", dir.join(name).display()));
    let labels = read("mnist-labels.bin")?;
    if labels.len() != 70_000 {
        return Err(format!("mnist-labels.bin has {} bytes, not 70,000", labels.len()));
    }
    let mut train = Digits::default();
    for k in 0..train_files.min(6) {
        train.extend(&read(&format!("mnist-train-{k}.bin"))?, &labels[k * SHARD..(k + 1) * SHARD])?;
    }
    let test = Digits::new(read("mnist-test.bin")?, labels[60_000..].to_vec())?;
    Ok((train, test))
}

pub fn digits_case_to_text(case: &DigitsCase, train: &Digits, test: &Digits) -> String {
    let t = DigitsTrainer::new(case.cfg.clone(), train.len(), test.len());
    let cfg = &case.cfg;
    let join = |v: &[u32]| v.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" ");
    let mut s = String::new();
    writeln!(s, "case {}", case.name).unwrap();
    writeln!(s, "sizes {}", cfg.sizes().iter().map(|n| n.to_string()).collect::<Vec<_>>().join(" ")).unwrap();
    writeln!(s, "hidden {}", cfg.activation.key()).unwrap();
    writeln!(s, "output {}", cfg.output.key()).unwrap();
    writeln!(s, "lr {:.16e}", cfg.lr).unwrap();
    writeln!(s, "batch {}", cfg.batch).unwrap();
    writeln!(s, "penalty {}", cfg.penalty.key()).unwrap();
    writeln!(s, "rate {:.16e}", cfg.rate).unwrap();
    writeln!(s, "optimiser {}", cfg.optimiser.key()).unwrap();
    writeln!(s, "skips{}", skip_text(&t.net)).unwrap();
    writeln!(s, "epochs {}", case.epochs).unwrap();
    writeln!(s, "train_idx {}", join(&t.train_idx)).unwrap();
    writeln!(s, "test_idx {}", join(&t.test_idx)).unwrap();
    for (li, layer) in t.net.layers.iter().enumerate() {
        writeln!(s, "layer {li} {} {}", layer.n_out, layer.n_in).unwrap();
        for j in 0..layer.n_out {
            row(&mut s, &layer.w[j * layer.n_in..(j + 1) * layer.n_in]);
        }
        row(&mut s, &layer.b);
    }
    s
}

pub struct DigitsReference {
    /// (training, test) loss and accuracy: entry 0 before training, then after each epoch.
    pub loss: Vec<(f64, f64)>,
    pub accuracy: Vec<(f64, f64)>,
    pub params: Vec<f64>,
}

pub fn parse_digits_reference(text: &str) -> DigitsReference {
    let mut r = DigitsReference { loss: Vec::new(), accuracy: Vec::new(), params: Vec::new() };
    for line in text.lines() {
        let mut it = line.split_whitespace();
        match it.next() {
            Some("epoch") => {
                let v: Vec<f64> = it.skip(1).map(|t| t.parse().expect("bad number in reference")).collect();
                r.loss.push((v[0], v[1]));
                r.accuracy.push((v[2], v[3]));
            }
            Some("params") => r.params = it.map(|t| t.parse().expect("bad number in reference")).collect(),
            _ => {}
        }
    }
    r
}

// ------------------------------------------------------------------------------------ convolution

/// A reference case of the convolutional network on MNIST, read by `exercises/L3/cnn.py`.
pub struct CnnCase {
    pub name: &'static str,
    pub cfg: CnnConfig,
    pub epochs: usize,
}

pub fn cnn_cases() -> Vec<CnnCase> {
    let block = |filters, window, stride, same, pool| Block { filters, window, stride, same, pool };
    vec![
        CnnCase {
            name: "cnn_two_blocks_adam",
            cfg: CnnConfig {
                n_images: 280,
                batch: 16,
                blocks: vec![block(4, 5, 1, false, Pool::Max), block(8, 3, 1, false, Pool::Max)],
                dense: 16,
                ..CnnConfig::default()
            },
            epochs: 3,
        },
        CnnCase {
            name: "cnn_stride_same_avg_dropout_l2",
            cfg: CnnConfig {
                n_images: 280,
                seed: 6,
                init_seed: 2,
                init: Init::Xavier,
                batch: 20,
                blocks: vec![block(4, 3, 2, true, Pool::None), block(4, 3, 1, true, Pool::Avg)],
                dense: 12,
                activation: Activation::Tanh,
                optimiser: Optimiser::Sgd,
                lr: 0.05,
                penalty: Penalty::L2,
                rate: 0.001,
                dropout: 0.25,
                ..CnnConfig::default()
            },
            epochs: 3,
        },
        CnnCase {
            name: "cnn_skip_no_dense_adamw_l1",
            cfg: CnnConfig {
                n_images: 210,
                seed: 3,
                init_seed: 5,
                init: Init::Xavier,
                batch: 14,
                blocks: vec![block(3, 3, 1, true, Pool::None), block(3, 5, 1, true, Pool::None)],
                dense: 0,
                activation: Activation::Sigmoid,
                optimiser: Optimiser::AdamW,
                lr: 0.002,
                penalty: Penalty::L1,
                rate: 0.0005,
                dropout: 0.5,
                skips: vec![(0, 1)],
                ..CnnConfig::default()
            },
            epochs: 2,
        },
    ]
}

pub fn cnn_case_to_text(case: &CnnCase, train: &Digits, test: &Digits) -> String {
    let t = CnnTrainer::new(case.cfg.clone(), train.len(), test.len()).expect("a reference case must be buildable");
    let cfg = &case.cfg;
    let join = |v: &[u32]| v.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" ");
    let mut s = String::new();
    writeln!(s, "case {}", case.name).unwrap();
    for (b, st) in t.net.blocks.iter().zip(&t.net.stages) {
        // filters window stride pool, then the padding before and after, and the size of the map the convolution produces
        let after = ((st.conv.h - 1) * b.stride + b.window).saturating_sub(st.input.h) - st.pad;
        writeln!(s, "block {} {} {} {} {} {} {}", b.filters, b.window, b.stride, b.pool.key(), st.pad, after, st.conv.h).unwrap();
    }
    writeln!(s, "dense {}", cfg.dense).unwrap();
    writeln!(s, "activation {}", cfg.activation.key()).unwrap();
    writeln!(s, "lr {:.16e}", cfg.lr).unwrap();
    writeln!(s, "batch {}", cfg.batch).unwrap();
    writeln!(s, "penalty {}", cfg.penalty.key()).unwrap();
    writeln!(s, "rate {:.16e}", cfg.rate).unwrap();
    writeln!(s, "optimiser {}", cfg.optimiser.key()).unwrap();
    writeln!(s, "dropout {:.16e}", cfg.dropout).unwrap();
    writeln!(s, "seed {}", cfg.seed).unwrap();
    writeln!(s, "skips{}", t.net.skips.iter().map(|(i, j)| format!(" {i}>{j}")).collect::<String>()).unwrap();
    writeln!(s, "epochs {}", case.epochs).unwrap();
    writeln!(s, "train_idx {}", join(&t.train_idx)).unwrap();
    writeln!(s, "test_idx {}", join(&t.test_idx)).unwrap();
    for (li, layer) in t.net.layers.iter().enumerate() {
        writeln!(s, "layer {li} {} {}", layer.w.len(), layer.b.len()).unwrap();
        row(&mut s, &layer.w);
        row(&mut s, &layer.b);
    }
    s
}

// ------------------------------------------------------------------------------------ Ising

/// A reference case of the Ising page, read by `exercises/L3/ising.py`. The configurations are
/// written into the case file, so the reference trains on exactly the engine's data.
pub struct IsingCase {
    pub name: &'static str,
    pub spec: crate::ising::IsingSpec,
    pub band: (usize, usize),
    /// The network: a dense one, or a convolutional one.
    pub dense: Option<DigitsConfig>,
    pub conv: Option<CnnConfig>,
    pub epochs: usize,
}

pub fn ising_cases() -> Vec<IsingCase> {
    use crate::ising::IsingSpec;
    use crate::net::LrSchedule;
    vec![
        IsingCase {
            name: "ising_dense_cosine_betas",
            spec: IsingSpec { l: 8, per_chain: 1, seed: 3 },
            band: (10, 40),
            dense: Some(DigitsConfig {
                hidden: vec![6],
                activation: Activation::Tanh,
                optimiser: Optimiser::Adam,
                lr: 0.01,
                batch: 16,
                penalty: Penalty::L2,
                rate: 0.001,
                beta1: 0.5,
                beta2: 0.99,
                schedule: LrSchedule::Cosine(4),
                seed: 3,
                init_seed: 2,
                ..DigitsConfig::default()
            }),
            conv: None,
            epochs: 3,
        },
        IsingCase {
            name: "ising_conv_step_no_momentum",
            spec: IsingSpec { l: 8, per_chain: 1, seed: 4 },
            band: (8, 42),
            dense: None,
            conv: Some(CnnConfig {
                blocks: vec![Block { filters: 3, window: 3, stride: 1, same: false, pool: Pool::Max }],
                dense: 5,
                optimiser: Optimiser::AdamW,
                lr: 0.005,
                batch: 12,
                dropout: 0.25,
                beta1: 0.0,
                beta2: 0.9,
                schedule: LrSchedule::Step(1),
                seed: 4,
                init_seed: 7,
                ..CnnConfig::default()
            }),
            epochs: 3,
        },
    ]
}

/// The data and the trainer of a case, as the page would build them.
pub fn ising_case_build(case: &IsingCase) -> (crate::ising::IsingData, crate::ising::IsingTrainer) {
    use crate::ising::{Generator, IsingTrainer};
    let mut g = Generator::new(case.spec);
    g.work(usize::MAX);
    let mut data = g.finish();
    let trainer = match (&case.dense, &case.conv) {
        (Some(cfg), _) => IsingTrainer::dense(cfg.clone(), &mut data, case.band),
        (None, Some(cfg)) => IsingTrainer::conv(cfg.clone(), &mut data, case.band).expect("a reference case must be buildable"),
        (None, None) => panic!("a case needs a network"),
    };
    (data, trainer)
}

pub fn ising_case_to_text(case: &IsingCase) -> String {
    use crate::ising::IsingModel;
    let (mut data, t) = ising_case_build(case);
    let (train, test, scan) = data.split(case.band, case.dense.as_ref().map_or_else(|| case.conv.as_ref().unwrap().seed, |c| c.seed));
    assert_eq!((&train, &test), (&t.sched().train_idx, &t.sched().test_idx));
    let join = |v: &[u32]| v.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" ");
    let mut s = String::new();
    writeln!(s, "case {}", case.name).unwrap();
    writeln!(s, "arch {}", if case.dense.is_some() { "dense" } else { "conv" }).unwrap();
    writeln!(s, "side {}", case.spec.l).unwrap();
    writeln!(s, "classes 2").unwrap();
    writeln!(s, "band {} {}", case.band.0, case.band.1).unwrap();
    match &t.model {
        IsingModel::Dense(d) => {
            let cfg = &d.cfg;
            writeln!(s, "sizes {}", cfg.sizes().iter().map(|n| n.to_string()).collect::<Vec<_>>().join(" ")).unwrap();
            writeln!(s, "hidden {}", cfg.activation.key()).unwrap();
            writeln!(s, "output {}", cfg.output.key()).unwrap();
            writeln!(s, "lr {:.16e}", cfg.lr).unwrap();
            writeln!(s, "batch {}", cfg.batch).unwrap();
            writeln!(s, "penalty {}", cfg.penalty.key()).unwrap();
            writeln!(s, "rate {:.16e}", cfg.rate).unwrap();
            writeln!(s, "optimiser {}", cfg.optimiser.key()).unwrap();
            writeln!(s, "skips{}", skip_text(&d.net)).unwrap();
            writeln!(s, "beta1 {:.16e}\nbeta2 {:.16e}\nschedule {}", cfg.beta1, cfg.beta2, cfg.schedule.key()).unwrap();
        }
        IsingModel::Conv(c) => {
            let cfg = &c.cfg;
            for (b, st) in c.net.blocks.iter().zip(&c.net.stages) {
                let after = ((st.conv.h - 1) * b.stride + b.window).saturating_sub(st.input.h) - st.pad;
                writeln!(s, "block {} {} {} {} {} {} {}", b.filters, b.window, b.stride, b.pool.key(), st.pad, after, st.conv.h).unwrap();
            }
            writeln!(s, "dense {}", cfg.dense).unwrap();
            writeln!(s, "activation {}", cfg.activation.key()).unwrap();
            writeln!(s, "lr {:.16e}", cfg.lr).unwrap();
            writeln!(s, "batch {}", cfg.batch).unwrap();
            writeln!(s, "penalty {}", cfg.penalty.key()).unwrap();
            writeln!(s, "rate {:.16e}", cfg.rate).unwrap();
            writeln!(s, "optimiser {}", cfg.optimiser.key()).unwrap();
            writeln!(s, "dropout {:.16e}", cfg.dropout).unwrap();
            writeln!(s, "seed {}", cfg.seed).unwrap();
            writeln!(s, "skips{}", c.net.skips.iter().map(|(i, j)| format!(" {i}>{j}")).collect::<String>()).unwrap();
            writeln!(s, "beta1 {:.16e}\nbeta2 {:.16e}\nschedule {}", cfg.beta1, cfg.beta2, cfg.schedule.key()).unwrap();
        }
    }
    writeln!(s, "epochs {}", case.epochs).unwrap();
    writeln!(s, "train_idx {}", join(&train)).unwrap();
    writeln!(s, "test_idx {}", join(&test)).unwrap();
    writeln!(s, "scan_idx {}", join(&scan)).unwrap();
    // One line per configuration: its temperature (as a position on the grid), its chain, its
    // label for this band, and its spins row by row (1 up, 0 down).
    for i in 0..data.len() {
        let spins: String = data.configs.image(i).iter().map(|p| if *p != 0 { '1' } else { '0' }).collect();
        writeln!(s, "config {} {} {} {spins}", data.temp_of[i], data.chain_of[i], data.configs.label(i)).unwrap();
    }
    match &t.model {
        IsingModel::Dense(d) => {
            for (li, layer) in d.net.layers.iter().enumerate() {
                writeln!(s, "layer {li} {} {}", layer.n_out, layer.n_in).unwrap();
                for j in 0..layer.n_out {
                    row(&mut s, &layer.w[j * layer.n_in..(j + 1) * layer.n_in]);
                }
                row(&mut s, &layer.b);
            }
        }
        IsingModel::Conv(c) => {
            for (li, layer) in c.net.layers.iter().enumerate() {
                writeln!(s, "layer {li} {} {}", layer.w.len(), layer.b.len()).unwrap();
                row(&mut s, &layer.w);
                row(&mut s, &layer.b);
            }
        }
    }
    s
}

/// The scan lines of an Ising reference: per temperature (confidence, probability of "disordered").
pub fn parse_scan_reference(text: &str) -> Vec<(f64, f64)> {
    text.lines()
        .filter_map(|line| {
            let mut it = line.split_whitespace();
            (it.next() == Some("scan")).then(|| {
                let v: Vec<f64> = it.skip(1).map(|t| t.parse().expect("bad number in reference")).collect();
                (v[0], v[1])
            })
        })
        .collect()
}

/// The early-stop case: test-loss curves of several kinds, and the rule to apply to each.
pub struct StopCase {
    pub rule: crate::stop::EarlyStop,
    pub curve: Vec<f64>,
}

pub fn stop_cases() -> Vec<StopCase> {
    use crate::stop::EarlyStop;
    let mut rng = crate::rng::Rng::new(2026);
    let mut out = Vec::new();
    // A loss that decays to a floor at three speeds, with noise and now and then a bad epoch.
    for (time, noise, window, tolerance) in [(6.0, 0.005, 5, 0.01), (25.0, 0.02, 10, 0.01), (25.0, 0.02, 20, 0.005), (80.0, 0.05, 40, 0.02)] {
        let curve = (0..240)
            .map(|e| {
                let clean = 0.1 + (-(e as f64) / time).exp();
                let bad = if rng.uniform() < 0.03 { 1.0 + rng.range(0.05, 0.3) } else { 1.0 };
                clean * (1.0 + noise * rng.normal(0.0, 1.0)) * bad
            })
            .collect();
        out.push(StopCase { rule: EarlyStop { window, tolerance }, curve });
    }
    // Overfitting: down, then up again.
    out.push(StopCase { rule: EarlyStop { window: 8, tolerance: 0.01 }, curve: (0..120).map(|e| 0.2 + (-(e as f64) / 10.0).exp() + 0.002 * e as f64).collect() });
    // A plateau before the fall, where the rule stops although there is more to come.
    out.push(StopCase { rule: EarlyStop { window: 10, tolerance: 0.01 }, curve: (0..120).map(|e| 0.7 - 0.3 * ((e as f64 - 60.0) / 5.0).tanh()).collect() });
    // Constant, zero throughout, and too short for the window.
    out.push(StopCase { rule: EarlyStop { window: 3, tolerance: 0.001 }, curve: vec![0.5; 12] });
    out.push(StopCase { rule: EarlyStop { window: 3, tolerance: 0.001 }, curve: vec![0.0; 12] });
    out.push(StopCase { rule: EarlyStop { window: 50, tolerance: 0.01 }, curve: (0..30).map(|e| 1.0 / (1.0 + e as f64)).collect() });
    out
}

pub fn stop_cases_to_text() -> String {
    let mut out = String::from("# One line per curve: window, tolerance, then the test loss after each epoch.\n");
    for case in stop_cases() {
        let values: Vec<String> = case.curve.iter().map(|v| format!("{v:?}")).collect();
        writeln!(out, "curve {} {:?} {}", case.rule.window, case.rule.tolerance, values.join(" ")).unwrap();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::same_case;

    #[test]
    fn case_files_agree_up_to_the_last_digit_and_no_further() {
        assert!(same_case("lr 1.0000000000000000e-2\nw 3.3333333333333331e-1 x", "lr 1.0000000000000002e-2\nw  3.3333333333333337e-1 x"));
        assert!(!same_case("lr 1.0000000000000000e-2", "lr 1.0000000001000000e-2"), "a tenth digit is a different case");
        assert!(!same_case("optimiser adam", "optimiser sgd"), "words agree to the letter");
        assert!(!same_case("a 1 2", "a 1"), "a missing value is a different case");
        assert!(same_case("w 0.0000000000000000e0", "w 1.0000000000000000e-17"), "rounding around zero");
    }
}

