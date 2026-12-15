//! Gates for the Ising case study: the sampler against exact results, the data set, the
//! schedule and Adam's two memories against their definitions, and the trainer.

use mlqc_engine::cnn::{Block, CnnConfig, Pool};
use mlqc_engine::ising::{
    critical_temperature, equilibration_sweeps, estimates, gap_sweeps, onsager_magnetisation, temperature, Generator, IsingData, IsingModel, IsingSpec, IsingTrainer, Lattice,
    ScanPoint, CHAINS, N_TEMPS, SCAN_CHAINS, TEST_CHAINS, TRAIN_CHAINS,
};
use mlqc_engine::fixture::{ising_case_build, ising_case_to_text, ising_cases, parse_digits_reference, parse_scan_reference};
use mlqc_engine::{Activation, DigitsConfig, Init, Loss, LrSchedule, Net, OptState, Optimiser, Penalty, Rng};
use std::path::Path;

/// Exact mean energy per spin and mean |m| of the 4 × 4 periodic lattice, by summing over all
/// 2¹⁶ configurations.
fn exact_4x4(t: f64) -> (f64, f64) {
    let l = 4;
    let (mut z, mut e_sum, mut m_sum) = (0.0f64, 0.0f64, 0.0f64);
    for state in 0u32..(1 << 16) {
        let spin = |r: usize, c: usize| if state >> (r % l * l + c % l) & 1 == 1 { 1i32 } else { -1 };
        let (mut energy, mut m) = (0i32, 0i32);
        for r in 0..l {
            for c in 0..l {
                energy -= spin(r, c) * (spin(r + 1, c) + spin(r, c + 1));
                m += spin(r, c);
            }
        }
        let w = (-(energy as f64) / t).exp();
        z += w;
        e_sum += w * energy as f64 / 16.0;
        m_sum += w * (m.abs() as f64) / 16.0;
    }
    (e_sum / z, m_sum / z)
}

fn mean_se(v: &[f64]) -> (f64, f64) {
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    (mean, (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0) / n).sqrt())
}

#[test]
fn the_sampler_matches_exact_enumeration_on_4x4() {
    // Below, at and above the transition. Each chain is one independent observation.
    for (k, t) in [1.5, 2.27, 3.5].into_iter().enumerate() {
        let (exact_e, exact_m) = exact_4x4(t);
        let (mut es, mut ms) = (Vec::new(), Vec::new());
        for chain in 0..48 {
            let mut rng = Rng::new(1000 * (k as u64 + 1) + chain);
            let mut lat = Lattice::random(4, &mut rng);
            for _ in 0..500 {
                lat.sweep(t, &mut rng);
            }
            let (mut e, mut m) = (0.0, 0.0);
            let sweeps = 6000;
            for _ in 0..sweeps {
                lat.sweep(t, &mut rng);
                e += lat.energy();
                m += lat.magnetisation().abs();
            }
            es.push(e / sweeps as f64);
            ms.push(m / sweeps as f64);
        }
        let ((e, e_se), (m, m_se)) = (mean_se(&es), mean_se(&ms));
        // The test must be able to see a small bias: the errors are well under a percent.
        assert!(e_se < 0.004 && m_se < 0.004, "T = {t}: standard errors {e_se:.4}, {m_se:.4}");
        assert!((e - exact_e).abs() < 4.0 * e_se, "T = {t}: energy {e:.5} ± {e_se:.5}, exact {exact_e:.5}");
        assert!((m - exact_m).abs() < 4.0 * m_se, "T = {t}: |m| {m:.5} ± {m_se:.5}, exact {exact_m:.5}");
    }
}

#[test]
fn energy_and_magnetisation_of_known_configurations() {
    let mut rng = Rng::new(1);
    let mut lat = Lattice::random(6, &mut rng);
    lat.spins.iter_mut().for_each(|s| *s = 1);
    assert_eq!((lat.energy(), lat.magnetisation()), (-2.0, 1.0));
    // A chequerboard has every bond unsatisfied.
    for (i, s) in lat.spins.iter_mut().enumerate() {
        *s = if (i / 6 + i % 6) % 2 == 0 { 1 } else { -1 };
    }
    assert_eq!((lat.energy(), lat.magnetisation()), (2.0, 0.0));
    // At a very low temperature nothing that raises the energy is accepted: all up stays all up.
    lat.spins.iter_mut().for_each(|s| *s = 1);
    for _ in 0..50 {
        lat.sweep(0.05, &mut rng);
    }
    assert_eq!(lat.magnetisation(), 1.0);
    assert!((critical_temperature() - 2.269185).abs() < 1e-6);
    assert!((onsager_magnetisation(1.5) - 0.986509).abs() < 1e-5, "{}", onsager_magnetisation(1.5));
    assert_eq!(onsager_magnetisation(2.5), 0.0);
    assert_eq!((temperature(0), temperature(10), temperature(50)), (1.0, 1.5, 3.5));
}

fn generate(spec: IsingSpec, budget: &mut dyn FnMut() -> usize) -> IsingData {
    let mut g = Generator::new(spec);
    while !g.finished() {
        g.work(budget());
    }
    assert_eq!(g.progress(), 1.0);
    g.finish()
}

#[test]
fn the_data_set_depends_on_the_seed_only() {
    let spec = IsingSpec { l: 8, per_chain: 2, seed: 5 };
    let a = generate(spec, &mut || 1);
    let b = generate(spec, &mut || usize::MAX);
    let mut rng = Rng::new(3);
    let c = generate(spec, &mut || 1 + (rng.uniform() * 300.0) as usize);
    assert!(a == b && a == c, "the data set changed with the slicing of the work");
    assert_ne!(a, generate(IsingSpec { seed: 6, ..spec }, &mut || 1000));
    // Its shape: every chain gives `per_chain` configurations at each temperature.
    assert_eq!(a.len(), CHAINS * N_TEMPS * 2);
    assert_eq!((a.configs.per_image(), a.configs.classes()), (64, 2));
    let mut count = vec![0usize; CHAINS * N_TEMPS];
    for i in 0..a.len() {
        count[a.chain_of[i] as usize * N_TEMPS + a.temp_of[i] as usize] += 1;
        // The stored bytes read back as the spins they were: inputs of ±1, and the same energy.
        assert!(a.configs.input(i).iter().all(|v| *v == 1.0 || *v == -1.0));
    }
    assert!(count.iter().all(|c| *c == 2));
    // Both signs of the magnetisation appear among the cold configurations.
    let cold: Vec<f64> = (0..a.len()).filter(|i| a.temp_of[*i] == 0).map(|i| a.magnetisation(i)).collect();
    assert!(cold.iter().all(|m| m.abs() > 0.9) && cold.iter().any(|m| *m > 0.0) && cold.iter().any(|m| *m < 0.0), "{cold:?}");
    // Chains are independent draws, not copies: at the hottest temperature no two agree.
    let hot: Vec<&[u8]> = (0..a.len()).filter(|i| a.temp_of[*i] as usize == N_TEMPS - 1).map(|i| a.configs.image(i)).collect();
    for i in 0..hot.len() {
        for j in 0..i {
            assert_ne!(hot[i], hot[j]);
        }
    }
    // The energy read from the stored bytes is the lattice's own.
    let mut lat = Lattice::random(8, &mut Rng::new(1));
    for i in [0, 17, a.len() - 1] {
        for (s, p) in lat.spins.iter_mut().zip(a.configs.image(i)) {
            *s = if *p != 0 { 1 } else { -1 };
        }
        assert_eq!((a.energy(i), a.magnetisation(i)), (lat.energy(), lat.magnetisation()));
    }
}

/// The page's own protocol (few sweeps, so that the data set is ready in a second or two) against
/// one with ten times the sweeps: if cooling were too fast, the two would disagree.
fn protocol_against_longer(l: usize) -> (f64, f64) {
    let spec = IsingSpec { l, per_chain: 5, seed: 11 };
    let short = generate(spec, &mut || usize::MAX);
    let mut g = Generator::with_sweeps(IsingSpec { seed: 12, ..spec }, 10 * equilibration_sweeps(l), 10 * gap_sweeps(l));
    g.work(usize::MAX);
    let long = g.finish();
    let mut zs = Vec::new();
    for value in [0, 1] {
        let f = |d: &IsingData| if value == 0 { d.curve(&|i| d.magnetisation(i).abs()) } else { d.curve(&|i| d.energy(i)) };
        for (a, b) in f(&short).iter().zip(f(&long).iter()) {
            let se = (a.1 * a.1 + b.1 * b.1).sqrt();
            if se > 0.0 {
                zs.push((a.0 - b.0) / se);
            }
        }
    }
    (zs.iter().fold(0.0f64, |m, z| m.max(z.abs())), zs.iter().map(|z| z * z).sum::<f64>() / zs.len() as f64)
}

#[test]
fn the_cooling_protocol_is_long_enough() {
    // About a hundred comparisons, each a difference of two means over 16 chains. If the two
    // protocols sample the same distribution these are roughly Student-t with many degrees of
    // freedom: a largest value near 3 and a mean square near 1 are what to expect.
    let (worst, mean_square) = protocol_against_longer(20);
    assert!(worst < 5.0 && mean_square < 2.0, "L = 20: largest |z| {worst:.2}, mean z² {mean_square:.2}");
    // And against the exact magnetisation far from the transition, where a finite lattice
    // agrees with the infinite one: a single chain frozen into stripes would lower the mean by 0.06.
    let data = generate(IsingSpec { l: 20, per_chain: 5, seed: 11 }, &mut || usize::MAX);
    let m = data.magnetisation_curve();
    assert!((m[10].0 - onsager_magnetisation(1.5)).abs() < 0.004, "|m| at T = 1.5: {:.4} ± {:.4}", m[10].0, m[10].1);
    assert!((m[0].0 - onsager_magnetisation(1.0)).abs() < 0.002, "|m| at T = 1.0: {:.4}", m[0].0);
    assert!(m[50].0 < 0.15, "|m| at T = 3.5: {:.4}", m[50].0);
    assert!(m.windows(2).filter(|w| w[1].0 < w[0].0 + 0.02).count() >= 48, "the magnetisation should fall as the temperature rises");
}

#[test]
fn the_split_follows_the_band() {
    let mut data = generate(IsingSpec { l: 6, per_chain: 3, seed: 2 }, &mut || usize::MAX);
    let band = (10, 40);
    let (train, test, scan) = data.split(band, 1);
    let outside = N_TEMPS - (band.1 - band.0 + 1);
    assert_eq!((train.len(), test.len(), scan.len()), (TRAIN_CHAINS * outside * 3, TEST_CHAINS * outside * 3, SCAN_CHAINS * N_TEMPS * 3));
    for i in train.iter().chain(&test) {
        let (t, chain) = (data.temp_of[*i as usize] as usize, data.chain_of[*i as usize] as usize);
        assert!(!(band.0..=band.1).contains(&t), "a configuration inside the band is in the training or test set");
        assert_eq!(data.configs.label(*i as usize), (t > band.1) as u8);
        assert!(chain < TRAIN_CHAINS + TEST_CHAINS);
    }
    assert!(train.iter().all(|i| (data.chain_of[*i as usize] as usize) < TRAIN_CHAINS));
    assert!(scan.iter().all(|i| data.chain_of[*i as usize] as usize >= TRAIN_CHAINS + TEST_CHAINS), "a scan chain was trained on");
    // The order of training depends on the seed, the membership does not.
    let (again, _, _) = data.split(band, 2);
    assert_ne!(train, again);
    let mut sorted = (train.clone(), again);
    sorted.0.sort();
    sorted.1.sort();
    assert_eq!(sorted.0, sorted.1);
}

#[test]
fn schedules_and_betas_are_their_definitions() {
    assert!((0..200).all(|e| LrSchedule::Constant.factor(e) == 1.0));
    let step = LrSchedule::Step(30);
    assert_eq!((step.factor(0), step.factor(29), step.factor(30), step.factor(59), step.factor(60), step.factor(95)), (1.0, 1.0, 0.5, 0.5, 0.25, 0.125));
    let cos = LrSchedule::Cosine(100);
    assert_eq!((cos.factor(0), cos.factor(100), cos.factor(250)), (1.0, 0.0, 0.0));
    assert!((cos.factor(50) - 0.5).abs() < 1e-15 && (cos.factor(25) - 0.5 * (1.0 + (std::f64::consts::PI / 4.0).cos())).abs() < 1e-15);
    assert!((0..100).all(|e| cos.factor(e + 1) < cos.factor(e)) && !cos.finished(99) && cos.finished(100) && !step.finished(10_000));
    for s in [LrSchedule::Constant, LrSchedule::Step(5), LrSchedule::Cosine(20)] {
        assert_eq!(LrSchedule::from_key(&s.key()), Some(s));
    }
    assert_eq!((LrSchedule::from_key("step0"), LrSchedule::from_key("cosine"), LrSchedule::from_key("stepx"), LrSchedule::from_key("cosine99999999")), (None, None, None, None));

    // Adam with chosen β₁, β₂ on one weight, against the recursion written out by hand.
    let mut rng = Rng::new(4);
    let mut net = Net::new(&[1, 1], Activation::Linear, Activation::Linear, &[], Init::Xavier, &mut rng);
    for (b1, b2) in [(0.9, 0.999), (0.5, 0.9), (0.0, 0.99), (0.99, 0.9999)] {
        let mut state = OptState::new(&net);
        (state.beta1, state.beta2) = (b1, b2);
        let (mut m, mut v, lr) = ([0.0f64; 2], [0.0f64; 2], 0.01);
        for t in 1..=5 {
            let x = [0.3 * t as f64, -1.1];
            let y = [0.7, 0.2];
            let cache = net.forward(&x, 2);
            let (_, g) = net.backward_loss(&cache, &y, Loss::Mse);
            let before = net.flat_params();
            let grads = [g.w[0][0], g.b[0][0]];
            net.step(&g, Optimiser::Adam, &mut state, lr, Penalty::None, 0.0);
            let after = net.flat_params();
            for k in 0..2 {
                m[k] = b1 * m[k] + (1.0 - b1) * grads[k];
                v[k] = b2 * v[k] + (1.0 - b2) * grads[k] * grads[k];
                let want = before[k] - lr * (m[k] / (1.0 - b1.powi(t))) / ((v[k] / (1.0 - b2.powi(t))).sqrt() + 1e-8);
                assert!((after[k] - want).abs() < 1e-15, "β = ({b1}, {b2}), step {t}, parameter {k}: {} vs {want}", after[k]);
            }
        }
    }
}

fn small_conv() -> CnnConfig {
    CnnConfig { blocks: vec![Block { filters: 3, window: 3, stride: 1, same: false, pool: Pool::Max }], dense: 6, batch: 16, lr: 0.01, ..CnnConfig::default() }
}

#[test]
fn the_network_is_the_one_declared_for_the_lattice() {
    for l in [10usize, 20, 30, 40] {
        let mut data = generate(IsingSpec { l, per_chain: 1, seed: 1 }, &mut || usize::MAX);
        let dense = IsingTrainer::dense(DigitsConfig { hidden: vec![8], ..DigitsConfig::default() }, &mut data, (10, 40));
        assert_eq!(dense.shape(), (l * l, 2));
        assert_eq!(dense.n_params(), l * l * 8 + 8 + 8 * 2 + 2);
        let conv = IsingTrainer::conv(small_conv(), &mut data, (10, 40)).unwrap();
        assert_eq!(conv.shape(), (l * l, 2));
        let pooled = (l - 2) / 2;
        assert_eq!(conv.n_params(), 3 * 9 + 3 + 3 * pooled * pooled * 6 + 6 + 6 * 2 + 2);
        match &conv.model {
            IsingModel::Conv(t) => assert_eq!((t.cfg.side, t.cfg.classes, t.cfg.n_params()), (l, 2, Some(conv.n_params()))),
            IsingModel::Dense(_) => unreachable!(),
        }
    }
    // A window that does not fit is refused, not bent.
    let mut data = generate(IsingSpec { l: 10, per_chain: 1, seed: 1 }, &mut || usize::MAX);
    let two = |w| Block { filters: 2, window: w, stride: 2, same: false, pool: Pool::Max };
    assert!(IsingTrainer::conv(CnnConfig { blocks: vec![two(5), two(5)], ..CnnConfig::default() }, &mut data, (10, 40)).is_none());
}

#[test]
#[should_panic(expected = "not the ones this network was declared for")]
fn a_network_refuses_images_of_another_shape() {
    let mut small = generate(IsingSpec { l: 6, per_chain: 1, seed: 1 }, &mut || usize::MAX);
    let big = generate(IsingSpec { l: 8, per_chain: 1, seed: 1 }, &mut || usize::MAX);
    let mut t = IsingTrainer::dense(DigitsConfig::default(), &mut small, (10, 40));
    t.work(&big, 10);
}

/// `plain`: Adam as on the other pages. Otherwise a schedule and other β are in play.
fn run(data: &mut IsingData, conv: bool, plain: bool, epochs: usize, budget: &mut dyn FnMut() -> usize) -> IsingTrainer {
    let band = (10, 40);
    let mut t = if conv {
        let cfg = if plain { small_conv() } else { CnnConfig { schedule: LrSchedule::Step(2), beta1: 0.5, dropout: 0.25, ..small_conv() } };
        IsingTrainer::conv(cfg, data, band).unwrap()
    } else {
        let cfg = DigitsConfig { hidden: vec![12], activation: Activation::Relu, init: Init::He, optimiser: Optimiser::Adam, lr: 0.01, ..DigitsConfig::default() };
        let cfg = if plain { cfg } else { DigitsConfig { activation: Activation::Tanh, schedule: LrSchedule::Cosine(6), beta2: 0.99, ..cfg } };
        IsingTrainer::dense(cfg, data, band)
    };
    let mut scans = 0;
    while t.sched().epoch < epochs || t.scanning().is_some() || t.scan.is_empty() {
        if t.work(data, budget()).1 {
            scans += 1;
        }
    }
    assert_eq!(scans, epochs + 1, "one scan for the untrained network and one per epoch");
    t
}

#[test]
fn training_and_the_scan_do_not_depend_on_the_slicing() {
    let mut data = generate(IsingSpec { l: 10, per_chain: 2, seed: 3 }, &mut || usize::MAX);
    for conv in [false, true] {
        let a = run(&mut data, conv, false, 3, &mut || 1);
        let b = run(&mut data, conv, false, 3, &mut || usize::MAX);
        let mut rng = Rng::new(8);
        let c = run(&mut data, conv, false, 3, &mut || 1 + (rng.uniform() * 400.0) as usize);
        for other in [&b, &c] {
            assert_eq!(a.sched().loss, other.sched().loss);
            assert_eq!(a.sched().accuracy, other.sched().accuracy);
            assert_eq!(a.scan, other.scan);
        }
        assert_eq!(a.scan.len(), N_TEMPS);
        assert!(a.scan.iter().all(|p| (0.5..=1.0).contains(&p.confidence) && (0.0..=1.0).contains(&p.disordered) && p.confidence_se >= 0.0));
    }
}

#[test]
fn a_small_network_finds_the_transition_inside_the_band() {
    // L = 10 for speed: the transition of so small a lattice is broad and sits above 2.269.
    let mut data = generate(IsingSpec { l: 10, per_chain: 5, seed: 7 }, &mut || usize::MAX);
    for conv in [false, true] {
        let t = run(&mut data, conv, true, 10, &mut || 5000);
        let (_, test_accuracy) = t.sched().accuracy.last().copied().unwrap();
        assert!(test_accuracy > 0.95, "conv {conv}: test accuracy {test_accuracy}");
        let (dip, crossing) = t.estimates().unwrap();
        assert!(dip > 1.5 && dip < 3.0, "conv {conv}: lowest confidence at T = {dip}, outside the band the network never saw");
        let crossing = crossing.expect("the probability of 'disordered' should cross one half");
        assert!((crossing - dip).abs() < 0.3, "conv {conv}: the two estimates disagree: {dip} and {crossing}");
        // Far from the transition the network is sure; at the dip it is less so. (Each single
        // reading is confident one way or the other, so the mean does not fall to one half.)
        let lowest = t.scan.iter().map(|p| p.confidence).fold(1.0, f64::min);
        assert!(t.scan[2].confidence > 0.95 && t.scan[48].confidence > 0.9, "conv {conv}");
        assert!(lowest < t.scan[2].confidence.min(t.scan[48].confidence) - 0.03, "conv {conv}: no dip, lowest confidence {lowest}");
        assert!(t.scan[2].disordered < 0.05 && t.scan[48].disordered > 0.9);
    }
}

#[test]
fn estimates_from_a_known_curve() {
    let mut scan = vec![ScanPoint::default(); N_TEMPS];
    for (k, p) in scan.iter_mut().enumerate() {
        p.disordered = if k < 25 { 0.1 } else if k == 25 { 0.4 } else if k == 26 { 0.8 } else { 0.95 };
        p.confidence = p.disordered.max(1.0 - p.disordered);
    }
    let (dip, crossing) = estimates(&scan).unwrap();
    assert_eq!(dip, temperature(25));
    assert!((crossing.unwrap() - (temperature(25) + 0.25 * 0.05)).abs() < 1e-12);
    assert_eq!(estimates(&scan[..10]), None);
    scan.iter_mut().for_each(|p| p.disordered = 0.2);
    assert_eq!(estimates(&scan).unwrap().1, None);
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * a.abs().max(b.abs()).max(1e-3)
}

/// Training with a schedule and chosen β, and the scan, against the independent JAX
/// implementation in `exercises/L3/ising.py`, on the engine's own configurations.
#[test]
fn training_matches_the_python_reference() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    for case in ising_cases() {
        let case_path = dir.join(format!("case_{}.txt", case.name));
        let banked = std::fs::read_to_string(&case_path)
            .unwrap_or_else(|_| panic!("{} missing: run `cargo run -p mlqc-engine --example export_cases`", case_path.display()));
        assert!(mlqc_engine::fixture::same_case(&banked, &ising_case_to_text(&case)), "case file for {} is stale: re-export and rerun the Python reference", case.name);
        let ref_path = dir.join(format!("ref_{}.txt", case.name));
        let text = std::fs::read_to_string(&ref_path).unwrap_or_else(|_| panic!("{} missing: run exercises/L3/ising.py --all --write", ref_path.display()));
        let (reference, scan) = (parse_digits_reference(&text), parse_scan_reference(&text));
        assert_eq!((reference.loss.len(), scan.len()), (case.epochs + 1, N_TEMPS), "{}", case.name);
        let (data, mut t) = ising_case_build(&case);
        while t.sched().epoch < case.epochs || t.scanning().is_some() || t.scan.is_empty() {
            t.work(&data, 300);
        }
        for e in 0..=case.epochs {
            for (what, got, want) in [
                ("training loss", t.sched().loss[e].0, reference.loss[e].0),
                ("test loss", t.sched().loss[e].1, reference.loss[e].1),
                ("training accuracy", t.sched().accuracy[e].0, reference.accuracy[e].0),
                ("test accuracy", t.sched().accuracy[e].1, reference.accuracy[e].1),
            ] {
                assert!(close(got, want, 1e-8), "{} epoch {e}: {what} {got} vs reference {want}", case.name);
            }
        }
        let params = match &t.model {
            IsingModel::Dense(d) => d.net.flat_params(),
            IsingModel::Conv(c) => c.net.flat_params(),
        };
        assert_eq!(params.len(), reference.params.len(), "{}", case.name);
        for (i, (got, want)) in params.iter().zip(&reference.params).enumerate() {
            assert!(close(*got, *want, 1e-7), "{} parameter {i}: {got} vs reference {want}", case.name);
        }
        for (k, (point, want)) in t.scan.iter().zip(&scan).enumerate() {
            assert!(close(point.confidence, want.0, 1e-7), "{} confidence at T {}: {} vs reference {}", case.name, temperature(k), point.confidence, want.0);
            assert!(close(point.disordered, want.1, 1e-7), "{} P(disordered) at T {}: {} vs reference {}", case.name, temperature(k), point.disordered, want.1);
        }
    }
}

/// Backpropagation against central finite differences for the two networks of this page: two
/// classes, a 10 × 10 lattice of ±1.
#[test]
fn gradients_match_finite_differences_on_a_lattice() {
    use mlqc_engine::cnn::Cnn;
    let mut rng = Rng::new(31);
    let spins = |rng: &mut Rng| -> Vec<f64> { (0..100).map(|_| if rng.uniform() < 0.5 { 1.0 } else { -1.0 }).collect() };
    let (h, tol) = (1e-6, 1e-6);

    // Dense: 100 → 7 → 5 → 2, with a skip, tanh so that there is no kink.
    let mut net = Net::new(&[100, 7, 7, 2], Activation::Tanh, Activation::Linear, &[(0, 1)], Init::Xavier, &mut rng);
    let x: Vec<f64> = (0..3).flat_map(|_| spins(&mut rng)).collect();
    let y = [1.0, 0.0, 0.0, 1.0, 1.0, 0.0];
    let loss_of = |net: &Net| net.backward_loss(&net.forward(&x, 3), &y, Loss::CrossEntropy).0;
    let (loss, grads) = net.backward_loss(&net.forward(&x, 3), &y, Loss::CrossEntropy);
    let analytic: Vec<f64> = grads.w.iter().zip(&grads.b).flat_map(|(w, b)| w.iter().chain(b.iter()).copied()).collect();
    let params = net.flat_params();
    assert_eq!(analytic.len(), params.len());
    let scale = analytic.iter().fold(0.0f64, |m, g| m.max(g.abs()));
    let floor = 8.0 * f64::EPSILON * loss.max(1.0) / h;
    let mut worst = 0.0f64;
    for i in 0..params.len() {
        let mut p = params.clone();
        p[i] += h;
        net.set_flat_params(&p);
        let up = loss_of(&net);
        p[i] -= 2.0 * h;
        net.set_flat_params(&p);
        let down = loss_of(&net);
        worst = worst.max((((up - down) / (2.0 * h) - analytic[i]).abs() - floor).max(0.0) / scale);
    }
    assert!(scale > 0.0 && worst < tol, "dense: relative gradient error {worst:.2e}");

    // Convolution: 3 @ 3 × 3, average pooling, dense 5, two outputs; tanh and average pooling have no kinks.
    let cfg = CnnConfig { blocks: vec![Block { filters: 3, window: 3, stride: 1, same: false, pool: Pool::Avg }], dense: 5, activation: Activation::Tanh, init: Init::Xavier, side: 10, classes: 2, ..CnnConfig::default() };
    let net = Cnn::new(&cfg, &mut rng).unwrap();
    let images: Vec<Vec<f64>> = (0..3).map(|_| spins(&mut rng)).collect();
    let truths = [1usize, 0, 1];
    let loss_of = |net: &Cnn| images.iter().zip(&truths).map(|(x, t)| net.loss(&net.forward(x, None), *t)).sum::<f64>() / 3.0;
    let mut grads = net.layers.iter().map(|l| mlqc_engine::cnn::Params { w: vec![0.0; l.w.len()], b: vec![0.0; l.b.len()] }).collect::<Vec<_>>();
    for (x, t) in images.iter().zip(&truths) {
        net.backward(&net.forward(x, None), *t, 1.0 / 3.0, &mut grads);
    }
    let analytic: Vec<f64> = grads.iter().flat_map(|l| l.w.iter().chain(l.b.iter()).copied()).collect();
    let params = net.flat_params();
    assert_eq!(analytic.len(), params.len());
    let scale = analytic.iter().fold(0.0f64, |m, g| m.max(g.abs()));
    let floor = 8.0 * f64::EPSILON * loss_of(&net).max(1.0) / h;
    let mut probe = net.clone();
    let mut worst = 0.0f64;
    for i in 0..params.len() {
        let mut p = params.clone();
        p[i] += h;
        probe.set_flat_params(&p);
        let up = loss_of(&probe);
        p[i] -= 2.0 * h;
        probe.set_flat_params(&p);
        let down = loss_of(&probe);
        worst = worst.max((((up - down) / (2.0 * h) - analytic[i]).abs() - floor).max(0.0) / scale);
    }
    assert!(scale > 0.0 && worst < tol, "convolution: relative gradient error {worst:.2e}");
}
