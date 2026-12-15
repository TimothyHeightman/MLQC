//! Lecture 3's case study: the critical temperature of the two-dimensional Ising model, found
//! by a classifier that was never shown a configuration near it.
//!
//! Spins s = ±1 sit on an L × L square lattice with periodic edges. The energy of a configuration
//! is H = −Σ s_i s_j over neighbouring pairs (J = 1, no field), and at temperature T (Boltzmann's
//! constant 1) a configuration has probability ∝ exp(−H / T).
//!
//!   1. `Lattice::sweep` is the Metropolis algorithm of the book: go through the spins, and flip
//!      each with probability min(1, exp(−ΔE / T)).
//!   2. `Generator` builds the data set. Sixteen independent chains each start from random spins
//!      at the hottest temperature and are cooled step by step; at every temperature a chain
//!      first forgets the previous one, then gives a few configurations some sweeps apart.
//!      Cooling from above means the transition is never told to the sampler. Before a
//!      configuration is taken all its spins are turned over with probability ½: an exact symmetry
//!      of the model, which single flips cannot reach once a chain has ordered.
//!   3. `IsingTrainer` trains a network of two outputs (ordered, disordered) on the temperatures
//!      outside a band, and after every epoch reads the eight chains kept aside at every
//!      temperature: its mean confidence against temperature is the curve of the slide.
//!
//! Configurations of one chain resemble each other, most of all near the transition, so a chain
//! and not a configuration is what counts as one independent observation: every standard error
//! here is taken across chains, after averaging inside each.

use crate::cnn::{CnnConfig, CnnTrainer};
use crate::digits::{Digits, DigitsConfig, DigitsTrainer, Encoding, Output, Schedule};
use crate::rng::Rng;

/// The temperatures of the data set: 1.00, 1.05, …, 3.50.
pub const N_TEMPS: usize = 51;

pub fn temperature(index: usize) -> f64 {
    (100 + 5 * index) as f64 / 100.0
}

/// Onsager's critical temperature of the infinite lattice, 2 / ln(1 + √2) = 2.2692.
pub fn critical_temperature() -> f64 {
    2.0 / (1.0 + 2.0_f64.sqrt()).ln()
}

/// Onsager's magnetisation of the infinite lattice: (1 − sinh(2/T)⁻⁴)^(1/8) below the critical
/// temperature, zero above.
pub fn onsager_magnetisation(t: f64) -> f64 {
    if t >= critical_temperature() {
        return 0.0;
    }
    (1.0 - (2.0 / t).sinh().powi(-4)).max(0.0).powf(0.125)
}

/// Chains whose configurations outside the band are trained on, chains whose configurations
/// outside the band measure the accuracy, and chains read at every temperature for the scan.
pub const TRAIN_CHAINS: usize = 6;
pub const TEST_CHAINS: usize = 2;
pub const SCAN_CHAINS: usize = 8;
pub const CHAINS: usize = TRAIN_CHAINS + TEST_CHAINS + SCAN_CHAINS;

/// Sweeps a chain spends at a new temperature before a configuration is taken, and sweeps
/// between two configurations. Both grow with the lattice, as the time the model needs to
/// forget does. Whether they are enough is measured, not assumed: `engine/tests/ising.rs`.
pub fn equilibration_sweeps(l: usize) -> usize {
    (l * l / 4).max(20)
}

pub fn gap_sweeps(l: usize) -> usize {
    (l * l / 40).max(5)
}

/// An L × L lattice of spins with periodic edges.
#[derive(Clone, Debug, PartialEq)]
pub struct Lattice {
    pub l: usize,
    pub spins: Vec<i8>,
    /// For every site, the positions of its four neighbours: up, down, left, right.
    neighbours: Vec<[u32; 4]>,
}

impl Lattice {
    /// Every spin up or down at random.
    pub fn random(l: usize, rng: &mut Rng) -> Lattice {
        assert!(l >= 3, "below 3 a periodic lattice counts a neighbour twice");
        let n = l * l;
        let neighbours = (0..n)
            .map(|i| {
                let (r, c) = (i / l, i % l);
                [((r + l - 1) % l * l + c) as u32, ((r + 1) % l * l + c) as u32, (r * l + (c + l - 1) % l) as u32, (r * l + (c + 1) % l) as u32]
            })
            .collect();
        Lattice { l, spins: (0..n).map(|_| if rng.uniform() < 0.5 { 1 } else { -1 }).collect(), neighbours }
    }

    /// One Metropolis sweep at temperature `t`: every spin gets one attempt, in order.
    /// Flipping spin s changes the energy by ΔE = 2 s (sum of its four neighbours), which is one
    /// of −8, −4, 0, 4, 8. A flip that does not raise the energy is always made; one that raises
    /// it is made with probability exp(−ΔE / T).
    pub fn sweep(&mut self, t: f64, rng: &mut Rng) {
        let accept = [(-4.0 / t).exp(), (-8.0 / t).exp()];
        for i in 0..self.spins.len() {
            let nb = self.neighbours[i];
            let s = self.spins[i];
            let around = self.spins[nb[0] as usize] + self.spins[nb[1] as usize] + self.spins[nb[2] as usize] + self.spins[nb[3] as usize];
            let de = 2 * s * around;
            if de <= 0 || rng.uniform() < accept[(de / 4 - 1) as usize] {
                self.spins[i] = -s;
            }
        }
    }

    /// Mean spin, between −1 and 1.
    pub fn magnetisation(&self) -> f64 {
        self.spins.iter().map(|s| *s as f64).sum::<f64>() / self.spins.len() as f64
    }

    /// Energy per spin: every neighbouring pair counted once (each site with its right and its
    /// lower neighbour).
    pub fn energy(&self) -> f64 {
        let mut sum = 0i64;
        for (i, nb) in self.neighbours.iter().enumerate() {
            sum -= (self.spins[i] * (self.spins[nb[1] as usize] + self.spins[nb[3] as usize])) as i64;
        }
        sum as f64 / self.spins.len() as f64
    }
}

/// What a data set is made from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IsingSpec {
    pub l: usize,
    /// Configurations a chain gives at each temperature.
    pub per_chain: usize,
    pub seed: u64,
}

/// The configurations, with the temperature and the chain each came from.
#[derive(Clone, Debug, PartialEq)]
pub struct IsingData {
    pub spec: IsingSpec,
    /// One byte per spin (1 up, 0 down), two classes: 0 ordered, 1 disordered.
    pub configs: Digits,
    /// Index of the temperature of each configuration (`temperature(index)`), and its chain.
    pub temp_of: Vec<u8>,
    pub chain_of: Vec<u8>,
}

/// Builds a data set a few sweeps at a time, so that the page stays alive while it is made.
/// The result depends on the specification only, not on how the work was sliced.
pub struct Generator {
    spec: IsingSpec,
    equil: usize,
    gap: usize,
    chain: usize,
    /// Temperatures done by this chain; it is at `temperature(N_TEMPS − 1 − step)`.
    step: usize,
    /// Sweeps done at this temperature.
    sweeps: usize,
    lattice: Lattice,
    rng: Rng,
    pixels: Vec<u8>,
    temp_of: Vec<u8>,
    chain_of: Vec<u8>,
    done: u64,
}

fn chain_rng(seed: u64, chain: usize) -> Rng {
    Rng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (chain as u64 + 1).wrapping_mul(0xD1B5_4A32_D192_ED03))
}

impl Generator {
    pub fn new(spec: IsingSpec) -> Generator {
        Generator::with_sweeps(spec, equilibration_sweeps(spec.l), gap_sweeps(spec.l))
    }

    /// As `new`, with the sweeps chosen by the caller: for checking that the page's own choice
    /// is long enough.
    pub fn with_sweeps(spec: IsingSpec, equil: usize, gap: usize) -> Generator {
        assert!(spec.per_chain >= 1 && gap >= 1);
        let mut rng = chain_rng(spec.seed, 0);
        let lattice = Lattice::random(spec.l, &mut rng);
        Generator { spec, equil, gap, chain: 0, step: 0, sweeps: 0, lattice, rng, pixels: Vec::new(), temp_of: Vec::new(), chain_of: Vec::new(), done: 0 }
    }

    pub fn spec(&self) -> IsingSpec {
        self.spec
    }

    fn sweeps_per_temperature(&self) -> usize {
        self.equil + self.spec.per_chain * self.gap
    }

    /// Sweeps the whole data set takes.
    pub fn total_sweeps(&self) -> u64 {
        (CHAINS * N_TEMPS * self.sweeps_per_temperature()) as u64
    }

    /// Share of the work done, 0 to 1.
    pub fn progress(&self) -> f64 {
        self.done as f64 / self.total_sweeps() as f64
    }

    pub fn finished(&self) -> bool {
        self.chain >= CHAINS
    }

    /// Do up to `budget` sweeps. Returns the number done.
    pub fn work(&mut self, budget: usize) -> usize {
        let (equil, gap, per_temp) = (self.equil, self.gap, self.sweeps_per_temperature());
        let mut did = 0;
        while did < budget && !self.finished() {
            let index = N_TEMPS - 1 - self.step;
            self.lattice.sweep(temperature(index), &mut self.rng);
            self.sweeps += 1;
            self.done += 1;
            did += 1;
            if self.sweeps > equil && (self.sweeps - equil) % gap == 0 {
                // Without a field, turning every spin over leaves the energy as it is, so it is a
                // move that is always accepted. Single flips never make it at low temperature (a
                // cold chain keeps the sign it froze into), so it is made here, with probability ½.
                if self.rng.uniform() < 0.5 {
                    self.lattice.spins.iter_mut().for_each(|s| *s = -*s);
                }
                self.pixels.extend(self.lattice.spins.iter().map(|s| (*s > 0) as u8));
                self.temp_of.push(index as u8);
                self.chain_of.push(self.chain as u8);
            }
            if self.sweeps == per_temp {
                self.sweeps = 0;
                self.step += 1;
                if self.step == N_TEMPS {
                    self.step = 0;
                    self.chain += 1;
                    if !self.finished() {
                        self.rng = chain_rng(self.spec.seed, self.chain);
                        self.lattice = Lattice::random(self.spec.l, &mut self.rng);
                    }
                }
            }
        }
        did
    }

    /// The finished data set.
    pub fn finish(self) -> IsingData {
        assert!(self.finished(), "the data set is not complete");
        let n = self.temp_of.len();
        assert_eq!(n, CHAINS * N_TEMPS * self.spec.per_chain);
        let configs = Digits::of(self.pixels, vec![0; n], self.spec.l * self.spec.l, 2, Encoding::Spin).expect("one lattice per configuration");
        IsingData { spec: self.spec, configs, temp_of: self.temp_of, chain_of: self.chain_of }
    }
}

/// Mean and standard error of the values of one group per chain: `per_chain[c]` is the mean
/// inside chain c. With fewer than two chains there is no standard error (0).
fn across_chains(per_chain: &[f64]) -> (f64, f64) {
    let n = per_chain.len() as f64;
    if per_chain.is_empty() {
        return (0.0, 0.0);
    }
    let mean = per_chain.iter().sum::<f64>() / n;
    if per_chain.len() < 2 {
        return (mean, 0.0);
    }
    let var = per_chain.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

impl IsingData {
    pub fn len(&self) -> usize {
        self.temp_of.len()
    }

    pub fn is_empty(&self) -> bool {
        self.temp_of.is_empty()
    }

    /// Energy per spin of configuration `i`.
    pub fn energy(&self, i: usize) -> f64 {
        let (l, s) = (self.spec.l, self.configs.image(i));
        let spin = |r: usize, c: usize| if s[r % l * l + c % l] != 0 { 1i64 } else { -1 };
        let mut sum = 0i64;
        for r in 0..l {
            for c in 0..l {
                sum -= spin(r, c) * (spin(r + 1, c) + spin(r, c + 1));
            }
        }
        sum as f64 / (l * l) as f64
    }

    /// Mean of `value` over the configurations at each temperature, with its standard error
    /// across all sixteen chains.
    pub fn curve(&self, value: &dyn Fn(usize) -> f64) -> Vec<(f64, f64)> {
        let mut sums = vec![[0.0f64; CHAINS]; N_TEMPS];
        for i in 0..self.len() {
            sums[self.temp_of[i] as usize][self.chain_of[i] as usize] += value(i);
        }
        sums.iter().map(|row| across_chains(&row.iter().map(|s| s / self.spec.per_chain as f64).collect::<Vec<_>>())).collect()
    }

    /// Mean spin of configuration `i`.
    pub fn magnetisation(&self, i: usize) -> f64 {
        let image = self.configs.image(i);
        (2.0 * image.iter().map(|p| *p as f64).sum::<f64>() - image.len() as f64) / image.len() as f64
    }

    /// Mean |m| at every temperature with its standard error across all sixteen chains.
    pub fn magnetisation_curve(&self) -> Vec<(f64, f64)> {
        self.curve(&|i| self.magnetisation(i).abs())
    }

    /// Whether temperature `index` lies outside the band, and so has a class: ordered below
    /// `band.0`, disordered above `band.1`. The edges themselves are inside, as in the book.
    pub fn class_of(index: usize, band: (usize, usize)) -> Option<u8> {
        if index < band.0 {
            Some(0)
        } else if index > band.1 {
            Some(1)
        } else {
            None
        }
    }

    /// Label every configuration for a band (those inside it keep 0 and are never trained on),
    /// and list (training, test, scan) configurations. Training ones are in the order they are
    /// visited, drawn from `seed`.
    pub fn split(&mut self, band: (usize, usize), seed: u64) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
        let (mut train, mut test, mut scan) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..self.len() {
            let class = IsingData::class_of(self.temp_of[i] as usize, band);
            self.configs.set_label(i, class.unwrap_or(0));
            let chain = self.chain_of[i] as usize;
            if chain >= TRAIN_CHAINS + TEST_CHAINS {
                scan.push(i as u32);
            } else if class.is_some() {
                if chain < TRAIN_CHAINS {
                    train.push(i as u32);
                } else {
                    test.push(i as u32);
                }
            }
        }
        Rng::new(seed ^ 0x5DEE_CE66_D1CE_4E5B).shuffle(&mut train);
        (train, test, scan)
    }
}

/// The reading of the scan chains at one temperature.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ScanPoint {
    /// Mean probability of the class the network chose, and its standard error across chains.
    pub confidence: f64,
    pub confidence_se: f64,
    /// Mean probability of "disordered", and its standard error across chains.
    pub disordered: f64,
    pub disordered_se: f64,
}

pub enum IsingModel {
    Dense(DigitsTrainer),
    Conv(CnnTrainer),
}

/// A network on the Ising data, with its run and its scan over the temperatures.
pub struct IsingTrainer {
    pub model: IsingModel,
    pub band: (usize, usize),
    scan_idx: Vec<u32>,
    /// Where a scan in progress has got to, and what it has read so far: (confidence, P(disordered)).
    scan_at: Option<usize>,
    scan_raw: Vec<(f64, f64)>,
    /// One point per temperature, from the last finished scan; empty before the first.
    pub scan: Vec<ScanPoint>,
}

impl IsingTrainer {
    /// A dense network: L² inputs → hidden layers → 2 outputs.
    pub fn dense(mut cfg: DigitsConfig, data: &mut IsingData, band: (usize, usize)) -> IsingTrainer {
        cfg.pixels = data.spec.l * data.spec.l;
        cfg.classes = 2;
        cfg.output = Output::TenNodes; // one node per class
        let (train, test, scan) = data.split(band, cfg.seed);
        let trainer = DigitsTrainer::with_schedule(cfg, Schedule::from_indices(train, test));
        IsingTrainer::around(IsingModel::Dense(trainer), band, scan, data)
    }

    /// A convolutional network on the L × L lattice; `None` if its blocks do not fit the lattice.
    pub fn conv(mut cfg: CnnConfig, data: &mut IsingData, band: (usize, usize)) -> Option<IsingTrainer> {
        cfg.side = data.spec.l;
        cfg.classes = 2;
        cfg.stages()?;
        let (train, test, scan) = data.split(band, cfg.seed);
        let trainer = CnnTrainer::with_schedule(cfg, Schedule::from_indices(train, test))?;
        Some(IsingTrainer::around(IsingModel::Conv(trainer), band, scan, data))
    }

    fn around(model: IsingModel, band: (usize, usize), scan_idx: Vec<u32>, data: &IsingData) -> IsingTrainer {
        let t = IsingTrainer { model, band, scan_idx, scan_at: None, scan_raw: Vec::new(), scan: Vec::new() };
        // The network must be the one declared for this lattice: L² inputs, two outputs.
        let (inputs, outputs) = t.shape();
        assert_eq!((inputs, outputs), (data.spec.l * data.spec.l, 2), "the network does not fit the lattice");
        t
    }

    /// (inputs, outputs) of the network as built.
    pub fn shape(&self) -> (usize, usize) {
        match &self.model {
            IsingModel::Dense(t) => (t.net.layers[0].n_in, t.net.layers[t.net.layers.len() - 1].n_out),
            IsingModel::Conv(t) => (t.net.side * t.net.side, t.net.classes),
        }
    }

    pub fn sched(&self) -> &Schedule {
        match &self.model {
            IsingModel::Dense(t) => &t.sched,
            IsingModel::Conv(t) => &t.sched,
        }
    }

    pub fn n_params(&self) -> usize {
        match &self.model {
            IsingModel::Dense(t) => t.net.n_params(),
            IsingModel::Conv(t) => t.net.n_params(),
        }
    }

    /// The learning rate of the pass in hand.
    pub fn lr_now(&self) -> f64 {
        match &self.model {
            IsingModel::Dense(t) => t.cfg.lr_at(t.sched.epoch),
            IsingModel::Conv(t) => t.lr_at(t.sched.epoch),
        }
    }

    /// [P(ordered), P(disordered)] for one configuration given as ±1.
    pub fn answer(&self, input: &[f64]) -> Vec<f64> {
        match &self.model {
            IsingModel::Dense(t) => t.answer(input),
            IsingModel::Conv(t) => t.answer(input),
        }
    }

    pub fn reset_net(&mut self) {
        match &mut self.model {
            IsingModel::Dense(t) => t.reset_net(),
            IsingModel::Conv(t) => t.reset_net(),
        }
        self.scan_at = None;
        self.scan.clear();
    }

    pub fn reset_optimiser(&mut self) {
        match &mut self.model {
            IsingModel::Dense(t) => t.reset_optimiser(),
            IsingModel::Conv(t) => t.reset_optimiser(),
        }
    }

    /// Whether a scan is being read, and how far through it is.
    pub fn scanning(&self) -> Option<f64> {
        self.scan_at.map(|at| at as f64 / self.scan_idx.len().max(1) as f64)
    }

    /// Train or measure until at least `budget` configurations have been processed or an epoch
    /// (with the scan that follows it) ends. Returns (configurations processed, whether an epoch
    /// with its scan has just been completed).
    pub fn work(&mut self, data: &IsingData, budget: usize) -> (usize, bool) {
        let mut done = 0;
        loop {
            if let Some(at) = self.scan_at {
                let end = (at + budget.saturating_sub(done).max(1)).min(self.scan_idx.len());
                for k in at..end {
                    let q = self.answer(&data.configs.input(self.scan_idx[k] as usize));
                    self.scan_raw.push((q[0].max(q[1]), q[1]));
                }
                done += end - at;
                if end < self.scan_idx.len() {
                    self.scan_at = Some(end);
                    return (done, false);
                }
                self.scan_at = None;
                self.scan = self.reduce(data);
                return (done, true);
            }
            let (did, finished) = match &mut self.model {
                IsingModel::Dense(t) => t.work(&data.configs, &data.configs, budget.saturating_sub(done).max(1)),
                IsingModel::Conv(t) => t.work(&data.configs, &data.configs, budget.saturating_sub(done).max(1)),
            };
            done += did;
            if finished {
                self.scan_at = Some(0);
                self.scan_raw.clear();
                if done >= budget {
                    return (done, false);
                }
                continue;
            }
            return (done, false);
        }
    }

    /// Per temperature: the mean inside each scan chain, then mean and standard error across chains.
    fn reduce(&self, data: &IsingData) -> Vec<ScanPoint> {
        let first = TRAIN_CHAINS + TEST_CHAINS;
        let mut sums = vec![[(0.0f64, 0.0f64, 0usize); SCAN_CHAINS]; N_TEMPS];
        for (k, i) in self.scan_idx.iter().enumerate() {
            let cell = &mut sums[data.temp_of[*i as usize] as usize][data.chain_of[*i as usize] as usize - first];
            cell.0 += self.scan_raw[k].0;
            cell.1 += self.scan_raw[k].1;
            cell.2 += 1;
        }
        sums.iter()
            .map(|row| {
                let chains: Vec<&(f64, f64, usize)> = row.iter().filter(|c| c.2 > 0).collect();
                let (confidence, confidence_se) = across_chains(&chains.iter().map(|c| c.0 / c.2 as f64).collect::<Vec<_>>());
                let (disordered, disordered_se) = across_chains(&chains.iter().map(|c| c.1 / c.2 as f64).collect::<Vec<_>>());
                ScanPoint { confidence, confidence_se, disordered, disordered_se }
            })
            .collect()
    }

    /// Two estimates of the critical temperature from the last scan: the temperature of lowest
    /// mean confidence (the one of the slide), and the temperature at which the mean probability
    /// of "disordered" first crosses one half going up, interpolated between two grid points
    /// (`None` if it never does). The grid step is 0.05; neither estimate is finer.
    pub fn estimates(&self) -> Option<(f64, Option<f64>)> {
        estimates(&self.scan)
    }

    /// Whether the lowest confidence lies at a temperature the network was not trained on.
    /// If it does not, the network is still unsure about its own training temperatures and the
    /// position of the minimum says nothing about the transition: it is not an estimate yet.
    pub fn dip_is_inside_band(&self) -> bool {
        self.estimates().is_some_and(|(dip, _)| dip >= temperature(self.band.0) && dip <= temperature(self.band.1))
    }
}

/// See `IsingTrainer::estimates`.
pub fn estimates(scan: &[ScanPoint]) -> Option<(f64, Option<f64>)> {
    if scan.len() != N_TEMPS || scan.iter().any(|p| !p.confidence.is_finite()) {
        return None;
    }
    let mut dip = 0;
    for k in 1..N_TEMPS {
        if scan[k].confidence < scan[dip].confidence {
            dip = k;
        }
    }
    let crossing = (1..N_TEMPS).find(|k| scan[k - 1].disordered < 0.5 && scan[*k].disordered >= 0.5).map(|k| {
        let (a, b) = (scan[k - 1].disordered, scan[k].disordered);
        temperature(k - 1) + (0.5 - a) / (b - a) * (temperature(k) - temperature(k - 1))
    });
    Some((temperature(dip), crossing))
}
