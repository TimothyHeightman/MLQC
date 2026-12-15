//! What the Ising page has that the pages on digits do not: its settings (lattice, training band,
//! which of the two networks, the learning-rate schedule, Adam's β₁ and β₂), the chart of
//! confidence against temperature, and the chart of the magnetisation.
//!
//! The rest of the page (layer view, loss and accuracy, kept runs, grid) is the code of the Digits
//! and Convolution pages, which take the side of the picture and the number of classes as values.

use super::draw::thousands;
use super::setup::{conv_architecture, conv_from_hash, conv_to_hash, sanitise_conv, Change, Setup, CONV_BATCHES};
use super::{ui, Ui};
use crate::draw::{canvas, Rect, Theme, MONO, TEXT};
use crate::state::{LEARNING_RATES, PENALTY_RATES};
use crate::ui::{field, fmt, group, panel, seg_button, select, stepper, tile};
use mlqc_engine::cnn::{Block, CnnConfig, Pool};
use mlqc_engine::ising::{critical_temperature, onsager_magnetisation, temperature, IsingData, IsingSpec, IsingTrainer, ScanPoint, N_TEMPS};
use mlqc_engine::{Activation, DigitsConfig, Init, LrSchedule, Optimiser, Output, Penalty};

pub const LATTICES: [usize; 4] = [10, 20, 30, 40];
pub const PER_CHAIN: [usize; 3] = [2, 5, 10];
/// The lower edge of the band can sit at 1.20 to 2.10, the upper at 2.50 to 3.30 (as positions
/// on the temperature grid). The transition is always between them.
pub const BAND_LOW: (usize, usize) = (4, 22);
pub const BAND_HIGH: (usize, usize) = (30, 46);
pub const SCHEDULE_LENGTHS: [usize; 5] = [5, 10, 20, 50, 100];
pub const BETA1: [f64; 4] = [0.0, 0.5, 0.9, 0.99];
pub const BETA2: [f64; 4] = [0.9, 0.99, 0.999, 0.9999];

#[derive(Clone, Debug, PartialEq)]
pub struct IsingSetup {
    pub l: usize,
    /// Configurations each chain gives per temperature.
    pub per_chain: usize,
    /// The band of temperatures left out of training, as positions on the temperature grid.
    pub band: (usize, usize),
    /// Which network is in use; the other keeps its dials for when the toggle comes back.
    pub conv: bool,
    pub dense: DigitsConfig,
    pub cnn: CnnConfig,
}

impl Default for IsingSetup {
    fn default() -> Self {
        let mut s = IsingSetup {
            l: 20,
            per_chain: 5,
            band: (10, 40),
            conv: true,
            dense: DigitsConfig { hidden: vec![32], activation: Activation::Relu, init: Init::He, optimiser: Optimiser::Adam, lr: 0.003, batch: 32, ..DigitsConfig::default() },
            cnn: CnnConfig { blocks: vec![Block { filters: 4, window: 3, stride: 1, same: false, pool: Pool::Max }], dense: 16, lr: 0.003, batch: 32, ..CnnConfig::default() },
        };
        s.sanitise();
        s
    }
}

fn nearest(v: usize, options: &[usize]) -> usize {
    *options.iter().min_by_key(|o| o.abs_diff(v)).unwrap()
}

fn nearest_f(v: f64, options: &[f64]) -> f64 {
    if !v.is_finite() {
        return options[options.len() / 2];
    }
    options.iter().copied().min_by(|a, b| (a - v).abs().total_cmp(&(b - v).abs())).unwrap()
}

fn tidy_schedule(s: LrSchedule) -> LrSchedule {
    match s {
        LrSchedule::Constant => s,
        LrSchedule::Step(n) => LrSchedule::Step(nearest(n, &SCHEDULE_LENGTHS)),
        LrSchedule::Cosine(n) => LrSchedule::Cosine(nearest(n, &SCHEDULE_LENGTHS)),
    }
}

impl IsingSetup {
    pub fn spec(&self) -> IsingSpec {
        IsingSpec { l: self.l, per_chain: self.per_chain, seed: self.seed() }
    }

    pub fn seed(&self) -> u64 {
        if self.conv {
            self.cnn.seed
        } else {
            self.dense.seed
        }
    }

    /// What the two networks have in common is set on one and copied to the other, so that the
    /// toggle changes the network and nothing else.
    fn share(&mut self) {
        let IsingSetup { dense: d, cnn: c, .. } = self;
        if self.conv {
            (d.seed, d.init_seed, d.init, d.lr, d.batch, d.optimiser, d.penalty, d.rate) = (c.seed, c.init_seed, c.init, c.lr, c.batch, c.optimiser, c.penalty, c.rate);
            (d.beta1, d.beta2, d.schedule) = (c.beta1, c.beta2, c.schedule);
            if c.activation != Activation::Linear {
                d.activation = c.activation;
            }
        } else {
            (c.seed, c.init_seed, c.init, c.lr, c.batch, c.optimiser, c.penalty, c.rate) = (d.seed, d.init_seed, d.init, d.lr, d.batch, d.optimiser, d.penalty, d.rate);
            (c.beta1, c.beta2, c.schedule) = (d.beta1, d.beta2, d.schedule);
            if d.activation != Activation::Linear {
                c.activation = d.activation;
            }
        }
    }

    /// Keep everything inside what the page offers, and both networks fitted to the lattice.
    pub fn sanitise(&mut self) {
        self.l = nearest(self.l, &LATTICES);
        self.per_chain = nearest(self.per_chain, &PER_CHAIN);
        self.band = (self.band.0.clamp(BAND_LOW.0, BAND_LOW.1), self.band.1.clamp(BAND_HIGH.0, BAND_HIGH.1));
        self.share();
        let mut as_page = Ui { lecture: 3, ..Ui::default() };
        self.dense.batch = nearest(self.dense.batch, &CONV_BATCHES);
        super::sanitise(&mut self.dense, &mut as_page);
        (self.dense.pixels, self.dense.classes, self.dense.output) = (self.l * self.l, 2, Output::TenNodes);
        (self.cnn.side, self.cnn.classes) = (self.l, 2);
        sanitise_conv(&mut self.cnn);
        for cfg_schedule in [&mut self.dense.schedule, &mut self.cnn.schedule] {
            *cfg_schedule = tidy_schedule(*cfg_schedule);
        }
        (self.dense.beta1, self.dense.beta2) = (nearest_f(self.dense.beta1, &BETA1), nearest_f(self.dense.beta2, &BETA2));
        self.share();
        if !self.conv {
            (self.cnn.beta1, self.cnn.beta2) = (self.dense.beta1, self.dense.beta2);
        } else {
            (self.cnn.beta1, self.cnn.beta2) = (nearest_f(self.cnn.beta1, &BETA1), nearest_f(self.cnn.beta2, &BETA2));
            self.share();
        }
    }

    pub fn build(&self, data: &mut IsingData) -> Option<IsingTrainer> {
        if data.spec != self.spec() {
            return None;
        }
        if self.conv {
            IsingTrainer::conv(self.cnn.clone(), data, self.band)
        } else {
            Some(IsingTrainer::dense(self.dense.clone(), data, self.band))
        }
    }

    fn schedule(&self) -> LrSchedule {
        if self.conv {
            self.cnn.schedule
        } else {
            self.dense.schedule
        }
    }

    fn betas(&self) -> (f64, f64) {
        if self.conv {
            (self.cnn.beta1, self.cnn.beta2)
        } else {
            (self.dense.beta1, self.dense.beta2)
        }
    }

    fn optimiser(&self) -> Optimiser {
        if self.conv {
            self.cnn.optimiser
        } else {
            self.dense.optimiser
        }
    }

    pub fn to_hash(&self) -> String {
        // The active network's own dials, in the words of its own page, then what this page adds.
        let inner = if self.conv { conv_to_hash(&self.cnn) } else { super::to_hash(&self.dense, &Ui { lecture: 3, ..Ui::default() }) };
        let keep = |pair: &&str| !["lecture", "n", "out"].iter().any(|k| pair.starts_with(&format!("{k}=")));
        let inner: Vec<&str> = inner.trim_start_matches('#').split('&').filter(keep).collect();
        let (b1, b2) = self.betas();
        let mut parts = vec![format!("l={}", self.l), format!("per={}", self.per_chain), format!("tmin={}", temperature(self.band.0)), format!("tmax={}", temperature(self.band.1))];
        parts.push(format!("arch={}", if self.conv { "conv" } else { "dense" }));
        parts.extend(inner.iter().map(|s| s.to_string()));
        parts.push(format!("sched={}", self.schedule().key()));
        if (b1, b2) != (0.9, 0.999) {
            parts.push(format!("b1={b1}"));
            parts.push(format!("b2={b2}"));
        }
        format!("#{}", parts.join("&"))
    }

    pub fn from_hash(hash: &str) -> IsingSetup {
        let mut s = IsingSetup::default();
        let body = hash.trim_start_matches('#');
        let value = |key: &str| body.split('&').filter_map(|pair| pair.split_once('=')).find(|(k, _)| *k == key).map(|(_, v)| v);
        let grid = |t: f64| if t.is_finite() { ((t - 1.0) / 0.05).round().clamp(0.0, (N_TEMPS - 1) as f64) as usize } else { usize::MAX };
        if let Some(v) = value("l").and_then(|v| v.parse().ok()) {
            s.l = v;
        }
        if let Some(v) = value("per").and_then(|v| v.parse().ok()) {
            s.per_chain = v;
        }
        if let Some(v) = value("tmin").and_then(|v| v.parse::<f64>().ok()).map(grid).filter(|i| *i != usize::MAX) {
            s.band.0 = v;
        }
        if let Some(v) = value("tmax").and_then(|v| v.parse::<f64>().ok()).map(grid).filter(|i| *i != usize::MAX) {
            s.band.1 = v;
        }
        if let Some(v) = value("arch") {
            s.conv = v != "dense";
        }
        s.l = nearest(s.l, &LATTICES);
        // The network's own dials are read by its own page's reader, on a lattice of this size.
        if s.conv {
            let known = ["blocks", "dense", "act", "drop", "lr", "batch", "opt", "penalty", "rate", "init", "skip", "seed", "wseed"];
            if body.split('&').filter_map(|p| p.split_once('=')).any(|(k, _)| known.contains(&k)) {
                // An address that sets any of them describes the whole network; one that sets none keeps this page's default.
                let mut cfg = conv_from_hash_on(hash, s.l, &s.cnn);
                (cfg.side, cfg.classes) = (s.l, 2);
                s.cnn = cfg;
            }
        } else {
            let (cfg, _) = super::from_hash(&format!("#lecture=3&{}", merged_dense(body, &s.dense)));
            s.dense = DigitsConfig { n_images: s.dense.n_images, output: Output::TenNodes, ..cfg };
        }
        let schedule = value("sched").and_then(LrSchedule::from_key).unwrap_or(LrSchedule::Constant);
        let b1 = value("b1").and_then(|v| v.parse().ok()).unwrap_or(0.9);
        let b2 = value("b2").and_then(|v| v.parse().ok()).unwrap_or(0.999);
        if s.conv {
            (s.cnn.schedule, s.cnn.beta1, s.cnn.beta2) = (schedule, b1, b2);
        } else {
            (s.dense.schedule, s.dense.beta1, s.dense.beta2) = (schedule, b1, b2);
        }
        s.sanitise();
        s
    }

    pub fn label(&self) -> String {
        let mut parts = vec![format!("{0} × {0}", self.l), format!("band {:.2} to {:.2}", temperature(self.band.0), temperature(self.band.1)), format!("{} per T", self.per_chain * 8)];
        if self.conv {
            let c = &self.cnn;
            parts.extend(c.blocks.iter().map(|b| format!("{} @ {}×{}{}", b.filters, b.window, b.window, if b.pool == Pool::None { "" } else { " pool" })));
            if c.dense > 0 {
                parts.push(format!("dense {}", c.dense));
            }
            if c.dropout > 0.0 {
                parts.push(format!("dropout {:.0}%", c.dropout * 100.0));
            }
            parts.push(format!("{} η {}", c.optimiser.name(), c.lr));
        } else {
            let d = &self.dense;
            parts.push(if d.hidden.is_empty() { "no hidden layer".to_string() } else { format!("dense {}", d.hidden.iter().map(|n| n.to_string()).collect::<Vec<_>>().join("-")) });
            parts.push(format!("{} η {}", d.optimiser.name(), d.lr));
        }
        match self.schedule() {
            LrSchedule::Constant => {}
            LrSchedule::Step(n) => parts.push(format!("halved every {n}")),
            LrSchedule::Cosine(n) => parts.push(format!("cosine over {n}")),
        }
        let (b1, b2) = self.betas();
        if (b1, b2) != (0.9, 0.999) && self.optimiser() != Optimiser::Sgd {
            parts.push(format!("β {b1}, {b2}"));
        }
        let (penalty, rate, seed, wseed) = if self.conv { (self.cnn.penalty, self.cnn.rate, self.cnn.seed, self.cnn.init_seed) } else { (self.dense.penalty, self.dense.rate, self.dense.seed, self.dense.init_seed) };
        match penalty {
            Penalty::None => {}
            Penalty::L1 => parts.push(format!("L1 λ {rate}")),
            Penalty::L2 => parts.push(format!("L2 λ {rate}")),
        }
        if seed != 1 {
            parts.push(format!("sample {seed}"));
        }
        if wseed != 1 {
            parts.push(format!("weights {wseed}"));
        }
        parts.join(" · ")
    }

    pub fn controls(&self, ui: &Ui, ready: bool) -> String {
        let off = if ready { "" } else { " disabled" };
        let mut training = group(
            "Run",
            &format!(
                r#"<div class="seg"><button class="go" data-act="run" aria-pressed="{}"{off}>{}</button><button data-act="step" title="Train for one pass through the training configurations, read every temperature, then pause"{off}>Epoch</button><button data-act="reset"{off}>Reset</button></div>"#,
                ui.running,
                if ui.running { "Pause" } else { "Run" }
            ),
        );
        training += &group("Speed", &format!(r#"<div class="seg">{}{}</div>"#, seg_button("speed", "1", "×1", ui.speed == 1), seg_button("speed", "10", "×10", ui.speed == 10)));
        training += &ui.stop_controls();

        let lattices: String = LATTICES.iter().map(|l| seg_button("lattice", &l.to_string(), &format!("{l}"), *l == self.l)).collect();
        let mut data = group("Lattice L × L", &format!(r#"<div class="seg" title="The larger the lattice, the sharper the transition, and the longer the sampling">{lattices}</div>"#));
        let per: String = PER_CHAIN.iter().map(|p| seg_button("perchain", &p.to_string(), &(p * 8).to_string(), *p == self.per_chain)).collect();
        data += &group("Configurations per T", &format!(r#"<div class="seg" title="At each of the 51 temperatures, from 8 independent chains: 6 to train on, 2 to test. As many again, from 8 more chains, are read for the confidence curve">{per}</div>"#));
        let temps = |range: (usize, usize)| -> Vec<(String, String)> { (range.0..=range.1).map(|i| (i.to_string(), format!("{:.2}", temperature(i)))).collect() };
        data += &field("Train below T", &select("tmin", &temps(BAND_LOW), &self.band.0.to_string()));
        data += &field("Train above T", &select("tmax", &temps(BAND_HIGH), &self.band.1.to_string()));
        let batches: Vec<(String, String)> = CONV_BATCHES.iter().map(|b| (b.to_string(), b.to_string())).collect();
        let batch = if self.conv { self.cnn.batch } else { self.dense.batch };
        data += &field("Batch size", &select("batch", &batches, &batch.to_string()));
        data += &group("Sample", r#"<div class="seg"><button data-act="resample" title="Run the chains again from another seed; the starting weights stay">New sample</button></div>"#);

        let (optimiser, lr, penalty, rate) = if self.conv { (self.cnn.optimiser, self.cnn.lr, self.cnn.penalty, self.cnn.rate) } else { (self.dense.optimiser, self.dense.lr, self.dense.penalty, self.dense.rate) };
        let optimisers: String = Optimiser::ALL.iter().map(|o| seg_button("optimiser", o.key(), o.name(), *o == optimiser)).collect();
        let mut opt = group("Method", &format!(r#"<div class="seg">{optimisers}</div>"#));
        let rates: Vec<(String, String)> = LEARNING_RATES.iter().map(|r| (r.to_string(), r.to_string())).collect();
        opt += &field("Learning rate η", &select("lr", &rates, &lr.to_string()));
        let schedule = self.schedule();
        let kinds = [("constant", "Constant", schedule == LrSchedule::Constant), ("step", "Halve", matches!(schedule, LrSchedule::Step(_))), ("cosine", "Cosine", matches!(schedule, LrSchedule::Cosine(_)))];
        let kinds: String = kinds.iter().map(|(key, text, on)| seg_button("schedule", key, text, *on)).collect();
        opt += &group("Schedule of η", &format!(r#"<div class="seg" title="Constant; halved every k epochs; or half a cosine from η down to zero over n epochs">{kinds}</div>"#));
        if let LrSchedule::Step(n) | LrSchedule::Cosine(n) = schedule {
            let lengths: Vec<(String, String)> = SCHEDULE_LENGTHS.iter().map(|k| (k.to_string(), k.to_string())).collect();
            opt += &field(if matches!(schedule, LrSchedule::Step(_)) { "Every k epochs" } else { "Over n epochs" }, &select("schedlen", &lengths, &n.to_string()));
        }
        if optimiser != Optimiser::Sgd {
            let (b1, b2) = self.betas();
            let list = |v: &[f64]| -> Vec<(String, String)> { v.iter().map(|b| (b.to_string(), b.to_string())).collect() };
            opt += &field("β₁, memory of the gradient", &select("beta1", &list(&BETA1), &b1.to_string()));
            opt += &field("β₂, memory of its square", &select("beta2", &list(&BETA2), &b2.to_string()));
        }
        let penalties: String = [(Penalty::None, "None"), (Penalty::L1, "L1"), (Penalty::L2, "L2")].iter().map(|(p, text)| seg_button("penalty", p.key(), text, *p == penalty)).collect();
        opt += &group("Penalty", &format!(r#"<div class="seg">{penalties}</div>"#));
        let rates: Vec<(String, String)> = PENALTY_RATES.iter().map(|r| (r.to_string(), r.to_string())).collect();
        opt += &field("Penalty rate λ", &select("rate", &rates, &rate.to_string()));

        let mut arch = group(
            "Network",
            &format!(r#"<div class="seg">{}{}</div>"#, seg_button("arch", "dense", "Dense", !self.conv), seg_button("arch", "conv", "Convolution", self.conv)),
        );
        if self.conv {
            arch += &conv_architecture(&self.cnn).replace("per image", "per configuration");
        } else {
            let d = &self.dense;
            arch += &group("Hidden layers", &stepper("layers", "", d.hidden.len(), 0, ui::MAX_HIDDEN, "layers"));
            let widths: Vec<(String, String)> = ui::WIDTHS.iter().map(|w| (w.to_string(), w.to_string())).collect();
            for (l, n) in d.hidden.iter().enumerate() {
                arch += &field(&format!("Neurons, layer {}", l + 1), &select(&format!("width{l}"), &widths, &n.to_string()));
            }
            let acts: Vec<(String, String)> = Activation::ALL.iter().filter(|a| **a != Activation::Linear).map(|a| (a.key().to_string(), a.name().to_string())).collect();
            arch += &field("Activation", &select("act", &acts, d.activation.key()));
            let inits: Vec<(String, String)> = Init::ALL.iter().map(|i| (i.key().to_string(), i.name().to_string())).collect();
            arch += &field("Initial weights", &select("init", &inits, d.init.key()));
            arch += &group("Start", r#"<div class="seg"><button data-act="reinit" title="Draw fresh starting weights; the configurations stay">New weights</button></div>"#);
            arch += &group("Skip connections", &crate::ui::skip_chips(&d.hidden, &d.skips));
            let weights: usize = d.sizes().windows(2).map(|w| w[0] * w[1] + w[1]).sum();
            arch += &format!(r#"<div class="cost">{} parameters</div>"#, thousands(weights));
        }
        let arch = panel("Architecture", &arch).replacen(r#"class="group""#, r#"class="group wide""#, 1);
        panel("Training", &training) + &panel("Data", &data) + &panel("Optimiser", &opt) + &arch
    }

    /// Set the dials of the network on show to its champion: the best of the candidates of
    /// `cargo run --release -p mlqc-engine --example search_champions -- ising` (12 dense
    /// networks, 24 convolutional ones) by test loss after 20 epochs with Adam in batches of 32,
    /// mean over three sets of starting weights, on the page's opening data (a 20 × 20 lattice,
    /// 5 configurations a chain, trained outside 1.5 to 3.0). The lattice, the sample and the
    /// band stay as they are, and so does which of the two networks is on show.
    pub fn champion(&mut self) {
        if self.conv {
            let d = CnnConfig::default();
            let c = &mut self.cnn;
            c.blocks = vec![Block { filters: 8, window: 3, stride: 1, same: false, pool: Pool::Max }];
            (c.dense, c.lr, c.batch, c.dropout) = (32, 0.01, 32, 0.0);
            (c.activation, c.init, c.optimiser, c.penalty, c.rate) = (Activation::Relu, Init::He, Optimiser::Adam, Penalty::None, 0.0);
            (c.beta1, c.beta2, c.schedule) = (d.beta1, d.beta2, LrSchedule::Constant);
            c.skips.clear();
        } else {
            let d = DigitsConfig::default();
            let c = &mut self.dense;
            (c.hidden, c.lr, c.batch) = (vec![32, 32], 0.003, 32);
            (c.activation, c.init, c.optimiser, c.penalty, c.rate) = (Activation::Relu, Init::He, Optimiser::Adam, Penalty::None, 0.0);
            (c.beta1, c.beta2, c.schedule) = (d.beta1, d.beta2, LrSchedule::Constant);
            c.skips.clear();
        }
        self.share();
    }

    /// What the pointer shows on the word "champion".
    pub fn champion_title(&self) -> String {
        let (what, of) = if self.conv {
            ("8 windows of 3 × 3 with pooling, a dense layer of 32, ReLU, Adam at 0.01", "24 convolutional networks")
        } else {
            ("hidden layers 32, 32, ReLU, Adam at 0.003", "12 dense networks")
        };
        format!("The champion of this kind of network: {what}, batches of 32. The best of {of} by test loss after 20 epochs, mean over three sets of starting weights, on a 20 × 20 lattice. Click to set the dials to it; the lattice, the sample and the temperatures left out stay as they are.")
    }

    /// A button was pressed. What this page adds is handled here; a dial of the network itself
    /// goes to the code of that network's own page.
    pub fn click(&mut self, act: &str, arg: &str) -> Change {
        match act {
            "lattice" => self.l = arg.parse().unwrap_or(self.l),
            "perchain" => self.per_chain = arg.parse().unwrap_or(self.per_chain),
            "arch" => self.conv = arg != "dense",
            "schedule" => {
                let n = match self.schedule() {
                    LrSchedule::Step(n) | LrSchedule::Cosine(n) => n,
                    LrSchedule::Constant => 20,
                };
                let s = match arg {
                    "step" => LrSchedule::Step(n),
                    "cosine" => LrSchedule::Cosine(n),
                    _ => LrSchedule::Constant,
                };
                (self.dense.schedule, self.cnn.schedule) = (s, s);
                return Change::Retune;
            }
            _ => {
                let mut inner = if self.conv { Setup::Conv(self.cnn.clone()) } else { Setup::Dense(self.dense.clone()) };
                let change = inner.click(act, arg);
                match inner {
                    Setup::Conv(c) => self.cnn = c,
                    Setup::Dense(d) => self.dense = d,
                    Setup::Ising(_) => {}
                }
                self.share();
                return change;
            }
        }
        Change::Rebuild
    }

    pub fn input(&mut self, act: &str, value: &str) -> Change {
        let number: f64 = value.parse().unwrap_or(f64::NAN);
        match act {
            "tmin" | "tmax" => {
                let Ok(i) = value.parse::<usize>() else { return Change::Unknown };
                if act == "tmin" {
                    self.band.0 = i;
                } else {
                    self.band.1 = i;
                }
                Change::Rebuild
            }
            "schedlen" => {
                let n = number.max(1.0) as usize;
                let s = match self.schedule() {
                    LrSchedule::Step(_) => LrSchedule::Step(n),
                    LrSchedule::Cosine(_) => LrSchedule::Cosine(n),
                    LrSchedule::Constant => LrSchedule::Constant,
                };
                (self.dense.schedule, self.cnn.schedule) = (s, s);
                Change::Retune
            }
            "beta1" => {
                (self.dense.beta1, self.cnn.beta1) = (number, number);
                Change::Retune
            }
            "beta2" => {
                (self.dense.beta2, self.cnn.beta2) = (number, number);
                Change::Retune
            }
            _ => {
                let mut inner = if self.conv { Setup::Conv(self.cnn.clone()) } else { Setup::Dense(self.dense.clone()) };
                let change = inner.input(act, value);
                match inner {
                    Setup::Conv(c) => self.cnn = c,
                    Setup::Dense(d) => self.dense = d,
                    Setup::Ising(_) => {}
                }
                self.share();
                change
            }
        }
    }
}

/// The convolution page's reader, for a lattice of side `l`: unset dials keep `base`'s values.
fn conv_from_hash_on(hash: &str, l: usize, base: &CnnConfig) -> CnnConfig {
    let body = hash.trim_start_matches('#');
    let has = |key: &str| body.split('&').filter_map(|p| p.split_once('=')).any(|(k, _)| k == key);
    let mut cfg = conv_from_hash(hash);
    // The reader fills what the address leaves out with the Convolution page's defaults (a
    // LeNet-like network for 28 × 28); here the defaults are this page's.
    if !has("blocks") {
        cfg.blocks = base.blocks.clone();
    }
    if !has("dense") {
        cfg.dense = base.dense;
    }
    if !has("lr") {
        cfg.lr = base.lr;
    }
    (cfg.side, cfg.classes) = (l, 2);
    sanitise_conv(&mut cfg);
    cfg
}

/// The address with this page's dense defaults put in for what it leaves out.
fn merged_dense(body: &str, base: &DigitsConfig) -> String {
    let has = |key: &str| body.split('&').filter_map(|p| p.split_once('=')).any(|(k, _)| k == key);
    let mut out = body.to_string();
    let defaults = [
        ("net", base.hidden.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(",")),
        ("act", base.activation.key().to_string()),
        ("lr", base.lr.to_string()),
        ("batch", base.batch.to_string()),
        ("opt", base.optimiser.key().to_string()),
        ("init", base.init.key().to_string()),
    ];
    for (key, value) in defaults {
        if !has(key) {
            out += &format!("&{key}={value}");
        }
    }
    out
}

// ------------------------------------------------------------------------------------ read-outs

/// The tiles that only this page has: the two estimates and the exact value they are set against.
pub fn estimate_tiles(t: &IsingTrainer) -> String {
    let Some((dip, crossing)) = t.estimates() else {
        return tile("…", "estimate of the critical temperature: after the first reading");
    };
    let mut html = if t.dip_is_inside_band() {
        tile(&format!("{dip:.2}"), "lowest confidence: the estimate of the slide")
    } else {
        tile("–", "no estimate yet: the network is least sure inside its own training temperatures")
    };
    html += &match crossing {
        Some(c) => tile(&format!("{c:.2}"), "where “disordered” reaches one half"),
        None => tile("–", "“disordered” never reaches one half"),
    };
    html + &tile(&format!("{:.3}", critical_temperature()), "exact, infinite lattice (Onsager)")
}

/// What the network says about the configuration on show, in words.
///
/// `trained` is false for a network that has not taken a training step: its answer is the answer
/// of random weights (often a confident one), and the read-out says so in place of a verdict.
/// `mean_spin` is the mean of the configuration's spins: +1 or −1 when it has ordered, whichever
/// way it went.
pub fn readout(answer: &[f64], truth: Option<u8>, t: f64, band: (usize, usize), live: bool, trained: bool, mean_spin: f64) -> String {
    let said = (answer[1] > answer[0]) as usize;
    let name = ["ordered", "disordered"][said];
    let place = if t < temperature(band.0) {
        "below the band: labelled ordered"
    } else if t > temperature(band.1) {
        "above the band: labelled disordered"
    } else {
        "inside the band: no label, never trained on"
    };
    // The sign is always written, so the number keeps its width while the lattice flickers.
    let spin = format!(r#"mean spin <i class="num">{}{:.2}</i>"#, if mean_spin < 0.0 { "−" } else { "+" }, mean_spin.abs());
    if !trained {
        let lamps = if live { format!(r#"<div class="lamps">{0}{1}</div>"#, r#"<span class="lamp"><i></i>ordered</span>"#, r#"<span class="lamp"><i></i>disordered</span>"#) } else { "<b>–</b>".to_string() };
        return format!(
            r#"<div class="said {}">{lamps}<span><span class="bad">The network is not trained yet: press Run.</span><br>Its random weights say “{name}”, P(disordered) {}<br>T = {t:.2}, {place}<br>{spin}{}</span></div>"#,
            if live { "two" } else { "word" },
            ui::percent1(answer[1]),
            if live { " · the sampler is running" } else { "" }
        );
    }
    let verdict = match truth {
        Some(d) if d as usize == said => r#"<span class="ok">as labelled</span>"#.to_string(),
        Some(_) => r#"<span class="bad">not as labelled</span>"#.to_string(),
        None => String::new(),
    };
    if live {
        // The live lattice changes its answer many times a second near the critical temperature.
        // Both names stay where they are and a lamp says which one holds; the number is always
        // the probability of the same phase, so nothing on the line changes place.
        let lamp = |k: usize| format!(r#"<span class="lamp{}"><i></i>{}</span>"#, if k == said { " on" } else { "" }, ["ordered", "disordered"][k]);
        return format!(
            r#"<div class="said two"><div class="lamps">{}{}</div><span>P(disordered) <i class="num">{}</i><br>T = {t:.2}, {place}<br>{spin} · the sampler is running</span></div>"#,
            lamp(0),
            lamp(1),
            ui::percent1(answer[1])
        );
    }
    let last = verdict.as_str();
    format!(
        r#"<div class="said word"><b>{name}</b><span>probability {}<br>T = {t:.2}, {place}<br>{spin}{}{last}</span></div>"#,
        ui::percent1(answer[said]),
        if last.is_empty() { "" } else { "<br>" }
    )
}

/// The key of the confidence chart, with the choice of what it plots.
pub fn scan_key(probability: bool) -> String {
    format!(
        r#"<span><i class="line" style="background:var(--fg)"></i>mean over 8 chains, band ± 1 standard error</span><div class="minis">{}{}</div>"#,
        crate::ui::mini("scanmode", "confidence", "Confidence", !probability),
        crate::ui::mini("scanmode", "probability", "P(disordered)", probability)
    )
}

pub fn pad_controls(live: bool) -> String {
    let mut html = String::from(r#"<div class="minis">"#);
    html += &crate::ui::mini("mode", "test", "Test configuration", !live);
    html += &crate::ui::mini("mode", "draw", "Live sampler", live);
    html += "</div>";
    if live {
        // The slider keeps the position the student gave it: its markup never changes.
        html += r#"<label class="field live"><span>Temperature of the live lattice</span><input type="range" data-act="livet" min="0" max="50" step="1" value="26"></label>"#;
    }
    html
}

pub fn footer(s: &IsingSetup, data: Option<&IsingData>) -> String {
    format!(
        "2D Ising model, J = 1, no field · {0} × {0} periodic lattice · Metropolis, 16 chains cooled from T = 3.50 to 1.00 in steps of 0.05 · {1} configurations · sample seed {2} · engine in Rust, compiled to WebAssembly, double precision{3}",
        s.l,
        data.map_or("no".to_string(), |d| thousands(d.len())),
        s.seed(),
        crate::ui::champion_link(&s.champion_title())
    )
}

// ------------------------------------------------------------------------------------ charts against temperature

pub struct TempAxis {
    pub plot: Rect,
}

impl TempAxis {
    pub fn new(w: f64, h: f64) -> TempAxis {
        TempAxis { plot: Rect { x: 44.0, y: 12.0, w: (w - 58.0).max(10.0), h: (h - 44.0).max(10.0) } }
    }

    pub fn x(&self, t: f64) -> f64 {
        self.plot.x + (t - 1.0) / 2.5 * self.plot.w
    }

    /// The position on the temperature grid nearest to a pixel.
    pub fn index_at(&self, x: f64) -> usize {
        (((x - self.plot.x) / self.plot.w * (N_TEMPS - 1) as f64).round().clamp(0.0, (N_TEMPS - 1) as f64)) as usize
    }

    fn y(&self, v: f64, lo: f64, hi: f64) -> f64 {
        self.plot.y + (1.0 - (v - lo) / (hi - lo)) * self.plot.h
    }

    fn frame(&self, ctx: &web_sys::CanvasRenderingContext2d, th: &Theme, lo: f64, hi: f64, ticks: &[f64], percent: bool, canvas_h: f64) {
        ctx.set_line_width(1.0);
        ctx.set_font(MONO);
        for v in ticks {
            let y = self.y(*v, lo, hi).round() + 0.5;
            ctx.set_stroke_style_str(&th.line);
            ctx.begin_path();
            ctx.move_to(self.plot.x, y);
            ctx.line_to(self.plot.x + self.plot.w, y);
            ctx.stroke();
            ctx.set_fill_style_str(&th.fg2);
            ctx.set_text_align("right");
            ctx.set_text_baseline("middle");
            let _ = ctx.fill_text(&if percent { format!("{:.0}%", v * 100.0) } else { format!("{v:.1}") }, self.plot.x - 6.0, y);
        }
        ctx.set_text_align("center");
        ctx.set_text_baseline("top");
        for t in [1.0, 1.5, 2.0, 2.5, 3.0, 3.5] {
            ctx.set_fill_style_str(&th.fg2);
            let _ = ctx.fill_text(&format!("{t:.1}"), self.x(t), self.plot.y + self.plot.h + 6.0);
        }
        ctx.set_font(TEXT);
        ctx.set_fill_style_str(&th.muted);
        let _ = ctx.fill_text("temperature T", self.plot.x + self.plot.w / 2.0, canvas_h - 14.0);
    }

    /// Onsager's critical temperature, as a dashed vertical line with its value.
    fn critical(&self, ctx: &web_sys::CanvasRenderingContext2d, th: &Theme) {
        let x = self.x(critical_temperature()).round() + 0.5;
        ctx.set_stroke_style_str(&th.fg2);
        ctx.set_line_width(1.0);
        let _ = ctx.set_line_dash(&js_sys::Array::of2(&3.0.into(), &3.0.into()));
        ctx.begin_path();
        ctx.move_to(x, self.plot.y);
        ctx.line_to(x, self.plot.y + self.plot.h);
        ctx.stroke();
        let _ = ctx.set_line_dash(&js_sys::Array::new());
        ctx.set_font(MONO);
        ctx.set_fill_style_str(&th.fg2);
        ctx.set_text_align("left");
        ctx.set_text_baseline("top");
        let _ = ctx.fill_text("2.269", x + 4.0, self.plot.y + 2.0);
    }
}

/// Which edge of the band is under the pointer, if one is: 0 the lower, 1 the upper.
pub fn band_edge_at(w: f64, h: f64, band: (usize, usize), x: f64) -> Option<usize> {
    let axis = TempAxis::new(w, h);
    let (lo, hi) = (axis.x(temperature(band.0)), axis.x(temperature(band.1)));
    if (x - lo).abs() <= 7.0 {
        Some(0)
    } else if (x - hi).abs() <= 7.0 {
        Some(1)
    } else {
        None
    }
}

/// Confidence against temperature: the curve of the slide. `band` is the one in force or, while
/// an edge is being dragged, the one it would become. `kept` are the curves of kept runs.
///
/// `probability` chooses what is plotted: the mean probability of "disordered" (0 to 1) instead
/// of the confidence (which is never below one half, so its axis starts there).
#[allow(clippy::too_many_arguments)]
pub fn scan_chart(scan: &[ScanPoint], band: (usize, usize), kept: &[(&str, &[f64])], th: &Theme, hover: Option<usize>, show_dip: bool, probability: bool) {
    let Some(c) = canvas("scan") else { return };
    let ctx = &c.ctx;
    let axis = TempAxis::new(c.w, c.h);
    let (lo, hi) = if probability { (0.0, 1.0) } else { (0.5, 1.0) };
    let p = axis.plot;
    // The temperatures trained on: ordered to the left of the band, disordered to the right.
    let (x0, x1) = (axis.x(temperature(band.0)), axis.x(temperature(band.1)));
    ctx.set_global_alpha(0.13);
    ctx.set_fill_style_str(&th.pos);
    ctx.fill_rect(p.x, p.y, (x0 - p.x).max(0.0), p.h);
    ctx.set_fill_style_str(&th.neg);
    ctx.fill_rect(x1, p.y, (p.x + p.w - x1).max(0.0), p.h);
    ctx.set_global_alpha(1.0);
    axis.frame(ctx, th, lo, hi, if probability { &[0.0, 0.25, 0.5, 0.75, 1.0] } else { &[0.5, 0.6, 0.7, 0.8, 0.9, 1.0] }, true, c.h);
    for (x, colour) in [(x0, &th.pos), (x1, &th.neg)] {
        ctx.set_stroke_style_str(colour);
        ctx.set_line_width(2.0);
        ctx.begin_path();
        ctx.move_to(x, p.y);
        ctx.line_to(x, p.y + p.h);
        ctx.stroke();
    }
    axis.critical(ctx, th);
    ctx.set_font(TEXT);
    ctx.set_text_baseline("bottom");
    ctx.set_fill_style_str(&th.fg2);
    ctx.set_text_align("left");
    let _ = ctx.fill_text("trained: ordered", p.x + 6.0, p.y + p.h - 5.0);
    ctx.set_text_align("right");
    let _ = ctx.fill_text("trained: disordered", p.x + p.w - 6.0, p.y + p.h - 5.0);

    let line = |values: &dyn Fn(usize) -> f64, colour: &str, width: f64, dashed: bool| {
        ctx.set_stroke_style_str(colour);
        ctx.set_line_width(width);
        if dashed {
            let _ = ctx.set_line_dash(&js_sys::Array::of2(&5.0.into(), &4.0.into()));
        }
        ctx.begin_path();
        for k in 0..N_TEMPS {
            let (x, y) = (axis.x(temperature(k)), axis.y(values(k).clamp(lo, hi), lo, hi));
            if k == 0 {
                ctx.move_to(x, y);
            } else {
                ctx.line_to(x, y);
            }
        }
        ctx.stroke();
        let _ = ctx.set_line_dash(&js_sys::Array::new());
    };
    // Kept runs keep their confidence curve only.
    if !probability {
        for (colour, curve) in kept.iter().filter(|(_, curve)| curve.len() == N_TEMPS) {
            line(&|k| curve[k], colour, 1.5, false);
        }
    }
    if scan.len() == N_TEMPS {
        let value = |k: usize| if probability { (scan[k].disordered, scan[k].disordered_se) } else { (scan[k].confidence, scan[k].confidence_se) };
        // One standard error across the chains, as a band around the mean.
        ctx.set_global_alpha(0.22);
        ctx.set_fill_style_str(&th.fg);
        ctx.begin_path();
        for k in 0..N_TEMPS {
            let (x, y) = (axis.x(temperature(k)), axis.y((value(k).0 + value(k).1).min(hi), lo, hi));
            if k == 0 {
                ctx.move_to(x, y);
            } else {
                ctx.line_to(x, y);
            }
        }
        for k in (0..N_TEMPS).rev() {
            ctx.line_to(axis.x(temperature(k)), axis.y((value(k).0 - value(k).1).max(lo), lo, hi));
        }
        ctx.close_path();
        ctx.fill();
        ctx.set_global_alpha(1.0);
        line(&|k| value(k).0, &th.fg, 2.0, false);
        if probability {
            // Where the curve reaches one half is the second estimate.
            if let Some((_, Some(crossing))) = mlqc_engine::ising::estimates(scan) {
                ctx.set_fill_style_str(&th.neg);
                ctx.begin_path();
                let _ = ctx.arc(axis.x(crossing), axis.y(0.5, lo, hi), 5.0, 0.0, std::f64::consts::TAU);
                ctx.fill();
            }
        } else if show_dip {
            let mut dip = 0;
            for k in 1..N_TEMPS {
                if scan[k].confidence < scan[dip].confidence {
                    dip = k;
                }
            }
            ctx.set_fill_style_str(&th.neg);
            ctx.begin_path();
            let _ = ctx.arc(axis.x(temperature(dip)), axis.y(scan[dip].confidence, lo, hi), 5.0, 0.0, std::f64::consts::TAU);
            ctx.fill();
        }
    } else {
        ctx.set_font(TEXT);
        ctx.set_fill_style_str(&th.muted);
        ctx.set_text_align("center");
        ctx.set_text_baseline("middle");
        let _ = ctx.fill_text("the first reading comes with the untrained network", p.x + p.w / 2.0, p.y + p.h / 2.0);
    }
    if let Some(k) = hover {
        let x = axis.x(temperature(k)).round() + 0.5;
        ctx.set_stroke_style_str(&th.muted);
        ctx.set_line_width(1.0);
        ctx.begin_path();
        ctx.move_to(x, p.y);
        ctx.line_to(x, p.y + p.h);
        ctx.stroke();
    }
}

pub fn scan_tip(scan: &[ScanPoint], band: (usize, usize), k: usize) -> String {
    let t = temperature(k);
    let place = if k < band.0 { "labelled ordered" } else if k > band.1 { "labelled disordered" } else { "no label, never trained on" };
    match scan.get(k).filter(|_| scan.len() == N_TEMPS) {
        Some(p) => format!(
            "<b>T = {t:.2}</b> · {place}<br>confidence <b>{} ± {}</b><br>“disordered” <b>{} ± {}</b><br>mean over 8 chains ± standard error",
            ui::percent1(p.confidence),
            ui::percent1(p.confidence_se),
            ui::percent1(p.disordered),
            ui::percent1(p.disordered_se)
        ),
        None => format!("<b>T = {t:.2}</b> · {place}"),
    }
}

/// Mean |m| of the sampled configurations at each temperature, over Onsager's exact curve.
pub fn mag_chart(curve: &[(f64, f64)], th: &Theme, hover: Option<usize>) {
    let Some(c) = canvas("mag") else { return };
    let ctx = &c.ctx;
    let axis = TempAxis::new(c.w, c.h);
    let (lo, hi) = (0.0, 1.05);
    let p = axis.plot;
    axis.frame(ctx, th, lo, hi, &[0.0, 0.5, 1.0], false, c.h);
    axis.critical(ctx, th);
    ctx.set_stroke_style_str(&th.pos);
    ctx.set_line_width(2.0);
    ctx.begin_path();
    for step in 0..=500 {
        let t = 1.0 + 2.5 * step as f64 / 500.0;
        let (x, y) = (axis.x(t), axis.y(onsager_magnetisation(t), lo, hi));
        if step == 0 {
            ctx.move_to(x, y);
        } else {
            ctx.line_to(x, y);
        }
    }
    ctx.stroke();
    for (k, (m, se)) in curve.iter().enumerate().take(N_TEMPS) {
        let (x, y) = (axis.x(temperature(k)), axis.y(*m, lo, hi));
        ctx.set_stroke_style_str(&th.fg);
        ctx.set_line_width(1.0);
        ctx.begin_path();
        ctx.move_to(x, axis.y((m + se).min(hi), lo, hi));
        ctx.line_to(x, axis.y((m - se).max(lo), lo, hi));
        ctx.stroke();
        ctx.set_fill_style_str(&th.fg);
        ctx.begin_path();
        let _ = ctx.arc(x, y, if hover == Some(k) { 4.0 } else { 2.2 }, 0.0, std::f64::consts::TAU);
        ctx.fill();
    }
    if curve.is_empty() {
        ctx.set_font(TEXT);
        ctx.set_fill_style_str(&th.muted);
        ctx.set_text_align("center");
        ctx.set_text_baseline("middle");
        let _ = ctx.fill_text("sampling…", p.x + p.w / 2.0, p.y + p.h / 2.0);
    }
}

pub fn mag_tip(curve: &[(f64, f64)], l: usize, k: usize) -> String {
    let t = temperature(k);
    match curve.get(k) {
        Some((m, se)) => format!(
            "<b>T = {t:.2}</b><br>mean |m| on the {l} × {l} lattice <b>{} ± {}</b><br>infinite lattice <b>{}</b>",
            fmt(*m),
            fmt(*se),
            fmt(onsager_magnetisation(t))
        ),
        None => format!("<b>T = {t:.2}</b>"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlqc_engine::Rng;

    #[test]
    fn a_link_restores_the_page() {
        let mut s = IsingSetup::default();
        assert_eq!(IsingSetup::from_hash("#"), s);
        assert_eq!(IsingSetup::from_hash(&s.to_hash()), s);
        // The convolutional side, with everything this page adds.
        s.l = 30;
        s.per_chain = 10;
        s.band = (8, 44);
        s.cnn.blocks = vec![Block { filters: 8, window: 5, stride: 1, same: true, pool: Pool::Max }, Block { filters: 8, window: 3, stride: 1, same: true, pool: Pool::None }];
        s.cnn.dropout = 0.25;
        s.cnn.schedule = LrSchedule::Cosine(50);
        (s.cnn.beta1, s.cnn.beta2) = (0.5, 0.99);
        s.cnn.seed = 3;
        s.cnn.init_seed = 4;
        s.sanitise();
        assert_eq!((s.cnn.side, s.cnn.classes, s.dense.pixels, s.dense.classes), (30, 2, 900, 2));
        let back = IsingSetup::from_hash(&s.to_hash());
        assert_eq!((back.l, back.per_chain, back.band, back.conv, &back.cnn), (s.l, s.per_chain, s.band, s.conv, &s.cnn));
        // The dense side.
        s.conv = false;
        s.dense.hidden = vec![16, 16];
        s.dense.skips = vec![(0, 1)];
        s.dense.optimiser = Optimiser::AdamW;
        s.dense.schedule = LrSchedule::Step(10);
        s.dense.penalty = Penalty::L2;
        s.dense.rate = 0.01;
        s.sanitise();
        let back = IsingSetup::from_hash(&s.to_hash());
        assert_eq!((back.l, back.band, back.conv, &back.dense), (s.l, s.band, s.conv, &s.dense));
        assert_eq!(back.dense.skips, vec![(0, 1)]);
    }

    #[test]
    fn the_toggle_changes_the_network_and_nothing_else() {
        let mut s = IsingSetup::default();
        s.input("lr", "0.01");
        s.click("optimiser", "adamw");
        s.input("beta1", "0.5");
        s.click("schedule", "cosine");
        s.input("schedlen", "50");
        s.click("resample", "");
        s.sanitise();
        let before = (s.cnn.lr, s.cnn.optimiser, s.cnn.beta1, s.cnn.schedule, s.cnn.seed, s.spec());
        assert_eq!(before, (0.01, Optimiser::AdamW, 0.5, LrSchedule::Cosine(50), 2, IsingSpec { l: 20, per_chain: 5, seed: 2 }));
        s.click("arch", "dense");
        s.sanitise();
        assert_eq!((s.dense.lr, s.dense.optimiser, s.dense.beta1, s.dense.schedule, s.dense.seed, s.spec()), before);
        s.click("arch", "conv");
        s.sanitise();
        assert_eq!((s.cnn.lr, s.cnn.optimiser, s.cnn.beta1, s.cnn.schedule, s.cnn.seed, s.spec()), before);
    }

    #[test]
    fn hostile_links_always_give_a_network_that_fits_the_lattice() {
        let keys = ["l", "per", "tmin", "tmax", "arch", "blocks", "dense", "net", "act", "drop", "lr", "batch", "opt", "penalty", "rate", "init", "skip", "seed", "wseed", "sched", "b1", "b2", "x"];
        let values = [
            "", "0", "1", "-1", "10", "20", "30", "40", "41", "99999999999999999999", "1e308", "NaN", "inf", "dense", "conv", "relu", "linear", "adamw", "l2", "zero", "he", "1-2", ",,,",
            "8,8,8,8", "128,128,128", "8x7s2v-max,16x5s2v-max", "8x7s1p-max,16x5s1p-max", "2x3s2p-avg", "99x99s9p-avg,0x0s0v-none", "step5", "cosine100", "step0", "cosine", "0.5", "0.9999", "2.2",
            "1.5", "3", "é∑",
        ];
        let mut rng = Rng::new(77);
        let pick = |rng: &mut Rng, n: usize| (rng.uniform() * n as f64) as usize % n;
        let mut data: Vec<Option<IsingData>> = vec![None, None, None, None];
        for i in 0..4000 {
            let mut hash = String::from("#");
            for _ in 0..pick(&mut rng, 14) {
                hash += &format!("{}={}&", keys[pick(&mut rng, keys.len())], values[pick(&mut rng, values.len())]);
            }
            let cut = pick(&mut rng, hash.chars().count() + 1).max(1);
            let hash: String = hash.chars().take(cut).collect();
            let s = IsingSetup::from_hash(&hash);
            assert!(LATTICES.contains(&s.l) && PER_CHAIN.contains(&s.per_chain), "{hash}");
            assert!(s.band.0 >= BAND_LOW.0 && s.band.0 <= BAND_LOW.1 && s.band.1 >= BAND_HIGH.0 && s.band.1 <= BAND_HIGH.1, "{hash}");
            assert_eq!((s.cnn.side, s.cnn.classes, s.dense.pixels, s.dense.classes, s.dense.output), (s.l, 2, s.l * s.l, 2, Output::TenNodes), "{hash}");
            assert!(s.cnn.stages().is_some() && s.cnn.lr > 0.0 && s.dense.lr > 0.0, "{hash}");
            assert_eq!(IsingSetup::from_hash(&s.to_hash()), {
                // Only the network in use is written to the address; the other returns to this page's default.
                let mut expect = s.clone();
                if s.conv {
                    expect.dense = DigitsConfig { ..IsingSetup::default().dense };
                } else {
                    expect.cnn = IsingSetup::default().cnn;
                }
                expect.sanitise();
                expect
            }, "{hash}");
            // And the engine builds it, on a real data set of that lattice (the smallest per chain, for speed).
            if i % 40 == 0 {
                let slot = LATTICES.iter().position(|l| *l == s.l).unwrap();
                let small = IsingSetup { per_chain: 2, ..s.clone() };
                let d = data[slot].get_or_insert_with(|| {
                    let mut g = mlqc_engine::ising::Generator::with_sweeps(IsingSpec { l: s.l, per_chain: 2, seed: 1 }, 1, 1);
                    g.work(usize::MAX);
                    g.finish()
                });
                d.spec.seed = small.seed();
                let t = small.build(d).unwrap_or_else(|| panic!("not buildable: {hash}"));
                assert_eq!(t.shape(), (s.l * s.l, 2), "{hash}");
            }
        }
    }

    #[test]
    fn the_axis_maps_temperatures_to_the_grid() {
        let axis = TempAxis::new(600.0, 300.0);
        for k in [0, 10, 25, 50] {
            assert_eq!(axis.index_at(axis.x(temperature(k))), k);
        }
        assert_eq!((axis.index_at(-100.0), axis.index_at(10_000.0)), (0, 50));
        assert_eq!(band_edge_at(600.0, 300.0, (10, 40), axis.x(1.5) + 3.0), Some(0));
        assert_eq!(band_edge_at(600.0, 300.0, (10, 40), axis.x(3.0) - 5.0), Some(1));
        assert_eq!(band_edge_at(600.0, 300.0, (10, 40), axis.x(2.2)), None);
    }

    /// With the sampler running the read-out keeps both names and one lamp, whatever the answer:
    /// the only things that change between two answers are which lamp is on, the digits and the
    /// sign of the mean spin.
    #[test]
    fn the_live_read_out_keeps_its_shape() {
        let shape = |html: &str| -> String { html.chars().filter(|c| !c.is_ascii_digit() && !".+−".contains(*c)).collect::<String>().replace(" on\"", "\"") };
        let a = readout(&[0.998, 0.002], None, 2.3, (10, 40), true, true, -1.0);
        let b = readout(&[0.31, 0.69], None, 2.3, (10, 40), true, true, 0.035);
        for html in [&a, &b] {
            assert_eq!(html.matches("lamp on").count(), 1, "one lamp is on");
            assert!(html.contains("</i>ordered</span>") && html.contains("</i>disordered</span>"), "both names are shown");
        }
        assert!(a.contains(r#"lamp on"><i></i>ordered"#) && b.contains(r#"lamp on"><i></i>disordered"#));
        assert!(a.contains(r#"P(disordered) <i class="num">0.2%</i>"#) && b.contains(r#"P(disordered) <i class="num">69.0%</i>"#));
        assert_eq!(shape(&a), shape(&b));
        // A test configuration still gets the one word and whether it is as labelled.
        let test = readout(&[0.2, 0.8], Some(1), 3.0, (10, 40), false, true, 0.01);
        assert!(test.contains("<b>disordered</b>") && test.contains("as labelled") && !test.contains("lamp"));
        // The mean spin says which way an ordered lattice went, with its sign always written.
        assert!(a.contains(r#"mean spin <i class="num">−1.00</i>"#) && b.contains(r#"mean spin <i class="num">+0.04</i>"#));
    }

    /// A network that has not been trained gives no verdict: no lamp is on and no word is
    /// printed large, and the read-out says the number comes from random weights. (Reported by
    /// Tim on 3 December: an ordered lattice at T = 1.00 read "disordered, 97.0 %" before any
    /// training, with nothing on the page to say the network was untrained.)
    #[test]
    fn an_untrained_network_gives_no_verdict() {
        for live in [true, false] {
            let html = readout(&[0.03, 0.97], None, 1.0, (10, 40), live, false, -1.0);
            assert!(html.contains("not trained yet") && html.contains("random weights") && html.contains("97.0%"), "{html}");
            assert!(!html.contains("lamp on") && !html.contains("<b>disordered</b>") && !html.contains("<b>ordered</b>"), "{html}");
            assert!(html.contains("below the band: labelled ordered"));
        }
        // The same answer from a trained network is a verdict.
        assert!(readout(&[0.03, 0.97], None, 1.0, (10, 40), true, true, -1.0).contains(r#"lamp on"><i></i>disordered"#));
    }

    /// The champion of either network is something the page's dials can show, keeps the network
    /// that is on show and the data, and comes back from its own address.
    #[test]
    fn the_champion_fits_the_dials() {
        for conv in [true, false] {
            let mut s = IsingSetup { conv, l: 10, per_chain: 2, band: (12, 38), ..IsingSetup::default() };
            s.sanitise();
            let before = s.clone();
            s.champion();
            let chosen = s.clone();
            s.sanitise();
            assert_eq!(s, chosen, "conv {conv}: the page would change the champion");
            assert_eq!((s.conv, s.l, s.per_chain, s.band, s.seed()), (before.conv, before.l, before.per_chain, before.band, before.seed()));
            assert_eq!(IsingSetup::from_hash(&s.to_hash()), s, "conv {conv}: the address loses the champion");
            assert!(s.champion_title().contains(if conv { "windows" } else { "hidden layers" }));
            assert!(footer(&s, None).contains(r#"data-act="champion""#));
        }
        // The convolutional champion fits the smallest lattice the page offers.
        let mut s = IsingSetup { conv: true, l: LATTICES[0], ..IsingSetup::default() };
        s.champion();
        assert!(s.cnn.stages().is_some());
    }
}
