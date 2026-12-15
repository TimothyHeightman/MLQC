//! The two pages that run on the digits share everything but the network: the dense network of
//! lecture 2 (the Digits page) and the convolutional one of lecture 3 (the Convolution page).
//! `Setup` is the configuration of whichever it is, `Model` its run; the page in `mod.rs` talks
//! to these and does not care which network is behind them.

use super::draw::thousands;
use super::ising::IsingSetup;
use super::{ui, Ui};
use crate::state::{parse_skips, skips_text, toggle_skip, LEARNING_RATES, PENALTY_RATES};
use crate::ui::{field, fmt, group, panel, seg_button, select, stepper};
use mlqc_engine::cnn::{Block, CnnConfig, CnnTrainer, Pool};
use mlqc_engine::digits::{pool as pool_needed, split, Schedule};
use mlqc_engine::ising::{IsingData, IsingModel, IsingTrainer};
use mlqc_engine::{Activation, Digits, DigitsConfig, DigitsTrainer, Init, Optimiser, Output, Penalty};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Dense,
    Conv,
    Ising,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Setup {
    Dense(DigitsConfig),
    Conv(CnnConfig),
    Ising(IsingSetup),
}

/// What a change of setting asks of the run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Change {
    /// Not a setting of the network.
    Unknown,
    /// A fresh network and run.
    Rebuild,
    /// The run goes on with the new value.
    Retune,
    /// The run goes on, but the optimiser starts afresh.
    NewOptimiser,
}

pub enum Model {
    Dense(DigitsTrainer),
    Conv(CnnTrainer),
    /// Either of the two networks, on spin configurations.
    Ising(IsingTrainer),
}

pub const CONV_BATCHES: [usize; 5] = [8, 16, 32, 64, 128];
pub const CONV_DENSE: [usize; 5] = [0, 16, 32, 64, 128];
pub const DROPOUTS: [f64; 3] = [0.0, 0.25, 0.5];
pub const MAX_BLOCKS: usize = 2;

/// The numbers of windows, and the window sizes, each block may have. The second block is kept
/// smaller: it slides over every map of the first, so its cost grows with both.
pub fn filter_choices(block: usize) -> &'static [usize] {
    if block == 0 {
        &[2, 4, 6, 8]
    } else {
        &[4, 8, 12, 16]
    }
}

pub fn window_choices(block: usize) -> &'static [usize] {
    if block == 0 {
        &[3, 5, 7]
    } else {
        &[3, 5]
    }
}

fn nearest(v: usize, options: &[usize]) -> usize {
    *options.iter().min_by_key(|o| o.abs_diff(v)).unwrap()
}

fn nearest_f(v: f64, options: &[f64]) -> f64 {
    options.iter().copied().min_by(|a, b| (a - v).abs().total_cmp(&(b - v).abs())).unwrap()
}

/// Keep a convolutional configuration inside what the page offers and what can be built.
pub fn sanitise_conv(cfg: &mut CnnConfig) {
    cfg.n_images = nearest(cfg.n_images, &ui::SIZES);
    cfg.batch = nearest(cfg.batch, &CONV_BATCHES);
    cfg.dense = nearest(cfg.dense, &CONV_DENSE);
    cfg.blocks.truncate(MAX_BLOCKS);
    for (i, b) in cfg.blocks.iter_mut().enumerate() {
        b.filters = nearest(b.filters, filter_choices(i));
        b.window = nearest(b.window, window_choices(i));
        b.stride = b.stride.clamp(1, 2);
    }
    if cfg.activation == Activation::Linear {
        cfg.activation = Activation::Relu;
    }
    cfg.dropout = if cfg.dropout.is_finite() { nearest_f(cfg.dropout, &DROPOUTS) } else { 0.0 };
    if !(cfg.lr.is_finite() && cfg.lr > 0.0 && cfg.lr <= 10.0) {
        cfg.lr = 0.003;
    }
    if !(cfg.rate.is_finite() && cfg.rate >= 0.0 && cfg.rate <= 10.0) {
        cfg.rate = 0.0;
    }
    // An address can ask for blocks that do not fit each other (a window larger than the map
    // left by the block before). Loosen from the last block until the network can be built.
    for relax in 0..3 {
        if cfg.stages().is_some() {
            break;
        }
        if let Some(last) = cfg.blocks.last_mut() {
            match relax {
                0 => last.pool = Pool::None,
                1 => last.same = true,
                _ => {
                    cfg.blocks.pop();
                }
            }
        }
    }
    if cfg.stages().is_none() {
        cfg.blocks.clear();
    }
    cfg.skips = cfg.valid_skips();
}

pub(super) fn blocks_text(blocks: &[Block]) -> String {
    blocks.iter().map(|b| format!("{}x{}s{}{}-{}", b.filters, b.window, b.stride, if b.same { "p" } else { "v" }, b.pool.key())).collect::<Vec<_>>().join(",")
}

/// "6x5s1v-max": 6 windows of 5 × 5, stride 1, no padding ("v"; "p" pads), max pooling.
pub(super) fn parse_block(text: &str) -> Option<Block> {
    let (shape, pool) = text.split_once('-')?;
    let (filters, rest) = shape.split_once('x')?;
    let (window, rest) = rest.split_once('s')?;
    let same = rest.ends_with('p');
    let stride = rest.trim_end_matches(['p', 'v']);
    Some(Block { filters: filters.parse().ok()?, window: window.parse().ok()?, stride: stride.parse().ok()?, same, pool: Pool::from_key(pool)? })
}

pub fn conv_to_hash(cfg: &CnnConfig) -> String {
    let mut parts = vec![
        "lecture=3".to_string(),
        format!("n={}", cfg.n_images),
        format!("seed={}", cfg.seed),
        format!("blocks={}", blocks_text(&cfg.blocks)),
        format!("dense={}", cfg.dense),
        format!("act={}", cfg.activation.key()),
        format!("drop={}", cfg.dropout),
        format!("lr={}", cfg.lr),
        format!("batch={}", cfg.batch),
        format!("opt={}", cfg.optimiser.key()),
        format!("penalty={}", cfg.penalty.key()),
        format!("rate={}", cfg.rate),
        format!("init={}", cfg.init.key()),
    ];
    if cfg.init_seed != 1 {
        parts.push(format!("wseed={}", cfg.init_seed));
    }
    if !cfg.skips.is_empty() {
        parts.push(format!("skip={}", skips_text(&cfg.skips, "-", ",")));
    }
    format!("#{}", parts.join("&"))
}

pub fn conv_from_hash(hash: &str) -> CnnConfig {
    let mut cfg = CnnConfig::default();
    for pair in hash.trim_start_matches('#').split('&') {
        let Some((key, value)) = pair.split_once('=') else { continue };
        match key {
            "n" => cfg.n_images = value.parse().unwrap_or(cfg.n_images),
            "seed" => cfg.seed = value.parse().unwrap_or(1),
            "wseed" => cfg.init_seed = value.parse().unwrap_or(1),
            "blocks" => cfg.blocks = value.split(',').filter_map(parse_block).collect(),
            "dense" => cfg.dense = value.parse().unwrap_or(cfg.dense),
            "act" => cfg.activation = Activation::from_key(value).unwrap_or(cfg.activation),
            "drop" => cfg.dropout = value.parse().unwrap_or(0.0),
            "lr" => cfg.lr = value.parse().unwrap_or(cfg.lr),
            "batch" => cfg.batch = value.parse().unwrap_or(cfg.batch),
            "opt" => cfg.optimiser = Optimiser::from_key(value).unwrap_or(cfg.optimiser),
            "penalty" => cfg.penalty = Penalty::from_key(value).unwrap_or(cfg.penalty),
            "rate" => cfg.rate = value.parse().unwrap_or(cfg.rate),
            "init" => cfg.init = Init::from_key(value).unwrap_or(cfg.init),
            // Blocks are counted from 1 in the address; the pairs are checked in `sanitise_conv`.
            "skip" => cfg.skips = parse_skips(value, &[0, 1, 1, 0]),
            _ => {}
        }
    }
    sanitise_conv(&mut cfg);
    cfg
}

/// A choice the page offers for a block: is the network still buildable with it?
fn fits(cfg: &CnnConfig, change: impl FnOnce(&mut CnnConfig)) -> bool {
    let mut c = cfg.clone();
    change(&mut c);
    c.stages().is_some()
}

fn choice(act: &str, arg: &str, text: &str, pressed: bool, possible: bool) -> String {
    format!(
        r#"<button data-act="{act}" data-arg="{arg}" aria-pressed="{pressed}"{}>{text}</button>"#,
        if possible { "" } else { r#" disabled title="The map would be too small for the layers after it""# }
    )
}

/// The stepper for the number of convolution blocks and a row of dials per block. Choices that
/// would leave a map too small for what follows are switched off.
pub fn conv_block_controls(cfg: &CnnConfig, least: usize) -> String {
    let mut arch = group("Convolution blocks", &stepper("blocks", "", cfg.blocks.len(), least, MAX_BLOCKS, "convolution blocks"));
    for (i, b) in cfg.blocks.iter().enumerate() {
        let filters: Vec<(String, String)> = filter_choices(i).iter().map(|f| (f.to_string(), f.to_string())).collect();
        let mut row = format!("<b>Block {}</b>", i + 1);
        row += &field("Filters", &select(&format!("filters{i}"), &filters, &b.filters.to_string()));
        let windows: String =
            window_choices(i).iter().map(|k| choice("window", &format!("{i}:{k}"), &format!("{k} × {k}"), b.window == *k, fits(cfg, |c| c.blocks[i].window = *k))).collect();
        row += &group("Window size", &format!(r#"<div class="seg">{windows}</div>"#));
        let strides: String = [1usize, 2].iter().map(|s| choice("stride", &format!("{i}:{s}"), &s.to_string(), b.stride == *s, fits(cfg, |c| c.blocks[i].stride = *s))).collect();
        row += &group("Stride", &format!(r#"<div class="seg">{strides}</div>"#));
        let pads: String = [(false, "none"), (true, "same")]
            .iter()
            .map(|(same, text)| choice("pad", &format!("{i}:{}", *same as u8), text, b.same == *same, fits(cfg, |c| c.blocks[i].same = *same)))
            .collect();
        row += &group("Padding", &format!(r#"<div class="seg">{pads}</div>"#));
        let pools: String = [(Pool::None, "none"), (Pool::Max, "max"), (Pool::Avg, "average")]
            .iter()
            .map(|(p, text)| choice("pool", &format!("{i}:{}", p.key()), text, b.pool == *p, fits(cfg, |c| c.blocks[i].pool = *p)))
            .collect();
        row += &group("Pooling", &format!(r#"<div class="seg">{pools}</div>"#));
        arch += &format!(r#"<div class="block-row">{row}</div>"#);
    }
    arch
}

/// The dials of the convolutional network: its blocks, the dense layer, dropout, the start and the skip.
pub fn conv_architecture(cfg: &CnnConfig) -> String {
    let mut arch = conv_block_controls(cfg, 0);
    let dense: Vec<(String, String)> = CONV_DENSE.iter().map(|d| (d.to_string(), if *d == 0 { "none".to_string() } else { d.to_string() })).collect();
    arch += &field("Dense layer", &select("dense", &dense, &cfg.dense.to_string()));
    let acts: Vec<(String, String)> =
        Activation::ALL.iter().filter(|a| **a != Activation::Linear).map(|a| (a.key().to_string(), a.name().to_string())).collect();
    arch += &field("Activation", &select("act", &acts, cfg.activation.key()));
    let drops: String = DROPOUTS.iter().map(|p| seg_button("dropout", &p.to_string(), &format!("{:.0}%", p * 100.0), cfg.dropout == *p)).collect();
    arch += &group("Dropout", &format!(r#"<div class="seg" title="The share of the units read by the output layer that are switched off in each training step">{drops}</div>"#));
    let inits: Vec<(String, String)> = Init::ALL.iter().map(|i| (i.key().to_string(), i.name().to_string())).collect();
    arch += &field("Initial weights", &select("init", &inits, cfg.init.key()));
    arch += &group("Start", r#"<div class="seg"><button data-act="reinit" title="Draw fresh starting weights; the images stay">New weights</button></div>"#);
    if cfg.blocks.len() == 2 {
        let joinable = fits(cfg, |_| {}) && CnnConfig { skips: vec![(0, 1)], ..cfg.clone() }.valid_skips().len() == 1;
        arch += &group(
            "Skip connection",
            &format!(
                r#"<div class="minis"><button class="mini" data-act="skip" data-arg="0-1" aria-pressed="{}" title="{}"{}>1 → 2</button></div>"#,
                !cfg.skips.is_empty(),
                if joinable { "Add the output of block 1 to the output of block 2" } else { "The two blocks must produce maps of the same number and size to be joined" },
                if joinable { "" } else { " disabled" }
            ),
        );
    }
    arch += &format!(
        r#"<div class="cost" title="Multiplications of a weight by a value for one image, forward. Training costs about three times that.">{} parameters · {} multiply-adds per image</div>"#,
        cfg.n_params().map_or("–".to_string(), thousands),
        cfg.multiply_adds().map_or("–".to_string(), thousands)
    );
    arch
}

fn conv_controls(cfg: &CnnConfig, ui: &Ui, train_loaded: usize, ready: bool) -> String {
    let off = if ready { "" } else { " disabled" };
    let mut training = group(
        "Run",
        &format!(
            r#"<div class="seg"><button class="go" data-act="run" aria-pressed="{}"{off}>{}</button><button data-act="step" title="Train for one pass through the training images, then pause"{off}>Epoch</button><button data-act="reset"{off}>Reset</button></div>"#,
            ui.running,
            if ui.running { "Pause" } else { "Run" }
        ),
    );
    training += &group(
        "Speed",
        &format!(r#"<div class="seg">{}{}</div>"#, seg_button("speed", "1", "×1", ui.speed == 1), seg_button("speed", "10", "×10", ui.speed == 10)),
    );
    training += &ui.stop_controls();

    let sizes: String = ui::SIZES
        .iter()
        .map(|n| {
            format!(
                r#"<button data-act="size" data-arg="{n}" aria-pressed="{}"{}>{}k</button>"#,
                *n == cfg.n_images,
                if pool_needed(*n) > train_loaded { r#" title="Its images are fetched when it is chosen""# } else { "" },
                n / 1000
            )
        })
        .collect();
    let mut data = group("Images", &format!(r#"<div class="seg">{sizes}</div>"#));
    let batches: Vec<(String, String)> = CONV_BATCHES.iter().map(|b| (b.to_string(), b.to_string())).collect();
    data += &field("Batch size", &select("batch", &batches, &cfg.batch.to_string()));
    data += &group("Sample", r#"<div class="seg"><button data-act="resample" title="Draw a different set of images; the starting weights stay">New images</button></div>"#);

    let arch = conv_architecture(cfg);

    let optimisers: String = Optimiser::ALL.iter().map(|o| seg_button("optimiser", o.key(), o.name(), *o == cfg.optimiser)).collect();
    let mut opt = group("Method", &format!(r#"<div class="seg">{optimisers}</div>"#));
    let rates: Vec<(String, String)> = LEARNING_RATES.iter().map(|r| (r.to_string(), r.to_string())).collect();
    opt += &field("Learning rate η", &select("lr", &rates, &cfg.lr.to_string()));
    let penalties: String =
        [(Penalty::None, "None"), (Penalty::L1, "L1"), (Penalty::L2, "L2")].iter().map(|(p, text)| seg_button("penalty", p.key(), text, *p == cfg.penalty)).collect();
    opt += &group("Penalty", &format!(r#"<div class="seg">{penalties}</div>"#));
    let rates: Vec<(String, String)> = PENALTY_RATES.iter().map(|r| (r.to_string(), r.to_string())).collect();
    opt += &field("Penalty rate λ", &select("rate", &rates, &cfg.rate.to_string()));

    // The architecture has a row of dials per block, so its box takes the full width, under the others.
    let arch = panel("Architecture", &arch).replacen(r#"class="group""#, r#"class="group wide""#, 1);
    panel("Training", &training) + &panel("Data", &data) + &panel("Optimiser", &opt) + &arch
}

fn conv_label(cfg: &CnnConfig) -> String {
    let mut parts = vec![format!("{} images", thousands(cfg.n_images))];
    for b in &cfg.blocks {
        parts.push(format!(
            "{} @ {}×{}{}{}{}",
            b.filters,
            b.window,
            b.window,
            if b.stride == 2 { " stride 2" } else { "" },
            if b.same { " same" } else { "" },
            match b.pool {
                Pool::None => "",
                Pool::Max => " max",
                Pool::Avg => " avg",
            }
        ));
    }
    if cfg.dense > 0 {
        parts.push(format!("dense {}", cfg.dense));
    }
    parts.push(cfg.activation.name().to_string());
    if cfg.dropout > 0.0 {
        parts.push(format!("dropout {:.0}%", cfg.dropout * 100.0));
    }
    parts.push(format!("{} η {}", cfg.optimiser.name(), cfg.lr));
    parts.push(format!("batch {}", cfg.batch));
    match cfg.penalty {
        Penalty::None => {}
        Penalty::L1 => parts.push(format!("L1 λ {}", cfg.rate)),
        Penalty::L2 => parts.push(format!("L2 λ {}", cfg.rate)),
    }
    if !cfg.skips.is_empty() {
        parts.push("skip 1→2".to_string());
    }
    if cfg.seed != 1 {
        parts.push(format!("sample {}", cfg.seed));
    }
    if cfg.init_seed != 1 {
        parts.push(format!("weights {}", cfg.init_seed));
    }
    parts.join(" · ")
}

/// The champions of the MNIST page: for each kind of output the best of the candidates of
/// `cargo run --release -p mlqc-engine --example search_champions -- digits` (hidden layers 32,
/// 128, or 128 and 64; ReLU or tanh; the learning rates below) by test loss after 5 epochs on
/// 10,000 images in batches of 32, mean over three sets of starting weights. Lecture 2 has plain
/// gradient descent from Xavier weights only (rates 0.03, 0.1, 0.3: 18 candidates), so each
/// output has two champions: (hidden layers, activation, learning rate) for lecture 2, then
/// with Adam (rates 0.001, 0.003: 12 candidates).
type DenseChampion = (&'static [usize], Activation, f64);
const DIGITS_CHAMPIONS: [(Output, DenseChampion, DenseChampion); 2] = [
    (Output::TenNodes, (&[128], Activation::Relu, 0.3), (&[128], Activation::Relu, 0.003)),
    (Output::OneNode, (&[128, 64], Activation::Relu, 0.1), (&[128, 64], Activation::Tanh, 0.003)),
];

fn digits_champion(output: Output, lecture: u8) -> DenseChampion {
    let row = DIGITS_CHAMPIONS.iter().find(|row| row.0 == output).expect("both outputs have a champion");
    if lecture >= 3 {
        row.2
    } else {
        row.1
    }
}

/// The champion of the Convolution page: (blocks as (filters, window), each with max pooling;
/// width of the dense layer; learning rate). The best of the 16 candidates of
/// `search_champions -- conv` (four sets of blocks, a dense layer of 32 or 128, Adam at 0.001 or
/// 0.003, ReLU, batches of 32) by test loss after 3 epochs on 10,000 images, mean over three
/// sets of starting weights.
const CONV_CHAMPION: (&[(usize, usize)], usize, f64) = (&[(8, 3), (16, 3)], 128, 0.003);

impl Setup {
    pub fn from_hash(kind: Kind, hash: &str) -> (Setup, Ui) {
        let (mut setup, mut ui) = Self::read_hash(kind, hash);
        ui.stop.read_hash(hash);
        // Once more, now that the early-stop setting is in: below lecture 3 there is none to keep.
        setup.sanitise(&mut ui);
        (setup, ui)
    }

    fn read_hash(kind: Kind, hash: &str) -> (Setup, Ui) {
        match kind {
            Kind::Dense => {
                let (cfg, ui) = super::from_hash(hash);
                (Setup::Dense(cfg), ui)
            }
            Kind::Conv => (Setup::Conv(conv_from_hash(hash)), Ui { lecture: 3, ..Ui::default() }),
            Kind::Ising => (Setup::Ising(IsingSetup::from_hash(hash)), Ui { lecture: 3, ..Ui::default() }),
        }
    }

    pub fn to_hash(&self, ui: &Ui) -> String {
        let mut hash = match self {
            Setup::Dense(cfg) => super::to_hash(cfg, ui),
            Setup::Conv(cfg) => conv_to_hash(cfg),
            Setup::Ising(s) => s.to_hash(),
        };
        // Early stopping is the same on every page that has it, and is written the same way.
        if ui.lecture >= 3 {
            for part in ui.stop.hash_parts() {
                hash += if hash.len() > 1 { "&" } else { "" };
                hash += &part;
            }
        }
        hash
    }

    pub fn sanitise(&mut self, ui: &mut Ui) {
        ui.stop.sanitise();
        match self {
            Setup::Dense(cfg) => super::sanitise(cfg, ui),
            Setup::Conv(cfg) => {
                ui.lecture = 3;
                ui.speed = if ui.speed >= 10 { 10 } else { 1 };
                sanitise_conv(cfg);
            }
            Setup::Ising(s) => {
                ui.lecture = 3;
                ui.speed = if ui.speed >= 10 { 10 } else { 1 };
                s.sanitise();
            }
        }
    }

    pub fn build(&self, train_loaded: usize, test_loaded: usize) -> Option<Model> {
        match self {
            Setup::Dense(cfg) => Some(Model::Dense(DigitsTrainer::new(cfg.clone(), train_loaded, test_loaded))),
            Setup::Conv(cfg) => CnnTrainer::new(cfg.clone(), train_loaded, test_loaded).map(Model::Conv),
            // The Ising page builds its network on its own data: `IsingSetup::build`.
            Setup::Ising(_) => None,
        }
    }

    pub fn n_images(&self) -> usize {
        match self {
            Setup::Dense(cfg) => cfg.n_images,
            Setup::Conv(cfg) => cfg.n_images,
            Setup::Ising(_) => 0,
        }
    }

    pub fn wanted_training_images(&self) -> usize {
        split(self.n_images()).0
    }

    /// Set the dials of the network on show to its champion; the data stay as they are. False
    /// where there is nothing to set. Where the numbers come from is said at each table below.
    pub fn champion(&mut self, lecture: u8) -> bool {
        match self {
            Setup::Dense(cfg) => {
                let (hidden, activation, lr) = digits_champion(cfg.output, lecture);
                let d = DigitsConfig::default();
                (cfg.hidden, cfg.activation, cfg.lr, cfg.batch) = (hidden.to_vec(), activation, lr, d.batch);
                (cfg.penalty, cfg.rate, cfg.schedule, cfg.beta1, cfg.beta2) = (Penalty::None, 0.0, d.schedule, d.beta1, d.beta2);
                cfg.skips.clear();
                if lecture >= 3 {
                    (cfg.optimiser, cfg.init) = (Optimiser::Adam, if activation == Activation::Relu { Init::He } else { Init::Xavier });
                }
            }
            Setup::Conv(cfg) => {
                let d = CnnConfig::default();
                cfg.blocks = CONV_CHAMPION.0.iter().map(|(filters, window)| Block { filters: *filters, window: *window, stride: 1, same: false, pool: Pool::Max }).collect();
                (cfg.dense, cfg.lr, cfg.batch, cfg.dropout) = (CONV_CHAMPION.1, CONV_CHAMPION.2, d.batch, 0.0);
                (cfg.activation, cfg.init, cfg.optimiser, cfg.penalty, cfg.rate) = (Activation::Relu, Init::He, Optimiser::Adam, Penalty::None, 0.0);
                (cfg.schedule, cfg.beta1, cfg.beta2) = (d.schedule, d.beta1, d.beta2);
                cfg.skips.clear();
            }
            Setup::Ising(s) => s.champion(),
        }
        true
    }

    /// What the pointer shows on the word "champion".
    pub fn champion_title(&self, lecture: u8) -> String {
        match self {
            Setup::Dense(cfg) => {
                let (hidden, activation, lr) = digits_champion(cfg.output, lecture);
                format!(
                    "The champion for this output: hidden layers {}, {}, learning rate {lr}, {}, batches of 32. The best of {} settings by test loss after 5 epochs on 10,000 images, mean over three sets of starting weights. Click to set the dials to it; the images and the output stay as they are.",
                    hidden.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(", "),
                    activation.name(),
                    if lecture >= 3 { "Adam" } else { "plain gradient descent" },
                    if lecture >= 3 { 12 } else { 18 }
                )
            }
            Setup::Conv(_) => format!(
                "The champion: {}, a dense layer of {}, ReLU, Adam at {}, batches of 32. The best of 16 networks by test loss after 3 epochs on 10,000 images, mean over three sets of starting weights. Click to set the dials to it; the images stay as they are.",
                CONV_CHAMPION.0.iter().map(|(filters, window)| format!("{filters} windows of {window} × {window} with pooling")).collect::<Vec<_>>().join(", then "),
                CONV_CHAMPION.1,
                CONV_CHAMPION.2
            ),
            Setup::Ising(s) => s.champion_title(),
        }
    }

    pub fn seeds(&self) -> (u64, u64) {
        match self {
            Setup::Dense(cfg) => (cfg.seed, cfg.init_seed),
            Setup::Conv(cfg) => (cfg.seed, cfg.init_seed),
            Setup::Ising(s) => (s.seed(), if s.conv { s.cnn.init_seed } else { s.dense.init_seed }),
        }
    }

    pub fn label(&self, lecture: u8) -> String {
        match self {
            Setup::Dense(cfg) => ui::run_label(cfg, lecture),
            Setup::Conv(cfg) => conv_label(cfg),
            Setup::Ising(s) => s.label(),
        }
    }

    pub fn controls(&self, ui: &Ui, train_loaded: usize, ready: bool) -> String {
        match self {
            Setup::Dense(cfg) => ui::controls(cfg, ui, train_loaded, ready),
            Setup::Conv(cfg) => conv_controls(cfg, ui, train_loaded, ready),
            Setup::Ising(s) => s.controls(ui, ready),
        }
    }

    pub fn objective(&self) -> String {
        match self {
            Setup::Dense(cfg) => ui::objective_equation(cfg),
            Setup::Conv(cfg) => {
                // The same loss as the ten-output dense network; only the network before it differs.
                let as_dense = DigitsConfig { output: Output::TenNodes, penalty: cfg.penalty, optimiser: cfg.optimiser, ..DigitsConfig::default() };
                ui::objective_equation(&as_dense)
            }
            Setup::Ising(s) => {
                let (penalty, optimiser) = if s.conv { (s.cnn.penalty, s.cnn.optimiser) } else { (s.dense.penalty, s.dense.optimiser) };
                // The loss of the ten-output network, with two outputs.
                ui::objective_equation(&DigitsConfig { output: Output::TenNodes, penalty, optimiser, classes: 2, ..DigitsConfig::default() })
                    .replace("<mn>9</mn></munderover>", "<mn>1</mn></munderover>")
                    .replace("The ten outputs z of image i", "The two outputs z of configuration i")
                    .replace("its true digit dᵢ", "its phase dᵢ (0 ordered, 1 disordered)")
            }
        }
    }

    /// A button of the Data, Architecture or Optimiser box was pressed.
    pub fn click(&mut self, act: &str, arg: &str) -> Change {
        if let Setup::Ising(s) = self {
            return s.click(act, arg);
        }
        // What both networks have.
        let (n_images, seed, init_seed, optimiser, penalty, rate) = match self {
            Setup::Dense(c) => (&mut c.n_images, &mut c.seed, &mut c.init_seed, &mut c.optimiser, &mut c.penalty, &mut c.rate),
            Setup::Conv(c) => (&mut c.n_images, &mut c.seed, &mut c.init_seed, &mut c.optimiser, &mut c.penalty, &mut c.rate),
            Setup::Ising(_) => unreachable!(),
        };
        match act {
            "size" => {
                *n_images = arg.parse().unwrap_or(*n_images);
                return Change::Rebuild;
            }
            "resample" => {
                *seed += 1;
                return Change::Rebuild;
            }
            "reinit" => {
                *init_seed += 1;
                return Change::Rebuild;
            }
            "optimiser" => {
                let o = Optimiser::from_key(arg).unwrap_or(Optimiser::Sgd);
                let changed = o != *optimiser;
                *optimiser = o;
                return if changed { Change::NewOptimiser } else { Change::Retune };
            }
            "penalty" => {
                *penalty = Penalty::from_key(arg).unwrap_or(Penalty::None);
                if *penalty != Penalty::None && *rate == 0.0 {
                    *rate = 0.001;
                }
                return Change::Retune;
            }
            _ => {}
        }
        match self {
            Setup::Dense(cfg) => match act {
                "layers" => {
                    if arg == "+" && cfg.hidden.len() < ui::MAX_HIDDEN {
                        let width = cfg.hidden.last().copied().unwrap_or(21);
                        cfg.hidden.push(width);
                    } else if arg == "-" {
                        cfg.hidden.pop();
                    }
                    Change::Rebuild
                }
                "output" => match Output::from_key(arg) {
                    Some(o) => {
                        cfg.output = o;
                        Change::Rebuild
                    }
                    None => Change::Unknown,
                },
                "skip" => {
                    toggle_skip(&mut cfg.skips, arg);
                    Change::Rebuild
                }
                _ => Change::Unknown,
            },
            Setup::Conv(cfg) => {
                // "window", "stride", "pad" and "pool" name their block: "1:5".
                let per_block = arg.split_once(':').and_then(|(b, v)| Some((b.parse::<usize>().ok()?, v)));
                match (act, per_block) {
                    ("blocks", _) => {
                        if arg == "+" && cfg.blocks.len() < MAX_BLOCKS {
                            // The LeNet-like second block if it fits what the first leaves, else a small padded one.
                            let lenet = Block { filters: 16, window: 5, stride: 1, same: false, pool: Pool::Max };
                            let small = Block { filters: 8, window: 3, stride: 1, same: true, pool: Pool::None };
                            let first = Block { filters: 6, window: 5, stride: 1, same: false, pool: Pool::Max };
                            let candidate = if cfg.blocks.is_empty() { first } else { lenet };
                            cfg.blocks.push(candidate);
                            if cfg.stages().is_none() {
                                *cfg.blocks.last_mut().unwrap() = small;
                            }
                        } else if arg == "-" {
                            cfg.blocks.pop();
                        }
                        Change::Rebuild
                    }
                    ("window", Some((b, v))) if b < cfg.blocks.len() => {
                        cfg.blocks[b].window = v.parse().unwrap_or(cfg.blocks[b].window);
                        Change::Rebuild
                    }
                    ("stride", Some((b, v))) if b < cfg.blocks.len() => {
                        cfg.blocks[b].stride = v.parse().unwrap_or(1);
                        Change::Rebuild
                    }
                    ("pad", Some((b, v))) if b < cfg.blocks.len() => {
                        cfg.blocks[b].same = v == "1";
                        Change::Rebuild
                    }
                    ("pool", Some((b, v))) if b < cfg.blocks.len() => {
                        cfg.blocks[b].pool = Pool::from_key(v).unwrap_or(Pool::None);
                        Change::Rebuild
                    }
                    ("dropout", _) => {
                        cfg.dropout = arg.parse().unwrap_or(0.0);
                        Change::Retune
                    }
                    ("skip", _) => {
                        toggle_skip(&mut cfg.skips, arg);
                        Change::Rebuild
                    }
                    _ => Change::Unknown,
                }
            }
            Setup::Ising(_) => Change::Unknown,
        }
    }

    /// A menu changed.
    pub fn input(&mut self, act: &str, value: &str) -> Change {
        if let Setup::Ising(s) = self {
            return s.input(act, value);
        }
        let number: f64 = value.parse().unwrap_or(f64::NAN);
        let (batch, lr, rate, activation, init) = match self {
            Setup::Dense(c) => (&mut c.batch, &mut c.lr, &mut c.rate, &mut c.activation, &mut c.init),
            Setup::Conv(c) => (&mut c.batch, &mut c.lr, &mut c.rate, &mut c.activation, &mut c.init),
            Setup::Ising(_) => unreachable!(),
        };
        match act {
            "batch" => {
                *batch = number.max(1.0) as usize;
                return Change::Retune;
            }
            "lr" => {
                *lr = number;
                return Change::Retune;
            }
            "rate" => {
                *rate = number;
                return Change::Retune;
            }
            "act" => {
                *activation = Activation::from_key(value).unwrap_or(*activation);
                return Change::Rebuild;
            }
            "init" => {
                *init = Init::from_key(value).unwrap_or(*init);
                return Change::Rebuild;
            }
            _ => {}
        }
        match self {
            Setup::Dense(cfg) => {
                let Some(layer) = act.strip_prefix("width").and_then(|l| l.parse::<usize>().ok()) else { return Change::Unknown };
                match cfg.hidden.get_mut(layer) {
                    Some(n) => {
                        *n = number.max(1.0) as usize;
                        Change::Rebuild
                    }
                    None => Change::Unknown,
                }
            }
            Setup::Conv(cfg) => {
                if act == "dense" {
                    cfg.dense = number.max(0.0) as usize;
                    return Change::Rebuild;
                }
                let Some(block) = act.strip_prefix("filters").and_then(|b| b.parse::<usize>().ok()) else { return Change::Unknown };
                match cfg.blocks.get_mut(block) {
                    Some(b) => {
                        b.filters = number.max(1.0) as usize;
                        Change::Rebuild
                    }
                    None => Change::Unknown,
                }
            }
            Setup::Ising(_) => Change::Unknown,
        }
    }
}

fn rate_in_force(lr: f64) -> String {
    if lr == 0.0 {
        "0: the schedule has ended, so the run has paused".to_string()
    } else {
        fmt(lr)
    }
}

impl Model {
    /// The dense network, whichever page it is on.
    pub fn dense(&self) -> Option<&DigitsTrainer> {
        match self {
            Model::Dense(t) => Some(t),
            Model::Ising(i) => match &i.model {
                IsingModel::Dense(t) => Some(t),
                IsingModel::Conv(_) => None,
            },
            Model::Conv(_) => None,
        }
    }

    /// The convolutional network, whichever page it is on.
    pub fn conv(&self) -> Option<&CnnTrainer> {
        match self {
            Model::Conv(t) => Some(t),
            Model::Ising(i) => match &i.model {
                IsingModel::Conv(t) => Some(t),
                IsingModel::Dense(_) => None,
            },
            Model::Dense(_) => None,
        }
    }

    pub fn ising(&self) -> Option<&IsingTrainer> {
        match self {
            Model::Ising(i) => Some(i),
            _ => None,
        }
    }

    pub fn sched(&self) -> &Schedule {
        match self {
            Model::Dense(t) => &t.sched,
            Model::Conv(t) => &t.sched,
            Model::Ising(i) => i.sched(),
        }
    }

    /// The curves of the page's second chart, per epoch (training, test): the accuracy.
    pub fn second(&self) -> &Vec<(f64, f64)> {
        &self.sched().accuracy
    }

    /// `ising` is the data of the Ising page; the other pages work on the digits.
    pub fn work(&mut self, train: &Digits, test: &Digits, ising: Option<&IsingData>, budget: usize) -> (usize, bool) {
        match (self, ising) {
            (Model::Dense(t), _) => t.work(train, test, budget),
            (Model::Conv(t), _) => t.work(train, test, budget),
            (Model::Ising(i), Some(data)) => i.work(data, budget),
            (Model::Ising(_), None) => (0, false),
        }
    }

    pub fn reset_net(&mut self) {
        match self {
            Model::Dense(t) => t.reset_net(),
            Model::Conv(t) => t.reset_net(),
            Model::Ising(i) => i.reset_net(),
        }
    }

    pub fn reset_optimiser(&mut self) {
        match self {
            Model::Dense(t) => t.reset_optimiser(),
            Model::Conv(t) => t.reset_optimiser(),
            Model::Ising(i) => i.reset_optimiser(),
        }
    }

    /// Take over the settings that do not need a fresh network (learning rate, batch size, penalty, dropout, optimiser).
    pub fn sync(&mut self, setup: &Setup) {
        match (self, setup) {
            (Model::Dense(t), Setup::Dense(cfg)) => t.cfg = cfg.clone(),
            (Model::Conv(t), Setup::Conv(cfg)) => t.cfg = cfg.clone(),
            (Model::Ising(i), Setup::Ising(s)) => match &mut i.model {
                IsingModel::Dense(t) if !s.conv => t.cfg = s.dense.clone(),
                IsingModel::Conv(t) if s.conv => t.cfg = s.cnn.clone(),
                _ => {}
            },
            _ => {}
        }
    }

    pub fn n_params(&self) -> usize {
        match self {
            Model::Dense(t) => t.net.n_params(),
            Model::Conv(t) => t.net.n_params(),
            Model::Ising(i) => i.n_params(),
        }
    }

    /// A probability per class; or, for the one-node network, its single output on the scale from 0 to 9.
    pub fn answer(&self, input: &[f64]) -> Vec<f64> {
        match self {
            Model::Dense(t) => t.answer(input),
            Model::Conv(t) => t.answer(input),
            Model::Ising(i) => i.answer(input),
        }
    }

    pub fn one_node(&self) -> bool {
        matches!(self, Model::Dense(t) if t.cfg.output == Output::OneNode)
    }

    /// The current value of each term of the objective.
    pub fn objective_values(&self) -> String {
        if let Some(t) = self.dense() {
            let mut html = ui::objective_values(t);
            if let Model::Ising(i) = self {
                html = html.replacen("</dl>", &format!("<dt>learning rate in force</dt><dd>{}</dd></dl>", rate_in_force(i.lr_now())), 1);
            }
            return html;
        }
        let Some(t) = self.conv() else { return String::new() };
        let Some(((train, _), _)) = t.latest() else { return String::new() };
        let what = if matches!(self, Model::Ising(_)) { "configurations" } else { "images" };
        let mut html = format!("<dl><dt>cross-entropy, training {what}</dt><dd>{}</dd>", fmt(train));
        if t.cfg.penalty != Penalty::None {
            let sum = t.net.penalty_sum(t.cfg.penalty);
            let what = if t.cfg.penalty == Penalty::L1 { "Σ |θ|" } else { "Σ θ²" };
            html += &format!(
                "<dt>penalty: λ × {what}</dt><dd>{} × {} = {}</dd><dt>total ℒ</dt><dd>{}</dd>",
                t.cfg.rate,
                fmt(sum),
                fmt(t.cfg.rate * sum),
                fmt(train + t.cfg.rate * sum)
            );
        }
        if t.cfg.dropout > 0.0 {
            html += &format!("<dt>dropout</dt><dd>{:.0}% of the units read by the output layer, in training steps only</dd>", t.cfg.dropout * 100.0);
        }
        if let Model::Ising(i) = self {
            html += &format!("<dt>learning rate in force</dt><dd>{}</dd>", rate_in_force(i.lr_now()));
        }
        html + "</dl>"
    }
}
