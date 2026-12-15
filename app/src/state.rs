//! What the interface remembers besides the training run, and how both are written to the URL.
//! A link restores an exact configuration and seed, so a link is an exercise.

use crate::chart::View;
use crate::stop::{StopSetting, Stopped};
use mlqc_engine::{Activation, Config, Dataset, Feature, Init, Net, Optimiser, Penalty, DOMAIN};

/// The lectures the Plane page has tabs for.
pub const LECTURES: u8 = 3;
pub const MAX_LAYERS: usize = 5;
/// Loss curves that can be kept beside the current run for comparison.
pub const MAX_SAVED: usize = 5;
pub const MAX_NEURONS: usize = 8;
pub const LEARNING_RATES: [f64; 9] = [0.0001, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0];
pub const PENALTY_RATES: [f64; 8] = [0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0];

#[derive(Clone, Debug, PartialEq)]
pub struct Ui {
    /// Lectures 1..=lecture are unlocked.
    pub lecture: u8,
    pub running: bool,
    /// Epochs per animation frame.
    pub speed: u32,
    /// Output drawn as a surface in three dimensions instead of a map.
    pub surface: bool,
    pub discretise: bool,
    pub show_val: bool,
    /// (layer, neuron) whose activation the output panel shows; `None` shows the network output.
    pub selected: Option<(usize, usize)>,
    /// Visible region of the map: x0, x1, y0, y1.
    pub vp: [f64; 4],
    pub azimuth: f64,
    pub elevation: f64,
    pub zoom3: f64,
    /// The view of the loss chart: cropped range and scale.
    pub chart: View,
    /// Early stopping, from lecture 3 on (there is no validation loss to watch before).
    pub stop: StopSetting,
    /// The run was paused by it: after which epoch, and the gain it found. Not part of the address.
    pub stopped: Option<Stopped>,
}

/// The window early stopping starts with on this page, in epochs. An epoch here is a pass
/// through a few hundred points and takes a fraction of a millisecond.
pub const STOP_WINDOW: usize = 200;

impl Ui {
    pub fn early_stop(&self) -> Option<mlqc_engine::EarlyStop> {
        self.stop.rule().filter(|_| self.lecture >= 3)
    }
}

/// The loss curves of a finished or paused run, kept for comparison.
#[derive(Clone, Debug, PartialEq)]
pub struct SavedRun {
    /// Which of the five colours the run wears; it keeps it until it is removed.
    pub slot: usize,
    pub label: String,
    /// (training loss, validation or test loss) per epoch, entry 0 before training.
    pub history: Vec<(f64, f64)>,
    /// (training, test) accuracy per epoch, on the pages that have an accuracy chart.
    pub accuracy: Vec<(f64, f64)>,
    /// The settings of the run, as the address that restores them. Because a run is fixed by its
    /// settings and seeds, restoring them and pressing Run reproduces the kept curve exactly.
    pub link: String,
    /// One more curve of the run, on the pages that have one: on the Ising page the mean
    /// confidence at each temperature.
    pub extra: Vec<f64>,
}

/// A short description of a configuration, listing only what the unlocked lectures can change.
pub fn run_label(cfg: &Config, lecture: u8) -> String {
    let mut parts = vec![cfg.dataset.name().to_string()];
    if cfg.noise > 0.0 {
        parts.push(format!("noise {:.0}%", cfg.noise * 100.0));
    }
    if cfg.seed != 1 {
        parts.push(format!("sample {}", cfg.seed));
    }
    if lecture >= 2 && cfg.init_seed != 1 {
        parts.push(format!("weights {}", cfg.init_seed));
    }
    if lecture >= 3 && cfg.init != Init::Uniform {
        parts.push(format!("{} start", cfg.init.name()));
    }
    if lecture >= 2 {
        let net = if cfg.hidden.is_empty() { "no hidden layer".to_string() } else { cfg.hidden.iter().map(|n| n.to_string()).collect::<Vec<_>>().join("-") };
        parts.push(format!("{net} {}", cfg.activation.name()));
        if cfg.features != vec![Feature::X, Feature::Y] {
            parts.push(format!("{} inputs", cfg.features.len()));
        }
        parts.push(format!("η {}", cfg.lr));
        parts.push(format!("batch {}", cfg.batch));
    }
    if lecture >= 3 {
        parts.push(cfg.optimiser.name().to_string());
        match cfg.penalty {
            Penalty::None => {}
            Penalty::L1 => parts.push(format!("L1 λ {}", cfg.rate)),
            Penalty::L2 => parts.push(format!("L2 λ {}", cfg.rate)),
        }
        if !cfg.skips.is_empty() {
            parts.push(format!("skip {}", skips_text(&cfg.skips, "→", ", ")));
        }
        if cfg.train_frac != 0.5 {
            parts.push(format!("train {:.0}%", cfg.train_frac * 100.0));
        }
    }
    parts.join(" · ")
}

pub fn full_view() -> [f64; 4] {
    [-DOMAIN, DOMAIN, -DOMAIN, DOMAIN]
}

impl Default for Ui {
    fn default() -> Self {
        Ui {
            lecture: 1,
            running: false,
            speed: 1,
            surface: false,
            discretise: false,
            show_val: false,
            selected: None,
            vp: full_view(),
            azimuth: 0.6,
            elevation: 0.55,
            zoom3: 1.0,
            chart: View::default(),
            stop: StopSetting::new(STOP_WINDOW),
            stopped: None,
        }
    }
}

/// Keep a configuration inside what the unlocked lectures have introduced, and inside sane ranges.
pub fn sanitise(cfg: &mut Config, ui: &mut Ui) {
    ui.lecture = ui.lecture.clamp(1, LECTURES);
    cfg.noise = if cfg.noise.is_finite() { cfg.noise.clamp(0.0, 0.5) } else { 0.0 };
    cfg.train_frac = if cfg.train_frac.is_finite() { cfg.train_frac.clamp(0.1, 0.9) } else { 0.5 };
    cfg.batch = cfg.batch.clamp(1, 30);
    if !(cfg.lr.is_finite() && cfg.lr > 0.0 && cfg.lr <= 10.0) {
        cfg.lr = 0.03;
    }
    if !(cfg.rate.is_finite() && cfg.rate >= 0.0 && cfg.rate <= 10.0) {
        cfg.rate = 0.0;
    }
    cfg.hidden.truncate(MAX_LAYERS);
    for n in cfg.hidden.iter_mut() {
        *n = (*n).clamp(1, MAX_NEURONS);
    }
    // Inputs in a fixed order, without repeats.
    let wanted = cfg.features.clone();
    cfg.features = Feature::ALL.iter().copied().filter(|f| wanted.contains(f)).collect();
    if cfg.features.is_empty() {
        cfg.features = vec![Feature::X, Feature::Y];
    }
    if ui.lecture < 2 {
        let d = Config::default();
        if cfg.dataset.is_regression() {
            cfg.dataset = Dataset::Circle;
        }
        cfg.features = d.features;
        cfg.hidden = d.hidden;
        cfg.activation = d.activation;
        cfg.lr = d.lr;
        cfg.batch = d.batch;
        cfg.init_seed = d.init_seed;
        ui.surface = false;
        ui.selected = None;
    }
    if ui.lecture < 3 {
        cfg.penalty = Penalty::None;
        cfg.rate = 0.0;
        cfg.train_frac = 0.5;
        cfg.optimiser = Optimiser::Sgd;
        cfg.skips.clear();
        cfg.init = Init::Uniform;
        ui.discretise = false;
        ui.show_val = false;
        ui.stop = StopSetting::new(STOP_WINDOW);
    }
    if cfg.dataset.is_regression() {
        ui.discretise = false;
    }
    cfg.skips = Net::valid_skips(&cfg.sizes(), &cfg.skips);
    if let Some((layer, neuron)) = ui.selected {
        if layer >= cfg.hidden.len() || neuron >= cfg.hidden[layer] {
            ui.selected = None;
        }
    }
    ui.speed = if ui.speed >= 10 { 10 } else { 1 };
    ui.stop.sanitise();
}

/// The champions of the Plane page: for each data set the best of 18 settings (one, two or three
/// hidden layers of 8 neurons; tanh or ReLU; three learning rates) by validation loss after 300
/// epochs, mean over three sets of starting weights, on 500 points without noise
/// (`cargo run --release -p mlqc-engine --example search_champions -- plane`). Lecture 2 has
/// plain gradient descent only, so each data set has two: (hidden layers, activation, learning
/// rate) with what lecture 2 offers, then with Adam.
type PlaneChampion = (&'static [usize], Activation, f64);
const PLANE_CHAMPIONS: [(Dataset, PlaneChampion, PlaneChampion); 6] = [
    (Dataset::Circle, (&[8, 8], Activation::Relu, 0.1), (&[8, 8, 8], Activation::Tanh, 0.01)),
    (Dataset::Xor, (&[8, 8, 8], Activation::Tanh, 0.3), (&[8, 8, 8], Activation::Tanh, 0.03)),
    (Dataset::Gauss, (&[8, 8], Activation::Relu, 0.3), (&[8, 8, 8], Activation::Relu, 0.03)),
    (Dataset::Spiral, (&[8, 8, 8], Activation::Relu, 0.1), (&[8, 8, 8], Activation::Relu, 0.003)),
    (Dataset::Plane, (&[8], Activation::Tanh, 0.03), (&[8, 8], Activation::Tanh, 0.003)),
    (Dataset::Bumps, (&[8, 8, 8], Activation::Relu, 0.3), (&[8, 8, 8], Activation::Tanh, 0.01)),
];

fn plane_champion(dataset: Dataset, lecture: u8) -> Option<PlaneChampion> {
    let row = PLANE_CHAMPIONS.iter().find(|row| row.0 == dataset)?;
    match lecture {
        0 | 1 => None, // lecture 1 has one fixed network: nothing to tune
        2 => Some(row.1),
        _ => Some(row.2),
    }
}

/// Set the dials to the champion for the data set on show. The data (which set, its noise, its
/// points) stay as they are. False where there is nothing to set.
pub fn champion(cfg: &mut Config, lecture: u8) -> bool {
    let Some((hidden, activation, lr)) = plane_champion(cfg.dataset, lecture) else { return false };
    let d = Config::default();
    (cfg.hidden, cfg.activation, cfg.lr) = (hidden.to_vec(), activation, lr);
    // What the search held fixed is set to what it was held at.
    (cfg.features, cfg.batch, cfg.penalty, cfg.rate) = (d.features, d.batch, Penalty::None, 0.0);
    cfg.skips.clear();
    if lecture >= 3 {
        cfg.optimiser = Optimiser::Adam;
        cfg.init = if activation == Activation::Relu { Init::He } else { Init::Xavier };
    }
    true
}

/// What the pointer shows on the word "champion".
pub fn champion_title(cfg: &Config, lecture: u8) -> String {
    match plane_champion(cfg.dataset, lecture) {
        None => "Lecture 1 has one network and nothing to tune. From lecture 2 on, this word sets the dials to the best of a small search.".to_string(),
        Some((hidden, activation, lr)) => format!(
            "The champion for this data set: hidden layers {}, {}, learning rate {lr}{}. The best of 18 settings by validation loss after 300 epochs, mean over three sets of starting weights, on 500 points without noise. Click to set the dials to it; the data stay as they are.",
            hidden.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(", "),
            activation.name(),
            if lecture >= 3 { ", Adam" } else { ", plain gradient descent" }
        ),
    }
}

pub fn to_hash(cfg: &Config, ui: &Ui) -> String {
    let list = |v: Vec<String>| v.join(",");
    let mut parts = vec![
        format!("lecture={}", ui.lecture),
        format!("data={}", cfg.dataset.key()),
        format!("noise={}", cfg.noise),
        format!("seed={}", cfg.seed),
    ];
    if ui.lecture >= 2 {
        parts.push(format!("net={}", list(cfg.hidden.iter().map(|n| n.to_string()).collect())));
        parts.push(format!("act={}", cfg.activation.key()));
        parts.push(format!("in={}", list(cfg.features.iter().map(|f| f.key().to_string()).collect())));
        parts.push(format!("lr={}", cfg.lr));
        parts.push(format!("batch={}", cfg.batch));
        if cfg.init_seed != 1 {
            parts.push(format!("wseed={}", cfg.init_seed));
        }
        if ui.surface {
            parts.push("view=surface".into());
        }
    }
    if ui.lecture >= 3 {
        parts.push(format!("train={}", cfg.train_frac));
        parts.push(format!("penalty={}", cfg.penalty.key()));
        parts.push(format!("rate={}", cfg.rate));
        parts.push(format!("opt={}", cfg.optimiser.key()));
        if cfg.init != Init::Uniform {
            parts.push(format!("init={}", cfg.init.key()));
        }
        if !cfg.skips.is_empty() {
            parts.push(format!("skip={}", skips_text(&cfg.skips, "-", ",")));
        }
        if ui.show_val {
            parts.push("val=1".into());
        }
        if ui.discretise {
            parts.push("disc=1".into());
        }
        parts.extend(ui.stop.hash_parts());
    }
    format!("#{}", parts.join("&"))
}

pub fn from_hash(hash: &str) -> (Config, Ui) {
    let mut cfg = Config::default();
    let mut ui = Ui::default();
    let mut skip_value = None;
    for pair in hash.trim_start_matches('#').split('&') {
        let Some((key, value)) = pair.split_once('=') else { continue };
        match key {
            "lecture" => ui.lecture = value.parse().unwrap_or(1),
            "data" => cfg.dataset = Dataset::from_key(value).unwrap_or(cfg.dataset),
            "noise" => cfg.noise = value.parse().unwrap_or(0.0),
            "seed" => cfg.seed = value.parse().unwrap_or(1),
            "net" => cfg.hidden = value.split(',').filter_map(|v| v.parse().ok()).collect(),
            "act" => cfg.activation = Activation::from_key(value).unwrap_or(cfg.activation),
            "in" => cfg.features = value.split(',').filter_map(Feature::from_key).collect(),
            "lr" => cfg.lr = value.parse().unwrap_or(cfg.lr),
            "batch" => cfg.batch = value.parse().unwrap_or(cfg.batch),
            "train" => cfg.train_frac = value.parse().unwrap_or(cfg.train_frac),
            "penalty" => cfg.penalty = Penalty::from_key(value).unwrap_or(cfg.penalty),
            "rate" => cfg.rate = value.parse().unwrap_or(cfg.rate),
            "opt" => cfg.optimiser = Optimiser::from_key(value).unwrap_or(cfg.optimiser),
            "skip" => skip_value = Some(value),
            "init" => cfg.init = Init::from_key(value).unwrap_or(cfg.init),
            "wseed" => cfg.init_seed = value.parse().unwrap_or(1),
            "view" => ui.surface = value == "surface",
            "val" => ui.show_val = value == "1",
            "disc" => ui.discretise = value == "1",
            _ => ui.stop.read(key, value),
        }
    }
    // After the loop: which pairs exist depends on the layers, which may come later in the address.
    if let Some(value) = skip_value {
        cfg.skips = parse_skips(value, &cfg.sizes());
    }
    sanitise(&mut cfg, &mut ui);
    (cfg, ui)
}

/// Skip connections as text: layers are shown counted from 1, as on the page.
pub fn skips_text(skips: &[(usize, usize)], arrow: &str, between: &str) -> String {
    skips.iter().map(|(i, j)| format!("{}{arrow}{}", i + 1, j + 1)).collect::<Vec<_>>().join(between)
}

/// The inverse, for the address: "1-2,1-3". The single value "1" is an address from before pairs
/// could be chosen, when the switch meant "every pair of neighbours".
pub fn parse_skips(value: &str, sizes: &[usize]) -> Vec<(usize, usize)> {
    if value == "1" {
        return Net::adjacent_skips(sizes);
    }
    value
        .split(',')
        .filter_map(|pair| {
            let (i, j) = pair.split_once('-')?;
            Some((i.parse::<usize>().ok()?.checked_sub(1)?, j.parse::<usize>().ok()?.checked_sub(1)?))
        })
        .collect()
}

/// A press on the toggle for one pair ("0-2", counted from 0): add the connection or remove it.
pub fn toggle_skip(skips: &mut Vec<(usize, usize)>, arg: &str) {
    let Some((i, j)) = arg.split_once('-') else { return };
    let (Ok(i), Ok(j)) = (i.parse::<usize>(), j.parse::<usize>()) else { return };
    match skips.iter().position(|p| *p == (i, j)) {
        Some(at) => {
            skips.remove(at);
        }
        None => skips.push((i, j)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The champion is something the page's dials can show, for every data set and lecture, and
    /// it leaves the data alone.
    #[test]
    fn the_champion_fits_the_dials() {
        for dataset in Dataset::ALL {
            for lecture in 1..=LECTURES {
                let mut ui = Ui { lecture, ..Ui::default() };
                let mut cfg = Config { dataset, noise: 0.25, seed: 7, features: vec![Feature::X, Feature::SinX], penalty: Penalty::L1, rate: 0.03, ..Config::default() };
                sanitise(&mut cfg, &mut ui);
                let before = cfg.clone();
                let set = champion(&mut cfg, lecture);
                // Lecture 1 offers no network to tune, and its regression sets are not on show.
                assert_eq!(set, lecture >= 2, "{dataset:?}, lecture {lecture}");
                assert!(!champion_title(&cfg, lecture).is_empty());
                if !set {
                    assert_eq!(cfg, before);
                    continue;
                }
                let chosen = cfg.clone();
                sanitise(&mut cfg, &mut ui);
                assert_eq!(cfg, chosen, "{dataset:?}, lecture {lecture}: the page would change the champion");
                assert_eq!((cfg.dataset, cfg.noise, cfg.seed), (before.dataset, before.noise, before.seed));
                assert_eq!((cfg.optimiser == Optimiser::Adam, cfg.penalty), (lecture >= 3, Penalty::None));
                assert!(LEARNING_RATES.contains(&cfg.lr) && cfg.hidden.iter().all(|n| *n <= MAX_NEURONS) && cfg.hidden.len() <= MAX_LAYERS);
                let (from_link, _) = from_hash(&to_hash(&cfg, &ui));
                assert_eq!(from_link, cfg, "{dataset:?}, lecture {lecture}: the address loses the champion");
            }
        }
    }

    #[test]
    fn a_link_restores_the_configuration() {
        let mut cfg = Config {
            dataset: Dataset::Spiral,
            noise: 0.25,
            seed: 42,
            hidden: vec![6, 6, 6],
            activation: Activation::Relu,
            features: vec![Feature::X, Feature::Y, Feature::SinX],
            lr: 0.01,
            batch: 7,
            train_frac: 0.7,
            penalty: Penalty::L1,
            rate: 0.003,
            optimiser: Optimiser::AdamW,
            skips: vec![(0, 2), (1, 2)],
            init: Init::He,
            init_seed: 9,
            ..Config::default()
        };
        let mut ui = Ui { lecture: 3, show_val: true, surface: true, ..Ui::default() };
        sanitise(&mut cfg, &mut ui);
        let (cfg2, ui2) = from_hash(&to_hash(&cfg, &ui));
        assert_eq!(cfg, cfg2);
        assert_eq!(ui, ui2);
    }

    #[test]
    fn an_earlier_lecture_hides_what_came_later() {
        let (cfg, ui) = from_hash("#lecture=1&data=plane&net=8,8,8&penalty=l1&rate=0.1&in=x,sinx&view=surface&opt=adam&skip=1");
        assert_eq!(ui.lecture, 1);
        assert!(!cfg.dataset.is_regression());
        assert_eq!(cfg.hidden, Config::default().hidden);
        assert_eq!(cfg.penalty, Penalty::None);
        assert_eq!(cfg.optimiser, Optimiser::Sgd);
        assert!(cfg.skips.is_empty());
        assert_eq!(cfg.features, vec![Feature::X, Feature::Y]);
        assert!(!ui.surface);
    }

    #[test]
    fn skip_connections_in_the_address() {
        // Pairs, counted from 1; only pairs of equal width survive.
        let (cfg, _) = from_hash("#lecture=3&skip=1-3,2-3,1-2&net=4,5,4");
        assert_eq!(cfg.skips, vec![(0, 2)]);
        // The order of the keys does not matter.
        let (cfg, _) = from_hash("#lecture=3&net=4,4,4&skip=3-1,1-3,2-3,9-9,x");
        assert_eq!(cfg.skips, vec![(0, 2), (1, 2)]);
        // An address from before pairs existed: "1" meant every pair of neighbours.
        let (cfg, _) = from_hash("#lecture=3&skip=1&net=4,4,2,2");
        assert_eq!(cfg.skips, vec![(0, 1), (2, 3)]);
        // Changing a width drops the connections it breaks.
        let (mut cfg, mut ui) = from_hash("#lecture=3&net=4,4,4&skip=1-2,2-3");
        cfg.hidden[1] = 7;
        sanitise(&mut cfg, &mut ui);
        assert!(cfg.skips.is_empty());
        let mut skips = vec![(0, 1)];
        toggle_skip(&mut skips, "0-2");
        toggle_skip(&mut skips, "0-1");
        toggle_skip(&mut skips, "junk");
        assert_eq!(skips, vec![(0, 2)]);
    }

    #[test]
    fn nonsense_in_the_link_is_ignored() {
        let (cfg, ui) = from_hash("#lecture=99&noise=abc&net=0,500&batch=0&lr=-1&in=&junk");
        assert_eq!(ui.lecture, LECTURES);
        assert_eq!(cfg.noise, 0.0);
        assert_eq!(cfg.hidden, vec![1, MAX_NEURONS]);
        assert_eq!(cfg.batch, 1);
        assert_eq!(cfg.lr, 0.03);
        assert_eq!(cfg.features, vec![Feature::X, Feature::Y]);
    }

    /// Stress: thousands of links built from valid keys with hostile values, truncated at random.
    /// Whatever the link, the result must be a configuration the engine accepts and can train.
    #[test]
    fn early_stopping_belongs_to_lecture_three() {
        let (cfg, ui) = from_hash("#lecture=3&stop=off&stopwin=500&stoptol=0.05");
        assert_eq!((ui.stop.on, ui.stop.window, ui.stop.tolerance, ui.early_stop()), (false, 500, 0.05, None));
        assert_eq!(from_hash(&to_hash(&cfg, &ui)), (cfg, ui));
        let (cfg, ui) = from_hash("#lecture=3");
        assert_eq!(ui.early_stop(), Some(mlqc_engine::EarlyStop { window: STOP_WINDOW, tolerance: 0.01 }));
        assert!(!to_hash(&cfg, &ui).contains("stop"));
        // Before lecture 3 there is no validation loss to watch: no rule, and nothing kept from the address.
        let (_, ui) = from_hash("#lecture=2&stop=off&stopwin=500");
        assert_eq!((ui.early_stop(), ui.stop), (None, StopSetting::new(STOP_WINDOW)));
    }

    #[test]
    fn hostile_links_always_give_a_trainable_configuration() {
        use mlqc_engine::{Rng, Trainer};
        let keys = ["lecture", "data", "noise", "seed", "net", "act", "in", "lr", "batch", "train", "penalty", "rate", "opt", "skip", "init", "wseed", "view", "val", "disc", "stop", "stopwin", "stoptol", "x"];
        let values = [
            "", "0", "1", "3", "-1", "99999999999999999999", "1e308", "-1e308", "NaN", "inf", "-inf", "0.5", "circle", "bumps", "tanh", "relu", "adam", "off", "on", "50",
            "adamw", "l1", "l2", "xavier", "he", "zero", "x,y", "x,x,x,siny", ",,,", "8,8,8,8,8,8,8,8,8", "0,0", "surface", "=", "&", "#", "é∑", "4,2", "1,1,1,1,1", "0.0001", "3",
        ];
        let mut rng = Rng::new(99);
        let pick = |rng: &mut Rng, n: usize| (rng.uniform() * n as f64) as usize % n;
        for i in 0..4000 {
            let mut hash = String::from("#");
            for _ in 0..pick(&mut rng, 14) {
                hash.push_str(keys[pick(&mut rng, keys.len())]);
                hash.push('=');
                hash.push_str(values[pick(&mut rng, values.len())]);
                hash.push('&');
            }
            let cut = pick(&mut rng, hash.len() + 1);
            let hash: String = hash.chars().take(cut.max(1)).collect();
            let (cfg, ui) = from_hash(&hash);
            assert!((1..=LECTURES).contains(&ui.lecture), "{hash}");
            assert!(cfg.hidden.len() <= MAX_LAYERS && cfg.hidden.iter().all(|n| (1..=MAX_NEURONS).contains(n)), "{hash}");
            assert!(!cfg.features.is_empty() && cfg.lr > 0.0 && cfg.batch >= 1, "{hash}");
            // Parsing its own output changes nothing.
            let again = from_hash(&to_hash(&cfg, &ui));
            assert_eq!((cfg.clone(), ui.clone()), again, "{hash}");
            if i % 8 == 0 {
                let mut t = Trainer::new(cfg);
                t.step_epoch();
                t.step_epoch();
                assert_eq!(t.history.len(), 3, "{hash}");
            }
        }
    }
}
