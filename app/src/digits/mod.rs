//! The two pages on handwritten digits (MNIST): Digits, with the dense network of lecture 2, and
//! Convolution, with the convolutional network of lecture 3. They are one page object with two
//! networks behind it (`setup.rs`): the controls, the charts, the kept runs, the confusion matrix,
//! the grid of test images and the pad are the same code on both.
//!
//! The data arrive as eight files fetched one after the other (labels, test images, six files of
//! training images). A page is usable as soon as the first file of training images is in; the
//! larger sample sizes unlock as the rest arrive.

mod conv_draw;
pub(crate) mod draw;
mod ising;
mod setup;
mod ui;

use crate::chart::{self, Chart, Curve, View};
use crate::draw::Theme;
use crate::state::{SavedRun, MAX_SAVED};
use crate::stop::{StopSetting, Stopped};
use crate::{dom, download, fetch_bytes, set_cursor, set_dragging, Drag, Page};
use conv_draw::LayerHit;
use draw::{TraceHit, GRID_PAGE};
use mlqc_engine::digits::{pool, PIXELS, SHARD};
use mlqc_engine::ising::{temperature, Generator, IsingData, Lattice, N_TEMPS};
use mlqc_engine::{Activation, Digits, DigitsConfig, Init, Net, Optimiser, Output, Penalty, Rng};
pub use setup::Kind;
use setup::{Change, Model, Setup};
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use web_sys::HtmlElement;

/// Which test images the grid shows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Filter {
    All,
    Mistakes,
    /// (predicted digit, true digit): a cell of the confusion matrix.
    Cell(usize, usize),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Ui {
    pub lecture: u8,
    pub running: bool,
    pub speed: u32,
    /// Pause when this many epochs are done (the Epoch button).
    pub pause_at: Option<usize>,
    pub loss: View,
    pub acc: View,
    /// The pad holds a digit drawn by hand instead of a test image.
    pub drawn: bool,
    /// The test image on the pad, as a position among the run's test images.
    pub selected: usize,
    pub page: usize,
    pub filter: Filter,
    /// Early stopping, from lecture 3 on.
    pub stop: StopSetting,
    /// The run was paused by it: after which epoch, and the gain it found. Not part of the address.
    pub stopped: Option<Stopped>,
}

/// The window early stopping starts with on the pages that read images: ten passes through them.
pub const STOP_WINDOW: usize = 10;

impl Default for Ui {
    fn default() -> Self {
        Ui {
            lecture: 2,
            running: false,
            speed: 1,
            pause_at: None,
            loss: View::default(),
            acc: View::default(),
            drawn: false,
            selected: 0,
            page: 0,
            filter: Filter::All,
            stop: StopSetting::new(STOP_WINDOW),
            stopped: None,
        }
    }
}

impl Ui {
    /// The early-stop rule in force: none before lecture 3, where it is introduced.
    pub fn early_stop(&self) -> Option<mlqc_engine::EarlyStop> {
        self.stop.rule().filter(|_| self.lecture >= 3)
    }

    /// What early stopping adds to the Training box.
    pub fn stop_controls(&self) -> String {
        if self.lecture >= 3 {
            self.stop.controls(self.stopped, "test")
        } else {
            String::new()
        }
    }
}

/// Keep a dense configuration inside what the unlocked lectures have introduced and the page offers.
pub fn sanitise(cfg: &mut DigitsConfig, ui: &mut Ui) {
    let nearest = |v: usize, options: &[usize]| *options.iter().min_by_key(|o| o.abs_diff(v)).unwrap();
    ui.lecture = ui.lecture.clamp(2, 3);
    cfg.n_images = nearest(cfg.n_images, &ui::SIZES);
    cfg.batch = nearest(cfg.batch, &ui::BATCHES);
    cfg.hidden.truncate(ui::MAX_HIDDEN);
    for n in cfg.hidden.iter_mut() {
        *n = nearest(*n, &ui::WIDTHS);
    }
    if !(cfg.lr.is_finite() && cfg.lr > 0.0 && cfg.lr <= 10.0) {
        cfg.lr = 0.1;
    }
    if !(cfg.rate.is_finite() && cfg.rate >= 0.0 && cfg.rate <= 10.0) {
        cfg.rate = 0.0;
    }
    if ui.lecture < 3 {
        cfg.optimiser = Optimiser::Sgd;
        cfg.penalty = Penalty::None;
        cfg.rate = 0.0;
        cfg.skips.clear();
        cfg.init = Init::Xavier;
        ui.stop = StopSetting::new(STOP_WINDOW);
    }
    cfg.skips = Net::valid_skips(&cfg.sizes(), &cfg.skips);
    ui.speed = if ui.speed >= 10 { 10 } else { 1 };
}

pub fn to_hash(cfg: &DigitsConfig, ui: &Ui) -> String {
    let mut parts = vec![
        format!("lecture={}", ui.lecture),
        format!("n={}", cfg.n_images),
        format!("seed={}", cfg.seed),
        format!("net={}", cfg.hidden.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(",")),
        format!("act={}", cfg.activation.key()),
        format!("out={}", cfg.output.key()),
        format!("lr={}", cfg.lr),
        format!("batch={}", cfg.batch),
    ];
    if cfg.init_seed != 1 {
        parts.push(format!("wseed={}", cfg.init_seed));
    }
    if ui.lecture >= 3 {
        parts.push(format!("opt={}", cfg.optimiser.key()));
        parts.push(format!("penalty={}", cfg.penalty.key()));
        parts.push(format!("rate={}", cfg.rate));
        parts.push(format!("init={}", cfg.init.key()));
        if !cfg.skips.is_empty() {
            parts.push(format!("skip={}", crate::state::skips_text(&cfg.skips, "-", ",")));
        }
    }
    format!("#{}", parts.join("&"))
}

pub fn from_hash(hash: &str) -> (DigitsConfig, Ui) {
    let mut cfg = DigitsConfig::default();
    let mut ui = Ui::default();
    let mut skip_value = None;
    for pair in hash.trim_start_matches('#').split('&') {
        let Some((key, value)) = pair.split_once('=') else { continue };
        match key {
            "lecture" => ui.lecture = value.parse().unwrap_or(2),
            "n" => cfg.n_images = value.parse().unwrap_or(cfg.n_images),
            "seed" => cfg.seed = value.parse().unwrap_or(1),
            "wseed" => cfg.init_seed = value.parse().unwrap_or(1),
            "net" => cfg.hidden = value.split(',').filter_map(|v| v.parse().ok()).collect(),
            "act" => cfg.activation = Activation::from_key(value).unwrap_or(cfg.activation),
            "out" => cfg.output = Output::from_key(value).unwrap_or(cfg.output),
            "lr" => cfg.lr = value.parse().unwrap_or(cfg.lr),
            "batch" => cfg.batch = value.parse().unwrap_or(cfg.batch),
            "opt" => cfg.optimiser = Optimiser::from_key(value).unwrap_or(cfg.optimiser),
            "penalty" => cfg.penalty = Penalty::from_key(value).unwrap_or(cfg.penalty),
            "rate" => cfg.rate = value.parse().unwrap_or(cfg.rate),
            "init" => cfg.init = Init::from_key(value).unwrap_or(cfg.init),
            "skip" => skip_value = Some(value),
            _ => {}
        }
    }
    // The widths are settled first: which pairs of layers can be joined depends on them.
    sanitise(&mut cfg, &mut ui);
    if let Some(value) = skip_value {
        cfg.skips = crate::state::parse_skips(value, &cfg.sizes());
        sanitise(&mut cfg, &mut ui);
    }
    (cfg, ui)
}

/// The files of the data set, in the order they are fetched.
const FILES: [(&str, &str); 8] = [
    ("labels", "data/mnist-labels.bin"),
    ("test", "data/mnist-test.bin"),
    ("train0", "data/mnist-train-0.bin"),
    ("train1", "data/mnist-train-1.bin"),
    ("train2", "data/mnist-train-2.bin"),
    ("train3", "data/mnist-train-3.bin"),
    ("train4", "data/mnist-train-4.bin"),
    ("train5", "data/mnist-train-5.bin"),
];

pub struct App {
    kind: Kind,
    setup: Setup,
    ui: Ui,
    model: Option<Model>,
    train: Digits,
    test: Digits,
    labels: Vec<u8>,
    files_loaded: usize,
    /// A file has been asked for and has not arrived yet.
    fetching: bool,
    error: Option<String>,
    saved: Vec<SavedRun>,
    dirty: bool,
    drag: Option<Drag>,
    hover_loss: Option<f64>,
    hover_acc: Option<f64>,
    hover_trace: Option<TraceHit>,
    hover_layer: Option<LayerHit>,
    hover_conf: Option<(usize, usize)>,
    hover_grid: Option<usize>,
    /// Convolution page: the cell of the first block that the movable window on the image produces,
    /// and which map of each stack is at the front.
    window: (usize, usize),
    fronts: Vec<usize>,
    /// The digit drawn by hand, as painted (it is centred before the network sees it).
    pad: Vec<f64>,
    /// Images processed per millisecond, measured on this machine as the run goes (for display).
    rate: f64,
    /// Images to process in the next frame; raised or lowered to keep a frame near its time budget.
    budget: f64,
    /// Work done and time spent since the rate was last worked out.
    tally_images: f64,
    tally_ms: f64,
    hash_dirty: bool,
    frames_since_hash: u32,
    last_hash: String,
    // --- The Ising page only.
    /// The configurations, once sampled; the sampler while it is at work; how many sweeps it
    /// gets per frame.
    ising: Option<IsingData>,
    generator: Option<Generator>,
    sweep_budget: f64,
    /// Mean |m| per temperature of the data set, for its chart.
    mag_curve: Vec<(f64, f64)>,
    /// The lattice of the live sampler, its random numbers, and its temperature on the grid.
    live: Option<(Lattice, Rng)>,
    live_t: usize,
    hover_scan: Option<usize>,
    hover_mag: Option<usize>,
    /// A band edge being dragged on the confidence chart: (which, where it would land).
    band_drag: Option<(usize, usize)>,
    /// The confidence chart plots the probability of "disordered" instead.
    scan_probability: bool,
    /// The controls are out of date but were in use when that happened; rewrite them when free.
    chrome_late: bool,
    /// Early stopping's running view of the test loss.
    monitor: mlqc_engine::stop::Monitor,
}

fn now() -> f64 {
    dom::window().performance().map_or(0.0, |p| p.now())
}

impl App {
    pub fn new(kind: Kind, hash: &str) -> App {
        let (setup, ui) = Setup::from_hash(kind, hash);
        App {
            kind,
            setup,
            ui,
            model: None,
            train: Digits::default(),
            test: Digits::default(),
            labels: Vec::new(),
            files_loaded: 0,
            fetching: false,
            error: None,
            saved: Vec::new(),
            dirty: true,
            drag: None,
            hover_loss: None,
            hover_acc: None,
            hover_trace: None,
            hover_layer: None,
            hover_conf: None,
            hover_grid: None,
            window: (10, 10),
            fronts: Vec::new(),
            pad: vec![0.0; PIXELS],
            rate: 0.0,
            budget: 64.0,
            tally_images: 0.0,
            tally_ms: 0.0,
            hash_dirty: true,
            frames_since_hash: 1000,
            last_hash: String::new(),
            ising: None,
            generator: None,
            sweep_budget: 200.0,
            mag_curve: Vec::new(),
            live: None,
            live_t: 26,
            hover_scan: None,
            hover_mag: None,
            band_drag: None,
            scan_probability: false,
            chrome_late: false,
            monitor: Default::default(),
        }
    }

    /// The Ising page: build the network on the sampled configurations, or start sampling if
    /// the lattice, the number of configurations or the seed has changed.
    fn rebuild_ising(&mut self) {
        let Setup::Ising(s) = &self.setup else { return };
        let spec = s.spec();
        self.ui.running = false;
        self.ui.pause_at = None;
        self.ui.stopped = None;
        self.monitor = Default::default();
        if self.ising.as_ref().map(|d| d.spec) != Some(spec) {
            self.ising = None;
            self.model = None;
            self.mag_curve.clear();
            if self.generator.as_ref().map(|g| g.spec()) != Some(spec) {
                self.generator = Some(Generator::new(spec));
            }
            self.dirty = true;
            return;
        }
        let data = self.ising.as_mut().expect("checked above");
        self.model = s.build(data).map(Model::Ising);
        // The grid and the pad read the configurations with the labels of this band.
        self.test = data.configs.clone();
        if self.live.as_ref().map(|(lat, _)| lat.l) != Some(spec.l) {
            let mut rng = Rng::new(spec.seed ^ 0x11FE);
            self.live = Some((Lattice::random(spec.l, &mut rng), rng));
        }
        self.ui.loss.reset();
        self.ui.acc.reset();
        self.ui.selected = 0;
        self.ui.page = 0;
        self.ui.filter = Filter::All;
        self.hover_trace = None;
        self.hover_layer = None;
        self.budget = 64.0;
        self.dirty = true;
    }

    /// The temperature (as a position on the grid) of the configuration on show.
    fn shown_temperature(&self) -> usize {
        if self.ui.drawn {
            return self.live_t;
        }
        let at = self.model.as_ref().and_then(|m| m.sched().test_idx.get(self.ui.selected).copied());
        match (at, &self.ising) {
            (Some(i), Some(d)) => d.temp_of[i as usize] as usize,
            _ => 0,
        }
    }

    // ---------------------------------------------------------------- the run

    /// A fresh run from the current configuration, on the images loaded so far. If the address
    /// asks for more images than have arrived, the run starts on what there is and `arrived`
    /// restarts it when the rest is in.
    fn rebuild(&mut self) {
        self.setup.sanitise(&mut self.ui);
        // A larger sample may need files that were not fetched when the page opened.
        self.fetch_next();
        if self.kind == Kind::Ising {
            return self.rebuild_ising();
        }
        if self.train.is_empty() || self.test.is_empty() {
            return;
        }
        self.model = self.setup.build(self.train.len(), self.test.len());
        self.ui.running = false;
        self.ui.pause_at = None;
        self.ui.stopped = None;
        self.monitor = Default::default();
        self.ui.loss.reset();
        self.ui.acc.reset();
        self.ui.selected = 0;
        self.ui.page = 0;
        self.ui.filter = Filter::All;
        self.hover_trace = None;
        self.hover_layer = None;
        self.budget = 64.0;
        self.dirty = true;
    }

    /// Apply what a change of setting asks for.
    fn apply(&mut self, change: Change) {
        match change {
            Change::Unknown => {}
            Change::Rebuild => self.rebuild(),
            Change::Retune | Change::NewOptimiser => {
                self.setup.sanitise(&mut self.ui);
                if let Some(m) = self.model.as_mut() {
                    m.sync(&self.setup);
                    if change == Change::NewOptimiser {
                        // Adam's running means belong to the optimiser that built them.
                        m.reset_optimiser();
                    }
                }
                self.dirty = true;
            }
        }
    }

    /// The image on the pad as the network sees it, and its label if it has one.
    fn current(&self) -> Option<(Vec<f64>, Option<u8>)> {
        if self.ui.drawn {
            if self.kind == Kind::Ising {
                // The live lattice, as the ±1 the network reads.
                return self.live.as_ref().map(|(lat, _)| (lat.spins.iter().map(|s| *s as f64).collect(), None));
            }
            return Some((draw::centred(&self.pad), None));
        }
        let s = self.model.as_ref()?.sched();
        let i = *s.test_idx.get(self.ui.selected)? as usize;
        Some((self.test.input(i), Some(self.test.label(i))))
    }

    /// Positions (among the run's test images) of the images the grid's filter lets through.
    fn matching(&self) -> Vec<usize> {
        let Some(s) = self.model.as_ref().map(|m| m.sched()) else { return Vec::new() };
        (0..s.test_idx.len())
            .filter(|pos| {
                let truth = self.test.label(s.test_idx[*pos] as usize) as usize;
                let said = s.test_pred[*pos];
                match self.ui.filter {
                    Filter::All => true,
                    Filter::Mistakes => said != u8::MAX && said as usize != truth,
                    Filter::Cell(p, tr) => said as usize == p && truth == tr,
                }
            })
            .collect()
    }

    fn keep_run(&mut self) {
        let Some(s) = self.model.as_ref().map(|m| m.sched()) else { return };
        if self.ui.running || s.epoch == 0 || self.saved.len() >= MAX_SAVED {
            return;
        }
        let Some(slot) = (0..MAX_SAVED).find(|k| self.saved.iter().all(|r| r.slot != *k)) else { return };
        self.saved.push(SavedRun {
            slot,
            label: self.setup.label(self.ui.lecture),
            history: s.loss.clone(),
            accuracy: self.model.as_ref().map_or_else(|| s.accuracy.clone(), |m| m.second().clone()),
            link: self.setup.to_hash(&self.ui),
            extra: self.model.as_ref().and_then(|m| m.ising()).map_or(Vec::new(), |i| i.scan.iter().map(|p| p.confidence).collect()),
        });
        self.saved.sort_by_key(|r| r.slot);
    }

    fn csv(&self) -> String {
        let empty: Vec<(f64, f64)> = Vec::new();
        let (loss, acc) = self.model.as_ref().map_or((&empty, &empty), |m| (&m.sched().loss, m.second()));
        let second = ["training accuracy", "test accuracy"];
        let mut runs: Vec<(String, &[(f64, f64)], &[(f64, f64)])> = vec![(format!("current: {}", self.setup.label(self.ui.lecture)), loss, acc)];
        runs.extend(self.saved.iter().map(|r| (format!("kept {}: {}", r.slot + 1, r.label), r.history.as_slice(), r.accuracy.as_slice())));
        let quote = |s: &str| format!("\"{}\"", s.replace('"', "\"\""));
        let mut out = String::from("epoch");
        for (name, _, _) in &runs {
            for what in ["training loss", "test loss", second[0], second[1]] {
                out += &format!(",{}", quote(&format!("{name} | {what}")));
            }
        }
        out.push('\n');
        let rows = runs.iter().map(|(_, l, _)| l.len()).max().unwrap_or(0);
        for e in 0..rows {
            out += &e.to_string();
            for (_, l, a) in &runs {
                match (l.get(e), a.get(e)) {
                    (Some((tl, vl)), Some((ta, va))) => out += &format!(",{tl},{vl},{ta},{va}"),
                    _ => out += ",,,,",
                }
            }
            out.push('\n');
        }
        out
    }

    // ---------------------------------------------------------------- actions

    fn click(&mut self, act: &str, arg: &str) {
        let ready = self.model.is_some() && !self.waiting();
        match act {
            "lecture" => {
                self.ui.lecture = arg.parse().unwrap_or(2);
                self.rebuild();
            }
            "run" if ready => {
                // Carrying on a run that early stopping paused: the rule watches afresh from here.
                if self.ui.stopped.is_some() {
                    self.monitor.rearm();
                }
                self.ui.running = !self.ui.running;
                self.ui.pause_at = None;
                self.ui.stopped = None;
            }
            // After an early stop: switch it off and carry on. Switched on again unchanged, it
            // stops again as soon as an epoch ends.
            "continue" if ready => {
                self.ui.stop.on = false;
                self.ui.stopped = None;
                self.ui.running = true;
                self.ui.pause_at = None;
            }
            "stop" => {
                self.ui.stop.act(act, arg);
                self.ui.stopped = None;
            }
            "step" if ready => {
                self.ui.running = true;
                self.ui.pause_at = self.model.as_ref().map(|m| m.sched().epoch + 1);
                self.ui.stopped = None;
            }
            "reset" if ready => {
                self.ui.running = false;
                self.ui.pause_at = None;
                self.ui.stopped = None;
                self.monitor = Default::default();
                if let Some(m) = self.model.as_mut() {
                    m.reset_net();
                }
                self.ui.loss.reset();
                self.ui.acc.reset();
            }
            "speed" => self.ui.speed = arg.parse().unwrap_or(1),
            "keep" => self.keep_run(),
            "forget" => {
                let slot: usize = arg.parse().unwrap_or(usize::MAX);
                self.saved.retain(|r| r.slot != slot);
            }
            "forgetall" => self.saved.clear(),
            "restore" => {
                let Some(link) = self.saved.iter().find(|r| r.slot.to_string() == arg).map(|r| r.link.clone()) else { return };
                let (kept, kept_ui) = Setup::from_hash(self.kind, &link);
                // Never go back a lecture: nothing the student has unlocked is hidden again.
                self.ui.lecture = self.ui.lecture.max(kept_ui.lecture);
                // Where the kept run ended may be where early stopping ended it.
                self.ui.stop = kept_ui.stop;
                self.setup = kept;
                self.rebuild();
            }
            // A chart of an accuracy has no log scale.
            "logloss" if arg == "acc" => self.ui.acc.log = false,
            "logloss" => self.ui.loss.log = !self.ui.loss.log,
            "resetview" => {
                if arg == "acc" {
                    self.ui.acc.reset();
                } else {
                    self.ui.loss.reset();
                }
            }
            "mode" => {
                self.ui.drawn = arg == "draw";
            }
            "scanmode" => self.scan_probability = arg == "probability",
            "clearpad" => self.pad = vec![0.0; PIXELS],
            "filter" => {
                self.ui.filter = if arg == "mistakes" { Filter::Mistakes } else { Filter::All };
                self.ui.page = 0;
            }
            "page" => {
                let pages = self.matching().len().div_ceil(GRID_PAGE);
                self.ui.page = if arg == "+" { (self.ui.page + 1).min(pages.saturating_sub(1)) } else { self.ui.page.saturating_sub(1) };
            }
            "csv" => {
                let name = match self.kind {
                    Kind::Dense => "mlqc-digits-curves.csv",
                    Kind::Conv => "mlqc-convolution-curves.csv",
                    Kind::Ising => "mlqc-ising-curves.csv",
                };
                download(name, "text/csv", &self.csv());
                return;
            }
            "pdf" => {
                let _ = dom::window().print();
                return;
            }
            "box" => {} // another box of controls was opened: `lib.rs` has noted which
            // The word at the end of the footer: the dials go to the champion of the network on show.
            "champion" => {
                if !self.setup.champion(self.ui.lecture) {
                    return;
                }
                self.rebuild();
            }
            _ => match self.setup.click(act, arg) {
                Change::Unknown => return,
                change => self.apply(change),
            },
        }
        self.dirty = true;
        self.render_chrome();
        self.hash_dirty = true;
    }

    fn input(&mut self, act: &str, value: &str) {
        if act == "livet" {
            // The slider of the live sampler: not a setting of the run, and its markup stays as it is.
            self.live_t = value.parse::<usize>().unwrap_or(self.live_t).min(N_TEMPS - 1);
            self.dirty = true;
            return;
        }
        dom::forget("controls"); // the control itself has just changed what the page shows
        if self.ui.stop.act(act, value) {
            self.ui.stopped = None;
            self.render_chrome();
            self.hash_dirty = true;
            return;
        }
        match self.setup.input(act, value) {
            Change::Unknown => return,
            change => self.apply(change),
        }
        // A menu changes what else can be chosen (the cost read-out, the choices that still fit).
        self.render_chrome();
        self.hash_dirty = true;
    }

    fn load_hash(&mut self, hash: &str) {
        if hash == self.setup.to_hash(&self.ui) || hash == self.last_hash {
            return;
        }
        let (setup, ui) = Setup::from_hash(self.kind, hash);
        self.setup = setup;
        self.ui = ui;
        self.rebuild();
        self.render_chrome();
    }

    fn flush_hash(&mut self) {
        self.frames_since_hash = self.frames_since_hash.saturating_add(1);
        if !self.hash_dirty || self.frames_since_hash < 20 {
            return;
        }
        self.hash_dirty = false;
        let hash = self.setup.to_hash(&self.ui);
        if hash != self.last_hash {
            if let Ok(history) = dom::window().history() {
                let _ = history.replace_state_with_url(&JsValue::NULL, "", Some(&hash));
            }
            self.last_hash = hash;
            self.frames_since_hash = 0;
        }
    }

    // ---------------------------------------------------------------- charts

    fn chart<'a>(&'a self, which: &'a str, th: &'a Theme) -> Chart<'a> {
        let acc = which == "acc";
        let mut curves: Vec<Curve> = self
            .saved
            .iter()
            .map(|r| Curve { name: &r.label, colour: &th.runs[r.slot % th.runs.len()], history: if acc { &r.accuracy } else { &r.history } })
            .collect();
        if let Some(m) = self.model.as_ref() {
            curves.push(Curve { name: "this run", colour: &th.fg, history: if acc { m.second() } else { &m.sched().loss } });
        }
        let chart = Chart {
            canvas: which,
            curves,
            view: if acc { &self.ui.acc } else { &self.ui.loss },
            both: true,
            first: "training",
            second: "test",
            fixed: if acc { Some((0.0, 1.02)) } else { None },
            percent: acc,
            y_label: match acc {
                true => "accuracy",
                // The dense network on the digits can be given one output and a squared error.
                false if self.model.as_ref().and_then(|m| m.dense()).is_some_and(|t| t.cfg.output == Output::OneNode) => "mean squared error",
                false => "cross-entropy",
            },
        };
        chart
    }

    fn chart_geom(&self, which: &str, w: f64, h: f64) -> chart::Geom {
        let th = Theme::read();
        self.chart(which, &th).geom(w, h)
    }

    fn view_mut(&mut self, which: &str) -> &mut View {
        if which == "acc" {
            &mut self.ui.acc
        } else {
            &mut self.ui.loss
        }
    }

    // ---------------------------------------------------------------- pointer

    fn pointer(&mut self, canvas: &'static str, kind: &str, x: f64, y: f64) {
        match kind {
            "pointerdown" => {
                self.drag = Some(Drag { canvas, start: (x, y), last: (x, y), travelled: 0.0 });
                set_dragging(canvas, true);
                if canvas == "pad" {
                    self.paint(x, y);
                }
                if canvas == "trace" {
                    self.move_window(x, y);
                }
                if canvas == "scan" {
                    if let (Setup::Ising(s), Some((w, h))) = (&self.setup, crate::draw::size("scan")) {
                        self.band_drag = ising::band_edge_at(w, h, s.band, x).map(|edge| (edge, if edge == 0 { s.band.0 } else { s.band.1 }));
                    }
                }
            }
            "pointermove" => {
                let dragging = matches!(&self.drag, Some(d) if d.canvas == canvas);
                if dragging {
                    // How far the pointer has come since the last event, taken before that
                    // position is overwritten.
                    let moved = self.drag.as_ref().map_or((0.0, 0.0), |d| (x - d.last.0, y - d.last.1));
                    if let Some(d) = self.drag.as_mut() {
                        d.travelled += moved.0.abs() + moved.1.abs();
                        d.last = (x, y);
                    }
                    if canvas == "pad" {
                        self.paint(x, y);
                    }
                    if canvas == "trace" {
                        self.move_window(x, y);
                    }
                    if let (Some((edge, _)), Some((w, h))) = (self.band_drag, crate::draw::size("scan")) {
                        if canvas == "scan" {
                            let range = if edge == 0 { ising::BAND_LOW } else { ising::BAND_HIGH };
                            self.band_drag = Some((edge, ising::TempAxis::new(w, h).index_at(x).clamp(range.0, range.1)));
                        }
                    }
                    if let Some((w, _)) = crate::draw::size(canvas) {
                        dom::tip(&format!("{canvas}-tip"), None, w);
                    }
                    self.dirty = true;
                } else {
                    self.hovered(canvas, Some((x, y)));
                }
            }
            "pointerup" | "pointercancel" => {
                let was_click = matches!(&self.drag, Some(d) if d.canvas == canvas && d.travelled < 4.0);
                let boxed = self.drag.as_ref().filter(|d| d.canvas == canvas && kind == "pointerup" && (canvas == "loss" || canvas == "acc")).map(|d| d.start);
                self.drag = None;
                set_dragging(canvas, false);
                if let Some((edge, to)) = self.band_drag.take() {
                    // Letting go of a band edge moves it there: a new training set, so a new run.
                    if kind == "pointerup" {
                        let changed = match &mut self.setup {
                            Setup::Ising(s) => {
                                let before = s.band;
                                if edge == 0 {
                                    s.band.0 = to;
                                } else {
                                    s.band.1 = to;
                                }
                                s.band != before
                            }
                            _ => false,
                        };
                        if changed {
                            dom::forget("controls");
                            self.rebuild();
                            self.render_chrome();
                            self.hash_dirty = true;
                        }
                    }
                    self.dirty = true;
                    return;
                }
                if let (Some(start), Some((w, h))) = (boxed, crate::draw::size(canvas)) {
                    let g = self.chart_geom(canvas, w, h);
                    chart::crop(self.view_mut(canvas), &g, start, (x, y));
                    self.render_keys();
                }
                if was_click && kind == "pointerup" {
                    self.clicked(canvas, x, y);
                }
                self.dirty = true;
            }
            "pointerleave" => {
                if self.drag.is_none() {
                    self.hovered(canvas, None);
                }
            }
            "dblclick" => {
                if canvas == "loss" || canvas == "acc" {
                    self.view_mut(canvas).reset();
                    self.render_keys();
                    self.dirty = true;
                }
            }
            _ => {}
        }
    }

    fn paint(&mut self, x: f64, y: f64) {
        if !self.ui.drawn || self.kind == Kind::Ising {
            return;
        }
        if let Some((w, h)) = crate::draw::size("pad") {
            draw::paint(&mut self.pad, x / w, y / h);
            self.dirty = true;
        }
    }

    /// Convolution page: a press or a drag on the image moves the window there.
    fn move_window(&mut self, x: f64, y: f64) {
        let Some(t) = self.model.as_ref().and_then(|m| m.conv()) else { return };
        let Some((w, h)) = crate::draw::size("trace") else { return };
        if let Some(LayerHit::Image(row, col)) = conv_draw::hit(&conv_draw::layout(&t.net, w, h), x, y) {
            if let Some(cell) = conv_draw::window_cell(&t.net, row, col) {
                self.window = cell;
                self.hover_layer = None;
                self.dirty = true;
            }
        }
    }

    fn wheel(&mut self, canvas: &str, x: f64, _y: f64, delta: f64) {
        if canvas != "loss" && canvas != "acc" {
            return;
        }
        let Some((w, h)) = crate::draw::size(canvas) else { return };
        let g = self.chart_geom(canvas, w, h);
        chart::zoom_x(self.view_mut(canvas), &g, x, (delta * 0.0015).exp().clamp(0.5, 2.0));
        self.render_keys();
        self.dirty = true;
    }

    fn hovered(&mut self, canvas: &str, at: Option<(f64, f64)>) {
        let Some((w, h)) = crate::draw::size(canvas) else { return };
        let tip_id = format!("{canvas}-tip");
        let Some((x, y)) = at else {
            dom::tip(&tip_id, None, w);
            self.hover_loss = None;
            self.hover_acc = None;
            self.hover_trace = None;
            self.hover_layer = None;
            self.hover_conf = None;
            self.hover_grid = None;
            self.hover_scan = None;
            self.hover_mag = None;
            self.dirty = true;
            return;
        };
        let Some(model) = self.model.as_ref() else { return };
        let sched = model.sched();
        let html = match canvas {
            "loss" | "acc" => {
                let th = Theme::read();
                let tip = self.chart(canvas, &th).tip(w, h, x);
                if canvas == "loss" {
                    self.hover_loss = Some(x);
                } else {
                    self.hover_acc = Some(x);
                }
                tip
            }
            "scan" | "mag" => {
                let k = ising::TempAxis::new(w, h).index_at(x);
                if canvas == "scan" {
                    self.hover_scan = Some(k);
                    let band = match &self.setup {
                        Setup::Ising(s) => s.band,
                        _ => (0, 0),
                    };
                    set_cursor("scan", if ising::band_edge_at(w, h, band, x).is_some() { "ew-resize" } else { "crosshair" });
                    Some(ising::scan_tip(model.ising().map_or(&[], |i| i.scan.as_slice()), band, k))
                } else {
                    self.hover_mag = Some(k);
                    Some(ising::mag_tip(&self.mag_curve, self.ising.as_ref().map_or(0, |d| d.spec.l), k))
                }
            }
            "trace" => {
                let current = self.current();
                match (model.dense(), model.conv(), &current) {
                    (Some(t), _, Some((input, _))) => {
                        let lay = draw::trace_layout(&t.cfg.hidden, t.cfg.pixels, t.cfg.classes, w, h);
                        let hit = draw::trace_hit(&lay, t.cfg.output, x, y);
                        let (side, spins) = (lay.side, t.cfg.classes == 2);
                        let text = match hit {
                            Some(TraceHit::Pixel(i)) if spins => Some(format!("<b>spin in row {}, column {}</b><br>{}", i / side + 1, i % side + 1, if input[i] > 0.0 { "up, +1" } else { "down, −1" })),
                            Some(TraceHit::Pixel(i)) => Some(format!("<b>pixel in row {}, column {}</b><br>brightness <b>{:.2}</b> (0 black, 1 white)", i / side + 1, i % side + 1, input[i])),
                            Some(TraceHit::Neuron(l, j)) => {
                                let value = t.trace(input).a[l + 1][j];
                                Some(format!("<b>neuron {} of layer {}</b><br>{} · outputs <b>{value:.3}</b> for this image", j + 1, l + 1, t.cfg.activation.name()))
                            }
                            Some(TraceHit::Output(k)) if spins => Some(format!("<b>{}</b><br>probability <b>{}</b>", draw::class_name(2, k), ui::percent1(t.answer(input)[k]))),
                            Some(TraceHit::Output(k)) => Some(format!("<b>digit {k}</b><br>probability <b>{}</b>", ui::percent1(t.answer(input)[k]))),
                            None => None,
                        };
                        self.hover_trace = hit;
                        text
                    }
                    (_, Some(t), Some((input, _))) => {
                        let lay = conv_draw::layout(&t.net, w, h);
                        let hit = conv_draw::hit(&lay, x, y);
                        let pass = t.trace(input);
                        let text = match hit {
                            Some(LayerHit::Image(row, col)) => Some(format!(
                                "<b>{} in row {}, column {}</b><br>value <b>{:.2}</b><br>press or drag to move the window here",
                                if lay.classes == 2 { "spin" } else { "pixel" },
                                row + 1,
                                col + 1,
                                input[row * lay.side + col]
                            )),
                            Some(LayerHit::Cell { stack, y: cy, x: cx }) => {
                                let s = &lay.stacks[stack];
                                let front = self.fronts.get(stack).copied().unwrap_or(0) % s.shape.c;
                                let values = if s.what % 2 == 1 { &pass.conv_a[s.block] } else { &pass.out[s.block] };
                                let value = values[(front * s.shape.h + cy) * s.shape.w + cx];
                                Some(conv_draw::describe(&t.net, &lay, stack, front, cy, cx, value))
                            }
                            Some(LayerHit::Dense(j)) => pass.dense_a.get(j).map(|v| format!("<b>unit {} of the dense layer</b><br>{} · outputs <b>{v:.3}</b> for this image", j + 1, t.cfg.activation.name())),
                            // The probability is already written beside the bar: say what the output is made of.
                            Some(LayerHit::Output(k)) => Some(conv_draw::describe_output(&t.net, &pass, k)),
                            None => None,
                        };
                        set_cursor("trace", if matches!(hit, Some(LayerHit::Image(..)) | Some(LayerHit::Cell { .. })) { "pointer" } else { "default" });
                        self.hover_layer = hit;
                        text
                    }
                    _ => None,
                }
            }
            "conf" => {
                let hit = draw::conf_hit(w, h, x, y);
                self.hover_conf = hit;
                set_cursor("conf", if hit.is_some() { "pointer" } else { "default" });
                hit.map(|(p, truth)| {
                    let (n, share) = draw::Confusion { counts: sched.confusion }.cell(p, truth);
                    format!(
                        "<b>read as {p}, truly {truth}</b><br>{n} test image{} · <b>{:.1}%</b> of those read as {p}<br>click to list them",
                        if n == 1 { "" } else { "s" },
                        share * 100.0
                    )
                })
            }
            "grid" => {
                let matching = self.matching();
                let hit = draw::grid_hit(w, x, y).filter(|k| self.ui.page * GRID_PAGE + k < matching.len());
                self.hover_grid = hit;
                set_cursor("grid", if hit.is_some() { "pointer" } else { "default" });
                hit.map(|k| {
                    let pos = matching[self.ui.page * GRID_PAGE + k];
                    let i = sched.test_idx[pos] as usize;
                    let said = sched.test_pred[pos];
                    if let Some(d) = &self.ising {
                        let classes = self.test.classes();
                        return format!(
                            "<b>T = {:.2}</b> · chain {}<br>label <b>{}</b>{}<br>click to trace it",
                            temperature(d.temp_of[i] as usize),
                            d.chain_of[i] + 1,
                            draw::class_name(classes, self.test.label(i) as usize),
                            if said == u8::MAX { String::new() } else { format!(" · network reads <b>{}</b>", draw::class_name(classes, said as usize)) }
                        );
                    }
                    format!(
                        "<b>test image {}</b><br>label <b>{}</b>{}<br>click to trace it",
                        draw::thousands(i),
                        self.test.label(i),
                        if said == u8::MAX { String::new() } else { format!(" · network reads <b>{said}</b>") }
                    )
                })
            }
            _ => None,
        };
        self.dirty = true;
        match html {
            Some(s) => dom::tip(&tip_id, Some((&s, x, y)), w),
            None => dom::tip(&tip_id, None, w),
        }
    }

    fn clicked(&mut self, canvas: &str, x: f64, y: f64) {
        let Some((w, h)) = crate::draw::size(canvas) else { return };
        match canvas {
            "conf" => {
                let Some((p, truth)) = draw::conf_hit(w, h, x, y) else { return };
                self.ui.filter = if self.ui.filter == Filter::Cell(p, truth) { Filter::All } else { Filter::Cell(p, truth) };
                self.ui.page = 0;
            }
            "grid" => {
                let matching = self.matching();
                let Some(k) = draw::grid_hit(w, x, y) else { return };
                let Some(pos) = matching.get(self.ui.page * GRID_PAGE + k) else { return };
                self.ui.selected = *pos;
                self.ui.drawn = false;
            }
            "trace" => {
                // A convolutional network: a click on a stack brings its next map to the front.
                let Some(t) = self.model.as_ref().and_then(|m| m.conv()) else { return };
                let lay = conv_draw::layout(&t.net, w, h);
                let Some(LayerHit::Cell { stack, .. }) = conv_draw::hit(&lay, x, y) else { return };
                let maps = lay.stacks[stack].shape.c;
                if self.fronts.len() <= stack {
                    self.fronts.resize(stack + 1, 0);
                }
                self.fronts[stack] = (self.fronts[stack] + 1) % maps;
                self.dirty = true;
                return;
            }
            _ => return,
        }
        self.dirty = true;
        self.render_chrome();
    }

    // ---------------------------------------------------------------- output

    fn render_keys(&self) {
        let keep = ui::keep_state(self.model.as_ref().map(|m| m.sched()), self.ui.running, self.saved.len());
        dom::set_html("loss-key", &ui::chart_key("loss", Some(self.ui.loss.log), self.ui.loss.zoomed(), Some(keep)));
        // A chart of an accuracy has no switch to a log scale.
        let acc_log: Option<bool> = None;
        dom::set_html("acc-key", &ui::chart_key("acc", acc_log, self.ui.acc.zoomed(), None));
    }

    fn render_chrome(&self) {
        let loading = match (&self.error, self.files_loaded) {
            _ if self.kind == Kind::Ising => None,
            (Some(e), _) => Some(format!("The digits could not be loaded: {e}. Run ./run.sh from the repository, so that the data folder is served with the page.")),
            (None, n) if self.model.is_none() || self.waiting() => Some(format!("Loading the digits: file {} of {}…", n + 1, self.files_wanted())),
            _ => None,
        };
        let (lede, nav) = match self.kind {
            Kind::Dense => (ui::lede(self.ui.lecture), ui::nav(self.ui.lecture)),
            Kind::Conv => (
                "A convolutional network reads the digits. A small window slides over the image, the same window at every position. Change its size, the stride and the pooling, and watch what each layer makes of one image.",
                r#"<button data-act="lecture" data-arg="3" aria-current="true"><b>L3</b>Generalisation</button>"#.to_string(),
            ),
            Kind::Ising => (
                "Lecture 3's case study. Spins on a lattice order below a critical temperature. A network is trained to tell ordered from disordered configurations far from that temperature, and is then shown every temperature: where it is least sure is the estimate.",
                r#"<button data-act="lecture" data-arg="3" aria-current="true"><b>L3</b>Case study: the Ising model</button>"#.to_string(),
            ),
        };
        dom::set_text("lede", loading.as_deref().unwrap_or(lede));
        dom::set_html("lectures", &nav);
        crate::ui::show_controls(&self.setup.controls(&self.ui, self.train.len(), self.model.is_some() && !self.waiting()));
        dom::set_html("tools", crate::ui::tools());
        dom::set_html("objective-eq", &self.setup.objective());
        dom::set_html("pad-controls", &if self.kind == Kind::Ising { ising::pad_controls(self.ui.drawn) } else { ui::pad_controls(self.ui.drawn) });
        dom::set_html("runs", &ui::saved(&self.saved, &self.setup.to_hash(&self.ui)));
        let url = dom::window().location().href().unwrap_or_default();
        dom::set_html("report", &ui::report(&self.setup.label(self.ui.lecture), self.model.as_ref().map(|m| m.sched()), self.ui.lecture, &url));
        if let Some(pad) = dom::by_id("pad").and_then(|e| e.dyn_into::<HtmlElement>().ok()) {
            let _ = pad.style().set_property("cursor", if self.ui.drawn { "crosshair" } else { "default" });
        }
        // The switch between the pages keeps the lecture: each page opens at the nearest lecture
        // it has, between its first and its last.
        let pages = [
            ("page-plane", "index.html", 1, 3),
            ("page-digits", "digits.html", 2, 3),
            ("page-conv", "conv.html", 3, 3),
            ("page-ising", "ising.html", 3, 3),
        ];
        for (id, file, first, last) in pages {
            if let Some(link) = dom::by_id(id) {
                let _ = link.set_attribute("href", &format!("{file}#lecture={}", self.ui.lecture.clamp(first, last)));
            }
        }
        let pages = self.matching().len().div_ceil(GRID_PAGE);
        let grid_controls = ui::grid_controls(self.ui.filter, self.ui.page.min(pages.saturating_sub(1)), pages);
        dom::set_html("grid-controls", &grid_controls);
        match &self.setup {
            Setup::Ising(s) => {
                dom::set_html("scan-key", &ising::scan_key(self.scan_probability));
                dom::set_html("foot", &ising::footer(s, self.ising.as_ref()))
            }
            _ => dom::set_html("foot", &(ui::footer(self.setup.seeds(), self.train.len(), self.test.len()) + &crate::ui::champion_link(&self.setup.champion_title(self.ui.lecture)))),
        }
        self.render_keys();
    }

    /// The two charts against temperature of the Ising page.
    fn draw_ising(&self, th: &Theme) {
        let Setup::Ising(s) = &self.setup else { return };
        let band = match self.band_drag {
            Some((0, to)) => (to, s.band.1),
            Some((_, to)) => (s.band.0, to),
            None => s.band,
        };
        let trainer = self.model.as_ref().and_then(|m| m.ising());
        let kept: Vec<(&str, &[f64])> = self.saved.iter().map(|r| (th.runs[r.slot % th.runs.len()].as_str(), r.extra.as_slice())).collect();
        ising::scan_chart(trainer.map_or(&[], |t| t.scan.as_slice()), band, &kept, th, self.hover_scan, trainer.is_some_and(|t| t.dip_is_inside_band()), self.scan_probability);
        ising::mag_chart(&self.mag_curve, th, self.hover_mag);
    }

    /// The tiles of numbers beside the pad.
    fn draw_tiles(&self, model: &Model, active: bool) {
        let noun = if self.kind == Kind::Ising { "configurations" } else { "images" };
        let mut tiles = ui::tiles(model.sched(), model.n_params(), active, self.rate * 1000.0, noun);
        if let Some(t) = model.ising() {
            tiles = ising::estimate_tiles(t) + &tiles;
        }
        dom::set_html("tiles", &tiles);
    }

    fn draw(&mut self) {
        let th = Theme::read();
        if self.kind == Kind::Ising {
            self.draw_ising(&th);
        }
        let Some(model) = self.model.as_ref() else { return };
        let sched = model.sched();
        let active = !sched.ready() || self.ui.running;
        self.draw_tiles(model, active);
        dom::set_html("objective-values", &model.objective_values());
        let current = self.current();
        if let Some((input, truth)) = current {
            match (model.dense(), model.conv()) {
                (Some(t), _) => draw::trace(t, &input, truth, &th, self.hover_trace),
                (_, None) => {}
                (_, Some(t)) => {
                    // The cell under the pointer, or else the one the movable window produces.
                    let focus = match self.hover_layer {
                        Some(LayerHit::Cell { stack, y, x }) => Some((stack, y, x)),
                        _ if !t.net.blocks.is_empty() => Some((0, self.window.0.min(t.net.stages[0].conv.h - 1), self.window.1.min(t.net.stages[0].conv.w - 1))),
                        _ => None,
                    };
                    let held = self.drag.as_ref().is_some_and(|d| d.canvas == "trace");
                    let hover_out = match self.hover_layer {
                        Some(LayerHit::Output(k)) => Some(k),
                        _ => None,
                    };
                    conv_draw::layers(t, &input, truth, &th, focus, &self.fronts, held, hover_out);
                }
            }
            match &self.setup {
                Setup::Ising(s) => {
                    draw::pad(&input.iter().map(|v| draw::spin_ink(*v > 0.0)).collect::<Vec<_>>(), &th, false);
                    let mean_spin = input.iter().sum::<f64>() / input.len().max(1) as f64;
                    dom::set_html("readout", &ising::readout(&model.answer(&input), truth, temperature(self.shown_temperature()), s.band, self.ui.drawn, model.sched().steps > 0, mean_spin));
                }
                _ => {
                    draw::pad(if self.ui.drawn { &self.pad } else { &input }, &th, self.ui.drawn);
                    dom::set_html("readout", &ui::readout(model.one_node(), &model.answer(&input), truth, self.ui.drawn));
                }
            }
        }
        let selection = |which: &str| self.drag.as_ref().filter(|d| d.canvas == which).map(|d| [d.start.0, d.start.1, d.last.0, d.last.1]);
        self.chart("loss", &th).draw(&th, self.hover_loss, selection("loss"));
        self.chart("acc", &th).draw(&th, self.hover_acc, selection("acc"));
        let chosen = if let Filter::Cell(p, truth) = self.ui.filter { Some((p, truth)) } else { None };
        draw::confusion(&sched.confusion, &th, self.hover_conf, chosen);
        let matching = self.matching();
        let pages = matching.len().div_ceil(GRID_PAGE);
        dom::set_text("grid-count", &ui::grid_count(self.ui.page.min(pages.saturating_sub(1)), pages, matching.len()));
        let on_page = || matching.iter().skip(self.ui.page * GRID_PAGE).take(GRID_PAGE);
        let shown: Vec<(&[u8], u8, Option<u8>, bool)> = on_page()
            .map(|pos| {
                let i = sched.test_idx[*pos] as usize;
                let said = sched.test_pred[*pos];
                let chosen = !self.ui.drawn && *pos == self.ui.selected;
                (self.test.image(i), self.test.label(i), if said == u8::MAX { None } else { Some(said) }, chosen)
            })
            .collect();
        // On the Ising page the line under a configuration is its temperature.
        let captions: Vec<String> = match &self.ising {
            Some(d) => matching.iter().skip(self.ui.page * GRID_PAGE).take(GRID_PAGE).map(|pos| format!("T {:.2}", temperature(d.temp_of[sched.test_idx[*pos] as usize] as usize))).collect(),
            None => Vec::new(),
        };
        draw::grid(&shown, &captions, &th, self.hover_grid);
    }

    /// The Ising page: sample for a slice of a frame; when the data set is complete, build on it.
    fn generate(&mut self) {
        let Some(g) = self.generator.as_mut() else { return };
        // Nothing else is going on while the data set is made, so sampling takes most of the frame.
        let t0 = now();
        let did = g.work(self.sweep_budget.max(1.0) as usize);
        let elapsed = now() - t0;
        if elapsed < 18.0 {
            self.sweep_budget = (self.sweep_budget * 1.5 + 1.0).min(1e7);
        } else if elapsed > 36.0 {
            self.sweep_budget = (self.sweep_budget * 0.7).max(1.0);
        }
        // Spin updates per millisecond, over many frames (one frame is too short to time).
        let l = g.spec().l;
        self.tally_images += (did * l * l) as f64;
        self.tally_ms += elapsed;
        if self.tally_ms >= 250.0 {
            self.rate = self.tally_images / self.tally_ms;
            (self.tally_images, self.tally_ms) = (0.0, 0.0);
        }
        let speed = if self.rate > 0.0 { format!(", at {:.0} million spin updates per second", self.rate / 1000.0) } else { String::new() };
        dom::set_text(
            "lede",
            &format!("Sampling {l} × {l} lattices with the Metropolis algorithm: {:.0}% of {} sweeps{speed}…", g.progress() * 100.0, draw::thousands(g.total_sweeps() as usize)),
        );
        if g.finished() {
            let data = self.generator.take().expect("it was there a moment ago").finish();
            self.mag_curve = data.magnetisation_curve();
            self.ising = Some(data);
            (self.rate, self.tally_images, self.tally_ms) = (0.0, 0.0, 0.0);
            self.rebuild();
            self.render_chrome();
        }
        self.dirty = true;
    }

    fn frame(&mut self) {
        if self.chrome_late && !dom::busy("controls") {
            self.chrome_late = false;
            self.render_chrome();
        }
        self.generate();
        // The live sampler runs whether or not the network is training.
        if self.kind == Kind::Ising && self.ui.drawn {
            if let Some((lattice, rng)) = self.live.as_mut() {
                lattice.sweep(temperature(self.live_t), rng);
                self.dirty = true;
            }
        }
        if let Some(m) = self.model.as_mut() {
            if !m.sched().ready() || self.ui.running {
                // Spend a fixed time per frame. The number of images that buys is found by trial:
                // a frame that finished early earns a larger budget, one that overran a smaller
                // one. (Timing each frame and dividing does not work: the browser's clock can be
                // as coarse as a millisecond, and a short piece of work then measures as zero.)
                // The pages of lecture 3 offer two speeds.
                let target_ms = if self.ui.speed >= 10 { 40.0 } else { 9.0 };
                let t0 = now();
                let was_ready = m.sched().ready();
                let (done, finished) = m.work(&self.train, &self.test, self.ising.as_ref(), self.budget.max(1.0) as usize);
                let elapsed = now() - t0;
                if !finished {
                    if elapsed < 0.6 * target_ms {
                        self.budget = (self.budget * 1.3 + 1.0).min(200_000.0);
                    } else if elapsed > 1.4 * target_ms {
                        self.budget = (self.budget * 0.7).max(1.0);
                    }
                }
                // The rate shown is work over time across many frames, where the coarse clock averages out.
                self.tally_images += done as f64;
                self.tally_ms += elapsed;
                if self.tally_ms >= 250.0 {
                    self.rate = self.tally_images / self.tally_ms;
                    self.tally_images = 0.0;
                    self.tally_ms = 0.0;
                }
                self.dirty = true;
                if finished {
                    let s = m.sched();
                    let diverged = s.latest().is_some_and(|(loss, _)| !loss.0.is_finite());
                    // A schedule that has brought the learning rate to zero has nothing more to teach.
                    let schedule_over = match &self.setup {
                        Setup::Ising(setup) => self.ui.running && (if setup.conv { setup.cnn.schedule } else { setup.dense.schedule }).finished(s.epoch),
                        _ => false,
                    };
                    // Early stopping reads the test loss after every epoch of a free run (not of
                    // the single epoch the Epoch button asks for).
                    let gain = self.ui.early_stop().and_then(|rule| self.monitor.gain(rule.window, s.loss.len(), |e| s.loss[e].1).filter(|g| rule.is_flat(*g)));
                    let early = gain.filter(|_| self.ui.running && self.ui.pause_at.is_none() && was_ready && !diverged);
                    if let Some(g) = early {
                        self.ui.stopped = Some((s.epoch, g));
                    }
                    let pause = diverged || schedule_over || early.is_some() || self.ui.pause_at.is_some_and(|e| s.epoch >= e);
                    if pause {
                        self.ui.running = false;
                        self.ui.pause_at = None;
                    }
                    // The controls are rewritten only when something they show has changed: the
                    // run paused itself, or the untrained network has just been measured. Never
                    // once per epoch: with 1,000 images an epoch ends every few frames, and
                    // buttons that are replaced that often cannot be clicked.
                    if pause || !was_ready {
                        self.render_chrome();
                    }
                }
            }
        }
        if self.dirty {
            self.dirty = false;
            self.draw();
        }
        self.flush_hash();
    }

    /// How many of the data files the sample size on show needs: the labels, the test images,
    /// and as many files of 10,000 training images as the sample draws from. The page's opening
    /// 10,000 images need one of the six, 16 MB of the 56.
    fn files_wanted(&self) -> usize {
        (2 + pool(self.setup.n_images()) / SHARD).min(FILES.len())
    }

    /// Images the sample size asks for have not arrived yet.
    fn waiting(&self) -> bool {
        self.kind != Kind::Ising && self.error.is_none() && self.files_loaded < self.files_wanted()
    }

    /// Ask for the next file the sample size needs, one at a time. A larger sample asks for more
    /// when it is chosen (`rebuild`), not when the page opens.
    fn fetch_next(&mut self) {
        if self.fetching || self.kind == Kind::Ising || self.files_loaded >= self.files_wanted() {
            return;
        }
        if let Some((name, url)) = FILES.get(self.files_loaded) {
            self.fetching = true;
            fetch_bytes(name, url);
        }
    }

    fn arrived(&mut self, name: &str, bytes: Vec<u8>) -> Result<(), String> {
        match name {
            "labels" => {
                if bytes.len() != 70_000 {
                    return Err(format!("the label file has {} bytes, not 70,000", bytes.len()));
                }
                self.labels = bytes;
            }
            "test" => self.test = Digits::new(bytes, self.labels[60_000..].to_vec())?,
            _ => {
                let k = self.train.len() / SHARD;
                self.train.extend(&bytes, &self.labels[k * SHARD..(k + 1) * SHARD])?;
            }
        }
        self.files_loaded += 1;
        // Start as soon as there is something to train on; restart an untouched run that was
        // waiting for more images than had arrived.
        let short = self.model.as_ref().is_some_and(|m| m.sched().epoch == 0 && !self.ui.running && m.sched().train_idx.len() < self.setup.wanted_training_images());
        if !self.train.is_empty() && (self.model.is_none() || short) {
            self.rebuild();
        }
        Ok(())
    }
}

impl Page for App {
    fn start(&mut self) {
        if self.kind == Kind::Ising {
            // Nothing to fetch: the configurations are sampled here.
            self.rebuild();
            self.render_chrome();
            return;
        }
        self.render_chrome();
        self.fetch_next();
    }

    fn click(&mut self, act: &str, arg: &str) {
        App::click(self, act, arg)
    }

    fn input(&mut self, act: &str, value: &str) {
        App::input(self, act, value)
    }

    fn pointer(&mut self, canvas: &'static str, kind: &str, x: f64, y: f64) {
        App::pointer(self, canvas, kind, x, y)
    }

    fn wheel(&mut self, canvas: &str, x: f64, y: f64, delta: f64) {
        App::wheel(self, canvas, x, y, delta)
    }

    fn frame(&mut self) {
        App::frame(self)
    }

    fn load_hash(&mut self, hash: &str) {
        App::load_hash(self, hash)
    }

    fn mark_dirty(&mut self) {
        self.dirty = true;
    }

    fn before_print(&mut self) {
        self.ui.running = false;
        self.hash_dirty = true;
        self.frames_since_hash = u32::MAX;
        self.flush_hash();
        self.render_chrome();
        self.draw();
    }

    fn canvases(&self) -> &'static [(&'static str, bool)] {
        if self.kind == Kind::Ising {
            return &[("trace", false), ("pad", false), ("loss", true), ("acc", true), ("scan", false), ("mag", false), ("grid", false)];
        }
        &[("trace", false), ("pad", false), ("loss", true), ("acc", true), ("conf", false), ("grid", false)]
    }

    fn data_arrived(&mut self, name: &str, bytes: Result<Vec<u8>, String>) {
        self.fetching = false;
        match bytes.and_then(|b| self.arrived(name, b)) {
            Ok(()) => self.fetch_next(),
            Err(e) => self.error = Some(format!("{name}: {e}")),
        }
        self.dirty = true;
        // A file arriving changes which sample sizes can be chosen. If a slider or a menu is in
        // use at that moment, the controls are rewritten once it has been let go.
        if dom::busy("controls") {
            self.chrome_late = true;
        } else {
            self.render_chrome();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::setup::{conv_from_hash, conv_to_hash, sanitise_conv};
    use super::*;
    use mlqc_engine::cnn::{Block, CnnConfig, CnnTrainer, Pool};
    use mlqc_engine::{DigitsTrainer, Rng};

    #[test]
    fn a_link_restores_the_configuration() {
        let mut cfg = DigitsConfig {
            n_images: 50_000,
            seed: 4,
            init_seed: 7,
            hidden: vec![64, 21, 64],
            activation: Activation::Relu,
            output: Output::OneNode,
            lr: 0.003,
            batch: 128,
            optimiser: Optimiser::AdamW,
            penalty: Penalty::L2,
            rate: 0.01,
            init: Init::He,
            skips: vec![(0, 2)],
            ..DigitsConfig::default()
        };
        let mut ui = Ui { lecture: 3, ..Ui::default() };
        sanitise(&mut cfg, &mut ui);
        assert_eq!(cfg.skips, vec![(0, 2)]);
        assert_eq!(from_hash(&to_hash(&cfg, &ui)), (cfg, ui));
    }

    /// The champions of the MNIST and the Convolution page are something the dials can show,
    /// leave the images and the kind of output alone, and come back from their own address.
    #[test]
    fn the_champions_fit_the_dials() {
        use mlqc_engine::cnn::CnnConfig;
        for lecture in [2u8, 3] {
            for output in [Output::TenNodes, Output::OneNode] {
                let mut ui = Ui { lecture, ..Ui::default() };
                let mut setup = Setup::Dense(DigitsConfig { output, n_images: 1_000, seed: 4, hidden: vec![4, 4, 4], batch: 256, ..DigitsConfig::default() });
                setup.sanitise(&mut ui);
                assert!(setup.champion(lecture));
                let chosen = setup.clone();
                setup.sanitise(&mut ui);
                assert_eq!(setup, chosen, "lecture {lecture}, {output:?}: the page would change the champion");
                let Setup::Dense(c) = &setup else { unreachable!() };
                assert_eq!((c.output, c.n_images, c.seed, c.batch, c.penalty), (output, 1_000, 4, 32, Penalty::None));
                assert_eq!(c.optimiser == Optimiser::Adam, lecture >= 3);
                assert!(crate::state::LEARNING_RATES.contains(&c.lr), "{}", c.lr);
                assert_eq!(Setup::from_hash(Kind::Dense, &setup.to_hash(&ui)), (setup.clone(), ui.clone()));
                assert!(setup.champion_title(lecture).contains("hidden layers"));
            }
        }
        let mut ui = Ui { lecture: 3, ..Ui::default() };
        let mut setup = Setup::Conv(CnnConfig { n_images: 1_000, seed: 6, dropout: 0.5, ..CnnConfig::default() });
        setup.sanitise(&mut ui);
        assert!(setup.champion(3));
        let chosen = setup.clone();
        setup.sanitise(&mut ui);
        assert_eq!(setup, chosen, "the page would change the convolutional champion");
        let Setup::Conv(c) = &setup else { unreachable!() };
        assert_eq!((c.n_images, c.seed, c.dropout, c.optimiser), (1_000, 6, 0.0, Optimiser::Adam));
        assert!(c.stages().is_some());
        assert_eq!(Setup::from_hash(Kind::Conv, &setup.to_hash(&ui)), (setup.clone(), ui.clone()));
        assert!(setup.champion_title(3).contains("windows"));
    }

    #[test]
    fn lecture_two_hides_lecture_three() {
        let (cfg, ui) = from_hash("#lecture=2&opt=adam&penalty=l1&rate=0.1&skip=1&init=zero&net=500,3,9,9,9&batch=1000&n=123456");
        assert_eq!(ui.lecture, 2);
        assert_eq!((cfg.optimiser, cfg.penalty, cfg.skips.len(), cfg.init), (Optimiser::Sgd, Penalty::None, 0, Init::Xavier));
        assert_eq!(cfg.hidden, vec![128, 4, 8]);
        assert_eq!((cfg.batch, cfg.n_images), (256, 70_000));
    }

    #[test]
    fn hostile_links_always_give_a_usable_configuration() {
        let keys = ["lecture", "n", "seed", "wseed", "net", "act", "out", "lr", "batch", "opt", "penalty", "rate", "init", "skip", "stop", "stopwin", "stoptol", "x"];
        let values = [
            "", "0", "1", "3", "-1", "99999999999999999999", "1e308", "NaN", "inf", "one", "ten", "relu", "adamw", "l1", "zero", "he", ",,,", "8,8,8,8,8", "0,0", "21", "=", "&",
            "é∑", "1-2", "1-3,2-3", "off", "on", "50", "0.002",
        ];
        let mut rng = Rng::new(123);
        let pick = |rng: &mut Rng, n: usize| (rng.uniform() * n as f64) as usize % n;
        for _ in 0..4000 {
            let mut hash = String::from("#");
            for _ in 0..pick(&mut rng, 12) {
                hash += &format!("{}={}&", keys[pick(&mut rng, keys.len())], values[pick(&mut rng, values.len())]);
            }
            let cut = pick(&mut rng, hash.chars().count() + 1).max(1);
            let hash: String = hash.chars().take(cut).collect();
            let (Setup::Dense(cfg), ui) = Setup::from_hash(Kind::Dense, &hash) else { panic!("the Digits page reads a dense network") };
            assert!((2..=3).contains(&ui.lecture), "{hash}");
            assert!(crate::stop::WINDOWS.contains(&ui.stop.window) && crate::stop::TOLERANCES.contains(&ui.stop.tolerance) && ui.stopped.is_none(), "{hash}");
            assert!(ui.lecture >= 3 || (ui.early_stop().is_none() && ui.stop_controls().is_empty()), "{hash}");
            let again = Setup::from_hash(Kind::Dense, &Setup::Dense(cfg.clone()).to_hash(&ui));
            assert!(matches!(&again, (Setup::Dense(c), u) if *c == cfg && *u == ui), "{hash}");
            assert!(ui::SIZES.contains(&cfg.n_images) && ui::BATCHES.contains(&cfg.batch), "{hash}");
            assert!(cfg.hidden.len() <= ui::MAX_HIDDEN && cfg.hidden.iter().all(|n| ui::WIDTHS.contains(n)), "{hash}");
            assert!(cfg.lr > 0.0 && cfg.lr.is_finite() && cfg.rate >= 0.0, "{hash}");
            // The engine accepts it (no images loaded: the run is simply empty).
            let t = DigitsTrainer::new(cfg, 0, 0);
            assert_eq!(t.train_idx.len(), 0);
        }
    }

    #[test]
    fn early_stopping_is_in_the_address_of_every_page_that_trains() {
        let kinds = [
            Kind::Dense,
            Kind::Conv,
            Kind::Ising,
        ];
        for kind in kinds {
            let (mut setup, mut ui) = Setup::from_hash(kind, "#lecture=3");
            setup.sanitise(&mut ui);
            // On from the start, with nothing added to the address.
            assert!(ui.lecture >= 3 && ui.early_stop() == Some(mlqc_engine::EarlyStop { window: STOP_WINDOW, tolerance: 0.01 }));
            assert!(!setup.to_hash(&ui).contains("stop") && ui.stop_controls().contains("stopwin"));
            assert!(ui.stop.act("stop", "off") && ui.stop.act("stopwin", "50") && ui.stop.act("stoptol", "0.002"));
            assert!(ui.early_stop().is_none() && !ui.stop_controls().contains("stopwin"));
            let hash = setup.to_hash(&ui);
            let (again, back) = Setup::from_hash(kind, &hash);
            assert_eq!((back.stop, again.to_hash(&back)), (ui.stop, hash));
        }
    }

    #[test]
    fn convolution_links_round_trip_and_survive_abuse() {
        let block = |filters, window, stride, same, pool| Block { filters, window, stride, same, pool };
        let mut cfg = CnnConfig {
            n_images: 50_000,
            seed: 3,
            init_seed: 4,
            init: Init::Xavier,
            blocks: vec![block(8, 7, 2, true, Pool::None), block(8, 3, 1, true, Pool::None)],
            dense: 64,
            activation: Activation::Tanh,
            lr: 0.01,
            batch: 64,
            penalty: Penalty::L1,
            rate: 0.003,
            optimiser: Optimiser::AdamW,
            dropout: 0.25,
            skips: vec![(0, 1)],
            ..CnnConfig::default()
        };
        sanitise_conv(&mut cfg);
        assert_eq!(cfg.skips, vec![(0, 1)], "two blocks with the same output shape can be joined");
        assert_eq!(conv_from_hash(&conv_to_hash(&cfg)), cfg);
        assert_eq!(conv_from_hash("#"), CnnConfig::default());

        // Blocks that do not fit each other are loosened until the network can be built.
        let tight = conv_from_hash("#blocks=8x7s2v-max,16x5s1v-max&dense=32");
        assert!(tight.stages().is_some(), "{tight:?}");
        // Linear activation is not offered here; a window of 9 becomes 7; the second block's window at most 5.
        let odd = conv_from_hash("#blocks=3x9s1p-none,99x7s9p-avg&act=linear&drop=0.9&dense=1000&batch=1&n=5");
        assert_eq!((odd.blocks[0].filters, odd.blocks[0].window), (2, 7));
        assert_eq!((odd.blocks[1].filters, odd.blocks[1].window, odd.blocks[1].stride), (16, 5, 2));
        assert_eq!((odd.activation, odd.dropout, odd.dense, odd.batch, odd.n_images), (Activation::Relu, 0.5, 128, 8, 1_000));

        let keys = ["n", "seed", "wseed", "blocks", "dense", "act", "drop", "lr", "batch", "opt", "penalty", "rate", "init", "skip", "x"];
        let values = [
            "", "0", "1", "-1", "99999999999999999999", "1e308", "NaN", "relu", "linear", "adamw", "l2", "zero", "he", "1-2", "2-1", ",,,", "6x5s1v-max", "6x5s1v-max,16x5s1v-max",
            "8x7s2v-max,16x5s2v-max", "2x3s2p-avg,4x3s2p-avg,4x3s1p-none", "0x0s0v-none", "xxs-", "8x7s1p-none,8x3s1p-none", "0.25", "0.5", "64",
        ];
        let mut rng = Rng::new(321);
        let pick = |rng: &mut Rng, n: usize| (rng.uniform() * n as f64) as usize % n;
        for i in 0..4000 {
            let mut hash = String::from("#");
            for _ in 0..pick(&mut rng, 12) {
                hash += &format!("{}={}&", keys[pick(&mut rng, keys.len())], values[pick(&mut rng, values.len())]);
            }
            let cut = pick(&mut rng, hash.chars().count() + 1).max(1);
            let hash: String = hash.chars().take(cut).collect();
            let cfg = conv_from_hash(&hash);
            assert!(cfg.stages().is_some() && cfg.n_params().is_some(), "{hash}");
            assert!(cfg.blocks.len() <= 2 && cfg.lr > 0.0 && cfg.rate >= 0.0, "{hash}");
            assert_eq!(conv_from_hash(&conv_to_hash(&cfg)), cfg, "{hash}");
            if i % 16 == 0 {
                assert!(CnnTrainer::new(cfg, 0, 0).is_some(), "{hash}");
            }
        }
    }
}
