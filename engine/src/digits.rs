//! Handwritten digits (MNIST): the data, and a training run that can be advanced a little at a time.
//!
//! The images stay as bytes, one per pixel, and are turned into numbers in [0, 1] only for the
//! batch in hand: 70,000 images of 784 pixels are 55 MB as bytes and would be 440 MB as `f64`.
//!
//! A pass over 60,000 images takes longer than one animation frame, so a trainer does not have
//! a "run one epoch" call. `work` is given a budget of images, does whole batches until the budget
//! is spent, and remembers where it stopped. The result is the same whatever the budgets were.
//!
//! That bookkeeping (which images, which pass, the running loss and accuracy, the confusion
//! matrix) is the same for any model, so it lives in `Schedule`; the dense network of lecture 2
//! (`DigitsTrainer`, here) and the convolutional one of lecture 3 (`cnn::CnnTrainer`) both use it.

use crate::net::{softmax_rows, Activation, Cache, Init, Loss, LrSchedule, Net, OptState, Optimiser, Penalty, ADAM_BETA1, ADAM_BETA2};
use crate::rng::Rng;

pub const SIDE: usize = 28;
pub const PIXELS: usize = SIDE * SIDE;
pub const CLASSES: usize = 10;
/// Images per file of training data; a run only needs the files its images come from.
pub const SHARD: usize = 10_000;
/// Images evaluated per forward pass when measuring loss and accuracy.
const EVAL_CHUNK: usize = 250;

/// How a stored byte becomes a network input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    /// A grey level: 0 → 0.0, 255 → 1.0.
    Grey,
    /// A spin: 0 → −1.0, anything else → +1.0.
    Spin,
}

/// A set of images with their labels. The digits of MNIST, and since lecture 3's case study any
/// set of small one-channel pictures: the spin configurations of the Ising page are stored here too.
#[derive(Clone, Debug, PartialEq)]
pub struct Digits {
    pixels: Vec<u8>,
    labels: Vec<u8>,
    per_image: usize,
    classes: usize,
    encoding: Encoding,
}

impl Default for Digits {
    /// No images yet, in the shape of MNIST.
    fn default() -> Self {
        Digits { pixels: Vec::new(), labels: Vec::new(), per_image: PIXELS, classes: CLASSES, encoding: Encoding::Grey }
    }
}

impl Digits {
    /// Images of MNIST: 784 grey levels each, labels 0 to 9.
    pub fn new(pixels: Vec<u8>, labels: Vec<u8>) -> Result<Digits, String> {
        Digits::of(pixels, labels, PIXELS, CLASSES, Encoding::Grey)
    }

    /// Images of `per_image` bytes each, with labels below `classes`.
    pub fn of(pixels: Vec<u8>, labels: Vec<u8>, per_image: usize, classes: usize, encoding: Encoding) -> Result<Digits, String> {
        if per_image == 0 || pixels.len() != labels.len() * per_image {
            return Err(format!("{} bytes of pixels do not make {} images", pixels.len(), labels.len()));
        }
        if let Some(bad) = labels.iter().find(|l| **l as usize >= classes) {
            return Err(format!("label {bad} is not one of the {classes} classes"));
        }
        Ok(Digits { pixels, labels, per_image, classes, encoding })
    }

    /// Add more images at the end.
    pub fn extend(&mut self, pixels: &[u8], labels: &[u8]) -> Result<(), String> {
        let more = Digits::of(pixels.to_vec(), labels.to_vec(), self.per_image, self.classes, self.encoding)?;
        self.pixels.extend_from_slice(&more.pixels);
        self.labels.extend_from_slice(&more.labels);
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.labels.len()
    }

    pub fn is_empty(&self) -> bool {
        self.labels.is_empty()
    }

    pub fn label(&self, i: usize) -> u8 {
        self.labels[i]
    }

    /// Give image `i` another label (the classes of the Ising page move with its temperature bands).
    pub fn set_label(&mut self, i: usize, label: u8) {
        assert!((label as usize) < self.classes);
        self.labels[i] = label;
    }

    /// The bytes of image `i`, row by row from the top (784 of them for a digit).
    pub fn image(&self, i: usize) -> &[u8] {
        &self.pixels[i * self.per_image..(i + 1) * self.per_image]
    }

    /// Numbers per image, and the number of classes.
    pub fn per_image(&self) -> usize {
        self.per_image
    }

    pub fn classes(&self) -> usize {
        self.classes
    }

    /// One stored byte as a network input.
    #[inline]
    pub fn value(&self, byte: u8) -> f64 {
        match self.encoding {
            Encoding::Grey => byte as f64 / 255.0,
            Encoding::Spin => {
                if byte == 0 {
                    -1.0
                } else {
                    1.0
                }
            }
        }
    }

    /// Image `i` as network inputs.
    pub fn input(&self, i: usize) -> Vec<f64> {
        self.image(i).iter().map(|p| self.value(*p)).collect()
    }
}

/// Bytes to network inputs: 0 → 0.0, 255 → 1.0.
pub fn to_input(image: &[u8]) -> Vec<f64> {
    image.iter().map(|p| *p as f64 / 255.0).collect()
}

/// The two ways lecture 2 asks the question.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Output {
    /// One output: the digit as a number, target digit / 9, mean squared error.
    OneNode,
    /// Ten outputs: a probability per digit, softmax with cross-entropy.
    TenNodes,
}

impl Output {
    pub fn key(self) -> &'static str {
        match self {
            Output::OneNode => "one",
            Output::TenNodes => "ten",
        }
    }

    pub fn from_key(k: &str) -> Option<Output> {
        [Output::OneNode, Output::TenNodes].into_iter().find(|o| o.key() == k)
    }

    /// Output nodes, for a task with `classes` classes.
    pub fn width(self, classes: usize) -> usize {
        match self {
            Output::OneNode => 1,
            Output::TenNodes => classes,
        }
    }

    pub fn loss(self) -> Loss {
        match self {
            Output::OneNode => Loss::Mse,
            Output::TenNodes => Loss::CrossEntropy,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DigitsConfig {
    /// Images used in all: six sevenths to train on, one seventh held back as the test set.
    pub n_images: usize,
    /// Which images are drawn, and in which order they are visited.
    pub seed: u64,
    pub init_seed: u64,
    pub init: Init,
    pub hidden: Vec<usize>,
    pub activation: Activation,
    pub output: Output,
    pub lr: f64,
    pub batch: usize,
    pub penalty: Penalty,
    pub rate: f64,
    pub optimiser: Optimiser,
    /// Skip connections as (from, to) hidden layers, counted from 0.
    pub skips: Vec<(usize, usize)>,
    /// Numbers per image and number of classes: 784 and 10 for the digits.
    pub pixels: usize,
    pub classes: usize,
    /// Adam's two memories, and how the learning rate changes with the epochs.
    pub beta1: f64,
    pub beta2: f64,
    pub schedule: LrSchedule,
}

impl Default for DigitsConfig {
    /// The network of the lecture-2 slides: 784 → 21 sigmoid → 10.
    fn default() -> Self {
        DigitsConfig {
            n_images: 10_000,
            seed: 1,
            init_seed: 1,
            init: Init::Xavier,
            hidden: vec![21],
            activation: Activation::Sigmoid,
            output: Output::TenNodes,
            lr: 0.1,
            batch: 32,
            penalty: Penalty::None,
            rate: 0.0,
            optimiser: Optimiser::Sgd,
            skips: Vec::new(),
            pixels: PIXELS,
            classes: CLASSES,
            beta1: ADAM_BETA1,
            beta2: ADAM_BETA2,
            schedule: LrSchedule::Constant,
        }
    }
}

impl DigitsConfig {
    /// (training images, test images): the proportions of MNIST itself, 60,000 to 10,000.
    pub fn split(&self) -> (usize, usize) {
        split(self.n_images)
    }

    /// How many training images must be loaded for this run: whole files, from the first.
    pub fn pool(&self) -> usize {
        pool(self.n_images)
    }

    pub fn sizes(&self) -> Vec<usize> {
        let mut s = vec![self.pixels];
        s.extend_from_slice(&self.hidden);
        s.push(self.output.width(self.classes));
        s
    }

    /// The learning rate in force after `epoch` completed passes.
    pub fn lr_at(&self, epoch: usize) -> f64 {
        self.lr * self.schedule.factor(epoch)
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Tally {
    at: usize,
    loss_sum: f64,
    correct: usize,
}

impl Tally {
    fn mean(&self) -> (f64, f64) {
        if self.at == 0 {
            (0.0, 0.0)
        } else {
            (self.loss_sum / self.at as f64, self.correct as f64 / self.at as f64)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// Before any training: measure the untrained network on the training images.
    FirstLook,
    /// One pass of training, a step per batch.
    Train,
    /// Measure on the test images; ends an epoch.
    Test,
}

/// (training images, test images) for a run of `n_images`: the proportions of MNIST itself,
/// 60,000 to 10,000.
pub fn split(n_images: usize) -> (usize, usize) {
    let test = (n_images as f64 / 7.0).round() as usize;
    (n_images - test, test)
}

/// How many training images must be loaded for a run of `n_images`: whole files, from the first.
pub fn pool(n_images: usize) -> usize {
    split(n_images).0.div_ceil(SHARD) * SHARD
}

/// The images of a run, where it has got to, and what it has measured so far.
pub struct Schedule {
    /// The images of this run, as positions in the training and the test set.
    pub train_idx: Vec<u32>,
    pub test_idx: Vec<u32>,
    /// Completed passes through the training images.
    pub epoch: usize,
    /// Training steps taken so far.
    pub steps: u64,
    /// (training, test) loss; entry 0 is the untrained network, entry e follows epoch e.
    /// From epoch 1 on the training value is the average over the epoch's batches, each measured
    /// just before its step, which is how a training loss is normally reported.
    pub loss: Vec<(f64, f64)>,
    /// (training, test) accuracy, entries as for `loss`.
    pub accuracy: Vec<(f64, f64)>,
    /// Test images counted by `[true digit][predicted digit]`, from the last finished test pass.
    pub confusion: [[u32; CLASSES]; CLASSES],
    /// Predicted digit of each test image of the run, from the last finished test pass.
    pub test_pred: Vec<u8>,
    phase: Phase,
    tally: Tally,
    train_result: (f64, f64),
    confusion_next: [[u32; CLASSES]; CLASSES],
    pred_next: Vec<u8>,
}

impl Schedule {
    /// Draw the images of a run. `train_loaded` and `test_loaded` say how many images of each
    /// set are available; the run uses what it can of them.
    pub fn new(n_images: usize, seed: u64, train_loaded: usize, test_loaded: usize) -> Schedule {
        let (n_train, n_test) = split(n_images);
        let mut rng = Rng::new(seed);
        let pick = |pool: usize, want: usize, rng: &mut Rng| {
            let mut idx: Vec<u32> = (0..pool as u32).collect();
            rng.shuffle(&mut idx);
            idx.truncate(want.min(pool));
            idx
        };
        let train_idx = pick(pool(n_images).min(train_loaded), n_train, &mut rng);
        let test_idx = pick(test_loaded, n_test, &mut rng);
        Schedule::from_indices(train_idx, test_idx)
    }

    /// A run on exactly these images: positions in the training set, in the order they are
    /// visited, and positions in the test set.
    pub fn from_indices(train_idx: Vec<u32>, test_idx: Vec<u32>) -> Schedule {
        Schedule {
            pred_next: vec![u8::MAX; test_idx.len()],
            test_pred: vec![u8::MAX; test_idx.len()],
            train_idx,
            test_idx,
            epoch: 0,
            steps: 0,
            loss: Vec::new(),
            accuracy: Vec::new(),
            confusion: [[0; CLASSES]; CLASSES],
            phase: Phase::FirstLook,
            tally: Tally::default(),
            train_result: (0.0, 0.0),
            confusion_next: [[0; CLASSES]; CLASSES],
        }
    }

    /// Forget everything measured; the images of the run stay.
    pub fn restart(&mut self) {
        self.epoch = 0;
        self.steps = 0;
        self.loss.clear();
        self.accuracy.clear();
        self.confusion = [[0; CLASSES]; CLASSES];
        self.test_pred = vec![u8::MAX; self.test_idx.len()];
        self.confusion_next = [[0; CLASSES]; CLASSES];
        self.phase = Phase::FirstLook;
        self.tally = Tally::default();
    }

    /// Whether the untrained network has been measured yet (the first entry of the history).
    pub fn ready(&self) -> bool {
        !self.loss.is_empty()
    }

    /// What is being done, and how far through it: for a progress read-out.
    pub fn progress(&self) -> (&'static str, f64) {
        let (name, total) = match self.phase {
            Phase::FirstLook => ("measuring the untrained network", self.train_idx.len()),
            Phase::Train => ("training", self.train_idx.len()),
            Phase::Test => ("testing", self.test_idx.len()),
        };
        (name, if total == 0 { 1.0 } else { self.tally.at as f64 / total as f64 })
    }

    /// The latest (training, test) loss and accuracy.
    pub fn latest(&self) -> Option<((f64, f64), (f64, f64))> {
        Some((*self.loss.last()?, *self.accuracy.last()?))
    }

    /// Do whole batches until at least `budget` images have been processed or an epoch ends.
    /// Returns (images processed, whether a history entry was just added).
    ///
    /// `step` is the model: given the data, the positions of a batch, whether to learn from it,
    /// and the number of the training step, it returns the loss summed over the batch (measured
    /// before any update) and the digit it read in each image.
    pub fn work(
        &mut self,
        train: &Digits,
        test: &Digits,
        budget: usize,
        batch: usize,
        step: &mut dyn FnMut(&Digits, &[u32], bool, u64) -> (f64, Vec<u8>),
    ) -> (usize, bool) {
        let mut done = 0;
        loop {
            let (data, idx_all) = if self.phase == Phase::Test { (test, &self.test_idx) } else { (train, &self.train_idx) };
            let size = if self.phase == Phase::Train { batch.max(1) } else { EVAL_CHUNK };
            let (start, end) = (self.tally.at, (self.tally.at + size).min(idx_all.len()));
            if start < end {
                let idx = &idx_all[start..end];
                let training = self.phase == Phase::Train;
                let (loss_sum, preds) = step(data, idx, training, self.steps);
                if training {
                    self.steps += 1;
                }
                self.tally.loss_sum += loss_sum;
                for (r, p) in preds.iter().enumerate() {
                    let truth = data.label(idx[r] as usize);
                    if *p == truth {
                        self.tally.correct += 1;
                    }
                    if self.phase == Phase::Test {
                        self.confusion_next[truth as usize][(*p as usize).min(CLASSES - 1)] += 1;
                        self.pred_next[start + r] = *p;
                    }
                }
                self.tally.at = end;
                done += idx.len();
            }
            if self.tally.at >= idx_all.len() {
                // The pass is over: note its result and move to the next one.
                let result = self.tally.mean();
                self.tally = Tally::default();
                if self.phase == Phase::Test {
                    self.loss.push((self.train_result.0, result.0));
                    self.accuracy.push((self.train_result.1, result.1));
                    self.confusion = self.confusion_next;
                    self.confusion_next = [[0; CLASSES]; CLASSES];
                    self.test_pred.clone_from(&self.pred_next);
                    if self.loss.len() > 1 {
                        self.epoch += 1;
                    }
                    self.phase = Phase::Train;
                    return (done, true);
                }
                self.train_result = result;
                self.phase = Phase::Test;
            }
            if done >= budget {
                return (done, false);
            }
        }
    }
}

/// The dense network of lecture 2 on the digits, with its run.
pub struct DigitsTrainer {
    pub cfg: DigitsConfig,
    pub net: Net,
    pub opt: OptState,
    pub sched: Schedule,
}

/// A trainer reads like its schedule: `trainer.loss`, `trainer.epoch`, `trainer.ready()`.
impl std::ops::Deref for DigitsTrainer {
    type Target = Schedule;
    fn deref(&self) -> &Schedule {
        &self.sched
    }
}

fn fresh_net(cfg: &DigitsConfig) -> Net {
    let mut rng = Rng::new(cfg.init_seed ^ 0xA5A5_5A5A_C3C3_3C3C);
    Net::new(&cfg.sizes(), cfg.activation, Activation::Linear, &cfg.skips, cfg.init, &mut rng)
}

/// The digit a row of outputs stands for.
pub fn predicted_digit(output: Output, row: &[f64]) -> u8 {
    match output {
        Output::OneNode => (row[0] * 9.0).round().clamp(0.0, 9.0) as u8,
        Output::TenNodes => {
            let mut best = 0;
            for k in 1..row.len() {
                if row[k] > row[best] {
                    best = k;
                }
            }
            best as u8
        }
    }
}

/// The network's inputs and targets for a batch of images.
fn batch_inputs(data: &Digits, idx: &[u32], output: Output) -> (Vec<f64>, Vec<f64>) {
    let classes = data.classes();
    let mut x = Vec::with_capacity(idx.len() * data.per_image());
    let mut y = vec![0.0; idx.len() * output.width(classes)];
    for (r, i) in idx.iter().enumerate() {
        let i = *i as usize;
        x.extend(data.image(i).iter().map(|p| data.value(*p)));
        match output {
            Output::OneNode => y[r] = data.label(i) as f64 / 9.0,
            Output::TenNodes => y[r * classes + data.label(i) as usize] = 1.0,
        }
    }
    (x, y)
}

/// Loss summed over the rows, and the predicted digit of each row.
fn score(output: Output, out: &[f64], y: &[f64], n: usize) -> (f64, Vec<u8>) {
    let width = if n == 0 { 1 } else { out.len() / n };
    let mut total = 0.0;
    let mut preds = Vec::with_capacity(n);
    let q = if output == Output::TenNodes { softmax_rows(out, n) } else { Vec::new() };
    for r in 0..n {
        let row = &out[r * width..(r + 1) * width];
        match output {
            Output::OneNode => total += (row[0] - y[r]).powi(2),
            Output::TenNodes => {
                for k in 0..width {
                    if y[r * width + k] != 0.0 {
                        total -= q[r * width + k].max(1e-300).ln();
                    }
                }
            }
        }
        preds.push(predicted_digit(output, row));
    }
    (total, preds)
}

impl DigitsTrainer {
    /// `train_loaded` and `test_loaded` say how many images of each set are available; the run
    /// uses what it can of them.
    pub fn new(cfg: DigitsConfig, train_loaded: usize, test_loaded: usize) -> DigitsTrainer {
        let sched = Schedule::new(cfg.n_images, cfg.seed, train_loaded, test_loaded);
        DigitsTrainer::with_schedule(cfg, sched)
    }

    /// The same network on a run whose images have been chosen by the caller.
    pub fn with_schedule(cfg: DigitsConfig, sched: Schedule) -> DigitsTrainer {
        assert!(cfg.batch >= 1);
        let net = fresh_net(&cfg);
        DigitsTrainer { opt: OptState::new(&net), net, sched, cfg }
    }

    /// Back to the starting weights and an empty history; the images of the run stay.
    pub fn reset_net(&mut self) {
        self.net = fresh_net(&self.cfg);
        self.opt = OptState::new(&self.net);
        self.sched.restart();
    }

    pub fn reset_optimiser(&mut self) {
        self.opt = OptState::new(&self.net);
    }

    /// Do whole batches until at least `budget` images have been processed or an epoch ends.
    /// Returns (images processed, whether a history entry was just added).
    pub fn work(&mut self, train: &Digits, test: &Digits, budget: usize) -> (usize, bool) {
        let DigitsTrainer { cfg, net, opt, sched } = self;
        assert_eq!((train.per_image(), train.classes()), (cfg.pixels, cfg.classes), "the images are not the ones this network was declared for");
        // A call never runs past the end of an epoch, so the rate of the epoch is fixed here.
        let lr = cfg.lr_at(sched.epoch);
        (opt.beta1, opt.beta2) = (cfg.beta1, cfg.beta2);
        sched.work(train, test, budget, cfg.batch, &mut |data, idx, training, _step| {
            let n = idx.len();
            let (x, y) = batch_inputs(data, idx, cfg.output);
            let cache = net.forward(&x, n);
            let scored = score(cfg.output, &cache.a[net.layers.len()], &y, n);
            if training {
                let (_, grads) = net.backward_loss(&cache, &y, cfg.output.loss());
                net.step(&grads, cfg.optimiser, opt, lr, cfg.penalty, cfg.rate);
            }
            scored
        })
    }

    /// Every activation of the network for one image: the input, each layer, the outputs.
    pub fn trace(&self, input: &[f64]) -> Cache {
        self.net.forward(input, 1)
    }

    /// What the network says about one image: ten probabilities, or the single output times 9
    /// (the digit it stands for, as a number that need not be whole).
    pub fn answer(&self, input: &[f64]) -> Vec<f64> {
        let out = self.net.predict(input, 1);
        match self.cfg.output {
            Output::OneNode => vec![out[0] * 9.0],
            Output::TenNodes => softmax_rows(&out, 1),
        }
    }
}
