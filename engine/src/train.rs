//! One training run: the data, the network, and the loop that joins them.

use crate::data::{featurise, generate, Dataset, Feature, Point};
use crate::net::{Activation, Cache, Init, Net, OptState, Optimiser, Penalty};
use crate::rng::Rng;

/// Everything that defines a run. Two runs with equal configurations are identical, step for step.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub dataset: Dataset,
    /// 0 to 0.5.
    pub noise: f64,
    pub n_points: usize,
    /// Fraction of the points used for training; the rest are held out for validation.
    pub train_frac: f64,
    /// Seed of the data: which points are drawn and how they are split.
    pub seed: u64,
    /// Seed of the starting weights, separate so that either can be redrawn alone.
    pub init_seed: u64,
    pub init: Init,
    pub features: Vec<Feature>,
    /// Width of each hidden layer.
    pub hidden: Vec<usize>,
    pub activation: Activation,
    pub lr: f64,
    pub batch: usize,
    pub penalty: Penalty,
    pub rate: f64,
    pub optimiser: Optimiser,
    /// Skip connections as (from, to) hidden layers, counted from 0. Only pairs of equal width are built.
    pub skips: Vec<(usize, usize)>,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            dataset: Dataset::Circle,
            noise: 0.0,
            n_points: 500,
            train_frac: 0.5,
            seed: 1,
            init_seed: 1,
            init: Init::Uniform,
            features: vec![Feature::X, Feature::Y],
            hidden: vec![4, 2],
            activation: Activation::Tanh,
            lr: 0.03,
            batch: 10,
            penalty: Penalty::None,
            rate: 0.0,
            optimiser: Optimiser::Sgd,
            skips: Vec::new(),
        }
    }
}

impl Config {
    /// Layer widths, input first.
    pub fn sizes(&self) -> Vec<usize> {
        let mut s = vec![self.features.len()];
        s.extend_from_slice(&self.hidden);
        s.push(1);
        s
    }

    /// The output neuron squashes to (-1, 1) for the two-class problems and is linear for regression.
    pub fn output_activation(&self) -> Activation {
        if self.dataset.is_regression() {
            Activation::Linear
        } else {
            Activation::Tanh
        }
    }
}

pub struct Trainer {
    pub cfg: Config,
    pub net: Net,
    /// What the optimiser remembers between steps (used by Adam and AdamW).
    pub opt: OptState,
    pub train: Vec<Point>,
    pub test: Vec<Point>,
    x_train: Vec<f64>,
    y_train: Vec<f64>,
    x_test: Vec<f64>,
    y_test: Vec<f64>,
    /// Passes through the training set so far.
    pub epoch: usize,
    /// (training loss, validation loss) after each epoch; entry 0 is the untrained network.
    pub history: Vec<(f64, f64)>,
}

fn positions(pts: &[Point]) -> Vec<(f64, f64)> {
    pts.iter().map(|p| (p.x, p.y)).collect()
}

impl Trainer {
    pub fn new(cfg: Config) -> Trainer {
        assert!(!cfg.features.is_empty(), "at least one input feature is needed");
        assert!(cfg.batch >= 1);
        let mut rng = Rng::new(cfg.seed);
        let mut pts = generate(cfg.dataset, cfg.n_points, cfg.noise, &mut rng);
        rng.shuffle(&mut pts);
        let n_train = ((cfg.n_points as f64 * cfg.train_frac).round() as usize).clamp(1, cfg.n_points);
        let test = pts.split_off(n_train);
        let net = Self::fresh_net(&cfg);
        let mut t = Trainer {
            opt: OptState::new(&net),
            x_train: Vec::new(),
            y_train: Vec::new(),
            x_test: Vec::new(),
            y_test: Vec::new(),
            train: pts,
            test,
            net,
            cfg,
            epoch: 0,
            history: Vec::new(),
        };
        t.refresh_matrices();
        t.history.push(t.losses());
        t
    }

    fn fresh_net(cfg: &Config) -> Net {
        let mut rng = Rng::new(cfg.init_seed ^ 0xA5A5_5A5A_C3C3_3C3C);
        Net::new(&cfg.sizes(), cfg.activation, cfg.output_activation(), &cfg.skips, cfg.init, &mut rng)
    }

    fn refresh_matrices(&mut self) {
        self.x_train = featurise(&positions(&self.train), &self.cfg.features);
        self.y_train = self.train.iter().map(|p| p.label).collect();
        self.x_test = featurise(&positions(&self.test), &self.cfg.features);
        self.y_test = self.test.iter().map(|p| p.label).collect();
    }

    /// Back to epoch 0 with the starting weights; the data stay as they are.
    pub fn reset_net(&mut self) {
        self.net = Self::fresh_net(&self.cfg);
        self.opt = OptState::new(&self.net);
        self.epoch = 0;
        self.history.clear();
        self.history.push(self.losses());
    }

    /// Forget the optimiser's running means; the weights stay. Used when the optimiser is changed mid-run.
    pub fn reset_optimiser(&mut self) {
        self.opt = OptState::new(&self.net);
    }

    /// One pass through the training set, one optimiser step per batch, batches taken in order.
    pub fn step_epoch(&mut self) {
        let n = self.train.len();
        let d = self.net.n_inputs();
        let mut start = 0;
        while start < n {
            let end = (start + self.cfg.batch).min(n);
            let cache = self.net.forward(&self.x_train[start * d..end * d], end - start);
            let (_, grads) = self.net.backward(&cache, &self.y_train[start..end]);
            self.net.step(&grads, self.cfg.optimiser, &mut self.opt, self.cfg.lr, self.cfg.penalty, self.cfg.rate);
            start = end;
        }
        self.epoch += 1;
        self.history.push(self.losses());
    }

    /// (training loss, validation loss) of the current network, without the penalty term.
    pub fn losses(&self) -> (f64, f64) {
        (
            self.net.loss(&self.x_train, &self.y_train, self.train.len()),
            self.net.loss(&self.x_test, &self.y_test, self.test.len()),
        )
    }

    /// Fraction of points on the right side of zero: (training, validation). Classification only.
    pub fn accuracy(&self) -> (f64, f64) {
        let acc = |x: &[f64], y: &[f64]| {
            if y.is_empty() {
                return 0.0;
            }
            let out = self.net.predict(x, y.len());
            out.iter().zip(y).filter(|(o, t)| (**o >= 0.0) == (**t >= 0.0)).count() as f64 / y.len() as f64
        };
        (acc(&self.x_train, &self.y_train), acc(&self.x_test, &self.y_test))
    }

    /// Network output at each data point: (training, validation).
    pub fn predictions(&self) -> (Vec<f64>, Vec<f64>) {
        (self.net.predict(&self.x_train, self.train.len()), self.net.predict(&self.x_test, self.test.len()))
    }

    /// Forward pass on a regular grid over [x0, x1] × [y0, y1], `nx` by `ny` cell centres, rows
    /// from y1 (top) down to y0. The cache holds every neuron's value at every grid point.
    pub fn eval_grid(&self, x0: f64, x1: f64, y0: f64, y1: f64, nx: usize, ny: usize) -> Cache {
        let mut xy = Vec::with_capacity(nx * ny);
        for r in 0..ny {
            let y = y1 - (r as f64 + 0.5) / ny as f64 * (y1 - y0);
            for c in 0..nx {
                let x = x0 + (c as f64 + 0.5) / nx as f64 * (x1 - x0);
                xy.push((x, y));
            }
        }
        self.net.forward(&featurise(&xy, &self.cfg.features), nx * ny)
    }

    /// Network output at one position.
    pub fn output_at(&self, x: f64, y: f64) -> f64 {
        self.net.predict(&featurise(&[(x, y)], &self.cfg.features), 1)[0]
    }

    pub fn train_matrices(&self) -> (&[f64], &[f64]) {
        (&self.x_train, &self.y_train)
    }

    pub fn test_matrices(&self) -> (&[f64], &[f64]) {
        (&self.x_test, &self.y_test)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_configurations_give_identical_runs() {
        let mut a = Trainer::new(Config::default());
        let mut b = Trainer::new(Config::default());
        for _ in 0..5 {
            a.step_epoch();
            b.step_epoch();
        }
        assert_eq!(a.net, b.net);
        assert_eq!(a.history, b.history);
        assert_eq!(a.history.len(), 6);
    }

    #[test]
    fn the_split_respects_the_training_fraction() {
        let t = Trainer::new(Config { train_frac: 0.7, ..Config::default() });
        assert_eq!(t.train.len(), 350);
        assert_eq!(t.test.len(), 150);
    }

    #[test]
    fn training_learns_the_circle() {
        let mut t = Trainer::new(Config { hidden: vec![4], ..Config::default() });
        let before = t.losses().0;
        for _ in 0..200 {
            t.step_epoch();
        }
        let (train, test) = t.losses();
        assert!(train < 0.2 * before, "training loss {before} -> {train}");
        assert!(t.accuracy().1 > 0.95, "validation accuracy {} (loss {test})", t.accuracy().1);
    }

    #[test]
    fn reset_restores_the_starting_network() {
        let mut t = Trainer::new(Config::default());
        let start = t.net.clone();
        t.step_epoch();
        assert_ne!(t.net, start);
        t.reset_net();
        assert_eq!(t.net, start);
        assert_eq!(t.epoch, 0);
    }
}
