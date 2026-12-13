//! A dense network: forward pass, backpropagation, and one step of gradient descent.
//!
//! Notation follows lecture 2. Layer l has weights W (one row per neuron) and biases b. For an
//! input a⁽ˡ⁻¹⁾ it computes the weighted sums z = W a⁽ˡ⁻¹⁾ + b and the activations a⁽ˡ⁾ = σ(z).
//! The loss is the mean squared error of lecture 2: for a batch of B examples,
//! L = (1/B) Σᵢ (ŷᵢ − yᵢ)².
//!
//! Skip connections (lecture 3) may join any two hidden layers of equal width: the output of the
//! earlier layer is added to the output of the later one, a⁽ʲ⁾ = σ(z⁽ʲ⁾) + a⁽ⁱ⁾ for a connection
//! from layer i to layer j. A layer may receive several.

use crate::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    Tanh,
    Relu,
    Sigmoid,
    Linear,
}

impl Activation {
    pub const ALL: [Activation; 4] = [Activation::Tanh, Activation::Relu, Activation::Sigmoid, Activation::Linear];

    /// σ(z)
    pub fn f(self, z: f64) -> f64 {
        match self {
            Activation::Tanh => z.tanh(),
            Activation::Relu => z.max(0.0),
            Activation::Sigmoid => 1.0 / (1.0 + (-z).exp()),
            Activation::Linear => z,
        }
    }

    /// σ′(z), written with the activation a = σ(z) where that is cheaper.
    pub fn df(self, z: f64, a: f64) -> f64 {
        match self {
            Activation::Tanh => 1.0 - a * a,
            Activation::Relu => {
                if z > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Activation::Sigmoid => a * (1.0 - a),
            Activation::Linear => 1.0,
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Activation::Tanh => "tanh",
            Activation::Relu => "relu",
            Activation::Sigmoid => "sigmoid",
            Activation::Linear => "linear",
        }
    }

    pub fn from_key(k: &str) -> Option<Activation> {
        Activation::ALL.iter().copied().find(|a| a.key() == k)
    }

    pub fn name(self) -> &'static str {
        match self {
            Activation::Tanh => "tanh",
            Activation::Relu => "ReLU",
            Activation::Sigmoid => "sigmoid",
            Activation::Linear => "linear",
        }
    }
}

/// Penalty on the weights (lecture 3). Biases are never penalised.
///   L1: λ Σ |w|      L2: λ Σ w²
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Penalty {
    None,
    L1,
    L2,
}

impl Penalty {
    pub fn key(self) -> &'static str {
        match self {
            Penalty::None => "none",
            Penalty::L1 => "l1",
            Penalty::L2 => "l2",
        }
    }

    pub fn from_key(k: &str) -> Option<Penalty> {
        [Penalty::None, Penalty::L1, Penalty::L2].into_iter().find(|p| p.key() == k)
    }
}

/// What the network's output is compared with its target by (lecture 2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Loss {
    /// Mean squared error: L = (1/B) Σᵢ Σₖ (ŷᵢₖ − yᵢₖ)².
    Mse,
    /// Softmax, then cross-entropy. The outputs zₖ become probabilities qₖ = exp(zₖ) / Σⱼ exp(zⱼ),
    /// and L = −(1/B) Σᵢ Σₖ yᵢₖ ln qᵢₖ. The output layer must be linear.
    CrossEntropy,
}

/// Softmax of each row of `z` (`n` rows), computed without overflow.
pub fn softmax_rows(z: &[f64], n: usize) -> Vec<f64> {
    let width = if n == 0 { 0 } else { z.len() / n };
    let mut q = vec![0.0; z.len()];
    for r in 0..n {
        let row = &z[r * width..(r + 1) * width];
        let top = row.iter().fold(f64::NEG_INFINITY, |m, v| m.max(*v));
        let mut total = 0.0;
        for (k, v) in row.iter().enumerate() {
            let e = (v - top).exp();
            q[r * width + k] = e;
            total += e;
        }
        for k in 0..width {
            q[r * width + k] /= total;
        }
    }
    q
}

/// Where the weights start (lecture 3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Init {
    /// Weights uniform on [-0.5, 0.5), biases 0.1: the same spread whatever the layer's width.
    Uniform,
    /// Xavier: weights normal with variance 2 / (n_in + n_out), biases 0. For tanh and sigmoid.
    Xavier,
    /// He: weights normal with variance 2 / n_in, biases 0. For ReLU.
    He,
    /// Everything zero. Every neuron of a layer then computes the same thing and gets the same
    /// gradient, so they can never become different: the network cannot learn.
    Zero,
}

impl Init {
    pub const ALL: [Init; 4] = [Init::Uniform, Init::Xavier, Init::He, Init::Zero];

    pub fn key(self) -> &'static str {
        match self {
            Init::Uniform => "uniform",
            Init::Xavier => "xavier",
            Init::He => "he",
            Init::Zero => "zero",
        }
    }

    pub fn from_key(k: &str) -> Option<Init> {
        Init::ALL.iter().copied().find(|i| i.key() == k)
    }

    pub fn name(self) -> &'static str {
        match self {
            Init::Uniform => "Uniform ±0.5",
            Init::Xavier => "Xavier",
            Init::He => "He",
            Init::Zero => "All zero",
        }
    }

    /// One starting weight of a layer with `n_in` inputs and `n_out` neurons.
    fn weight(self, n_in: usize, n_out: usize, rng: &mut Rng) -> f64 {
        match self {
            Init::Uniform => rng.range(-0.5, 0.5),
            Init::Xavier => rng.normal(0.0, (2.0 / (n_in + n_out) as f64).sqrt()),
            Init::He => rng.normal(0.0, (2.0 / n_in as f64).sqrt()),
            Init::Zero => 0.0,
        }
    }

    fn bias(self) -> f64 {
        match self {
            Init::Uniform => 0.1,
            _ => 0.0,
        }
    }
}

/// How a gradient becomes a change of the parameters (lecture 3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Optimiser {
    /// Mini-batch gradient descent: θ ← θ − η g.
    Sgd,
    /// Adam: running means of g and g², bias-corrected; a penalty enters through the gradient.
    Adam,
    /// AdamW: Adam on the data gradient, with the penalty applied as its own step.
    AdamW,
}

impl Optimiser {
    pub const ALL: [Optimiser; 3] = [Optimiser::Sgd, Optimiser::Adam, Optimiser::AdamW];

    pub fn key(self) -> &'static str {
        match self {
            Optimiser::Sgd => "sgd",
            Optimiser::Adam => "adam",
            Optimiser::AdamW => "adamw",
        }
    }

    pub fn from_key(k: &str) -> Option<Optimiser> {
        Optimiser::ALL.iter().copied().find(|o| o.key() == k)
    }

    pub fn name(self) -> &'static str {
        match self {
            Optimiser::Sgd => "SGD",
            Optimiser::Adam => "Adam",
            Optimiser::AdamW => "AdamW",
        }
    }
}

/// How the learning rate changes as training goes on (slide "Learning-rate schedule"). The rate
/// of an epoch is the chosen η times `factor`; it is constant inside an epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LrSchedule {
    Constant,
    /// Halve every so many epochs.
    Step(usize),
    /// Half a cosine from η down to zero over so many epochs, and zero from then on.
    Cosine(usize),
}

impl LrSchedule {
    /// The factor during the pass that follows `epoch` completed ones.
    pub fn factor(self, epoch: usize) -> f64 {
        match self {
            LrSchedule::Constant => 1.0,
            LrSchedule::Step(every) => 0.5_f64.powi((epoch / every.max(1)).min(1000) as i32),
            LrSchedule::Cosine(over) => {
                if epoch >= over {
                    0.0
                } else {
                    0.5 * (1.0 + (std::f64::consts::PI * epoch as f64 / over as f64).cos())
                }
            }
        }
    }

    /// Whether the schedule has brought the rate to zero: nothing can be learned after that.
    pub fn finished(self, epoch: usize) -> bool {
        matches!(self, LrSchedule::Cosine(over) if epoch >= over)
    }

    pub fn key(self) -> String {
        match self {
            LrSchedule::Constant => "constant".to_string(),
            LrSchedule::Step(n) => format!("step{n}"),
            LrSchedule::Cosine(n) => format!("cosine{n}"),
        }
    }

    pub fn from_key(k: &str) -> Option<LrSchedule> {
        if k == "constant" {
            return Some(LrSchedule::Constant);
        }
        let number = |rest: &str| rest.parse::<usize>().ok().filter(|n| (1..=10_000).contains(n));
        if let Some(rest) = k.strip_prefix("step") {
            return number(rest).map(LrSchedule::Step);
        }
        k.strip_prefix("cosine").and_then(number).map(LrSchedule::Cosine)
    }
}

pub const ADAM_BETA1: f64 = 0.9;
pub const ADAM_BETA2: f64 = 0.999;
pub const ADAM_EPS: f64 = 1e-8;

/// What Adam remembers between steps: the step count and the two running means, one entry per
/// parameter in `Net::flat_params` order.
#[derive(Clone, Debug, PartialEq)]
pub struct OptState {
    pub t: u64,
    pub m: Vec<f64>,
    pub v: Vec<f64>,
    /// The bias corrections 1 − β₁ᵗ and 1 − β₂ᵗ, and the t they were worked out for.
    pub corrections: (u64, f64, f64),
    /// How much of the past the two running means keep. The defaults are those of the paper.
    pub beta1: f64,
    pub beta2: f64,
}

impl OptState {
    /// A fresh state for `n` parameters.
    pub fn zeros(n: usize) -> OptState {
        OptState { t: 0, m: vec![0.0; n], v: vec![0.0; n], corrections: (0, 0.0, 0.0), beta1: ADAM_BETA1, beta2: ADAM_BETA2 }
    }
}

impl OptState {
    pub fn new(net: &Net) -> OptState {
        OptState::zeros(net.n_params())
    }
}

/// Derivative of the penalty with respect to one weight, divided by λ.
fn penalty_grad(penalty: Penalty, w: f64) -> f64 {
    match penalty {
        Penalty::None => 0.0,
        Penalty::L2 => 2.0 * w,
        Penalty::L1 => {
            if w > 0.0 {
                1.0
            } else if w < 0.0 {
                -1.0
            } else {
                0.0
            }
        }
    }
}

/// The penalty as a step of its own, applied to a weight `w1` that has already taken its data step.
///   L2: w ← w − η λ 2w        L1: w ← w − η λ sign(w), stopping at zero instead of crossing it.
fn penalty_step(penalty: Penalty, w1: f64, lr: f64, rate: f64) -> f64 {
    match penalty {
        Penalty::None => w1,
        Penalty::L2 => w1 - lr * rate * 2.0 * w1,
        Penalty::L1 => {
            let w2 = w1 - lr * rate * penalty_grad(Penalty::L1, w1);
            if w1 * w2 < 0.0 {
                0.0
            } else {
                w2
            }
        }
    }
}

/// The penalty's derivative and its separate step, for models outside this module.
pub fn penalty_gradient(penalty: Penalty, w: f64) -> f64 {
    penalty_grad(penalty, w)
}

pub fn penalty_step_for(penalty: Penalty, w1: f64, lr: f64, rate: f64) -> f64 {
    penalty_step(penalty, w1, lr, rate)
}

/// Adam's update for the parameter at position `at`, for the step count already in `state.t`:
/// updates the two running means and returns m̂ / (√v̂ + ε), which the caller multiplies by η.
pub fn adam_step(state: &mut OptState, at: usize, grad: f64) -> f64 {
    let t = state.t.min(i32::MAX as u64) as i32;
    let (b1, b2) = (state.beta1, state.beta2);
    if state.corrections.0 != state.t {
        state.corrections = (state.t, 1.0 - b1.powi(t), 1.0 - b2.powi(t));
    }
    let (_, c1, c2) = state.corrections;
    state.m[at] = b1 * state.m[at] + (1.0 - b1) * grad;
    state.v[at] = b2 * state.v[at] + (1.0 - b2) * grad * grad;
    (state.m[at] / c1) / ((state.v[at] / c2).sqrt() + ADAM_EPS)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Layer {
    pub n_in: usize,
    pub n_out: usize,
    /// Weights, row-major: `w[j * n_in + k]` joins input k to neuron j.
    pub w: Vec<f64>,
    pub b: Vec<f64>,
    pub act: Activation,
    /// Skip connections arriving here: the earlier layers whose outputs are added to this
    /// layer's output, as positions in `Net::layers`.
    pub skip_from: Vec<usize>,
}

impl Layer {
    pub fn weight(&self, j: usize, k: usize) -> f64 {
        self.w[j * self.n_in + k]
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Net {
    pub layers: Vec<Layer>,
}

/// Everything the forward pass computed, kept for the backward pass and for drawing.
/// `a[0]` is the input; `a[l + 1]` and `z[l]` belong to layer l. Each is `n` rows, one per example.
#[derive(Clone, Debug)]
pub struct Cache {
    pub n: usize,
    pub a: Vec<Vec<f64>>,
    pub z: Vec<Vec<f64>>,
}

/// Gradient of the batch loss with respect to every weight and bias, shaped like the network.
#[derive(Clone, Debug)]
pub struct Grads {
    pub w: Vec<Vec<f64>>,
    pub b: Vec<Vec<f64>>,
}

impl Net {
    /// The skip connections a network of these layer widths can carry, out of those asked for:
    /// from an earlier hidden layer to a later one of the same width. Sorted, without repeats.
    /// Layers are counted from 0, the first hidden layer.
    pub fn valid_skips(sizes: &[usize], asked: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let hidden = sizes.len().saturating_sub(2);
        let mut ok: Vec<(usize, usize)> = asked.iter().copied().filter(|(i, j)| i < j && *j < hidden && sizes[i + 1] == sizes[j + 1]).collect();
        ok.sort();
        ok.dedup();
        ok
    }

    /// Every skip connection these widths allow.
    pub fn all_skips(sizes: &[usize]) -> Vec<(usize, usize)> {
        let hidden = sizes.len().saturating_sub(2);
        let every: Vec<(usize, usize)> = (0..hidden).flat_map(|i| (i + 1..hidden).map(move |j| (i, j))).collect();
        Self::valid_skips(sizes, &every)
    }

    /// The skip connections between neighbouring hidden layers of equal width.
    pub fn adjacent_skips(sizes: &[usize]) -> Vec<(usize, usize)> {
        Self::all_skips(sizes).into_iter().filter(|(i, j)| i + 1 == *j).collect()
    }

    /// `sizes` lists the width of every layer, input first; `init` says where the weights start;
    /// `skips` lists skip connections as (from, to) hidden layers. Those that cannot be built
    /// (see `valid_skips`) are left out.
    pub fn new(sizes: &[usize], hidden: Activation, output: Activation, skips: &[(usize, usize)], init: Init, rng: &mut Rng) -> Net {
        assert!(sizes.len() >= 2, "a network needs an input and an output layer");
        let last = sizes.len() - 2;
        let skips = Self::valid_skips(sizes, skips);
        let layers = (0..sizes.len() - 1)
            .map(|l| {
                let (n_in, n_out) = (sizes[l], sizes[l + 1]);
                Layer {
                    n_in,
                    n_out,
                    w: (0..n_in * n_out).map(|_| init.weight(n_in, n_out, rng)).collect(),
                    b: vec![init.bias(); n_out],
                    act: if l == last { output } else { hidden },
                    skip_from: skips.iter().filter(|(_, j)| *j == l).map(|(i, _)| *i).collect(),
                }
            })
            .collect();
        Net { layers }
    }

    pub fn n_inputs(&self) -> usize {
        self.layers[0].n_in
    }

    pub fn n_outputs(&self) -> usize {
        self.layers[self.layers.len() - 1].n_out
    }

    /// Number of trainable numbers: every weight and every bias.
    pub fn n_params(&self) -> usize {
        self.layers.iter().map(|l| l.w.len() + l.b.len()).sum()
    }

    /// Forward pass for `n` examples stored row by row in `x`.
    pub fn forward(&self, x: &[f64], n: usize) -> Cache {
        assert_eq!(x.len(), n * self.n_inputs(), "input has the wrong shape");
        let mut a: Vec<Vec<f64>> = Vec::with_capacity(self.layers.len() + 1);
        let mut zs: Vec<Vec<f64>> = Vec::with_capacity(self.layers.len());
        a.push(x.to_vec());
        for layer in &self.layers {
            let input = &a[a.len() - 1];
            let mut z = vec![0.0; n * layer.n_out];
            for s in 0..n {
                let xi = &input[s * layer.n_in..(s + 1) * layer.n_in];
                for j in 0..layer.n_out {
                    let row = &layer.w[j * layer.n_in..(j + 1) * layer.n_in];
                    let mut acc = layer.b[j];
                    for k in 0..layer.n_in {
                        acc += row[k] * xi[k];
                    }
                    z[s * layer.n_out + j] = acc;
                }
            }
            let mut out: Vec<f64> = z.iter().map(|&v| layer.act.f(v)).collect();
            for from in &layer.skip_from {
                // The output of layer `from` is a[from + 1].
                for (o, earlier) in out.iter_mut().zip(&a[from + 1]) {
                    *o += earlier;
                }
            }
            zs.push(z);
            a.push(out);
        }
        Cache { n, a, z: zs }
    }

    /// Network output for `n` examples: `n` rows of `n_outputs` numbers.
    pub fn predict(&self, x: &[f64], n: usize) -> Vec<f64> {
        let mut c = self.forward(x, n);
        c.a.pop().unwrap()
    }

    /// Mean loss over `n` examples, without any penalty.
    pub fn loss(&self, x: &[f64], y: &[f64], n: usize) -> f64 {
        if n == 0 {
            return 0.0;
        }
        let out = self.predict(x, n);
        out.iter().zip(y).map(|(o, t)| (o - t) * (o - t)).sum::<f64>() / n as f64
    }

    /// Backpropagation for the mean squared error. See `backward_loss`.
    pub fn backward(&self, c: &Cache, y: &[f64]) -> (f64, Grads) {
        self.backward_loss(c, y, Loss::Mse)
    }

    /// Backpropagation. Returns the mean loss of the batch and its gradient.
    ///
    /// `g` is ∂L/∂a for the layer in hand. At the output it is 2 (ŷ − y) / B for the mean squared
    /// error, and (q − y) / B for softmax with cross-entropy (q the softmax of the outputs).
    /// For each layer, from the last to the first:
    ///   δ = g σ′(z)                 (∂L/∂z)
    ///   ∂L/∂W = δ aᵀ,  ∂L/∂b = δ    (a is the layer's input)
    ///   g ← Wᵀ δ                    (∂L/∂a of the layer below)
    /// A skip connection from layer i to layer j carries g of layer j, unchanged, back to the
    /// output of layer i, where it is added to what arrives there along the main path.
    pub fn backward_loss(&self, c: &Cache, y: &[f64], kind: Loss) -> (f64, Grads) {
        let n = c.n;
        let nl = self.layers.len();
        let out = &c.a[nl];
        assert_eq!(y.len(), out.len(), "targets have the wrong shape");

        let mut loss = 0.0;
        let mut g = vec![0.0; out.len()];
        match kind {
            Loss::Mse => {
                for i in 0..out.len() {
                    let e = out[i] - y[i];
                    loss += e * e;
                    g[i] = 2.0 * e / n as f64;
                }
            }
            Loss::CrossEntropy => {
                assert_eq!(self.layers[nl - 1].act, Activation::Linear, "cross-entropy needs a linear output layer");
                let q = softmax_rows(out, n);
                for i in 0..out.len() {
                    if y[i] != 0.0 {
                        loss -= y[i] * q[i].max(1e-300).ln();
                    }
                    g[i] = (q[i] - y[i]) / n as f64;
                }
            }
        }
        loss /= n as f64;
        (loss, self.backward_inner(c, g, false).0)
    }

    /// Backpropagation from a gradient given at the output: `g` is ∂L/∂a of the last layer, `n`
    /// rows of `n_outputs`. Returns the gradient of every weight and bias, and ∂L/∂x, the
    /// gradient with respect to the network's input. This is what joins two networks: the
    /// decoder of an autoencoder hands ∂L/∂z back to its encoder.
    pub fn backward_from(&self, c: &Cache, g: Vec<f64>) -> (Grads, Vec<f64>) {
        assert_eq!(g.len(), c.a[self.layers.len()].len(), "the output gradient has the wrong shape");
        let (grads, input) = self.backward_inner(c, g, true);
        (grads, input.expect("asked for"))
    }

    /// As `backward_from`, without the gradient with respect to the input (which costs as much
    /// again as the first layer's own gradient, and an encoder has no use for it).
    pub fn backward_given(&self, c: &Cache, g: Vec<f64>) -> Grads {
        assert_eq!(g.len(), c.a[self.layers.len()].len(), "the output gradient has the wrong shape");
        self.backward_inner(c, g, false).0
    }

    fn backward_inner(&self, c: &Cache, mut g: Vec<f64>, want_input: bool) -> (Grads, Option<Vec<f64>>) {
        let n = c.n;
        let nl = self.layers.len();
        let mut gw: Vec<Vec<f64>> = vec![Vec::new(); nl];
        let mut gb: Vec<Vec<f64>> = vec![Vec::new(); nl];
        // What has arrived at each layer's output across skip connections from later layers.
        let mut across: Vec<Vec<f64>> = vec![Vec::new(); nl];
        for li in (0..nl).rev() {
            let layer = &self.layers[li];
            let input = &c.a[li];
            let z = &c.z[li];
            for (gi, more) in g.iter_mut().zip(&across[li]) {
                *gi += more;
            }
            for from in &layer.skip_from {
                if across[*from].is_empty() {
                    across[*from] = g.clone();
                } else {
                    for (sum, gi) in across[*from].iter_mut().zip(&g) {
                        *sum += gi;
                    }
                }
            }
            let mut delta = vec![0.0; z.len()];
            for i in 0..z.len() {
                // Where skip connections arrive, the stored output is σ(z) plus what they added, so σ(z) is recomputed.
                let sigma = if layer.skip_from.is_empty() { c.a[li + 1][i] } else { layer.act.f(z[i]) };
                delta[i] = g[i] * layer.act.df(z[i], sigma);
            }
            let mut w = vec![0.0; layer.n_out * layer.n_in];
            let mut b = vec![0.0; layer.n_out];
            for s in 0..n {
                let xi = &input[s * layer.n_in..(s + 1) * layer.n_in];
                for j in 0..layer.n_out {
                    let d = delta[s * layer.n_out + j];
                    b[j] += d;
                    let row = &mut w[j * layer.n_in..(j + 1) * layer.n_in];
                    for k in 0..layer.n_in {
                        row[k] += d * xi[k];
                    }
                }
            }
            if li > 0 || want_input {
                let mut below = vec![0.0; n * layer.n_in];
                for s in 0..n {
                    for j in 0..layer.n_out {
                        let d = delta[s * layer.n_out + j];
                        let row = &layer.w[j * layer.n_in..(j + 1) * layer.n_in];
                        for k in 0..layer.n_in {
                            below[s * layer.n_in + k] += d * row[k];
                        }
                    }
                }
                g = below;
            }
            gw[li] = w;
            gb[li] = b;
        }
        (Grads { w: gw, b: gb }, want_input.then_some(g))
    }

    /// One step of gradient descent with learning rate `lr`, then the penalty step.
    ///
    /// Data step:     w ← w − η ∂L/∂w,   b ← b − η ∂L/∂b
    /// Penalty step:  L2: w ← w − η λ 2w        L1: w ← w − η λ sign(w),
    /// and an L1 step that would carry a weight across zero stops it at zero. That is what makes
    /// L1 produce weights that are exactly zero.
    pub fn sgd_step(&mut self, g: &Grads, lr: f64, penalty: Penalty, rate: f64) {
        for (li, layer) in self.layers.iter_mut().enumerate() {
            for (w, gw) in layer.w.iter_mut().zip(&g.w[li]) {
                *w = penalty_step(penalty, *w - lr * gw, lr, rate);
            }
            for (b, gb) in layer.b.iter_mut().zip(&g.b[li]) {
                *b -= lr * gb;
            }
        }
    }

    /// One optimiser step.
    ///
    /// Adam keeps m ← β₁ m + (1 − β₁) g and v ← β₂ v + (1 − β₂) g², corrects their start-up bias,
    /// m̂ = m / (1 − β₁ᵗ), v̂ = v / (1 − β₂ᵗ), and moves θ ← θ − η m̂ / (√v̂ + ε).
    ///
    /// The two Adams differ only in where the penalty goes. Adam adds λ ∂P/∂w to the gradient,
    /// so the penalty is rescaled by 1/√v̂ like everything else. AdamW leaves the gradient alone
    /// and applies the penalty as the separate step that gradient descent uses.
    pub fn step(&mut self, g: &Grads, opt: Optimiser, state: &mut OptState, lr: f64, penalty: Penalty, rate: f64) {
        if opt == Optimiser::Sgd {
            return self.sgd_step(g, lr, penalty, rate);
        }
        assert_eq!(state.m.len(), self.n_params(), "optimiser state does not fit the network");
        state.t += 1;
        let (b1, b2) = (state.beta1, state.beta2);
        let c1 = 1.0 - b1.powi(state.t.min(i32::MAX as u64) as i32);
        let c2 = 1.0 - b2.powi(state.t.min(i32::MAX as u64) as i32);
        let mut adam = |at: usize, grad: f64| -> f64 {
            state.m[at] = b1 * state.m[at] + (1.0 - b1) * grad;
            state.v[at] = b2 * state.v[at] + (1.0 - b2) * grad * grad;
            (state.m[at] / c1) / ((state.v[at] / c2).sqrt() + ADAM_EPS)
        };
        let mut at = 0;
        for (li, layer) in self.layers.iter_mut().enumerate() {
            for (w, gw) in layer.w.iter_mut().zip(&g.w[li]) {
                if opt == Optimiser::Adam {
                    *w -= lr * adam(at, gw + rate * penalty_grad(penalty, *w));
                } else {
                    *w = penalty_step(penalty, *w - lr * adam(at, *gw), lr, rate);
                }
                at += 1;
            }
            for (b, gb) in layer.b.iter_mut().zip(&g.b[li]) {
                *b -= lr * adam(at, *gb);
                at += 1;
            }
        }
    }

    /// Value of the penalty term divided by λ: Σ|w| or Σw².
    pub fn penalty_sum(&self, penalty: Penalty) -> f64 {
        let ws = self.layers.iter().flat_map(|l| l.w.iter());
        match penalty {
            Penalty::None => 0.0,
            Penalty::L1 => ws.map(|w| w.abs()).sum(),
            Penalty::L2 => ws.map(|w| w * w).sum(),
        }
    }

    /// All parameters in one vector: for each layer its weights, then its biases.
    pub fn flat_params(&self) -> Vec<f64> {
        let mut v = Vec::with_capacity(self.n_params());
        for l in &self.layers {
            v.extend_from_slice(&l.w);
            v.extend_from_slice(&l.b);
        }
        v
    }

    /// Inverse of `flat_params`.
    pub fn set_flat_params(&mut self, v: &[f64]) {
        assert_eq!(v.len(), self.n_params());
        let mut at = 0;
        for l in &mut self.layers {
            let nw = l.w.len();
            l.w.copy_from_slice(&v[at..at + nw]);
            at += nw;
            let nb = l.b.len();
            l.b.copy_from_slice(&v[at..at + nb]);
            at += nb;
        }
    }
}

impl Grads {
    /// Same order as `Net::flat_params`.
    pub fn flat(&self) -> Vec<f64> {
        let mut v = Vec::new();
        for (w, b) in self.w.iter().zip(&self.b) {
            v.extend_from_slice(w);
            v.extend_from_slice(b);
        }
        v
    }
}
