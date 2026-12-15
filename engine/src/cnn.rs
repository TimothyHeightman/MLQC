//! A small convolutional network for the digits (lecture 3).
//!
//!   image 1 × 28 × 28
//!     → up to two blocks:  convolution → activation → pooling
//!     → flatten → an optional dense layer (with dropout) → ten outputs → softmax, cross-entropy
//!
//! A convolution slides a small window over its input. For window G (one per output map f and
//! input map c), stride s and padding p:
//!
//!   z[f][i][j] = b[f] + Σ_c Σ_m Σ_n G[f][c][m][n] · x[c][i·s + m − p][j·s + n − p]
//!
//! with x taken as zero outside the image. The same window is used at every position (weight
//! sharing): a block has `filters × channels × window²` weights whatever the size of the image.
//!
//! Everything is computed one image at a time, in double precision. The inner loops run along
//! image rows, which is what lets the compiler turn them into vector instructions.

use crate::digits::{Digits, Schedule, CLASSES, SIDE};
use crate::net::{adam_step, penalty_step_for, softmax_rows, Activation, Init, LrSchedule, OptState, Optimiser, Penalty, ADAM_BETA1, ADAM_BETA2};
use crate::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pool {
    None,
    /// The largest value of each 2 × 2 square.
    Max,
    /// The mean of each 2 × 2 square.
    Avg,
}

impl Pool {
    pub const ALL: [Pool; 3] = [Pool::None, Pool::Max, Pool::Avg];

    pub fn key(self) -> &'static str {
        match self {
            Pool::None => "none",
            Pool::Max => "max",
            Pool::Avg => "avg",
        }
    }

    pub fn from_key(k: &str) -> Option<Pool> {
        Pool::ALL.iter().copied().find(|p| p.key() == k)
    }
}

/// One convolution block as the controls describe it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Block {
    /// Number of windows, and so of output maps.
    pub filters: usize,
    /// Side of the window: 3, 5 or 7.
    pub window: usize,
    pub stride: usize,
    /// Pad with zeros so that (at stride 1) the output is as large as the input.
    pub same: bool,
    pub pool: Pool,
}

/// Channels, height, width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub c: usize,
    pub h: usize,
    pub w: usize,
}

impl Shape {
    pub fn len(&self) -> usize {
        self.c * self.h * self.w
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CnnConfig {
    pub n_images: usize,
    pub seed: u64,
    pub init_seed: u64,
    pub init: Init,
    pub blocks: Vec<Block>,
    /// Width of the dense layer between the last block and the outputs; 0 for none.
    pub dense: usize,
    pub activation: Activation,
    pub lr: f64,
    pub batch: usize,
    pub penalty: Penalty,
    pub rate: f64,
    pub optimiser: Optimiser,
    /// Probability that a unit of the dense layer is switched off during a training step.
    pub dropout: f64,
    /// Skip connections between blocks, as (from, to). Only blocks with outputs of equal shape can be joined.
    pub skips: Vec<(usize, usize)>,
    /// Side of the square input image and number of classes: 28 and 10 for the digits.
    pub side: usize,
    pub classes: usize,
    /// Adam's two memories, and how the learning rate changes with the epochs.
    pub beta1: f64,
    pub beta2: f64,
    pub schedule: LrSchedule,
}

impl Default for CnnConfig {
    /// In the manner of LeNet: 6 windows of 5 × 5, pool, 16 windows of 5 × 5, pool, dense 32.
    fn default() -> Self {
        CnnConfig {
            n_images: 10_000,
            seed: 1,
            init_seed: 1,
            init: Init::He,
            blocks: vec![
                Block { filters: 6, window: 5, stride: 1, same: false, pool: Pool::Max },
                Block { filters: 16, window: 5, stride: 1, same: false, pool: Pool::Max },
            ],
            dense: 32,
            activation: Activation::Relu,
            lr: 0.003,
            batch: 32,
            penalty: Penalty::None,
            rate: 0.0,
            optimiser: Optimiser::Adam,
            dropout: 0.0,
            skips: Vec::new(),
            side: SIDE,
            classes: CLASSES,
            beta1: ADAM_BETA1,
            beta2: ADAM_BETA2,
            schedule: LrSchedule::Constant,
        }
    }
}

/// Output size of a window of side `k` sliding with stride `s` over `n` cells, and the padding
/// before the first cell. With `same`, the output has ⌈n / s⌉ cells and the padding is split with
/// the smaller half first (the convention of TensorFlow and JAX).
pub fn conv_out(n: usize, k: usize, s: usize, same: bool) -> Option<(usize, usize)> {
    if s == 0 || k == 0 {
        return None;
    }
    if same {
        let out = n.div_ceil(s);
        let total = ((out.max(1) - 1) * s + k).saturating_sub(n);
        (out > 0).then_some((out, total / 2))
    } else {
        (n >= k).then(|| ((n - k) / s + 1, 0))
    }
}

/// What a block makes of its input: the maps after the convolution, and after pooling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stage {
    pub input: Shape,
    pub conv: Shape,
    pub out: Shape,
    pub pad: usize,
}

impl CnnConfig {
    /// The shapes through the blocks, or `None` if a block cannot be built (a window larger than
    /// the map it would slide over, or a map too small to pool).
    pub fn stages(&self) -> Option<Vec<Stage>> {
        let mut shape = Shape { c: 1, h: self.side, w: self.side };
        let mut stages = Vec::new();
        for b in &self.blocks {
            if b.filters == 0 {
                return None;
            }
            let (h, pad) = conv_out(shape.h, b.window, b.stride, b.same)?;
            let (w, _) = conv_out(shape.w, b.window, b.stride, b.same)?;
            let conv = Shape { c: b.filters, h, w };
            let out = match b.pool {
                Pool::None => conv,
                _ if h >= 2 && w >= 2 => Shape { c: b.filters, h: h / 2, w: w / 2 },
                _ => return None,
            };
            stages.push(Stage { input: shape, conv, out, pad });
            shape = out;
        }
        Some(stages)
    }

    /// The skip connections that can be built: from an earlier block to a later one whose output has the same shape.
    pub fn valid_skips(&self) -> Vec<(usize, usize)> {
        let Some(stages) = self.stages() else { return Vec::new() };
        let mut ok: Vec<(usize, usize)> = self.skips.iter().copied().filter(|(i, j)| i < j && *j < stages.len() && stages[*i].out == stages[*j].out).collect();
        ok.sort();
        ok.dedup();
        ok
    }

    /// Number of trainable numbers, without building the network.
    pub fn n_params(&self) -> Option<usize> {
        let stages = self.stages()?;
        let mut n = 0;
        for (b, s) in self.blocks.iter().zip(&stages) {
            n += b.filters * s.input.c * b.window * b.window + b.filters;
        }
        let flat = stages.last().map_or(self.side * self.side, |s| s.out.len());
        let head = if self.dense > 0 { flat * self.dense + self.dense + self.dense * self.classes } else { flat * self.classes };
        Some(n + head + self.classes)
    }

    /// Multiplications of a weight by an activation in one forward pass of one image: the cost of the network.
    pub fn multiply_adds(&self) -> Option<usize> {
        let stages = self.stages()?;
        let mut n = 0;
        for (b, s) in self.blocks.iter().zip(&stages) {
            n += b.filters * s.input.c * b.window * b.window * s.conv.h * s.conv.w;
        }
        let flat = stages.last().map_or(self.side * self.side, |s| s.out.len());
        Some(n + if self.dense > 0 { flat * self.dense + self.dense * self.classes } else { flat * self.classes })
    }
}

/// Weights and biases of one layer, convolutional or dense, as flat lists.
#[derive(Clone, Debug, PartialEq)]
pub struct Params {
    pub w: Vec<f64>,
    pub b: Vec<f64>,
}

/// The network: its shapes and its parameters. Layers in order: the blocks, the dense layer if
/// there is one, the output layer.
#[derive(Clone, Debug, PartialEq)]
pub struct Cnn {
    pub blocks: Vec<Block>,
    pub stages: Vec<Stage>,
    pub act: Activation,
    pub dense: usize,
    pub skips: Vec<(usize, usize)>,
    pub layers: Vec<Params>,
    /// Side of the input image, and the number of classes.
    pub side: usize,
    pub classes: usize,
}

/// Everything computed for one image, kept for the backward pass and for drawing.
#[derive(Clone, Debug, Default)]
pub struct Pass {
    pub input: Vec<f64>,
    /// Per block: the convolution's sums, their activations, and the block's output (after
    /// pooling and any skip connection).
    pub conv_z: Vec<Vec<f64>>,
    pub conv_a: Vec<Vec<f64>>,
    pub out: Vec<Vec<f64>>,
    /// For max pooling: which cell of the activations each output cell took.
    pub taken: Vec<Vec<u32>>,
    /// The dense layer's sums and activations (before dropout), if there is one.
    pub dense_z: Vec<f64>,
    pub dense_a: Vec<f64>,
    /// What multiplies the units the output layer reads: 0 for a dropped unit, 1/(1−p) for a kept
    /// one, and empty when there is no dropout in this pass.
    pub mask: Vec<f64>,
    pub logits: Vec<f64>,
}

impl Pass {
    /// The ten probabilities.
    /// The numbers the output layer read for this image: the dense layer's activations (times
    /// the dropout mask, if there was one), or the last block's output when there is no dense
    /// layer, or the image itself when there is no block either.
    pub fn read(&self) -> Vec<f64> {
        let mut read = if !self.dense_a.is_empty() {
            self.dense_a.clone()
        } else {
            self.out.last().cloned().unwrap_or_else(|| self.input.clone())
        };
        for (r, m) in read.iter_mut().zip(&self.mask) {
            *r *= m;
        }
        read
    }

    pub fn probabilities(&self) -> Vec<f64> {
        softmax_rows(&self.logits, 1)
    }
}

/// Same shape as `Cnn::layers`.
pub type Grads = Vec<Params>;

/// A uniform number in [0, 1) that depends only on its arguments: which units are dropped is
/// then the same however the work is sliced, and can be reproduced outside this crate.
pub fn dropout_uniform(seed: u64, step: u64, row: u64, unit: u64) -> f64 {
    let index = step.wrapping_mul(65_536).wrapping_add(row).wrapping_mul(65_536).wrapping_add(unit);
    let mut z = (seed ^ index).wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64
}

/// For output cell `o` of a convolution: the first input cell under the window, which may be
/// negative when there is padding.
fn first(o: usize, s: usize, pad: usize) -> isize {
    (o * s) as isize - pad as isize
}

/// Output cells whose window, shifted by `m`, lands inside an input of `n` cells: `lo..hi`.
fn span(m: usize, n: usize, out: usize, s: usize, pad: usize) -> (usize, usize) {
    // i·s + m − pad ≥ 0  and  i·s + m − pad ≤ n − 1
    let lo = if pad > m { (pad - m).div_ceil(s) } else { 0 };
    let top = n as isize - 1 + pad as isize - m as isize;
    let hi = if top < 0 { 0 } else { (top as usize / s + 1).min(out) };
    (lo.min(hi), hi)
}

impl Cnn {
    pub fn new(cfg: &CnnConfig, rng: &mut Rng) -> Option<Cnn> {
        let stages = cfg.stages()?;
        let mut layers = Vec::new();
        let draw = |fan_in: usize, fan_out: usize, count: usize, rng: &mut Rng| -> Vec<f64> {
            (0..count)
                .map(|_| match cfg.init {
                    Init::Uniform => rng.range(-0.5, 0.5),
                    Init::Xavier => rng.normal(0.0, (2.0 / (fan_in + fan_out) as f64).sqrt()),
                    Init::He => rng.normal(0.0, (2.0 / fan_in as f64).sqrt()),
                    Init::Zero => 0.0,
                })
                .collect()
        };
        let bias = if cfg.init == Init::Uniform { 0.1 } else { 0.0 };
        for (b, s) in cfg.blocks.iter().zip(&stages) {
            let area = b.window * b.window;
            layers.push(Params { w: draw(s.input.c * area, b.filters * area, b.filters * s.input.c * area, rng), b: vec![bias; b.filters] });
        }
        let flat = stages.last().map_or(cfg.side * cfg.side, |s| s.out.len());
        let mut width = flat;
        if cfg.dense > 0 {
            layers.push(Params { w: draw(flat, cfg.dense, flat * cfg.dense, rng), b: vec![bias; cfg.dense] });
            width = cfg.dense;
        }
        layers.push(Params { w: draw(width, cfg.classes, width * cfg.classes, rng), b: vec![bias; cfg.classes] });
        Some(Cnn { blocks: cfg.blocks.clone(), stages, act: cfg.activation, dense: cfg.dense, skips: cfg.valid_skips(), layers, side: cfg.side, classes: cfg.classes })
    }

    pub fn n_params(&self) -> usize {
        self.layers.iter().map(|l| l.w.len() + l.b.len()).sum()
    }

    /// Σ|w| or Σw² over every weight (not the biases).
    pub fn penalty_sum(&self, penalty: Penalty) -> f64 {
        let ws = self.layers.iter().flat_map(|l| l.w.iter());
        match penalty {
            Penalty::None => 0.0,
            Penalty::L1 => ws.map(|w| w.abs()).sum(),
            Penalty::L2 => ws.map(|w| w * w).sum(),
        }
    }

    pub fn flat_params(&self) -> Vec<f64> {
        self.layers.iter().flat_map(|l| l.w.iter().chain(l.b.iter()).copied()).collect()
    }

    pub fn set_flat_params(&mut self, v: &[f64]) {
        let mut at = 0;
        for l in &mut self.layers {
            for x in l.w.iter_mut().chain(l.b.iter_mut()) {
                *x = v[at];
                at += 1;
            }
        }
        assert_eq!(at, v.len());
    }

    pub fn zero_grads(&self) -> Grads {
        self.layers.iter().map(|l| Params { w: vec![0.0; l.w.len()], b: vec![0.0; l.b.len()] }).collect()
    }

    /// The convolution of block `bi` on `x`.
    fn convolve(&self, bi: usize, x: &[f64]) -> Vec<f64> {
        let (b, st, p) = (&self.blocks[bi], &self.stages[bi], &self.layers[bi]);
        let (k, s, pad) = (b.window, b.stride, st.pad);
        let (inp, out) = (st.input, st.conv);
        let mut z = vec![0.0; out.len()];
        for f in 0..out.c {
            let plane = &mut z[f * out.h * out.w..(f + 1) * out.h * out.w];
            plane.fill(p.b[f]);
            for c in 0..inp.c {
                let x_plane = &x[c * inp.h * inp.w..(c + 1) * inp.h * inp.w];
                for m in 0..k {
                    let (i_lo, i_hi) = span(m, inp.h, out.h, s, pad);
                    for n in 0..k {
                        let g = p.w[((f * inp.c + c) * k + m) * k + n];
                        let (j_lo, j_hi) = span(n, inp.w, out.w, s, pad);
                        if j_lo >= j_hi {
                            continue;
                        }
                        for i in i_lo..i_hi {
                            let row_in = (first(i, s, pad) + m as isize) as usize * inp.w;
                            let start = (first(j_lo, s, pad) + n as isize) as usize;
                            let dst = &mut plane[i * out.w + j_lo..i * out.w + j_hi];
                            if s == 1 {
                                // z_row += g · x_row, along a row: the loop the compiler vectorises.
                                let src = &x_plane[row_in + start..row_in + start + dst.len()];
                                for (d, v) in dst.iter_mut().zip(src) {
                                    *d += g * v;
                                }
                            } else {
                                for (t, d) in dst.iter_mut().enumerate() {
                                    *d += g * x_plane[row_in + start + t * s];
                                }
                            }
                        }
                    }
                }
            }
        }
        z
    }

    /// Forward pass of one image. `dropout` is (probability, seed, step, row of the batch) during
    /// training and `None` otherwise.
    pub fn forward(&self, input: &[f64], dropout: Option<(f64, u64, u64, u64)>) -> Pass {
        let mut pass = Pass { input: input.to_vec(), ..Pass::default() };
        for bi in 0..self.blocks.len() {
            let st = &self.stages[bi];
            let z = self.convolve(bi, if bi == 0 { input } else { &pass.out[bi - 1] });
            let a: Vec<f64> = z.iter().map(|v| self.act.f(*v)).collect();
            let (mut out, mut taken) = (Vec::new(), Vec::new());
            match self.blocks[bi].pool {
                Pool::None => out = a.clone(),
                pool => {
                    out.reserve(st.out.len());
                    for f in 0..st.conv.c {
                        for i in 0..st.out.h {
                            for j in 0..st.out.w {
                                let at = |di: usize, dj: usize| f * st.conv.h * st.conv.w + (2 * i + di) * st.conv.w + 2 * j + dj;
                                let cells = [at(0, 0), at(0, 1), at(1, 0), at(1, 1)];
                                if pool == Pool::Max {
                                    let mut best = cells[0];
                                    for c in &cells[1..] {
                                        if a[*c] > a[best] {
                                            best = *c;
                                        }
                                    }
                                    out.push(a[best]);
                                    taken.push(best as u32);
                                } else {
                                    out.push(cells.iter().map(|c| a[*c]).sum::<f64>() / 4.0);
                                }
                            }
                        }
                    }
                }
            }
            for (from, _) in self.skips.iter().filter(|(_, to)| *to == bi) {
                for (o, earlier) in out.iter_mut().zip(&pass.out[*from]) {
                    *o += earlier;
                }
            }
            pass.conv_z.push(z);
            pass.conv_a.push(a);
            pass.out.push(out);
            pass.taken.push(taken);
        }
        let n_blocks = self.blocks.len();
        let flat: &[f64] = if n_blocks == 0 { input } else { &pass.out[n_blocks - 1] };
        let mut read: Vec<f64> = flat.to_vec();
        if self.dense > 0 {
            let d = &self.layers[n_blocks];
            pass.dense_z = (0..self.dense).map(|j| d.b[j] + d.w[j * flat.len()..(j + 1) * flat.len()].iter().zip(flat).map(|(w, x)| w * x).sum::<f64>()).collect();
            pass.dense_a = pass.dense_z.iter().map(|v| self.act.f(*v)).collect();
            read = pass.dense_a.clone();
        }
        if let Some((p, seed, step, row)) = dropout.filter(|d| d.0 > 0.0) {
            pass.mask = (0..read.len()).map(|u| if dropout_uniform(seed, step, row, u as u64) < p { 0.0 } else { 1.0 / (1.0 - p) }).collect();
            for (r, m) in read.iter_mut().zip(&pass.mask) {
                *r *= m;
            }
        }
        let o = &self.layers[self.layers.len() - 1];
        pass.logits = (0..self.classes).map(|k| o.b[k] + o.w[k * read.len()..(k + 1) * read.len()].iter().zip(&read).map(|(w, x)| w * x).sum::<f64>()).collect();
        pass
    }

    /// Cross-entropy of one image with digit `truth`.
    pub fn loss(&self, pass: &Pass, truth: usize) -> f64 {
        -pass.probabilities()[truth].max(1e-300).ln()
    }

    /// Backward pass of one image: adds `scale` times the gradient of its loss to `grads`.
    pub fn backward(&self, pass: &Pass, truth: usize, scale: f64, grads: &mut Grads) {
        // Output layer: softmax with cross-entropy gives ∂L/∂z = q − y.
        let mut dz = pass.probabilities();
        dz[truth] -= 1.0;
        for v in dz.iter_mut() {
            *v *= scale;
        }
        self.backward_given(pass, dz, grads);
    }

    /// Backpropagation from a gradient given at the outputs: `dz` is ∂L/∂z of the last layer.
    /// This is how the network serves as the encoder of an autoencoder, whose loss is measured
    /// on the far side of a decoder. Gradients are added into `grads`.
    pub fn backward_given(&self, pass: &Pass, dz: Vec<f64>, grads: &mut Grads) {
        assert_eq!(dz.len(), self.classes, "the output gradient has the wrong shape");
        let n_blocks = self.blocks.len();
        let flat: &[f64] = if n_blocks == 0 { &pass.input } else { &pass.out[n_blocks - 1] };
        // What the output layer read: the dense activations or the flattened maps, after dropout.
        let mut read: Vec<f64> = if self.dense > 0 { pass.dense_a.clone() } else { flat.to_vec() };
        for (r, m) in read.iter_mut().zip(&pass.mask) {
            *r *= m;
        }
        let last = self.layers.len() - 1;
        let mut g = vec![0.0; read.len()];
        for k in 0..self.classes {
            grads[last].b[k] += dz[k];
            let row = &self.layers[last].w[k * read.len()..(k + 1) * read.len()];
            let g_row = &mut grads[last].w[k * read.len()..(k + 1) * read.len()];
            for i in 0..read.len() {
                g_row[i] += dz[k] * read[i];
                g[i] += dz[k] * row[i];
            }
        }
        for (gi, m) in g.iter_mut().zip(&pass.mask) {
            *gi *= m;
        }

        // Dense layer.
        if self.dense > 0 {
            let d = &self.layers[n_blocks];
            let mut below = vec![0.0; flat.len()];
            for j in 0..self.dense {
                let delta = g[j] * self.act.df(pass.dense_z[j], pass.dense_a[j]);
                grads[n_blocks].b[j] += delta;
                let row = &d.w[j * flat.len()..(j + 1) * flat.len()];
                let g_row = &mut grads[n_blocks].w[j * flat.len()..(j + 1) * flat.len()];
                for i in 0..flat.len() {
                    g_row[i] += delta * flat[i];
                    below[i] += delta * row[i];
                }
            }
            g = below;
        }

        // Blocks, last to first. `g` is ∂L/∂(output of the block).
        let mut across: Vec<Vec<f64>> = vec![Vec::new(); n_blocks];
        for bi in (0..n_blocks).rev() {
            let (b, st) = (&self.blocks[bi], &self.stages[bi]);
            for (gi, more) in g.iter_mut().zip(&across[bi]) {
                *gi += more;
            }
            for (from, _) in self.skips.iter().filter(|(_, to)| *to == bi) {
                if across[*from].is_empty() {
                    across[*from] = g.clone();
                } else {
                    for (sum, gi) in across[*from].iter_mut().zip(&g) {
                        *sum += gi;
                    }
                }
            }
            // Through the pooling, to the activations.
            let mut ga = vec![0.0; st.conv.len()];
            match b.pool {
                Pool::None => ga.copy_from_slice(&g),
                Pool::Max => {
                    for (o, cell) in pass.taken[bi].iter().enumerate() {
                        ga[*cell as usize] += g[o];
                    }
                }
                Pool::Avg => {
                    for f in 0..st.conv.c {
                        for i in 0..st.out.h {
                            for j in 0..st.out.w {
                                let share = g[(f * st.out.h + i) * st.out.w + j] / 4.0;
                                for (di, dj) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                                    ga[f * st.conv.h * st.conv.w + (2 * i + di) * st.conv.w + 2 * j + dj] += share;
                                }
                            }
                        }
                    }
                }
            }
            // δ = ∂L/∂z of the convolution.
            let delta: Vec<f64> = ga.iter().enumerate().map(|(i, v)| v * self.act.df(pass.conv_z[bi][i], pass.conv_a[bi][i])).collect();
            let x: &[f64] = if bi == 0 { &pass.input } else { &pass.out[bi - 1] };
            let (k, s, pad) = (b.window, b.stride, st.pad);
            let (inp, out) = (st.input, st.conv);
            let mut below = if bi > 0 { vec![0.0; inp.len()] } else { Vec::new() };
            for f in 0..out.c {
                let d_plane = &delta[f * out.h * out.w..(f + 1) * out.h * out.w];
                grads[bi].b[f] += d_plane.iter().sum::<f64>();
                for c in 0..inp.c {
                    let x_plane = &x[c * inp.h * inp.w..(c + 1) * inp.h * inp.w];
                    for m in 0..k {
                        let (i_lo, i_hi) = span(m, inp.h, out.h, s, pad);
                        for n in 0..k {
                            let (j_lo, j_hi) = span(n, inp.w, out.w, s, pad);
                            if j_lo >= j_hi {
                                continue;
                            }
                            let wi = ((f * inp.c + c) * k + m) * k + n;
                            let weight = self.layers[bi].w[wi];
                            let mut sum = 0.0;
                            for i in i_lo..i_hi {
                                let row_in = (first(i, s, pad) + m as isize) as usize * inp.w + (first(j_lo, s, pad) + n as isize) as usize;
                                let d_row = &d_plane[i * out.w + j_lo..i * out.w + j_hi];
                                // ∂L/∂G = Σ δ · x under the window; ∂L/∂x gets G · δ back.
                                for (t, d) in d_row.iter().enumerate() {
                                    sum += d * x_plane[row_in + t * s];
                                }
                                if bi > 0 {
                                    let b_plane = &mut below[c * inp.h * inp.w..(c + 1) * inp.h * inp.w];
                                    for (t, d) in d_row.iter().enumerate() {
                                        b_plane[row_in + t * s] += weight * d;
                                    }
                                }
                            }
                            grads[bi].w[wi] += sum;
                        }
                    }
                }
            }
            g = below;
        }
    }

    /// One optimiser step on every parameter.
    pub fn step(&mut self, grads: &Grads, opt: Optimiser, state: &mut OptState, lr: f64, penalty: Penalty, rate: f64) {
        if opt != Optimiser::Sgd {
            state.t += 1;
        }
        let mut at = 0;
        for (layer, g) in self.layers.iter_mut().zip(grads) {
            for (w, gw) in layer.w.iter_mut().zip(&g.w) {
                *w = match opt {
                    Optimiser::Sgd => penalty_step_for(penalty, *w - lr * gw, lr, rate),
                    Optimiser::Adam => *w - lr * adam_step(state, at, gw + rate * crate::net::penalty_gradient(penalty, *w)),
                    Optimiser::AdamW => penalty_step_for(penalty, *w - lr * adam_step(state, at, *gw), lr, rate),
                };
                at += 1;
            }
            for (b, gb) in layer.b.iter_mut().zip(&g.b) {
                *b -= lr * if opt == Optimiser::Sgd { *gb } else { adam_step(state, at, *gb) };
                at += 1;
            }
        }
    }

    /// What output `k` is made of for one image: its bias, and one term per number the output
    /// layer reads, weight × value. Together they add up to the output's score (its logit), and
    /// the softmax of the scores gives the probabilities.
    pub fn output_terms(&self, pass: &Pass, k: usize) -> (f64, Vec<f64>) {
        let read = pass.read();
        let o = &self.layers[self.layers.len() - 1];
        (o.b[k], o.w[k * read.len()..(k + 1) * read.len()].iter().zip(&read).map(|(w, x)| w * x).collect())
    }

    /// The cells of each earlier stage that one cell of block `bi` depends on: its receptive
    /// field. The cell (y, x) is in the block's output if `pooled`, in its activations (before
    /// pooling) if not. Returned from the block's activations back to the image, as
    /// (what, top, left, bottom, right), bounds inclusive and clipped to the map. `what` is
    /// 2·block + 1 for a block's activations and 2·block for its input: 0 is the image, and
    /// 2·block + 2 is the output of that block.
    pub fn receptive(&self, bi: usize, y: usize, x: usize, pooled: bool) -> Vec<(usize, usize, usize, usize, usize)> {
        let mut fields = Vec::new();
        let (mut top, mut left, mut bottom, mut right) = (y as isize, x as isize, y as isize, x as isize);
        for b in (0..=bi).rev() {
            let (blk, st) = (&self.blocks[b], &self.stages[b]);
            if blk.pool != Pool::None && (b < bi || pooled) {
                (top, left, bottom, right) = (2 * top, 2 * left, 2 * bottom + 1, 2 * right + 1);
            }
            let clip = |v: isize, n: usize| v.clamp(0, n as isize - 1) as usize;
            fields.push((2 * b + 1, clip(top, st.conv.h), clip(left, st.conv.w), clip(bottom, st.conv.h), clip(right, st.conv.w)));
            let (s, k, pad) = (blk.stride as isize, blk.window as isize, st.pad as isize);
            (top, left, bottom, right) = (top * s - pad, left * s - pad, bottom * s - pad + k - 1, right * s - pad + k - 1);
            fields.push((2 * b, clip(top, st.input.h), clip(left, st.input.w), clip(bottom, st.input.h), clip(right, st.input.w)));
        }
        fields
    }
}

/// The convolutional network on the digits, with its run.
pub struct CnnTrainer {
    pub cfg: CnnConfig,
    pub net: Cnn,
    pub opt: OptState,
    pub sched: Schedule,
}

impl std::ops::Deref for CnnTrainer {
    type Target = Schedule;
    fn deref(&self) -> &Schedule {
        &self.sched
    }
}

fn fresh(cfg: &CnnConfig) -> Option<Cnn> {
    Cnn::new(cfg, &mut Rng::new(cfg.init_seed ^ 0xA5A5_5A5A_C3C3_3C3C))
}

fn opt_state(net: &Cnn) -> OptState {
    OptState::zeros(net.n_params())
}

fn best(row: &[f64]) -> u8 {
    let mut k = 0;
    for i in 1..row.len() {
        if row[i] > row[k] {
            k = i;
        }
    }
    k as u8
}

impl CnnTrainer {
    /// `None` if the configuration describes a network that cannot be built.
    pub fn new(cfg: CnnConfig, train_loaded: usize, test_loaded: usize) -> Option<CnnTrainer> {
        let sched = Schedule::new(cfg.n_images, cfg.seed, train_loaded, test_loaded);
        CnnTrainer::with_schedule(cfg, sched)
    }

    /// The same network on a run whose images have been chosen by the caller.
    pub fn with_schedule(cfg: CnnConfig, sched: Schedule) -> Option<CnnTrainer> {
        let net = fresh(&cfg)?;
        Some(CnnTrainer { opt: opt_state(&net), net, sched, cfg })
    }

    /// The learning rate in force after `epoch` completed passes.
    pub fn lr_at(&self, epoch: usize) -> f64 {
        self.cfg.lr * self.cfg.schedule.factor(epoch)
    }

    pub fn reset_net(&mut self) {
        if let Some(net) = fresh(&self.cfg) {
            self.net = net;
        }
        self.opt = opt_state(&self.net);
        self.sched.restart();
    }

    pub fn reset_optimiser(&mut self) {
        self.opt = opt_state(&self.net);
    }

    pub fn work(&mut self, train: &Digits, test: &Digits, budget: usize) -> (usize, bool) {
        let CnnTrainer { cfg, net, opt, sched } = self;
        assert_eq!((train.per_image(), train.classes()), (cfg.side * cfg.side, cfg.classes), "the images are not the ones this network was declared for");
        // A call never runs past the end of an epoch, so the rate of the epoch is fixed here.
        let lr = cfg.lr * cfg.schedule.factor(sched.epoch);
        (opt.beta1, opt.beta2) = (cfg.beta1, cfg.beta2);
        sched.work(train, test, budget, cfg.batch, &mut |data, idx, training, step| {
            let mut grads = if training { net.zero_grads() } else { Vec::new() };
            let mut loss_sum = 0.0;
            let mut preds = Vec::with_capacity(idx.len());
            let mut input = vec![0.0; cfg.side * cfg.side];
            for (row, i) in idx.iter().enumerate() {
                let i = *i as usize;
                for (x, p) in input.iter_mut().zip(data.image(i)) {
                    *x = data.value(*p);
                }
                let truth = data.label(i) as usize;
                let dropout = training.then_some((cfg.dropout, cfg.seed, step, row as u64));
                let pass = net.forward(&input, dropout);
                loss_sum += net.loss(&pass, truth);
                preds.push(best(&pass.logits));
                if training {
                    net.backward(&pass, truth, 1.0 / idx.len() as f64, &mut grads);
                }
            }
            if training {
                net.step(&grads, cfg.optimiser, opt, lr, cfg.penalty, cfg.rate);
            }
            (loss_sum, preds)
        })
    }

    /// Everything the network computes for one image, without dropout.
    pub fn trace(&self, input: &[f64]) -> Pass {
        self.net.forward(input, None)
    }

    /// The ten probabilities for one image.
    pub fn answer(&self, input: &[f64]) -> Vec<f64> {
        self.trace(input).probabilities()
    }
}
