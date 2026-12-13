//! Early stopping: pause a run whose test loss has stopped falling.
//!
//! The rule, in two steps.
//!
//! 1. Smooth the test loss. One value arrives per epoch and it is noisy, so the rule looks at
//!    the median of the last `window` values (of as many as there are, at the start of a run):
//!    `s[e] = median(loss[e - window + 1 ..= e])`.
//! 2. Ask whether the smoothed loss still improves. Take its lowest value over the last `window`
//!    epochs and its lowest value before them. Their relative difference is the gain,
//!    `1 - recent / before`. The run stops when the gain is below `tolerance`: the last `window`
//!    epochs did not bring the smoothed loss more than that fraction under its earlier best.
//!
//! Two simpler choices were tried first and rejected by measurement
//! (`python exercises/L3/early_stop.py --compare` prints both tables).
//!
//! A straight line fitted to the last few values: one bad epoch at the end of the window tilts
//! the line up and stops a run that is still learning.
//!
//! A moving average instead of the median (this was the first version on the site): an average
//! remembers the loss of the untrained network, which on the digits is some thirty times the
//! loss a few epochs later. While that memory fades the average keeps falling although the test
//! loss has turned up, and the stop comes late: on the Convolution page's opening run at epoch 34
//! to 40, with the test loss 1.5 to 2.5 times its lowest. A median forgets a value once it is no
//! longer among the middle ones.
//!
//! `gain` is the definition. `Monitor` computes the same number one epoch at a time, for the pages
//! that run hundreds of epochs a second.

use std::collections::VecDeque;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EarlyStop {
    /// Epochs: how many test losses the median is taken over, and how long the loss is given to improve.
    pub window: usize,
    /// The smallest relative gain that counts as improving, e.g. 0.01 for 1%.
    pub tolerance: f64,
}

impl EarlyStop {
    /// The test loss, smoothed: at each epoch the median of the last `window` values.
    pub fn smoothed(&self, losses: &[f64]) -> Vec<f64> {
        let w = self.window.max(1);
        (0..losses.len()).map(|e| median(&mut losses[(e + 1).saturating_sub(w)..=e].to_vec())).collect()
    }

    /// The gain after the last of `losses` (one value per epoch, the untrained network first):
    /// how far the lowest smoothed loss of the last `window` epochs is under the lowest before
    /// them, as a fraction of the latter. `None` until there are more than `window` values; not
    /// a number once a loss has overflowed, for the rest of the run.
    pub fn gain(&self, losses: &[f64]) -> Option<f64> {
        let w = self.window.max(1);
        if losses.len() <= w {
            return None;
        }
        if losses.iter().any(|v| !v.is_finite()) {
            return Some(f64::NAN);
        }
        let s = self.smoothed(losses);
        let (before, recent) = s.split_at(s.len() - w);
        Some(gain(lowest(before.iter()), lowest(recent.iter())))
    }

    /// Whether the run should stop after the last of `losses`.
    pub fn stops(&self, losses: &[f64]) -> bool {
        self.gain(losses).is_some_and(|g| self.is_flat(g))
    }

    /// A gain that is not a number (the loss has overflowed) is not a reason to stop early: the
    /// pages stop a diverged run on their own, and say so.
    pub fn is_flat(&self, gain: f64) -> bool {
        gain < self.tolerance
    }
}

/// The median: the middle value, or the mean of the two middle ones. The slice is reordered.
fn median(values: &mut [f64]) -> f64 {
    let n = values.len();
    let (below, upper, _) = values.select_nth_unstable_by(n / 2, |a, b| a.total_cmp(b));
    if n % 2 == 1 {
        return *upper;
    }
    // An even count: the other middle value is the largest of those below.
    let lower = below.iter().fold(f64::NEG_INFINITY, |m, v| m.max(*v));
    (lower + *upper) / 2.0
}

fn lowest<'a>(values: impl Iterator<Item = &'a f64>) -> f64 {
    values.fold(f64::INFINITY, |m, v| if *v < m { *v } else { m })
}

fn gain(before: f64, recent: f64) -> f64 {
    // A loss that has reached zero and stays there has stopped improving.
    if before == 0.0 {
        return if recent < 0.0 { f64::INFINITY } else { 0.0 };
    }
    (before - recent) / before.abs()
}

/// The same gain, kept up to date one epoch at a time: each new value costs a median of
/// `window` values instead of a pass over the whole run.
#[derive(Clone, Debug, Default)]
pub struct Monitor {
    window: usize,
    seen: usize,
    /// How many of the values seen count: all of them, or those since `rearm`.
    counted: usize,
    /// A loss has overflowed: no verdict for the rest of the run.
    broken: bool,
    /// The newest value read, as it was: if the run no longer has it there, it is another run.
    newest: f64,
    /// The last `window` losses, and their medians as each arrived.
    raw: VecDeque<f64>,
    recent: VecDeque<f64>,
    /// The lowest smoothed loss before those.
    before: f64,
    scratch: Vec<f64>,
}

impl Monitor {
    /// The gain after `len` epochs' values, read through `value`. Call it whenever the run has
    /// moved on. It starts afresh on another window, and on another run: a history that got
    /// shorter, or one whose value at the last epoch read is no longer the value that was read.
    pub fn gain(&mut self, window: usize, len: usize, value: impl Fn(usize) -> f64) -> Option<f64> {
        let w = window.max(1);
        let another_run = len < self.seen || (self.seen > 0 && value(self.seen - 1).to_bits() != self.newest.to_bits());
        if w != self.window || another_run {
            *self = Monitor { window: w, before: f64::INFINITY, ..Monitor::default() };
        }
        while self.seen < len {
            let loss = value(self.seen);
            self.newest = loss;
            self.seen += 1;
            self.counted += 1;
            self.broken |= !loss.is_finite();
            self.raw.push_back(loss);
            if self.raw.len() > w {
                self.raw.pop_front();
            }
            self.scratch.clear();
            self.scratch.extend(self.raw.iter());
            let smooth = median(&mut self.scratch);
            self.recent.push_back(smooth);
            if self.recent.len() > w {
                let left = self.recent.pop_front().expect("it holds more than one value");
                if left < self.before {
                    self.before = left;
                }
            }
        }
        (self.counted > w).then(|| if self.broken { f64::NAN } else { gain(self.before, lowest(self.recent.iter())) })
    }

    /// Start watching afresh from the next epoch: the values read so far no longer count, so the
    /// next verdict comes after more than a window of new ones and is the gain of those alone
    /// (`EarlyStop::gain` of the history from the next epoch on). For a run that the rule has
    /// paused and that is told to carry on: without this it would be paused again after one epoch.
    pub fn rearm(&mut self) {
        self.counted = 0;
        self.broken = false;
        self.raw.clear();
        self.recent.clear();
        self.before = f64::INFINITY;
    }
}
