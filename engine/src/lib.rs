//! Numerics of the MLQC playground.
//!
//! Everything the site computes lives here and nowhere else: the data sets, the network, the
//! forward and backward passes, the update rule and the training loop. The crate has no
//! dependencies and no knowledge of the browser, so the same code is tested natively
//! (`cargo test -p mlqc-engine`) and compiled to WebAssembly for the site.
//!
//! All arithmetic is `f64`. The networks of lectures 1 to 3 are tiny, and double precision makes
//! the gates sharp: gradients agree with finite differences to about ten digits, and loss
//! trajectories agree with the Python reference to about twelve.

pub mod data;
pub mod fixture;
pub mod net;
pub mod rng;
pub mod stop;
pub mod train;
pub mod cnn;
pub mod digits;
pub mod ising;

pub use cnn::{Block, Cnn, CnnConfig, CnnTrainer, Pool};
pub use digits::{Digits, DigitsConfig, DigitsTrainer, Encoding, Output};
pub use ising::{IsingData, IsingSpec, IsingTrainer};
pub use data::{Dataset, Feature, Point, DOMAIN};
pub use net::{softmax_rows, Activation, Cache, Grads, Init, Layer, Loss, LrSchedule, Net, OptState, Optimiser, Penalty};
pub use rng::Rng;
pub use stop::EarlyStop;
pub use train::{Config, Trainer};
