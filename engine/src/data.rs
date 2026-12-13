//! The two-dimensional data sets and the input features.
//!
//! The six data sets follow the definitions of the TensorFlow Playground (Apache-2.0), rewritten
//! here: four classification problems with labels ±1 and two regression problems with labels in
//! [-1, 1], all on the square [-6, 6]².

use crate::rng::Rng;
use std::f64::consts::PI;

/// Half-width of the square the data live on.
pub const DOMAIN: f64 = 6.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    pub x: f64,
    pub y: f64,
    pub label: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dataset {
    Circle,
    Xor,
    Gauss,
    Spiral,
    Plane,
    Bumps,
}

impl Dataset {
    pub const ALL: [Dataset; 6] = [Dataset::Circle, Dataset::Xor, Dataset::Gauss, Dataset::Spiral, Dataset::Plane, Dataset::Bumps];

    pub fn is_regression(self) -> bool {
        matches!(self, Dataset::Plane | Dataset::Bumps)
    }

    pub fn key(self) -> &'static str {
        match self {
            Dataset::Circle => "circle",
            Dataset::Xor => "xor",
            Dataset::Gauss => "gauss",
            Dataset::Spiral => "spiral",
            Dataset::Plane => "plane",
            Dataset::Bumps => "bumps",
        }
    }

    pub fn from_key(k: &str) -> Option<Dataset> {
        Dataset::ALL.iter().copied().find(|d| d.key() == k)
    }

    pub fn name(self) -> &'static str {
        match self {
            Dataset::Circle => "Circle",
            Dataset::Xor => "Checker",
            Dataset::Gauss => "Two clusters",
            Dataset::Spiral => "Spiral",
            Dataset::Plane => "Plane",
            Dataset::Bumps => "Bumps",
        }
    }
}

/// Draw `n` points. `noise` runs from 0 to 0.5.
pub fn generate(ds: Dataset, n: usize, noise: f64, rng: &mut Rng) -> Vec<Point> {
    match ds {
        Dataset::Circle => circle(n, noise, rng),
        Dataset::Xor => xor(n, noise, rng),
        Dataset::Gauss => gauss(n, noise, rng),
        Dataset::Spiral => spiral(n, noise, rng),
        Dataset::Plane => plane(n, noise, rng),
        Dataset::Bumps => bumps(n, noise, rng),
    }
}

/// A disc of one class inside a ring of the other. Noise moves the point used to decide the
/// label, so noisy points near the boundary carry the "wrong" colour.
fn circle(n: usize, noise: f64, rng: &mut Rng) -> Vec<Point> {
    let radius = 5.0;
    let mut pts = Vec::with_capacity(n);
    let mut add = |r_lo: f64, r_hi: f64, count: usize, rng: &mut Rng| {
        for _ in 0..count {
            let r = rng.range(r_lo, r_hi);
            let a = rng.range(0.0, 2.0 * PI);
            let (x, y) = (r * a.sin(), r * a.cos());
            let nx = rng.range(-radius, radius) * noise;
            let ny = rng.range(-radius, radius) * noise;
            let inside = ((x + nx).powi(2) + (y + ny).powi(2)).sqrt() < radius * 0.5;
            pts.push(Point { x, y, label: if inside { 1.0 } else { -1.0 } });
        }
    };
    add(0.0, radius * 0.5, n / 2, rng);
    add(radius * 0.7, radius, n - n / 2, rng);
    pts
}

/// Four quadrants, opposite quadrants sharing a class.
fn xor(n: usize, noise: f64, rng: &mut Rng) -> Vec<Point> {
    let padding = 0.3;
    (0..n)
        .map(|_| {
            let mut x = rng.range(-5.0, 5.0);
            x += if x > 0.0 { padding } else { -padding };
            let mut y = rng.range(-5.0, 5.0);
            y += if y > 0.0 { padding } else { -padding };
            let nx = rng.range(-5.0, 5.0) * noise;
            let ny = rng.range(-5.0, 5.0) * noise;
            let label = if (x + nx) * (y + ny) >= 0.0 { 1.0 } else { -1.0 };
            Point { x, y, label }
        })
        .collect()
}

/// Two Gaussian clusters. Noise widens them until they overlap.
fn gauss(n: usize, noise: f64, rng: &mut Rng) -> Vec<Point> {
    let variance = 0.5 + (4.0 - 0.5) * (noise / 0.5);
    let sd = variance.sqrt();
    let mut pts = Vec::with_capacity(n);
    for (cx, cy, label, count) in [(2.0, 2.0, 1.0, n / 2), (-2.0, -2.0, -1.0, n - n / 2)] {
        for _ in 0..count {
            pts.push(Point { x: rng.normal(cx, sd), y: rng.normal(cy, sd), label });
        }
    }
    pts
}

/// Two interleaved spiral arms.
fn spiral(n: usize, noise: f64, rng: &mut Rng) -> Vec<Point> {
    let half = n / 2;
    let mut pts = Vec::with_capacity(n);
    for (delta, label, count) in [(0.0, 1.0, half), (PI, -1.0, n - half)] {
        for i in 0..count {
            let f = i as f64 / count as f64;
            let r = f * 5.0;
            let t = 1.75 * f * 2.0 * PI + delta;
            let x = r * t.sin() + rng.range(-1.0, 1.0) * noise;
            let y = r * t.cos() + rng.range(-1.0, 1.0) * noise;
            pts.push(Point { x, y, label });
        }
    }
    pts
}

/// Regression: a tilted plane, label (x + y) / 10 clipped to [-1, 1].
fn plane(n: usize, noise: f64, rng: &mut Rng) -> Vec<Point> {
    (0..n)
        .map(|_| {
            let x = rng.range(-DOMAIN, DOMAIN);
            let y = rng.range(-DOMAIN, DOMAIN);
            let nx = rng.range(-DOMAIN, DOMAIN) * noise;
            let ny = rng.range(-DOMAIN, DOMAIN) * noise;
            Point { x, y, label: ((x + nx + y + ny) / 10.0).clamp(-1.0, 1.0) }
        })
        .collect()
}

/// Regression: six bumps of alternating sign.
fn bumps(n: usize, noise: f64, rng: &mut Rng) -> Vec<Point> {
    const CENTRES: [(f64, f64, f64); 6] =
        [(-4.0, 2.5, 1.0), (0.0, 2.5, -1.0), (4.0, 2.5, 1.0), (-4.0, -2.5, -1.0), (0.0, -2.5, 1.0), (4.0, -2.5, -1.0)];
    let value = |x: f64, y: f64| {
        let mut best = 0.0f64;
        for (cx, cy, sign) in CENTRES {
            let d = ((x - cx).powi(2) + (y - cy).powi(2)).sqrt();
            let v = sign * (1.0 - d / 2.0).clamp(0.0, 1.0);
            if v.abs() > best.abs() {
                best = v;
            }
        }
        best
    };
    (0..n)
        .map(|_| {
            let x = rng.range(-DOMAIN, DOMAIN);
            let y = rng.range(-DOMAIN, DOMAIN);
            let nx = rng.range(-DOMAIN, DOMAIN) * noise;
            let ny = rng.range(-DOMAIN, DOMAIN) * noise;
            Point { x, y, label: value(x + nx, y + ny) }
        })
        .collect()
}

/// A function of the two coordinates offered to the network as an input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Feature {
    X,
    Y,
    X2,
    Y2,
    XY,
    SinX,
    SinY,
}

impl Feature {
    pub const ALL: [Feature; 7] = [Feature::X, Feature::Y, Feature::X2, Feature::Y2, Feature::XY, Feature::SinX, Feature::SinY];

    pub fn eval(self, x: f64, y: f64) -> f64 {
        match self {
            Feature::X => x,
            Feature::Y => y,
            Feature::X2 => x * x,
            Feature::Y2 => y * y,
            Feature::XY => x * y,
            Feature::SinX => x.sin(),
            Feature::SinY => y.sin(),
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Feature::X => "x",
            Feature::Y => "y",
            Feature::X2 => "x2",
            Feature::Y2 => "y2",
            Feature::XY => "xy",
            Feature::SinX => "sinx",
            Feature::SinY => "siny",
        }
    }

    pub fn from_key(k: &str) -> Option<Feature> {
        Feature::ALL.iter().copied().find(|f| f.key() == k)
    }

    pub fn label(self) -> &'static str {
        match self {
            Feature::X => "x₁",
            Feature::Y => "x₂",
            Feature::X2 => "x₁²",
            Feature::Y2 => "x₂²",
            Feature::XY => "x₁x₂",
            Feature::SinX => "sin x₁",
            Feature::SinY => "sin x₂",
        }
    }
}

/// Feature matrix of a list of positions: one row per position, one column per feature.
pub fn featurise(xy: &[(f64, f64)], features: &[Feature]) -> Vec<f64> {
    let mut m = Vec::with_capacity(xy.len() * features.len());
    for &(x, y) in xy {
        for f in features {
            m.push(f.eval(x, y));
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_dataset_is_reproducible_and_in_range() {
        for ds in Dataset::ALL {
            let a = generate(ds, 400, 0.2, &mut Rng::new(3));
            let b = generate(ds, 400, 0.2, &mut Rng::new(3));
            assert_eq!(a, b, "{ds:?} is not reproducible");
            assert_eq!(a.len(), 400);
            for p in &a {
                assert!(p.label >= -1.0 && p.label <= 1.0, "{ds:?} label out of range");
                assert!(p.x.is_finite() && p.y.is_finite());
            }
            if !ds.is_regression() {
                let pos = a.iter().filter(|p| p.label > 0.0).count();
                assert!(a.iter().all(|p| p.label.abs() == 1.0));
                assert!(pos > 120 && pos < 280, "{ds:?} classes unbalanced: {pos} of 400");
            }
        }
    }

    #[test]
    fn noiseless_labels_follow_the_rule() {
        for p in generate(Dataset::Circle, 300, 0.0, &mut Rng::new(1)) {
            assert_eq!(p.label > 0.0, (p.x * p.x + p.y * p.y).sqrt() < 2.5);
        }
        for p in generate(Dataset::Xor, 300, 0.0, &mut Rng::new(1)) {
            assert_eq!(p.label > 0.0, p.x * p.y >= 0.0);
        }
        for p in generate(Dataset::Plane, 300, 0.0, &mut Rng::new(1)) {
            assert!((p.label - ((p.x + p.y) / 10.0).clamp(-1.0, 1.0)).abs() < 1e-15);
        }
    }
}
