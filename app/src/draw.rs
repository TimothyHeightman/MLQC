//! Everything drawn on the three canvases: the network, the output (map or surface) and the loss.
//! Geometry is computed by plain functions that the pointer handlers reuse for hit-testing, so
//! what you can point at is exactly what is drawn.

use crate::chart::{Chart, Curve};
use crate::dom;
use crate::state::{SavedRun, Ui};
use mlqc_engine::{Config, Feature, Net, Point, Trainer, DOMAIN};
use std::cell::RefCell;
use std::f64::consts::TAU;
use wasm_bindgen::{Clamped, JsCast};
use web_sys::{CanvasRenderingContext2d as Ctx, HtmlCanvasElement, ImageData};

pub(crate) const MONO: &str = "10.5px 'IBM Plex Mono', ui-monospace, Menlo, monospace";
pub(crate) const TEXT: &str = "11px 'Domine', Georgia, serif";

// ------------------------------------------------------------------------------------ palette

/// The page's colour tokens, read from CSS so the canvases follow light and dark mode.
#[derive(Clone)]
pub struct Theme {
    pub surface: String,
    pub line: String,
    pub fg: String,
    pub fg2: String,
    pub muted: String,
    pub pos: String,
    pub neg: String,
    /// Colours of the kept runs, by slot.
    pub runs: Vec<String>,
    pos_rgb: [f64; 3],
    neg_rgb: [f64; 3],
    mid_rgb: [f64; 3],
    fg_rgb: [f64; 3],
    surface_rgb: [f64; 3],
}

fn hex_rgb(hex: &str, fallback: [f64; 3]) -> [f64; 3] {
    let h = hex.trim().trim_start_matches('#');
    if h.len() != 6 {
        return fallback;
    }
    let part = |i: usize| u8::from_str_radix(&h[i..i + 2], 16).map(|v| v as f64);
    match (part(0), part(2), part(4)) {
        (Ok(r), Ok(g), Ok(b)) => [r, g, b],
        _ => fallback,
    }
}

impl Theme {
    pub fn read() -> Theme {
        let style = dom::document().document_element().and_then(|root| dom::window().get_computed_style(&root).ok().flatten());
        let var = |name: &str, fallback: &str| -> String {
            style
                .as_ref()
                .and_then(|s| s.get_property_value(name).ok())
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
                .unwrap_or_else(|| fallback.to_string())
        };
        let (pos, neg, mid) = (var("--pos", "#2a78d6"), var("--neg", "#eb6834"), var("--mid", "#eff0f2"));
        let (fg, surface) = (var("--fg", "#0b0b0b"), var("--surface", "#fcfcfb"));
        Theme {
            fg_rgb: hex_rgb(&fg, [11.0, 11.0, 11.0]),
            surface_rgb: hex_rgb(&surface, [252.0, 252.0, 251.0]),
            pos_rgb: hex_rgb(&pos, [42.0, 120.0, 214.0]),
            neg_rgb: hex_rgb(&neg, [235.0, 104.0, 52.0]),
            mid_rgb: hex_rgb(&mid, [239.0, 240.0, 242.0]),
            surface,
            line: var("--line", "#dfe2e7"),
            fg,
            fg2: var("--fg2", "#52514e"),
            muted: var("--muted", "#8a8d93"),
            runs: [("--run1", "#1baf7a"), ("--run2", "#eda100"), ("--run3", "#e87ba4"), ("--run4", "#6250d6"), ("--run5", "#e34948")]
                .iter()
                .map(|(name, fallback)| var(name, fallback))
                .collect(),
            pos,
            neg,
        }
    }

    /// Diverging scale: −1 orange, 0 neutral, +1 blue; values outside [−1, 1] saturate.
    pub fn diverging(&self, v: f64) -> [u8; 3] {
        let v = if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 };
        let end = if v >= 0.0 { self.pos_rgb } else { self.neg_rgb };
        let t = v.abs();
        let mix = |i: usize| (self.mid_rgb[i] + (end[i] - self.mid_rgb[i]) * t).round() as u8;
        [mix(0), mix(1), mix(2)]
    }

    /// Ink on paper: 0 is the panel's surface, 1 the text colour. Used for the digit images.
    pub fn ink(&self, v: f64) -> [u8; 3] {
        let t = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
        let mix = |i: usize| (self.surface_rgb[i] + (self.fg_rgb[i] - self.surface_rgb[i]) * t).round() as u8;
        [mix(0), mix(1), mix(2)]
    }

    pub fn diverging_css(&self, v: f64) -> String {
        let c = self.diverging(v);
        format!("rgb({},{},{})", c[0], c[1], c[2])
    }
}

// ------------------------------------------------------------------------------------ canvases

pub struct Canvas {
    pub ctx: Ctx,
    pub w: f64,
    pub h: f64,
}

/// Size of a canvas in CSS pixels.
pub fn size(id: &str) -> Option<(f64, f64)> {
    let el = dom::by_id(id)?;
    let (w, h) = (el.client_width() as f64, el.client_height() as f64);
    if w < 2.0 || h < 2.0 {
        None
    } else {
        Some((w, h))
    }
}

/// A cleared canvas whose drawing units are CSS pixels, sharp on high-density screens.
pub fn canvas(id: &str) -> Option<Canvas> {
    let (w, h) = size(id)?;
    let el: HtmlCanvasElement = dom::by_id(id)?.dyn_into().ok()?;
    let dpr = dom::window().device_pixel_ratio().max(1.0);
    let (bw, bh) = ((w * dpr).round() as u32, (h * dpr).round() as u32);
    if el.width() != bw || el.height() != bh {
        el.set_width(bw);
        el.set_height(bh);
    }
    let ctx: Ctx = el.get_context("2d").ok()??.dyn_into().ok()?;
    ctx.set_transform(dpr, 0.0, 0.0, dpr, 0.0, 0.0).ok()?;
    ctx.clear_rect(0.0, 0.0, w, h);
    Some(Canvas { ctx, w, h })
}

thread_local! {
    static SCRATCH: RefCell<Option<(HtmlCanvasElement, Ctx)>> = const { RefCell::new(None) };
}

/// Paint an `nx` × `ny` grid of colours into the rectangle (x, y, w, h), smoothed or blocky.
#[allow(clippy::too_many_arguments)]
pub(crate) fn blit(ctx: &Ctx, nx: usize, ny: usize, colour: impl Fn(usize) -> [u8; 3], x: f64, y: f64, w: f64, h: f64, smooth: bool) {
    let mut buf = Vec::with_capacity(nx * ny * 4);
    for i in 0..nx * ny {
        let c = colour(i);
        buf.extend_from_slice(&[c[0], c[1], c[2], 255]);
    }
    SCRATCH.with(|slot| {
        let mut slot = slot.borrow_mut();
        if slot.is_none() {
            let made = dom::document().create_element("canvas").ok().and_then(|e| e.dyn_into::<HtmlCanvasElement>().ok());
            if let Some(cv) = made {
                if let Some(c2) = cv.get_context("2d").ok().flatten().and_then(|c| c.dyn_into::<Ctx>().ok()) {
                    *slot = Some((cv, c2));
                }
            }
        }
        let Some((cv, scratch)) = slot.as_ref() else { return };
        if cv.width() != nx as u32 || cv.height() != ny as u32 {
            cv.set_width(nx as u32);
            cv.set_height(ny as u32);
        }
        if let Ok(img) = ImageData::new_with_u8_clamped_array_and_sh(Clamped(buf.as_slice()), nx as u32, ny as u32) {
            let _ = scratch.put_image_data(&img, 0.0, 0.0);
            ctx.set_image_smoothing_enabled(smooth);
            let _ = ctx.draw_image_with_html_canvas_element_and_dw_and_dh(cv, x, y, w, h);
        }
    });
}

pub(crate) fn line(ctx: &Ctx, x0: f64, y0: f64, x1: f64, y1: f64) {
    ctx.begin_path();
    ctx.move_to(x0, y0);
    ctx.line_to(x1, y1);
    ctx.stroke();
}

pub(crate) fn dot(ctx: &Ctx, x: f64, y: f64, r: f64) {
    ctx.begin_path();
    let _ = ctx.arc(x, y, r, 0.0, TAU);
}

/// Round tick positions covering [lo, hi], about `target` of them.
pub(crate) fn ticks(lo: f64, hi: f64, target: f64) -> Vec<f64> {
    let span = hi - lo;
    if !(span > 0.0) || !span.is_finite() {
        return vec![];
    }
    let raw = span / target;
    let pow = 10f64.powf(raw.log10().floor());
    let step = [1.0, 2.0, 5.0, 10.0].iter().map(|m| m * pow).find(|s| *s >= raw).unwrap_or(10.0 * pow);
    let mut v = Vec::new();
    let mut t = (lo / step).ceil() * step;
    while t <= hi + step * 1e-9 && v.len() < 50 {
        v.push(if t.abs() < step * 1e-9 { 0.0 } else { t });
        t += step;
    }
    v
}

pub(crate) fn tick_label(v: f64) -> String {
    if v == 0.0 {
        "0".into()
    } else if v.abs() >= 1000.0 || v.abs() < 0.01 {
        format!("{v:.0e}")
    } else {
        let s = format!("{v:.2}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

// ------------------------------------------------------------------------------------ output: map

#[derive(Clone, Copy)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

impl Rect {
    pub fn contains(&self, x: f64, y: f64) -> bool {
        x >= self.x && x <= self.x + self.w && y >= self.y && y <= self.y + self.h
    }
}

pub fn map_rect(w: f64, h: f64) -> Rect {
    Rect { x: 34.0, y: 10.0, w: w - 44.0, h: h - 34.0 }
}

pub fn to_px(r: Rect, vp: [f64; 4], x: f64, y: f64) -> (f64, f64) {
    (r.x + (x - vp[0]) / (vp[1] - vp[0]) * r.w, r.y + (vp[3] - y) / (vp[3] - vp[2]) * r.h)
}

pub fn from_px(r: Rect, vp: [f64; 4], px: f64, py: f64) -> (f64, f64) {
    (vp[0] + (px - r.x) / r.w * (vp[1] - vp[0]), vp[3] - (py - r.y) / r.h * (vp[3] - vp[2]))
}

/// Which stored activation the output panel shows: (index into `Cache::a`, column).
fn shown(t: &Trainer, ui: &Ui) -> (usize, usize) {
    match ui.selected {
        Some((layer, neuron)) => (layer + 1, neuron),
        None => (t.net.layers.len(), 0),
    }
}

/// Value the output panel shows at one position.
pub fn shown_value_at(t: &Trainer, ui: &Ui, x: f64, y: f64) -> f64 {
    let (ai, col) = shown(t, ui);
    let cache = t.eval_grid(x, x, y, y, 1, 1);
    cache.a[ai][col]
}

/// The data points on display, each with whether it is held out.
pub fn visible_points<'a>(t: &'a Trainer, ui: &Ui) -> impl Iterator<Item = (&'a Point, bool)> {
    let held_out: &[Point] = if ui.show_val { &t.test } else { &[] };
    t.train.iter().map(|p| (p, false)).chain(held_out.iter().map(|p| (p, true)))
}

fn draw_point(ctx: &Ctx, th: &Theme, x: f64, y: f64, r: f64, label: f64, held_out: bool) {
    dot(ctx, x, y, r);
    ctx.set_fill_style_str(&th.diverging_css(label));
    ctx.fill();
    ctx.set_stroke_style_str(if held_out { &th.fg } else { &th.surface });
    ctx.set_line_width(if held_out { 1.4 } else { 1.2 });
    ctx.stroke();
}

pub fn output_map(t: &Trainer, ui: &Ui, th: &Theme) {
    let Some(c) = canvas("out") else { return };
    let ctx = &c.ctx;
    let r = map_rect(c.w, c.h);
    let vp = ui.vp;
    const N: usize = 96;
    let cache = t.eval_grid(vp[0], vp[1], vp[2], vp[3], N, N);
    let (ai, col) = shown(t, ui);
    let width = cache.a[ai].len() / (N * N);
    let values = &cache.a[ai];
    blit(
        ctx,
        N,
        N,
        |i| {
            let v = values[i * width + col];
            th.diverging(if ui.discretise { if v >= 0.0 { 0.7 } else { -0.7 } } else { v })
        },
        r.x,
        r.y,
        r.w,
        r.h,
        !ui.discretise,
    );

    ctx.save();
    ctx.begin_path();
    ctx.rect(r.x, r.y, r.w, r.h);
    ctx.clip();
    for (p, held_out) in visible_points(t, ui) {
        let (px, py) = to_px(r, vp, p.x, p.y);
        if px > r.x - 6.0 && px < r.x + r.w + 6.0 && py > r.y - 6.0 && py < r.y + r.h + 6.0 {
            draw_point(ctx, th, px, py, 3.4, p.label, held_out);
        }
    }
    ctx.restore();

    ctx.set_stroke_style_str(&th.line);
    ctx.set_line_width(1.0);
    ctx.stroke_rect(r.x + 0.5, r.y + 0.5, r.w - 1.0, r.h - 1.0);
    ctx.set_font(MONO);
    ctx.set_fill_style_str(&th.fg2);
    ctx.set_text_align("center");
    ctx.set_text_baseline("top");
    for tx in ticks(vp[0], vp[1], 6.0) {
        let (px, _) = to_px(r, vp, tx, vp[2]);
        line(ctx, px, r.y + r.h, px, r.y + r.h + 4.0);
        if px < r.x + r.w - 22.0 {
            let _ = ctx.fill_text(&tick_label(tx), px, r.y + r.h + 6.0);
        }
    }
    ctx.set_text_align("right");
    ctx.set_text_baseline("middle");
    for ty in ticks(vp[2], vp[3], 6.0) {
        let (_, py) = to_px(r, vp, vp[0], ty);
        line(ctx, r.x - 4.0, py, r.x, py);
        if py > r.y + 14.0 {
            let _ = ctx.fill_text(&tick_label(ty), r.x - 6.0, py);
        }
    }
    ctx.set_font(TEXT);
    ctx.set_fill_style_str(&th.muted);
    ctx.set_text_align("right");
    ctx.set_text_baseline("top");
    let _ = ctx.fill_text("x₁", r.x + r.w, r.y + r.h + 6.0);
    ctx.set_text_baseline("middle");
    let _ = ctx.fill_text("x₂", r.x - 6.0, r.y + 6.0);
}

/// The displayed data point nearest to a pixel, if one is within reach.
pub fn point_near(t: &Trainer, ui: &Ui, w: f64, h: f64, px: f64, py: f64) -> Option<(Point, bool)> {
    let r = map_rect(w, h);
    let mut best: Option<(f64, Point, bool)> = None;
    for (p, held_out) in visible_points(t, ui) {
        let (x, y) = to_px(r, ui.vp, p.x, p.y);
        let d2 = (x - px).powi(2) + (y - py).powi(2);
        if d2 < 81.0 && best.as_ref().map_or(true, |b| d2 < b.0) {
            best = Some((d2, *p, held_out));
        }
    }
    best.map(|(_, p, held_out)| (p, held_out))
}

// ------------------------------------------------------------------------------------ output: surface

/// Height given to one unit of output, in data units of the plane.
const Z_SCALE: f64 = 3.0;

pub fn output_surface(t: &Trainer, ui: &Ui, th: &Theme) {
    let Some(c) = canvas("out") else { return };
    let ctx = &c.ctx;
    const N: usize = 36; // vertices per side
    let cache = t.eval_grid(-DOMAIN, DOMAIN, -DOMAIN, DOMAIN, N, N);
    let (ai, col) = shown(t, ui);
    let width = cache.a[ai].len() / (N * N);
    let value = |r: usize, cidx: usize| {
        let v = cache.a[ai][(r * N + cidx) * width + col];
        if v.is_finite() { v.clamp(-1.6, 1.6) } else { 0.0 }
    };
    let coord = |i: usize| -DOMAIN + (i as f64 + 0.5) / N as f64 * 2.0 * DOMAIN;

    let (sa, ca) = ui.azimuth.sin_cos();
    let (se, ce) = ui.elevation.sin_cos();
    let scale = c.w.min(c.h) / (2.0 * DOMAIN * 1.5) * ui.zoom3;
    let (cx, cy) = (c.w / 2.0, c.h / 2.0 + 6.0);
    // Rotate about the vertical axis, then tilt the view down by the elevation.
    let project = |x: f64, y: f64, z: f64| {
        let xr = x * ca - y * sa;
        let yr = x * sa + y * ca;
        (cx + scale * xr, cy - scale * (z * Z_SCALE * ce + yr * se), yr * ce - z * Z_SCALE * se)
    };

    // Floor of the box, with the two axes named.
    let corners = [(-DOMAIN, -DOMAIN), (DOMAIN, -DOMAIN), (DOMAIN, DOMAIN), (-DOMAIN, DOMAIN)];
    ctx.set_stroke_style_str(&th.line);
    ctx.set_line_width(1.0);
    ctx.begin_path();
    for (i, (x, y)) in corners.iter().enumerate() {
        let (px, py, _) = project(*x, *y, -1.0);
        if i == 0 {
            ctx.move_to(px, py);
        } else {
            ctx.line_to(px, py);
        }
    }
    ctx.close_path();
    ctx.stroke();
    ctx.set_font(TEXT);
    ctx.set_fill_style_str(&th.muted);
    ctx.set_text_align("center");
    ctx.set_text_baseline("middle");
    let (ax, ay, _) = project(DOMAIN * 1.12, 0.0, -1.0);
    let _ = ctx.fill_text("x₁", ax, ay);
    let (bx, by, _) = project(0.0, DOMAIN * 1.12, -1.0);
    let _ = ctx.fill_text("x₂", bx, by);

    // The surface: quadrilaterals painted from the farthest to the nearest.
    struct Quad {
        depth: f64,
        v: f64,
        p: [(f64, f64); 4],
    }
    let mut quads = Vec::with_capacity((N - 1) * (N - 1));
    for r in 0..N - 1 {
        for cidx in 0..N - 1 {
            let idx = [(r, cidx), (r, cidx + 1), (r + 1, cidx + 1), (r + 1, cidx)];
            let mut p = [(0.0, 0.0); 4];
            let (mut depth, mut v) = (0.0, 0.0);
            for (k, (rr, cc)) in idx.iter().enumerate() {
                let z = value(*rr, *cc);
                // Row 0 of the grid is the top of the map, the largest x₂.
                let (px, py, d) = project(coord(*cc), -coord(*rr), z);
                p[k] = (px, py);
                depth += d / 4.0;
                v += z / 4.0;
            }
            quads.push(Quad { depth, v, p });
        }
    }
    quads.sort_by(|a, b| b.depth.partial_cmp(&a.depth).unwrap_or(std::cmp::Ordering::Equal));
    ctx.set_line_width(0.5);
    for q in &quads {
        ctx.begin_path();
        ctx.move_to(q.p[0].0, q.p[0].1);
        for k in 1..4 {
            ctx.line_to(q.p[k].0, q.p[k].1);
        }
        ctx.close_path();
        ctx.set_fill_style_str(&th.diverging_css(q.v));
        ctx.fill();
        ctx.set_stroke_style_str(&th.line);
        ctx.stroke();
    }

    // The data, each point at the height of its target.
    for (p, held_out) in visible_points(t, ui) {
        let (px, py, _) = project(p.x, p.y, p.label);
        draw_point(ctx, th, px, py, 2.4, p.label, held_out);
    }
}

// ------------------------------------------------------------------------------------ network

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NodeKind {
    /// An input feature and whether it is switched on.
    Input(Feature, bool),
    /// (hidden layer, neuron)
    Hidden(usize, usize),
    Output,
}

#[derive(Clone, Copy, Debug)]
pub struct Node {
    pub kind: NodeKind,
    pub x: f64,
    pub y: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Link {
    /// Index of the layer that owns the weight, then the neuron it enters and the input it leaves.
    pub layer: usize,
    pub j: usize,
    pub k: usize,
    pub a: (f64, f64),
    pub b: (f64, f64),
    pub w: f64,
}

pub struct NetLayout {
    /// Side of a node's square.
    pub s: f64,
    pub nodes: Vec<Node>,
    pub links: Vec<Link>,
    /// Centre of each column and its heading.
    pub columns: Vec<(f64, String)>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Hit {
    Node(NodeKind),
    Link { layer: usize, j: usize, k: usize },
}

pub fn net_layout(cfg: &Config, net: &Net, lecture: u8, w: f64, h: f64) -> NetLayout {
    let inputs: Vec<(Feature, bool)> =
        Feature::ALL.iter().copied().map(|f| (f, cfg.features.contains(&f))).filter(|(_, on)| lecture >= 2 || *on).collect();
    let mut counts = vec![inputs.len()];
    counts.extend(cfg.hidden.iter().copied());
    counts.push(1);
    let n_cols = counts.len();
    let (left, right, top, bottom) = (62.0, 18.0, 30.0, 12.0);
    let rows = counts.iter().copied().max().unwrap_or(1).max(4) as f64;
    let spacing = (h - top - bottom) / rows;
    let pitch = (w - left - right) / (n_cols as f64 - 1.0);
    let s = (spacing * 0.8).min(46.0).min(pitch * 0.5).max(8.0);
    let col_x = |c: usize| left + (w - left - right - s) * c as f64 / (n_cols as f64 - 1.0);
    let node_y = |count: usize, i: usize| top + (h - top - bottom - count as f64 * spacing) / 2.0 + (spacing - s) / 2.0 + i as f64 * spacing;

    let mut nodes = Vec::new();
    let mut columns = Vec::new();
    // For each column, the nodes a link can start from or end at.
    let mut wired: Vec<Vec<usize>> = Vec::new();

    let mut active = Vec::new();
    for (i, (f, on)) in inputs.iter().enumerate() {
        if *on {
            active.push(nodes.len());
        }
        nodes.push(Node { kind: NodeKind::Input(*f, *on), x: col_x(0), y: node_y(inputs.len(), i) });
    }
    wired.push(active);
    columns.push((col_x(0) + s / 2.0, "inputs".to_string()));
    for (l, count) in cfg.hidden.iter().enumerate() {
        let mut col = Vec::new();
        for j in 0..*count {
            col.push(nodes.len());
            nodes.push(Node { kind: NodeKind::Hidden(l, j), x: col_x(l + 1), y: node_y(*count, j) });
        }
        wired.push(col);
        columns.push((col_x(l + 1) + s / 2.0, format!("layer {}", l + 1)));
    }
    wired.push(vec![nodes.len()]);
    nodes.push(Node { kind: NodeKind::Output, x: col_x(n_cols - 1), y: node_y(1, 0) });
    columns.push((col_x(n_cols - 1) + s / 2.0, "output".to_string()));

    let mut links = Vec::new();
    for (li, layer) in net.layers.iter().enumerate() {
        let (sources, targets) = (&wired[li], &wired[li + 1]);
        for (j, tj) in targets.iter().enumerate() {
            for (k, sk) in sources.iter().enumerate() {
                if j < layer.n_out && k < layer.n_in {
                    links.push(Link {
                        layer: li,
                        j,
                        k,
                        a: (nodes[*sk].x + s, nodes[*sk].y + s / 2.0),
                        b: (nodes[*tj].x, nodes[*tj].y + s / 2.0),
                        w: layer.weight(j, k),
                    });
                }
            }
        }
    }
    NetLayout { s, nodes, links, columns }
}

fn bezier_point(l: &Link, t: f64) -> (f64, f64) {
    let dx = (l.b.0 - l.a.0) * 0.5;
    let (c1, c2) = ((l.a.0 + dx, l.a.1), (l.b.0 - dx, l.b.1));
    let u = 1.0 - t;
    let f = |p0: f64, p1: f64, p2: f64, p3: f64| u * u * u * p0 + 3.0 * u * u * t * p1 + 3.0 * u * t * t * p2 + t * t * t * p3;
    (f(l.a.0, c1.0, c2.0, l.b.0), f(l.a.1, c1.1, c2.1, l.b.1))
}

pub fn net_hit(lay: &NetLayout, x: f64, y: f64) -> Option<Hit> {
    for n in &lay.nodes {
        if x >= n.x && x <= n.x + lay.s && y >= n.y && y <= n.y + lay.s {
            return Some(Hit::Node(n.kind));
        }
    }
    let mut best: Option<(f64, &Link)> = None;
    for l in &lay.links {
        for i in 0..=24 {
            let (bx, by) = bezier_point(l, i as f64 / 24.0);
            let d2 = (bx - x).powi(2) + (by - y).powi(2);
            if d2 < 25.0 && best.map_or(true, |b| d2 < b.0) {
                best = Some((d2, l));
            }
        }
    }
    best.map(|(_, l)| Hit::Link { layer: l.layer, j: l.j, k: l.k })
}

fn feature_scale(f: Feature) -> f64 {
    match f {
        Feature::X | Feature::Y => DOMAIN,
        Feature::X2 | Feature::Y2 | Feature::XY => DOMAIN * DOMAIN,
        Feature::SinX | Feature::SinY => 1.0,
    }
}

pub fn network(t: &Trainer, ui: &Ui, th: &Theme, hover: Option<Hit>) {
    let Some(c) = canvas("net") else { return };
    let ctx = &c.ctx;
    let lay = net_layout(&t.cfg, &t.net, ui.lecture, c.w, c.h);
    const N: usize = 14;
    let cache = t.eval_grid(-DOMAIN, DOMAIN, -DOMAIN, DOMAIN, N, N);
    let n_layers = t.net.layers.len();

    ctx.set_font(TEXT);
    ctx.set_fill_style_str(&th.muted);
    ctx.set_text_align("center");
    ctx.set_text_baseline("middle");
    for (x, name) in &lay.columns {
        let _ = ctx.fill_text(name, *x, 14.0);
    }

    for l in &lay.links {
        let hot = hover == Some(Hit::Link { layer: l.layer, j: l.j, k: l.k });
        let dx = (l.b.0 - l.a.0) * 0.5;
        ctx.begin_path();
        ctx.move_to(l.a.0, l.a.1);
        ctx.bezier_curve_to(l.a.0 + dx, l.a.1, l.b.0 - dx, l.b.1, l.b.0, l.b.1);
        if l.w == 0.0 {
            // A weight of exactly zero (the L1 penalty produces them) is drawn as a thin dashed line.
            let dash = js_sys::Array::of2(&3.0.into(), &3.0.into());
            let _ = ctx.set_line_dash(dash.as_ref());
            ctx.set_stroke_style_str(&th.muted);
            ctx.set_line_width(if hot { 2.0 } else { 1.0 });
            ctx.set_global_alpha(if hot { 1.0 } else { 0.6 });
        } else {
            ctx.set_stroke_style_str(if l.w > 0.0 { &th.pos } else { &th.neg });
            ctx.set_line_width(0.6 + 4.4 * (l.w.abs().min(2.0) / 2.0) + if hot { 1.5 } else { 0.0 });
            ctx.set_global_alpha(if hot { 1.0 } else { 0.7 });
        }
        ctx.stroke();
        let _ = ctx.set_line_dash(js_sys::Array::new().as_ref());
        ctx.set_global_alpha(1.0);
    }

    let grid_xy = |i: usize| {
        let (r, cidx) = (i / N, i % N);
        (-DOMAIN + (cidx as f64 + 0.5) / N as f64 * 2.0 * DOMAIN, DOMAIN - (r as f64 + 0.5) / N as f64 * 2.0 * DOMAIN)
    };
    for n in &lay.nodes {
        let s = lay.s;
        let mut alpha = 1.0;
        match n.kind {
            NodeKind::Input(f, on) => {
                if !on {
                    alpha = 0.28;
                }
                ctx.set_global_alpha(alpha);
                blit(ctx, N, N, |i| { let (x, y) = grid_xy(i); th.diverging(f.eval(x, y) / feature_scale(f)) }, n.x, n.y, s, s, true);
                ctx.set_font(MONO);
                ctx.set_fill_style_str(&th.fg2);
                ctx.set_text_align("right");
                ctx.set_text_baseline("middle");
                let _ = ctx.fill_text(f.label(), n.x - 8.0, n.y + s / 2.0);
            }
            NodeKind::Hidden(layer, j) => {
                let width = t.net.layers[layer].n_out;
                let values = &cache.a[layer + 1];
                blit(ctx, N, N, |i| th.diverging(values[i * width + j]), n.x, n.y, s, s, true);
            }
            NodeKind::Output => {
                let values = &cache.a[n_layers];
                blit(ctx, N, N, |i| th.diverging(values[i]), n.x, n.y, s, s, true);
            }
        }
        let selected = matches!((n.kind, ui.selected), (NodeKind::Hidden(l, j), Some((sl, sj))) if l == sl && j == sj)
            || (n.kind == NodeKind::Output && ui.selected.is_none() && ui.lecture >= 2);
        let hot = hover == Some(Hit::Node(n.kind));
        ctx.set_stroke_style_str(if selected || hot { &th.fg } else { &th.muted });
        ctx.set_line_width(if selected { 2.0 } else { 1.0 });
        let inset = if selected { 0.0 } else { 0.5 };
        ctx.stroke_rect(n.x + inset, n.y + inset, s - 2.0 * inset, s - 2.0 * inset);
        ctx.set_global_alpha(1.0);
    }

    // Skip connections: an arc from each neuron of the earlier layer to the neuron of the later
    // layer that its value is added to. A longer jump arcs higher, so arcs do not hide each other.
    for (li, layer) in t.net.layers.iter().enumerate() {
        for source in &layer.skip_from {
            for j in 0..layer.n_out {
                let from = lay.nodes.iter().find(|n| n.kind == NodeKind::Hidden(*source, j));
                let to = lay.nodes.iter().find(|n| n.kind == NodeKind::Hidden(li, j));
                if let (Some(a), Some(b)) = (from, to) {
                    let (x0, x1) = (a.x + lay.s / 2.0, b.x + lay.s / 2.0);
                    let lift = lay.s * (0.35 + 0.25 * (li - source) as f64);
                    ctx.begin_path();
                    ctx.move_to(x0, a.y);
                    ctx.quadratic_curve_to((x0 + x1) / 2.0, a.y.min(b.y) - lift, x1, b.y);
                    ctx.set_stroke_style_str(&th.fg);
                    ctx.set_line_width(1.4);
                    ctx.set_global_alpha(0.8);
                    ctx.stroke();
                    ctx.set_global_alpha(1.0);
                }
            }
        }
    }
}

/// The name of a vertical axis, written upwards along it and centred on (x, y).
pub fn upright_label(ctx: &Ctx, label: &str, x: f64, y: f64, colour: &str) {
    if label.is_empty() {
        return;
    }
    ctx.save();
    let _ = ctx.translate(x, y);
    let _ = ctx.rotate(-std::f64::consts::FRAC_PI_2);
    ctx.set_font(TEXT);
    ctx.set_fill_style_str(colour);
    ctx.set_text_align("center");
    ctx.set_text_baseline("middle");
    let _ = ctx.fill_text(label, 0.0, 0.0);
    ctx.restore();
}

// ------------------------------------------------------------------------------------ loss

/// The loss chart of the plane page: kept runs first, the run in progress on top.
pub fn loss_chart<'a>(t: &'a Trainer, ui: &'a Ui, saved: &'a [SavedRun], th: &'a Theme) -> Chart<'a> {
    let mut curves: Vec<Curve> =
        saved.iter().map(|r| Curve { name: &r.label, colour: &th.runs[r.slot % th.runs.len()], history: &r.history }).collect();
    curves.push(Curve { name: "this run", colour: &th.fg, history: &t.history });
    Chart { canvas: "loss", curves, view: &ui.chart, both: ui.lecture >= 3, first: "training", second: "validation", fixed: None, percent: false, y_label: "mean squared error" }
}
