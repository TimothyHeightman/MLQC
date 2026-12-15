//! What the digits page draws besides its two charts: the image traced through the network, the
//! confusion matrix, the grid of test images, and the pad that shows or takes a digit.
//!
//! Nothing here shows a weight. The trace shows what each neuron outputs for one image, which is
//! as far into the network as lecture 2 looks.

use crate::draw::{blit, canvas, Rect, Theme, MONO, TEXT};
use mlqc_engine::digits::{predicted_digit, CLASSES, PIXELS, SIDE};

/// The side of a square image of `pixels` numbers.
pub fn side_of(pixels: usize) -> usize {
    (pixels as f64).sqrt().round() as usize
}

/// What a class is called on the page: a digit, or one of the two phases of the Ising page.
pub fn class_name(classes: usize, k: usize) -> String {
    if classes == 2 {
        ["ordered", "disordered"][k.min(1)].to_string()
    } else {
        k.to_string()
    }
}
use mlqc_engine::{softmax_rows, DigitsTrainer, Output};

fn text(ctx: &web_sys::CanvasRenderingContext2d, s: &str, x: f64, y: f64, font: &str, colour: &str, align: &str, baseline: &str) {
    ctx.set_font(font);
    ctx.set_fill_style_str(colour);
    ctx.set_text_align(align);
    ctx.set_text_baseline(baseline);
    let _ = ctx.fill_text(s, x, y);
}

/// The least space left between two labels of a row.
const LABEL_GAP: f64 = 8.0;

/// A label in a row of labels: where it is anchored and how ("left", "center" or "right"), and
/// the width of each of its forms, from the fullest to the shortest. A width of zero is a form
/// with nothing in it.
pub struct LabelSlot {
    pub x: f64,
    pub align: &'static str,
    pub widths: Vec<f64>,
}

impl LabelSlot {
    fn width(&self, level: usize) -> f64 {
        self.widths[level.min(self.widths.len() - 1)]
    }

    /// Where the label begins and ends when it is written in the form of `level`.
    fn span(&self, level: usize) -> (f64, f64) {
        let w = self.width(level);
        match self.align {
            "left" => (self.x, self.x + w),
            "right" => (self.x - w, self.x),
            _ => (self.x - w / 2.0, self.x + w / 2.0),
        }
    }
}

/// How a row of labels, given from left to right, is written so that no two of them touch: every
/// label in its form of the same level, the fullest level at which each clears its neighbour by
/// `LABEL_GAP`. A narrow drawing (a phone, or many layers side by side) gets the shorter forms.
/// If even the shortest forms collide, a label that would touch the one written before it is
/// left out. Returns the level and, for each label, whether it is written.
pub fn fit_labels(slots: &[LabelSlot]) -> (usize, Vec<bool>) {
    let levels = slots.iter().map(|s| s.widths.len()).max().unwrap_or(1);
    let written = |level: usize| {
        let mut end = f64::NEG_INFINITY;
        let mut shown = Vec::with_capacity(slots.len());
        for s in slots {
            let (from, to) = s.span(level);
            let fits = s.width(level) > 0.0 && from >= end + LABEL_GAP;
            if fits {
                end = to;
            }
            shown.push(fits);
        }
        shown
    };
    for level in 0..levels {
        let shown = written(level);
        // Nothing is left out but the forms that are empty at this level.
        if slots.iter().zip(&shown).all(|(s, fits)| *fits || s.width(level) == 0.0) {
            return (level, shown);
        }
    }
    (levels - 1, written(levels - 1))
}

/// One label of a row: its anchor, its alignment, its typeface and colour, and its forms from
/// the fullest to the shortest.
struct Label<'a> {
    x: f64,
    align: &'static str,
    font: &'a str,
    colour: &'a str,
    forms: Vec<String>,
}

/// A row of labels at one height, with the form of each settled before anything is drawn: the
/// fullest forms that leave every label clear of its neighbours (`fit_labels`). Each label is
/// then written where the drawing comes to its stage.
struct Row<'a> {
    labels: Vec<Label<'a>>,
    level: usize,
    shown: Vec<bool>,
    y: f64,
    baseline: &'static str,
}

impl<'a> Row<'a> {
    fn new(ctx: &web_sys::CanvasRenderingContext2d, labels: Vec<Label<'a>>, y: f64, baseline: &'static str) -> Row<'a> {
        let slots: Vec<LabelSlot> = labels
            .iter()
            .map(|l| {
                ctx.set_font(l.font);
                let widths = l.forms.iter().map(|form| ctx.measure_text(form).map_or(0.0, |m| m.width())).collect();
                LabelSlot { x: l.x, align: l.align, widths }
            })
            .collect();
        let (level, shown) = fit_labels(&slots);
        Row { labels, level, shown, y, baseline }
    }

    /// Write label `k` of the row, if the row has room for it.
    fn write(&self, ctx: &web_sys::CanvasRenderingContext2d, k: usize) {
        let (Some(l), Some(true)) = (self.labels.get(k), self.shown.get(k)) else { return };
        text(ctx, &l.forms[self.level.min(l.forms.len() - 1)], l.x, self.y, l.font, l.colour, l.align, self.baseline);
    }
}

/// A square image of side `side`, blocky, with a hairline frame.
fn image(c: &crate::draw::Canvas, th: &Theme, side: usize, pixels: &dyn Fn(usize) -> f64, r: Rect, frame: &str, weight: f64) {
    blit(&c.ctx, side, side, |i| th.ink(pixels(i)), r.x, r.y, r.w, r.h, false);
    c.ctx.set_stroke_style_str(frame);
    c.ctx.set_line_width(weight);
    let inset = weight / 2.0;
    c.ctx.stroke_rect(r.x + inset, r.y + inset, r.w - weight, r.h - weight);
}

pub fn thousands(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

// ------------------------------------------------------------------------------------ trace

/// A hidden layer drawn as a block of cells, one per neuron, filled column by column.
#[derive(Clone, Copy)]
pub struct Block {
    pub r: Rect,
    pub rows: usize,
    pub cell: f64,
    pub n: usize,
}

pub struct TraceLayout {
    pub img: Rect,
    pub blocks: Vec<Block>,
    pub out: Rect,
    /// Side of the input image, and the number of classes.
    pub side: usize,
    pub classes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TraceHit {
    Pixel(usize),
    Neuron(usize, usize),
    Output(usize),
}

const TRACE_TOP: f64 = 34.0;
const TRACE_BOTTOM: f64 = 26.0;

pub fn trace_layout(hidden: &[usize], pixels: usize, classes: usize, w: f64, h: f64) -> TraceLayout {
    let avail = h - TRACE_TOP - TRACE_BOTTOM;
    let side = avail.min(w * 0.26).min(210.0);
    let mid = TRACE_TOP + avail / 2.0;
    let img = Rect { x: 14.0, y: mid - side / 2.0, w: side, h: side };
    let out_w = (w * 0.24).clamp(120.0, 210.0);
    let out = Rect { x: w - out_w - 12.0, y: TRACE_TOP, w: out_w, h: avail };
    let (left, right) = (img.x + img.w, out.x);
    let mut blocks = Vec::new();
    for (l, n) in hidden.iter().enumerate() {
        let rows = (*n).min(16);
        let cols = n.div_ceil(rows);
        let slot = (right - left) / hidden.len() as f64;
        let cell = (avail / rows as f64).min(slot * 0.5 / cols as f64).min(16.0).max(3.0);
        let (bw, bh) = (cols as f64 * cell, rows as f64 * cell);
        let cx = left + slot * (l as f64 + 0.5);
        blocks.push(Block { r: Rect { x: cx - bw / 2.0, y: mid - bh / 2.0, w: bw, h: bh }, rows, cell, n: *n });
    }
    TraceLayout { img, blocks, out, side: side_of(pixels), classes }
}

fn out_row(out: &Rect, classes: usize, k: usize) -> (f64, f64) {
    let row = out.h / classes as f64;
    (out.y + k as f64 * row, row)
}

pub fn trace_hit(lay: &TraceLayout, output: Output, x: f64, y: f64) -> Option<TraceHit> {
    if lay.img.contains(x, y) {
        let side = lay.side;
        let (c, r) = (((x - lay.img.x) / lay.img.w * side as f64) as usize, ((y - lay.img.y) / lay.img.h * side as f64) as usize);
        return Some(TraceHit::Pixel(r.min(side - 1) * side + c.min(side - 1)));
    }
    for (l, b) in lay.blocks.iter().enumerate() {
        if b.r.contains(x, y) {
            let (c, r) = (((x - b.r.x) / b.cell) as usize, ((y - b.r.y) / b.cell) as usize);
            let j = c * b.rows + r.min(b.rows - 1);
            if j < b.n {
                return Some(TraceHit::Neuron(l, j));
            }
        }
    }
    if output == Output::TenNodes && lay.out.contains(x, y) {
        let k = ((y - lay.out.y) / lay.out.h * lay.classes as f64) as usize;
        return Some(TraceHit::Output(k.min(lay.classes - 1)));
    }
    None
}

/// One image followed through the network: its pixels, what every hidden neuron outputs for it,
/// and the answer. `truth` is its label when it has one.
pub fn trace(t: &DigitsTrainer, input: &[f64], truth: Option<u8>, th: &Theme, hover: Option<TraceHit>) {
    let Some(c) = canvas("trace") else { return };
    let ctx = &c.ctx;
    let classes = t.cfg.classes;
    let lay = trace_layout(&t.cfg.hidden, t.cfg.pixels, classes, c.w, c.h);
    let cache = t.trace(input);
    let n_layers = t.net.layers.len();

    // The funnels between the stages, each labelled with how many weights it stands for.
    let mut edges: Vec<(Rect, usize)> = vec![(lay.img, t.cfg.pixels)];
    edges.extend(lay.blocks.iter().map(|b| (b.r, b.n)));
    edges.push((lay.out, t.cfg.output.width(t.cfg.classes)));

    // The two rows of labels are settled before anything is drawn, so that each is written in a
    // form that fits: in full where there is room, shortened together where there is not (a
    // phone; three layers side by side).
    // Under the drawing: a caption, which is shortened and then gives way, and a count per funnel.
    let mut under = vec![Label { x: 14.0, align: "left", font: TEXT, colour: &th.muted, forms: vec!["weights in each step".to_string(), "weights".to_string(), String::new()] }];
    for pair in edges.windows(2) {
        let ((a, n_in), (b, n_out)) = (pair[0], pair[1]);
        under.push(Label { x: (a.x + a.w + b.x) / 2.0, align: "center", font: MONO, colour: &th.fg2, forms: vec![format!("{} × {}", thousands(n_in), n_out)] });
    }
    let under = Row::new(ctx, under, c.h - TRACE_BOTTOM + 8.0, "top");
    // Over the drawing: a name and a size for every stage.
    let what = if classes == 2 { "spins" } else { "pixels" };
    let title = match (t.cfg.output, classes) {
        (Output::OneNode, _) => "output · one number",
        (Output::TenNodes, 2) => "output · probability of each phase",
        (Output::TenNodes, _) => "output · probability of each digit",
    };
    let stage = |x: f64, align: &'static str, forms: Vec<String>| Label { x, align, font: TEXT, colour: &th.muted, forms };
    let mut over = vec![stage(lay.img.x, "left", vec![format!("input · {} {what}", t.cfg.pixels), format!("input · {}", t.cfg.pixels), "input".to_string()])];
    for (l, b) in lay.blocks.iter().enumerate() {
        over.push(stage(b.r.x + b.r.w / 2.0, "center", vec![format!("layer {} · {} neurons", l + 1, b.n), format!("layer {} · {}", l + 1, b.n), format!("layer {}", l + 1), (l + 1).to_string()]));
    }
    over.push(stage(lay.out.x + lay.out.w, "right", vec![title.to_string(), format!("output · {}", t.cfg.output.width(classes)), "output".to_string()]));
    let over = Row::new(ctx, over, 16.0, "middle");

    for (i, pair) in edges.windows(2).enumerate() {
        let ((a, _), (b, _)) = (pair[0], pair[1]);
        ctx.begin_path();
        ctx.move_to(a.x + a.w + 6.0, a.y);
        ctx.line_to(b.x - 6.0, b.y);
        ctx.line_to(b.x - 6.0, b.y + b.h);
        ctx.line_to(a.x + a.w + 6.0, a.y + a.h);
        ctx.close_path();
        ctx.set_global_alpha(0.5);
        ctx.set_fill_style_str(&th.line);
        ctx.fill();
        ctx.set_global_alpha(1.0);
        under.write(ctx, i + 1);
    }
    under.write(ctx, 0);

    // The image.
    image(&c, th, lay.side, &|i| shown_input(input[i]), lay.img, &th.muted, 1.0);
    over.write(ctx, 0);

    // Each hidden layer: a cell per neuron, coloured by what it outputs for this image.
    for (l, b) in lay.blocks.iter().enumerate() {
        let values = &cache.a[l + 1];
        for j in 0..b.n {
            let (col, row) = (j / b.rows, j % b.rows);
            let (x, y) = (b.r.x + col as f64 * b.cell, b.r.y + row as f64 * b.cell);
            ctx.set_fill_style_str(&th.diverging_css(values[j]));
            ctx.fill_rect(x + 0.5, y + 0.5, b.cell - 1.0, b.cell - 1.0);
            if hover == Some(TraceHit::Neuron(l, j)) {
                ctx.set_stroke_style_str(&th.fg);
                ctx.set_line_width(1.5);
                ctx.stroke_rect(x, y, b.cell, b.cell);
            }
        }
        over.write(ctx, l + 1);
    }

    // Skip connections: an arc over the layers it jumps, from the earlier block to the later one.
    for (l, layer) in t.net.layers.iter().enumerate() {
        for source in &layer.skip_from {
            let (Some(a), Some(b)) = (lay.blocks.get(*source), lay.blocks.get(l)) else { continue };
            let (x0, x1) = (a.r.x + a.r.w / 2.0, b.r.x + b.r.w / 2.0);
            let top = a.r.y.min(b.r.y);
            ctx.begin_path();
            ctx.move_to(x0, a.r.y - 2.0);
            ctx.quadratic_curve_to((x0 + x1) / 2.0, top - 10.0 - 3.0 * (l - source) as f64, x1, b.r.y - 2.0);
            ctx.set_stroke_style_str(&th.fg);
            ctx.set_line_width(1.5);
            ctx.stroke();
        }
    }

    // The answer.
    let out = &cache.a[n_layers];
    over.write(ctx, lay.blocks.len() + 1);
    match t.cfg.output {
        Output::TenNodes => {
            let q = softmax_rows(out, 1);
            let said = predicted_digit(Output::TenNodes, out) as usize;
            // Two classes have names, which need more room than a digit, and thinner bars than half the panel.
            let name_w = if classes == 2 { 76.0 } else { 18.0 };
            for k in 0..classes {
                let (y, row) = out_row(&lay.out, classes, k);
                let (y, row) = if classes == 2 { (y + row / 2.0 - 16.0, 32.0) } else { (y, row) };
                let (bar_x, bar_w) = (lay.out.x + name_w, lay.out.w - name_w - 44.0);
                let is_truth = truth == Some(k as u8);
                let (name_x, align) = if classes == 2 { (lay.out.x, "left") } else { (lay.out.x + 6.0, "center") };
                text(ctx, &class_name(classes, k), name_x, y + row / 2.0, MONO, if is_truth { &th.fg } else { &th.fg2 }, align, "middle");
                ctx.set_fill_style_str(&th.line);
                ctx.fill_rect(bar_x, y + row * 0.22, bar_w, row * 0.56);
                ctx.set_fill_style_str(if k == said { &th.pos } else { &th.muted });
                ctx.fill_rect(bar_x, y + row * 0.22, bar_w * q[k].clamp(0.0, 1.0), row * 0.56);
                if is_truth {
                    // The true digit is boxed, so a wrong answer shows as a bar outside the box.
                    ctx.set_stroke_style_str(&th.fg);
                    ctx.set_line_width(1.5);
                    ctx.stroke_rect(bar_x - 1.5, y + row * 0.22 - 1.5, bar_w + 3.0, row * 0.56 + 3.0);
                }
                text(ctx, &format!("{:.0}%", q[k] * 100.0), lay.out.x + lay.out.w, y + row / 2.0, MONO, &th.fg2, "right", "middle");
            }
        }
        Output::OneNode => {
            // One number on a scale from 0 to 9.
            let value = out[0] * 9.0;
            let x = lay.out.x + lay.out.w / 2.0;
            let at = |d: f64| lay.out.y + 10.0 + (d.clamp(-0.5, 9.5) + 0.5) / 10.0 * (lay.out.h - 20.0);
            ctx.set_stroke_style_str(&th.muted);
            ctx.set_line_width(1.0);
            ctx.begin_path();
            ctx.move_to(x, at(-0.5));
            ctx.line_to(x, at(9.5));
            ctx.stroke();
            // On a short drawing (a phone) the ten digits of the scale would run into each other:
            // there every second one is written, the true digit always, and not its two neighbours.
            let crowded = at(1.0) - at(0.0) < 11.0;
            for d in 0..CLASSES {
                let y = at(d as f64);
                ctx.begin_path();
                ctx.move_to(x - 5.0, y);
                ctx.line_to(x + 5.0, y);
                ctx.stroke();
                let is_truth = truth == Some(d as u8);
                if crowded && !is_truth && (d % 2 == 1 || truth.is_some_and(|t| (t as usize).abs_diff(d) == 1)) {
                    continue;
                }
                text(ctx, &d.to_string(), x - 14.0, y, MONO, if is_truth { &th.fg } else { &th.fg2 }, "right", "middle");
                if is_truth {
                    ctx.set_stroke_style_str(&th.fg);
                    ctx.stroke_rect(x - 30.0, y - 9.0, 22.0, 18.0);
                    ctx.set_stroke_style_str(&th.muted);
                }
            }
            if value.is_finite() {
                let y = at(value);
                ctx.set_fill_style_str(&th.pos);
                ctx.begin_path();
                ctx.move_to(x + 8.0, y);
                ctx.line_to(x + 20.0, y - 7.0);
                ctx.line_to(x + 20.0, y + 7.0);
                ctx.close_path();
                ctx.fill();
                text(ctx, &format!("{value:.2}"), x + 26.0, y, MONO, &th.fg, "left", "middle");
            }
        }
    }
    if matches!(hover, Some(TraceHit::Pixel(_))) {
        ctx.set_stroke_style_str(&th.fg);
        ctx.set_line_width(1.5);
        ctx.stroke_rect(lay.img.x, lay.img.y, lay.img.w, lay.img.h);
    }
}

// ------------------------------------------------------------------------------------ confusion matrix

/// As on the lecture's slide: a column per true digit, a row per predicted digit, and each row
/// divided by its total, so a row reads "of the images called 4, this share were truly 9".
pub struct Confusion {
    pub counts: [[u32; CLASSES]; CLASSES],
}

impl Confusion {
    /// (images with this predicted and true digit, share of the predicted digit's row).
    pub fn cell(&self, predicted: usize, truth: usize) -> (u32, f64) {
        let n = self.counts[truth][predicted];
        let row: u32 = (0..CLASSES).map(|t| self.counts[t][predicted]).sum();
        (n, if row == 0 { 0.0 } else { n as f64 / row as f64 })
    }
}

pub fn conf_rect(w: f64, h: f64) -> Rect {
    let side = (w - 46.0).min(h - 44.0);
    Rect { x: 36.0, y: 8.0, w: side, h: side }
}

/// (predicted digit, true digit) under a pixel.
pub fn conf_hit(w: f64, h: f64, x: f64, y: f64) -> Option<(usize, usize)> {
    let r = conf_rect(w, h);
    if !r.contains(x, y) {
        return None;
    }
    let cell = r.w / CLASSES as f64;
    Some((((y - r.y) / cell).min(9.0) as usize, ((x - r.x) / cell).min(9.0) as usize))
}

pub fn confusion(counts: &[[u32; CLASSES]; CLASSES], th: &Theme, hover: Option<(usize, usize)>, chosen: Option<(usize, usize)>) {
    let Some(c) = canvas("conf") else { return };
    let ctx = &c.ctx;
    let r = conf_rect(c.w, c.h);
    let cell = r.w / CLASSES as f64;
    let m = Confusion { counts: *counts };
    for p in 0..CLASSES {
        for truth in 0..CLASSES {
            let (n, share) = m.cell(p, truth);
            let (x, y) = (r.x + truth as f64 * cell, r.y + p as f64 * cell);
            ctx.set_fill_style_str(&th.diverging_css(share));
            ctx.fill_rect(x + 1.0, y + 1.0, cell - 2.0, cell - 2.0);
            if cell >= 26.0 && n > 0 {
                let label = if share >= 0.995 { "1.0".to_string() } else { format!("{share:.2}").trim_start_matches('0').to_string() };
                text(ctx, &label, x + cell / 2.0, y + cell / 2.0, MONO, if share > 0.55 { &th.surface } else { &th.fg2 }, "center", "middle");
            }
            if hover == Some((p, truth)) || chosen == Some((p, truth)) {
                ctx.set_stroke_style_str(&th.fg);
                ctx.set_line_width(if chosen == Some((p, truth)) { 2.0 } else { 1.0 });
                ctx.stroke_rect(x + 1.0, y + 1.0, cell - 2.0, cell - 2.0);
            }
        }
    }
    for d in 0..CLASSES {
        text(ctx, &d.to_string(), r.x + (d as f64 + 0.5) * cell, r.y + r.h + 6.0, MONO, &th.fg2, "center", "top");
        text(ctx, &d.to_string(), r.x - 8.0, r.y + (d as f64 + 0.5) * cell, MONO, &th.fg2, "right", "middle");
    }
    text(ctx, "true digit", r.x + r.w / 2.0, r.y + r.h + 22.0, TEXT, &th.muted, "center", "top");
    ctx.save();
    let _ = ctx.translate(10.0, r.y + r.h / 2.0);
    let _ = ctx.rotate(-std::f64::consts::FRAC_PI_2);
    text(ctx, "predicted digit", 0.0, 0.0, TEXT, &th.muted, "center", "middle");
    ctx.restore();
}

// ------------------------------------------------------------------------------------ grid of test images

pub const GRID_COLS: usize = 8;
pub const GRID_ROWS: usize = 4;
pub const GRID_PAGE: usize = GRID_COLS * GRID_ROWS;

fn grid_cell(w: f64, k: usize) -> Rect {
    let cw = w / GRID_COLS as f64;
    let side = cw - 8.0;
    Rect { x: (k % GRID_COLS) as f64 * cw + 4.0, y: (k / GRID_COLS) as f64 * (side + 22.0) + 4.0, w: side, h: side }
}

/// Which cell of the page is under a pixel.
pub fn grid_hit(w: f64, x: f64, y: f64) -> Option<usize> {
    (0..GRID_PAGE).find(|k| {
        let r = grid_cell(w, *k);
        x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h + 16.0
    })
}

/// `shown` lists, for each cell of the page, (pixels of the image, true digit, predicted digit if
/// the network has been tested, whether it is the selected image).
///
/// `captions`, where given, replace the line under each image.
pub fn grid(shown: &[(&[u8], u8, Option<u8>, bool)], captions: &[String], th: &Theme, hover: Option<usize>) {
    let Some(c) = canvas("grid") else { return };
    for (k, (pixels, truth, said, selected)) in shown.iter().enumerate() {
        let r = grid_cell(c.w, k);
        let wrong = said.is_some_and(|s| s != *truth);
        let (frame, weight) = if *selected { (&th.fg, 2.0) } else if hover == Some(k) { (&th.fg2, 1.0) } else if wrong { (&th.neg, 1.5) } else { (&th.line, 1.0) };
        // A byte is a grey level for a digit; for a spin configuration (side other than 28) it is up or down.
        let side = side_of(pixels.len());
        image(&c, th, side, &|i| if side == SIDE { pixels[i] as f64 / 255.0 } else { spin_ink(pixels[i] != 0) }, r, frame, weight);
        let caption = match (captions.get(k), said) {
            (Some(text), _) => text.clone(),
            (None, Some(s)) => format!("{truth} → {s}"),
            (None, None) => truth.to_string(),
        };
        text(&c.ctx, &caption, r.x + r.w / 2.0, r.y + r.h + 4.0, MONO, if wrong { &th.neg } else { &th.fg2 }, "center", "top");
    }
    if shown.is_empty() {
        text(&c.ctx, "no test image matches", c.w / 2.0, 40.0, TEXT, &th.muted, "center", "middle");
    }
}

// ------------------------------------------------------------------------------------ pad

/// How dark a spin is drawn: up in full ink, down in a grey that still stands out from the
/// panel. With down drawn as nothing, a lattice that had ordered downwards was an empty box.
pub fn spin_ink(up: bool) -> f64 {
    if up { 1.0 } else { 0.22 }
}

/// One input of a network as it is drawn: a pixel of a digit is its own grey level (0 to 1); a
/// spin is −1 or +1, and −1 gets the grey of a down spin.
pub fn shown_input(v: f64) -> f64 {
    if v < 0.0 { spin_ink(false) } else { v }
}

/// The selected image, large; or the digit being drawn.
pub fn pad(pixels: &[f64], th: &Theme, drawing: bool) {
    let Some(c) = canvas("pad") else { return };
    let r = Rect { x: 0.0, y: 0.0, w: c.w, h: c.h };
    image(&c, th, side_of(pixels.len()), &|i| pixels[i], r, &th.line, 1.0);
    if drawing && pixels.iter().all(|p| *p == 0.0) {
        text(&c.ctx, "draw a digit here", c.w / 2.0, c.h / 2.0, TEXT, &th.muted, "center", "middle");
    }
}

/// Paint a soft dot on a 28 × 28 image at a position given as fractions of its side.
pub fn paint(pixels: &mut [f64], fx: f64, fy: f64) {
    let (cx, cy) = (fx * SIDE as f64, fy * SIDE as f64);
    const RADIUS: f64 = 1.5;
    for r in 0..SIDE {
        for col in 0..SIDE {
            let d = ((col as f64 + 0.5 - cx).powi(2) + (r as f64 + 0.5 - cy).powi(2)).sqrt();
            if d < RADIUS {
                let v = (1.0 - d / RADIUS).powf(0.6);
                let p = &mut pixels[r * SIDE + col];
                *p = p.max(v);
            }
        }
    }
}

/// MNIST digits sit with their centre of mass in the middle of the image; a drawn digit is moved
/// the same way before the network sees it.
pub fn centred(pixels: &[f64]) -> Vec<f64> {
    let total: f64 = pixels.iter().sum();
    if total <= 0.0 {
        return pixels.to_vec();
    }
    let (mut mx, mut my) = (0.0, 0.0);
    for (i, p) in pixels.iter().enumerate() {
        mx += p * (i % SIDE) as f64;
        my += p * (i / SIDE) as f64;
    }
    let (dx, dy) = ((13.5 - mx / total).round() as isize, (13.5 - my / total).round() as isize);
    let mut out = vec![0.0; PIXELS];
    for r in 0..SIDE as isize {
        for col in 0..SIDE as isize {
            let (sr, sc) = (r - dy, col - dx);
            if (0..SIDE as isize).contains(&sr) && (0..SIDE as isize).contains(&sc) {
                out[(r * SIDE as isize + col) as usize] = pixels[(sr * SIDE as isize + sc) as usize];
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn centring_moves_the_centre_of_mass_to_the_middle() {
        let mut img = vec![0.0; PIXELS];
        paint(&mut img, 0.2, 0.25);
        paint(&mut img, 0.25, 0.3);
        let c = centred(&img);
        let total: f64 = c.iter().sum();
        assert!((total - img.iter().sum::<f64>()).abs() < 1e-12, "ink was lost");
        let mx: f64 = c.iter().enumerate().map(|(i, p)| p * (i % SIDE) as f64).sum::<f64>() / total;
        let my: f64 = c.iter().enumerate().map(|(i, p)| p * (i / SIDE) as f64).sum::<f64>() / total;
        assert!((mx - 13.5).abs() <= 0.5 && (my - 13.5).abs() <= 0.5, "centre of mass at ({mx}, {my})");
        assert_eq!(centred(&vec![0.0; PIXELS]), vec![0.0; PIXELS]);
    }

    /// A row of labels as `trace` makes it: the input on the left, a label centred on each
    /// layer, the output on the right, about 7 pixels a letter.
    fn label_slots(width: f64, layers: usize) -> Vec<LabelSlot> {
        let lay = trace_layout(&vec![21; layers], PIXELS, CLASSES, width, width * 0.46);
        let w = |forms: &[&str]| forms.iter().map(|f| f.chars().count() as f64 * 7.0).collect::<Vec<_>>();
        let mut slots = vec![LabelSlot { x: lay.img.x, align: "left", widths: w(&["input · 784 pixels", "input · 784", "input"]) }];
        for b in &lay.blocks {
            slots.push(LabelSlot { x: b.r.x + b.r.w / 2.0, align: "center", widths: w(&["layer 1 · 21 neurons", "layer 1 · 21", "layer 1", "1"]) });
        }
        slots.push(LabelSlot { x: lay.out.x + lay.out.w, align: "right", widths: w(&["output · probability of each digit", "output · 10", "output"]) });
        slots
    }

    /// The labels written, as (from, to), in the order of the row.
    fn written(slots: &[LabelSlot]) -> (usize, Vec<(f64, f64)>) {
        let (level, shown) = fit_labels(slots);
        (level, slots.iter().zip(shown).filter(|(_, s)| *s).map(|(slot, _)| slot.span(level)).collect())
    }

    #[test]
    fn labels_of_a_row_never_touch() {
        // A desktop drawing with one layer has room for every label in full.
        let (level, spans) = written(&label_slots(780.0, 1));
        assert_eq!((level, spans.len()), (0, 3));
        // A phone does not: shorter forms, all three labels still there, none touching.
        let (level, spans) = written(&label_slots(340.0, 1));
        assert!(level > 0 && spans.len() == 3, "level {level}, {spans:?}");
        // Whatever the width and the number of layers, what is written keeps its distance.
        for width in (120..1400).step_by(20) {
            for layers in 0..=3 {
                let slots = label_slots(width as f64, layers);
                let (level, spans) = written(&slots);
                assert!(spans.windows(2).all(|p| p[1].0 >= p[0].1 + LABEL_GAP), "width {width}, {layers} layers: {spans:?}");
                // The fullest level that fits is the one chosen: the level before it would collide.
                if level > 0 && spans.len() == slots.len() {
                    let fuller: Vec<(f64, f64)> = slots.iter().map(|s| s.span(level - 1)).collect();
                    assert!(fuller.windows(2).any(|p| p[1].0 < p[0].1 + LABEL_GAP), "width {width}, {layers} layers: level {level} where {} fits", level - 1);
                }
            }
        }
        // Labels that cannot fit in any form: the row drops those that would touch, never overlaps.
        let crowd: Vec<LabelSlot> = (0..6).map(|k| LabelSlot { x: 10.0 * k as f64, align: "center", widths: vec![40.0, 30.0] }).collect();
        let (level, spans) = written(&crowd);
        assert_eq!((level, spans.len()), (1, 2), "{spans:?}");
        // A form with nothing in it is not a label, and does not push the others to shorter forms.
        let caption = [LabelSlot { x: 0.0, align: "left", widths: vec![100.0, 0.0] }, LabelSlot { x: 60.0, align: "center", widths: vec![50.0] }];
        assert_eq!(fit_labels(&caption), (1, vec![false, true]));
    }

    #[test]
    fn layouts_and_hits_agree() {
        let lay = trace_layout(&[21, 128, 4], PIXELS, CLASSES, 780.0, 360.0);
        assert_eq!(lay.blocks.len(), 3);
        for (l, b) in lay.blocks.iter().enumerate() {
            let (x, y) = (b.r.x + b.cell * 0.5, b.r.y + b.cell * 0.5);
            assert_eq!(trace_hit(&lay, Output::TenNodes, x, y), Some(TraceHit::Neuron(l, 0)));
            assert!(b.r.x >= lay.img.x + lay.img.w && b.r.x + b.r.w <= lay.out.x, "block {l} overlaps its neighbours");
        }
        assert_eq!(trace_hit(&lay, Output::TenNodes, lay.img.x + 1.0, lay.img.y + 1.0), Some(TraceHit::Pixel(0)));
        assert_eq!(conf_hit(400.0, 420.0, 37.0, 9.0), Some((0, 0)));
        assert_eq!(grid_hit(400.0, 6.0, 6.0), Some(0));
        assert_eq!(thousands(16485), "16,485");
        let m = Confusion { counts: { let mut c = [[0; CLASSES]; CLASSES]; c[9][4] = 1; c[4][4] = 3; c } };
        assert_eq!(m.cell(4, 9), (1, 0.25));
    }
}
