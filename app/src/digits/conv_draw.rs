//! The layer view of the Convolution page, drawn in the manner of the LeNet figure: the image,
//! then each stage as a stack of maps (one plane per window), the dense layer as a column of
//! cells, and the ten outputs. Every plane is live: it shows what that window produces for the
//! image on the pad.
//!
//! One cell is always in focus (the cell under the pointer, or else the cell the movable window
//! on the image produces). Its receptive field is outlined on every earlier stage, back to the
//! image, and joined by lines: that is what the window size, the stride and the pooling do.

use crate::draw::{blit, canvas, Rect, Theme, MONO, TEXT};
use mlqc_engine::cnn::{Cnn, CnnTrainer, Pool, Shape};
use super::draw::class_name;

const TOP: f64 = 34.0;
const BOTTOM: f64 = 28.0;
/// How far each plane of a stack is shifted from the one in front of it.
const OFFSET: f64 = 5.0;
const MAX_PLANES: usize = 6;

pub struct Stack {
    /// 2·block + 1 for a block's activations, 2·block + 2 for its output after pooling.
    pub what: usize,
    pub block: usize,
    pub shape: Shape,
    /// The plane at the front.
    pub front: Rect,
    pub planes: usize,
    pub label: String,
}

pub struct Layout {
    /// Side of the input image, and the number of classes.
    pub side: usize,
    pub classes: usize,
    pub img: Rect,
    pub stacks: Vec<Stack>,
    /// The dense layer: its box, the number of rows of cells, the size of a cell.
    pub dense: Option<(Rect, usize, f64)>,
    pub out: Rect,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LayerHit {
    /// A pixel of the image: row, column.
    Image(usize, usize),
    /// A cell of the front plane of a stack.
    Cell { stack: usize, y: usize, x: usize },
    Dense(usize),
    Output(usize),
}

pub fn layout(net: &Cnn, w: f64, h: f64) -> Layout {
    let avail = h - TOP - BOTTOM;
    let mid = TOP + avail / 2.0;
    let side = (avail * 0.8).min(w * 0.17).min(170.0);
    let img = Rect { x: 12.0, y: mid - side / 2.0, w: side, h: side };
    let out_w = (w * 0.2).clamp(110.0, 180.0);
    let out = Rect { x: w - out_w - 10.0, y: TOP, w: out_w, h: avail };
    let mut right = out.x - 16.0;
    let dense = (net.dense > 0).then(|| {
        let rows = net.dense.min(32);
        let cell = (avail / rows as f64).min(10.0);
        let cols = net.dense.div_ceil(rows);
        let r = Rect { x: right - cols as f64 * cell, y: mid - rows as f64 * cell / 2.0, w: cols as f64 * cell, h: rows as f64 * cell };
        right = r.x - 16.0;
        (r, rows, cell)
    });
    let mut kinds: Vec<(usize, usize, Shape, String)> = Vec::new();
    for (b, (blk, st)) in net.blocks.iter().zip(&net.stages).enumerate() {
        kinds.push((2 * b + 1, b, st.conv, format!("C{} · {} @ {} × {}", b + 1, st.conv.c, st.conv.h, st.conv.w)));
        if blk.pool != Pool::None {
            kinds.push((2 * b + 2, b, st.out, format!("S{} · {} @ {} × {}", b + 1, st.out.c, st.out.h, st.out.w)));
        }
    }
    let left = img.x + img.w + 16.0;
    let slot = if kinds.is_empty() { 0.0 } else { (right - left) / kinds.len() as f64 };
    let stacks = kinds
        .into_iter()
        .enumerate()
        .map(|(i, (what, block, shape, label))| {
            let planes = shape.c.min(MAX_PLANES);
            let spread = (planes - 1) as f64 * OFFSET;
            let side = (img.w * (shape.h as f64 / net.side as f64).powf(0.55)).min(slot - spread - 12.0).min(avail - spread).max(14.0);
            let x = left + slot * i as f64 + (slot - side - spread) / 2.0;
            Stack { what, block, shape, front: Rect { x, y: mid - side / 2.0 + spread / 2.0, w: side, h: side }, planes, label }
        })
        .collect();
    Layout { side: net.side, classes: net.classes, img, stacks, dense, out }
}

pub fn hit(lay: &Layout, x: f64, y: f64) -> Option<LayerHit> {
    if lay.img.contains(x, y) {
        let cell = lay.img.w / lay.side as f64;
        return Some(LayerHit::Image((((y - lay.img.y) / cell) as usize).min(lay.side - 1), (((x - lay.img.x) / cell) as usize).min(lay.side - 1)));
    }
    for (i, s) in lay.stacks.iter().enumerate() {
        if s.front.contains(x, y) {
            let cell = s.front.w / s.shape.w as f64;
            return Some(LayerHit::Cell { stack: i, y: (((y - s.front.y) / cell) as usize).min(s.shape.h - 1), x: (((x - s.front.x) / cell) as usize).min(s.shape.w - 1) });
        }
    }
    if let Some((r, rows, cell)) = lay.dense {
        if r.contains(x, y) {
            let j = ((x - r.x) / cell) as usize * rows + (((y - r.y) / cell) as usize).min(rows - 1);
            return Some(LayerHit::Dense(j));
        }
    }
    if lay.out.contains(x, y) {
        return Some(LayerHit::Output((((y - lay.out.y) / lay.out.h * lay.classes as f64) as usize).min(lay.classes - 1)));
    }
    None
}

/// The cell of the first block's activations whose window is centred nearest to a pixel of the image.
pub fn window_cell(net: &Cnn, row: usize, col: usize) -> Option<(usize, usize)> {
    let (b, st) = (net.blocks.first()?, net.stages.first()?);
    let at = |p: usize, n: usize| {
        let v = (p as f64 + st.pad as f64 - (b.window as f64 - 1.0) / 2.0) / b.stride as f64;
        (v.round().max(0.0) as usize).min(n - 1)
    };
    Some((at(row, st.conv.h), at(col, st.conv.w)))
}

/// The stack a receptive field of kind `what` is drawn on. A block without pooling has no stack
/// of its own for its output: its output is its activations.
fn stack_of(lay: &Layout, what: usize) -> Option<&Stack> {
    lay.stacks.iter().find(|s| s.what == what).or_else(|| lay.stacks.iter().find(|s| what % 2 == 0 && what > 0 && s.what == what - 1))
}

fn text(ctx: &web_sys::CanvasRenderingContext2d, s: &str, x: f64, y: f64, font: &str, colour: &str, align: &str) {
    ctx.set_font(font);
    ctx.set_fill_style_str(colour);
    ctx.set_text_align(align);
    ctx.set_text_baseline("middle");
    let _ = ctx.fill_text(s, x, y);
}

/// Words for the tooltip of a cell: which stage and map it is, and how much of the image it sees.
/// The words for an output under the pointer: how its score is put together.
pub fn describe_output(net: &Cnn, pass: &mlqc_engine::cnn::Pass, k: usize) -> String {
    let (bias, terms) = net.output_terms(pass, k);
    let score = bias + terms.iter().sum::<f64>();
    let name = if net.classes == 2 { class_name(2, k) } else { format!("digit {k}") };
    let rank = 1 + pass.logits.iter().filter(|l| **l > pass.logits[k]).count();
    let (what, unit) = if net.dense > 0 {
        (format!("the {} units of the dense layer", net.dense), "unit")
    } else if net.blocks.is_empty() {
        (format!("the {} pixels", terms.len()), "pixel")
    } else {
        (format!("the {} cells of the last block", terms.len()), "cell")
    };
    let mut order: Vec<usize> = (0..terms.len()).collect();
    order.sort_by(|a, b| terms[*b].total_cmp(&terms[*a]));
    let list = |ids: &[usize]| ids.iter().map(|j| format!("{unit} {} ({:+.2})", j + 1, terms[*j])).collect::<Vec<_>>().join(", ");
    let up: Vec<usize> = order.iter().copied().filter(|j| terms[*j] > 0.0).take(3).collect();
    let down: Vec<usize> = order.iter().rev().copied().filter(|j| terms[*j] < 0.0).take(3).collect();
    let mut html = format!("<b>{name}</b><br>score = bias + the sum of weight × output over {what}<br>= {bias:.2} (bias) {:+.2} = <b>{score:.2}</b>, the {} of {}", score - bias, ordinal(rank), net.classes);
    if !up.is_empty() {
        html += &format!("<br>adding most: {}", list(&up));
    }
    if !down.is_empty() {
        html += &format!("<br>taking away most: {}", list(&down));
    }
    html + "<br>The bar is the softmax of the scores."
}

fn ordinal(n: usize) -> String {
    match n {
        1 => "highest".to_string(),
        2 => "second highest".to_string(),
        3 => "third highest".to_string(),
        n => format!("{n}th highest"),
    }
}

pub fn describe(net: &Cnn, lay: &Layout, stack: usize, front: usize, y: usize, x: usize, value: f64) -> String {
    let s = &lay.stacks[stack];
    let fields = net.receptive(s.block, y, x, s.what % 2 == 0);
    let on_image = fields.last().map_or((0, 0), |(_, t, l, b, r)| (b - t + 1, r - l + 1));
    format!(
        "<b>{} · map {} of {}</b><br>row {}, column {} · value <b>{value:.3}</b><br>sees a {} × {} patch of the image",
        s.label.split(" · ").next().unwrap_or(""),
        front % s.shape.c + 1,
        s.shape.c,
        y + 1,
        x + 1,
        on_image.0,
        on_image.1
    )
}

/// `focus` is the cell whose receptive field is shown: (stack, row, column). `fronts` says which
/// map of each stack is at the front.
#[allow(clippy::too_many_arguments)]
pub fn layers(t: &CnnTrainer, input: &[f64], truth: Option<u8>, th: &Theme, focus: Option<(usize, usize, usize)>, fronts: &[usize], window_held: bool, hover_out: Option<usize>) {
    let Some(c) = canvas("trace") else { return };
    let ctx = &c.ctx;
    let net = &t.net;
    let lay = layout(net, c.w, c.h);
    let pass = t.trace(input);

    // The image.
    let (side, classes) = (lay.side, lay.classes);
    blit(ctx, side, side, |i| th.ink(super::draw::shown_input(input[i])), lay.img.x, lay.img.y, lay.img.w, lay.img.h, false);
    ctx.set_stroke_style_str(&th.muted);
    ctx.set_line_width(1.0);
    ctx.stroke_rect(lay.img.x + 0.5, lay.img.y + 0.5, lay.img.w - 1.0, lay.img.h - 1.0);
    text(ctx, &format!("input · 1 @ {side} × {side}"), lay.img.x, 16.0, TEXT, &th.muted, "left");
    if let Some(b) = net.blocks.first() {
        let note = format!("{k} × {k} window · stride {}", b.stride, k = b.window);
        text(ctx, &note, lay.img.x, lay.img.y + lay.img.h + 14.0, MONO, &th.fg2, "left");
    }

    // The stacks, back planes first.
    for (i, s) in lay.stacks.iter().enumerate() {
        let values: &[f64] = if s.what % 2 == 1 { &pass.conv_a[s.block] } else { &pass.out[s.block] };
        let area = s.shape.h * s.shape.w;
        // Each stack is coloured relative to its own largest value: early in training the values are small.
        let scale = values.iter().fold(1e-9_f64, |m, v| if v.is_finite() { m.max(v.abs()) } else { m });
        let first = fronts.get(i).copied().unwrap_or(0) % s.shape.c;
        for p in (0..s.planes).rev() {
            let map = (first + p) % s.shape.c;
            let (x, y) = (s.front.x + p as f64 * OFFSET, s.front.y - p as f64 * OFFSET);
            blit(ctx, s.shape.w, s.shape.h, |k| th.diverging(values[map * area + k] / scale), x, y, s.front.w, s.front.h, false);
            ctx.set_stroke_style_str(&th.muted);
            ctx.set_line_width(1.0);
            ctx.stroke_rect(x + 0.5, y + 0.5, s.front.w - 1.0, s.front.h - 1.0);
        }
        let centre = s.front.x + (s.front.w + (s.planes - 1) as f64 * OFFSET) / 2.0;
        text(ctx, &s.label, centre, 16.0, TEXT, &th.muted, "center");
        if s.shape.c > 1 {
            text(ctx, &format!("map {}/{}", first + 1, s.shape.c), s.front.x + s.front.w / 2.0, s.front.y + s.front.h + 14.0, MONO, &th.fg2, "center");
        }
    }

    // A skip connection: an arc from the output of one block to the output of a later one, where it is added.
    for (from, to) in &net.skips {
        let last = |b: usize| lay.stacks.iter().rev().find(|s| s.block == b);
        let (Some(a), Some(b)) = (last(*from), last(*to)) else { continue };
        let top = |s: &Stack| (s.front.x + s.front.w / 2.0 + (s.planes - 1) as f64 * OFFSET / 2.0, s.front.y - (s.planes - 1) as f64 * OFFSET - 5.0);
        let ((x0, y0), (x1, y1)) = (top(a), top(b));
        ctx.set_stroke_style_str(&th.fg2);
        ctx.set_line_width(1.5);
        ctx.begin_path();
        ctx.move_to(x0, y0);
        ctx.bezier_curve_to(x0, TOP - 4.0, x1, TOP - 4.0, x1, y1);
        ctx.stroke();
        ctx.begin_path();
        ctx.move_to(x1 - 4.0, y1 - 6.0);
        ctx.line_to(x1, y1);
        ctx.line_to(x1 + 4.0, y1 - 6.0);
        ctx.stroke();
        text(ctx, "+ skip", (x0 + x1) / 2.0, TOP + 4.0, MONO, &th.fg2, "center");
    }

    // The dense layer and the outputs.
    if let Some((r, rows, cell)) = lay.dense {
        for (j, v) in pass.dense_a.iter().enumerate() {
            ctx.set_fill_style_str(&th.diverging_css(*v));
            ctx.fill_rect(r.x + (j / rows) as f64 * cell + 0.5, r.y + (j % rows) as f64 * cell + 0.5, cell - 1.0, cell - 1.0);
        }
        text(ctx, &format!("dense {}", net.dense), r.x + r.w / 2.0, c.h - BOTTOM / 2.0, MONO, &th.fg2, "center");
    }
    let q = pass.probabilities();
    let mut said = 0;
    for k in 1..classes {
        if q[k] > q[said] {
            said = k;
        }
    }
    text(ctx, if classes == 2 { "probability of each phase" } else { "probability of each digit" }, lay.out.x + lay.out.w, 16.0, TEXT, &th.muted, "right");
    let row = lay.out.h / classes as f64;
    // Two classes have names, which need more room than a digit, and thinner bars than half the panel.
    let name_w = if classes == 2 { 76.0 } else { 18.0 };
    for k in 0..classes {
        let y = lay.out.y + k as f64 * row;
        let (y, row) = if classes == 2 { (y + row / 2.0 - 16.0, 32.0) } else { (y, row) };
        let (bar_x, bar_w) = (lay.out.x + name_w, lay.out.w - name_w - 44.0);
        let is_truth = truth == Some(k as u8);
        let (name_x, align) = if classes == 2 { (lay.out.x, "left") } else { (lay.out.x + 6.0, "center") };
        text(ctx, &class_name(classes, k), name_x, y + row / 2.0, MONO, if is_truth { &th.fg } else { &th.fg2 }, align);
        ctx.set_fill_style_str(&th.line);
        ctx.fill_rect(bar_x, y + row * 0.22, bar_w, row * 0.56);
        ctx.set_fill_style_str(if k == said { &th.pos } else { &th.muted });
        ctx.fill_rect(bar_x, y + row * 0.22, bar_w * q[k].clamp(0.0, 1.0), row * 0.56);
        if is_truth {
            ctx.set_stroke_style_str(&th.fg);
            ctx.set_line_width(1.5);
            ctx.stroke_rect(bar_x - 1.5, y + row * 0.22 - 1.5, bar_w + 3.0, row * 0.56 + 3.0);
        }
        text(ctx, &format!("{:.0}%", q[k] * 100.0), lay.out.x + lay.out.w, y + row / 2.0, MONO, &th.fg2, "right");
    }

    // An output under the pointer: what it is made of. One line per unit of the dense layer,
    // blue where weight × output adds to the score and orange where it takes away, heavier the
    // larger the term. Without a dense layer the output reads every cell of the last block: the
    // map at the front is then coloured by its cells' terms.
    if let Some(k) = hover_out.filter(|k| *k < classes) {
        let (_, terms) = net.output_terms(&pass, k);
        let largest = terms.iter().fold(1e-12_f64, |m, v| if v.is_finite() { m.max(v.abs()) } else { m });
        let y = lay.out.y + (k as f64 + 0.5) * row;
        if let Some((r, rows, cell)) = lay.dense {
            for (j, term) in terms.iter().enumerate() {
                let share = (term.abs() / largest).clamp(0.0, 1.0);
                if share < 0.02 {
                    continue;
                }
                ctx.set_stroke_style_str(if *term >= 0.0 { &th.pos } else { &th.neg });
                ctx.set_global_alpha(0.25 + 0.75 * share);
                ctx.set_line_width(0.5 + 2.5 * share);
                ctx.begin_path();
                ctx.move_to(r.x + ((j / rows) as f64 + 1.0) * cell, r.y + ((j % rows) as f64 + 0.5) * cell);
                ctx.line_to(lay.out.x - 2.0, y);
                ctx.stroke();
            }
            ctx.set_global_alpha(1.0);
        } else if let Some(s) = lay.stacks.last() {
            let area = s.shape.h * s.shape.w;
            let first = fronts.get(lay.stacks.len() - 1).copied().unwrap_or(0) % s.shape.c;
            if terms.len() == area * s.shape.c {
                blit(ctx, s.shape.w, s.shape.h, |i| th.diverging(terms[first * area + i] / largest), s.front.x, s.front.y, s.front.w, s.front.h, false);
                ctx.set_stroke_style_str(&th.fg);
                ctx.set_line_width(1.5);
                ctx.stroke_rect(s.front.x + 0.5, s.front.y + 0.5, s.front.w - 1.0, s.front.h - 1.0);
                ctx.begin_path();
                ctx.move_to(s.front.x + s.front.w, s.front.y + s.front.h / 2.0);
                ctx.line_to(lay.out.x - 2.0, y);
                ctx.stroke();
            }
        }
        ctx.set_stroke_style_str(&th.fg);
        ctx.set_line_width(1.0);
        ctx.stroke_rect(lay.out.x - 1.5, lay.out.y + k as f64 * row + 0.5, lay.out.w + 3.0, row - 1.0);
    }

    // The cell in focus, and its receptive field on every earlier stage, joined by lines.
    let Some((si, y, x)) = focus.filter(|f| f.0 < lay.stacks.len()) else { return };
    let s = &lay.stacks[si];
    let cell_rect = |r: &Rect, shape_w: usize, top: usize, left: usize, bottom: usize, right: usize| {
        let cs = r.w / shape_w as f64;
        Rect { x: r.x + left as f64 * cs, y: r.y + top as f64 * cs, w: (right - left + 1) as f64 * cs, h: (bottom - top + 1) as f64 * cs }
    };
    let mut outlines: Vec<Rect> = vec![cell_rect(&s.front, s.shape.w, y.min(s.shape.h - 1), x.min(s.shape.w - 1), y.min(s.shape.h - 1), x.min(s.shape.w - 1))];
    for (what, top, left, bottom, right) in net.receptive(s.block, y.min(s.shape.h - 1), x.min(s.shape.w - 1), s.what % 2 == 0) {
        if what == s.what {
            continue; // the focus cell itself
        }
        if what == 0 {
            outlines.push(cell_rect(&lay.img, side, top, left, bottom, right));
        } else if let Some(st) = stack_of(&lay, what) {
            // A field on a stage that shares its stack with the one just drawn adds nothing.
            let r = cell_rect(&st.front, st.shape.w, top, left, bottom, right);
            if outlines.last().is_none_or(|o| (o.x - r.x).abs() > 0.5 || (o.w - r.w).abs() > 0.5 || (o.y - r.y).abs() > 0.5) {
                outlines.push(r);
            }
        }
    }
    ctx.set_stroke_style_str(&th.neg);
    for pair in outlines.windows(2) {
        let (later, earlier) = (pair[0], pair[1]);
        ctx.set_line_width(1.0);
        ctx.begin_path();
        ctx.move_to(earlier.x + earlier.w, earlier.y);
        ctx.line_to(later.x, later.y);
        ctx.move_to(earlier.x + earlier.w, earlier.y + earlier.h);
        ctx.line_to(later.x, later.y + later.h);
        ctx.stroke();
    }
    for (i, r) in outlines.iter().enumerate() {
        let on_image = i + 1 == outlines.len();
        ctx.set_line_width(if on_image && window_held { 3.0 } else { 2.0 });
        ctx.stroke_rect(r.x, r.y, r.w.max(2.0), r.h.max(2.0));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlqc_engine::cnn::{Block, CnnConfig};
    use mlqc_engine::Rng;

    fn net(blocks: Vec<Block>, dense: usize) -> Cnn {
        Cnn::new(&CnnConfig { blocks, dense, ..CnnConfig::default() }, &mut Rng::new(1)).unwrap()
    }

    #[test]
    fn stacks_fit_and_cells_can_be_hit() {
        let block = |filters, window, stride, same, pool| Block { filters, window, stride, same, pool };
        for (blocks, dense) in [
            (CnnConfig::default().blocks, 32),
            (vec![block(8, 7, 1, true, Pool::Max), block(16, 5, 1, true, Pool::Max)], 128),
            (vec![block(2, 3, 2, false, Pool::None)], 0),
            (vec![], 16),
        ] {
            let n = net(blocks.clone(), dense);
            for (w, h) in [(780.0, 380.0), (340.0, 170.0), (1200.0, 520.0)] {
                let lay = layout(&n, w, h);
                assert_eq!(lay.stacks.len(), blocks.iter().map(|b| 1 + (b.pool != Pool::None) as usize).sum::<usize>());
                let mut edge = lay.img.x + lay.img.w;
                for (i, s) in lay.stacks.iter().enumerate() {
                    assert!(s.front.w >= 14.0 && s.front.x.is_finite() && s.front.y.is_finite(), "{w}x{h}: stack {i} has no room");
                    if w >= 700.0 {
                        assert!(s.front.x >= edge - 1.0, "{w}x{h}: stack {i} overlaps what is before it");
                        edge = s.front.x + s.front.w + (s.planes - 1) as f64 * OFFSET;
                        assert!(edge <= lay.out.x + 1.0, "{w}x{h}: stack {i} runs into the outputs");
                    }
                    // The middle of a cell of the front plane is that cell.
                    let (cy, cx) = (s.shape.h / 2, s.shape.w / 2);
                    let cell = s.front.w / s.shape.w as f64;
                    let got = hit(&lay, s.front.x + (cx as f64 + 0.5) * cell, s.front.y + (cy as f64 + 0.5) * cell);
                    assert_eq!(got, Some(LayerHit::Cell { stack: i, y: cy, x: cx }));
                }
                assert_eq!(hit(&lay, lay.img.x + 1.0, lay.img.y + 1.0), Some(LayerHit::Image(0, 0)));
                assert!(matches!(hit(&lay, lay.out.x + 5.0, lay.out.y + 5.0), Some(LayerHit::Output(0))));
            }
        }
    }

    #[test]
    fn the_window_follows_the_pointer() {
        let n = net(CnnConfig::default().blocks, 32);
        // A 5 × 5 window without padding: its centre is two pixels in, so pixel 2 is cell 0 and pixel 25 cell 23.
        assert_eq!(window_cell(&n, 2, 25), Some((0, 23)));
        assert_eq!(window_cell(&n, 0, 27), Some((0, 23)));
        let fields = n.receptive(0, 0, 23, false);
        assert_eq!(fields.last(), Some(&(0, 0, 23, 4, 27)));
        assert_eq!(window_cell(&net(vec![], 16), 3, 3), None);
    }
}
