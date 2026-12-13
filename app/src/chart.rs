//! A line chart over epochs, shared by every page: the loss on the plane page, the loss and the
//! accuracy on the digits page. It knows about kept runs (several curves), a second value per
//! epoch drawn dashed (validation or test), a logarithmic scale, and a view that can be cropped
//! by dragging a box, zoomed with the wheel and reset.

use crate::dom;
use crate::draw::{canvas, dot, line, tick_label, ticks, Rect, Theme, MONO, TEXT};
use crate::ui::fmt;

/// What part of the chart is on show.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct View {
    /// Visible epochs; `None` follows the longest curve.
    pub xr: Option<(f64, f64)>,
    /// Visible values, low then high; `None` fits the curves.
    pub yr: Option<(f64, f64)>,
    pub log: bool,
}

impl View {
    pub fn zoomed(&self) -> bool {
        self.xr.is_some() || self.yr.is_some()
    }

    pub fn reset(&mut self) {
        self.xr = None;
        self.yr = None;
    }
}

/// One history on the chart: a kept run, or the run in progress. Each entry is (first, second),
/// for example (training loss, validation loss); entry 0 is before training.
pub struct Curve<'a> {
    pub name: &'a str,
    pub colour: &'a str,
    pub history: &'a [(f64, f64)],
}

pub struct Chart<'a> {
    /// Id of the canvas it is drawn on.
    pub canvas: &'a str,
    /// Kept runs first; the last curve is drawn on top.
    pub curves: Vec<Curve<'a>>,
    pub view: &'a View,
    /// Whether the second value of each entry is drawn (dashed) and reported.
    pub both: bool,
    /// What the first and the second value are called in the tooltip.
    pub first: &'a str,
    pub second: &'a str,
    /// The vertical range when the view is not cropped; `None` fits the curves from zero.
    pub fixed: Option<(f64, f64)>,
    /// Values are fractions shown as percentages (accuracy).
    pub percent: bool,
    /// The quantity on the vertical axis, written along it.
    pub y_label: &'a str,
}

#[derive(Clone, Copy)]
pub struct Geom {
    pub r: Rect,
    pub x0: f64,
    pub x1: f64,
    pub y0: f64,
    pub y1: f64,
    pub log: bool,
}

impl Geom {
    pub fn px_x(&self, epoch: f64) -> f64 {
        self.r.x + (epoch - self.x0) / (self.x1 - self.x0) * self.r.w
    }

    pub fn px_y(&self, v: f64) -> f64 {
        let f = if self.log { (v.max(1e-300).ln() - self.y0.ln()) / (self.y1.ln() - self.y0.ln()) } else { (v - self.y0) / (self.y1 - self.y0) };
        self.r.y + (1.0 - f) * self.r.h
    }

    pub fn epoch_at(&self, px: f64) -> f64 {
        self.x0 + (px - self.r.x) / self.r.w * (self.x1 - self.x0)
    }

    /// Inverse of `px_y`.
    pub fn value_at(&self, py: f64) -> f64 {
        let f = 1.0 - (py - self.r.y) / self.r.h;
        if self.log {
            (self.y0.ln() + f * (self.y1.ln() - self.y0.ln())).exp()
        } else {
            self.y0 + f * (self.y1 - self.y0)
        }
    }
}

/// The part of a history that falls inside the epochs [x0, x1], as index bounds.
fn visible(history: &[(f64, f64)], x0: f64, x1: f64) -> Option<(usize, usize)> {
    let last = history.len().checked_sub(1)?;
    let first = x0.floor().max(0.0) as usize;
    if first > last {
        return None;
    }
    Some((first, (x1.ceil().max(0.0) as usize).min(last).max(first)))
}

fn first_of(p: &(f64, f64)) -> f64 {
    p.0
}

fn second_of(p: &(f64, f64)) -> f64 {
    p.1
}

type Pick = fn(&(f64, f64)) -> f64;

impl Chart<'_> {
    fn picks(&self) -> Vec<(Pick, bool)> {
        let mut v: Vec<(Pick, bool)> = vec![(first_of as Pick, false)];
        if self.both {
            v.push((second_of as Pick, true));
        }
        v
    }

    fn log(&self) -> bool {
        self.view.log && !self.percent
    }

    fn show(&self, v: f64) -> String {
        if self.percent && v.is_finite() {
            format!("{:.1}%", v * 100.0)
        } else {
            fmt(v)
        }
    }

    pub fn geom(&self, w: f64, h: f64) -> Geom {
        let r = Rect { x: 60.0, y: 10.0, w: w - 74.0, h: h - 34.0 };
        let log = self.log();
        let longest = self.curves.iter().map(|c| c.history.len().saturating_sub(1)).max().unwrap_or(0);
        let (x0, x1) = self.view.xr.unwrap_or((0.0, (longest as f64).max(20.0)));
        let (mut lo, mut hi) = (f64::INFINITY, 0.0f64);
        for c in &self.curves {
            let Some((first, last)) = visible(c.history, x0, x1) else { continue };
            for p in &c.history[first..=last] {
                for (pick, _) in self.picks() {
                    let v = pick(p);
                    if v.is_finite() && v > 0.0 {
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                }
            }
        }
        if !lo.is_finite() {
            lo = 1e-3;
            hi = 1.0;
        }
        let fitted = if log { (lo * 0.7, (hi * 1.4).max(lo * 2.0)) } else { self.fixed.unwrap_or((0.0, hi * 1.08)) };
        // A cropped range wins when it makes sense on the current scale (a log scale has no zero).
        let (y0, y1) = self.view.yr.filter(|(a, b)| b > a && a.is_finite() && b.is_finite() && (!log || *a > 0.0)).unwrap_or(fitted);
        Geom { r, x0, x1, y0, y1, log }
    }

    /// `selection` is the box being dragged out, as two corners in pixels.
    pub fn draw(&self, th: &Theme, hover_x: Option<f64>, selection: Option<[f64; 4]>) {
        let Some(c) = canvas(self.canvas) else { return };
        let ctx = &c.ctx;
        let g = self.geom(c.w, c.h);
        let r = g.r;

        // Grid and axis labels.
        ctx.set_font(MONO);
        ctx.set_line_width(1.0);
        ctx.set_text_align("right");
        ctx.set_text_baseline("middle");
        let y_ticks: Vec<f64> = if g.log {
            let (a, b) = (g.y0.log10().floor() as i32, g.y1.log10().ceil() as i32);
            (a..=b).map(|e| 10f64.powi(e)).filter(|v| *v >= g.y0 && *v <= g.y1).collect()
        } else {
            ticks(g.y0, g.y1, 4.0)
        };
        for v in &y_ticks {
            let y = g.px_y(*v).round() + 0.5;
            ctx.set_stroke_style_str(&th.line);
            line(ctx, r.x, y, r.x + r.w, y);
            ctx.set_fill_style_str(&th.fg2);
            let label = if g.log {
                format!("{v:.0e}")
            } else if self.percent {
                format!("{}%", tick_label(v * 100.0))
            } else {
                tick_label(*v)
            };
            let _ = ctx.fill_text(&label, r.x - 6.0, y);
        }
        ctx.set_text_align("center");
        ctx.set_text_baseline("top");
        for e in ticks(g.x0, g.x1, 8.0) {
            if e.fract() == 0.0 {
                let x = g.px_x(e);
                ctx.set_stroke_style_str(&th.line);
                line(ctx, x, r.y + r.h, x, r.y + r.h + 4.0);
                if x < r.x + r.w - 24.0 {
                    // the last label gives way to the axis name
                    ctx.set_fill_style_str(&th.fg2);
                    let _ = ctx.fill_text(&format!("{e:.0}"), x, r.y + r.h + 6.0);
                }
            }
        }
        ctx.set_font(TEXT);
        ctx.set_fill_style_str(&th.muted);
        ctx.set_text_align("right");
        ctx.set_text_baseline("top");
        let _ = ctx.fill_text("epoch", r.x + r.w + 10.0, r.y + r.h + 6.0);
        crate::draw::upright_label(ctx, self.y_label, 11.0, r.y + r.h / 2.0, &th.muted);
        ctx.set_stroke_style_str(&th.muted);
        line(ctx, r.x, r.y + r.h + 0.5, r.x + r.w, r.y + r.h + 0.5);

        // The curves, clipped to the plot: solid for the first value, dashed for the second.
        ctx.save();
        ctx.begin_path();
        ctx.rect(r.x, r.y, r.w + 1.0, r.h);
        ctx.clip();
        let picks = self.picks();
        let dashes = js_sys::Array::of2(&5.0.into(), &4.0.into());
        let solid = js_sys::Array::new();
        for (ci, curve) in self.curves.iter().enumerate() {
            let Some((first, last)) = visible(curve.history, g.x0, g.x1) else { continue };
            let stride = (((last - first) as f64 / r.w).ceil() as usize).max(1);
            let current = ci + 1 == self.curves.len();
            for (pick, dashed) in &picks {
                ctx.set_stroke_style_str(curve.colour);
                ctx.set_line_width(if current { 2.2 } else { 1.8 });
                let _ = ctx.set_line_dash(if *dashed { dashes.as_ref() } else { solid.as_ref() });
                ctx.begin_path();
                let mut pen_down = false;
                let mut e = first;
                loop {
                    let v = pick(&curve.history[e]);
                    if v.is_finite() && (!g.log || v > 0.0) {
                        let (x, y) = (g.px_x(e as f64), g.px_y(v));
                        if pen_down {
                            ctx.line_to(x, y);
                        } else {
                            ctx.move_to(x, y);
                            pen_down = true;
                        }
                    } else {
                        pen_down = false;
                    }
                    if e >= last {
                        break;
                    }
                    e = (e + stride).min(last);
                }
                ctx.stroke();
            }
        }
        let _ = ctx.set_line_dash(solid.as_ref());

        // The box being dragged out: what is inside becomes the view when the pointer is released.
        if let Some([ax, ay, bx, by]) = selection {
            let (x, y) = (ax.min(bx).max(r.x), ay.min(by).max(r.y));
            let (w, h) = (ax.max(bx).min(r.x + r.w) - x, ay.max(by).min(r.y + r.h) - y);
            if w > 0.0 && h > 0.0 {
                ctx.set_global_alpha(0.12);
                ctx.set_fill_style_str(&th.fg);
                ctx.fill_rect(x, y, w, h);
                ctx.set_global_alpha(1.0);
                ctx.set_stroke_style_str(&th.fg2);
                ctx.set_line_width(1.0);
                ctx.stroke_rect(x.round() + 0.5, y.round() + 0.5, w.round(), h.round());
            }
        }

        // Crosshair on the epoch under the pointer, with a dot on every curve that reaches it.
        if let Some(hx) = hover_x.filter(|_| selection.is_none()) {
            if hx >= r.x && hx <= r.x + r.w {
                let e = g.epoch_at(hx).round().max(0.0) as usize;
                let x = g.px_x(e as f64);
                ctx.set_stroke_style_str(&th.muted);
                ctx.set_line_width(1.0);
                line(ctx, x.round() + 0.5, r.y, x.round() + 0.5, r.y + r.h);
                for curve in &self.curves {
                    let Some(point) = curve.history.get(e) else { continue };
                    for (pick, _) in &picks {
                        let v = pick(point);
                        if v.is_finite() && (!g.log || v > 0.0) {
                            dot(ctx, x, g.px_y(v), 4.0);
                            ctx.set_fill_style_str(curve.colour);
                            ctx.fill();
                            ctx.set_stroke_style_str(&th.surface);
                            ctx.set_line_width(2.0);
                            ctx.stroke();
                        }
                    }
                }
            }
        }
        ctx.restore();
    }

    /// Tooltip text for the epoch under the pointer: the run in progress first, then every kept
    /// run that reaches that epoch.
    pub fn tip(&self, w: f64, h: f64, px: f64) -> Option<String> {
        let g = self.geom(w, h);
        if px < g.r.x || px > g.r.x + g.r.w {
            return None;
        }
        let e = g.epoch_at(px).round().max(0.0) as usize;
        let mut s = format!("<b>epoch {e}</b>");
        let mut any = false;
        for curve in self.curves.iter().rev() {
            let Some((a, b)) = curve.history.get(e) else { continue };
            any = true;
            s += &format!(r#"<br><i class="sw" style="background:{}"></i>{} · {} <b>{}</b>"#, curve.colour, dom::esc(curve.name), self.first, self.show(*a));
            if self.both {
                s += &format!(" · {} <b>{}</b>", self.second, self.show(*b));
            }
        }
        any.then_some(s)
    }
}

/// Make the dragged box (two corners, in pixels) the view. A box that is thin in one direction
/// crops only along the other, so a sideways drag selects epochs and an up-down drag values.
pub fn crop(view: &mut View, g: &Geom, a: (f64, f64), b: (f64, f64)) {
    let (left, right) = (a.0.min(b.0).max(g.r.x), a.0.max(b.0).min(g.r.x + g.r.w));
    let (top, bottom) = (a.1.min(b.1).max(g.r.y), a.1.max(b.1).min(g.r.y + g.r.h));
    const MIN_BOX: f64 = 6.0;
    if right - left >= MIN_BOX {
        let (e0, e1) = (g.epoch_at(left).max(0.0), g.epoch_at(right));
        if e1 - e0 >= 1.0 {
            view.xr = Some((e0, e1));
        }
    }
    if bottom - top >= MIN_BOX {
        let (low, high) = (g.value_at(bottom), g.value_at(top));
        let low = if g.log { low.max(1e-12) } else { low.max(0.0) };
        if high.is_finite() && low.is_finite() && high > low {
            view.yr = Some((low, high));
        }
    }
}

/// Zoom along the epochs about the epoch under the pointer; `factor` above 1 zooms out.
pub fn zoom_x(view: &mut View, g: &Geom, x: f64, factor: f64) {
    let e = g.epoch_at(x).max(0.0);
    let (x0, x1) = ((e + (g.x0 - e) * factor).max(0.0), e + (g.x1 - e) * factor);
    if x1 - x0 >= 1.0 {
        view.xr = Some((x0, x1));
    }
}
