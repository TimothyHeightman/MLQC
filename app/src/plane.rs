//! The plane page: a network on two-dimensional data (lectures 1 to 3).

use crate::chart;
use crate::draw::{self, Hit, NodeKind};
use crate::state::{self, SavedRun, Ui, MAX_LAYERS, MAX_NEURONS, MAX_SAVED};
use crate::{dom, download, set_cursor, set_dragging, signed, ui, Drag, Page};
use mlqc_engine::{Activation, Config, Dataset, Init, Optimiser, Penalty, Trainer};
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use web_sys::HtmlElement;

pub struct App {
    ui: Ui,
    trainer: Trainer,
    dirty: bool,
    drag: Option<Drag>,
    hover_net: Option<Hit>,
    hover_loss: Option<f64>,
    /// Loss curves kept for comparison; they survive every change of setting until removed.
    saved: Vec<SavedRun>,
    /// The address needs rewriting, and how many frames ago it last was. Browsers ration
    /// `history.replaceState` (Safari allows 100 calls in 30 seconds), so a dragged slider must
    /// not rewrite the address on every tick.
    hash_dirty: bool,
    /// Early stopping's running view of the validation loss.
    monitor: mlqc_engine::stop::Monitor,
    frames_since_hash: u32,
    last_hash: String,
}

impl App {
    pub fn new(cfg: Config, ui: Ui) -> App {
        App { ui, trainer: Trainer::new(cfg), dirty: true, drag: None, hover_net: None, hover_loss: None, saved: Vec::new(), hash_dirty: true, monitor: Default::default(), frames_since_hash: 1000, last_hash: String::new() }
    }

    // ---------------------------------------------------------------- state changes

    /// Replace the run: new data and a fresh network from the (sanitised) configuration.
    fn rebuild(&mut self, mut cfg: Config) {
        state::sanitise(&mut cfg, &mut self.ui);
        if cfg.dataset != self.trainer.cfg.dataset {
            self.ui.vp = state::full_view();
        }
        self.trainer = Trainer::new(cfg);
        self.ui.stopped = None;
        self.monitor = Default::default();
        self.reset_loss_view();
        self.dirty = true;
    }

    fn reset_loss_view(&mut self) {
        self.ui.chart.reset();
    }

    /// Where the loss chart puts epochs and losses on a canvas of the given size.
    fn loss_geom(&self, w: f64, h: f64) -> chart::Geom {
        let th = draw::Theme::read();
        draw::loss_chart(&self.trainer, &self.ui, &self.saved, &th).geom(w, h)
    }

    fn render_loss_key(&self) {
        dom::set_html("loss-key", &ui::loss_key(&self.trainer, &self.ui, self.saved.len()));
    }

    /// Make the dragged box the view of the loss chart. A box that is thin in one direction
    /// crops only along the other, so a sideways drag selects epochs and an up-down drag losses.
    fn crop_loss(&mut self, a: (f64, f64), b: (f64, f64)) {
        let Some((w, h)) = draw::size("loss") else { return };
        let g = self.loss_geom(w, h);
        chart::crop(&mut self.ui.chart, &g, a, b);
        self.render_loss_key();
        self.dirty = true;
    }

    /// Change a setting that does not restart training (learning rate, batch size, penalty).
    fn retune(&mut self, change: impl FnOnce(&mut Config)) {
        let mut cfg = self.trainer.cfg.clone();
        change(&mut cfg);
        state::sanitise(&mut cfg, &mut self.ui);
        self.trainer.cfg = cfg;
        self.dirty = true;
    }

    fn click(&mut self, act: &str, arg: &str) {
        let mut cfg = self.trainer.cfg.clone();
        match act {
            "lecture" => {
                self.ui.lecture = arg.parse().unwrap_or(1);
                self.ui.running = false;
                self.rebuild(cfg);
            }
            "run" => {
                // Carrying on a run that early stopping paused: the rule watches afresh from here.
                if self.ui.stopped.is_some() {
                    self.monitor.rearm();
                }
                self.ui.running = !self.ui.running;
                self.ui.stopped = None;
            }
            // After an early stop: switch it off and carry on. Switched on again unchanged, it
            // stops again within an epoch.
            "continue" => {
                self.ui.stop.on = false;
                self.ui.stopped = None;
                self.ui.running = true;
            }
            "stop" => {
                self.ui.stop.act(act, arg);
                self.ui.stopped = None;
            }
            "step" => {
                self.ui.running = false;
                self.ui.stopped = None;
                self.trainer.step_epoch();
            }
            "reset" => {
                self.ui.running = false;
                self.ui.stopped = None;
                self.monitor = Default::default();
                self.trainer.reset_net();
                self.reset_loss_view();
            }
            "reinit" => {
                cfg.init_seed += 1;
                self.rebuild(cfg);
            }
            "champion" => {
                if !state::champion(&mut cfg, self.ui.lecture) {
                    return;
                }
                self.rebuild(cfg);
            }
            "resetview" => self.reset_loss_view(),
            "speed" => self.ui.speed = arg.parse().unwrap_or(1),
            "data" => {
                if let Some(d) = Dataset::from_key(arg) {
                    cfg.dataset = d;
                    self.rebuild(cfg);
                }
            }
            "resample" => {
                cfg.seed += 1;
                self.rebuild(cfg);
            }
            "layers" => {
                if arg == "+" && cfg.hidden.len() < MAX_LAYERS {
                    cfg.hidden.push(cfg.hidden.last().copied().unwrap_or(2));
                } else if arg == "-" {
                    cfg.hidden.pop();
                }
                self.rebuild(cfg);
            }
            "neurons" => {
                let (layer, sign) = arg.split_at(arg.len().saturating_sub(1));
                if let Some(n) = layer.parse::<usize>().ok().and_then(|l| cfg.hidden.get_mut(l)) {
                    *n = if sign == "+" { (*n + 1).min(MAX_NEURONS) } else { n.saturating_sub(1).max(1) };
                }
                self.rebuild(cfg);
            }
            "penalty" => {
                let p = Penalty::from_key(arg).unwrap_or(Penalty::None);
                self.retune(|c| {
                    c.penalty = p;
                    if p != Penalty::None && c.rate == 0.0 {
                        c.rate = 0.01;
                    }
                });
            }
            "optimiser" => {
                let o = Optimiser::from_key(arg).unwrap_or(Optimiser::Sgd);
                if o != self.trainer.cfg.optimiser {
                    self.retune(|c| c.optimiser = o);
                    // Adam's running means belong to the optimiser that built them.
                    self.trainer.reset_optimiser();
                }
            }
            "skip" => {
                state::toggle_skip(&mut cfg.skips, arg);
                self.rebuild(cfg);
            }
            "keep" => self.keep_run(),
            "forget" => {
                let slot: usize = arg.parse().unwrap_or(usize::MAX);
                self.saved.retain(|r| r.slot != slot);
            }
            "forgetall" => self.saved.clear(),
            "restore" => {
                let Some(link) = self.saved.iter().find(|r| r.slot.to_string() == arg).map(|r| r.link.clone()) else { return };
                let (kept, kept_ui) = state::from_hash(&link);
                // Never go back a lecture: nothing the student has unlocked is hidden again.
                self.ui.lecture = self.ui.lecture.max(kept_ui.lecture);
                // Where the kept run ended may be where early stopping ended it.
                self.ui.stop = kept_ui.stop;
                self.ui.running = false;
                self.rebuild(kept);
            }
            "csv" => {
                download("mlqc-loss-curves.csv", "text/csv", &self.csv());
                return;
            }
            "pdf" => {
                // The print dialog offers "Save as PDF"; `beforeprint` (see `wire`) prepares the page.
                let _ = dom::window().print();
                return;
            }
            "view" => self.ui.surface = arg == "surface",
            "showval" => self.ui.show_val = !self.ui.show_val,
            "disc" => self.ui.discretise = !self.ui.discretise,
            "logloss" => self.ui.chart.log = !self.ui.chart.log,
            "deselect" => self.ui.selected = None,
            "box" => {} // another box of controls was opened: `lib.rs` has noted which
            _ => return,
        }
        self.dirty = true;
        self.render_chrome();
        self.write_hash();
    }

    /// A slider or a menu moved. Sliders report continuously, so nothing here rewrites the controls.
    fn input(&mut self, act: &str, value: &str) {
        dom::forget("controls"); // the control itself has just changed what the page shows
        if self.ui.stop.act(act, value) {
            self.ui.stopped = None;
            self.render_chrome();
            self.write_hash();
            return;
        }
        let number: f64 = value.parse().unwrap_or(f64::NAN);
        let mut cfg = self.trainer.cfg.clone();
        match act {
            "noise" => {
                cfg.noise = number / 100.0;
                dom::set_text("noise-out", &ui::percent(cfg.noise));
                self.rebuild(cfg);
            }
            "frac" => {
                cfg.train_frac = number / 100.0;
                dom::set_text("frac-out", &ui::percent(cfg.train_frac));
                self.rebuild(cfg);
            }
            "act" => {
                if let Some(a) = Activation::from_key(value) {
                    cfg.activation = a;
                    self.rebuild(cfg);
                }
            }
            "init" => {
                if let Some(i) = Init::from_key(value) {
                    cfg.init = i;
                    self.rebuild(cfg);
                }
            }
            "batch" => {
                dom::set_text("batch-out", &format!("{number:.0}"));
                self.retune(|c| c.batch = number.max(1.0) as usize);
            }
            "lr" => self.retune(|c| c.lr = number),
            "rate" => self.retune(|c| c.rate = number),
            _ => return,
        }
        dom::set_html("foot", &(ui::footer(&self.trainer) + &ui::champion_link(&state::champion_title(&self.trainer.cfg, self.ui.lecture))));
        self.write_hash();
    }

    /// Hold the current loss curves for comparison, in the first free colour slot.
    fn keep_run(&mut self) {
        if self.ui.running || self.trainer.epoch == 0 || self.saved.len() >= MAX_SAVED {
            return;
        }
        let Some(slot) = (0..MAX_SAVED).find(|s| self.saved.iter().all(|r| r.slot != *s)) else { return };
        self.saved.push(SavedRun { slot, label: state::run_label(&self.trainer.cfg, self.ui.lecture), history: self.trainer.history.clone(), accuracy: Vec::new(), link: state::to_hash(&self.trainer.cfg, &self.ui), extra: Vec::new() });
        self.saved.sort_by_key(|r| r.slot);
    }

    /// The loss of this run and of every kept run, one row per epoch.
    fn csv(&self) -> String {
        let mut runs: Vec<(String, &[(f64, f64)])> =
            vec![(format!("current: {}", state::run_label(&self.trainer.cfg, self.ui.lecture)), self.trainer.history.as_slice())];
        runs.extend(self.saved.iter().map(|r| (format!("kept {}: {}", r.slot + 1, r.label), r.history.as_slice())));
        let quote = |s: &str| format!("\"{}\"", s.replace('"', "\"\""));
        let mut out = String::from("epoch");
        for (name, _) in &runs {
            out += &format!(",{},{}", quote(&format!("{name} | training loss")), quote(&format!("{name} | validation loss")));
        }
        out.push('\n');
        let rows = runs.iter().map(|(_, h)| h.len()).max().unwrap_or(0);
        for e in 0..rows {
            out += &e.to_string();
            for (_, h) in &runs {
                match h.get(e) {
                    Some((train, val)) => out += &format!(",{train},{val}"),
                    None => out += ",,",
                }
            }
            out.push('\n');
        }
        out
    }

    /// Ask for the address to be brought up to date; `frame` does it, at most three times a second.
    fn write_hash(&mut self) {
        self.hash_dirty = true;
    }

    fn flush_hash(&mut self) {
        self.frames_since_hash = self.frames_since_hash.saturating_add(1);
        if !self.hash_dirty || self.frames_since_hash < 20 {
            return;
        }
        self.hash_dirty = false;
        let hash = state::to_hash(&self.trainer.cfg, &self.ui);
        if hash != self.last_hash {
            if let Ok(history) = dom::window().history() {
                let _ = history.replace_state_with_url(&JsValue::NULL, "", Some(&hash));
            }
            self.last_hash = hash;
            self.frames_since_hash = 0;
        }
    }

    fn load_hash(&mut self, hash: &str) {
        if hash == state::to_hash(&self.trainer.cfg, &self.ui) || hash == self.last_hash {
            return;
        }
        let (cfg, ui) = state::from_hash(hash);
        self.ui = ui;
        self.rebuild(cfg);
        self.render_chrome();
    }

    // ---------------------------------------------------------------- pointer

    fn pointer(&mut self, canvas: &'static str, kind: &str, x: f64, y: f64) {
        match kind {
            "pointerdown" => {
                self.drag = Some(Drag { canvas, start: (x, y), last: (x, y), travelled: 0.0 });
                set_dragging(canvas, true);
            }
            "pointermove" => {
                let dragging = matches!(&self.drag, Some(d) if d.canvas == canvas);
                if dragging {
                    let (dx, dy) = {
                        let d = self.drag.as_mut().unwrap();
                        let delta = (x - d.last.0, y - d.last.1);
                        d.last = (x, y);
                        d.travelled += delta.0.abs() + delta.1.abs();
                        delta
                    };
                    self.dragged(canvas, dx, dy);
                } else {
                    self.hovered(canvas, Some((x, y)));
                }
            }
            "pointerup" | "pointercancel" => {
                let was_click = matches!(&self.drag, Some(d) if d.canvas == canvas && d.travelled < 4.0);
                let boxed = self.drag.as_ref().filter(|d| d.canvas == "loss" && canvas == "loss" && kind == "pointerup").map(|d| d.start);
                self.drag = None;
                set_dragging(canvas, false);
                if let Some(start) = boxed {
                    self.crop_loss(start, (x, y));
                }
                self.dirty = true;
                if was_click && kind == "pointerup" {
                    self.clicked(canvas, x, y);
                }
            }
            "pointerleave" => {
                if self.drag.is_none() {
                    self.hovered(canvas, None);
                }
            }
            "dblclick" => {
                match canvas {
                    "out" => {
                        let d = Ui::default();
                        self.ui.vp = d.vp;
                        self.ui.azimuth = d.azimuth;
                        self.ui.elevation = d.elevation;
                        self.ui.zoom3 = d.zoom3;
                    }
                    "loss" => {
                        self.reset_loss_view();
                        self.render_loss_key();
                    }
                    _ => {}
                }
                self.dirty = true;
            }
            _ => {}
        }
    }

    fn dragged(&mut self, canvas: &str, dx: f64, dy: f64) {
        let Some((w, h)) = draw::size(canvas) else { return };
        match canvas {
            "out" if self.ui.surface => {
                self.ui.azimuth += dx * 0.01;
                self.ui.elevation = (self.ui.elevation + dy * 0.01).clamp(0.05, 1.5);
            }
            "out" => {
                let r = draw::map_rect(w, h);
                let vp = &mut self.ui.vp;
                let (sx, sy) = ((vp[1] - vp[0]) / r.w, (vp[3] - vp[2]) / r.h);
                vp[0] -= dx * sx;
                vp[1] -= dx * sx;
                vp[2] += dy * sy;
                vp[3] += dy * sy;
            }
            "loss" => {} // the box is drawn from the drag itself; releasing crops to it
            _ => return,
        }
        dom::tip(&format!("{canvas}-tip"), None, w);
        self.dirty = true;
    }

    fn wheel(&mut self, canvas: &str, x: f64, y: f64, delta: f64) {
        let Some((w, h)) = draw::size(canvas) else { return };
        let factor = (delta * 0.0015).exp().clamp(0.5, 2.0);
        match canvas {
            "out" if self.ui.surface => self.ui.zoom3 = (self.ui.zoom3 / factor).clamp(0.4, 4.0),
            "out" => {
                let r = draw::map_rect(w, h);
                let vp = self.ui.vp;
                let span = (vp[1] - vp[0]) * factor;
                if !(0.2..=80.0).contains(&span) {
                    return;
                }
                // Keep the position under the pointer fixed.
                let (cx, cy) = draw::from_px(r, vp, x, y);
                self.ui.vp = [cx + (vp[0] - cx) * factor, cx + (vp[1] - cx) * factor, cy + (vp[2] - cy) * factor, cy + (vp[3] - cy) * factor];
            }
            "loss" => {
                let g = self.loss_geom(w, h);
                chart::zoom_x(&mut self.ui.chart, &g, x, factor);
                self.render_loss_key();
            }
            _ => return,
        }
        self.dirty = true;
    }

    fn hovered(&mut self, canvas: &str, at: Option<(f64, f64)>) {
        let Some((w, h)) = draw::size(canvas) else { return };
        let tip_id = format!("{canvas}-tip");
        let Some((x, y)) = at else {
            dom::tip(&tip_id, None, w);
            if canvas == "net" && self.hover_net.take().is_some() || canvas == "loss" && self.hover_loss.take().is_some() {
                self.dirty = true;
            }
            return;
        };
        let t = &self.trainer;
        let html = match canvas {
            "out" if self.ui.surface => None,
            "out" => {
                let r = draw::map_rect(w, h);
                if !r.contains(x, y) {
                    None
                } else if let Some((p, held_out)) = draw::point_near(t, &self.ui, w, h, x, y) {
                    Some(format!(
                        "<b>x₁ {:.2} · x₂ {:.2}</b><br>target <b>{}</b> · network <b>{}</b><br>{}",
                        p.x,
                        p.y,
                        signed(p.label),
                        signed(draw::shown_value_at(t, &self.ui, p.x, p.y)),
                        if held_out { "held out for validation" } else { "training point" }
                    ))
                } else {
                    let (px, py) = draw::from_px(r, self.ui.vp, x, y);
                    Some(format!("<b>x₁ {px:.2} · x₂ {py:.2}</b><br>network <b>{}</b>", signed(draw::shown_value_at(t, &self.ui, px, py))))
                }
            }
            "loss" => {
                self.hover_loss = Some(x);
                self.dirty = true;
                draw::loss_chart(t, &self.ui, &self.saved, &draw::Theme::read()).tip(w, h, x)
            }
            "net" => {
                let lay = draw::net_layout(&t.cfg, &t.net, self.ui.lecture, w, h);
                let hit = draw::net_hit(&lay, x, y);
                if hit != self.hover_net {
                    self.hover_net = hit;
                    self.dirty = true;
                }
                let clickable = self.ui.lecture >= 2 && matches!(hit, Some(Hit::Node(_)));
                set_cursor("net", if clickable { "pointer" } else { "default" });
                hit.map(|h| self.describe(h))
            }
            _ => None,
        };
        match html {
            Some(s) => dom::tip(&tip_id, Some((&s, x, y)), w),
            None => dom::tip(&tip_id, None, w),
        }
    }

    fn describe(&self, hit: Hit) -> String {
        let t = &self.trainer;
        let can_edit = self.ui.lecture >= 2;
        let source = |layer: usize, k: usize| {
            if layer == 0 {
                format!("input {}", t.cfg.features[k].label())
            } else {
                format!("neuron {} of layer {}", k + 1, layer)
            }
        };
        let target = |layer: usize, j: usize| {
            if layer + 1 == t.net.layers.len() {
                "the output".to_string()
            } else {
                format!("neuron {} of layer {}", j + 1, layer + 1)
            }
        };
        match hit {
            Hit::Link { layer, j, k } => {
                format!("<b>weight {}</b><br>from {} to {}", ui::fmt(t.net.layers[layer].weight(j, k)), source(layer, k), target(layer, j))
            }
            Hit::Node(NodeKind::Input(f, on)) => {
                let what = if on { "input, switched on" } else { "input, switched off" };
                format!("<b>{}</b><br>{what}{}", f.label(), if can_edit { "<br>click to switch" } else { "" })
            }
            Hit::Node(NodeKind::Hidden(layer, j)) => {
                let l = &t.net.layers[layer];
                format!(
                    "<b>neuron {} of layer {}</b><br>{} · bias <b>{}</b>{}",
                    j + 1,
                    layer + 1,
                    l.act.name(),
                    ui::fmt(l.b[j]),
                    if can_edit { "<br>click to inspect" } else { "" }
                )
            }
            Hit::Node(NodeKind::Output) => {
                let l = &t.net.layers[t.net.layers.len() - 1];
                format!("<b>output</b><br>{} · bias <b>{}</b>", l.act.name(), ui::fmt(l.b[0]))
            }
        }
    }

    fn clicked(&mut self, canvas: &str, x: f64, y: f64) {
        if canvas != "net" || self.ui.lecture < 2 {
            return;
        }
        let Some((w, h)) = draw::size(canvas) else { return };
        let lay = draw::net_layout(&self.trainer.cfg, &self.trainer.net, self.ui.lecture, w, h);
        match draw::net_hit(&lay, x, y) {
            Some(Hit::Node(NodeKind::Input(f, on))) => {
                let mut cfg = self.trainer.cfg.clone();
                if on {
                    if cfg.features.len() > 1 {
                        cfg.features.retain(|g| *g != f);
                    }
                } else {
                    cfg.features.push(f);
                }
                self.ui.selected = None;
                self.rebuild(cfg);
            }
            Some(Hit::Node(NodeKind::Hidden(layer, j))) => {
                self.ui.selected = if self.ui.selected == Some((layer, j)) { None } else { Some((layer, j)) };
            }
            Some(Hit::Node(NodeKind::Output)) => self.ui.selected = None,
            _ => return,
        }
        self.dirty = true;
        self.render_chrome();
        self.write_hash();
    }

    // ---------------------------------------------------------------- output

    /// Everything outside the canvases that changes only when a setting changes.
    fn render_chrome(&self) {
        let (cfg, ui) = (&self.trainer.cfg, &self.ui);
        dom::set_text("lede", ui::lede(ui.lecture));
        dom::set_html("lectures", &ui::nav(ui));
        ui::show_controls(&ui::controls(cfg, ui));
        dom::set_html("out-controls", &ui::out_controls(cfg, ui));
        dom::set_text("out-title", &ui::out_title(ui));
        dom::set_html("out-legend", &ui::out_legend(cfg, ui));
        dom::set_html("loss-key", &ui::loss_key(&self.trainer, ui, self.saved.len()));
        dom::set_html("runs", &ui::saved_runs(&self.saved, ui.lecture >= 3, "validation", &state::to_hash(cfg, ui)));
        // The switch between the pages keeps the lecture.
        let pages = [
            ("page-plane", "index.html", 1),
            ("page-digits", "digits.html", 2),
            ("page-conv", "conv.html", 3),
            ("page-ising", "ising.html", 3),
        ];
        for (id, file, first) in pages {
            if let Some(link) = dom::by_id(id) {
                let _ = link.set_attribute("href", &format!("{file}#lecture={}", ui.lecture.max(first)));
            }
        }
        dom::set_html("tools", ui::tools());
        let url = dom::window().location().href().unwrap_or_default();
        dom::set_html("report", &ui::report(&self.trainer, ui, &self.saved, &url));
        if let Some(panel) = dom::by_id("objective").and_then(|e| e.dyn_into::<HtmlElement>().ok()) {
            panel.set_hidden(ui.lecture < 3);
        }
        dom::set_html("objective-eq", &if ui.lecture >= 3 { ui::objective_equation(cfg) } else { String::new() });
        dom::set_text("loss-hint", "Hover for the numbers at an epoch. Drag a box to crop the view to it; scroll to zoom along the epochs; Reset view or a double-click shows everything again.");
        dom::set_text("net-hint", ui::net_hint(ui));
        dom::set_html("foot", &(ui::footer(&self.trainer) + &ui::champion_link(&state::champion_title(&self.trainer.cfg, self.ui.lecture))));
    }

    fn draw(&self) {
        let th = draw::Theme::read();
        draw::network(&self.trainer, &self.ui, &th, self.hover_net);
        if self.ui.surface {
            draw::output_surface(&self.trainer, &self.ui, &th);
        } else {
            draw::output_map(&self.trainer, &self.ui, &th);
        }
        let selection = self.drag.as_ref().filter(|d| d.canvas == "loss").map(|d| [d.start.0, d.start.1, d.last.0, d.last.1]);
        draw::loss_chart(&self.trainer, &self.ui, &self.saved, &th).draw(&th, self.hover_loss, selection);
        if self.ui.lecture >= 3 {
            dom::set_html("objective-values", &ui::objective_values(&self.trainer));
        }
        dom::set_html("tiles", &ui::tiles(&self.trainer, &self.ui));
        dom::set_html("inspector", &ui::inspector(&self.trainer, &self.ui));
    }

    /// One animation frame: train if running, redraw if anything changed.
    fn frame(&mut self) {
        if self.ui.running {
            let rule = self.ui.early_stop();
            for _ in 0..self.ui.speed {
                self.trainer.step_epoch();
                // Early stopping reads the validation loss after every epoch.
                let history = &self.trainer.history;
                let flat = rule.and_then(|r| self.monitor.gain(r.window, history.len(), |e| history[e].1).filter(|g| r.is_flat(*g)));
                if let Some(gain) = flat {
                    self.ui.running = false;
                    self.ui.stopped = Some((self.trainer.epoch, gain));
                    self.render_chrome();
                    break;
                }
            }
            self.dirty = true;
            if !self.trainer.losses().0.is_finite() {
                // The loss has overflowed (the learning rate is too large). Stop rather than draw nonsense.
                self.ui.running = false;
                self.render_chrome();
            }
        }
        if self.dirty {
            self.dirty = false;
            self.draw();
        }
        self.flush_hash();
    }
}

impl Page for App {
    fn start(&mut self) {
        self.render_chrome();
        self.write_hash();
    }

    fn click(&mut self, act: &str, arg: &str) {
        App::click(self, act, arg)
    }

    fn input(&mut self, act: &str, value: &str) {
        App::input(self, act, value)
    }

    fn pointer(&mut self, canvas: &'static str, kind: &str, x: f64, y: f64) {
        App::pointer(self, canvas, kind, x, y)
    }

    fn wheel(&mut self, canvas: &str, x: f64, y: f64, delta: f64) {
        App::wheel(self, canvas, x, y, delta)
    }

    fn frame(&mut self) {
        App::frame(self)
    }

    fn load_hash(&mut self, hash: &str) {
        App::load_hash(self, hash)
    }

    fn mark_dirty(&mut self) {
        self.dirty = true;
    }

    fn before_print(&mut self) {
        self.ui.running = false;
        // Bring the address up to date first: the report prints it.
        self.hash_dirty = true;
        self.frames_since_hash = u32::MAX;
        self.flush_hash();
        self.render_chrome();
        self.draw(); // now, not on the next frame: the page is captured as soon as this returns
    }

    fn canvases(&self) -> &'static [(&'static str, bool)] {
        &[("net", false), ("out", true), ("loss", true)]
    }
}
