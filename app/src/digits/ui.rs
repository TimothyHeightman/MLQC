//! Controls and read-outs of the digits page, as HTML. Same four boxes as the plane page, same
//! `data-act` convention; `mod.rs` handles the actions.

use super::draw::thousands;
use super::{Filter, Ui};
use crate::dom::esc;
use crate::state::{SavedRun, LEARNING_RATES, MAX_SAVED, PENALTY_RATES};
use crate::ui::{field, fmt, group, mini, panel, seg_button, select, stepper, tile};
use mlqc_engine::digits::{Schedule, CLASSES, PIXELS};
use mlqc_engine::{Activation, DigitsConfig, DigitsTrainer, Init, Optimiser, Output, Penalty};

pub const SIZES: [usize; 4] = [1_000, 10_000, 50_000, 70_000];
pub const WIDTHS: [usize; 7] = [4, 8, 16, 21, 32, 64, 128];
pub const BATCHES: [usize; 7] = [1, 8, 16, 32, 64, 128, 256];
pub const MAX_HIDDEN: usize = 3;

pub fn lede(lecture: u8) -> &'static str {
    if lecture >= 3 {
        "Handwritten digits again, now with the tools of lecture 3: other optimisers, a penalty on large weights, skip connections, and a choice of where the weights start."
    } else {
        "The same network is asked to read handwritten digits in two ways: with one output that names the digit as a number, or with ten outputs that give each digit a probability. Train both and compare."
    }
}

pub fn nav(lecture: u8) -> String {
    [(2, "Anatomy and training"), (3, "Generalisation")]
        .iter()
        .map(|(n, title)| format!(r#"<button data-act="lecture" data-arg="{n}" aria-current="{}"><b>L{n}</b>{title}</button>"#, *n == lecture))
        .collect()
}

fn size_name(n: usize) -> String {
    format!("{}k", n / 1000)
}

pub fn controls(cfg: &DigitsConfig, ui: &Ui, train_loaded: usize, ready: bool) -> String {
    let off = if ready { "" } else { " disabled" };
    // --- Training
    let mut training = group(
        "Run",
        &format!(
            r#"<div class="seg"><button class="go" data-act="run" aria-pressed="{}"{off}>{}</button><button data-act="step" title="Train for one pass through the training images, then pause"{off}>Epoch</button><button data-act="reset"{off}>Reset</button></div>"#,
            ui.running,
            if ui.running { "Pause" } else { "Run" }
        ),
    );
    training += &group(
        "Speed",
        &format!(r#"<div class="seg">{}{}</div>"#, seg_button("speed", "1", "×1", ui.speed == 1), seg_button("speed", "10", "×10", ui.speed == 10)),
    );
    training += &ui.stop_controls();

    // --- Data
    let sizes: String = SIZES
        .iter()
        .map(|n| {
            let needs = DigitsConfig { n_images: *n, ..cfg.clone() }.pool();
            format!(
                r#"<button data-act="size" data-arg="{n}" aria-pressed="{}"{}>{}</button>"#,
                *n == cfg.n_images,
                if needs > train_loaded { r#" title="Its images are fetched when it is chosen""# } else { "" },
                size_name(*n)
            )
        })
        .collect();
    let mut data = group("Images", &format!(r#"<div class="seg">{sizes}</div>"#));
    let batches: Vec<(String, String)> = BATCHES.iter().map(|b| (b.to_string(), b.to_string())).collect();
    data += &field("Batch size", &select("batch", &batches, &cfg.batch.to_string()));
    data += &group("Sample", r#"<div class="seg"><button data-act="resample" title="Draw a different set of images; the starting weights stay">New images</button></div>"#);

    // --- Architecture
    let mut arch = group("Hidden layers", &stepper("layers", "", cfg.hidden.len(), 0, MAX_HIDDEN, "layers"));
    let widths: Vec<(String, String)> = WIDTHS.iter().map(|w| (w.to_string(), w.to_string())).collect();
    for (l, n) in cfg.hidden.iter().enumerate() {
        arch += &field(&format!("Neurons, layer {}", l + 1), &select(&format!("width{l}"), &widths, &n.to_string()));
    }
    let acts: Vec<(String, String)> = Activation::ALL.iter().map(|a| (a.key().to_string(), a.name().to_string())).collect();
    arch += &field("Activation", &select("act", &acts, cfg.activation.key()));
    arch += &group(
        "Output",
        &format!(
            r#"<div class="seg">{}{}</div>"#,
            seg_button("output", "one", "One node", cfg.output == Output::OneNode),
            seg_button("output", "ten", "Ten nodes", cfg.output == Output::TenNodes)
        ),
    );
    if ui.lecture >= 3 {
        let inits: Vec<(String, String)> = Init::ALL.iter().map(|i| (i.key().to_string(), i.name().to_string())).collect();
        arch += &field("Initial weights", &select("init", &inits, cfg.init.key()));
    }
    arch += &group("Start", r#"<div class="seg"><button data-act="reinit" title="Draw fresh starting weights; the images stay">New weights</button></div>"#);
    if ui.lecture >= 3 {
        arch += &group(
            "Skip connections",
            &crate::ui::skip_chips(&cfg.hidden, &cfg.skips),
        );
    }

    // --- Optimiser
    let mut opt = String::new();
    if ui.lecture >= 3 {
        let optimisers: String = Optimiser::ALL.iter().map(|o| seg_button("optimiser", o.key(), o.name(), *o == cfg.optimiser)).collect();
        opt += &group("Method", &format!(r#"<div class="seg">{optimisers}</div>"#));
    }
    let rates: Vec<(String, String)> = LEARNING_RATES.iter().map(|r| (r.to_string(), r.to_string())).collect();
    opt += &field("Learning rate η", &select("lr", &rates, &cfg.lr.to_string()));
    if ui.lecture >= 3 {
        let penalties: String = [(Penalty::None, "None"), (Penalty::L1, "L1"), (Penalty::L2, "L2")]
            .iter()
            .map(|(p, text)| seg_button("penalty", p.key(), text, *p == cfg.penalty))
            .collect();
        opt += &group("Penalty", &format!(r#"<div class="seg">{penalties}</div>"#));
        let rates: Vec<(String, String)> = PENALTY_RATES.iter().map(|r| (r.to_string(), r.to_string())).collect();
        opt += &field("Penalty rate λ", &select("rate", &rates, &cfg.rate.to_string()));
    }
    panel("Training", &training) + &panel("Data", &data) + &panel("Architecture", &arch) + &panel("Optimiser", &opt)
}

/// A short description of a configuration, for the list of kept runs.
pub fn run_label(cfg: &DigitsConfig, lecture: u8) -> String {
    let net = if cfg.hidden.is_empty() { "no hidden layer".to_string() } else { cfg.hidden.iter().map(|n| n.to_string()).collect::<Vec<_>>().join("-") };
    let mut parts = vec![
        format!("{} images", thousands(cfg.n_images)),
        format!("{net} {}", cfg.activation.name()),
        if cfg.output == Output::OneNode { "one node".to_string() } else { "ten nodes".to_string() },
        format!("η {}", cfg.lr),
        format!("batch {}", cfg.batch),
    ];
    if cfg.seed != 1 {
        parts.push(format!("sample {}", cfg.seed));
    }
    if cfg.init_seed != 1 {
        parts.push(format!("weights {}", cfg.init_seed));
    }
    if lecture >= 3 {
        parts.push(cfg.optimiser.name().to_string());
        match cfg.penalty {
            Penalty::None => {}
            Penalty::L1 => parts.push(format!("L1 λ {}", cfg.rate)),
            Penalty::L2 => parts.push(format!("L2 λ {}", cfg.rate)),
        }
        if !cfg.skips.is_empty() {
            parts.push(format!("skip {}", crate::state::skips_text(&cfg.skips, "→", ", ")));
        }
        if cfg.init != Init::Xavier {
            parts.push(format!("{} start", cfg.init.name()));
        }
    }
    parts.join(" · ")
}

/// What training minimises, typeset as MathML.
pub fn objective_equation(cfg: &DigitsConfig) -> String {
    let penalty = match cfg.penalty {
        Penalty::None => "",
        Penalty::L1 => r#"<mo>+</mo><mrow class="pen"><mi>λ</mi><munder><mo>∑</mo><mi>j</mi></munder><mrow><mo stretchy="false">|</mo><msub><mi>θ</mi><mi>j</mi></msub><mo stretchy="false">|</mo></mrow></mrow>"#,
        Penalty::L2 => r#"<mo>+</mo><mrow class="pen"><mi>λ</mi><munder><mo>∑</mo><mi>j</mi></munder><msubsup><mi>θ</mi><mi>j</mi><mn>2</mn></msubsup></mrow>"#,
    };
    const SUM: &str = r#"<mfrac><mn>1</mn><mi>B</mi></mfrac><munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>B</mi></munderover>"#;
    let (main, second, note) = match cfg.output {
        Output::OneNode => (
            format!(r#"<mi>ℒ</mi><mo>=</mo>{SUM}<msup><mrow><mo stretchy="false">(</mo><msub><mover><mi>y</mi><mo>^</mo></mover><mi>i</mi></msub><mo>−</mo><mfrac><msub><mi>d</mi><mi>i</mi></msub><mn>9</mn></mfrac><mo stretchy="false">)</mo></mrow><mn>2</mn></msup>"#),
            String::new(),
            "Mean squared error. B is the batch size, ŷᵢ the single output for image i, and dᵢ its digit, so the target runs from 0 to 1. The digit read off is 9ŷ, rounded.",
        ),
        Output::TenNodes => (
            format!(r#"<mi>ℒ</mi><mo>=</mo><mo>−</mo>{SUM}<mi>ln</mi><mo>&#x2061;</mo><msub><mi>q</mi><mrow><mi>i</mi><mo>,</mo><msub><mi>d</mi><mi>i</mi></msub></mrow></msub>"#),
            r#"<math display="block" class="eq small"><mrow><msub><mi>q</mi><mrow><mi>i</mi><mo>,</mo><mi>k</mi></mrow></msub><mo>=</mo><mfrac><msup><mi>e</mi><msub><mi>z</mi><mrow><mi>i</mi><mo>,</mo><mi>k</mi></mrow></msub></msup><mrow><munderover><mo>∑</mo><mrow><mi>j</mi><mo>=</mo><mn>0</mn></mrow><mn>9</mn></munderover><msup><mi>e</mi><msub><mi>z</mi><mrow><mi>i</mi><mo>,</mo><mi>j</mi></mrow></msub></msup></mrow></mfrac></mrow></math>"#.to_string(),
            "Cross-entropy. The ten outputs z of image i become probabilities q by the softmax (second line); the loss is minus the logarithm of the probability given to its true digit dᵢ. B is the batch size.",
        ),
    };
    let mut note = note.to_string();
    if cfg.penalty != Penalty::None {
        note += " θⱼ runs over the weights; biases are not penalised.";
        note += match cfg.optimiser {
            Optimiser::Sgd => "",
            Optimiser::Adam => " Adam adds the penalty's gradient to the data gradient, so it is rescaled with it.",
            Optimiser::AdamW => " AdamW keeps the penalty out of the rescaled gradient and applies it as a separate shrinking step.",
        };
    }
    format!(r#"<math display="block" class="eq"><mrow>{main}{penalty}</mrow></math>{second}<p class="hint">{note}</p>"#)
}

pub fn objective_values(t: &DigitsTrainer) -> String {
    let Some(((train, _), _)) = t.latest() else { return String::new() };
    let name = if t.cfg.output == Output::OneNode { "mean squared error" } else { "cross-entropy" };
    let mut html = format!("<dl><dt>{name}, training images</dt><dd>{}</dd>", fmt(train));
    if t.cfg.penalty != Penalty::None {
        let sum = t.net.penalty_sum(t.cfg.penalty);
        let what = if t.cfg.penalty == Penalty::L1 { "Σ |θ|" } else { "Σ θ²" };
        html += &format!(
            "<dt>penalty: λ × {what}</dt><dd>{} × {} = {}</dd><dt>total ℒ</dt><dd>{}</dd>",
            t.cfg.rate,
            fmt(sum),
            fmt(t.cfg.rate * sum),
            fmt(train + t.cfg.rate * sum)
        );
    }
    html + "</dl>"
}

/// `noun` is what the page trains on: "images", or "configurations" on the Ising page.
pub fn tiles(t: &Schedule, n_params: usize, active: bool, images_per_second: f64, noun: &str) -> String {
    let mut html = String::new();
    let (what, done) = t.progress();
    let epochs = if active { format!("{} <small>+{:.0}%</small>", t.epoch, done * 100.0) } else { t.epoch.to_string() };
    html += &tile(&epochs, if active { what } else { "epochs" });
    match t.latest() {
        Some(((train_loss, test_loss), (train_acc, test_acc))) => {
            html += &tile(&percent1(test_acc), "test accuracy");
            html += &tile(&percent1(train_acc), "training accuracy");
            html += &tile(&fmt(test_loss), "test loss");
            html += &tile(&fmt(train_loss), "training loss");
        }
        None => html += &tile("…", "measuring the untrained network"),
    }
    html += &tile(&thousands(n_params), "parameters");
    html += &tile(&format!("{} + {}", thousands(t.train_idx.len()), thousands(t.test_idx.len())), &format!("training + test {noun}"));
    if images_per_second > 0.0 {
        html += &tile(&thousands(images_per_second.round() as usize), &format!("{noun} per second, measured"));
    }
    html
}

pub fn percent1(v: f64) -> String {
    if v.is_finite() {
        format!("{:.1}%", v * 100.0)
    } else {
        "–".to_string()
    }
}

/// The key above a chart: line styles, scale and view buttons. `chart` is "loss" or "acc".
pub fn chart_key(chart: &str, log: Option<bool>, zoomed: bool, keep: Option<(bool, &str)>) -> String {
    let mut html = String::from(r#"<span><i class="line" style="background:var(--fg)"></i>training</span><span><i class="line dash"></i>test</span>"#);
    if let Some(log) = log {
        html += &mini("logloss", chart, "Log scale", log);
    }
    html += &format!(
        r#"<button class="mini" data-act="resetview" data-arg="{chart}" title="Show the whole of every curve again"{}>Reset view</button>"#,
        if zoomed { "" } else { " disabled" }
    );
    if let Some((can_keep, why)) = keep {
        html += &format!(r#"<button class="mini" data-act="keep" title="{why}"{}>Keep this run</button>"#, if can_keep { "" } else { " disabled" });
    }
    html
}

pub fn keep_state(t: Option<&Schedule>, running: bool, n_saved: usize) -> (bool, &'static str) {
    if running {
        (false, "Pause the run to keep it")
    } else if t.map_or(true, |t| t.epoch == 0) {
        (false, "Train first: there is no curve yet")
    } else if n_saved >= MAX_SAVED {
        (false, "Five runs are kept already: remove one first")
    } else {
        (true, "Keep these curves to compare with later runs")
    }
}

/// What the network says about the image on the pad, in words.
pub fn readout(one_node: bool, answer: &[f64], truth: Option<u8>, drawn: bool) -> String {
    let (said, detail) = match one_node {
        true => {
            let v = answer[0];
            let d = if v.is_finite() { v.round().clamp(0.0, 9.0) as u8 } else { 0 };
            (d, format!("output {v:.2} on the scale from 0 to 9"))
        }
        false => {
            let mut best = 0;
            for k in 1..CLASSES {
                if answer[k] > answer[best] {
                    best = k;
                }
            }
            (best as u8, format!("probability {}", percent1(answer[best])))
        }
    };
    let verdict = match truth {
        Some(d) if d == said => format!(r#"<span class="ok">correct</span>, the label is {d}"#),
        Some(d) => format!(r#"<span class="bad">wrong</span>, the label is {d}"#),
        None if drawn => "your own digit: it has no label".to_string(),
        None => String::new(),
    };
    format!(r#"<div class="said"><b>{said}</b><span>the network reads this as a {said}<br>{detail}<br>{verdict}</span></div>"#)
}

pub fn pad_controls(drawn: bool) -> String {
    let mut html = String::from(r#"<div class="minis">"#);
    html += &mini("mode", "test", "Test image", !drawn);
    html += &mini("mode", "draw", "Draw your own", drawn);
    if drawn {
        html += r#"<button class="mini" data-act="clearpad">Clear</button>"#;
    }
    html + "</div>"
}

/// The buttons above the grid. The count beside them is a separate element (`grid_count`),
/// because it changes with every epoch and buttons must not be rewritten while training.
pub fn grid_controls(filter: Filter, page: usize, pages: usize) -> String {
    let mut html = String::from(r#"<div class="minis">"#);
    html += &mini("filter", "all", "All", filter == Filter::All);
    html += &mini("filter", "mistakes", "Mistakes", filter == Filter::Mistakes);
    if let Filter::Cell(predicted, truth) = filter {
        html += &format!(r#"<button class="mini" data-act="filter" data-arg="all" aria-pressed="true" title="Remove this filter">true {truth}, read as {predicted} ×</button>"#);
    }
    html += &format!(
        r#"<button class="mini" data-act="page" data-arg="-"{}>‹</button><span class="count" id="grid-count"></span><button class="mini" data-act="page" data-arg="+"{}>›</button>"#,
        if page == 0 { " disabled" } else { "" },
        if page + 1 >= pages { " disabled" } else { "" }
    );
    html + "</div>"
}

pub fn grid_count(page: usize, pages: usize, matching: usize) -> String {
    format!("{} of {} · {} images", if pages == 0 { 0 } else { page + 1 }, pages, thousands(matching))
}

pub fn report(label: &str, t: Option<&Schedule>, lecture: u8, url: &str) -> String {
    let mut html = format!(
        "<h2>Run report · digits</h2><dl><dt>lecture</dt><dd>{lecture}</dd><dt>configuration</dt><dd>{}</dd>",
        esc(label)
    );
    if let Some(t) = t {
        html += &format!("<dt>epochs</dt><dd>{}</dd>", t.epoch);
        if let Some(((train_loss, test_loss), (train_acc, test_acc))) = t.latest() {
            html += &format!(
                "<dt>loss, training / test</dt><dd>{} / {}</dd><dt>accuracy, training / test</dt><dd>{} / {}</dd>",
                fmt(train_loss),
                fmt(test_loss),
                percent1(train_acc),
                percent1(test_acc)
            );
        }
    }
    html + &format!("<dt>link</dt><dd>{}</dd></dl>", esc(url))
}

pub fn footer(seeds: (u64, u64), train_loaded: usize, test_loaded: usize) -> String {
    format!(
        "MNIST · {} of 60,000 training and {} of 10,000 test images loaded · image seed {} · weight seed {} · {} inputs · engine in Rust, compiled to WebAssembly, double precision",
        thousands(train_loaded),
        thousands(test_loaded),
        seeds.0,
        seeds.1,
        PIXELS
    )
}

/// Used by the kept-runs list of this page.
pub fn saved(saved: &[SavedRun], current: &str) -> String {
    crate::ui::saved_runs(saved, true, "test", current)
}
