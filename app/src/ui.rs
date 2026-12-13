//! The controls and read-outs, written as HTML. Every interactive element carries `data-act`
//! (what it does) and, where needed, `data-arg`; one listener in `lib.rs` dispatches on them.

use crate::dom::esc;
use crate::state::{SavedRun, Ui, LEARNING_RATES, LECTURES, MAX_LAYERS, MAX_NEURONS, MAX_SAVED, PENALTY_RATES};
use mlqc_engine::{Activation, Config, Dataset, Init, Optimiser, Penalty, Trainer};

const LECTURE_TITLES: [&str; 3] = ["Meet the playground", "Anatomy and training", "Generalisation"];

pub fn lede(lecture: u8) -> &'static str {
    match lecture {
        1 => "A neural network learns to tell two kinds of points apart. Pick a data set, press Run, and watch the coloured map follow the data.",
        2 => "Build the network yourself: layers, neurons, activation function, inputs. Then choose how it learns: the learning rate and the batch size.",
        _ => "Hold some data back to see whether the network has learned the rule or only the examples. Then change how it is trained: the optimiser, a penalty on large weights, skip connections.",
    }
}

pub fn nav(ui: &Ui) -> String {
    (1..=LECTURES as usize)
        .map(|n| {
            format!(
                r#"<button data-act="lecture" data-arg="{n}" aria-current="{}"><b>L{n}</b>{}</button>"#,
                n as u8 == ui.lecture,
                LECTURE_TITLES[n - 1]
            )
        })
        .collect()
}

/// A label as the page shows it. Labels are set in capitals, and a capital η, γ, λ or ρ is
/// another letter (Η, Γ, Λ, Ρ): the small Greek letters are kept as they are written.
fn keep_symbols(label: &str) -> String {
    let mut out = String::with_capacity(label.len());
    for c in label.chars() {
        if ('α'..='ω').contains(&c) {
            out += &format!(r#"<span class="math">{c}</span>"#);
        } else {
            out.push(c);
        }
    }
    out
}

pub(crate) fn field(label: &str, body: &str) -> String {
    format!(r#"<label class="field"><span>{}</span>{body}</label>"#, keep_symbols(label))
}

pub(crate) fn group(label: &str, body: &str) -> String {
    if label == "Run" {
        // Run, step and reset go to the bar above the boxes, which no box hides: see `fold`.
        return format!("{RUN_OPEN}{body}{RUN_CLOSE}");
    }
    format!(r#"<div class="field" role="group" aria-label="{}"><span>{}</span>{body}</div>"#, esc(label), keep_symbols(label))
}

/// Something a box wants shown under the run bar whichever box is open: the note that early
/// stopping has paused the run, which must not hide in a box the student has not opened.
pub(crate) fn pinned(html: &str) -> String {
    format!("{PIN_OPEN}{html}{PIN_CLOSE}")
}

pub(crate) fn seg_button(act: &str, arg: &str, text: &str, pressed: bool) -> String {
    format!(r#"<button data-act="{act}" data-arg="{arg}" aria-pressed="{pressed}">{text}</button>"#)
}

pub(crate) fn stepper(act: &str, prefix: &str, value: usize, min: usize, max: usize, what: &str) -> String {
    format!(
        r#"<div class="seg"><button data-act="{act}" data-arg="{prefix}-" aria-label="Fewer {what}"{}>−</button><span class="count">{value}</span><button data-act="{act}" data-arg="{prefix}+" aria-label="More {what}"{}>+</button></div>"#,
        if value <= min { " disabled" } else { "" },
        if value >= max { " disabled" } else { "" },
    )
}

pub(crate) fn select(act: &str, options: &[(String, String)], current: &str) -> String {
    let opts: String = options
        .iter()
        .map(|(value, text)| format!(r#"<option value="{value}"{}>{text}</option>"#, if value == current { " selected" } else { "" }))
        .collect();
    format!(r#"<select data-act="{act}">{opts}</select>"#)
}

pub fn percent(v: f64) -> String {
    format!("{:.0}%", v * 100.0)
}

/// One toggle per pair of hidden layers. A skip connection adds the earlier layer's output to the
/// later one's, so the two must be equally wide: other pairs are greyed out.
pub(crate) fn skip_chips(hidden: &[usize], skips: &[(usize, usize)]) -> String {
    if hidden.len() < 2 {
        return r#"<div class="minis"><button class="mini" disabled title="A skip connection joins two hidden layers">needs two hidden layers</button></div>"#.to_string();
    }
    let mut html = String::from(r#"<div class="minis">"#);
    for i in 0..hidden.len() {
        for j in i + 1..hidden.len() {
            let fits = hidden[i] == hidden[j];
            html += &format!(
                r#"<button class="mini" data-act="skip" data-arg="{i}-{j}" aria-pressed="{}" title="{}"{}>{} → {}</button>"#,
                skips.contains(&(i, j)),
                if fits {
                    format!("Add the output of layer {} to the output of layer {}", i + 1, j + 1)
                } else {
                    format!("Layers {} and {} have different numbers of neurons, so they cannot be joined", i + 1, j + 1)
                },
                if fits { "" } else { " disabled" },
                i + 1,
                j + 1
            );
        }
    }
    html + "</div>"
}

/// One titled box of the control panel. The pages write their boxes one after another; `fold`
/// turns the lot into what is shown. The marks between the parts are characters no control uses.
pub(crate) fn panel(title: &str, fields: &str) -> String {
    format!("{BOX_OPEN}{title}{BOX_TITLE}{fields}{BOX_CLOSE}")
}

const BOX_OPEN: char = '\u{1}';
const BOX_TITLE: char = '\u{2}';
const BOX_CLOSE: char = '\u{3}';
const RUN_OPEN: char = '\u{4}';
const RUN_CLOSE: char = '\u{5}';
const PIN_OPEN: char = '\u{6}';
const PIN_CLOSE: char = '\u{7}';

thread_local! {
    /// The box the student has opened. One page is alive at a time, so one value serves them all.
    static OPEN_BOX: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

/// Open a box (a click on its tab).
pub fn open_box(title: &str) {
    OPEN_BOX.with(|b| *b.borrow_mut() = title.to_string());
}

/// Cut `open ... close` pieces out of `text`, returning them in order.
fn take(text: &mut String, open: char, close: char) -> Vec<String> {
    let mut out = Vec::new();
    while let (Some(a), Some(b)) = (text.find(open), text.find(close)) {
        if b < a {
            break;
        }
        out.push(text[a + open.len_utf8()..b].to_string());
        text.replace_range(a..b + close.len_utf8(), "");
    }
    out
}

/// Put a page's control boxes on the page. The bar, the pinned notes and the open box are three
/// elements, each rewritten only when its own content changes: pressing Run changes the bar and
/// leaves the open box alone, so a slider in it can go on being dragged.
pub fn show_controls(raw: &str) {
    let (bar, pins, body) = fold(raw);
    if crate::dom::by_id("controls-bar").is_none() {
        crate::dom::set_html("controls", r#"<div class="runbar" id="controls-bar"></div><div id="controls-pins"></div><div id="controls-box"></div>"#);
    }
    crate::dom::set_html("controls-bar", &bar);
    crate::dom::set_html("controls-pins", &pins);
    crate::dom::set_html("controls-box", &body);
}

/// The control panel as shown: a bar with Run, Epoch and Reset that is always there, a row of
/// tabs of equal width, and under them the one box that is open. Everything a page can set is
/// one click away, and a page never shows more than one box of dials. Returned in three parts:
/// the bar's content, the pinned notes, the open box.
pub fn fold(raw: &str) -> (String, String, String) {
    let mut boxes: Vec<(String, String)> = raw
        .split(BOX_OPEN)
        .filter_map(|part| part.split_once(BOX_TITLE))
        .map(|(title, rest)| (title.to_string(), rest.split(BOX_CLOSE).next().unwrap_or("").to_string()))
        .collect();
    let (mut run, mut pins) = (String::new(), String::new());
    for (_, fields) in boxes.iter_mut() {
        run += &take(fields, RUN_OPEN, RUN_CLOSE).concat();
        pins += &take(fields, PIN_OPEN, PIN_CLOSE).concat();
    }
    // Training holds what is touched least once a run is set up: it goes last. A box left with
    // nothing in it (its only field was the run buttons) gets no tab.
    boxes.retain(|(_, fields)| !fields.trim().is_empty());
    // One order on every page, whatever order the page wrote its boxes in.
    boxes.sort_by_key(|(title, _)| match title.as_str() {
        "Data" => 0,
        "Architecture" | "Method" => 1,
        "Optimiser" | "View" => 2,
        "Training" => 4,
        _ => 3,
    });
    let wanted = OPEN_BOX.with(|b| b.borrow().clone());
    let open = boxes.iter().position(|(title, _)| *title == wanted).unwrap_or(0);
    let tabs: String = boxes
        .iter()
        .enumerate()
        .map(|(k, (title, _))| format!(r#"<button role="tab" data-act="box" data-arg="{title}" aria-selected="{}">{title}</button>"#, k == open))
        .collect();
    let body = boxes.get(open).map_or(String::new(), |(title, fields)| format!(r#"<section class="group" role="tabpanel" aria-label="{title}"><div class="group-body">{fields}</div></section>"#));
    let bar = format!(r#"<div class="run-buttons">{run}</div><div class="tabs" role="tablist" aria-label="Controls" style="--tabs:{}">{tabs}</div>"#, boxes.len().max(1));
    (bar, pins, body)
}

/// The control panel: four boxes, each growing with the lectures.
///   Training      run, step, reset, speed
///   Data          data set, noise, new points; batch size (L2); training share (L3)
///   Architecture  layers, neurons, activation, new weights (L2); initialisation, skip connections (L3)
///   Optimiser     learning rate (L2); optimiser, penalty and its rate (L3)
pub fn controls(cfg: &Config, ui: &Ui) -> String {
    // --- Training
    let mut training = group(
        "Run",
        &format!(
            r#"<div class="seg"><button class="go" data-act="run" aria-pressed="{}">{}</button><button data-act="step">Step</button><button data-act="reset">Reset</button></div>"#,
            ui.running,
            if ui.running { "Pause" } else { "Run" }
        ),
    );
    training += &group(
        "Speed",
        &format!(r#"<div class="seg">{}{}</div>"#, seg_button("speed", "1", "×1", ui.speed == 1), seg_button("speed", "10", "×10", ui.speed == 10)),
    );
    if ui.lecture >= 3 {
        training += &ui.stop.controls(ui.stopped, "validation");
    }

    // --- Data
    let datasets: String = Dataset::ALL
        .iter()
        .filter(|d| ui.lecture >= 2 || !d.is_regression())
        .map(|d| seg_button("data", d.key(), d.name(), *d == cfg.dataset))
        .collect();
    let mut data = group("Data set", &format!(r#"<div class="seg">{datasets}</div>"#));
    data += &field(
        &format!(r#"Noise<output id="noise-out">{}</output>"#, percent(cfg.noise)),
        &format!(r#"<input type="range" data-act="noise" min="0" max="50" step="5" value="{:.0}">"#, cfg.noise * 100.0),
    );
    if ui.lecture >= 3 {
        data += &field(
            &format!(r#"Training share<output id="frac-out">{}</output>"#, percent(cfg.train_frac)),
            &format!(r#"<input type="range" data-act="frac" min="10" max="90" step="10" value="{:.0}">"#, cfg.train_frac * 100.0),
        );
    }
    if ui.lecture >= 2 {
        data += &field(
            &format!(r#"Batch size<output id="batch-out">{}</output>"#, cfg.batch),
            &format!(r#"<input type="range" data-act="batch" min="1" max="30" step="1" value="{}">"#, cfg.batch),
        );
    }
    data += &group("Sample", r#"<div class="seg"><button data-act="resample" title="Draw a fresh set of points; the starting weights stay">New points</button></div>"#);

    let mut html = panel("Training", &training) + &panel("Data", &data);
    if ui.lecture < 2 {
        return html;
    }

    // --- Architecture
    let mut arch = group("Hidden layers", &stepper("layers", "", cfg.hidden.len(), 0, MAX_LAYERS, "layers"));
    if !cfg.hidden.is_empty() {
        let steppers: String =
            cfg.hidden.iter().enumerate().map(|(l, n)| stepper("neurons", &l.to_string(), *n, 1, MAX_NEURONS, &format!("neurons in layer {}", l + 1))).collect();
        arch += &group("Neurons per layer", &format!(r#"<div class="steppers">{steppers}</div>"#));
    }
    let acts: Vec<(String, String)> = Activation::ALL.iter().map(|a| (a.key().to_string(), a.name().to_string())).collect();
    arch += &field("Activation", &select("act", &acts, cfg.activation.key()));
    if ui.lecture >= 3 {
        let inits: Vec<(String, String)> = Init::ALL.iter().map(|i| (i.key().to_string(), i.name().to_string())).collect();
        arch += &field("Initial weights", &select("init", &inits, cfg.init.key()));
    }
    arch += &group("Start", r#"<div class="seg"><button data-act="reinit" title="Draw fresh starting weights; the data stay">New weights</button></div>"#);
    if ui.lecture >= 3 {
        arch += &group(
            "Skip connections",
            &skip_chips(&cfg.hidden, &cfg.skips),
        );
    }
    html += &panel("Architecture", &arch);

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
    html += &panel("Optimiser", &opt);
    html
}

/// The last word of every page's footer is a button in disguise: grey like the text around it,
/// underlined when the pointer is on it. It sets the dials to a configuration that does well
/// for the network on show, the best of a small search (`engine/examples/search_champions.rs`,
/// `search_auto.rs`, `search_gen.rs`; the tables are in `readme_agents.md`). `title` says what it was
/// the best of, and is what the pointer shows.
pub(crate) fn champion_link(title: &str) -> String {
    format!(r#" · <button class="hidden-link" data-act="champion" title="{}">champion</button>"#, crate::dom::esc(title))
}

pub(crate) fn mini(act: &str, arg: &str, text: &str, pressed: bool) -> String {
    format!(r#"<button class="mini" data-act="{act}" data-arg="{arg}" aria-pressed="{pressed}">{text}</button>"#)
}

pub fn out_controls(cfg: &Config, ui: &Ui) -> String {
    let mut html = String::from(r#"<div class="minis">"#);
    if ui.lecture >= 2 {
        html += &mini("view", "map", "Map", !ui.surface);
        html += &mini("view", "surface", "Surface", ui.surface);
    }
    if ui.selected.is_some() {
        // Here, not in the inspector: the inspector's numbers are rewritten every frame of a run.
        html += r#"<button class="mini" data-act="deselect">Show the output</button>"#;
    }
    if ui.lecture >= 3 {
        html += &mini("showval", "", "Held-out points", ui.show_val);
        if !cfg.dataset.is_regression() && !ui.surface {
            html += &mini("disc", "", "Decision only", ui.discretise);
        }
    }
    html + "</div>"
}

pub fn out_title(ui: &Ui) -> String {
    match ui.selected {
        Some((layer, neuron)) => format!("Neuron {} of layer {}", neuron + 1, layer + 1),
        None => "Output".to_string(),
    }
}

pub fn out_legend(cfg: &Config, ui: &Ui) -> String {
    let mut key = String::from(r#"<div class="key" style="margin-top:8px">"#);
    if cfg.dataset.is_regression() {
        key += "<span>points are coloured by their target value</span>";
    } else {
        key += r#"<span><i style="background:var(--pos)"></i>class +1</span><span><i style="background:var(--neg)"></i>class −1</span>"#;
    }
    if ui.show_val {
        key += r#"<span><i class="ring"></i>held out for validation</span>"#;
    }
    key += "</div>";
    let hint = if ui.surface {
        "Drag to rotate. Scroll to zoom. Double-click to reset."
    } else {
        "Hover for values. Scroll to zoom, drag to move, double-click to reset."
    };
    format!(r#"<div class="ramp" aria-hidden="true"></div><div class="ramp-ends"><span>−1</span><span>0</span><span>+1</span></div>{key}<p class="hint">{hint}</p>"#)
}

pub fn fmt(v: f64) -> String {
    if !v.is_finite() {
        "diverged".to_string()
    } else if v == 0.0 {
        "0".to_string()
    } else if v.abs() >= 100.0 {
        format!("{v:.0}")
    } else if v.abs() >= 1.0 {
        format!("{v:.2}")
    } else if v.abs() >= 0.001 {
        format!("{v:.3}")
    } else {
        format!("{v:.1e}")
    }
}

pub(crate) fn tile(value: &str, label: &str) -> String {
    format!(r#"<div class="tile"><b>{value}</b><span>{label}</span></div>"#)
}

pub fn tiles(t: &Trainer, ui: &Ui) -> String {
    let (train, val) = t.losses();
    let mut html = tile(&t.epoch.to_string(), "epochs");
    html += &tile(&fmt(train), if ui.lecture >= 3 { "training loss" } else { "loss" });
    if ui.lecture >= 3 {
        html += &tile(&fmt(val), "validation loss");
    }
    if !t.cfg.dataset.is_regression() {
        let (acc_train, acc_val) = t.accuracy();
        if ui.lecture >= 3 {
            html += &tile(&percent(acc_val), "validation accuracy");
        } else {
            html += &tile(&percent(acc_train), "points classified correctly");
        }
    }
    if ui.lecture >= 2 {
        html += &tile(&t.net.n_params().to_string(), "parameters");
    }
    if ui.lecture >= 3 && t.cfg.penalty != Penalty::None {
        let zeros = t.net.layers.iter().flat_map(|l| l.w.iter()).filter(|w| **w == 0.0).count();
        let total: usize = t.net.layers.iter().map(|l| l.w.len()).sum();
        html += &tile(&format!("{zeros} / {total}"), "weights exactly zero");
    }
    html
}

fn source_name(t: &Trainer, layer: usize, k: usize) -> String {
    if layer == 0 {
        t.cfg.features[k].label().to_string()
    } else {
        format!("neuron {} of layer {}", k + 1, layer)
    }
}

pub fn inspector(t: &Trainer, ui: &Ui) -> String {
    if ui.lecture < 2 {
        return String::new();
    }
    let mut html = String::from("<h2>Neuron</h2>");
    match ui.selected {
        None => html += r#"<p class="hint" style="margin-top:0">Click a neuron in the network to see its weights and bias, and to show what it computes in the output panel.</p>"#,
        Some((layer, neuron)) => {
            let l = &t.net.layers[layer];
            html += &format!("<dl><dt>computes</dt><dd>{}(Σ w·input + b)</dd><dt>bias b</dt><dd>{}</dd>", l.act.name(), fmt(l.b[neuron]));
            for k in 0..l.n_in {
                html += &format!("<dt>w from {}</dt><dd>{}</dd>", esc(&source_name(t, layer, k)), fmt(l.weight(neuron, k)));
            }
            html += "</dl>";
        }
    }
    html
}

pub fn loss_key(t: &Trainer, ui: &Ui, n_saved: usize) -> String {
    let mut html = String::from(r#"<span><i class="line" style="background:var(--fg)"></i>training</span>"#);
    if ui.lecture >= 3 {
        html += r#"<span><i class="line dash"></i>validation</span>"#;
    }
    html += &mini("logloss", "", "Log scale", ui.chart.log);
    let zoomed = ui.chart.zoomed();
    html += &format!(
        r#"<button class="mini" data-act="resetview" title="Show the whole of every curve again"{}>Reset view</button>"#,
        if zoomed { "" } else { " disabled" }
    );
    let (can_keep, why) = if ui.running {
        (false, "Pause the run to keep it")
    } else if t.epoch == 0 {
        (false, "Train first: there is no curve yet")
    } else if n_saved >= MAX_SAVED {
        (false, "Five runs are kept already: remove one first")
    } else {
        (true, "Keep this loss curve to compare with later runs")
    };
    html += &format!(r#"<button class="mini" data-act="keep" title="{why}"{}>Keep this run</button>"#, if can_keep { "" } else { " disabled" });
    html
}

/// The kept runs: colour, what the run was, where it ended, and a button to drop it.
/// `both` says whether the second value of each epoch (validation or test, named by `second`) is shown;
/// `current` is the address of the settings now in the controls.
pub fn saved_runs(saved: &[SavedRun], both: bool, second: &str, current: &str) -> String {
    if saved.is_empty() {
        return r#"<p class="hint">Pause a run and press <b>Keep this run</b> to hold its curves here. Up to five runs stay on the chart, so you can change a setting, train again and compare. A kept run remembers its settings: click it to put the controls back to them.</p>"#.to_string();
    }
    // The run to beat: lowest final validation loss once validation exists, training loss before.
    let score = |r: &SavedRun| r.history.last().map(|h| if both { h.1 } else { h.0 }).filter(|v| v.is_finite()).unwrap_or(f64::INFINITY);
    let best = saved.iter().map(score).fold(f64::INFINITY, f64::min);
    let mut html = String::from(r#"<div class="runs">"#);
    for r in saved {
        let (train, val) = r.history.last().copied().unwrap_or((f64::NAN, f64::NAN));
        let mut end = format!("{} epochs · loss {}", r.history.len().saturating_sub(1), fmt(train));
        if both {
            end += &format!(" · {second} {}", fmt(val));
        }
        if let Some((_, acc)) = r.accuracy.last() {
            end += &format!(" · {second} accuracy {}", percent(*acc));
        }
        html += &format!(
            r#"<div class="run"><i style="background:var(--run{})"></i><button class="name" data-act="restore" data-arg="{}" title="Put the controls back to this run's settings. Training starts again from epoch 0 and repeats this curve exactly."{}>{}{}{}</button><span class="count">{end}</span><button class="mini" data-act="forget" data-arg="{}" aria-label="Remove this run">×</button></div>"#,
            r.slot + 1,
            r.slot,
            if r.link == current { r#" aria-pressed="true""# } else { "" },
            esc(&r.label),
            if r.link == current { r#" <b class="best">these settings</b>"# } else { "" },
            if saved.len() > 1 && score(r) == best && best.is_finite() { r#" <b class="best">lowest</b>"# } else { "" },
            r.slot
        );
    }
    html += r#"</div><div class="minis" style="margin-top:8px"><button class="mini" data-act="forgetall">Clear kept runs</button></div>"#;
    html
}

/// What training minimises, typeset as MathML: the mean squared error over a batch, plus the
/// penalty in force.
pub fn objective_equation(cfg: &Config) -> String {
    const DATA: &str = r#"<mi>ℒ</mi><mo>=</mo><mfrac><mn>1</mn><mi>B</mi></mfrac><munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>B</mi></munderover><msup><mrow><mo stretchy="false">(</mo><msub><mover><mi>y</mi><mo>^</mo></mover><mi>i</mi></msub><mo>−</mo><msub><mi>y</mi><mi>i</mi></msub><mo stretchy="false">)</mo></mrow><mn>2</mn></msup>"#;
    let penalty = match cfg.penalty {
        Penalty::None => "",
        Penalty::L1 => r#"<mo>+</mo><mrow class="pen"><mi>λ</mi><munder><mo>∑</mo><mi>j</mi></munder><mrow><mo stretchy="false">|</mo><msub><mi>θ</mi><mi>j</mi></msub><mo stretchy="false">|</mo></mrow></mrow>"#,
        Penalty::L2 => r#"<mo>+</mo><mrow class="pen"><mi>λ</mi><munder><mo>∑</mo><mi>j</mi></munder><msubsup><mi>θ</mi><mi>j</mi><mn>2</mn></msubsup></mrow>"#,
    };
    let mut note = String::from("B is the batch size, ŷᵢ the network's output for example i and yᵢ its target.");
    if cfg.penalty != Penalty::None {
        note += " θⱼ runs over the weights; biases are not penalised.";
        note += match cfg.optimiser {
            Optimiser::Sgd => "",
            Optimiser::Adam => " Adam adds the penalty's gradient to the data gradient, so it is rescaled with it.",
            Optimiser::AdamW => " AdamW keeps the penalty out of the rescaled gradient and applies it as a separate shrinking step.",
        };
    }
    format!(r#"<math display="block" class="eq"><mrow>{DATA}{penalty}</mrow></math><p class="hint">{note}</p>"#)
}

/// The current value of each term of the objective, on the whole training set.
pub fn objective_values(t: &Trainer) -> String {
    let data = t.losses().0;
    let mut html = format!("<dl><dt>mean squared error, training set</dt><dd>{}</dd>", fmt(data));
    if t.cfg.penalty != Penalty::None {
        let sum = t.net.penalty_sum(t.cfg.penalty);
        let name = if t.cfg.penalty == Penalty::L1 { "Σ |θ|" } else { "Σ θ²" };
        html += &format!(
            "<dt>penalty: λ × {name}</dt><dd>{} × {} = {}</dd><dt>total ℒ</dt><dd>{}</dd>",
            t.cfg.rate,
            fmt(sum),
            fmt(t.cfg.rate * sum),
            fmt(data + t.cfg.rate * sum)
        );
    }
    html + "</dl>"
}

pub fn tools() -> &'static str {
    r#"<button class="mini" data-act="pdf" title="Opens the print dialog: choose “Save as PDF”">Save as PDF</button><button class="mini" data-act="csv" title="The loss of this run and of every kept run, epoch by epoch">Loss curves as CSV</button>"#
}

/// The heading of the printed report: what was run, in words, and the link that restores it.
pub fn report(t: &Trainer, ui: &Ui, saved: &[SavedRun], url: &str) -> String {
    let (train, val) = t.losses();
    let mut html = format!(
        "<h2>Run report</h2><dl><dt>lecture</dt><dd>{}</dd><dt>configuration</dt><dd>{}</dd><dt>epochs</dt><dd>{}</dd><dt>training loss</dt><dd>{}</dd>",
        ui.lecture,
        esc(&crate::state::run_label(&t.cfg, ui.lecture)),
        t.epoch,
        fmt(train)
    );
    if ui.lecture >= 3 {
        html += &format!("<dt>validation loss</dt><dd>{}</dd>", fmt(val));
    }
    html += &format!("<dt>seed</dt><dd>{}</dd><dt>link</dt><dd>{}</dd></dl>", t.cfg.seed, esc(url));
    if !saved.is_empty() {
        html += "<p>Kept runs on the loss chart:</p>";
    }
    html
}

pub fn net_hint(ui: &Ui) -> &'static str {
    if ui.lecture >= 2 {
        "Blue links carry positive weights, orange negative; thickness is size. A dark arc from one layer to a later one is a skip connection. Hover a link or a neuron for its numbers. Click an input to switch it on or off; click a neuron to inspect it."
    } else {
        "Each square shows what one neuron computes over the whole plane. Blue links carry positive weights, orange negative; thickness is size. Hover for the numbers."
    }
}

pub fn footer(t: &Trainer) -> String {
    format!(
        "seed {} · {} training points · {} held out · engine in Rust, compiled to WebAssembly, double precision",
        t.cfg.seed,
        t.train.len(),
        t.test.len()
    )
}

#[cfg(test)]
mod fold_tests {
    use super::*;

    #[test]
    fn one_box_at_a_time_and_the_run_buttons_always() {
        let run = group("Run", r#"<div class="seg"><button data-act="run">Run</button></div>"#);
        let note = pinned(r#"<div class="stopped">Stopped early</div>"#);
        let raw = panel("Training", &format!("{run}{}{note}", group("Speed", "SPEED"))) + &panel("Data", "DATA") + &panel("Architecture", "ARCH") + &panel("Optimiser", "OPT");
        let fold = |raw: &str| {
            let (bar, pins, body) = super::fold(raw);
            bar + &pins + &body
        };
        open_box("");
        let shown = fold(&raw);
        // The first tab is open when nothing has been chosen; Training comes last.
        let order: Vec<usize> = ["Data", "Architecture", "Optimiser", "Training"].iter().map(|t| shown.find(&format!(r#"data-arg="{t}""#)).unwrap()).collect();
        assert!(order.windows(2).all(|w| w[0] < w[1]), "{shown}");
        assert!(shown.contains("DATA") && !shown.contains("ARCH") && !shown.contains("OPT") && !shown.contains("SPEED"));
        assert_eq!((shown.matches(r#"data-act="run""#).count(), shown.matches("Stopped early").count(), shown.matches(r#"aria-selected="true""#).count()), (1, 1, 1));
        assert!(shown.contains("--tabs:4") && !shown.chars().any(|c| ('\u{1}'..='\u{7}').contains(&c)), "no mark is left in what is shown");
        // Any box can be opened; the run buttons and the note stay.
        for (title, has) in [("Training", "SPEED"), ("Optimiser", "OPT"), ("Architecture", "ARCH")] {
            open_box(title);
            let shown = fold(&raw);
            assert!(shown.contains(has) && !shown.contains("DATA") && shown.contains(r#"data-act="run""#) && shown.contains("Stopped early"), "{title}");
            assert!(shown.contains(&format!(r#"data-arg="{title}" aria-selected="true""#)));
        }
        // A box that does not exist on this page (another page's) falls back to the first.
        open_box("View");
        assert!(fold(&raw).contains("DATA"));
        // A Training box with nothing but the run buttons gets no tab.
        let bare = panel("Training", &run) + &panel("Data", "DATA");
        let shown = fold(&bare);
        assert!(shown.contains("--tabs:1") && !shown.contains(r#"data-arg="Training""#) && shown.contains(r#"data-act="run""#));
        open_box("");
    }

    #[test]
    fn the_real_pages_fold() {
        // The Plane page at each lecture: every control it writes is in exactly one box or in the bar.
        for lecture in 1..=LECTURES {
            let (cfg, ui) = crate::state::from_hash(&format!("#lecture={lecture}"));
            let raw = controls(&cfg, &ui);
            let acts = |html: &str| html.matches("data-act=").count();
            let titles: Vec<&str> = ["Data", "Architecture", "Optimiser", "Training"].into_iter().filter(|t| raw.contains(&format!("\u{1}{t}\u{2}"))).collect();
            let mut seen = 0;
            for title in &titles {
                open_box(title);
                let (bar, pins, body) = fold(&raw);
                let shown = bar + &pins + &body;
                assert_eq!(shown.matches(r#"data-act="run""#).count(), 1, "lecture {lecture}, {title}");
                // Controls of this box: everything shown, less the bar's three buttons and the tabs.
                seen += acts(&shown) - 3 - shown.matches(r#"data-act="box""#).count();
            }
            assert_eq!(seen + 3, acts(&raw), "lecture {lecture}: a control was lost or shown twice");
            open_box("");
        }
    }
}
