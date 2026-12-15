//! The MLQC playground's interface.
//!
//! The pages (`web/*.html`) are empty shells. This crate, compiled to WebAssembly, fills them: it
//! owns one page object (the training run from `mlqc-engine` plus what the interface remembers),
//! writes the controls as HTML, draws the canvases, and reacts to the pointer and keyboard.
//!
//! Which page object is built is decided by the shell, by the `data-page` of its `<body>`.
//! Everything in this file is shared by the pages.

mod chart;
mod dom;
mod draw;
mod plane;
mod state;
mod stop;
mod ui;
mod digits;

use std::cell::RefCell;
use std::rc::Rc;
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use web_sys::{Element, Event, HtmlElement, HtmlInputElement, HtmlSelectElement, MouseEvent, PointerEvent, WheelEvent};

/// A pointer held down on a canvas.
pub(crate) struct Drag {
    pub canvas: &'static str,
    pub start: (f64, f64),
    pub last: (f64, f64),
    pub travelled: f64,
}

/// What a page must answer to. The wiring below turns browser events into these calls.
pub(crate) trait Page {
    /// Called once, when the page object exists and the shell is on screen.
    fn start(&mut self);
    /// A button was pressed: `act` and `arg` are its `data-act` and `data-arg`.
    fn click(&mut self, act: &str, arg: &str);
    /// A slider or a menu moved.
    fn input(&mut self, act: &str, value: &str);
    /// A pointer event on one of the page's canvases, in the canvas's own pixels.
    fn pointer(&mut self, canvas: &'static str, kind: &str, x: f64, y: f64);
    fn wheel(&mut self, canvas: &str, x: f64, y: f64, delta: f64);
    /// One animation frame.
    fn frame(&mut self);
    /// The address was changed by hand.
    fn load_hash(&mut self, hash: &str);
    fn mark_dirty(&mut self);
    /// The print dialog is about to capture the page.
    fn before_print(&mut self);
    /// The page's canvases, each with whether the wheel zooms it (and so must not scroll the page).
    fn canvases(&self) -> &'static [(&'static str, bool)];
    /// A file asked for with `fetch_bytes` has arrived, or failed to.
    fn data_arrived(&mut self, _name: &str, _bytes: Result<Vec<u8>, String>) {}
}

thread_local! {
    static PAGE: RefCell<Option<Box<dyn Page>>> = const { RefCell::new(None) };
}

pub(crate) fn with_page(f: impl FnOnce(&mut dyn Page)) {
    PAGE.with(|slot| {
        // A handler that fires while another is running (it should not happen) is dropped, not a crash.
        if let Ok(mut guard) = slot.try_borrow_mut() {
            if let Some(page) = guard.as_mut() {
                f(page.as_mut());
            }
        }
    });
}

/// Fetch a file served beside the page and hand its bytes to the page under `name`.
pub(crate) fn fetch_bytes(name: &'static str, url: &str) {
    let fail = |why: String| with_page(|p| p.data_arrived(name, Err(why)));
    let on_error = Closure::once(move |e: JsValue| fail(format!("{e:?}")));
    let on_response = Closure::once(move |resp: JsValue| {
        let ok = js_sys::Reflect::get(&resp, &"ok".into()).ok().and_then(|v| v.as_bool()).unwrap_or(false);
        let buffer = js_sys::Reflect::get(&resp, &"arrayBuffer".into()).ok().and_then(|f| f.dyn_into::<js_sys::Function>().ok()).and_then(|f| f.call0(&resp).ok());
        let Some(promise) = buffer.filter(|_| ok).and_then(|p| p.dyn_into::<js_sys::Promise>().ok()) else {
            let status = js_sys::Reflect::get(&resp, &"status".into()).ok().and_then(|v| v.as_f64()).unwrap_or(0.0);
            return with_page(|p| p.data_arrived(name, Err(format!("the server answered {status}"))));
        };
        let on_bytes = Closure::once(move |buf: JsValue| {
            let bytes = js_sys::Uint8Array::new(&buf).to_vec();
            with_page(|p| p.data_arrived(name, Ok(bytes)));
        });
        let _ = promise.then(&on_bytes);
        on_bytes.forget();
    });
    let _ = dom::window().fetch_with_str(url).then(&on_response).catch(&on_error);
    on_response.forget();
    on_error.forget();
}

pub(crate) fn signed(v: f64) -> String {
    if !v.is_finite() {
        "diverged".into()
    } else {
        format!("{v:+.2}")
    }
}

/// Hand the browser a file to save, through a temporary link.
pub(crate) fn download(name: &str, mime: &str, text: &str) {
    let href = format!("data:{mime};charset=utf-8,{}", String::from(js_sys::encode_uri_component(text)));
    let Ok(a) = dom::document().create_element("a") else { return };
    let _ = a.set_attribute("href", &href);
    let _ = a.set_attribute("download", name);
    if let Ok(a) = a.dyn_into::<HtmlElement>() {
        a.click();
    }
}

/// Printing (and so "Save as PDF") always uses the light palette, whatever the screen shows.
pub(crate) fn set_print_theme(on: bool) {
    if let Some(root) = dom::document().document_element() {
        let _ = if on { root.set_attribute("data-theme", "light") } else { root.remove_attribute("data-theme") };
    }
}

pub(crate) fn set_cursor(id: &str, cursor: &str) {
    if let Some(el) = dom::by_id(id).and_then(|e| e.dyn_into::<HtmlElement>().ok()) {
        let _ = el.style().set_property("cursor", cursor);
    }
}

pub(crate) fn set_dragging(id: &str, on: bool) {
    if let Some(el) = dom::by_id(id) {
        let _ = el.class_list().toggle_with_force("dragging", on);
    }
}

// -------------------------------------------------------------------- wiring

/// Where a pointer event is, in the canvas's own pixels. Measured from the canvas's box rather
/// than read from `offsetX`, which browsers get wrong for events on a scaled or zoomed page.
fn local(canvas: &Element, e: &MouseEvent) -> (f64, f64) {
    let r = canvas.get_bounding_client_rect();
    let (w, h) = (canvas.client_width() as f64, canvas.client_height() as f64);
    // The box can be scaled by a page zoom; the drawing code works in unscaled pixels.
    let (sx, sy) = (if r.width() > 0.0 { w / r.width() } else { 1.0 }, if r.height() > 0.0 { h / r.height() } else { 1.0 });
    ((e.client_x() as f64 - r.left()) * sx, (e.client_y() as f64 - r.top()) * sy)
}

fn wire_canvas(id: &'static str, wheel: bool) {
    let Some(el) = dom::by_id(id) else { return };
    for kind in ["pointerdown", "pointermove", "pointerup", "pointercancel", "pointerleave", "dblclick"] {
        let owner = el.clone();
        dom::on(el.as_ref(), kind, true, move |e: Event| {
            let m: MouseEvent = e.unchecked_into();
            if kind == "pointerdown" {
                // Keep receiving the pointer while it is dragged outside the canvas.
                let _ = owner.set_pointer_capture(m.unchecked_ref::<PointerEvent>().pointer_id());
            }
            let (x, y) = local(&owner, &m);
            with_page(|p| p.pointer(id, kind, x, y));
        });
    }
    if !wheel {
        return; // nothing to zoom there, so the wheel keeps scrolling the page
    }
    let owner = el.clone();
    dom::on(el.as_ref(), "wheel", false, move |e: Event| {
        e.prevent_default();
        let w: WheelEvent = e.unchecked_into();
        let ((x, y), delta) = (local(&owner, &w), w.delta_y());
        with_page(|p| p.wheel(id, x, y, delta));
    });
}

fn acting_element(e: &Event) -> Option<Element> {
    let target: Element = e.target()?.dyn_into().ok()?;
    target.closest("[data-act]").ok().flatten()
}

fn wire(canvases: &'static [(&'static str, bool)]) {
    let doc = dom::document();
    dom::on(doc.as_ref(), "click", true, |e: Event| {
        let Some(el) = acting_element(&e) else { return };
        if el.dyn_ref::<HtmlInputElement>().is_some() || el.dyn_ref::<HtmlSelectElement>().is_some() {
            return; // sliders and menus report through "input"
        }
        let act = el.get_attribute("data-act").unwrap_or_default();
        let arg = el.get_attribute("data-arg").unwrap_or_default();
        if act == "box" {
            ui::open_box(&arg);
        }
        with_page(|p| p.click(&act, &arg));
    });
    dom::on(doc.as_ref(), "input", true, |e: Event| {
        let Some(el) = acting_element(&e) else { return };
        let value = match (el.dyn_ref::<HtmlInputElement>(), el.dyn_ref::<HtmlSelectElement>()) {
            (Some(input), _) => input.value(),
            (_, Some(select)) => select.value(),
            _ => return,
        };
        let act = el.get_attribute("data-act").unwrap_or_default();
        with_page(|p| p.input(&act, &value));
    });
    // Not passive: Space must be cancelled, or the page would scroll as well.
    dom::on(doc.as_ref(), "keydown", false, |e: Event| {
        // Space starts and pauses training unless a control has the focus.
        let key = js_sys::Reflect::get(&e, &"key".into()).ok().and_then(|k| k.as_string()).unwrap_or_default();
        let on_control = e.target().and_then(|t| t.dyn_into::<Element>().ok()).map_or(false, |t| {
            matches!(t.tag_name().as_str(), "BUTTON" | "INPUT" | "SELECT" | "TEXTAREA")
        });
        if key == " " && !on_control {
            e.prevent_default();
            with_page(|p| p.click("run", ""));
        }
    });
    let win = dom::window();
    dom::on(win.as_ref(), "resize", true, |_| with_page(|p| p.mark_dirty()));
    dom::on(win.as_ref(), "beforeprint", true, |_| {
        set_print_theme(true);
        with_page(|p| p.before_print());
    });
    dom::on(win.as_ref(), "afterprint", true, |_| {
        set_print_theme(false);
        with_page(|p| p.mark_dirty());
    });
    dom::on(win.as_ref(), "hashchange", true, |e: Event| {
        // The address the change went to, as the event carries it. Reading the address bar here
        // is a race: between the change and this handler the page may have written its own
        // state into the bar (`flush_hash`), and the change would then be read back as nothing new.
        let url = js_sys::Reflect::get(&e, &"newURL".into()).ok().and_then(|u| u.as_string()).unwrap_or_default();
        let hash = match url.find('#') {
            Some(at) => url[at..].to_string(),
            None if url.is_empty() => dom::window().location().hash().unwrap_or_default(),
            None => String::new(),
        };
        with_page(|p| p.load_hash(&hash));
    });
    dom::on(win.as_ref(), "mlqc:wake", true, |_| animate());
    for (id, wheel) in canvases {
        wire_canvas(id, *wheel);
    }
}

thread_local! {
    /// Which frame loop is the live one: see `animate`.
    static LOOP: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Start the frame loop. Called again, it starts a new loop and the old one ends at its next
/// frame. That second call exists for a page the browser is not showing: there the frame the
/// loop is waiting for may never come, and the random-action test (`tests/monkey.js`), which
/// supplies frames of its own, restarts the loop with the event `mlqc:wake`.
fn animate() {
    let me = LOOP.with(|live| {
        live.set(live.get().wrapping_add(1));
        live.get()
    });
    let slot: Rc<RefCell<Option<Closure<dyn FnMut(f64)>>>> = Rc::new(RefCell::new(None));
    let again = slot.clone();
    let request = |cb: &Closure<dyn FnMut(f64)>| {
        let _ = dom::window().request_animation_frame(cb.as_ref().unchecked_ref());
    };
    *slot.borrow_mut() = Some(Closure::wrap(Box::new(move |_time: f64| {
        if LOOP.with(|live| live.get()) != me {
            return; // a newer loop has taken over
        }
        with_page(|p| p.frame());
        if let Some(cb) = again.borrow().as_ref() {
            request(cb);
        }
    }) as Box<dyn FnMut(f64)>));
    if let Some(cb) = slot.borrow().as_ref() {
        request(cb);
    };
}

#[wasm_bindgen(start)]
pub fn start() {
    std::panic::set_hook(Box::new(|info| web_sys::console::error_1(&info.to_string().into())));
    let hash = dom::window().location().hash().unwrap_or_default();
    let which = dom::document().body().and_then(|b| b.get_attribute("data-page")).unwrap_or_default();
    let page: Box<dyn Page> = match which.as_str() {
        "digits" => Box::new(digits::App::new(digits::Kind::Dense, &hash)),
        "conv" => Box::new(digits::App::new(digits::Kind::Conv, &hash)),
        "ising" => Box::new(digits::App::new(digits::Kind::Ising, &hash)),
        _ => {
            let (cfg, ui) = state::from_hash(&hash);
            Box::new(plane::App::new(cfg, ui))
        }
    };
    let canvases = page.canvases();
    PAGE.with(|slot| *slot.borrow_mut() = Some(page));
    with_page(|p| p.start());
    wire(canvases);
    animate();
}
