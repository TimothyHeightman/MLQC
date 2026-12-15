//! The few browser calls the interface needs, in one place.

use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use web_sys::{Document, Element, Event, EventTarget, HtmlElement, Window};

pub fn window() -> Window {
    web_sys::window().expect("no window")
}

pub fn document() -> Document {
    window().document().expect("no document")
}

pub fn by_id(id: &str) -> Option<Element> {
    document().get_element_by_id(id)
}

thread_local! {
    /// What each element was last given, so that an unchanged read-out is left alone.
    static LAST_HTML: std::cell::RefCell<std::collections::HashMap<String, String>> = std::cell::RefCell::new(std::collections::HashMap::new());
}

/// Replace an element's contents, unless they are already exactly this.
///
/// Rewriting a container destroys its buttons and makes new ones. A press that starts on the
/// old button and ends on the new one is not a click, so a container that is rewritten many
/// times a second cannot be clicked at all. Anything holding buttons must therefore be written
/// only when a setting changes, never from the training loop; this check is the second line of
/// defence.
pub fn set_html(id: &str, html: &str) {
    let unchanged = LAST_HTML.with(|m| m.borrow().get(id).is_some_and(|old| old == html));
    if unchanged {
        return;
    }
    if let Some(e) = by_id(id) {
        e.set_inner_html(html);
        LAST_HTML.with(|m| m.borrow_mut().insert(id.to_string(), html.to_string()));
    }
}

/// Forget what an element was last given: its contents were changed by the user (a slider
/// moved, a menu chosen), so the next `set_html` must write even if the text is the same.
/// Whether a slider, a number field or a menu inside element `id` has the focus: rewriting the
/// element now would take it from under the student's hand.
pub fn busy(id: &str) -> bool {
    let (Some(host), Some(active)) = (by_id(id), document().active_element()) else { return false };
    matches!(active.tag_name().as_str(), "INPUT" | "SELECT") && host.contains(Some(&active))
}

pub fn forget(id: &str) {
    // The control panel is written in three parts (`ui::show_controls`): forget them with it.
    if id == "controls" {
        for part in ["controls-bar", "controls-pins", "controls-box"] {
            LAST_HTML.with(|m| m.borrow_mut().remove(part));
        }
    }
    LAST_HTML.with(|m| m.borrow_mut().remove(id));
}

pub fn set_text(id: &str, text: &str) {
    if let Some(e) = by_id(id) {
        e.set_text_content(Some(text));
    }
}

/// Attach a listener for the life of the page. `passive: false` is needed to cancel scrolling.
pub fn on(target: &EventTarget, kind: &str, passive: bool, f: impl FnMut(Event) + 'static) {
    let cb = Closure::wrap(Box::new(f) as Box<dyn FnMut(Event)>);
    let opts = web_sys::AddEventListenerOptions::new();
    opts.set_passive(passive);
    target
        .add_event_listener_with_callback_and_add_event_listener_options(kind, cb.as_ref().unchecked_ref(), &opts)
        .expect("cannot attach a listener");
    cb.forget();
}

/// Show a tooltip inside its plot at (x, y) in the plot's own pixels, or hide it.
pub fn tip(id: &str, content: Option<(&str, f64, f64)>, host_width: f64) {
    let Some(el) = by_id(id).and_then(|e| e.dyn_into::<HtmlElement>().ok()) else { return };
    match content {
        None => el.set_hidden(true),
        Some((html, x, y)) => {
            el.set_inner_html(html);
            el.set_hidden(false);
            let width = el.offset_width() as f64;
            let left = if x + 14.0 + width > host_width { (x - 14.0 - width).max(4.0) } else { x + 14.0 };
            let style = el.style();
            let _ = style.set_property("left", &format!("{left:.0}px"));
            let _ = style.set_property("top", &format!("{:.0}px", y + 14.0));
        }
    }
}

/// Minimal escaping for text placed into HTML.
pub fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}
