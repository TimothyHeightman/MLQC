//! Early stopping as the pages show it: the setting, its three controls in the Training box, the
//! note when it has paused a run, and its place in the page's address. The rule itself is the
//! engine's (`mlqc_engine::stop`).

use crate::ui::{group, seg_button};
use mlqc_engine::stop::EarlyStop;

/// The windows on offer, in epochs. The Plane page runs hundreds of epochs a second and needs
/// the long ones; a page that reads thousands of images per epoch needs the short ones.
pub const WINDOWS: [usize; 9] = [3, 5, 10, 20, 50, 100, 200, 500, 1000];
pub const TOLERANCES: [f64; 6] = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05];
const TOLERANCE: f64 = 0.01;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StopSetting {
    pub on: bool,
    pub window: usize,
    pub tolerance: f64,
    /// The window this page starts with: only another one is written into the address.
    usual: usize,
    /// Whether the page starts with early stopping on. It does wherever the watched loss falls
    /// and then flattens.
    usual_on: bool,
}

/// A run that early stopping has paused: after which epoch, and the gain it found.
pub type Stopped = (usize, f64);

impl StopSetting {
    pub fn new(usual: usize) -> StopSetting {
        StopSetting { on: true, window: usual, tolerance: TOLERANCE, usual, usual_on: true }
    }

    pub fn rule(&self) -> Option<EarlyStop> {
        self.on.then_some(EarlyStop { window: self.window, tolerance: self.tolerance })
    }

    /// Keep to what the menus offer, whatever an address asked for.
    pub fn sanitise(&mut self) {
        self.window = *WINDOWS.iter().min_by_key(|w| w.abs_diff(self.window)).expect("the list is not empty");
        let near = |t: &&f64| if self.tolerance.is_finite() { (**t - self.tolerance).abs() } else { (**t - TOLERANCE).abs() };
        self.tolerance = *TOLERANCES.iter().min_by(|a, b| near(a).total_cmp(&near(b))).expect("the list is not empty");
    }

    pub fn hash_parts(&self) -> Vec<String> {
        let mut parts = Vec::new();
        if self.on != self.usual_on {
            parts.push(format!("stop={}", if self.on { "on" } else { "off" }));
        }
        if self.window != self.usual {
            parts.push(format!("stopwin={}", self.window));
        }
        if self.tolerance != TOLERANCE {
            parts.push(format!("stoptol={}", self.tolerance));
        }
        parts
    }

    /// Take a `key=value` of an address if it is one of this setting's.
    pub fn read(&mut self, key: &str, value: &str) {
        match key {
            "stop" => self.on = value != "off",
            "stopwin" => self.window = value.parse().unwrap_or(self.window),
            "stoptol" => self.tolerance = value.parse().unwrap_or(self.tolerance),
            _ => {}
        }
    }

    pub fn read_hash(&mut self, hash: &str) {
        for (key, value) in hash.trim_start_matches('#').split('&').filter_map(|pair| pair.split_once('=')) {
            self.read(key, value);
        }
        self.sanitise();
    }

    /// A click or a menu choice. Returns whether it was one of this setting's.
    pub fn act(&mut self, act: &str, value: &str) -> bool {
        match act {
            "stop" => self.on = value == "on",
            "stopwin" | "stoptol" => {
                self.read(act, value);
                self.sanitise();
            }
            _ => return false,
        }
        true
    }

    /// The fields this adds to a Training box. `held_out` is what the page calls the loss on
    /// data the network does not train on: "test", or "validation" on the Plane page.
    pub fn controls(&self, stopped: Option<Stopped>, held_out: &str) -> String {
        let title = format!(
            "Pause the run when the {held_out} loss has stopped falling: when the median of its last window of values has not come more than the tolerance under its earlier best for a window's worth of epochs"
        );
        let mut html = group("Early stop", &format!(r#"<div class="seg" title="{title}">{}{}</div>"#, seg_button("stop", "on", "On", self.on), seg_button("stop", "off", "Off", !self.on)));
        if self.on {
            let windows: String = WINDOWS.iter().map(|w| format!(r#"<option value="{w}"{}>{w} epochs</option>"#, if *w == self.window { " selected" } else { "" })).collect();
            let tolerances: String = TOLERANCES.iter().map(|t| format!(r#"<option value="{t}"{}>{}</option>"#, if *t == self.tolerance { " selected" } else { "" }, percent(*t))).collect();
            html += &group(
                "Window",
                &format!(r#"<select data-act="stopwin" title="How many epochs of the {held_out} loss the median is taken over, and how many it is given to improve. Longer for a noisy curve or one with a plateau; shorter if the stop comes long after the loss has turned up">{windows}</select>"#),
            );
            html += &group("Tolerance", &format!(r#"<select data-act="stoptol" title="An improvement smaller than this, relative to the loss, does not count">{tolerances}</select>"#));
        }
        if let Some(note) = stopped.map(|s| self.note(s, held_out)) {
            html += &crate::ui::pinned(&format!(
                r#"<div class="cost stopped" role="status">{note} <b>Run</b> carries on with the rule watching afresh from this epoch. <button class="mini" data-act="continue" title="Switch early stopping off and carry on from here">Continue without it</button></div>"#
            ));
        }
        html
    }

    fn note(&self, (epoch, gain): Stopped, held_out: &str) -> String {
        // Two decimals: a gain of 0.96% against a tolerance of 1% must not read as "1.0%".
        let found = if gain <= 0.0 {
            format!("did not come under its earlier best (it stayed {:.2}% above)", (gain * 100.0).abs())
        } else {
            format!("came only {:.2}% under its earlier best", gain * 100.0)
        };
        format!("Stopped early after epoch {epoch}: over the last {} epochs the smoothed {held_out} loss {found}, and less than {} does not count.", self.window, percent(self.tolerance))
    }
}

fn percent(fraction: f64) -> String {
    let p = fraction * 100.0;
    if p != 0.0 && p.abs() < 0.095 {
        format!("{p:.2}%")
    } else if p.abs() < 9.95 {
        format!("{p:.1}%")
    } else {
        format!("{p:.0}%")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_address_round_trips_and_hostile_values_are_tamed() {
        let mut s = StopSetting::new(10);
        assert!(s.hash_parts().is_empty(), "the usual setting adds nothing to the address");
        assert!(s.act("stop", "off") && s.act("stopwin", "200") && s.act("stoptol", "0.005") && !s.act("lr", "1"));
        let hash = format!("#lecture=3&{}", s.hash_parts().join("&"));
        let mut back = StopSetting::new(10);
        back.read_hash(&hash);
        assert_eq!(back, s);
        for junk in ["stop=&stopwin=-1&stoptol=NaN", "stopwin=99999999999999999999&stoptol=1e999", "stopwin=é&stoptol=-3&stop=on", "stoptol=inf&stopwin=0", "stop=off&stop=on&stopwin=7"] {
            let mut t = StopSetting::new(200);
            t.read_hash(junk);
            assert!(WINDOWS.contains(&t.window) && TOLERANCES.contains(&t.tolerance), "{junk}: {t:?}");
            let mut again = StopSetting::new(200);
            again.read_hash(&t.hash_parts().join("&"));
            assert_eq!(again, t, "{junk}");
        }
        // The note names what was found, also when the loss rose.
        let on = StopSetting::new(10);
        assert!(on.controls(Some((23, 0.004)), "test").contains("came only 0.40% under"));
        assert!(on.controls(Some((23, -0.02)), "validation").contains("stayed 2.00% above"));
        assert!(on.controls(None, "test").contains("stopwin") && !s.controls(None, "test").contains("stopwin"));
    }
}
