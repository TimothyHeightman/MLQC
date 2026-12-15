"""Lecture 3 · Early stopping: pause a run whose test loss has stopped falling.

Training loss keeps falling for as long as you train. Test loss does not: it flattens, and when
the network starts to fit the noise of its training set it rises again. Early stopping watches
the test loss and stops there. The rule the playground uses has two steps and two dials.

    1. Smooth.   One test loss arrives per epoch and it is noisy. Take the median of the last
                 `window` values: s[e] = median(loss[e - window + 1 : e + 1]).
    2. Compare.  The lowest smoothed loss of the last `window` epochs against the lowest before
                 them. gain = 1 - recent / before. Stop when gain < tolerance.

`window` is in epochs and does both jobs: how many values the median is taken over, and how long
the loss is given to improve. `tolerance` is the smallest relative improvement that counts (0.01 is 1%).

Run it from the repository root:

    python exercises/L3/early_stop.py                  # the rule on a noisy curve, epoch by epoch
    python exercises/L3/early_stop.py --window 20 --tolerance 0.005
    python exercises/L3/early_stop.py --compare        # this rule against three simpler ones
    python exercises/L3/early_stop.py --write          # maintainers: bank the reference file

Things to try. Halve the window: where does it stop now, and was the curve still falling? Raise
the noise: how long a window do you need before the stop is believable? It is also the
playground's reference: the Rust engine is tested against the numbers banked here
(`engine/tests/stop.rs`).
"""
import argparse
import pathlib

import numpy as np

FIXTURES = pathlib.Path(__file__).resolve().parents[2] / "engine" / "tests" / "fixtures"

def smoothed(losses, window):
    """At each epoch the median of the last `window` losses (of as many as there are, at the start)."""
    return np.array([np.median(losses[max(0, e - window + 1) : e + 1]) for e in range(len(losses))])

def gain(losses, window):
    """How far the lowest smoothed loss of the last `window` epochs is under the lowest before
    them, as a fraction of the latter. None until there are more than `window` values."""
    if len(losses) <= window:
        return None
    if not np.all(np.isfinite(losses)):  # a loss has overflowed: no verdict for the rest of the run
        return float("nan")
    s = smoothed(losses, window)
    before, recent = s[:-window].min(), s[-window:].min()
    if before == 0.0:  # a loss that has reached zero and stays there has stopped improving
        return 0.0 if recent >= 0.0 else float("inf")
    return (before - recent) / abs(before)

def stop_epoch(losses, window, tolerance):
    """The first epoch after which the rule stops the run, or None. losses[0] is the untrained network."""
    for epoch in range(len(losses)):
        g = gain(losses[: epoch + 1], window)
        if g is not None and g < tolerance:
            return epoch
    return None

# %% Why this rule and not a simpler one ------------------------------------------------------
def line_fit_stops(losses, window, tolerance):
    """Fit a straight line to the last `window` losses; stop when the line falls by less than
    `tolerance` (as a fraction of their mean) from one end of the window to the other."""
    if len(losses) < window:
        return False
    y = np.asarray(losses[-window:])
    x = np.arange(window) - (window - 1) / 2
    slope = (x * y).sum() / (x * x).sum()
    return -slope * (window - 1) / y.mean() < tolerance

def patience_stops(losses, window, tolerance, smooth=lambda losses, window: np.asarray(losses)):
    """The rule of most libraries: stop when the lowest loss of the last `window` epochs is not
    `tolerance` under the lowest before them. `smooth` is applied to the losses first."""
    if len(losses) <= window:
        return False
    s = smooth(losses, window)
    before, recent = s[:-window].min(), s[-window:].min()
    return (before - recent) / abs(before) < tolerance

def moving_average(losses, window):
    """An exponential moving average, started at the first loss: s[e] = s[e-1] + a (loss[e] - s[e-1])."""
    a, out = 2.0 / (window + 1.0), [losses[0]]
    for loss in losses[1:]:
        out.append(out[-1] + a * (loss - out[-1]))
    return np.array(out)

RULES = {
    "line fit": line_fit_stops,
    "patience": patience_stops,
    "patience, moving average": lambda h, w, t: patience_stops(h, w, t, moving_average),
    "patience, median (ours)": lambda h, w, t: patience_stops(h, w, t, smoothed),
}

def first_stop(rule, losses, window, tolerance):
    return next((e for e in range(1, len(losses)) if rule(list(losses[: e + 1]), window, tolerance)), None)

def compare(curves=300, epochs=400, tolerance=0.01):
    """Two questions, each asked of noisy copies of a curve whose noise-free shape is known.
    One curve is one sample; ± is the standard error over the curves."""
    rng = np.random.default_rng(0)
    e = np.arange(epochs)
    header = f"{'':<30}{'window':>7}" + "".join(f"{name:>27}" for name in RULES)

    # 1. Does the rule stop a run that is still learning? The loss falls as 0.1 + exp(-epoch / T),
    #    with 2% noise and now and then a bad epoch. A stop is FALSE when the noise-free curve
    #    fell by at least twice the tolerance over the window before it.
    print(f"1. false stops, percent of {curves} curves; tolerance {100 * tolerance:g}%\n{header}")
    for time, window in [(8, 10), (30, 10), (30, 20), (30, 40)]:
        clean = 0.1 + np.exp(-e / time)
        fell = np.array([(clean[max(i - window, 0)] - clean[i]) / clean[max(i - window, 0)] for i in e])
        false = dict.fromkeys(RULES, 0)
        for _ in range(curves):
            noisy = clean * (1 + 0.02 * rng.standard_normal(epochs)) * (1 + (rng.random(epochs) < 0.03) * rng.uniform(0.05, 0.3, epochs))
            for name, rule in RULES.items():
                stop = first_stop(rule, noisy, window, tolerance)
                false[name] += stop is not None and fell[stop] >= 2 * tolerance
        cells = "".join(f"{100 * (p := false[name] / curves):>20.1f} ± {100 * (p * (1 - p) / curves) ** 0.5:<4.1f}" for name in RULES)
        print(f"{f'falls with T = {time}':<30}{window:>7}{cells}")

    # 2. How late is the stop when the network overfits? The loss drops from 2.3 (an untrained
    #    network on ten classes) to 0.08 within two epochs, is lowest at epoch 5 and then rises by
    #    3% per epoch; 5% noise. Epochs from the lowest point to the stop.
    print(f"\n2. epochs between the lowest test loss and the stop, on a curve that overfits\n{header}")
    clean = np.where(e < 5, 0.08 + 2.22 * np.exp(-2.0 * e), 0.08 * 1.03 ** (e - 5.0))
    for window in (5, 10, 20):
        late = {name: [] for name in RULES}
        for _ in range(curves):
            noisy = clean * (1 + 0.05 * rng.standard_normal(epochs))
            for name, rule in RULES.items():
                stop = first_stop(rule, noisy, window, tolerance)
                if stop is not None:
                    late[name].append(stop - 5)
        cells = "".join(f"{np.mean(late[name]):>20.1f} ± {np.std(late[name], ddof=1) / len(late[name]) ** 0.5:<4.1f}" for name in RULES)
        print(f"{'falls fast, then overfits':<30}{window:>7}{cells}")

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--tolerance", type=float, default=0.01)
    ap.add_argument("--noise", type=float, default=0.02, help="relative noise of the example curve")
    ap.add_argument("--compare", action="store_true", help="count false stops of this rule and of two simpler ones on synthetic curves")
    ap.add_argument("--write", action="store_true", help="bank the reference file the engine is tested against")
    args = ap.parse_args()

    if args.compare:
        compare()
        return

    if args.write:
        lines = []
        for line in (FIXTURES / "case_stop_curves.txt").read_text().splitlines():
            if not line.startswith("curve "):
                continue
            _, window, tolerance, *values = line.split()
            window, tolerance, losses = int(window), float(tolerance), [float(v) for v in values]
            gains = [gain(losses[: e + 1], window) for e in range(len(losses))]
            stop = stop_epoch(losses, window, tolerance)
            lines.append(f"stop {-1 if stop is None else stop}")
            lines.append("gains " + " ".join("none" if g is None else repr(float(g)) for g in gains))
        path = FIXTURES / "ref_stop_curves.txt"
        path.write_text("\n".join(lines) + "\n")
        print(f"wrote {path.relative_to(FIXTURES.parents[2])}")
        return

    # A test loss that decays to a floor, with noise.
    rng = np.random.default_rng(0)
    epochs = np.arange(200)
    losses = (0.1 + np.exp(-epochs / 25.0)) * (1 + args.noise * rng.standard_normal(len(epochs)))
    stop = stop_epoch(losses, args.window, args.tolerance)
    print(f"window {args.window} epochs, tolerance {100 * args.tolerance:g}%")
    for e in range(0, len(epochs), 10):
        g = gain(losses[: e + 1], args.window)
        print(f"  epoch {e:3d}   test loss {losses[e]:.4f}   gain {'  n/a' if g is None else f'{100 * g:5.2f}%'}")
    print("never stops in 200 epochs" if stop is None else f"stops after epoch {stop}, at a test loss of {losses[stop]:.4f}; the floor of the curve is 0.1")

if __name__ == "__main__":
    main()
