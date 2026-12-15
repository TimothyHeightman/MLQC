"""Lecture 3 · A convolutional network on the digits.

The network of the Convolution page, written out:

    image 1 x 28 x 28
      -> up to two blocks:  convolution -> activation -> pooling
      -> flatten -> an optional dense layer (with dropout) -> ten outputs -> softmax, cross-entropy

What is new compared with lecture 2 (whose optimisers, data loader and softmax are imported):

    1. convolution: a small window slides over the image     (slides "Convolution", "Count the dials again")
    2. pooling: keep the largest (or the mean) of each 2 x 2   (slide "Pooling")
    3. dropout: switch off random units while training         (slide "Dropout")
    4. skip connections between blocks whose outputs have the same shape

Run it from the repository root:

    python exercises/L3/cnn.py                               # 6 @ 5x5, pool, 16 @ 5x5, pool, dense 32
    python exercises/L3/cnn.py --images 10000 --epochs 5
    python exercises/L3/cnn.py --all --write                 # maintainers: bank the reference files

It is also the playground's reference: the Rust engine behind the Convolution page is tested
against the numbers banked here (`engine/tests/cnn.rs`).
"""
import argparse
import pathlib
import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "L2"))
from mnist_mlp import load_mnist, log_softmax  # noqa: E402
from train_mlp import ACTIVATION, BETA1, BETA2, FIXTURES, Optimiser, schedule_factor  # noqa: E402

jax.config.update("jax_enable_x64", True)

# %% 1. Convolution ----------------------------------------------------------------------------
# x: images, shape (batch, channels, height, width).  G: windows, shape (maps, channels, k, k).
#   z[f, i, j] = b[f] + sum over c, m, n of  G[f, c, m, n] * x[c, i*stride + m - pad, j*stride + n - pad]
# The same G is used at every position (i, j): that is weight sharing.
def convolve(x, G, b, stride, pad):
    z = jax.lax.conv_general_dilated(
        x, G, window_strides=(stride, stride), padding=[pad, pad], dimension_numbers=("NCHW", "OIHW", "NCHW")
    )
    return z + b[None, :, None, None]

# %% 2. Pooling -----------------------------------------------------------------------------------
# Cut each map into 2 x 2 squares and keep one number per square: halves the height and the width.
def pool(a, kind):
    n, c, h, w = a.shape
    squares = a[:, :, : h // 2 * 2, : w // 2 * 2].reshape(n, c, h // 2, 2, w // 2, 2)
    return squares.max(axis=(3, 5)) if kind == "max" else squares.mean(axis=(3, 5))

# %% 3. Dropout ---------------------------------------------------------------------------------
# During a training step each unit is switched off with probability p, and the others are scaled
# by 1 / (1 - p) so that the expected input of the next layer is unchanged. When the network is
# used, nothing is dropped.
# Which units are dropped is decided by a counter-based generator (the same arithmetic as the
# engine's `dropout_uniform`), so both sides drop the same units.
MASK64 = (1 << 64) - 1

def dropout_uniform(seed, step, row, unit):
    index = ((((step * 65536 + row) & MASK64) * 65536) + unit) & MASK64
    z = ((seed ^ index) + 0x9E3779B97F4A7C15) & MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return ((z ^ (z >> 31)) >> 11) / 2.0**53

def dropout_mask(p, seed, step, rows, units):
    keep = np.array([[dropout_uniform(seed, step, r, u) >= p for u in range(units)] for r in range(rows)])
    return keep / (1.0 - p)

# %% 4. The network ----------------------------------------------------------------------------
def forward(params, x, case, mask=None):
    """x: (batch, 784). Returns the ten outputs of each image, before the softmax.
    (A case may name another side for the image and another number of classes: `ising.py` does.)"""
    act = ACTIVATION[case["activation"]]
    side = int(case.get("side", 28))
    a, outputs = x.reshape(-1, 1, side, side), []
    for i, block in enumerate(case["blocks"]):
        G, b = params[i]
        a = act(convolve(a, G, b, block["stride"], block["pad"]))
        if block["pool"] != "none":
            a = pool(a, block["pool"])
        for earlier in case["skip"][i]:  # a skip connection adds an earlier block's output
            a = a + outputs[earlier]
        outputs.append(a)
    h = a.reshape(a.shape[0], -1)  # flatten: maps, rows, columns in that order
    if case["dense"] > 0:
        W, b = params[len(case["blocks"])]
        h = act(h @ W.T + b)
    if mask is not None:
        h = h * mask
    W, b = params[-1]
    return h @ W.T + b

def batch_loss(params, x, y, case, mask):
    """Mean cross-entropy of a batch, and the outputs it came from. y is one-hot."""
    out = forward(params, x, case, mask)
    return jnp.mean(-jnp.sum(y * log_softmax(out), axis=1)), out

def evaluate(params, x, labels, case, chunk=250):
    """(mean loss, accuracy) on a set of images, 250 at a time, with nothing dropped."""
    loss_sum, correct = 0.0, 0
    for start in range(0, len(x), chunk):
        xb, lb = x[start : start + chunk], labels[start : start + chunk]
        out = forward(params, xb, case)
        loss_sum += float(jnp.sum(-jnp.sum(np.eye(int(case.get("classes", 10)))[lb] * log_softmax(out), axis=1)))
        correct += int(np.sum(np.argmax(np.asarray(out), axis=1) == lb))
    n = max(len(x), 1)
    return loss_sum / n, correct / n

# %% 5. The training loop -----------------------------------------------------------------------
def train(case, x, labels, x_test, labels_test, verbose=True):
    params = [(W.copy(), b.copy()) for W, b in case["layers"]]
    classes, schedule = int(case.get("classes", 10)), case.get("schedule", "constant")
    optimiser = Optimiser(case["optimiser"], params, float(case.get("beta1", BETA1)), float(case.get("beta2", BETA2)))
    value_and_grad = jax.jit(jax.value_and_grad(lambda p, xb, yb, m: batch_loss(p, xb, yb, case, m), has_aux=True))
    units = case["layers"][-1][0].shape[1]  # what the output layer reads: the units dropout acts on

    first, test = evaluate(params, x, labels, case), evaluate(params, x_test, labels_test, case)
    history = [(first[0], test[0], first[1], test[1])]
    step = 0
    for epoch in range(1, case["epochs"] + 1):
        loss_sum, correct = 0.0, 0
        lr = case["lr"] * schedule_factor(schedule, epoch - 1)  # the rate of this pass
        for start in range(0, len(x), case["batch"]):
            xb, lb = x[start : start + case["batch"]], labels[start : start + case["batch"]]
            mask = dropout_mask(case["dropout"], case["seed"], step, len(xb), units) if case["dropout"] > 0 else np.ones((len(xb), units))
            (loss, out), grads = value_and_grad(params, xb, np.eye(classes)[lb], mask)
            loss_sum += float(loss) * len(xb)
            correct += int(np.sum(np.argmax(np.asarray(out), axis=1) == lb))
            params = optimiser.step(params, grads, lr, case["penalty"], case["rate"])
            step += 1
        test = evaluate(params, x_test, labels_test, case)
        history.append((loss_sum / len(x), test[0], correct / len(x), test[1]))
        if verbose:
            tl, vl, ta, va = history[-1]
            print(f"  epoch {epoch:3d}   loss {tl:.4f} / {vl:.4f}   accuracy {100 * ta:5.1f} % / {100 * va:5.1f} %   (training / test)")
    return params, history

# %% Reading a case of the playground's test suite, or making one up -----------------------------------
def shapes(blocks, dense, side=28, classes=10):
    """Shape of each layer's weights, in order: the blocks, the dense layer if any, the outputs."""
    out, channels, size = [], 1, side
    for b in blocks:
        out.append((b["filters"], channels, b["window"], b["window"]))
        channels, size = b["filters"], b["conv"] // 2 if b["pool"] != "none" else b["conv"]
    flat = channels * size * size
    return out + ([(dense, flat), (classes, dense)] if dense > 0 else [(classes, flat)])

def read_case(path):
    lines = path.read_text().splitlines()
    case, raw, i = {"blocks": []}, [], 0
    while i < len(lines):
        key, *rest = lines[i].split()
        i += 1
        if key == "block":  # filters window stride pool pad-before pad-after size-of-the-convolved-map
            f, k, s, kind, before, after, conv = rest
            case["blocks"].append({"filters": int(f), "window": int(k), "stride": int(s), "pool": kind, "pad": (int(before), int(after)), "conv": int(conv)})
        elif key == "layer":  # one line of weights, one line of biases
            raw.append((np.array(lines[i].split(), dtype=float), np.array(lines[i + 1].split(), dtype=float)))
            i += 2
        elif key in ("train_idx", "test_idx"):
            case[key] = [int(v) for v in rest]
        elif key == "skips":
            case["skips"] = [tuple(int(v) for v in pair.split(">")) for pair in rest]
        elif key in ("lr", "rate", "dropout"):
            case[key] = float(rest[0])
        elif key in ("batch", "epochs", "dense", "seed"):
            case[key] = int(rest[0])
        else:  # case, activation, penalty, optimiser
            case[key] = rest[0]
    case["skip"] = [[a for a, b in case["skips"] if b == j] for j in range(len(case["blocks"]))]
    sizes = shapes(case["blocks"], case["dense"], int(case.get("side", 28)), int(case.get("classes", 10)))
    case["layers"] = [(W.reshape(shape), b) for (W, b), shape in zip(raw, sizes)]
    return case

def fresh_case(args):
    """The default network of the page, with He starting weights: variance 2 / (inputs of a unit)."""
    rng = np.random.default_rng(args.seed)
    blocks = [
        {"filters": 6, "window": 5, "stride": 1, "pool": "max", "pad": (0, 0), "conv": 24},
        {"filters": 16, "window": 5, "stride": 1, "pool": "max", "pad": (0, 0), "conv": 8},
    ]
    layers = [(rng.normal(0.0, np.sqrt(2.0 / np.prod(s[1:])), size=s), np.zeros(s[0])) for s in shapes(blocks, 32)]
    n_test = round(args.images / 7)
    return {
        "case": "command line", "blocks": blocks, "dense": 32, "activation": "relu", "lr": args.lr, "batch": args.batch,
        "penalty": "none", "rate": 0.0, "optimiser": "adam", "dropout": args.dropout, "seed": args.seed, "skip": [[], []],
        "epochs": args.epochs, "layers": layers,
        "train_idx": rng.permutation(60000)[: args.images - n_test].tolist(), "test_idx": rng.permutation(10000)[:n_test].tolist(),
    }  # fmt: skip

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--images", type=int, default=3500, help="images used in all; one seventh is held back as the test set")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=0.003)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--case", help="name of a case in engine/tests/fixtures")
    ap.add_argument("--all", action="store_true", help="run every banked convolution case")
    ap.add_argument("--write", action="store_true", help="bank the reference file the engine is tested against")
    args = ap.parse_args()

    paths = sorted(FIXTURES.glob("case_cnn_*.txt")) if args.all else [FIXTURES / f"case_{args.case}.txt"] if args.case else [None]
    x_all, l_all, xt_all, lt_all = load_mnist(1 if paths[0] is not None else 6)
    for path in paths:
        case = read_case(path) if path else fresh_case(args)
        tr, te = np.array(case["train_idx"]), np.array(case["test_idx"])
        described = ", ".join(f"{b['filters']} @ {b['window']}x{b['window']}" + ("" if b["pool"] == "none" else f" + {b['pool']} pool") for b in case["blocks"])
        print(f"{case['case']}: {described or 'no convolution'}, dense {case['dense']}, {len(tr):,} training and {len(te):,} test images")
        params, history = train(case, x_all[tr], l_all[tr], xt_all[te], lt_all[te])
        if args.write and path is not None:
            out = [f"case {case['case']}"]
            out += [f"epoch {e} {tl:.16e} {vl:.16e} {ta:.16e} {va:.16e}" for e, (tl, vl, ta, va) in enumerate(history)]
            flat = np.concatenate([np.concatenate([np.asarray(W).ravel(), np.asarray(b).ravel()]) for W, b in params])
            out.append("params " + " ".join(f"{v:.16e}" for v in flat))
            ref = FIXTURES / f"ref_{case['case']}.txt"
            ref.write_text("\n".join(out) + "\n")
            print(f"  wrote {ref.relative_to(FIXTURES.parents[2])}")
