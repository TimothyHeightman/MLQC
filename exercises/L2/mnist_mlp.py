"""Lecture 2 · Handwritten digits: one output node, or ten?

The last experiment of the lecture, in code. The same network, 784 inputs → 21 sigmoid neurons →
output, is asked the question in two ways:

    one   one output node: the digit as a number. Target = digit / 9, loss = mean squared error.
    ten   ten output nodes: a probability per digit. Softmax, loss = cross-entropy.

What is new compared with `train_mlp.py` (whose forward pass and optimisers are imported, not
rewritten):

    1. the data: 28 × 28 images flattened to 784 numbers between 0 and 1
    2. softmax and cross-entropy                      (slides "Softmax", "Cross-entropy")
    3. accuracy and the confusion matrix              (slide "How to read the result")
    4. the training loop, reporting both sets          (slide "MNIST: handwritten digits")

Run it from the repository root:

    python exercises/L2/mnist_mlp.py                          # ten nodes, 10,000 images, 5 epochs
    python exercises/L2/mnist_mlp.py --output one             # the same network, one node
    python exercises/L2/mnist_mlp.py --images 70000 --epochs 20 --hidden 64     # try to beat 95 %
    python exercises/L2/mnist_mlp.py --all --write            # maintainers: bank the reference files

Like `train_mlp.py`, this file is also the playground's reference: the Rust engine behind the
Digits page is tested against the numbers banked here (`engine/tests/digits.rs`).
"""
import argparse
import pathlib
import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from train_mlp import BETA1, BETA2, FIXTURES, Optimiser, forward, schedule_factor  # noqa: E402  (the pieces written last time)

jax.config.update("jax_enable_x64", True)
DATA = pathlib.Path(__file__).resolve().parents[2] / "dist" / "data"

# %% 1. The data -----------------------------------------------------------------------------
# Raw bytes, one per pixel, 0 (black) to 255 (white). Dividing by 255 puts them between 0 and 1.
def load_mnist(train_files=6):
    """Returns (x_train, labels_train, x_test, labels_test); x has one row of 784 numbers per image."""
    labels = np.fromfile(DATA / "mnist-labels.bin", dtype=np.uint8)
    train = np.concatenate([np.fromfile(DATA / f"mnist-train-{k}.bin", dtype=np.uint8) for k in range(train_files)])
    test = np.fromfile(DATA / "mnist-test.bin", dtype=np.uint8)
    as_inputs = lambda raw: raw.reshape(-1, 784).astype(np.float64) / 255.0
    return as_inputs(train), labels[: train_files * 10000], as_inputs(test), labels[60000:]

def targets(labels, output, classes=10):
    """one: digit / 9 as a single number.  ten: "one-hot", a 1 in the place of the digit."""
    if output == "one":
        return (labels / 9.0).reshape(-1, 1)
    return np.eye(classes)[labels]

# %% 2. Softmax and cross-entropy -----------------------------------------------------------------
# The ten outputs z are turned into probabilities q_k = exp(z_k) / sum_j exp(z_j).
# The loss of one image is -ln q of the true digit: small when the network gave it a high probability.
def log_softmax(z):
    z = z - jnp.max(z, axis=1, keepdims=True)  # subtracting the largest changes nothing and avoids overflow
    return z - jnp.log(jnp.sum(jnp.exp(z), axis=1, keepdims=True))

def losses(out, y, output):
    """The loss of each image of the batch."""
    if output == "one":
        return jnp.sum((out - y) ** 2, axis=1)
    return -jnp.sum(y * log_softmax(out), axis=1)

def batch_loss(params, x, y, hidden, skip, output):
    """Mean loss of a batch, and the outputs it came from."""
    out = forward(params, x, hidden, "linear", skip)
    return jnp.mean(losses(out, y, output)), out

# %% 3. Accuracy and the confusion matrix -----------------------------------------------------------
def predicted_digit(out, output):
    out = np.asarray(out)
    if output == "one":  # the single output, back on the 0-to-9 scale, to the nearest digit
        return np.clip(np.round(out[:, 0] * 9.0), 0, 9).astype(int)
    return np.argmax(out, axis=1)  # the digit with the highest output

def evaluate(params, x, labels, hidden, skip, output, chunk=250, classes=10):
    """(mean loss, accuracy, confusion matrix) on a set of images, 250 at a time."""
    loss_sum, correct, confusion = 0.0, 0, np.zeros((10, 10), dtype=int)
    for start in range(0, len(x), chunk):
        xb, lb = x[start : start + chunk], labels[start : start + chunk]
        out = forward(params, xb, hidden, "linear", skip)
        loss_sum += float(jnp.sum(losses(out, targets(lb, output, classes), output)))
        pred = predicted_digit(out, output)
        correct += int(np.sum(pred == lb))
        np.add.at(confusion, (lb, pred), 1)  # confusion[true digit, predicted digit]
    n = max(len(x), 1)
    return loss_sum / n, correct / n, confusion

# %% 4. The training loop ----------------------------------------------------------------------
def train(case, x, labels, x_test, labels_test, verbose=True):
    """`case` holds the hyperparameters and the starting weights. Returns the weights and, per
    epoch, (training loss, test loss, training accuracy, test accuracy).

    The training numbers of an epoch are averages over its batches, each measured just before its
    step. Entry 0 is the untrained network, measured on everything."""
    hidden, output, skip = case["hidden"], case["output"], case["skip"]
    params = [(W.copy(), b.copy()) for W, b in case["layers"]]
    # From lecture 3 on a case may also set Adam's two memories, a schedule for the learning rate,
    # and a number of classes other than ten.
    classes, schedule = int(case.get("classes", 10)), case.get("schedule", "constant")
    optimiser = Optimiser(case["optimiser"], params, float(case.get("beta1", BETA1)), float(case.get("beta2", BETA2)))
    value_and_grad = jax.jit(jax.value_and_grad(lambda p, xb, yb: batch_loss(p, xb, yb, hidden, skip, output), has_aux=True))

    first = evaluate(params, x, labels, hidden, skip, output, classes=classes)
    test = evaluate(params, x_test, labels_test, hidden, skip, output, classes=classes)
    history = [(first[0], test[0], first[1], test[1])]
    for epoch in range(1, case["epochs"] + 1):
        loss_sum, correct = 0.0, 0
        lr = case["lr"] * schedule_factor(schedule, epoch - 1)  # the rate of this pass
        for start in range(0, len(x), case["batch"]):  # batches in order, one step each
            xb, lb = x[start : start + case["batch"]], labels[start : start + case["batch"]]
            (loss, out), grads = value_and_grad(params, xb, targets(lb, output, classes))
            loss_sum += float(loss) * len(xb)
            correct += int(np.sum(predicted_digit(out, output) == lb))
            params = optimiser.step(params, grads, lr, case["penalty"], case["rate"])
        test = evaluate(params, x_test, labels_test, hidden, skip, output, classes=classes)
        history.append((loss_sum / len(x), test[0], correct / len(x), test[1]))
        if verbose:
            tl, vl, ta, va = history[-1]
            print(f"  epoch {epoch:3d}   loss {tl:.4f} / {vl:.4f}   accuracy {100 * ta:5.1f} % / {100 * va:5.1f} %   (training / test)")
    return params, history, test[2]

# %% Reading a case of the playground's test suite, or making one up -----------------------------------
def read_case(path):
    lines = path.read_text().splitlines()
    case, i = {"layers": []}, 0
    while i < len(lines):
        key, *rest = lines[i].split()
        i += 1
        if key == "layer":
            n_out, n_in = int(rest[1]), int(rest[2])
            W = np.array([[float(v) for v in lines[i + r].split()] for r in range(n_out)]).reshape(n_out, n_in)
            b = np.array([float(v) for v in lines[i + n_out].split()])
            case["layers"].append((W, b))
            i += n_out + 1
        elif key in ("sizes", "train_idx", "test_idx"):
            case[key] = [int(v) for v in rest]
        elif key == "skips":  # pairs "from>to"; kept as, for each layer, the layers that feed it
            pairs = [tuple(int(v) for v in pair.split(">")) for pair in rest]
            case["skip"] = [[i for i, j in pairs if j == l] for l in range(len(case["sizes"]) - 1)]
        elif key in ("lr", "rate"):
            case[key] = float(rest[0])
        elif key in ("batch", "epochs"):
            case[key] = int(rest[0])
        else:
            case[key] = rest[0]
    return case

def fresh_case(args):
    """A case from the command line: Xavier starting weights (variance 2 / (n_in + n_out)), biases 0."""
    rng = np.random.default_rng(args.seed)
    sizes = [784] + args.hidden + [1 if args.output == "one" else 10]
    layers = [(rng.normal(0.0, np.sqrt(2.0 / (a + b)), size=(b, a)), np.zeros(b)) for a, b in zip(sizes[:-1], sizes[1:])]
    n_test = round(args.images / 7)
    return {
        "case": "command line", "sizes": sizes, "hidden": "sigmoid", "output": args.output, "lr": args.lr, "batch": args.batch,
        "penalty": "none", "rate": 0.0, "optimiser": "sgd", "skip": [[] for _ in layers], "epochs": args.epochs, "layers": layers,
        "train_idx": rng.permutation(60000)[: args.images - n_test].tolist(), "test_idx": rng.permutation(10000)[:n_test].tolist(),
    }  # fmt: skip

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output", choices=["one", "ten"], default="ten")
    ap.add_argument("--images", type=int, default=10000, help="images used in all; one seventh is held back as the test set")
    ap.add_argument("--hidden", type=int, nargs="*", default=[21], help="width of each hidden layer")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--case", help="name of a case in engine/tests/fixtures")
    ap.add_argument("--all", action="store_true", help="run every banked digits case")
    ap.add_argument("--write", action="store_true", help="bank the reference file the engine is tested against")
    args = ap.parse_args()

    paths = sorted(FIXTURES.glob("case_digits_*.txt")) if args.all else [FIXTURES / f"case_{args.case}.txt"] if args.case else [None]
    x_all, l_all, xt_all, lt_all = load_mnist(1 if paths[0] is not None else 6)
    for path in paths:
        case = read_case(path) if path else fresh_case(args)
        tr, te = np.array(case["train_idx"]), np.array(case["test_idx"])
        print(f"{case['case']}: {' → '.join(map(str, case['sizes']))}, output '{case['output']}', {len(tr):,} training and {len(te):,} test images")
        params, history, confusion = train(case, x_all[tr], l_all[tr], xt_all[te], lt_all[te])
        if path is None:
            print("confusion matrix on the test images (rows: true digit, columns: predicted digit):")
            print(confusion)
        if args.write and path is not None:
            out = [f"case {case['case']}"]
            out += [f"epoch {e} {tl:.16e} {vl:.16e} {ta:.16e} {va:.16e}" for e, (tl, vl, ta, va) in enumerate(history)]
            flat = np.concatenate([np.concatenate([W.ravel(), b.ravel()]) for W, b in params])
            out.append("params " + " ".join(f"{v:.16e}" for v in flat))
            ref = FIXTURES / f"ref_{case['case']}.txt"
            ref.write_text("\n".join(out) + "\n")
            print(f"  wrote {ref.relative_to(FIXTURES.parents[2])}")
