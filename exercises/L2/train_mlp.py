"""Lecture 2 · Train a small network, and check every number against JAX.

This file does by hand what the playground does when you press Run:

    1. read a problem: data, a network with its starting weights, the hyperparameters
    2. forward pass                      (slide "A layer")
    3. loss                              (slide "Mean squared error")
    4. backpropagation                   (slide "Backpropagation by hand")
    5. the update: gradient descent      (slide "Gradient descent"), Adam and AdamW (lecture 3),
       with the L1 / L2 penalty          (lecture 3, "Penalise large weights")
    6. the training loop                 (slide "The training loop")

Lecture 3 adds two things that are already here, switched off in the default case: skip
connections (the output of an earlier hidden layer is added to the output of a later one of the
same width) and the optimisers Adam and AdamW.

Step 4 is written twice: once with the chain rule in NumPy, once by asking JAX for the gradient.
The script prints how far apart the two are. They should agree to about 1e-16.

It is also the playground's reference. The Rust engine behind the site trains the same networks
on the same data; its test suite compares its losses, epoch by epoch, with the ones banked by this
file (`engine/tests/reference.rs`). If the two ever disagree, one of them is wrong.

Run it from the repository root:

    python exercises/L2/train_mlp.py                    # the default case, losses printed
    python exercises/L2/train_mlp.py --case xor_relu_l2
    python exercises/L2/train_mlp.py --all --write      # maintainers: bank the reference files
"""
import argparse
import pathlib

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)  # double precision, like the engine

FIXTURES = pathlib.Path(__file__).resolve().parents[2] / "engine" / "tests" / "fixtures"

# %% 1. Read a problem ---------------------------------------------------------------------------
def read_case(path):
    """A case file lists hyperparameters, two data blocks and the starting weights of each layer."""
    lines = path.read_text().splitlines()
    case, i = {"layers": []}, 0
    numbers = lambda line: [float(v) for v in line.split()]
    while i < len(lines):
        key, *rest = lines[i].split()
        i += 1
        if key in ("train", "test"):  # n rows of: features..., label
            n, d = int(rest[0]), int(rest[1])
            block = np.array([numbers(lines[i + r]) for r in range(n)]).reshape(n, d + 1)
            case[key] = (block[:, :d], block[:, d:])
            i += n
        elif key == "layer":  # n_out rows of weights, then one row of biases
            n_out, n_in = int(rest[1]), int(rest[2])
            W = np.array([numbers(lines[i + r]) for r in range(n_out)]).reshape(n_out, n_in)
            b = np.array(numbers(lines[i + n_out]))
            case["layers"].append((W, b))
            i += n_out + 1
        elif key == "sizes":
            case[key] = [int(v) for v in rest]
        elif key == "skips":  # pairs "from>to" of layer positions; kept as, for each layer, the layers that feed it
            pairs = [tuple(int(v) for v in pair.split(">")) for pair in rest]
            case["skip"] = [[i for i, j in pairs if j == l] for l in range(len(case["sizes"]) - 1)]
        elif key in ("lr", "rate"):
            case[key] = float(rest[0])
        elif key in ("batch", "epochs"):
            case[key] = int(rest[0])
        else:  # case, hidden, output, penalty, optimiser
            case[key] = rest[0]
    return case

# %% 2. Forward pass ---------------------------------------------------------------------------
# One layer:  z = W a + b,  a' = sigma(z).  Rows of `a` are examples, so "W a" is written a @ W.T.
# A skip connection from layer i to layer l adds the output of layer i:  a_l = sigma(z_l) + a_i.
# `skip[l]` lists the layers i that feed layer l this way (usually none).
ACTIVATION = {
    "tanh": jnp.tanh,
    "relu": lambda z: jnp.where(z > 0.0, z, 0.0),
    "sigmoid": lambda z: 1.0 / (1.0 + jnp.exp(-z)),
    "linear": lambda z: z,
}

def forward(params, x, hidden, output, skip):
    a, outputs = x, []
    for l, (W, b) in enumerate(params):
        z = a @ W.T + b
        a = ACTIVATION[output if l == len(params) - 1 else hidden](z)
        for i in skip[l]:
            a = a + outputs[i]
        outputs.append(a)
    return a

# %% 3. Loss ---------------------------------------------------------------------------------
# Mean squared error over the B examples of the batch:  L = (1/B) sum_i (y_hat_i - y_i)^2
def loss(params, x, y, hidden, output, skip):
    return jnp.sum((forward(params, x, hidden, output, skip) - y) ** 2) / x.shape[0]

# %% 4. Backpropagation by hand -----------------------------------------------------------------
# g = dL/da of the layer in hand, starting at the output with g = 2 (y_hat - y) / B.
# For each layer, from the last to the first:
#   delta = g * sigma'(z)                               (dL/dz)
#   dL/dW = delta.T @ a_below,   dL/db = sum of delta over the examples
#   g <- delta @ W                                      (dL/da of the layer below)
# A skip connection from layer i to layer l also sends g of layer l, unchanged, back to the output
# of layer i, where it is added to what arrives along the main path.
DERIVATIVE = {  # sigma'(z), written with a = sigma(z)
    "tanh": lambda z, a: 1.0 - a**2,
    "relu": lambda z, a: (z > 0.0).astype(float),
    "sigmoid": lambda z, a: a * (1.0 - a),
    "linear": lambda z, a: np.ones_like(z),
}
NP_ACTIVATION = {
    "tanh": np.tanh,
    "relu": lambda z: np.where(z > 0.0, z, 0.0),
    "sigmoid": lambda z: 1.0 / (1.0 + np.exp(-z)),
    "linear": lambda z: z,
}

def backprop(params, x, y, hidden, output, skip):
    names = [hidden] * (len(params) - 1) + [output]
    a, zs, sigmas = [x], [], []  # a[l + 1] is the output of layer l
    for l, ((W, b), name) in enumerate(zip(params, names)):  # forward, remembering z, sigma(z) and a
        zs.append(a[-1] @ W.T + b)
        sigmas.append(NP_ACTIVATION[name](zs[-1]))
        a.append(sigmas[-1] + sum(a[i + 1] for i in skip[l]))
    g = 2.0 * (a[-1] - y) / x.shape[0]
    grads = [None] * len(params)
    across = [0.0] * len(params)  # what reaches each layer's output across skip connections
    for l in reversed(range(len(params))):  # backward
        g = g + across[l]
        for i in skip[l]:
            across[i] = across[i] + g
        delta = g * DERIVATIVE[names[l]](zs[l], sigmas[l])
        grads[l] = (delta.T @ a[l], delta.sum(axis=0))
        g = delta @ params[l][0]
    return grads

# %% 5. The update --------------------------------------------------------------------------
# The penalty as a step of its own, on weights that have already taken their data step:
#   L2 (lambda * sum w^2):  w <- w - lr * lambda * 2 w
#   L1 (lambda * sum |w|):  w <- w - lr * lambda * sign(w), stopping at zero instead of crossing it
# Biases are never penalised.
def penalty_step(W, lr, penalty, rate):
    if penalty == "l2":
        return W - lr * rate * 2.0 * W
    if penalty == "l1":
        stepped = W - lr * rate * np.sign(W)
        return np.where(W * stepped < 0.0, 0.0, stepped)
    return W

PENALTY_GRADIENT = {"none": lambda W: 0.0, "l2": lambda W: 2.0 * W, "l1": np.sign}
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

class Optimiser:
    """sgd:   theta <- theta - lr * g, then the penalty step.
    adam:  m <- b1 m + (1 - b1) g,  v <- b2 v + (1 - b2) g^2,  bias-corrected,
           theta <- theta - lr * m_hat / (sqrt(v_hat) + eps).
           The penalty is added to the gradient g, so it is rescaled like everything else.
    adamw: the same Adam step on the data gradient alone, then the penalty step."""

    def __init__(self, name, params, beta1=BETA1, beta2=BETA2):
        self.name, self.t, self.beta1, self.beta2 = name, 0, beta1, beta2
        self.m = [(np.zeros_like(W), np.zeros_like(b)) for W, b in params]
        self.v = [(np.zeros_like(W), np.zeros_like(b)) for W, b in params]

    def _adam(self, l, k, g):  # l: layer, k: 0 for weights, 1 for biases
        m = self.beta1 * self.m[l][k] + (1.0 - self.beta1) * g
        v = self.beta2 * self.v[l][k] + (1.0 - self.beta2) * g * g
        self.m[l] = (m, self.m[l][1]) if k == 0 else (self.m[l][0], m)
        self.v[l] = (v, self.v[l][1]) if k == 0 else (self.v[l][0], v)
        return (m / (1.0 - self.beta1**self.t)) / (np.sqrt(v / (1.0 - self.beta2**self.t)) + EPS)

    def step(self, params, grads, lr, penalty, rate):
        new = []
        if self.name != "sgd":
            self.t += 1
        for l, ((W, b), (gW, gb)) in enumerate(zip(params, grads)):
            gW, gb = np.asarray(gW), np.asarray(gb)
            if self.name == "sgd":
                W, b = penalty_step(W - lr * gW, lr, penalty, rate), b - lr * gb
            elif self.name == "adam":
                W = W - lr * self._adam(l, 0, gW + rate * PENALTY_GRADIENT[penalty](W))
                b = b - lr * self._adam(l, 1, gb)
            else:  # adamw
                W = penalty_step(W - lr * self._adam(l, 0, gW), lr, penalty, rate)
                b = b - lr * self._adam(l, 1, gb)
            new.append((W, b))
        return new

def schedule_factor(schedule, epoch):
    """What the learning rate is multiplied by during the pass that follows `epoch` completed ones
    (lecture 3, slide "Learning-rate schedule"). "constant"; "step30": halve every 30 epochs;
    "cosine100": half a cosine from 1 down to 0 over 100 epochs, and 0 after that."""
    if schedule.startswith("step"):
        return 0.5 ** (epoch // int(schedule[4:]))
    if schedule.startswith("cosine"):
        over = int(schedule[6:])
        return 0.0 if epoch >= over else 0.5 * (1.0 + np.cos(np.pi * epoch / over))
    return 1.0

# %% 6. The training loop ---------------------------------------------------------------------
def train(case, verbose=True):
    hidden, output, skip = case["hidden"], case["output"], case["skip"]
    (x, y), (x_val, y_val) = case["train"], case["test"]
    params = [(W.copy(), b.copy()) for W, b in case["layers"]]
    optimiser = Optimiser(case["optimiser"], params)
    grad = jax.jit(jax.grad(lambda p, xb, yb: loss(p, xb, yb, hidden, output, skip)))
    mean_loss = lambda p, xs, ys: float(loss(p, xs, ys, hidden, output, skip)) if len(xs) else 0.0

    # Before trusting either gradient, compare them on the first batch.
    xb, yb = x[: case["batch"]], y[: case["batch"]]
    by_hand, by_jax = backprop(params, xb, yb, hidden, output, skip), grad(params, xb, yb)
    gap = max(float(np.max(np.abs(h - np.asarray(j)))) for hs, js in zip(by_hand, by_jax) for h, j in zip(hs, js))
    if verbose:
        print(f"{case['case']}: largest difference between the hand-written and the JAX gradient: {gap:.1e}")
    assert gap < 1e-12, "backpropagation by hand disagrees with JAX"

    history = [(mean_loss(params, x, y), mean_loss(params, x_val, y_val))]
    for epoch in range(1, case["epochs"] + 1):
        for start in range(0, len(x), case["batch"]):  # batches in order, one step each
            xb, yb = x[start : start + case["batch"]], y[start : start + case["batch"]]
            params = optimiser.step(params, grad(params, xb, yb), case["lr"], case["penalty"], case["rate"])
        history.append((mean_loss(params, x, y), mean_loss(params, x_val, y_val)))
        if verbose and (epoch % 10 == 0 or epoch == 1):
            print(f"  epoch {epoch:3d}   training loss {history[-1][0]:.6f}   validation loss {history[-1][1]:.6f}")
    return params, history

def write_reference(case, params, history):
    out = [f"case {case['case']}"]
    out += [f"epoch {e} {tr:.16e} {va:.16e}" for e, (tr, va) in enumerate(history)]
    flat = np.concatenate([np.concatenate([W.ravel(), b.ravel()]) for W, b in params])
    out.append("params " + " ".join(f"{v:.16e}" for v in flat))
    path = FIXTURES / f"ref_{case['case']}.txt"
    path.write_text("\n".join(out) + "\n")
    print(f"  wrote {path.relative_to(FIXTURES.parents[2])}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--case", default="circle_tanh", help="name of a case in engine/tests/fixtures")
    ap.add_argument("--all", action="store_true", help="run every case")
    ap.add_argument("--write", action="store_true", help="bank the reference file the engine is tested against")
    args = ap.parse_args()
    # The cases of this file: every case but the early-stopping curves, which are not a network.
    every = [p for p in sorted(FIXTURES.glob("case_*.txt")) if not p.name.startswith("case_stop_")]
    # The cases of the later files (digits, convolution, Ising, ...) have their own readers.
    later = (
        "case_digits_",
        "case_cnn_",
        "case_ising_",
    )
    every = [p for p in every if not p.name.startswith(later)]
    paths = every if args.all else [FIXTURES / f"case_{args.case}.txt"]
    for path in paths:
        case = read_case(path)
        params, history = train(case)
        if args.write:
            write_reference(case, params, history)
