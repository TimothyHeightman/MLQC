"""Lecture 3 · Case study: the critical temperature of the 2D Ising model.

Spins s = +1 or -1 sit on an L x L square lattice with periodic edges. Neighbours lower the energy
by aligning,

    H = - sum over neighbouring pairs of  s_i s_j        (J = 1, no field),

and at temperature T (Boltzmann's constant 1) a configuration has probability ~ exp(-H / T).
Below T_c = 2 / ln(1 + sqrt 2) = 2.269 the spins order; above it they do not.

The experiment of the slides, in four steps:

    1. sample configurations at many temperatures       (Metropolis; slide "The 2D Ising model")
    2. label only those far from the transition: ordered below T_min, disordered above T_max
    3. train a small classifier on them                  (the networks of lecture 2 and lecture 3)
    4. show it every temperature: where it is least sure is the estimate
                                                         (slide "Estimate: 2.260. Exact: 2.269")

New optimiser dials appear here too: a schedule for the learning rate and Adam's beta1, beta2.

Run it from the repository root:

    python exercises/L3/ising.py                                  # 16 x 16, a dense network
    python exercises/L3/ising.py --net conv --size 20 --epochs 20
    python exercises/L3/ising.py --schedule cosine20 --beta1 0.5
    python exercises/L3/ising.py --all --write                    # maintainers: bank the reference files

It is also the playground's reference: the Rust engine behind the Ising page is tested against the
numbers banked here (`engine/tests/ising.rs`), on configurations the engine sampled itself.
"""
import argparse
import pathlib
import sys
import types

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "L2"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import cnn  # noqa: E402  (lecture 3: the convolutional network)
import mnist_mlp  # noqa: E402  (lecture 2: the dense network on images)
from train_mlp import FIXTURES  # noqa: E402

T_CRITICAL = 2.0 / np.log(1.0 + np.sqrt(2.0))
TEMPERATURES = np.round(1.0 + 0.05 * np.arange(51), 2)  # 1.00, 1.05, ..., 3.50

# %% 1. Sampling: the Metropolis algorithm ---------------------------------------------------------
# Flipping one spin s changes the energy by dE = 2 s (sum of its four neighbours). The flip is
# accepted if dE <= 0, and otherwise with probability exp(-dE / T). A "sweep" offers every spin
# one flip. Here the lattice is updated as a chessboard: first all the white squares at once, then
# all the black ones. Spins of one colour are not neighbours of each other, so this is the same
# rule, done in two array operations instead of L*L Python steps. (L must be even.)
def sweep(spins, T, rng):
    """One sweep of every lattice in `spins`, an array of shape (chains, L, L)."""
    L = spins.shape[-1]
    colour = (np.add.outer(np.arange(L), np.arange(L)) % 2).astype(bool)
    for squares in (colour, ~colour):
        around = np.roll(spins, 1, 1) + np.roll(spins, -1, 1) + np.roll(spins, 1, 2) + np.roll(spins, -1, 2)
        dE = 2 * spins * around
        accept = (dE <= 0) | (rng.random(spins.shape) < np.exp(-np.maximum(dE, 0) / T))
        spins = np.where(accept & squares, -spins, spins)
    return spins

def sample(L, per_chain, chains, rng, equilibrate=None, gap=None, verbose=True):
    """Configurations at every temperature, from independent chains cooled from the hottest down.

    Cooling from above means the sampler is never told where the transition is. At each
    temperature a chain first forgets the previous one (`equilibrate` sweeps), then gives
    `per_chain` configurations `gap` sweeps apart. Returns (configs, temperature index, chain)."""
    equilibrate = equilibrate or max(L * L // 4, 20)
    gap = gap or max(L * L // 40, 5)
    spins = rng.choice([-1, 1], size=(chains, L, L))
    configs, temp_of, chain_of = [], [], []
    for k in range(len(TEMPERATURES) - 1, -1, -1):
        for _ in range(equilibrate):
            spins = sweep(spins, TEMPERATURES[k], rng)
        for _ in range(per_chain):
            for _ in range(gap):
                spins = sweep(spins, TEMPERATURES[k], rng)
            # Without a field, turning every spin over costs nothing: a move that is always accepted,
            # and one that single flips never make once a chain has ordered. Make it with probability 1/2.
            spins = spins * rng.choice([-1, 1], size=(chains, 1, 1))
            configs.append(spins.copy())
            temp_of.append(np.full(chains, k))
            chain_of.append(np.arange(chains))
        if verbose and k % 10 == 0:
            print(f"  sampled down to T = {TEMPERATURES[k]:.2f}")
    return np.concatenate(configs).reshape(-1, L * L).astype(float), np.concatenate(temp_of), np.concatenate(chain_of)

def onsager_magnetisation(T):
    """Onsager's exact |m| of the infinite lattice."""
    return np.where(T < T_CRITICAL, np.maximum(1.0 - np.sinh(2.0 / T) ** -4.0, 0.0) ** 0.125, 0.0)

# %% 2. Labels: only far from the transition ----------------------------------------------------------
def split(temp_of, chain_of, band, train_chains, test_chains):
    """Positions of the (training, test, scan) configurations, and the label of every configuration.

    Chains, not configurations, are kept apart: configurations of one chain resemble each other.
    Training and test chains give their configurations outside the band; the scan chains are read
    at every temperature and never trained on. Label 0 = ordered, 1 = disordered."""
    outside = (temp_of < band[0]) | (temp_of > band[1])
    labels = (temp_of > band[1]).astype(int)
    train = np.flatnonzero(outside & (chain_of < train_chains))
    test = np.flatnonzero(outside & (chain_of >= train_chains) & (chain_of < train_chains + test_chains))
    scan = np.flatnonzero(chain_of >= train_chains + test_chains)
    return train, test, scan, labels

# %% 3 and 4. Train, then read every temperature --------------------------------------------------
def probabilities(case, params, x):
    """P(ordered), P(disordered) for each configuration."""
    if case["arch"] == "dense":
        out = mnist_mlp.forward(params, x, case["hidden"], "linear", case["skip"])
    else:
        out = cnn.forward(params, x, case)
    return np.exp(np.asarray(mnist_mlp.log_softmax(out)))

def scan_temperatures(case, params, x, temp_of, chain_of, scan):
    """Per temperature: the mean confidence (the probability of the class the network chose) and the
    mean probability of "disordered", each with its standard error. A chain is one independent
    observation: average inside each chain first, then take mean and standard error across chains."""
    q = probabilities(case, params, x[scan])
    confidence, disordered = q.max(axis=1), q[:, 1]
    rows = []
    for k in range(len(TEMPERATURES)):
        here = temp_of[scan] == k
        per_chain = [(confidence[here & (chain_of[scan] == c)].mean(), disordered[here & (chain_of[scan] == c)].mean()) for c in np.unique(chain_of[scan][here])]
        per_chain = np.array(per_chain)
        se = per_chain.std(axis=0, ddof=1) / np.sqrt(len(per_chain)) if len(per_chain) > 1 else np.zeros(2)
        rows.append((*per_chain.mean(axis=0), *se))
    return np.array(rows)  # columns: confidence, P(disordered), and their standard errors

def estimates(rows, band):
    """(temperature of lowest confidence or None, temperature where P(disordered) reaches 1/2 or None).

    The lowest confidence is an estimate only if it lies inside the band the network never saw: a
    network still unsure about its own training temperatures has its minimum anywhere."""
    dip = int(np.argmin(rows[:, 0]))
    dip = TEMPERATURES[dip] if band[0] <= dip <= band[1] else None
    crossing = None
    for k in range(1, len(rows)):
        a, b = rows[k - 1, 1], rows[k, 1]
        if a < 0.5 <= b:
            crossing = TEMPERATURES[k - 1] + (0.5 - a) / (b - a) * 0.05
            break
    return dip, crossing

def train(case, x, labels, train_idx, test_idx):
    """The training loops of lectures 2 and 3, unchanged; they read the schedule and the betas from the case."""
    if case["arch"] == "dense":
        params, history, _ = mnist_mlp.train(case, x[train_idx], labels[train_idx], x[test_idx], labels[test_idx])
    else:
        params, history = cnn.train(case, x[train_idx], labels[train_idx], x[test_idx], labels[test_idx])
    return params, history

# %% Reading a case of the playground's test suite, or making one up -----------------------------------
def read_case(path):
    """An Ising case is a dense or a convolution case with the configurations written into it."""
    lines = path.read_text().splitlines()
    rest = types.SimpleNamespace(read_text=lambda: "\n".join(l for l in lines if not l.startswith("config ")))
    arch = next(l.split()[1] for l in lines if l.startswith("arch "))
    case = mnist_mlp.read_case(rest) if arch == "dense" else cnn.read_case(rest)
    configs = [l.split() for l in lines if l.startswith("config ")]
    case["x"] = np.array([[1.0 if ch == "1" else -1.0 for ch in c[4]] for c in configs])  # spins as +1 and -1
    case["temp_of"], case["chain_of"], case["labels"] = (np.array([int(c[i]) for c in configs]) for i in (1, 2, 3))
    case["band"] = tuple(int(v) for v in next(l for l in lines if l.startswith("band ")).split()[1:])
    case["scan_idx"] = [int(v) for v in next(l for l in lines if l.startswith("scan_idx")).split()[1:]]
    return case

def fresh_case(args, rng):
    """A case from the command line: sample, split, and draw starting weights (He: variance 2 / n_in)."""
    L = args.size
    print(f"sampling {L} x {L} lattices at {len(TEMPERATURES)} temperatures (a few seconds)...")
    x, temp_of, chain_of = sample(L, args.per_chain, 16, rng)
    band = (int(round((args.tmin - 1.0) / 0.05)), int(round((args.tmax - 1.0) / 0.05)))
    train_idx, test_idx, scan_idx, labels = split(temp_of, chain_of, band, train_chains=6, test_chains=2)
    rng.shuffle(train_idx)
    cold = np.abs(x[temp_of == 10].mean(axis=1)).mean()
    print(f"check of the sampler: mean |m| at T = 1.50 is {cold:.3f}; Onsager's value for the infinite lattice is {onsager_magnetisation(1.5):.3f}")
    case = {
        "case": "command line", "arch": args.net, "side": L, "classes": 2, "band": band, "x": x, "temp_of": temp_of, "chain_of": chain_of, "labels": labels,
        "train_idx": train_idx.tolist(), "test_idx": test_idx.tolist(), "scan_idx": scan_idx.tolist(),
        "lr": args.lr, "batch": args.batch, "penalty": "none", "rate": 0.0, "optimiser": "adam", "epochs": args.epochs,
        "beta1": args.beta1, "beta2": args.beta2, "schedule": args.schedule,
    }  # fmt: skip
    he = lambda shape, fan_in: rng.normal(0.0, np.sqrt(2.0 / fan_in), size=shape)
    if args.net == "dense":
        sizes = [L * L, 32, 2]
        case |= {"sizes": sizes, "hidden": "relu", "output": "ten", "skip": [[], []], "layers": [(he((b, a), a), np.zeros(b)) for a, b in zip(sizes[:-1], sizes[1:])]}
    else:  # one block of 4 windows of 3 x 3 with max pooling, then a dense layer of 16
        conv = L - 2
        blocks = [{"filters": 4, "window": 3, "stride": 1, "pool": "max", "pad": (0, 0), "conv": conv}]
        shapes = cnn.shapes(blocks, 16, L, 2)
        case |= {"blocks": blocks, "dense": 16, "activation": "relu", "dropout": 0.0, "seed": args.seed, "skip": [[]], "skips": [],
                 "layers": [(he(s, int(np.prod(s[1:]))), np.zeros(s[0])) for s in shapes]}  # fmt: skip
    return case

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--net", choices=["dense", "conv"], default="dense")
    ap.add_argument("--size", type=int, default=16, help="lattice side L (even)")
    ap.add_argument("--per-chain", type=int, default=5, help="configurations each chain gives per temperature")
    ap.add_argument("--tmin", type=float, default=1.5, help="train as ordered below this temperature")
    ap.add_argument("--tmax", type=float, default=3.0, help="train as disordered above this temperature")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=0.003)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--schedule", default="constant", help='"constant", "step10" (halve every 10 epochs) or "cosine20" (to zero over 20)')
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--beta2", type=float, default=0.999)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--case", help="name of a case in engine/tests/fixtures")
    ap.add_argument("--all", action="store_true", help="run every banked Ising case")
    ap.add_argument("--write", action="store_true", help="bank the reference file the engine is tested against")
    args = ap.parse_args()

    paths = sorted(FIXTURES.glob("case_ising_*.txt")) if args.all else [FIXTURES / f"case_{args.case}.txt"] if args.case else [None]
    for path in paths:
        case = read_case(path) if path else fresh_case(args, np.random.default_rng(args.seed))
        tr, te, sc = (np.array(case[k]) for k in ("train_idx", "test_idx", "scan_idx"))
        band = case["band"]
        print(f"{case['case']}: {case['arch']} network, {int(case['side'])} x {int(case['side'])} lattice, trained below T = {TEMPERATURES[band[0]]:.2f} and above {TEMPERATURES[band[1]]:.2f}, "
              f"{len(tr):,} training and {len(te):,} test configurations")  # fmt: skip
        params, history = train(case, case["x"], case["labels"], tr, te)
        rows = scan_temperatures(case, params, case["x"], case["temp_of"], case["chain_of"], sc)
        dip, crossing = estimates(rows, band)
        print(f"  lowest confidence at T = {dip:.2f}" if dip is not None else "  no estimate yet: the network is least sure inside its own training temperatures")
        print(f"  P(disordered) reaches one half at T = {crossing:.2f}" if crossing is not None else "  P(disordered) never reaches one half")
        print(f"  exact, infinite lattice: {T_CRITICAL:.3f}")
        if args.write and path is not None:
            out = [f"case {case['case']}"]
            out += [f"epoch {e} {tl:.16e} {vl:.16e} {ta:.16e} {va:.16e}" for e, (tl, vl, ta, va) in enumerate(history)]
            flat = np.concatenate([np.concatenate([np.asarray(W).ravel(), np.asarray(b).ravel()]) for W, b in params])
            out.append("params " + " ".join(f"{v:.16e}" for v in flat))
            out += [f"scan {k} {r[0]:.16e} {r[1]:.16e}" for k, r in enumerate(rows)]
            ref = FIXTURES / f"ref_{case['case']}.txt"
            ref.write_text("\n".join(out) + "\n")
            print(f"  wrote {ref.relative_to(FIXTURES.parents[2])}")
