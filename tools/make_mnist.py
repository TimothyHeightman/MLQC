"""Write MNIST as the raw files the site loads, from the standard `mnist.npz` (the file Keras caches
at ~/.keras/datasets/mnist.npz: x_train, y_train, x_test, y_test as uint8).

    python tools/make_mnist.py [path/to/mnist.npz]

Output, in dist/data/:
    mnist-train-0.bin … mnist-train-5.bin   10,000 images each, 784 bytes per image, row by row
    mnist-test.bin                          10,000 images
    mnist-labels.bin                        60,000 training labels, then 10,000 test labels, one byte each
The order is the data set's own: image i of the files is image i of MNIST.
"""
import hashlib
import pathlib
import sys

import numpy as np

src = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "~/.keras/datasets/mnist.npz").expanduser()
out = pathlib.Path(__file__).resolve().parents[1] / "dist" / "data"
out.mkdir(parents=True, exist_ok=True)
d = np.load(src)
assert d["x_train"].shape == (60000, 28, 28) and d["x_test"].shape == (10000, 28, 28)
assert d["x_train"].dtype == np.uint8 and d["y_train"].dtype == np.uint8
for k in range(6):
    (out / f"mnist-train-{k}.bin").write_bytes(d["x_train"][k * 10000 : (k + 1) * 10000].tobytes())
(out / "mnist-test.bin").write_bytes(d["x_test"].tobytes())
(out / "mnist-labels.bin").write_bytes(d["y_train"].tobytes() + d["y_test"].tobytes())
for f in sorted(out.glob("mnist-*.bin")):
    print(f"{f.name:22s} {f.stat().st_size:>10,d} bytes  sha256 {hashlib.sha256(f.read_bytes()).hexdigest()[:16]}")
