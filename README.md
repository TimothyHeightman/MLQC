# MLQC playground

The practical site of the MSc course *Deep Learning, Quantum and Classical*: neural networks
that train in your browser, one page per topic of the lectures.

## Launch

Open **<https://timothyheightman.github.io/MLQC/>** in a web browser. There is nothing to install.

To run the site on your own machine instead (it then works without a connection), you need
**Python 3** and a web browser. Nothing else: no Rust, no Node, no install step.

1. Get the code: `git clone https://github.com/TimothyHeightman/MLQC.git`, or use
   *Code → Download ZIP* on GitHub and unzip it.
2. Open a terminal in that folder.
3. Start the site:

       ./run.sh

   On Windows, or if the script does not run: `python tools/serve.py 8780`
4. Your browser opens at <http://127.0.0.1:8780/>. If it does not, type that address yourself.
5. To stop, go back to the terminal and press `Ctrl-C`.

If something goes wrong:

| What you see | What to do |
|---|---|
| "Address already in use" | Another program has the port. Use another one: `./run.sh 9000`, then open <http://127.0.0.1:9000/>. |
| An empty page, or "The application did not start" | The page was opened as a file. It has to be served: use `./run.sh` and the address above. |
| `python3: command not found` | Install Python 3 from <https://www.python.org/downloads/>. |
| The page looks or behaves like an older version after an update | The browser kept an old copy. Reload with Shift held down. |

Pick a page at the top, press **Run**, and hover, scroll and drag on the plots. Every setting is
written into the address bar, so copying the address shares the exact configuration.

## Build

Only needed if you change the Rust code; the compiled site is in `dist/`.

    rustup target add wasm32-unknown-unknown
    ./build.sh          # prints the wasm-bindgen-cli version to install if it is missing

## Credit

The idea and the two-dimensional data sets follow the
[TensorFlow Playground](https://playground.tensorflow.org)
([source](https://github.com/tensorflow/playground)).
The digits are the MNIST database of LeCun, Cortes and Burges.
The text is set in Domine (SIL Open Font License). See `NOTICE`.
