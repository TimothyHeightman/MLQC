"""Serve the built site (dist/) on this machine.

    python tools/serve.py          # http://127.0.0.1:8780/
    python tools/serve.py 9000

It is Python's own file server with one header added. Without it a browser may go on using the
copy of the site it fetched earlier, for as long as it guesses that copy is still good: after you
pull a new version you would get the new page with the old engine. "no-cache" makes the browser
ask every time whether a file has changed; an unchanged file is not sent again.
"""
import functools
import http.server
import pathlib
import sys

DIST = pathlib.Path(__file__).resolve().parents[1] / "dist"

class Handler(http.server.SimpleHTTPRequestHandler):
    # Said here and not left to the machine: on Windows Python takes these from the registry, where
    # ".js" is often "text/plain" and ".wasm" is missing, and a browser refuses to run a module or
    # to compile WebAssembly served under the wrong type.
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".html": "text/html",
        ".css": "text/css",
        ".js": "text/javascript",
        ".wasm": "application/wasm",
        ".bin": "application/octet-stream",
        ".woff2": "font/woff2",
    }

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, *args):  # one line per request is noise in a classroom terminal
        pass

if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8780
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Handler, directory=str(DIST)))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
