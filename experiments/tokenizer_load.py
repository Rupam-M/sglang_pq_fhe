"""Time fresh Chrome page loads from local precompressed tokenizer assets."""
import argparse
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import queue
import subprocess
from tempfile import TemporaryDirectory
import threading

PAGE = b"""<script type="module">
const started = performance.now();
try {
  const [{Tokenizer}, data, config] = await Promise.all([
    import('/runtime'), fetch('/tokenizer').then(r => r.json()), fetch('/config').then(r => r.json())
  ]);
  const parsed = performance.now();
  const tokenizer = new Tokenizer(data, config);
  const result = tokenizer.encode('The capital of France is');
  await fetch('/report', {method:'POST',body:JSON.stringify({
    load_parse_ms:parsed-started, ready_ms:performance.now()-started, ids:result.ids
  })});
} catch (e) {
  await fetch('/report',{method:'POST',body:JSON.stringify({error:String(e)})});
}
</script>"""


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, assets, reports, **kwargs):
        self.assets = assets
        self.reports = reports
        super().__init__(*args, **kwargs)

    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path not in self.assets:
            self.send_error(404)
            return
        body, kind = self.assets[self.path]
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        if self.path == "/tokenizer":
            self.send_header("Content-Encoding", "br")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(204)
        self.end_headers()
        self.reports.put(data)


def measure(chrome, runtime, config, tokenizer):
    reports = queue.Queue()
    assets = {"/": (PAGE, "text/html"), "/runtime": (runtime.read_bytes(), "text/javascript"),
              "/config": (config.read_bytes(), "application/json"),
              "/tokenizer": (tokenizer.read_bytes(), "application/json")}
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, assets=assets, reports=reports)) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        samples = []
        for _ in range(5):
            with TemporaryDirectory() as profile:
                proc = subprocess.Popen([chrome, "--headless", "--disable-gpu", "--no-first-run",
                                         "--disable-background-networking", "--user-data-dir=" + profile,
                                         f"http://127.0.0.1:{server.server_port}/"],
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                try:
                    sample = reports.get(timeout=60)
                    if "error" in sample:
                        raise ValueError(sample["error"])
                    if not sample["ids"] or (samples and sample["ids"] != samples[0]["ids"]):
                        raise ValueError("inconsistent tokenizer output")
                    samples.append(sample)
                finally:
                    proc.terminate()
                    proc.wait(timeout=10)
        server.shutdown()
    return {"compressed_tokenizer_bytes": tokenizer.stat().st_size, "samples": samples,
            "chrome": subprocess.check_output([chrome, "--version"], text=True).strip()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chrome", required=True)
    for arg in ["runtime", "config", "tokenizer"]:
        parser.add_argument("--" + arg, type=Path, required=True)
    print(json.dumps(measure(**vars(parser.parse_args())), indent=2))
