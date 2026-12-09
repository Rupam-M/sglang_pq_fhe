"""Run an encrypted text completion on loopback or against an existing FHE server."""
import argparse
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import urlopen
from urllib.error import URLError

from .artifacts import DATA, native_path
from .client import Client
from .protocol import STEPS


@contextmanager
def local_server(native, bundle=DATA, device=None):
    # Bind once and pass the listening socket to Uvicorn to avoid port races.
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        origin = f"http://127.0.0.1:{listener.getsockname()[1]}"
        proc = subprocess.Popen(
            [sys.executable, "-m", "sglang_pq_fhe.demo", "--worker", str(native),
             *(["--device", device] if device else []), "--bundle", str(bundle), "--fd", str(listener.fileno())], pass_fds=(listener.fileno(),))
        try:
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError("Local evaluator exited during startup.")
                try:
                    with urlopen(origin + "/v1/fhe/capabilities", timeout=0.5) as response:
                        if response.status == 200:
                            break
                except (OSError, URLError):
                    time.sleep(0.05)
            else:
                raise RuntimeError("Local evaluator startup timed out.")
            yield origin
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="?", default="Hello", help="one model token, e.g. Hello, The or Paris")
    parser.add_argument("--max-tokens", type=int, choices=range(1, STEPS+1), default=STEPS)
    parser.add_argument("--device", help="opt in to linear encrypted lookup on cuda, cuda:N, mps or cpu")
    parser.add_argument("--bundle", type=Path, default=DATA, help="compiled model bundle directory")
    parser.add_argument("--url", help="origin of an existing server launched with --enable-fhe")
    parser.add_argument("--native", help="path to a separately built native worker")
    parser.add_argument("--json", action="store_true", help="print the decoded response as JSON")
    args = parser.parse_args()
    if args.url and args.device:
        parser.error("the remote server selects its evaluation device")
    try:
        native = native_path(args.native)
        server = nullcontext(args.url) if args.url else local_server(native, args.bundle, args.device)
        with server as origin:
            client = Client(origin, native, args.bundle / "client_tokenizer")
            client.token_id(args.prompt)  # Validate before the session-key upload.
            with client:
                result = client.complete(args.prompt, args.max_tokens)
        print(json.dumps(result, ensure_ascii=False) if args.json else result["choices"][0]["text"])
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"Encrypted completion failed: {exc}\n")


def worker():
    import uvicorn
    from fastapi import FastAPI
    from .server import register

    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", required=True)
    parser.add_argument("--device", help="opt in to linear encrypted lookup on cuda, cuda:N, mps or cpu")
    parser.add_argument("--bundle", type=Path, default=DATA)
    parser.add_argument("--fd", type=int, required=True)
    args = parser.parse_args()
    app = FastAPI()
    register(app, args.worker, args.bundle, args.device)
    uvicorn.run(app, fd=args.fd, log_level="error")


if __name__ == "__main__":
    if "--worker" in sys.argv[1:]:
        worker()
    else:
        main()
