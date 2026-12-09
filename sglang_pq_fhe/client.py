"""Client-side tokenization, key management, and greedy completion decoding."""
import base64
import hashlib
import http.client
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from .artifacts import DATA
from .bundle import read_bundle
from .protocol import PROTOCOL, REQUEST_BYTES, STEPS


class Client:
    def __init__(self, base_url, native, tokenizer_dir):
        from tokenizers import Tokenizer

        self.url = urlsplit(base_url)
        if self.url.scheme not in ("http", "https") or self.url.path not in ("", "/"):
            raise ValueError("expected an HTTP server origin")
        self.native = str(native)
        directory = Path(tokenizer_dir).parent
        self.bundle = read_bundle(directory if (directory/"greedy3.json").exists() else DATA)
        token_bytes = (Path(tokenizer_dir) / "tokenizer.json").read_bytes()
        if hashlib.sha256(token_bytes).hexdigest() != self.bundle.tokenizer_sha256:
            raise ValueError("client tokenizer does not match the model bundle")
        self.tokenizer = Tokenizer.from_str(token_bytes.decode("utf-8"))
        self.session = None
        self.keys = None
        self.linear = False

    def request(self, method, path, body=None, headers=None):
        transport = http.client.HTTPSConnection if self.url.scheme == "https" else http.client.HTTPConnection
        conn = transport(self.url.hostname, self.url.port, timeout=240)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            resp = conn.getresponse()
            data = resp.read()
            if resp.status >= 400:
                raise RuntimeError(f"FHE HTTP {resp.status}: {data[:200]!r}")
            return json.loads(data) if data else None
        finally:
            conn.close()

    def __enter__(self):
        if self.keys is not None:
            raise RuntimeError("session is already open")
        caps = self.request("GET", "/v1/fhe/capabilities")
        if (caps["protocol"], caps["model"], caps["revision"]) != (self.bundle.protocol, self.bundle.model, self.bundle.revision):
            raise ValueError("incompatible server")
        if self.bundle.protocol != PROTOCOL and caps.get("bundle_id") != self.bundle.fingerprint:
            raise ValueError("client and server model bundles differ")
        self.keys = TemporaryDirectory()
        try:
            from .linear import MODE
            evaluation = caps.get("evaluation", "tfhe-lookup")
            if evaluation not in (MODE, "tfhe-lookup"):
                raise ValueError("unknown encrypted evaluation mode")
            self.linear = evaluation == MODE
            if self.linear:
                subprocess.run([self.native, "linear-key", self.keys.name], check=True)
                response = self.request("POST", "/v1/fhe/sessions", b"", {
                    "Content-Type": "application/octet-stream", "Content-Length": "0"})
            else:
                subprocess.run([self.native, "setup", self.keys.name], check=True)
                material = Path(self.keys.name) / "evaluation.bin"
                with material.open("rb") as f:
                    response = self.request("POST", "/v1/fhe/sessions", f, {
                        "Content-Type": "application/octet-stream", "Content-Length": str(material.stat().st_size)})
                material.unlink()
            self.session = response["session"]
        except BaseException:
            self.keys.cleanup()
            self.keys = None
            raise
        return self

    def token_id(self, text):
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        if len(ids) != 1 or not 0 <= ids[0] < self.bundle.rows:
            raise ValueError("this table supports exactly one input token")
        return ids[0]

    def complete(self, text, max_tokens=STEPS):
        if self.session is None:
            raise RuntimeError("open a client session first")
        if not isinstance(text, str) or type(max_tokens) is not int or not 1 <= max_tokens <= STEPS:
            raise ValueError("expected a text prompt and one to three output tokens")
        token_id = self.token_id(text)
        secret = str(Path(self.keys.name) / "secret.bin")
        from .linear import query_bytes
        command = (["linear-encrypt", secret, str(self.bundle.rows)] if self.linear else
                   [*self.bundle.native_args("encrypt"), secret, *self.bundle.native_tail()])
        query = subprocess.check_output([self.native, *command], input=json.dumps(token_id).encode())
        if len(query) != (query_bytes(self.bundle.rows) if self.linear else REQUEST_BYTES):
            raise ValueError("invalid native client output")
        body = json.dumps({"session": self.session, "query": base64.b64encode(query).decode()},
                          separators=(",", ":")).encode()
        reply = self.request("POST", "/v1/fhe/completions", body, {"Content-Type": "application/json"})
        if reply["protocol"] != self.bundle.protocol:
            raise ValueError("incompatible reply")
        ciphertext = base64.b64decode(reply["result"], validate=True)
        if len(ciphertext) != self.bundle.response_bytes:
            raise ValueError("invalid encrypted result length")
        tokens = json.loads(subprocess.check_output([self.native, *self.bundle.native_args("decrypt"), secret, *self.bundle.native_tail()], input=ciphertext))
        if len(tokens) != STEPS or any(not 0 <= token < self.bundle.rows for token in tokens):
            raise ValueError("invalid decoded token IDs")
        # The compiled oracle uses ignore_eos=True. Respect EOS at presentation time.
        selected = tokens[:max_tokens]
        reason = "length"
        if any(token in self.bundle.eos for token in selected):
            selected = selected[:next(i for i, token in enumerate(selected) if token in self.bundle.eos)]
            reason = "stop"
        return {"object": "text_completion", "model": self.bundle.model,
                "choices": [{"index": 0, "text": self.tokenizer.decode(selected), "finish_reason": reason}],
                "token_ids": selected}

    def __exit__(self, *_):
        try:
            if self.session:
                self.request("DELETE", "/v1/fhe/sessions/" + self.session)
        finally:
            self.session = None
            if self.keys:
                self.keys.cleanup()
                self.keys = None
