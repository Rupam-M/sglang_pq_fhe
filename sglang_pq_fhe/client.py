"""Client-side tokenization, key management, and greedy completion decoding."""
import base64
import http.client
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from .protocol import MODEL, PROTOCOL, REQUEST_BYTES, RESPONSE_BYTES, REVISION, ROWS, STEPS


class Client:
    def __init__(self, base_url, native, tokenizer_dir):
        from tokenizers import Tokenizer

        self.url = urlsplit(base_url)
        if self.url.scheme not in ("http", "https") or self.url.path not in ("", "/"):
            raise ValueError("expected an HTTP server origin")
        self.native = str(native)
        self.tokenizer = Tokenizer.from_file(str(Path(tokenizer_dir) / "tokenizer.json"))
        self.session = None
        self.keys = None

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
        if (caps["protocol"], caps["model"], caps["revision"]) != (PROTOCOL, MODEL, REVISION):
            raise ValueError("incompatible server")
        self.keys = TemporaryDirectory()
        try:
            subprocess.run([self.native, "setup", self.keys.name], check=True)
            material = Path(self.keys.name) / "evaluation.bin"
            with material.open("rb") as f:
                response = self.request("POST", "/v1/fhe/sessions", f, {
                    "Content-Type": "application/octet-stream", "Content-Length": str(material.stat().st_size)})
            self.session = response["session"]
            material.unlink()
        except BaseException:
            self.keys.cleanup()
            self.keys = None
            raise
        return self

    def token_id(self, text):
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        if len(ids) != 1 or not 0 <= ids[0] < ROWS:
            raise ValueError("this table supports exactly one input token")
        return ids[0]

    def complete(self, text, max_tokens=STEPS):
        if self.session is None:
            raise RuntimeError("open a client session first")
        if not isinstance(text, str) or type(max_tokens) is not int or not 1 <= max_tokens <= STEPS:
            raise ValueError("expected a text prompt and one to three output tokens")
        token_id = self.token_id(text)
        secret = str(Path(self.keys.name) / "secret.bin")
        query = subprocess.check_output([self.native, "encrypt", secret], input=json.dumps(token_id).encode())
        if len(query) != REQUEST_BYTES:
            raise ValueError("invalid native client output")
        body = json.dumps({"session": self.session, "query": base64.b64encode(query).decode()},
                          separators=(",", ":")).encode()
        reply = self.request("POST", "/v1/fhe/completions", body, {"Content-Type": "application/json"})
        if reply["protocol"] != PROTOCOL:
            raise ValueError("incompatible reply")
        ciphertext = base64.b64decode(reply["result"], validate=True)
        if len(ciphertext) != RESPONSE_BYTES:
            raise ValueError("invalid encrypted result length")
        tokens = json.loads(subprocess.check_output([self.native, "decrypt", secret], input=ciphertext))
        if len(tokens) != STEPS or any(not 0 <= token < ROWS for token in tokens):
            raise ValueError("invalid decoded token IDs")
        # The compiled oracle uses ignore_eos=True. Respect EOS at presentation time.
        selected = tokens[:max_tokens]
        reason = "length"
        if 0 in selected:
            selected = selected[:selected.index(0)]
            reason = "stop"
        return {"object": "text_completion", "model": MODEL,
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
