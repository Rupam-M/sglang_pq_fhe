"""Loopback research routes. Each session owns an isolated native evaluator."""
import asyncio
import base64
import binascii
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import tempfile
import threading

from fastapi import HTTPException, Request, Response

from .bundle import read_bundle
from .protocol import EVALUATION_BYTES, REQUEST_BYTES, STEPS


class Evaluator:
    def __init__(self, binary, key_path, bundle):
        self.lock = threading.Lock()
        self.response_bytes = bundle.response_bytes
        self.proc = subprocess.Popen([binary, *bundle.native_args("serve"), key_path, bundle.table, *bundle.native_tail()], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, start_new_session=True)
        try:
            if self.proc.stdout.readline() != b"READY\n":
                raise RuntimeError("evaluator failed during session setup")
        except BaseException:
            self.close()
            raise

    def evaluate(self, query):
        with self.lock:
            if self.proc.poll() is not None:
                raise RuntimeError("session evaluator stopped")
            self.proc.stdin.write(query)
            self.proc.stdin.flush()
            result = self.proc.stdout.read(self.response_bytes)
            if len(result) != self.response_bytes:
                raise RuntimeError("incomplete evaluator output")
            return result

    def close(self):
        with self.lock:
            self.proc.kill()
            self.proc.wait()
            self.proc.stdin.close()
            self.proc.stdout.close()


def register(app, binary, directory, device=None):
    bundle = read_bundle(directory, verify_table=True)
    if not os.access(binary, os.X_OK):
        raise ValueError("native evaluator must be executable")
    from .linear import LinearEvaluator, MODE, query_bytes
    linear = LinearEvaluator(binary, bundle, device) if device else None
    request_bytes = query_bytes(bundle.rows) if linear else REQUEST_BYTES
    session_bytes = 0 if linear else EVALUATION_BYTES
    sessions = {}
    pending = 0

    @app.get("/v1/fhe/capabilities")
    async def capabilities():
        return {"protocol": bundle.protocol, "bundle_id": bundle.fingerprint, "model": bundle.model, "revision": bundle.revision, "prompt_tokens": 1,
                "max_tokens": STEPS, "sampling": "greedy", "session_bytes": session_bytes, "evaluation": MODE if linear else "tfhe-lookup",
                "evaluation_device": str(linear.device) if linear else "cpu", "query_bytes": request_bytes}

    @app.post("/v1/fhe/sessions", status_code=201)
    async def create(request: Request):
        nonlocal pending
        if request.headers.get("content-type") != "application/octet-stream":
            raise HTTPException(415, "expected binary evaluation material")
        if request.headers.get("content-length") != str(session_bytes):
            raise HTTPException(422, "incorrect evaluation key size")
        if pending + len(sessions) >= 2:
            raise HTTPException(429, "session capacity reached")
        if linear:
            async for chunk in request.stream():
                if chunk:
                    raise HTTPException(422, "expected an empty registration")
            if len(sessions) >= 2:
                raise HTTPException(429, "session capacity reached")
            session = secrets.token_urlsafe(24)
            sessions[session] = linear
            return {"session": session, "protocol": bundle.protocol}
        pending += 1
        folder = Path(tempfile.mkdtemp())
        try:
            path = folder / "evaluation.bin"
            size = 0
            with path.open("xb") as out:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > EVALUATION_BYTES:
                        raise HTTPException(413, "evaluation material too large")
                    out.write(chunk)
            if size != EVALUATION_BYTES:
                raise HTTPException(422, "incomplete evaluation key")
            worker = await asyncio.to_thread(Evaluator, binary, path, bundle)
            session = secrets.token_urlsafe(24)
            sessions[session] = worker
            return {"session": session, "protocol": bundle.protocol}
        finally:
            pending -= 1
            shutil.rmtree(folder)

    @app.delete("/v1/fhe/sessions/{session_id}", status_code=204)
    async def close(session_id: str):
        worker = sessions.pop(session_id, None)
        if worker is None:
            raise HTTPException(404, "unknown session")
        await asyncio.to_thread(worker.close)
        return Response(status_code=204)

    @app.post("/v1/fhe/completions")
    async def complete(request: Request):
        raw = bytearray()
        async for chunk in request.stream():
            if len(raw) + len(chunk) > 1024 + 4*((request_bytes+2)//3):
                raise HTTPException(413, "request too large")
            raw.extend(chunk)
        try:
            body = json.loads(raw)
            if not isinstance(body, dict) or set(body) != {"session", "query"}:
                raise ValueError
            if not isinstance(body["session"], str) or not isinstance(body["query"], str):
                raise ValueError
            query = base64.b64decode(body["query"], validate=True)
            if len(query) != request_bytes:
                raise ValueError
        except (ValueError, TypeError, UnicodeError, binascii.Error):
            raise HTTPException(422, "expected a session and a fixed-size encrypted query")
        worker = sessions.get(body["session"])
        if worker is None:
            raise HTTPException(404, "unknown session")
        try:
            result = await asyncio.to_thread(worker.evaluate, query)
        except (RuntimeError, OSError):
            raise HTTPException(503, "session evaluator unavailable")
        return {"protocol": bundle.protocol, "result": base64.b64encode(result).decode("ascii")}

    # SGLang installs a custom ASGI lifespan; native children also exit on pipe EOF.
    return capabilities
