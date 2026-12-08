"""Loopback research routes. Each session owns an isolated native evaluator."""
import asyncio
import base64
import binascii
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import tempfile
import threading

from fastapi import HTTPException, Request, Response

from .protocol import EVALUATION_BYTES, MODEL, PROTOCOL, REQUEST_BYTES, RESPONSE_BYTES, REVISION, ROWS, STEPS


class Evaluator:
    def __init__(self, binary, key_path, table_path):
        self.lock = threading.Lock()
        self.proc = subprocess.Popen([binary, "serve", key_path, table_path], stdin=subprocess.PIPE,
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
            result = self.proc.stdout.read(RESPONSE_BYTES)
            if len(result) != RESPONSE_BYTES:
                raise RuntimeError("incomplete evaluator output")
            return result

    def close(self):
        with self.lock:
            self.proc.kill()
            self.proc.wait()
            self.proc.stdin.close()
            self.proc.stdout.close()


def register(app, binary, directory):
    table = Path(directory) / "greedy3.u16"
    meta = json.loads((Path(directory) / "greedy3.json").read_text())
    if (meta["model"], meta["revision"], meta["rows"], meta["width"]) != (MODEL, REVISION, ROWS, STEPS):
        raise ValueError("unexpected model or table geometry")
    if table.stat().st_size != ROWS * STEPS * 2 or hashlib.sha256(table.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError("invalid generation table")
    if not os.access(binary, os.X_OK):
        raise ValueError("native evaluator must be executable")
    sessions = {}
    pending = 0

    @app.get("/v1/fhe/capabilities")
    async def capabilities():
        return {"protocol": PROTOCOL, "model": MODEL, "revision": REVISION, "prompt_tokens": 1,
                "max_tokens": STEPS, "sampling": "greedy", "session_bytes": EVALUATION_BYTES}

    @app.post("/v1/fhe/sessions", status_code=201)
    async def create(request: Request):
        nonlocal pending
        if request.headers.get("content-type") != "application/octet-stream":
            raise HTTPException(415, "expected binary evaluation material")
        if request.headers.get("content-length") != str(EVALUATION_BYTES):
            raise HTTPException(422, "incorrect evaluation key size")
        if pending + len(sessions) >= 2:
            raise HTTPException(429, "session capacity reached")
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
            worker = await asyncio.to_thread(Evaluator, binary, path, table)
            session = secrets.token_urlsafe(24)
            sessions[session] = worker
            return {"session": session, "protocol": PROTOCOL}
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
            if len(raw) + len(chunk) > 1024:
                raise HTTPException(413, "request too large")
            raw.extend(chunk)
        try:
            body = json.loads(raw)
            if not isinstance(body, dict) or set(body) != {"session", "query"}:
                raise ValueError
            if not isinstance(body["session"], str) or not isinstance(body["query"], str):
                raise ValueError
            query = base64.b64decode(body["query"], validate=True)
            if len(query) != REQUEST_BYTES:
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
        return {"protocol": PROTOCOL, "result": base64.b64encode(result).decode("ascii")}

    # SGLang installs a custom ASGI lifespan; native children also exit on pipe EOF.
    return capabilities
