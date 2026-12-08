"""Exercise the ordinary and FHE launch paths against live SGLang."""
import modal
from pathlib import Path

app = modal.App("sglang-pq-fhe-live-integration")
volume = modal.Volume.from_name("sglang-pq-fhe-public-projection")
root = Path(__file__).resolve().parents[1]
image = (modal.Image.from_registry("lmsysorg/sglang:v0.5.6.post2-cu129-amd64-runtime")
         .add_local_dir(root / "sglang_pq_fhe", "/opt/experiment/sglang_pq_fhe"))


@app.function(image=image, gpu="RTX-PRO-6000", volumes={"/tables": volume}, timeout=1200)
def test():
    import base64
    import hashlib
    import json
    import os
    import signal
    import subprocess
    import sys
    import time
    import urllib.request
    import urllib.error
    from tempfile import TemporaryDirectory
    from huggingface_hub import snapshot_download

    sys.path.insert(0, "/opt/experiment")
    from sglang_pq_fhe.client import Client
    from sglang_pq_fhe.protocol import MODEL, REVISION, EVALUATION_BYTES

    folder = snapshot_download(MODEL, revision=REVISION)
    directory = Path("/tables") / REVISION
    oracle = json.loads((directory / "greedy3.json").read_text())
    url = "http://127.0.0.1:30987"
    results = {"fixtures": [], "negative": {}}
    def http(path, data=None):
        request = urllib.request.Request(url+path, data=None if data is None else json.dumps(data).encode(),
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=240) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as error:
            return error.code, error.read()
    # Copy the native executable off the volume (mount executability varies).
    with TemporaryDirectory() as work:
        import shutil
        native = shutil.copy2("/tables/native/session-v1", Path(work) / "session")
        os.chmod(native, 0o700)
        for active in (False, True):
            command = [sys.executable, "-m", "sglang_pq_fhe.launch", "--model-path", folder,
                       "--host", "127.0.0.1", "--port", "30987", "--dtype", "bfloat16",
                       "--attention-backend", "triton", "--disable-cuda-graph", "--disable-radix-cache",
                       "--mem-fraction-static", "0.65", "--log-level", "warning"]
            if active:
                command += ["--enable-fhe", "--fhe-native", native, "--fhe-table-dir", str(directory)]
            proc = subprocess.Popen(command, env={**os.environ, "PYTHONPATH": "/opt/experiment"},
                                    start_new_session=True)
            try:
                for _ in range(240):
                    if proc.poll() is not None:
                        raise RuntimeError("SGLang launch failed")
                    try:
                        if http("/health")[0] == 200:
                            break
                    except OSError:
                        pass
                    time.sleep(1)
                else:
                    raise RuntimeError("SGLang startup timeout")
                plain_start = time.perf_counter()
                code, raw = http("/v1/completions", {"model": folder, "prompt": "Hello",
                                                      "temperature": 0, "max_tokens": 3})
                assert code == 200, raw[:300]
                results["plain_on" if active else "plain_off"] = {
                    "text": json.loads(raw)["choices"][0]["text"], "ms": 1000*(time.perf_counter()-plain_start)}
                caps = http("/v1/fhe/capabilities")[0]
                assert caps == (200 if active else 404), caps
                if not active:
                    continue
                start = time.perf_counter()
                with Client(url, native, directory / "client_tokenizer") as client:
                    results["fresh_session_ms"] = 1000*(time.perf_counter()-start)
                    results["setup_bytes"] = EVALUATION_BYTES
                    queries = []
                    first_query = []
                    original = client.request
                    def observed(method, path, body=None, headers=None):
                        if path == "/v1/fhe/completions":
                            envelope = json.loads(body)
                            assert set(envelope) == {"session", "query"}
                            if not first_query:
                                first_query.append(envelope)
                            queries.append(hashlib.sha256(base64.b64decode(envelope["query"])).hexdigest())
                            results["online_body_bytes"] = len(body)
                        answer = original(method, path, body, headers)
                        if path == "/v1/fhe/completions":
                            results["response_ciphertext_bytes"] = len(base64.b64decode(answer["result"]))
                        return answer
                    client.request = observed
                    for fixture in oracle["fixtures"]:
                        s = time.perf_counter()
                        out = client.complete(fixture["prompt"])
                        assert out["token_ids"] == fixture["token_ids"]
                        results["fixtures"].append({"prompt": fixture["prompt"], "ids": out["token_ids"],
                            "text": out["choices"][0]["text"], "ms": 1000*(time.perf_counter()-s)})
                    assert len(set(queries)) == len(queries)
                    results["distinct_ciphertexts"] = len(set(queries))
                    from concurrent.futures import ThreadPoolExecutor
                    with Client(url, native, directory / "client_tokenizer") as second:
                        assert second.session != client.session
                        with ThreadPoolExecutor(max_workers=2) as pool:
                            answers = list(pool.map(lambda c: c.complete("Hello"), [client, second]))
                        assert all(a["token_ids"] == oracle["fixtures"][0]["token_ids"] for a in answers)
                        results["parallel_sessions"] = len(answers)
                    code, reply = http("/v1/fhe/completions", first_query[0])
                    assert code == 200
                    replay = base64.b64decode(json.loads(reply)["result"])
                    ids = json.loads(subprocess.check_output([native, "decrypt",
                        str(Path(client.keys.name) / "secret.bin")], input=replay))
                    assert ids == oracle["fixtures"][0]["token_ids"]
                    results["replayed_request_matches"] = True
                    session = client.session
                    good = {"session": session, "query": base64.b64encode(bytes(24)).decode()}
                    for name, body, expected in [("plaintext", {"prompt": "Hello"}, 422),
                              ("wrong_length", {**good,"query": "AA=="}, 422),
                              ("other_session", {**good,"session":"invalid"}, 404)]:
                        code, _ = http("/v1/fhe/completions", body)
                        assert code == expected
                        results["negative"][name] = code
                    try:
                        client.complete("A prompt with several tokens")
                    except ValueError:
                        results["negative"]["multi_token"] = "client rejected"
                    else:
                        raise AssertionError("unsupported input accepted")
                assert http("/v1/fhe/completions", good)[0] == 404
                results["negative"]["closed_session"] = 404
                assert results["plain_on"]["text"] == results["plain_off"]["text"]
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(15)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
    return results


@app.local_entrypoint()
def main():
    import json
    report = json.dumps(test.remote(), indent=2)
    Path(__file__).with_name("results").joinpath("integration_http.json").write_text(report+"\n")
    print(report)
