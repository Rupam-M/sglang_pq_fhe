"""Compare private bundle lookups with independent SGLang generations on a selected GPU."""

import json
from pathlib import Path

import modal

app = modal.App("sglang-fhe-model-portability")
volume = modal.Volume.from_name("sglang-pq-fhe-public-projection")
root = Path(__file__).resolve().parents[1]
image = modal.Image.from_registry(
    "lmsysorg/sglang:v0.5.6.post2-cu129-amd64-runtime"
).add_local_dir(root / "sglang_pq_fhe", "/opt/portable/sglang_pq_fhe")


@app.function(image=image, gpu="L4", timeout=1200, volumes={"/tables": volume})
def evaluate(directory, device, deterministic):
    import os
    import shutil
    import signal
    import subprocess
    import sys
    import time
    import urllib.request
    from tempfile import TemporaryDirectory

    import numpy as np
    import torch
    from huggingface_hub import snapshot_download

    sys.path.insert(0, "/opt/portable")
    from sglang_pq_fhe.bundle import read_bundle
    from sglang_pq_fhe.client import Client
    from sglang_pq_fhe.artifacts import DATA

    bundle = read_bundle(directory, verify_table=True)
    snapshot = snapshot_download(bundle.model, revision=bundle.revision)
    with TemporaryDirectory() as tmp:
        native = shutil.copy2("/tables/native/model-v2", Path(tmp) / "native")
        os.chmod(native, 0o700)
        url = "http://127.0.0.1:30000"
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "sglang_pq_fhe.launch",
                "--enable-fhe",
                "--model-path",
                snapshot,
                "--host",
                "127.0.0.1",
                "--fhe-native",
                native,
                "--fhe-table-dir",
                directory,
                "--attention-backend",
                "triton",
                "--disable-cuda-graph",
                "--disable-radix-cache",
                *(["--fhe-device", device] if device else []),
                *(["--enable-deterministic-inference"] if deterministic else []),
                "--dtype",
                "bfloat16",
                "--log-level",
                "warning",
            ],
            env={
                **os.environ,
                "PYTHONPATH": "/opt/portable",
                # Use the Triton deterministic matmul on Ada and Blackwell.
                "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM": "0",
            },
            start_new_session=True,
        )
        try:
            for _ in range(300):
                if proc.poll() is not None:
                    raise RuntimeError("SGLang exited during startup")
                try:
                    with urllib.request.urlopen(url + "/health", timeout=2) as reply:
                        if reply.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("SGLang startup")
            try:
                with Client(url, native, DATA / "client_tokenizer"):
                    raise AssertionError("wrong bundle accepted")
            except ValueError:
                pass
            results = []
            with Client(url, native, Path(directory) / "client_tokenizer") as client:
                table = np.memmap(
                    bundle.table, dtype="<u4", mode="r", shape=(bundle.rows, 3)
                )
                prompts = ["Hello", "Paris"]
                # Exercise an input and an output beyond the v1 16-bit limit.
                for idx in np.where(table[65536:].max(axis=1) > 65535)[0] + 65536:
                    if any(int(t) in bundle.eos for t in table[idx]):
                        continue
                    text = client.tokenizer.decode([int(idx)])
                    if client.tokenizer.encode(text, add_special_tokens=False).ids == [
                        idx
                    ]:
                        prompts.append(text)
                        break
                if len(prompts) != 3:
                    raise AssertionError("missing wide-ID fixture")
                for prompt in prompts:
                    idx = client.token_id(prompt)
                    payload = dict(
                        input_ids=[idx],
                        sampling_params=dict(
                            temperature=0, max_new_tokens=3, ignore_eos=True
                        ),
                        return_logprob=True,
                    )
                    req = urllib.request.Request(
                        url + "/generate",
                        data=json.dumps(payload).encode(),
                        headers={"Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(req, timeout=120) as response:
                        ids = [
                            item[1]
                            for item in json.load(response)["meta_info"][
                                "output_token_logprobs"
                            ]
                        ]
                    start = time.perf_counter()
                    got = client.complete(prompt)["token_ids"]
                    seconds = time.perf_counter() - start
                    expected = table[idx].tolist()
                    for tokens in (expected, ids):
                        for j, t in enumerate(tokens):
                            if t in bundle.eos:
                                del tokens[j:]
                                break
                    assert got == expected
                    results.append(
                        dict(
                            input_id=int(idx),
                            prompt=prompt,
                            encrypted=got,
                            live=ids,
                            match=got == ids,
                            seconds=seconds,
                        )
                    )
            with urllib.request.urlopen(
                url + "/v1/fhe/capabilities", timeout=5
            ) as response:
                caps = json.load(response)
            assert caps["evaluation_device"] == (device or "cpu")
            return dict(
                gpu=torch.cuda.get_device_name(),
                model=bundle.model,
                revision=bundle.revision,
                bundle_id=bundle.fingerprint,
                rows=bundle.rows,
                request_ciphertext_bytes=caps["query_bytes"],
                response_ciphertext_bytes=bundle.response_bytes,
                evaluation_device=caps["evaluation_device"],
                deterministic=deterministic,
                results=results,
            )
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(20)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


@app.local_entrypoint()
def main(
    gpu: str = "L4",
    directory: str = "/tables/model-bundles/qwen25-05b",
    device: str = "",
    deterministic: bool = False,
):
    result = evaluate.with_options(gpu=gpu).remote(directory, device, deterministic)
    reference_suffix = "_rtx_reference" if Path(directory).name.endswith("-rtx") else ""
    Path(__file__).with_name("results").joinpath(
        f"portability_{gpu.lower()}{'_det' if deterministic else ''}{'_' + device if device else ''}{reference_suffix}.json"
    ).write_text(json.dumps(result, indent=2) + "\n")
    print(result)
    if deterministic and not all(row["match"] for row in result["results"]):
        raise RuntimeError("encrypted output diverged from deterministic SGLang")
