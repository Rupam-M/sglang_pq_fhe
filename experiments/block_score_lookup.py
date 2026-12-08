"""Private lookup of two BF16-compatible attention coefficients from a 20-bit score."""

import json
from pathlib import Path

import modal
from projection_model import REVISION

app = modal.App("sglang-pq-fhe-private-rounding")
volume = modal.Volume.from_name("sglang-pq-fhe-public-projection")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy==2.2.6")
    .add_local_python_source("projection_model")
)


@app.function(image=image, volumes={"/tables": volume}, cpu=8, memory=8192, timeout=900)
def evaluate():
    import os
    import shutil
    import subprocess
    import tempfile
    from time import perf_counter

    import numpy as np

    def bf(x):
        bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
        return ((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000).view(np.float32)

    domain = 1 << 20
    amplitude = 1 << 23
    score = (np.arange(domain) - domain // 2) * (64.0 / domain)
    exps = np.exp(np.stack([-np.maximum(score, 0), np.minimum(score, 0)]))
    coefficients = np.rint(bf(exps) / exps.sum(axis=0) * amplitude).astype(np.uint64)
    packed = coefficients[0] | (coefficients[1] << 24)
    table = np.column_stack([(packed >> shift).astype("<u2") for shift in (0, 16, 32)])
    folder = Path("/tables") / REVISION / "block"
    results = []
    with tempfile.TemporaryDirectory() as directory:
        local = Path(directory)
        exe = shutil.copy2("/tables/native/score-v1", local / "native")
        os.chmod(exe, 0o700)
        table.tofile(local / "table")
        subprocess.run([exe, "setup", local], check=True)

        def client(command, data):
            return subprocess.check_output(
                [exe, command, local / "secret.bin"], input=data
            )

        with subprocess.Popen(
            [exe, "serve-score", local / "evaluation.bin", local / "table"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as server:
            try:
                assert server.stdout.readline() == b"READY\n"
                for index in range(3):
                    capture = np.load(folder / f"{index}-attention.npz")
                    q = capture["in0"].reshape(2, 9, 64)[1]
                    k, v = [
                        np.repeat(capture[key].reshape(2, 3, 64), 3, axis=1)
                        for key in ("in1", "in2")
                    ]
                    scores = (q[None] * k).sum(axis=2) / 8
                    addresses = (
                        np.rint((scores[1] - scores[0]) * domain / 64).astype(int)
                        + domain // 2
                    )
                    encrypted_ms = []
                    recovered = []
                    for address in addresses:
                        assert 0 <= address < domain
                        query = client("encrypt-score", str(address).encode())
                        start = perf_counter()
                        server.stdin.write(query)
                        server.stdin.flush()
                        ct = server.stdout.read(196704)
                        encrypted_ms.append((perf_counter() - start) * 1000)
                        words = json.loads(client("decrypt", ct))
                        assert words == table[address].tolist()
                        word = sum(n << (16 * j) for j, n in enumerate(words))
                        recovered.append(
                            [(word & 0xFFFFFF) / amplitude, (word >> 24) / amplitude]
                        )
                    attn = bf((np.asarray(recovered).T[:, :, None] * v).sum(axis=0))
                    ref = capture["out"][1].reshape(9, 64)
                    results.append(
                        {
                            "fixture": index,
                            "matching_encrypted_lookups": len(recovered),
                            "bf16_mismatches": int(np.count_nonzero(attn != ref)),
                            "server_ms": encrypted_ms,
                        }
                    )
            finally:
                server.stdin.close()
                server.wait()
        ordinary_table = folder.parent / "greedy3.u16"
        with subprocess.Popen(
            [exe, "serve", local / "evaluation.bin", ordinary_table],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as worker:
            assert worker.stdout.readline() == b"READY\n"
            reply, _ = worker.communicate(input=client("encrypt", b"19556"))
            assert worker.returncode == 0
            ordinary = json.loads(client("decrypt", reply))
            assert ordinary == [28, 339, 5248]
    return {
        "original_mode_tokens": ordinary,
        "bits": 20,
        "public_table_bytes": table.nbytes,
        "request_bytes_per_head": 24,
        "response_bytes_per_head": 196704,
        "results": results,
    }


@app.local_entrypoint()
def main():
    result = evaluate.remote()
    Path(__file__).with_name("results").joinpath("block_score_lookup.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(result)
