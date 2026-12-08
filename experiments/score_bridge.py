"""Measure a CKKS -> OpenFHE LWE -> TFHE-rs lookup, decrypting at the endpoint."""

import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from score_table import bf, coefficient_table


def fields(fhe, obj, path):
    assert fhe.SerializeToFile(str(path), obj, fhe.JSON)
    try:
        return json.loads(path.read_text())["value0"]["ptr_wrapper"]["data"]
    finally:
        path.unlink()


def evaluate(
    fhe,
    sk,
    cts,
    folder,
    expected,
    span=64.0,
    roundtrip=False,
    native="/tables/native/bridge-v1",
):
    with TemporaryDirectory() as workspace:
        local = Path(workspace)
        exe = shutil.copy2(native, local / "worker")
        Path(exe).chmod(0o700)
        client = local / "client"
        client.mkdir(mode=0o700)
        source = fields(fhe, sk, client / "source.json")["s"]
        q = source["m"]["v"]
        secret = np.asarray(
            [x if x < q // 2 else x - q for x in source["v"]], dtype="<i8"
        )
        assert np.max(abs(secret)) <= 1
        subprocess.run([exe, "setup", client], check=True)
        subprocess.run(
            [exe, "bridge-key", client, str(len(secret))],
            input=secret.tobytes(),
            check=True,
        )
        key_bytes = (client / "bridge.bin").stat().st_size
        table = coefficient_table(span)
        table.tofile(local / "table")
        replies = []
        times = []
        with subprocess.Popen(
            [
                exe,
                "serve-bridge-bits" if roundtrip else "serve-bridge",
                client / "evaluation.bin",
                local / "table",
                client / "bridge.bin",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as server:
            try:
                assert server.stdout.readline() == b"READY\n"
                for ct in cts:
                    data = fields(fhe, ct, local / "encrypted.json")
                    modulus = data["a"]["m"]["v"]
                    assert modulus & (modulus - 1) == 0
                    words = data["a"]["v"] + [data["b"]["v"]]
                    assert len(words) == len(secret) + 1 and all(
                        0 <= x < modulus for x in words
                    )
                    torus = np.array(words, dtype="<u8") << (
                        64 - (modulus.bit_length() - 1)
                    )
                    start = perf_counter()
                    server.stdin.write(torus.tobytes())
                    server.stdin.flush()
                    reply_bytes = 196704 * (4 if roundtrip else 1)
                    output = server.stdout.read(reply_bytes)
                    assert len(output) == reply_bytes
                    times.append(perf_counter() - start)
                    replies.append(output)
            finally:
                server.stdin.close()
                server.wait()
        if roundtrip:
            from score_return import weighted_attention

            result = weighted_attention(fhe, sk, cts[0], client, local, folder, replies)
            result.update(lookup_seconds=times, switch_key_bytes=key_bytes)
            return result
        # Only the measurement client decrypts completed lookup outputs.
        decoded = np.asarray(
            [
                json.loads(
                    subprocess.check_output(
                        [exe, "decrypt", client / "secret.bin"], input=x
                    )
                )
                for x in replies
            ],
            dtype=np.uint64,
        )
        mismatches = []
        for i, chunk in enumerate(decoded.reshape(3, 9, 3)):
            packed = chunk[:, 0] | (chunk[:, 1] << 16) | (chunk[:, 2] << 32)
            coeff = np.stack([packed & 0xFFFFFF, packed >> 24]) / (1 << 23)
            with np.load(folder / f"{i}-attention.npz") as cap:
                v = np.repeat(cap["in2"].reshape(2, 3, 64), 3, axis=1)
                predicted = bf((coeff[:, :, None] * v).sum(axis=0))
                np.save(folder / f"attention-bridge{int(span)}-{i}.npy", predicted)
                mismatches.append(
                    int(np.count_nonzero(predicted != cap["out"][1].reshape(9, 64)))
                )
        return {
            "score_span": span,
            "matching_ideal_coefficient_pairs": int(
                np.all(decoded == table[expected], axis=1).sum()
            ),
            "coordinates_per_fixture": 576,
            "bf16_mismatches": mismatches,
            "switch_key_bytes": key_bytes,
            "source_dimension": len(secret),
            "source_modulus": modulus,
            "server_seconds": times,
        }
