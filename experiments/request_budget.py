"""Compare rotation-key bases and count application bytes for a fixed lookup workload."""
import base64
import json
import random
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import openfhe as fhe

from compact_lookup import encode_query, encode_table
from packed_lookup import binary16


def json_bytes(value):
    return json.dumps(value, separators=(",", ":")).encode()


def benchmark(strategy):
    rows, width = 16, 4096
    params = fhe.CCParamsCKKSRNS()
    params.SetMultiplicativeDepth(1)
    params.SetScalingModSize(50)
    params.SetSecurityLevel(fhe.HEStd_128_classic)
    start = perf_counter()
    ctx = fhe.GenCryptoContext(params)
    for feature in (fhe.PKE, fhe.KEYSWITCH, fhe.LEVELEDSHE):
        ctx.Enable(feature)
    key = ctx.KeyGen()
    offsets = {"direct": range(1, rows), "powers": (1, 2, 4, 8),
               "unit": (1,), "client": ()}[strategy]
    shifts = sorted({k * lanes for lanes in (1, 16) for k in offsets})
    setup_bytes = len(fhe.Serialize(ctx, fhe.BINARY))
    if shifts:
        ctx.EvalRotateKeyGen(key.secretKey, shifts)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "rotations"
            if not ctx.SerializeEvalAutomorphismKey(str(path), fhe.BINARY, key.secretKey.GetKeyTag()):
                raise RuntimeError("key serialization failed")
            setup_bytes += path.stat().st_size
    setup_ms = (perf_counter() - start) * 1000
    capacity = ctx.GetRingDimension() // 2
    rng = random.Random(42)
    table = [[binary16(rng.uniform(-1, 1)) for _ in range(width)] for _ in range(rows)]
    reports = []
    for lanes in (1, 16):
        tiles = encode_table(ctx, table, capacity, lanes, rows)
        content = " ".join(["hello"] * lanes)
        # Fixture tokenizer maps a word to one synthetic row, without BOS or chat templating.
        reference = {"model": "lookup-test", "messages": [{"role": "user", "content": content}]}
        plaintext = json_bytes(reference)
        synthetic_vocab = {"hello": 3}
        indices = [synthetic_vocab[word] for word in content.split()]
        server_times, total_times = [], []
        for trial in range(6):
            start = perf_counter()
            if strategy == "client":
                queries = [encode_query(ctx, key.publicKey, [(v - k) % rows for v in indices],
                                        capacity, rows, lanes) for k in range(rows)]
            else:
                queries = [encode_query(ctx, key.publicKey, indices, capacity, rows, lanes)]
            bodies = [fhe.Serialize(q, fhe.BINARY) for q in queries]
            envelope = json_bytes({"model": "lookup-test", "session": "0123456789abcdef",
                                   "queries": [base64.b64encode(b).decode() for b in bodies]})
            server_start = perf_counter()
            rotated = [fhe.DeserializeCiphertextString(base64.b64decode(s), fhe.BINARY)
                       for s in json.loads(envelope)["queries"]]
            if strategy != "client":
                for k in range(1, rows):
                    # Reuse a previously computed rotation, one switch per distinct output.
                    step = k if strategy == "direct" else (k & -k if strategy == "powers" else 1)
                    rotated.append(ctx.EvalRotate(rotated[k - step], step * lanes))
            values = []
            outputs = []
            for tile in tiles:
                terms = (ctx.EvalMult(q, d) for q, d in zip(rotated, tile, strict=True))
                ct = next(terms)
                for term in terms:
                    ct = ctx.EvalAdd(ct, term)
                outputs.append(ct)
            server_times.append((perf_counter() - server_start) * 1000)
            for ct in outputs:
                pt = ctx.Decrypt(key.secretKey, ct)
                pt.SetLength(min(capacity, width * lanes - len(values)))
                values.extend(pt.GetRealPackedValue())
            total_times.append((perf_counter() - start) * 1000)
            for lane, idx in enumerate(indices):
                if [binary16(v) for v in values[lane::lanes]] != table[idx]:
                    raise AssertionError((strategy, lane, trial))
            indices = [(idx + lane + 1) % rows for lane, idx in enumerate(indices)]
        reports.append(dict(tokens=lanes, openai_json_bytes=len(plaintext), query_bytes=sum(map(len, bodies)),
                            fhe_json_bytes=len(envelope), fp16_mismatches=0,
                            median_server_ms=median(server_times[1:]), median_lookup_ms=median(total_times[1:])))
    return dict(strategy=strategy, keys=len(shifts), setup_bytes=setup_bytes, setup_ms=setup_ms, shapes=reports)
