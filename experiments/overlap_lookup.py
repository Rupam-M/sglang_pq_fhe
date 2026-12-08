"""Compare preparing a one-use selector before and during the preceding lookup."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import random
import secrets
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import openfhe as fhe

from compact_lookup import encode_query, encode_table, evaluate
from packed_lookup import binary16


def prepare(public_bytes, capacity, mbps):
    # Runs in a separate process so native FHE operations can truly overlap.
    key = fhe.DeserializePublicKeyString(public_bytes, fhe.BINARY)
    pad = secrets.randbelow(16)
    handle = secrets.token_bytes(16)
    selector = encode_query(key.GetCryptoContext(), key, [pad], capacity, 16, 1)
    payload = handle + fhe.Serialize(selector, fhe.BINARY)
    sleep(len(payload) * 8 / (mbps * 1e6))
    return pad, payload


def benchmark():
    rows, width, prompt_size, steps = 16, 4096, 16, 3
    mbps = 100
    start = perf_counter()
    params = fhe.CCParamsCKKSRNS()
    params.SetMultiplicativeDepth(1)
    params.SetScalingModSize(50)
    params.SetSecurityLevel(fhe.HEStd_128_classic)
    ctx = fhe.GenCryptoContext(params)
    for feature in (fhe.PKE, fhe.KEYSWITCH, fhe.LEVELEDSHE):
        ctx.Enable(feature)
    keys = ctx.KeyGen()
    capacity = ctx.GetRingDimension() // 2
    shifts = {lanes: [k * lanes for k in range(1, rows)] for lanes in (1, prompt_size)}
    ctx.EvalRotateKeyGen(keys.secretKey, sorted(set(shifts[1] + shifts[prompt_size])))
    with TemporaryDirectory() as folder:
        file = Path(folder) / "keys.bin"
        if not ctx.SerializeEvalAutomorphismKey(str(file), fhe.BINARY, keys.secretKey.GetKeyTag()):
            raise RuntimeError("rotation key serialization failed")
        session_bytes = file.stat().st_size + len(fhe.Serialize(ctx, fhe.BINARY))
    setup_ms = (perf_counter() - start) * 1000
    public_bytes = fhe.Serialize(keys.publicKey, fhe.BINARY)
    rng = random.Random(42)
    table = [[binary16(rng.uniform(-1, 1)) for _ in range(width)] for _ in range(rows)]
    tiles = {lanes: encode_table(ctx, table, capacity, lanes, rows) for lanes in shifts}

    def check(outputs, indices):
        values = []
        for i, ct in enumerate(outputs):
            pt = ctx.Decrypt(keys.secretKey, ct)
            pt.SetLength(min(capacity, width * len(indices) - i * capacity))
            values.extend(pt.GetRealPackedValue())
        for lane, index in enumerate(indices):
            if [binary16(x) for x in values[lane::len(indices)]] != table[index]:
                raise AssertionError("FP16 coordinate mismatch")
        # Stand-in for a dependent token. This experiment has no model or logits.
        return int(abs(values[-1]) * 1000) % rows

    traces = []
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
        pool.submit(prepare, public_bytes, capacity, mbps).result()  # warm the worker
        for trial in range(6):
            for overlap in ((False, True) if trial % 2 == 0 else (True, False)):
                start = perf_counter()
                indices = list(range(prompt_size))
                query = encode_query(ctx, keys.publicKey, indices, capacity, rows, prompt_size)
                wire = fhe.Serialize(query, fhe.BINARY)
                sleep(len(wire) * 8 / (mbps * 1e6))
                query = fhe.DeserializeCiphertextString(wire, fhe.BINARY)
                pool_submit = lambda: pool.submit(prepare, public_bytes, capacity, mbps)
                future = pool_submit() if overlap else None
                index = check(evaluate(ctx, query, tiles[prompt_size], shifts[prompt_size]), indices)
                prompt_ms = (perf_counter() - start) * 1000
                waits = []
                for step in range(steps):
                    before = perf_counter()
                    if future is None:
                        future = pool_submit()
                    pad, payload = future.result()
                    handle = payload[:16]
                    stored = {handle: fhe.DeserializeCiphertextString(payload[16:], fhe.BINARY)}
                    request = handle + bytes([(pad - index) % rows])
                    query = stored.pop(request[:16])
                    waits.append((perf_counter() - before) * 1000)
                    future = pool_submit() if overlap and step + 1 < steps else None
                    if request[-1]:
                        query = ctx.EvalRotate(query, request[-1])
                    index = check(evaluate(ctx, query, tiles[1], shifts[1]), [index])
                traces.append(dict(trial=trial, overlap=overlap, prompt_ms=prompt_ms,
                                   waits_ms=waits, total_ms=(perf_counter() - start) * 1000))
    summary = {}
    for mode in (False, True):
        samples = [r for r in traces if r["trial"] and r["overlap"] == mode]
        summary["overlap" if mode else "serial"] = dict(
            prompt_ms=median(r["prompt_ms"] for r in samples),
            exposed_prep_ms=median(v for r in samples for v in r["waits_ms"]),
            sequence_ms=median(r["total_ms"] for r in samples))
    return dict(rows=rows, width=width, prompt_tokens=prompt_size, continuations=steps,
                modeled_uplink_mbps=mbps, session_bytes=session_bytes, setup_ms=setup_ms,
                prompt_bytes=len(wire), prep_bytes=len(payload), online_bytes=len(request),
                fp16_mismatches=0, summary=summary, traces=traces)
